"""Versioned, evidence-checked daily background and shared-memory pipeline.

The day processor accepts an injected caller and optional history directory.
Anchor review reads source diaries there; only runtime and publisher write history.
"""

from __future__ import annotations

import calendar
import copy
import hashlib
import json
import re
import shutil
import time
import uuid
from collections import Counter
from contextlib import ExitStack
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path

from jsonschema import Draft202012Validator
from functools import partial

from loguru import logger

from .japanese_output import (
    background_source, introduced_characters, japanese_feedback, retained_japanese_characters, source_characters,
)

from ..prompt_locale import (
    EN_MEMORY_DATE_PATTERN, format_memory_date, localized_prompt_path, localized_text,
)
from ..reply_language import (
    MEMORY_USER_NAMES,
    normalize_reply_language, prose_character_limit, prose_validation_limit, reply_language_from_conf,
)
from . import layer2_degradation as degradation
from . import layer2_promise_dates as promise_dates
from . import layer2_runtime as runtime
from .layer2_retry_feedback import content_feedback
from .memory_wire import wire_label, wire_schema, wire_values
from .memory_status_report import failure_stage, remember_model_failure
from .child_event_hooks import _normalize, _quotes, quote_allowed
from .layer2_context import (
    format_layer2_context,
    format_layer2_publication_context,
    load_layer2_publication,
    load_current_layer2_context,
    sha256_file,
)

READER_NAME = "用户"

LEGACY_BLOCK_TITLES = {1: "他是什么样的人", 2: "他最近的生活", 3: "他和凛祢现在的关系"}
BLOCK_TITLES = {
    1: "用户是什么样的人",
    2: "用户最近的生活",
    3: "用户和凛祢现在的关系",
    4: "两人重要的回忆",
    5: "以后的计划和约定",
    6: "不要假设的事",
}
LOCALIZED_BLOCK_TITLES = {
    "en": dict(enumerate((
        "About the user", "The user's recent life", "The user and Rinne now",
        "Important memories", "Plans and promises", "Things not to assume",
    ), 1)),
    "ja": dict(enumerate((
        "ユーザーについて", "ユーザーの最近の暮らし", "ユーザーと凜祢の今の関係",
        "二人の大切な思い出", "これからの予定と約束", "思い込まないこと",
    ), 1)),
}
ANNIVERSARY_LABELS = ("纪念日：", "Special dates: ", "記念日：")
EDITABLE_ANNIVERSARY_LABELS = (*ANNIVERSARY_LABELS, "Anniversaries: ")
DOOR_LABELS = ("门｜", "Door｜", "扉｜")


def block_title(block, language="zh"):
    return LOCALIZED_BLOCK_TITLES.get(normalize_reply_language(language), BLOCK_TITLES)[block]


FACT_BLOCKS = (1, 2, 3, 5, 6)
LEDGER_VERSION = "2.0-layer2-v2-ledger"
PROJECTION_VERSION = "2.0-layer2-v2-blocks"
PUBLICATION_VERSION = "2.0-layer2-v2-publication"
BOOTSTRAP_MAX_DIARIES = 7
BOOTSTRAP_MAX_DIARY_CHARACTERS = 12_000
BOOTSTRAP_MAX_REQUEST_BYTES = 256 * 1024
TOOL_NAMES = {
    "ledger_update": "submit_layer2_v2_ledger_update",
    "memory_lines": "submit_layer2_v2_memory_lines",
    "block_render": "submit_layer2_v2_block",
    "retention": "submit_layer2_v2_retention",
    "fact_retention": "submit_layer2_v2_fact_retention",
    "block_review": "submit_layer2_v2_block_review",
    "classification": "submit_classification",
    "consolidation": "submit_consolidation",
    "fact_change_review": "submit_fact_change_review",
    "consolidation_review": "submit_consolidation_review",
    "event_sort": "submit_event_sort",
    "plan_retention": "submit_plan_retention",
    "memory_weight": "submit_memory_weight",
    "timeline_review": "submit_timeline_review",
    "door_diary_review": "submit_door_diary_review",
    "consolidation_diary_review": "submit_consolidation_diary_review",
}
TOOL_DESCRIPTIONS = {
    "ledger_update": "提交底账的修改。",
    "memory_lines": "提交回忆短句。",
    "block_render": "提交这一块的阅读版。",
    "retention": "提交回忆满一周、三个月、半年时的种类、去留及理由。",
    "fact_retention": "提交事实锚点去留及理由。",
    "block_review": "核对行的说话人和原意。",
    "classification": "提交每条事实的种类和拆开的几段。",
    "consolidation": "提交这一栏串成的门和大意。",
    "fact_change_review": "核对事实的新旧说法。",
    "consolidation_review": "核对门和大意的原意。",
    "event_sort": "提交背景事实的去向。",
    "plan_retention": "提交第 5 栏各条计划的去留及理由。",
    "memory_weight": "提交满 10 天的回忆轻重和门名。",
    "timeline_review": "核对回忆一句和门名的原意。",
    "door_diary_review": "按日记核对门名。",
    "consolidation_diary_review": "按日记核对门和大意。",
}
EXAMPLE_HEADINGS = {
    "ledger_update": "给底账更新",
    "memory_lines": "给回忆短句",
    "block_render": "给分块重写",
    "retention": "给回忆去留",
    "fact_retention": "给事实锚点判断",
    "block_review": "给原意核对",
}
ROOT = Path(__file__).resolve().parent
DEFAULT_EXAMPLES_PATH = ROOT / "prompts" / "layer2_v2_examples_default.md"
OBSOLETE_WORDS = (
    "前几天",
    "前两天",
    "这几天",
    "这两天",
    "这阵子",
    "上周",
    "这周",
    "本周",
    "下周",
    "上个月",
    "这个月",
    "本月",
    "下个月",
    "最近",
    "近期",
    "近日",
    "刚刚",
    "刚才",
    "昨天",
    "今天",
    "明天",
    "前天",
    "后天",
    "今晚",
    "昨晚",
    "明晚",
    "今年",
    "去年",
    "明年",
)
QUOTED = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"|《[^》]*》', re.S)
COUNT_PATTERN = re.compile(r"(?<!第)[一二两三四五六七八九十百\d]+次")
DATE_PREFIX = re.compile(
    r"^\s*(?:\d{4}年)?\d{1,2}月(?:\d{1,2}(?:、\d{1,2})?[日号]|[上中下]旬)?(?:[到至～~-](?:(?:\d{4}年)?\d{1,2}月)?(?:\d{1,2}[日号]|[上中下]旬)?)?[：:，,、\s]*"
)
MANUAL_PREFIX = re.compile(
    r"^((?:\d{4}年)?\d{1,2}月(?:\d{1,2}(?:、\d{1,2})?日|[上中下]旬)?(?:到(?:(?:\d{4}年)?\d{1,2}月)?(?:\d{1,2}日|[上中下]旬)?)?)[：:](.*)$"
)

OP_KEYS = (
    "added_facts",
    "updated_facts",
    "retired_facts",
    "reviewed_facts",
    "added_memories",
    "updated_memories",
    "mentioned_facts",
)
HE_WORD = re.compile(r"(?<![其吉利排])他(?![们人俩乡日处者])")
FIRST_TIME_WORDS = ("第一次", "头一次", "头一回", "第一回", "首次")
MAX_NEW_MEMORIES = 2
FIRST_TIME_PROBLEM = "写了‘第一次’，但证据里没有写着‘第一次’的日记原文；日记没明说就去掉‘第一次’，明说了就附上那段原文"
MEMORY_FIRST_TIME_PROBLEM = "输入里没有‘第一次’，句子里不要写‘第一次’"


LOCALIZED_MANUAL_PREFIX = re.compile(
    rf"^({EN_MEMORY_DATE_PATTERN}(?:–{EN_MEMORY_DATE_PATTERN})?|"
    r"(?:\d{4}年)?\d{1,2}月\d{1,2}日〜(?:\d{4}年)?\d{1,2}月\d{1,2}日)[：:]\s*(.*)$"
)


def memory_reading_prefix(text):
    match = LOCALIZED_MANUAL_PREFIX.match(text)
    return (match[1], match[2]) if match else ("", DATE_PREFIX.sub("", text))


def first_time_count(text, language="zh"):
    old = sum(text.count(word) for word in FIRST_TIME_WORDS)
    return old + localized_text(
        language, 0,
        len(re.findall(
            r"\b(?:first time|had never before|first[- ]ever|"
            r"first (?:virtual |real |in-person )?(?:kiss(?:ed)?|hug(?:ged)?|date|"
            r"meeting|conversation|call|visit|trip))\b",
            text, re.I,
        )),
        len(re.findall(r"初めて|はじめて|初回", text)),
    )


def day(value):
    return value if isinstance(value, date) else date.fromisoformat(value)


def iso(value):
    return day(value).isoformat()


def clean(value):
    return str(value).replace("\r\n", "\n").replace("\n", " ").strip()


def save_json(path, value):
    runtime._write_json(Path(path), value)


def _attempt_count(caller):
    value = getattr(caller, "attempt_count", None)
    return value if isinstance(value, int) else None


def obsolete_words(text):
    text = QUOTED.sub("", text)
    found = [w for w in OBSOLETE_WORDS if w in text]
    if re.search(r"(?<![\d几])日前", text):
        found.append("日前")
    return found


PERSON_WORD = re.compile(r"[你您我咱]")
QUOTE_FLIP = re.compile(r"我|(?<![其吉])他(?![们人])")
SPEECH_CUE = re.compile(
    r"((?<![其吉])他|用户)(说|问|答|讲|告诉我|对我说|跟我说|让我|要我|叫我|求我|希望我)"
    r"|(我)(说|问|答|讲|告诉他|对他说|跟他说)"
)
FIELD_CUE = re.compile(
    r"(?:(?<![其吉])他|用户|用户)[^，。；！？“”‘’「」『』\"']{0,8}"
    r"(?:说|问|答|讲|道|喊)[着了过]?[：:，,]?$"
)
QUOTE_CODES = {"person_word", "quote_not_in_diary", "quote_darling_reported"}
BOOK_MARKS = re.compile(r"《[^》]*》|〈[^〉]*〉", re.S)


def person_word_matches(text):
    unquoted = QUOTED.sub("", text).replace("自我", "").replace("忘我", "")
    return list(dict.fromkeys(PERSON_WORD.findall(unquoted)))


def person_word(text):
    return bool(person_word_matches(text))


def quote_spans(text):
    # Shared balanced parser; book titles are not spoken quotations.
    source = BOOK_MARKS.sub(lambda m: " " * len(m[0]), text)
    pairs = {"“": "”", "‘": "’", "「": "」", "『": "』", '"': '"', "'": "'"}
    spans = set()
    for body in _quotes(source)[0]:
        for left, right in pairs.items():
            for match in re.finditer(re.escape(left + body + right), source):
                spans.add((body, match.start(), match.end() - 1))
    return sorted(spans, key=lambda x: (x[1], -x[2]))


def source_quote_allowed(body, source):
    return quote_allowed(body, BOOK_MARKS.sub("", source))


def ledger_quote_issues(text, diary_text, carried=""):
    problems = []
    for body, start, end in quote_spans(text):
        if source_quote_allowed(body, carried):
            continue
        code = None
        if _normalize(body) not in _normalize(diary_text):
            code = "quote_not_in_diary"
        elif not source_quote_allowed(body, diary_text) and QUOTE_FLIP.search(body):
            reported = False
            for sentence in re.split(r"[。！？!?\n]", diary_text):
                normalized = _normalize(sentence)
                index = normalized.find(_normalize(body))
                if index >= 0:
                    cues = [
                        cue
                        for cue in SPEECH_CUE.finditer(normalized)
                        if cue.start() < index
                    ]
                    if cues and cues[-1].group(1):
                        reported = True
            if reported or FIELD_CUE.search(text[:start]):
                code = "quote_darling_reported"
        if code:
            problems.append((code, body, start, end))
    return problems


def outside_quotes_replace(text, replacements):
    def replace_part(part):
        for old, new in replacements:
            part = (
                old.sub(new, part)
                if isinstance(old, re.Pattern)
                else part.replace(old, new)
            )
        return part

    protected = [(s, e) for _, s, e in quote_spans(text)]
    protected += [(m.start(), m.end() - 1) for m in BOOK_MARKS.finditer(text)]
    result, start = [], 0
    for left, right in sorted(protected):
        if left < start:
            continue
        part = text[start:left]
        part = replace_part(part)
        result.extend((part, text[left : right + 1]))
        start = right + 1
    part = text[start:]
    part = replace_part(part)
    return "".join(result) + part


def reader_user_word(text):
    return READER_NAME != "用户" and "用户" in text


def review_fact_text(text):
    return text.replace("用户", READER_NAME)


def fallback_line_text(text):
    return outside_quotes_replace(clean(text), [("用户", READER_NAME)])


def fallback_memory_text(text):
    return outside_quotes_replace(
        text,
        [
            ("我们", f"凛祢和{READER_NAME}"),
            ("咱们", f"凛祢和{READER_NAME}"),
            ("咱妈", f"{READER_NAME}的母亲"),
            ("咱爸", f"{READER_NAME}的父亲"),
            (re.compile(r"(?<![自忘])我"), "凛祢"),
            ("咱", "凛祢"),
            ("你", READER_NAME),
            ("您", READER_NAME),
            ("用户", READER_NAME),
        ],
    )


def strip_line_quotes(text, source):
    removed = set()
    count = 0
    for body, start, end in quote_spans(text):
        if source_quote_allowed(body, source) or (
            not re.search(r"[我你您咱他她]", body)
            and _normalize(body) in _normalize(source)
        ):
            continue
        removed.update((start, end))
        count += 1
    return "".join(c for i, c in enumerate(text) if i not in removed), count


def key_quotes(memory):
    why = memory.get("why") or ""
    return (
        [q for q, _, _ in quote_spans(why[why.index("关键") :])]
        if "关键" in why
        else []
    )


def key_quote_check(text, memory, current, *, timeline=False):
    keys = key_quotes(memory)
    if not keys:
        return None
    if (
        min(len(_normalize(q)) for q in keys)
        > memory_limit(memory, current, timeline=timeline) / 2
    ):
        return "key_quote_too_long"
    if not any(source_quote_allowed(q, text) for q in keys):
        return "key_quote_missing"
    return None


def ledger_text_fields(result, state):
    facts = {f["fact_id"]: f for f in state["facts"]}
    memories = {m["memory_id"]: m for m in state["memories"]}
    for key in ("added_facts", "updated_facts", "added_memories", "updated_memories"):
        for i, op in enumerate(result[key]):
            carried = ""
            if key == "updated_facts":
                carried = facts.get(op["fact_id"], {}).get("statement", "")
            if key == "updated_memories":
                old = memories.get(op["memory_id"], {})
                carried = "\n".join(
                    old.get(k) or "" for k in ("title", "happened", "why", "later")
                )
            fields = (
                ("statement",)
                if "facts" in key
                else (
                    ("later",)
                    if key == "updated_memories"
                    else ("title", "happened", "why", "later")
                )
            )
            for field in fields:
                yield f"{key}[{i}]", op, field, carried, "facts" in key
    yield (
        "anniversaries_line",
        result,
        "anniversaries_line",
        state["anniversaries"]["line"],
        True,
    )


def repair_ledger_quotes(text, diary_text, carried=""):
    spans = ledger_quote_issues(text, diary_text, carried)
    outer = [p for p in spans if not any(s < p[2] < e for _, _, s, e in spans)]
    for code, body, start, end in reversed(outer):
        if code == "quote_darling_reported":
            body = (
                body.replace("我们", "凛祢和用户")
                .replace("咱们", "凛祢和用户")
                .replace("我", "凛祢")
                .replace("咱", "凛祢")
            )
        suffix = text[end + 1 :]
        if any(other[2] == end + 1 for other in outer):
            suffix = "，" + suffix
        text = text[:start] + body + suffix
    return text


def months_before(value, months=3):
    d = day(value)
    index = d.year * 12 + d.month - 1 - months
    year, month = divmod(index, 12)
    return date(year, month + 1, min(d.day, calendar.monthrange(year, month + 1)[1]))


def ten_day(value, current):
    d, now = day(value), day(current)
    return (
        (f"{d.year}年" if d.year != now.year else "")
        + f"{d.month}月"
        + ("上旬" if d.day <= 10 else "中旬" if d.day <= 20 else "下旬")
    )


def date_label(start, end, current, language="zh"):
    a, b, now = day(start), day(end), day(current)
    if normalize_reply_language(language) != "zh":
        def label(value):
            return format_memory_date(value, language, with_year=value.year != now.year)

        if a == b:
            return label(a)
        return label(a) + localized_text(language, "到", "–", "〜") + label(b)
    prefix = f"{a.year}年" if a.year != now.year else ""
    left = prefix + f"{a.month}月{a.day}"
    if a == b:
        return left + "日"
    if (a.year, a.month) == (b.year, b.month):
        return left + (f"、{b.day}日" if (b - a).days == 1 else f"日到{b.day}日")
    right = (f"{b.year}年" if a.year != b.year else "") + f"{b.month}月{b.day}日"
    return left + "日到" + right


def review_date(kind, value, expected=None):
    d = day(value)
    if kind == "persistent":
        return None
    if kind == "scheduled" and expected:
        return (day(expected) + timedelta(days=1)).isoformat()
    return (d + timedelta(days=30 if kind == "ongoing" else 14)).isoformat()


def _last_mentioned(fact, updated_on):
    dates = set(fact.get("source_dates", [])) | set(fact.get("mentioned_on", []))
    if updated_on:
        dates.add(updated_on)
    if not dates:
        raise ValueError("fact_missing_source_dates:" + fact["fact_id"])
    return max(dates)


def last_mentioned(fact):
    return _last_mentioned(fact, fact.get("last_updated_on"))


def display_update_day(fact):
    update = fact.get("last_updated_on")
    edit = fact.get("row_rewrite_clock") or {}
    return edit["prior"] if edit and update == edit["stamped_on"] else update


def display_last_mentioned(fact):
    return _last_mentioned(fact, display_update_day(fact))


def next_id(prefix, value, items, key):
    used = {x[key] for x in items}
    base = prefix + "-" + iso(value).replace("-", "") + "-"
    i = 1
    while base + f"{i:03d}" in used:
        i += 1
    return base + f"{i:03d}"


def _premise_reviews(state, current):
    from .layer2_promise_premises import expiring_premises
    from .layer2_timeline import EVENT_DAYS

    return expiring_premises(state, day(current), EVENT_DAYS)


def review_queue(state, current, *, premise_reviews=None):
    today = iso(current)
    if premise_reviews is None:
        premise_reviews = _premise_reviews(state, current)
    priority = sorted(
        (f for f in state["facts"] if f["fact_id"] in premise_reviews),
        key=lambda f: f["fact_id"],
    )
    candidates = []
    for f in state["facts"]:
        if (
            f["status"] != "current"
            or f["temporal_class"] == "persistent"
            or f.get("named_resident")
            or f["fact_id"] in premise_reviews
        ):
            continue
        due, end = f.get("review_after"), f.get("expected_end_on")
        if (due and due <= today) or (end and end < today):
            candidates.append(f)
    return (priority + sorted(
        candidates,
        key=lambda f: (
            min(x for x in [f.get("review_after"), f.get("expected_end_on")] if x),
            f["fact_id"],
        ),
    ))[:5]


def fact_hints(fact, current, language="zh"):
    d = day(current)
    hints = []
    mentioned = day(display_last_mentioned(fact))
    if (
        fact["block"] != 3
        and fact["temporal_class"] == "transient"
        and mentioned < d - timedelta(days=30)
    ):
        if language == "en":
            month = mentioned.strftime("%B")
            span = ("early " if mentioned.day <= 10 else "mid-" if mentioned.day <= 20 else "late ") + month
            if mentioned.year != d.year:
                span += f" {mentioned.year}"
            hints.append(f"Not mentioned since {span}")
        else:
            hints.append(ten_day(mentioned, d) + localized_text(language, "以后没再提", "", "以降は言及なし"))
    if (
        fact["temporal_class"] == "scheduled"
        and fact.get("expected_end_on")
        and day(fact["expected_end_on"]) < d
    ):
        hints.append(
            localized_text(language, "原定", "Originally scheduled for ", "当初の予定は")
            + date_label(fact["expected_end_on"], fact["expected_end_on"], d, language)
            + localized_text(language, "，日子已过", "; date passed", "、予定日経過")
        )
    return "；".join(hints)


class _BuiltInExamples(str):
    """Preserve the origin even if a user file contains the same words."""


def load_examples(root, *, transition=False):
    path = Path(root) / "v2_examples.md"
    # The migration path historically ignores non-files and reads text as-is.
    present = path.is_file() if transition else path.exists()
    if present:
        text = path.read_text(encoding="utf-8")
        return text if transition else text.replace("\r\n", "\n")
    examples = _BuiltInExamples(DEFAULT_EXAMPLES_PATH.read_bytes().decode("utf-8"))
    logger.info("Layer 2 v2 is using built-in examples")
    return examples


def prompt(kind, examples_text="", *, language="zh"):
    source = ROOT / "prompts" / f"layer2_v2_{kind}.txt"
    path = localized_prompt_path(source, language)
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    built_in = isinstance(examples_text, _BuiltInExamples)
    title = EXAMPLE_HEADINGS.get(kind, kind)
    if built_in and path != source:
        examples_text = localized_prompt_path(DEFAULT_EXAMPLES_PATH, language).read_text(
            encoding="utf-8"
        )
        if kind == "ledger_update":
            title = localized_text(language, title, "Ledger update examples", "台帳更新の例")
        elif kind == "memory_lines":
            title = localized_text(language, title, "Memory line examples", "思い出の短文の例")
    match = re.search(
        r"^## " + re.escape(title) + r"\s*\n(.*?)(?=^## |\Z)",
        examples_text.replace("\r\n", "\n"),
        re.M | re.S,
    )
    if not match:
        return text
    heading = (
        localized_text(language, "## 例子（编的，只示范写法）",
                       "## Examples (invented, for style only)", "## 例（架空。書き方のみ）")
        if built_in else
        localized_text(language, "## 例子（用户确认过的写法）",
                       "## Examples (approved by the user)", "## 例（ユーザー確認済み）")
    )
    return text + "\n\n" + heading + "\n\n" + match[1].strip()


def schema_path(kind):
    if kind == "timeline_review":
        kind = "block_review"
    return ROOT / "layer2_v2_schemas" / (kind + ".json")


def scale_prose_schema(definition, language):
    if normalize_reply_language(language) != "en":
        return definition

    def visit(node, *, prose=False):
        if isinstance(node, list):
            return [visit(item, prose=prose) for item in node]
        if not isinstance(node, dict):
            return node
        return {
            key: prose_character_limit(value, language) if key == "maxLength" and prose
            else visit(value, prose=prose or key in {
                "topic", "statement", "title", "text", "happened", "why", "later",
                "reason", "anniversaries_line",
            })
            for key, value in node.items()
        }

    return visit(definition)


def schema(kind, *, language="zh"):
    return scale_prose_schema(
        json.loads(schema_path(kind).read_text(encoding="utf-8")), language,
    )


def ledger_update_schema(diary_days, *, language="zh"):
    definition = schema("ledger_update", language=language)
    if diary_days <= 1:
        return definition
    for key in (
        "added_facts",
        "updated_facts",
        "retired_facts",
        "reviewed_facts",
        "updated_memories",
        "mentioned_facts",
    ):
        definition["properties"][key]["maxItems"] *= diary_days
    definition["properties"]["added_memories"]["maxItems"] = (
        MAX_NEW_MEMORIES * diary_days + 1
    )
    definition["$defs"]["added_fact"]["properties"]["temp_id"]["pattern"] = (
        "^new[1-9][0-9]?$"
    )
    definition["$defs"]["added_memory"]["properties"]["temp_id"]["pattern"] = (
        "^mem[1-9][0-9]?$"
    )
    return definition


def validate_schema(kind, result, definition=None):
    errors = sorted(
        Draft202012Validator(
            schema(kind) if definition is None else definition
        ).iter_errors(result),
        key=lambda e: str(e.path),
    )
    if errors:
        raise runtime.Layer2RuntimeError(
            "v2_schema_invalid:" + ";".join(str(list(e.path)) for e in errors)
        )


def evidence(excerpts, diary_text):
    norm = runtime.cloud_runner._normalize_evidence_text
    source = norm(diary_text)
    return [x for x in excerpts if len(norm(x)) >= 5 and norm(x) in source]


def _blank_fact(
    fid,
    block,
    topic,
    statement,
    current,
    *,
    origin="ledger",
    temporal_class="persistent",
    expected=None,
    kind=None,
):
    d = iso(current)
    result = dict(
        fact_id=fid,
        block=int(block),
        topic=topic,
        statement=statement,
        status="current",
        temporal_class=temporal_class,
        origin=origin,
        first_observed_on=d,
        last_updated_on=d,
        source_dates=[d],
        review_after=review_date(temporal_class, d, expected),
        expected_end_on=expected or None,
        evidence_history=[],
        previous_statements=[],
        supersedes_fact_ids=[],
        retired=None,
        notes=[],
    )
    if kind is not None:
        result["kind"] = kind
    return result


def _blank_memory(
    mid, start, end, title, happened, why, later, current, *, origin="daily"
):
    d = iso(current)
    return dict(
        memory_id=mid,
        label=None,
        status="current",
        date_start=iso(start),
        date_end=iso(end),
        title=title,
        happened=happened,
        why=why,
        later=later,
        origin=origin,
        source_fact_ids=[],
        source_dates=[d],
        evidence_history=[],
        reading_line=None,
        line_mode=None,
        line_written_on=None,
        faded_on=None,
        line_stale=False,
        previous_versions=[],
        created_on=d,
        updated_on=d,
    )


def _retire(fact, current, basis, reason, into=None):
    fact["status"] = "retired"
    fact["retired"] = dict(on=iso(current), basis=basis, reason=reason, into=into)


def _evidence_entry(current, excerpts, kind="diary"):
    return dict(
        source_date=iso(current), evidence_type=kind, evidence_excerpts=excerpts
    )


def parse_overview(text):
    blocks = {n: [] for n in BLOCK_TITLES}
    titles = {v: k for k, v in {**BLOCK_TITLES, **LEGACY_BLOCK_TITLES}.items()}
    titles.update({v: k for k, v in BLOCK_TITLES.items()})
    for localized_titles in LOCALIZED_BLOCK_TITLES.values():
        titles.update({title: block for block, title in localized_titles.items()})
    current = None
    for line in text.replace("\r\n", "\n").splitlines():
        if not line.strip():
            continue
        if line.startswith("### "):
            title = line[4:].strip()
            if title not in titles:
                raise runtime.Layer2RuntimeError("v2_manual_edit_unparseable")
            current = titles[title]
        elif current is None:
            raise runtime.Layer2RuntimeError("v2_manual_edit_unparseable")
        elif line.startswith("- "):
            blocks[current].append(line[2:].strip())
        elif current == 4 and line.startswith(DOOR_LABELS):
            blocks[current].append(line.strip())
        elif blocks[current]:
            blocks[current][-1] += " " + line.strip()
        else:
            raise runtime.Layer2RuntimeError("v2_manual_edit_unparseable")
    return blocks


def _background_row_text(text, language):
    if language == "ja":
        return re.sub(r"^(?:[-*+•・][ \t　]+|[•・])+", "", text.lstrip()).strip()
    return text


def _projection_map(projection):
    return {int(b["block"]): b for b in (projection or {}).get("blocks", [])}


def _manual_fact_pairs(added, removed, facts, kept_ids):
    if not added:
        return {}
    candidates = {}
    for line in removed:
        sources = line["source_ids"]
        if len(sources) == 1 and sources[0] in facts and sources[0] not in kept_ids:
            candidates.setdefault(sources[0], []).append(line)
    if not candidates:
        return {}

    scores, matches = [], []
    for text in added:
        best = [
            max(
                ((SequenceMatcher(None, row["text"], text).ratio(), row) for row in rows),
                key=lambda match: match[0],
            )
            for rows in candidates.values()
        ]
        scores.append([score for score, _ in best])
        matches.append([row for _, row in best])

    from scipy.optimize import linear_sum_assignment

    new_indices, fact_indices = linear_sum_assignment(scores, maximize=True)
    # Each column is one fact, even if several removed rows used that fact.
    return {new: matches[new][fact] for new, fact in zip(new_indices, fact_indices)}


def apply_manual_edits(state, projection, edited_overview, current, *, language="zh"):
    metrics = dict(
        removed_lines=0,
        added_lines=0,
        retired_facts=0,
        new_manual_facts=0,
        memory_changes=0,
    )
    if edited_overview is None:
        return copy.deepcopy(projection), set(), [], metrics
    edited = parse_overview(edited_overview)
    result = copy.deepcopy(projection)
    original = _projection_map(projection)
    output = _projection_map(result)
    tr = partial(localized_text, language)
    facts = {f["fact_id"]: f for f in state["facts"]}
    memories = {m["memory_id"]: m for m in state["memories"]}
    changed, changes = set(), []
    for b in BLOCK_TITLES:
        old = original.get(b, {}).get("lines", [])
        remaining = Counter(_background_row_text(x.strip(), language) for x in edited[b])
        kept, removed = [], []
        for line in old:
            text = _background_row_text(line["text"].strip(), language)
            if remaining[text]:
                kept.append(copy.deepcopy(line))
                remaining[text] -= 1
            else:
                removed.append(line)
        old_counts = Counter(_background_row_text(x["text"].strip(), language) for x in old)
        added = []
        for text in edited[b]:
            text = _background_row_text(text, language)
            if old_counts[text]:
                old_counts[text] -= 1
            else:
                added.append(text)
        if not added and not removed:
            continue
        changed.add(b)
        metrics["removed_lines"] += len(removed)
        metrics["added_lines"] += len(added)
        new_lines = kept
        if b != 4:
            kept_ids = {fid for line in kept for fid in line["source_ids"]}
            pairs = _manual_fact_pairs(added, removed, facts, kept_ids)
            for index, text in enumerate(added):
                line = pairs.get(index)
                if line is None:
                    continue
                f = facts[line["source_ids"][0]]
                mark_promise_editorial(f)
                f.setdefault("previous_statements", []).append(
                    dict(statement=f["statement"], until=iso(current))
                )
                f.update(statement=text, origin="manual", last_updated_on=iso(current))
                promise_dates.record_manual_agreement_day(f, iso(current))
                new_lines.append(dict(text=text, source_ids=[f["fact_id"]]))
                kept_ids.add(f["fact_id"])
                removed = [row for row in removed if row is not line]
                changes.append(tr(f"块{b} 手改事实：{f['fact_id']}", f"Block {b}, fact edited by hand: {f['fact_id']}", f"第{b}欄の手修正：{f['fact_id']}"))
            for line in removed:
                retired = []
                for fid in line["source_ids"]:
                    if (
                        fid in facts
                        and fid not in kept_ids
                        and facts[fid]["status"] == "current"
                    ):
                        _retire(
                            facts[fid],
                            current,
                            "manual_removed",
                            "用户在阅读版里删掉了这一行",
                        )
                        facts[fid]["evidence_history"].append(
                            _evidence_entry(current, [line["text"]], "manual_edit")
                        )
                        retired.append(fid)
                        metrics["retired_facts"] += 1
                changes.append(
                    tr(f"块{b} 删掉了一行（程序已退役：" + "、".join(retired) + "）",
                       f"Block {b}, removed a row and retired: " + ", ".join(retired),
                       f"第{b}欄の一行を削除、引退：" + "、".join(retired))
                )
            for index, text in enumerate(added):
                if index in pairs:
                    continue
                fid = (
                    "manual-" + hashlib.sha256(f"{b}\n{text}".encode()).hexdigest()[:16]
                )
                f = _blank_fact(fid, b, "用户亲手写", text, current, origin="manual")
                f["evidence_history"].append(
                    _evidence_entry(current, [text], "manual_edit")
                )
                promise_dates.record_manual_agreement_day(f, iso(current))
                if fid in facts:
                    facts[fid].update(f)
                else:
                    state["facts"].append(f)
                    facts[fid] = f
                new_lines.append(dict(text=text, source_ids=[fid]))
                metrics["new_manual_facts"] += 1
                changes.append(tr(f"块{b} 加了一行：“{text}”（程序已记成新事实 {fid}）", f"Block {b}, added “{text}” as fact {fid}.", f"第{b}欄に「{text}」を追加（新事実 {fid}）。"))
        else:
            door_additions = [text for text in added if text.startswith(DOOR_LABELS)]
            door_removals = [
                line for line in removed if line["text"].startswith(DOOR_LABELS)
            ]
            if door_additions or door_removals:
                from .layer2_timeline import apply_manual_door_edits

                new_lines.extend(
                    apply_manual_door_edits(
                        state, door_additions, door_removals, current, changes, language=language
                    )
                )
                added = [text for text in added if not text.startswith(DOOR_LABELS)]
                removed = [
                    line for line in removed if not line["text"].startswith(DOOR_LABELS)
                ]
            edited_ids = set()
            for text in added:
                if stamp_label := next((p for p in EDITABLE_ANNIVERSARY_LABELS if text.startswith(p)), None):
                    state["anniversaries"].setdefault("previous", []).append(
                        dict(line=state["anniversaries"]["line"], until=iso(current))
                    )
                    state["anniversaries"].update(
                        line=text[len(stamp_label) :],
                        origin="manual",
                        updated_on=iso(current),
                    )
                    new_lines.append(dict(text=text, source_ids=["anniversaries"]))
                    continue
                match = MANUAL_PREFIX.match(text) or LOCALIZED_MANUAL_PREFIX.match(text)
                matching = [
                    line
                    for line in removed
                    if match
                    and (oldmatch := MANUAL_PREFIX.match(line["text"]) or LOCALIZED_MANUAL_PREFIX.match(line["text"]))
                    and oldmatch[1] == match[1]
                    and line["source_ids"]
                    and line["source_ids"][0] in memories
                    and line["source_ids"][0] not in edited_ids
                ]
                if matching:
                    matching.sort(
                        key=lambda line: SequenceMatcher(
                            None, (MANUAL_PREFIX.match(line["text"]) or LOCALIZED_MANUAL_PREFIX.match(line["text"]))[2], match[2]
                        ).ratio(),
                        reverse=True,
                    )
                    mid = matching[0]["source_ids"][0]
                    m = memories[mid]
                    m["previous_versions"].append(
                        dict(
                            field="reading_line",
                            text=m.get("reading_line") or "",
                            until=iso(current),
                        )
                    )
                    m.setdefault("previous_statements", []).append(
                        dict(statement=m.get("reading_line") or "", until=iso(current))
                    )
                    m.update(
                        reading_line=match[2].strip(),
                        line_mode=memory_mode(
                            m,
                            current,
                            timeline=bool(state.get("memory_timeline_version")),
                        ),
                        manual_base=match[2].strip(),
                        manual_later="",
                        status="current",
                        line_stale=False,
                        updated_on=iso(current),
                        line_written_on=iso(current),
                    )
                    m.pop("timeline_shortened_on", None)
                    m.pop("timeline_fallback_line", None)
                    edited_ids.add(mid)
                    changes.append(tr(f"块4 改了一件回忆的句子：{mid}“{match[2].strip()}”", f"Block 4, changed memory {mid} to “{match[2].strip()}”.", f"第4欄の思い出 {mid} を「{match[2].strip()}」に更新。"))
                else:
                    stamp = day(current)
                    parsed_date = (
                        promise_dates.written_date(re.split(r"[–〜]", match[1], maxsplit=1)[0], stamp.year)
                        if match and LOCALIZED_MANUAL_PREFIX.match(text) else None
                    )
                    if parsed_date is not None:
                        stamp = parsed_date
                    elif match and MANUAL_PREFIX.match(text):
                        dm = re.match(
                            r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2}|[上中下]旬)?", match[1]
                        )
                        try:
                            stamp = date(
                                int(dm[1] or stamp.year),
                                int(dm[2]),
                                {"上旬": 1, "中旬": 11, "下旬": 21}.get(
                                    dm[3],
                                    int(dm[3]) if dm[3] and dm[3].isdigit() else 1,
                                ),
                            )
                        except ValueError as exc:
                            raise runtime.Layer2RuntimeError(
                                "v2_manual_edit_unparseable"
                            ) from exc
                    body = match[2].strip() if match else text
                    mid = next_id("mem", stamp, state["memories"], "memory_id")
                    m = _blank_memory(
                        mid,
                        stamp,
                        stamp,
                        body[:20],
                        body,
                        "",
                        "",
                        current,
                        origin="manual",
                    )
                    m.update(
                        reading_line=body,
                        line_mode=memory_mode(m, current),
                        manual_base=body,
                        line_written_on=iso(current),
                    )
                    m["date_precision"] = (
                        "ten_day"
                        if match and "旬" in match[1]
                        else "month"
                        if match and parsed_date is None and not re.search(r"\d日", match[1])
                        else "day"
                    )
                    m["evidence_history"].append(
                        _evidence_entry(current, [text], "manual_edit")
                    )
                    state["memories"].append(m)
                    memories[mid] = m
                    changes.append(tr(f"块4 加了一件回忆：{mid}“{body}”", f"Block 4, added memory {mid}: “{body}”.", f"第4欄に思い出 {mid}「{body}」を追加。"))
                new_lines.append(dict(text=text, source_ids=[mid]))
                metrics["memory_changes"] += 1
            for line in removed:
                for mid in line["source_ids"]:
                    if mid == "anniversaries":
                        if not any(x.startswith(EDITABLE_ANNIVERSARY_LABELS) for x in added):
                            state["anniversaries"].setdefault("previous", []).append(
                                dict(
                                    line=state["anniversaries"]["line"],
                                    until=iso(current),
                                )
                            )
                            state["anniversaries"].update(
                                line="", origin="manual", updated_on=iso(current)
                            )
                    elif mid in memories and mid not in edited_ids:
                        memories[mid]["status"] = "hidden"
                        metrics["memory_changes"] += 1
            if door_additions or door_removals:
                # Match the order used when publishing block 4.
                new_lines.sort(
                    key=lambda line: (
                        0
                        if line["source_ids"] == ["anniversaries"]
                        else 1
                        if line["text"].startswith(DOOR_LABELS)
                        else 2,
                        line["source_ids"] if line["text"].startswith(DOOR_LABELS) else [],
                    )
                )
        output[b] = {
            **output.get(b, {}),
            "block": b,
            "title": block_title(b, language),
            "lines": new_lines,
        }
    result["blocks"] = [output[b] for b in sorted(output)]
    return result, changed, changes, metrics


def memory_source(memory):
    """Model-facing view of a manually corrected memory, without deleted details."""
    view = copy.deepcopy(memory)
    corrected = view.get("manual_base")
    if corrected is None and (
        view.get("line_mode") == "manual" or view.get("origin") == "manual"
    ):
        corrected = view.get("reading_line") or view.get("happened", "")
    if corrected is not None:
        view.update(
            title=corrected[:20],
            happened=corrected,
            why="",
            later=view.get("manual_later", ""),
        )
    view.pop("previous_statements", None)
    view.pop("previous_versions", None)
    return view


def ledger_task(state, current, diary_text, queue, manual_changes, *, premise_reviews=None,
                language="zh"):
    tr = partial(localized_text, language)
    none = tr("（无）", "(none)", "（なし）")
    facts = sorted(
        (
            f
            for f in state["facts"]
            if f["status"] == "current" and f.get("kind") not in ("门", "大意")
        ),
        key=lambda f: (f["block"], f["topic"], f["fact_id"]),
    )
    memories = sorted(
        (m for m in state["memories"] if m["status"] == "current"),
        key=lambda m: (m["date_start"], m["memory_id"]),
    )
    catalog = [
        "｜".join(
            [
                f["fact_id"],
                str(f["block"]),
                wire_label("kind", f.get("kind"), language) or tr("未分类", "unclassified", "未分類"),
                f["topic"],
                last_mentioned(f),
                clean(f["statement"])
                + (
                    tr("〔常驻〕", "〔Pinned〕", "〔常駐〕")
                    if f.get("named_resident")
                    else tr("〔用户亲手写〕", "〔Written by the user〕", "〔ユーザーが手書き〕")
                    if f["origin"] == "manual"
                    else ""
                )
                + _ledger_promise_date_hint(f, language),
            ]
        )
        for f in facts
    ]
    rows = [
        "｜".join(
            [
                m["memory_id"],
                m["date_start"]
                + ("～" + m["date_end"] if m["date_start"] != m["date_end"] else ""),
                *[
                    clean(m.get(k, "")) or none
                    for k in ("title", "happened", "why", "later")
                ],
            ]
        )
        for m in map(memory_source, memories)
    ]
    due = []
    from .layer2_promise_premises import premise_diary_parts

    premise_reviews = premise_reviews or {}
    historical = premise_diary_parts(premise_reviews)
    for f in queue:
        reasons = []
        if f.get("review_after") and f["review_after"] <= iso(current):
            stamp = f["review_after"]
            reasons.append(tr(f"复查的日子 {stamp} 到了",
                              f"Review due on {date_label(stamp, stamp, current, language)}",
                              f"{date_label(stamp, stamp, current, language)}に再確認"))
        if f.get("expected_end_on") and f["expected_end_on"] < iso(current):
            stamp = f["expected_end_on"]
            reasons.append(tr(f"原定 {stamp} 结束，日子已过",
                              f"Scheduled end passed ({date_label(stamp, stamp, current, language)})",
                              f"当初の終了予定日を経過（{date_label(stamp, stamp, current, language)}）"))
        for memory in premise_reviews.get(f["fact_id"], ()):
            reasons.append(
                tr(
                    f"它依靠的 {memory['date_end']} 那件事今天退出最近 10 天",
                    f"The prerequisite memory from {date_label(memory['date_end'], memory['date_end'], current, language)} leaves the last 10 days today",
                    f"前提となる{date_label(memory['date_end'], memory['date_end'], current, language)}の思い出が今日で直近10日から外れる",
                ) +
                f"（{memory['memory_id']}｜{clean(memory['title'])}｜"
                f"{clean(memory_source(memory)['happened'])}）"
            )
        due.append(f["fact_id"] + "｜" + "；".join(reasons))
        for stamp, excerpts in historical.get(f["fact_id"], {}).items():
            label = stamp if language == "zh" else date_label(stamp, stamp, current, language)
            fid = f["fact_id"]
            due.append(tr(f"　仅供 {fid} 核对前提的 {stamp} 原文：{excerpts}",
                          f"  {label} source for checking the prerequisite of {fid} only: {excerpts}",
                          f"　{fid}の前提確認専用の{label}の原文：{excerpts}"))
    if language != "zh":
        diary_text = re.sub(
            r"(?m)^【日记日期】(\d{4}-\d{2}-\d{2})$",
            lambda match: tr("", f"【Diary date】{format_memory_date(day(match[1]), language, with_year=True)}",
                             f"【日記の日付】{format_memory_date(day(match[1]), language, with_year=True)}"),
            diary_text,
        )
    return "\n\n".join(
        [
            tr(f"【今天】{iso(current)}", f"【Today】{date_label(current, current, current, language)}", f"【今日】{date_label(current, current, current, language)}"),
            tr(f"【底账目录】共 {len(facts)} 条。每行：编号｜块｜种类｜主题｜最后提到｜说法\n", f"【Ledger index】{len(facts)} facts: ID｜block｜kind｜topic｜last mentioned｜statement\n", f"【台帳一覧】全{len(facts)}件：番号｜欄｜種別｜テーマ｜最終言及日｜記述\n")
            + "\n".join(catalog),
            tr(f"【回忆】共 {len(memories)} 件。每行：编号｜日期｜标题｜那天｜为什么记｜后来\n", f"【Memories】{len(memories)} items: ID｜date｜title｜what happened｜why it matters｜what followed\n", f"【思い出】全{len(memories)}件：番号｜日付｜題名｜その日｜覚えておく理由｜その後\n")
            + "\n".join(rows),
            tr("【纪念日】", "【Special dates】", "【記念日】") + (state["anniversaries"]["line"] or none),
            tr(f"【该复查的旧事实】共 {len(queue)} 条。每行：编号｜原因\n", f"【Old facts due for review】{len(queue)} facts: ID｜reason\n", f"【再確認が必要な古い事実】全{len(queue)}件：番号｜理由\n")
            + ("\n".join(due) or none),
            tr("【用户亲手改过的地方】\n", "【User edits】\n", "【ユーザーの手修正】\n") + ("\n".join(manual_changes) or none),
            tr("【今天的日记】\n", "【Today's diary】\n", "【今日の日記】\n") + diary_text,
        ]
    )


class LedgerProblems(dict):
    """Keep exact quote findings with the existing diagnostic-code mapping."""

    def __init__(self):
        super().__init__()
        self.quote_issues = {}


def reason_mismatch(reason, own_text, other_texts, *, language="zh"):
    """Return the other ID only for strong cross-item evidence and zero own overlap."""

    def fragments(text):
        for name in ("用户", "用户", "凛祢"):
            text = text.replace(name, "")
        if language == "en":
            text = re.sub(r"\b(?:(?:the )?user|rinne)\b", "", text, flags=re.I)
        elif language == "ja":
            text = text.replace("ユーザー", "").replace("凜祢", "")
        text = "".join(c for c in text if c.isalnum())
        return {text[i : i + 2] for i in range(len(text) - 1)}

    pieces = fragments(reason)
    if pieces & fragments(own_text):
        return None
    scores = [(len(pieces & fragments(text)), fid) for fid, text in other_texts.items()]
    score, fid = max(scores, default=(0, ""))
    return fid if score >= 3 else None


def _premise_evidence(key, op, premise_parts):
    if (
        (key == "updated_facts" and str(op.get("block")) == "5")
        or (key == "retired_facts" and op.get("basis") == "plan_done")
    ):
        return (premise_parts or {}).get(op["fact_id"], {})
    return {}


def validate_ledger_update(
    result,
    state,
    current,
    diary_text,
    queue,
    *,
    included_diary_days=None,
    accept_duplicate=False,
    accept_long_statement=False,
    premise_parts=None,
    language="zh",
):
    result = copy.deepcopy(result)
    validate_schema(
        "ledger_update",
        result,
        definition=ledger_update_schema(max(1, len(included_diary_days or ())), language=language),
    )
    facts = {f["fact_id"]: f for f in state["facts"] if f["status"] == "current"}
    memories = {
        m["memory_id"]: m for m in state["memories"] if m["status"] == "current"
    }
    due = {f["fact_id"] for f in queue}
    problems, warnings = LedgerProblems(), []
    updated = [x["fact_id"] for x in result["updated_facts"]]
    retired = [x["fact_id"] for x in result["retired_facts"]]
    new_ids = [x["temp_id"] for x in result["added_facts"]]
    for key in OP_KEYS:
        for i, op in enumerate(result[key]):
            errors = []
            if result["source_date"] != iso(current):
                errors.append("source_date_mismatch")
            if "evidence_excerpts" in op and key != "mentioned_facts":
                archived = _premise_evidence(key, op, premise_parts)
                op["evidence_excerpts"] = [
                    excerpt for excerpt in op["evidence_excerpts"]
                    if evidence([excerpt], diary_text)
                    or any(evidence([excerpt], text) for text in archived.values())
                ]
            required = key in (
                "added_facts",
                "updated_facts",
                "added_memories",
                "updated_memories",
            )
            if key in ("added_facts", "updated_facts"):
                if key == "updated_facts" and facts.get(op["fact_id"], {}).get(
                    "named_resident"
                ):
                    errors.append("named_resident_update_forbidden")
                if (
                    key == "updated_facts"
                    and facts.get(op["fact_id"], {}).get("kind") == "底线"
                    and op["kind"] != "底线"
                ):
                    errors.append("boundary_kind_changed")
                statement = op["statement"]
                user_name = MEMORY_USER_NAMES[language]
                starts_with_user = (
                    re.match(r"^The user\b", statement) is not None
                    if language == "en"
                    else statement.startswith(user_name)
                )
                if not starts_with_user:
                    errors.append("statement_must_start_user")
                if obsolete_words(op["statement"]):
                    errors.append("obsolete_words")
                size = len(op["statement"].strip())
                if size > prose_validation_limit(150, language):
                    limit = prose_character_limit(150, language)
                    if accept_long_statement:
                        warnings.append("fact_statement_long")
                    else:
                        errors.append(
                            localized_text(
                                language,
                                f"说法有 {size} 个字，超过 150 个字；删掉过去的经过和不再要紧的细节",
                                f"The statement has {size} characters, over the {limit}-character limit. Remove old steps and details that no longer matter.",
                                f"記述は{size}文字で上限{limit}文字を超えている。過去の経過や不要な詳細を削る。",
                            )
                        )
                for k in ["expected_end_on"]:
                    if op.get(k):
                        try:
                            day(op[k])
                        except ValueError:
                            errors.append("invalid_date")
                if op["temporal_class"] == "scheduled" and not op["expected_end_on"]:
                    warnings.append("scheduled_without_end")
                if int(op["block"]) == 3 and COUNT_PATTERN.search(op["statement"]):
                    warnings.append("counts_in_relationship")
                if key == "added_facts":
                    if new_ids.count(op["temp_id"]) != 1:
                        errors.append("duplicate_temp_id")
                elif op["fact_id"] not in facts or updated.count(op["fact_id"]) != 1:
                    errors.append("invalid_update_id")
            if key == "retired_facts":
                fid = op["fact_id"]
                basis = op["basis"]
                target = op["replaced_by"]
                if facts.get(fid, {}).get("named_resident"):
                    errors.append("named_resident_use_update")
                if facts.get(fid, {}).get("kind") == "底线":
                    if basis not in ("changed_today", "replaced", "duplicate"):
                        errors.append("boundary_retirement_basis")
                    if basis in ("replaced", "duplicate"):
                        replacement = next(
                            (
                                x
                                for x in result["added_facts"]
                                if x["temp_id"] == target
                            ),
                            next(
                                (
                                    x
                                    for x in result["updated_facts"]
                                    if x["fact_id"] == target
                                ),
                                facts.get(target, {}),
                            ),
                        )
                        if replacement.get("kind") != "底线":
                            errors.append("boundary_replacement_kind")
                if (
                    basis == "stale"
                    and fid in facts
                    and reason_mismatch(
                        op["reason"],
                        facts[fid]["topic"] + facts[fid]["statement"],
                        {
                            other: f["topic"] + f["statement"]
                            for other, f in facts.items()
                            if other != fid
                        },
                        language=language,
                    )
                ):
                    errors.append("retire_reason_mismatch")
                if fid not in facts or retired.count(fid) != 1:
                    errors.append("invalid_retired_id")
                if fid in updated:
                    errors.append("update_and_retire")
                if basis in ("changed_today", "replaced") or (
                    basis == "plan_done" and fid not in due
                ):
                    required = True
                fact = facts.get(fid, {})
                if (
                    basis == "plan_done"
                    and fact.get("block") == 3
                    and fact.get("kind") in ("长久", "现状")
                    and fact.get("temporal_class") == "persistent"
                ):
                    errors.append("relationship_practice_done")
                if fact.get("block") == 5:
                    if basis == "stale":
                        errors.append("promise_stale")
                    expired = (
                        facts[fid]["temporal_class"] == "scheduled"
                        and facts[fid].get("expected_end_on")
                        and day(facts[fid]["expected_end_on"]) < day(current)
                    )
                    if basis == "plan_done":
                        required = not expired
                        if required and not op.get("evidence_excerpts"):
                            errors.append("promise_done_no_evidence")
                if basis == "replaced" and (
                    target not in facts
                    and target not in new_ids
                    or target == fid
                    or target in retired
                ):
                    errors.append("invalid_replacement")
                if basis == "duplicate" and (
                    target not in facts or target == fid or target in retired
                ):
                    errors.append("invalid_duplicate_target")
                if basis == "stale" and (
                    fid not in due
                    or facts.get(fid, {}).get("temporal_class") == "persistent"
                ):
                    errors.append("invalid_stale_retirement")
            if key == "reviewed_facts":
                if op["fact_id"] not in due or op["fact_id"] in updated + retired:
                    errors.append("invalid_review_id")
                try:
                    day(op["next_review_after"])
                except ValueError:
                    errors.append("invalid_review_date")
            if key == "added_memories":
                try:
                    if (
                        not date(2025, 1, 1)
                        <= day(op["date_start"])
                        <= day(op["date_end"])
                        <= day(current)
                    ):
                        errors.append("invalid_memory_date")
                except ValueError:
                    errors.append("invalid_memory_date")
                if any(
                    obsolete_words(op[k]) for k in ("title", "happened", "why", "later")
                ):
                    errors.append("obsolete_words")
                duplicate = any(
                    m["date_start"] == op["date_start"]
                    and SequenceMatcher(None, m["title"], op["title"]).ratio() >= 0.6
                    for m in memories.values()
                )
                if duplicate:
                    if accept_duplicate:
                        warnings.append("possible_duplicate_memory")
                    else:
                        errors.append("possible_duplicate_memory")
                if any(
                    COUNT_PATTERN.search(op[k])
                    for k in ("title", "happened", "why", "later")
                ):
                    warnings.append("counts_in_memory")
            if key == "updated_memories":
                if op["memory_id"] not in memories:
                    errors.append("invalid_memory_id")
                if obsolete_words(op["later"]):
                    errors.append("obsolete_words")
            current_firsts = old_firsts = 0
            if key in ("added_facts", "updated_facts"):
                current_firsts = first_time_count(op["statement"], language)
                if key == "updated_facts":
                    old_firsts = first_time_count(
                        facts.get(op["fact_id"], {}).get("statement", ""), language
                    )
            elif key == "added_memories":
                current_firsts = sum(
                    first_time_count(op[k], language)
                    for k in ("title", "happened", "why", "later")
                )
            elif key == "updated_memories":
                current_firsts = first_time_count(op["later"], language)
                old_firsts = first_time_count(
                    memories.get(op["memory_id"], {}).get("later", ""), language
                )
            if current_firsts > old_firsts and not any(
                first_time_count(x, language) for x in op.get("evidence_excerpts", [])
            ):
                errors.append(FIRST_TIME_PROBLEM)
            if required and not op.get("evidence_excerpts"):
                errors.append("evidence_not_in_diary")
            if errors:
                problems[f"{key}[{i}]"] = errors
    if result["source_date"] != iso(current):
        problems["$"] = ["source_date_mismatch"]
    diary_days = max(1, len(included_diary_days or ()))
    memory_limit = MAX_NEW_MEMORIES * diary_days
    if len(result["added_memories"]) > memory_limit:
        problems["added_memories"] = [
            (
                f"added_memories：一天最多新加 2 件回忆，这次交了 {len(result['added_memories'])} 件；相关的合成一件，只留最值得记的"
                if diary_days == 1
                else f"added_memories：这次读了 {diary_days} 天的日记，最多新加 {memory_limit} 件回忆（每天最多 2 件），这次交了 {len(result['added_memories'])} 件；相关的合成一件，只留最值得记的"
            )
        ]
    if result["anniversaries_line"] and obsolete_words(result["anniversaries_line"]):
        problems["anniversaries_line"] = ["obsolete_words"]
    if language == "zh" and reader_user_word(result["anniversaries_line"]):
        problems.setdefault("anniversaries_line", []).append(
            "anniversaries_person_reference"
        )
    for path, op, field, carried, check_person in ledger_text_fields(result, state):
        historical = _premise_evidence(path.split("[", 1)[0], op, premise_parts)
        source = "\n\n".join([diary_text, *historical.values()]) if historical else diary_text
        quote_issues = ledger_quote_issues(op[field], source, carried)
        codes = [p[0] for p in quote_issues]
        if quote_issues:
            problems.quote_issues.setdefault(path, []).extend(
                (code, body) for code, body, _, _ in quote_issues
            )
        if check_person and person_word(op[field]):
            codes.append("person_word")
        if codes:
            problems.setdefault(path, []).extend(codes)
    # An invalid addition must not become a dangling replacement target.
    invalid_new = {
        x["temp_id"]
        for i, x in enumerate(result["added_facts"])
        if f"added_facts[{i}]" in problems
    }
    invalid_new |= {
        x["fact_id"]
        for i, x in enumerate(result["updated_facts"])
        if f"updated_facts[{i}]" in problems
    }
    for i, op in enumerate(result["retired_facts"]):
        if op["replaced_by"] in invalid_new:
            problems.setdefault(f"retired_facts[{i}]", []).append("invalid_replacement")
    from . import layer2_aging as aging

    dropped_mentions = aging.validate_mentions(result, state, diary_text)
    warnings.extend(x["code"] + ":" + x["fact_id"] for x in dropped_mentions)
    return result, problems, warnings


def problem_messages(
    kind,
    result,
    problems,
    *,
    state=None,
    current=None,
    facts=(),
    memories=(),
    timeline=False,
    language="zh",
):
    """Keep diagnostic codes local and give the model concrete repair instructions."""
    messages = []
    known = {f["fact_id"]: f for f in (state or {}).get("facts", [])}
    memory_map = {m["memory_id"]: m for m in memories}
    for key, codes in problems.items():
        named_quotes = set()
        match = re.fullmatch(r"(\w+)\[(\d+)\]", key)
        op = (
            result.get(match[1], [])[int(match[2])]
            if match and kind == "ledger_update"
            else {}
        )
        fid = op.get("fact_id", op.get("memory_id", op.get("temp_id", key)))
        label = f"{key}（{fid}）" if op else key
        for code in codes:
            if language != "zh":
                tr = partial(localized_text, language)
                if code in {"quote_not_in_diary", "quote_darling_reported"}:
                    for found, body in getattr(problems, "quote_issues", {}).get(key, ()):
                        if found != code or (code, body) in named_quotes:
                            continue
                        named_quotes.add((code, body))
                        if code == "quote_not_in_diary":
                            text = tr(
                                "", f"“{body[:20]}” does not occur verbatim in the diary. Copy the actual words or paraphrase without quotation marks.",
                                f"「{body[:20]}」は日記に逐字一致する原文がない。実際の発言を写すか引用符を外して言い換える。",
                            )
                        else:
                            text = tr(
                                "", f"“{body[:20]}” is Rinne reporting the user's words. Remove the quotation marks and preserve the original speaker and attribution.",
                                f"「{body[:20]}」は凜祢がユーザーの発言を伝えた箇所。引用符を外し、実際の話し手と帰属を保つ。",
                            )
                        messages.append(f"{label}: {text}")
                    continue
                if code == "source_date_mismatch":
                    text = tr("", f"Set source_date to {iso(current)}.", f"source_date は {iso(current)} にする。")
                elif code == "line_length":
                    limit = prose_character_limit(memory_limit(memory_map[key], current, timeline=timeline), language)
                    text = tr("", f"Summarize the event within {limit} characters.",
                              f"出来事を{limit}文字以内に要約する。")
                elif code == "wrong_mode":
                    mode = wire_label("mode", memory_mode(memory_map[key], current, timeline=timeline), language)
                    text = tr("", f"Set mode to {mode}.", f"mode を「{mode}」にする。")
                elif code == "block_mismatch":
                    text = tr("", f"Set block to {facts[0]['block']}.", f"block を{facts[0]['block']}にする。")
                elif code == "key_quote_missing":
                    excerpts = " / ".join(q[:20] for q in key_quotes(memory_map[key]))
                    text = tr("", f"Include at least one key original quote: {excerpts}",
                              f"重要な発言の原文を少なくとも一つ引用する：{excerpts}")
                elif code == "retire_reason_mismatch":
                    text = tr("", "Explain why this specific fact no longer holds, or keep it.",
                              "この事実自体が成立しなくなった理由を示す。根拠がなければ保持する。")
                elif code.startswith("speaker_inconsistent:"):
                    text = code.partition(":")[2]
                elif code.startswith("japanese_characters:"):
                    text = japanese_feedback(code.partition(":")[2])
                elif code == FIRST_TIME_PROBLEM:
                    text = content_feedback("statement_first_time", language)
                elif code == MEMORY_FIRST_TIME_PROBLEM:
                    text = content_feedback("memory_first_time", language)
                elif code.startswith(("The statement has ", "記述は")):
                    text = code
                else:
                    text = content_feedback(code, language)
                messages.append(f"{label}: {text}")
                continue
            text = None
            extra = {
                "person_word": "引号外不写‘你’‘我’，凛祢读来会当成在说她自己：指用户写“用户”，指凛祢写凛祢或她；原话放进引号",
                "user_word": f"阅读版不写‘用户’，指 {READER_NAME} 的地方写 {READER_NAME}",
                "anniversaries_person_reference": f"纪念日这行不写‘用户’，指 {READER_NAME} 的地方写 {READER_NAME}",
                "block_length_target": "这一块仍超过超限写短目标，保留锁定行与所有来源，继续按指定最老范围压缩",
                "unchanged_line_modified": "来源未变的锁定旧行须逐字保留，文字、来源和归属都不改",
                "person_he_in_changed_line": "新写行中指人的他改为用户或对应人的名字，不得换人",
                "faded_line_limit_or_date": "变淡的生活行不超过60字，只写到月或旬，保留主题与结果",
                "review_coverage_mismatch": "原意检查没有逐行完成，需重新逐行核对",
            }
            if code in {"quote_not_in_diary", "quote_darling_reported"}:
                for found_code, body in getattr(problems, "quote_issues", {}).get(
                    key, []
                ):
                    identity = (code, _normalize(body))
                    if found_code != code or identity in named_quotes:
                        continue
                    named_quotes.add(identity)
                    if code == "quote_not_in_diary":
                        messages.append(
                            label
                            + f"：引号里的‘{body[:20]}’在日记里找不到一字不差的原文：照日记原字抄，或去掉引号写成转述"
                        )
                    else:
                        messages.append(
                            label
                            + f"：‘{body[:20]}’在日记里是凛祢转述用户的话（日记里的‘我’是凛祢、‘他’是用户），加上引号就成了用户的原话，人称反了：去掉引号写成转述，‘我’写成凛祢"
                        )
                continue
            if code == "retire_reason_mismatch":
                other = reason_mismatch(
                    op["reason"],
                    known[fid]["topic"] + known[fid]["statement"],
                    {
                        key: f["topic"] + f["statement"]
                        for key, f in known.items()
                        if key != fid
                    },
                    language=language,
                )
                messages.append(
                    f"{fid} 的退役理由说的像是 {other} 那条：理由要说这一条自己为什么不再成立；不是这一条要退役，就别退它"
                )
                continue
            if code == "key_quote_missing":
                messages.append(
                    label
                    + "：‘为什么记’里点名的关键原话至少留一句，原字、带引号："
                    + "、".join(q[:20] for q in key_quotes(memory_map[key]))
                )
                continue
            if code in extra or code.startswith("speaker_inconsistent:"):
                messages.append(label + "：" + extra.get(code, code.partition(":")[2]))
                continue
            if code == "obsolete_words":
                if kind == "ledger_update":
                    fields = (
                        [
                            op[k]
                            for k in ("statement", "title", "happened", "why", "later")
                            if k in op
                        ]
                        if op
                        else [result.get(key, "")]
                    )
                elif kind == "memory_lines":
                    fields = [
                        x["text"] for x in result["lines"] if x["memory_id"] == key
                    ]
                else:
                    fields = [result["lines"][int(match[2])]["text"]]
                words = list(
                    dict.fromkeys(w for field in fields for w in obsolete_words(field))
                )
                text = (
                    f"{label}里有会过时的词"
                    + "、".join("“" + w + "”" for w in words)
                    + "；改成具体的日子或几月几旬（引号里的原话除外）"
                )
            elif code == "evidence_not_in_diary":
                excerpts = op.get("evidence_excerpts", [])
                text = (
                    f"证据“{excerpts[0][:20]}”在日记里找不到原文；照日记一字不改地复制"
                    if excerpts
                    else "没有可核对的证据；附上至少五个字、与日记原文一致的证据"
                )
            elif code == "statement_must_start_user":
                text = f"说法要以“{MEMORY_USER_NAMES[language]}”开头"
            elif code == "named_resident_update_forbidden":
                text = (
                    f"{fid} 是带〔常驻〕的行，不能更新。把它从 updated_facts 里拿掉；"
                    "日记里相关的新内容另加一条新事实，这行被提到就列进 mentioned_facts。"
                )
            elif code in ("invalid_update_id", "invalid_retired_id"):
                exists = fid in known and known[fid]["status"] == "current"
                text = (
                    f"{fid} 这次出现了不止一次；一条事实一天只能更新一次，也不能又更新又退役"
                    if exists
                    else f"{fid} 不在【底账目录】里；只能更新、退役或复查目录里现有的条目"
                )
            elif code == "invalid_memory_id":
                text = f"{fid} 不在【回忆】里；只能更新【回忆】里现有的回忆"
            elif code in ("update_and_retire", "duplicate_temp_id"):
                text = f"{fid} 这次出现了不止一次；一条事实一天只能更新一次，也不能又更新又退役"
            elif code in ("invalid_replacement", "invalid_duplicate_target"):
                text = f"{fid} 的 replaced_by 要写取代它的那一条：现有条目的编号，或这次新加的 temp_id（如 new1），而且那一条这次没有被退役"
            elif code == "invalid_stale_retirement":
                text = (
                    f"{fid} 是长期有效的事实，不能用 stale；没有新的变化就保留"
                    if known.get(fid, {}).get("temporal_class") == "persistent"
                    else f"{fid} 不在【该复查的旧事实】里，不能用 stale"
                )
            elif code == "relationship_practice_done":
                text = f"{fid} 是长期相处方式，履行一次仍然有效；再次照做列进 mentioned_facts，明确取消才用 changed_today"
            elif code == "promise_stale":
                text = f"{fid} 是块 5 的计划或约定，不能因为很久没提就退役；做到了用 plan_done 并附日记原文，取消了用 changed_today，都没有就保留"
            elif code == "promise_done_no_evidence":
                text = f"{fid} 是块 5 的计划或约定，用 plan_done 退役要附写着做到了的日记原文；只做到一部分就更新成只剩没做到的部分"
            elif code == "invalid_review_id":
                handled = fid in {
                    x["fact_id"]
                    for k in ("updated_facts", "retired_facts")
                    for x in result[k]
                }
                text = (
                    f"{fid} 这次已经更新或退役了，不要再写进 reviewed_facts"
                    if handled
                    else f"{fid} 不在【该复查的旧事实】里；只能复查队列里的条目"
                )
            elif code in ("invalid_date", "invalid_review_date"):
                text = f"{fid} 的日子不是有效日期；按 YYYY-MM-DD 填写真实存在的日子"
            elif code == "source_date_mismatch":
                text = f"source_date 应该是 {iso(current)}，与【今天】保持一致"
            elif code == "invalid_memory_date":
                text = "回忆的日子不对：date_start 不能晚于 date_end，date_end 不能晚于【今天】，也不能早于 2025-01-01"
            elif code == "possible_duplicate_memory":
                old = next(
                    (
                        m
                        for m in (state or {}).get("memories", [])
                        if m["status"] == "current"
                        and m["date_start"] == op["date_start"]
                        and SequenceMatcher(None, m["title"], op["title"]).ratio()
                        >= 0.6
                    ),
                    None,
                )
                text = (
                    f"和已有的回忆 {old['memory_id']}（{old['title']}）像是同一件事；同一件事不要新加，有后续照第五节处理"
                    if old
                    else "像是已有的回忆；同一件事不要新加，有后续照第五节处理"
                )
            elif code == "line_length":
                row = next(x for x in result["lines"] if x["memory_id"] == key)
                size = len(DATE_PREFIX.sub("", row["text"].strip()))
                limit = memory_limit(memory_map[key], current, timeline=timeline)
                detail = (
                    "写成一句总括，不写原话" if timeline else "核心和关键的原话留着"
                )
                text = (
                    f"{key}：句子有 {size} 个字，超过 {limit} 个字；{detail}"
                    if size
                    else f"{key}：句子是空的；写出这件事的核心"
                )
            elif code.startswith("background_line_overlength:"):
                limit = code.rsplit(":", 1)[1]
                text = f"第 {int(match[2]) + 1} 行超过 {limit} 个字，改写成一句总括，保留条件和例外"
            elif code.startswith("promise_agreement_date:"):
                dates = code.split(":", 1)[1]
                text = (
                    f"第 {int(match[2]) + 1} 行缺少与来源相符的说定日。请写上：{dates}"
                )
            elif code == "memory_multiple_sentences":
                text = f"{key}：改写成一行、一个句子"
            elif code == "memory_direct_quote":
                text = f"{key}：只写谁对谁做了什么，不写原话"
            elif code == "precise_body_date":
                text = (
                    f"{key}：正文里的几月几日或几号改成旬；允许名单中的纪念日原样保留"
                )
            elif code == "precise_clock":
                text = (
                    f"{key}：删去钟点"
                    if timeline
                    else f"{key}：删去几点几分，改成零点过后这类大概钟点"
                )
            elif code == "he_word_requires_subject_review":
                text = f"{key}：核对说话人，把指用户的他改成用户，不要把别人改成用户"
            elif code == "nontransient_unmentioned":
                text = f"第 {int(match[2]) + 1} 行有没再提，但来源事实没有transient；去掉这处注明，事实内容保留"
            elif code == "merge_group_not_reduced":
                text = "指定要合并的一组仍占太多行：必须比旧行数少，每个指定编号仍要引用，规矩不能丢"
            elif code == "merge_group_missing_sources":
                text = "指定合并组有事实编号没在任何新行的来源中；补回每条规矩及其编号，不能用omitted代替"
            elif code == "memory_id_missing_or_duplicate":
                count = sum(x["memory_id"] == key for x in result["lines"])
                text = f"少了 {key}" if count == 0 else f"{key} 交了不止一次"
            elif code == "wrong_mode":
                text = f"{key} 的模式应该是“{memory_mode(memory_map[key], current, timeline=timeline)}”"
            elif code == "unexpected_memory_id":
                invalid = sorted(
                    {x["memory_id"] for x in result["lines"]} - memory_map.keys()
                )
                text = (
                    "、".join(invalid)
                    + " 不在【要写的回忆】里；只交要求的编号，每件一次"
                )
            elif code == "fact_coverage_mismatch":
                ids = {f["fact_id"] for f in facts}
                used = {
                    fid for row in result["lines"] for fid in row["source_fact_ids"]
                }
                omitted = {row["fact_id"] for row in result["omitted"]}
                messages.extend(
                    f"{fid} 没有被任何一行引用，也不在 omitted 里；写进某一行，或者放进 omitted 并写明理由"
                    for fid in sorted(ids - used - omitted)
                )
                messages.extend(
                    f"{fid} 不是这一块的现役事实，不能引用，也不能放进 omitted"
                    for fid in sorted((used | omitted) - ids)
                )
                continue
            elif code == "id_in_text":
                text = f"第 {int(match[2]) + 1} 行里写了编号；编号只写在依据里"
            elif code == "duplicate_lines":
                seen = {}
                for i, row in enumerate(result["lines"], 1):
                    value = clean(row["text"])
                    if value in seen:
                        messages.append(
                            f"第 {i} 行和第 {seen[value]} 行完全一样；合成一行"
                        )
                    else:
                        seen[value] = i
                continue
            elif code == "block_mismatch":
                text = f"block 应该是 {facts[0]['block']}"
            # Existing spec-defined Chinese messages already contain details.
            if text is None:
                text = (
                    code
                    if re.search(r"[\u4e00-\u9fff]", code)
                    else f"{label} 不符合这一项的要求；按任务说明修正后重新提交"
                )
            messages.append(text if text.startswith(label) else f"{label}：{text}")
    return messages


def _repair_task(task, result, problems, *, kind="ledger_update", **context):
    lines = problem_messages(kind, result, problems, **context)
    tr = partial(localized_text, context.get("language", "zh"))
    return (
        task
        + tr("\n\n【上一次提交的内容】\n", "\n\n【Previous submission】\n", "\n\n【前回の提出内容】\n")
        + json.dumps(wire_values(result, context.get("language", "zh")), ensure_ascii=False)
        + tr("\n\n【上一次提交的问题】\n", "\n\n【Issues in the previous submission】\n", "\n\n【前回の提出の問題】\n")
        + "\n".join(f"{i}. {text}" for i, text in enumerate(lines, 1))
        + tr("\n\n请重新提交完整的结果：改正这些问题，没有问题的部分照旧。",
             "\n\nResubmit the complete result with these corrections. Preserve everything else.",
             "\n\n指摘された箇所を直し、他は保ったまま、結果の全体を再提出する。")
    )


def _ledger_operation_id(row):
    if isinstance(row, dict):
        for key in ("fact_id", "memory_id", "temp_id"):
            if isinstance(row.get(key), str) and row[key]:
                return row[key]
    return None


def _call_ledger_packet(
    caller, system, task, directory, definition, audit, rejected_ids
):
    result, rejected = degradation.recover_packet(
        caller,
        "ledger_update",
        system,
        task,
        directory,
        list_keys=OP_KEYS,
        definition=definition,
        inspect_result=False,
    )
    for key, index, row, code in rejected:
        item = _ledger_operation_id(row)
        if item is None and key not in ("added_facts", "added_memories"):
            raise runtime.Layer2RuntimeError("v2_ledger_format_operation_unidentified")
        if item is not None:
            rejected_ids[item] = code
        degradation.note(audit, "ledger_update", [item or f"{key}[{index}]"], code)
    if not rejected_ids:
        return result
    result = copy.deepcopy(result)
    for key in OP_KEYS:
        kept = []
        for row in result[key]:
            item = _ledger_operation_id(row)
            code = rejected_ids.get(item)
            if code is None and row.get("replaced_by") in rejected_ids:
                code = "replacement_update_rejected"
                rejected_ids[item] = code
            if code is None:
                kept.append(row)
            else:
                degradation.note(audit, "ledger_update", [item], code)
        result[key] = kept
    validate_schema("ledger_update", result, definition=definition or schema("ledger_update", language=getattr(caller, "language", "zh")))
    return result


def call_ledger_update(
    state,
    current,
    diary_text,
    caller,
    examples_text,
    run_dir,
    manual_changes=(),
    *,
    included_diary_days=None,
):
    run_dir = Path(run_dir)
    language = normalize_reply_language(getattr(caller, "language", None))
    diary_days = max(1, len(included_diary_days or ()))
    memory_limit = MAX_NEW_MEMORIES * diary_days
    definition = ledger_update_schema(diary_days, language=language) if diary_days >= 2 else None
    format_audit, format_rejected_ids = {}, {}
    from .layer2_promise_premises import premise_diary_parts

    reviews = _premise_reviews(state, current)
    queue = review_queue(state, current, premise_reviews=reviews)
    reviews = {f["fact_id"]: reviews[f["fact_id"]] for f in queue if f["fact_id"] in reviews}
    archived = premise_diary_parts(reviews)
    if hasattr(caller, "set_evidence_source"):
        caller.set_evidence_source("\n\n".join(
            [diary_text, *(text for parts in archived.values() for text in parts.values())]
        ))
    attempts_before = _attempt_count(caller)
    save_json(run_dir / "review_due.json", [f["fact_id"] for f in queue])
    task = ledger_task(
        state, current, diary_text, queue, manual_changes, premise_reviews=reviews,
        language=language,
    )
    started = time.monotonic()
    result = _call_ledger_packet(
        caller,
        prompt("ledger_update", examples_text, language=language),
        task,
        run_dir / "ledger_update/attempts",
        definition,
        format_audit,
        format_rejected_ids,
    )
    prepared, issues, warnings = validate_ledger_update(
        result,
        state,
        current,
        diary_text,
        queue,
        included_diary_days=included_diary_days,
        premise_parts=archived,
        language=language,
    )
    from . import layer2_aging as aging

    review_cache, change_audit = {}, dict(rounds=[], rejected=[])
    aging.update_reviews(
        prepared, state, issues, caller, run_dir, review_cache, change_audit
    )
    new_check_hits = dict(
        first_time=sum(FIRST_TIME_PROBLEM in x for x in issues.values()),
        extra_memories=max(0, len(prepared["added_memories"]) - memory_limit),
        long_statement=sum(
            any(x.startswith(("说法有 ", "The statement has ", "記述は")) for x in errors) for errors in issues.values()
        ),
        promise_stale=sum("promise_stale" in x for x in issues.values()),
        promise_done_no_evidence=sum(
            "promise_done_no_evidence" in x for x in issues.values()
        ),
    )
    retire_reason_mismatch_initial_ids = [
        prepared["retired_facts"][int(path.split("[")[1][:-1])]["fact_id"]
        for path, codes in issues.items()
        if "retire_reason_mismatch" in codes
    ]
    initial_issues = copy.deepcopy(issues)
    rule_metrics = {
        code + "_initial": sum(errors.count(code) for errors in issues.values())
        for code in QUOTE_CODES
    }
    retried = bool(issues)
    anchored_prepared = copy.deepcopy(prepared)
    if issues:
        result = _call_ledger_packet(
            caller,
            prompt("ledger_update", examples_text, language=language),
            _repair_task(task, result, issues, state=state, current=current, language=language),
            run_dir / "ledger_update/content_retry/attempts",
            definition,
            format_audit,
            format_rejected_ids,
        )
        prepared, issues, warnings = validate_ledger_update(
            result,
            state,
            current,
            diary_text,
            queue,
            included_diary_days=included_diary_days,
            accept_duplicate=True,
            accept_long_statement=True,
            premise_parts=archived,
            language=language,
        )
    if retried:
        repair_paths = {
            p for p, errors in issues.items() if errors and set(errors) <= QUOTE_CODES
        }
        repair_before = copy.deepcopy(issues)
        if repair_paths:
            # Validate the raw retry again: prepared evidence has already been
            # filtered and may intentionally be empty for an invalid operation.
            repaired_raw = copy.deepcopy(result)
            for path, op, field, carried, _ in ledger_text_fields(repaired_raw, state):
                if path in repair_paths:
                    op[field] = repair_ledger_quotes(op[field], diary_text, carried)
            prepared, issues, warnings = validate_ledger_update(
                repaired_raw,
                state,
                current,
                diary_text,
                queue,
                included_diary_days=included_diary_days,
                accept_duplicate=True,
                accept_long_statement=True,
                premise_parts=archived,
                language=language,
            )
        kept = []
        kept_paths = set()
        for path, errors in list(issues.items()):
            if (
                path in repair_paths
                and set(errors) == {"person_word"}
                and path.startswith(("added_facts[", "updated_facts["))
            ):
                op_key, index = path[:-1].split("[")
                op = prepared[op_key][int(index)]
                kept.append(op.get("fact_id", op.get("temp_id")))
                kept_paths.add(path)
                del issues[path]
        rule_metrics["person_word_kept"] = len(kept)
        rule_metrics["person_word_kept_ids"] = kept
        warnings.extend(["person_word_kept"] * len(kept))
        for code in QUOTE_CODES:
            rule_metrics[code + "_repaired"] = sum(
                errors.count(code)
                for path, errors in repair_before.items()
                if path in repair_paths
                and code not in issues.get(path, [])
                and not (code == "person_word" and path in kept_paths)
            )
        from .layer2_limits import restore_valid_operations

        restored = restore_valid_operations(
            prepared,
            anchored_prepared,
            aging.restoration_issues(
                initial_issues, anchored_prepared, prepared, state
            ),
            OP_KEYS,
        )
        for key, index in restored:
            row = prepared[key][index]
            if (
                _ledger_operation_id(row) in format_rejected_ids
                or row.get("replaced_by") in format_rejected_ids
            ):
                issues[f"{key}[{index}]"] = ["replacement_update_rejected"]
            else:
                issues.pop(f"{key}[{index}]", None)
        aging.update_reviews(
            prepared, state, issues, caller, run_dir, review_cache, change_audit
        )
    invalid_targets = {
        op["fact_id"]
        for i, op in enumerate(prepared["updated_facts"])
        if f"updated_facts[{i}]" in issues
    }
    for i, op in enumerate(prepared["retired_facts"]):
        if op["replaced_by"] in invalid_targets:
            issues.setdefault(f"retired_facts[{i}]", []).append(
                "replacement_update_rejected"
            )
    for code in QUOTE_CODES:
        rule_metrics[code + "_dropped"] = sum(
            errors.count(code) for errors in issues.values()
        )
    resident_dropped_ids = [
        op["fact_id"]
        for i, op in enumerate(prepared["updated_facts"])
        if "named_resident_update_forbidden" in issues.get(f"updated_facts[{i}]", ())
    ]
    rule_metrics["named_resident_update_dropped"] = len(resident_dropped_ids)
    rule_metrics["named_resident_update_dropped_ids"] = resident_dropped_ids
    retire_reason_mismatch_unaccepted_ids = [
        prepared["retired_facts"][int(path.split("[")[1][:-1])]["fact_id"]
        for path, codes in issues.items()
        if "retire_reason_mismatch" in codes
    ]
    filtered = copy.deepcopy(prepared)
    for key in OP_KEYS:
        filtered[key] = [
            op
            for i, op in enumerate(prepared[key])
            if f"{key}[{i}]" not in issues and "$" not in issues
        ]
    if len(filtered["added_memories"]) > memory_limit:
        retained_indices = [
            i
            for i in range(len(prepared["added_memories"]))
            if f"added_memories[{i}]" not in issues
        ]
        for i in retained_indices[memory_limit:]:
            issues[f"added_memories[{i}]"] = ["extra_memories_dropped"]
        filtered["added_memories"] = filtered["added_memories"][:memory_limit]
        warnings.append("extra_memories_dropped")
    if "anniversaries_line" in issues or "$" in issues:
        filtered["anniversaries_line"] = ""
    validation = dict(
        initial_issues=initial_issues,
        dropped=issues,
        warnings=warnings,
        content_retry=retried,
        named_resident_update_dropped_ids=resident_dropped_ids,
    )
    if format_audit:
        validation["format_degraded"] = format_audit["degraded"]
    if change_audit.get("degraded"):
        validation["fact_change_review_degraded"] = change_audit["degraded"]
    save_json(run_dir / "validation.json", validation)
    save_json(run_dir / "ledger_update/applied.json", filtered)
    metrics = dict(
        api_attempt_count=1 + int(retried),
        review_due_ids=[fact["fact_id"] for fact in queue],
        content_retry=retried,
        model_ops={k: len(prepared[k]) for k in OP_KEYS},
        applied_ops={k: len(filtered[k]) for k in OP_KEYS},
        dropped_ops=sum(k not in {"$", "added_memories"} for k in issues),
        warnings=len(warnings),
        new_check_hits=new_check_hits,
        reason_mismatch_initial_ids=retire_reason_mismatch_initial_ids,
        reason_mismatch_unaccepted_ids=retire_reason_mismatch_unaccepted_ids,
        reason_mismatch_initial=len(retire_reason_mismatch_initial_ids),
        reason_mismatch_unaccepted=len(retire_reason_mismatch_unaccepted_ids),
        rule_metrics=rule_metrics,
        elapsed_wall_seconds=time.monotonic() - started,
        change_review=change_audit,
        mention_dropped=[x for x in warnings if x.startswith("mention_")],
    )
    metrics.update(format_audit)
    diary_parts = split_diary_days(diary_text, current, included_diary_days)
    metrics["changed_fact_ids"] = apply_ledger_update(
        state, filtered, current, queue, diary_parts=diary_parts, premise_parts=archived
    )
    metrics["rule_metrics"]["evidence_date_corrected"] = state["last_update"][
        "counts"
    ].get("evidence_date_corrected", 0)
    if attempts_before is not None:
        metrics["api_attempt_count"] = _attempt_count(caller) - attempts_before
    clamped = state["last_update"]["counts"].get("review_clamped", 0)
    if clamped:
        metrics["warnings"] += clamped
        warnings.extend(["review_date_clamped"] * clamped)
        save_json(run_dir / "validation.json", validation)
    return filtered, metrics


def split_diary_days(text, current, included_days=None):
    if len(included_days or ()) <= 1:
        return {iso(current): text}
    parts = re.split(r"【日记日期】(\d{4}-\d{2}-\d{2})", text)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)} or {
        iso(current): text
    }


def evidence_entries(excerpts, current, diary_parts):
    groups = {}
    corrected = 0
    for excerpt in excerpts:
        dates = [
            d for d, text in (diary_parts or {}).items() if evidence([excerpt], text)
        ]
        d = max(dates) if dates else iso(current)
        groups.setdefault(d, []).append(excerpt)
        corrected += int(d != iso(current))
    if not groups:
        groups[iso(current)] = []
    return [_evidence_entry(d, items) for d, items in sorted(groups.items())], corrected


def apply_ledger_update(state, result, current, queue, *, diary_parts=None, premise_parts=None):
    d = iso(current)
    facts = {f["fact_id"]: f for f in state["facts"]}
    memories = {m["memory_id"]: m for m in state["memories"]}
    temps = {}
    date_corrected = 0

    def attach(item, op, *, new=False, archived=None):
        nonlocal date_corrected
        parts = {**archived, **(diary_parts or {})} if archived else diary_parts
        entries, count = evidence_entries(op["evidence_excerpts"], d, parts)
        date_corrected += count
        item["evidence_history"].extend(entries)
        dates = [entry["source_date"] for entry in entries]
        item["source_dates"] = sorted(
            set(([] if new else item["source_dates"]) + dates)
        )
        return entries

    for op in result["added_facts"]:
        fid = next_id("fct", d, state["facts"], "fact_id")
        temps[op["temp_id"]] = fid
        f = _blank_fact(
            fid,
            op["block"],
            op["topic"],
            op["statement"],
            d,
            temporal_class=op["temporal_class"],
            expected=op["expected_end_on"],
            kind=op["kind"],
        )
        attach(f, op, new=True)
        if f["block"] == 5:
            f["promise_statement_source"] = "diary"
            if ensure_promise_agreement_day(f):
                f["promise_agreed_on_source"] = "diary"
        state["facts"].append(f)
        facts[fid] = f
    handled = set()
    for op in result["updated_facts"]:
        f = facts[op["fact_id"]]
        handled.add(f["fact_id"])
        archived = _premise_evidence("updated_facts", op, premise_parts)
        old_block = f["block"]
        wording_changed = clean(f["statement"]) != clean(op["statement"])
        ensure_promise_agreement_day(f)
        f["previous_statements"].append(
            dict(statement=f["statement"], until=d, reason=op["reason"])
        )
        for key in ("statement", "topic", "temporal_class", "kind"):
            f[key] = op[key]
        f.update(
            block=int(op["block"]),
            expected_end_on=op["expected_end_on"] or None,
            last_updated_on=d,
        )
        from .layer2_aging import clear_review

        clear_review(f)
        f["review_after"] = review_date(f["temporal_class"], d, f["expected_end_on"])
        entries = attach(f, op, archived=archived)
        if f["block"] == 5:
            diary_dates = [
                entry["source_date"] for entry in entries
                if (diary_parts is None and not archived and entry["evidence_excerpts"])
                or evidence(entry["evidence_excerpts"], (diary_parts or {}).get(entry["source_date"], ""))
            ]
            f["promise_statement_source"] = "diary" if diary_dates else "editorial"
            new_plan = old_block != 5 and not f.get("promise_agreed_on")
            new_terms = wording_changed and op["reason"].startswith(promise_dates.NEW_AGREEMENT_PREFIXES)
            if diary_dates and (new_plan or new_terms):
                f.update(promise_agreed_on=max(diary_dates), promise_agreed_on_source="diary")
            else:
                for entry in entries:
                    entry["promise_progress"] = True
    for op in result["retired_facts"]:
        f = facts[op["fact_id"]]
        handled.add(f["fact_id"])
        target = temps.get(op["replaced_by"], op["replaced_by"]) or None
        _retire(f, d, op["basis"], op["reason"], target)
        if op["evidence_excerpts"]:
            attach(f, op, archived=_premise_evidence("retired_facts", op, premise_parts))
        if target in facts and f["fact_id"] not in facts[target]["supersedes_fact_ids"]:
            facts[target]["supersedes_fact_ids"].append(f["fact_id"])
    clamped = 0
    for op in result.get("mentioned_facts", []):
        fact = facts[op["fact_id"]]
        fact["mentioned_on"] = sorted(set(fact.get("mentioned_on", [])) | {d})
        fact["evidence_history"].append(
            _evidence_entry(d, op["evidence_excerpts"], "mention")
        )
        if fact.get("anchor_review", {}).get("decision") == "fade" or fact.get(
            "anchor_review", {}
        ).get("faded_on"):
            from .layer2_aging import clear_review

            clear_review(fact)
    for op in result["reviewed_facts"]:
        f = facts[op["fact_id"]]
        handled.add(f["fact_id"])
        requested = day(op["next_review_after"])
        bounded = max(
            day(d) + timedelta(days=7), min(day(d) + timedelta(days=120), requested)
        )
        clamped += int(requested != bounded)
        f["review_after"] = bounded.isoformat()
        f["notes"].append(f"{d} 复查保留：{op['reason']}")
    for old in queue:
        if old["fact_id"] not in handled:
            f = facts[old["fact_id"]]
            f["review_after"] = (day(d) + timedelta(days=14)).isoformat()
            f["notes"].append(d + " 复查没有处理")
    for op in result["added_memories"]:
        mid = next_id("mem", op["date_start"], state["memories"], "memory_id")
        m = _blank_memory(
            mid,
            op["date_start"],
            op["date_end"],
            op["title"],
            op["happened"],
            op["why"],
            op["later"],
            d,
        )
        attach(m, op, new=True)
        state["memories"].append(m)
    for op in result["updated_memories"]:
        m = memories[op["memory_id"]]
        m["previous_versions"].append(dict(field="later", text=m["later"], until=d))
        if (
            m.get("manual_base") is not None
            or m.get("line_mode") == "manual"
            or m.get("origin") == "manual"
        ):
            m["manual_base"] = memory_source(m)["happened"]
            m["manual_later"] = op["later"]
        m.update(later=op["later"], updated_on=d, line_stale=True)
        attach(m, op)
    if (
        result["anniversaries_line"]
        and result["anniversaries_line"] != state["anniversaries"]["line"]
    ):
        a = state["anniversaries"]
        a["previous"].append(dict(line=a["line"], until=d))
        a.update(line=result["anniversaries_line"], origin="daily", updated_on=d)
    state["last_update"] = dict(
        source_date=d,
        run_kind="daily",
        counts={
            **{k: len(result[k]) for k in OP_KEYS},
            "review_clamped": clamped,
            "evidence_date_corrected": date_corrected,
        },
    )
    return [*temps.values(), *(op["fact_id"] for op in result["updated_facts"])]


def discard_legacy_memory_targets(state):
    for memory in state.get("memories", []):
        memory.pop("compression_target", None)


def memory_mode(memory, current, *, timeline=False):
    if timeline:
        return "近"
    age = (day(current) - day(memory["date_end"])).days
    return "近" if age <= 7 else "远"


ANNIVERSARY_DATE = re.compile(r"(?:(?:\d{4}年)?\d{1,2}月\d{1,2}日|\b" + EN_MEMORY_DATE_PATTERN + r"\b)")


def anniversary_memory(memory, state):
    text = state.get("anniversaries", {}).get("line", "")
    return any(
        promise_dates.written_date(stamp, point.year) == point
        for stamp in ANNIVERSARY_DATE.findall(text)
        for point in (day(memory["date_start"]), day(memory["date_end"]))
    )


def record_retention(memory, decision, reason, current, *, kind, stage, preview=False):
    if decision not in ("keep", "diary_only") or not reason.strip():
        raise ValueError("retention_requires_reason")
    record = dict(
        decision=decision,
        reason=reason,
        decided_on=iso(current),
        kind=kind,
        stage=stage,
    )
    memory["retention"] = record
    memory.setdefault("retention_history", []).append(copy.deepcopy(record))
    if not preview and decision == "diary_only":
        memory["status"] = "diary_only"
        memory.setdefault("diary_only_on", iso(current))


def retention_protected(memory, state):
    return memory.get("retention", {}).get("decision") == "keep"


def memory_display_date(memory, state, current, language="zh"):
    if memory_mode(memory, current) == "近" or anniversary_memory(memory, state):
        return date_label(memory["date_start"], memory["date_end"], current, language)
    left = ten_day(memory["date_start"], current)
    right = ten_day(memory["date_end"], current)
    return left if left == right else left + "到" + right


def memory_limit(memory, current, *, timeline=False):
    if timeline:
        from .layer2_timeline import LINE_LIMIT

        return LINE_LIMIT
    if re.search(r"第[一二三四五六七八九十百0-9]+期", memory["title"]):
        return 60
    if memory_mode(memory, current, timeline=timeline) == "近":
        return 150
    return 60


CLOCK = re.compile(
    r"(?:[零〇一二两三四五六七八九十百0-9]+点(?:过)?[零〇一二两三四五六七八九十百0-9]+分|[0-2]?\d:[0-5]\d)"
)
COUNTED_HOUR = re.compile(
    r"(?:上午|下午|傍晚|晚上|凌晨|夜里)?(?:[一二两三四五六七八九十零〇]+|\d{1,2})点(?:半|钟|过|整|[，。；]|$)"
)
BODY_DATE = re.compile(
    r"(?:(?:\d{4}|[二零〇一三四五六七八九]+)年)?[一二三四五六七八九十0-9]+月[一二三四五六七八九十0-9]+[日号]"
)


def has_unallowed_body_date(text, statements=()):
    return any(
        not (
            text[: match.start()].endswith("生日")
            and re.fullmatch(r"\d{1,2}月\d{1,2}日", match[0])
            and any(match[0] in source for source in statements)
        )
        for match in BODY_DATE.finditer(text)
    )


def named_resident_row(fact_id, statement, *, warnings=None, strict=False):
    text = fallback_line_text(statement) if strict else statement
    problems = []
    if len(text) > BACKGROUND_LINE_MAX:
        problems.append(f"named_resident_line_too_long:{fact_id}")
    precise_date = (
        has_unallowed_body_date(text, (statement,))
        if strict
        else BODY_DATE.search(text) or re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
    )
    if precise_date:
        problems.append(f"named_resident_precise_date:{fact_id}")
    if strict and problems:
        raise runtime.Layer2RuntimeError(problems[0])
    if warnings is not None:
        warnings.extend(problems)
    return dict(text=text, source_ids=[fact_id])


def memory_text_errors(text, memory, current, anniversaries="", *, timeline=False, language="zh"):
    errors = []
    limit = prose_validation_limit(memory_limit(memory, current, timeline=timeline), language)
    if not text or len(text) > limit:
        errors.append("line_length")
    if CLOCK.search(text) or (timeline and COUNTED_HOUR.search(text)):
        errors.append("precise_clock")
    if timeline:
        if "\n" in text or re.search(r"[。！？!?]", text.rstrip("。！？!?")):
            errors.append("memory_multiple_sentences")
        if quote_spans(text):
            errors.append("memory_direct_quote")
    if (language != "zh" or memory_mode(memory, current, timeline=timeline) != "近") and any(
        not anniversary_body_date(match.group(), anniversaries)
        for match in BODY_DATE.finditer(text)
    ):
        errors.append("precise_body_date")
    if language == "en" and any(
        written not in promise_dates.written_dates(anniversaries)
        for written in re.findall(r"\b" + EN_MEMORY_DATE_PATTERN + r"\b", text)
    ) and "precise_body_date" not in errors:
        errors.append("precise_body_date")
    return errors


def memories_to_write(state, current, *, language="zh"):
    return [
        m["memory_id"]
        for m in sorted(
            state["memories"], key=lambda m: (m["date_start"], m["memory_id"])
        )
        if m["status"] == "current"
        and (
            not m.get("reading_line")
            or m.get("line_stale")
            or m.get("line_mode") != memory_mode(m, current)
            or memory_text_errors(
                m.get("reading_line") or "",
                m,
                current,
                state.get("anniversaries", {}).get("line", ""),
                language=language,
            )
        )
    ]


def memory_task(memories, current, anniversaries="", *, timeline=False, language="zh"):
    tr = partial(localized_text, language)
    empty = tr("（无）", "(none)", "（なし）")
    parts = [
        tr(f"【今天】{iso(current)}", f"【Today】{date_label(current, current, current, language)}",
           f"【今日】{date_label(current, current, current, language)}"),
        tr(f"【要写的回忆】共 {len(memories)} 件。", f"【Memories to write】{len(memories)} items.",
           f"【書く思い出】全{len(memories)}件。"),
        tr("【正文可保留几号的纪念日】", "【Special dates allowed as exact dates】", "【本文に月日を書ける記念日】") + anniversaries,
    ]
    for m in map(memory_source, memories):
        mode = memory_mode(m, current, timeline=timeline)
        parts.append(
            "\n".join(
                [
                    tr("编号：", "ID: ", "番号：") + m["memory_id"],
                    tr("模式：", "Mode: ", "モード：") + wire_label("mode", mode, language),
                    tr("字数上限：", "Character limit: ", "文字数上限：") + str(prose_character_limit(memory_limit(m, current, timeline=timeline), language)),
                    tr("日期：", "Dates: ", "日付：")
                    + (
                        m["date_start"] + ("～" + m["date_end"] if m["date_start"] != m["date_end"] else "")
                        if language == "zh" else date_label(m["date_start"], m["date_end"], current, language)
                    ),
                    tr("标题：", "Title: ", "題名：") + clean(m["title"]),
                    tr("那天：", "What happened: ", "その日：") + clean(m["happened"]),
                    tr("为什么记：", "Why it matters: ", "覚えておく理由：") + clean(m["why"]),
                    tr("后来：", "What followed: ", "その後：") + (clean(m["later"]) or empty),
                    *(
                        [tr("锚点理由：", "Anchor reason: ", "記憶の手がかりの理由：") + m["retention"]["reason"]]
                        if (not timeline or mode == "近")
                        and m.get("retention", {}).get("reason", "").strip()
                        else []
                    ),
                    tr("现在的句子：", "Current sentence: ", "現在の文：")
                    + (clean(m["reading_line"]) if m["reading_line"] else empty),
                ]
            )
        )
    return "\n\n".join(parts)


def check_memory_lines(result, memories, current, anniversaries="", *, timeline=False, language="zh"):
    validate_schema("memory_lines", result, definition=schema("memory_lines", language=language))
    expected = {m["memory_id"]: m for m in memories}
    actual = Counter(x["memory_id"] for x in result["lines"])
    issues = {}
    valid = {}
    warnings = []
    for mid, m in expected.items():
        m = memory_source(m)
        rows = [x for x in result["lines"] if x["memory_id"] == mid]
        errors = []
        if actual[mid] != 1:
            errors.append("memory_id_missing_or_duplicate")
        else:
            x = rows[0]
            text = x["text"].strip()
            stripped = memory_reading_prefix(text)[1]
            if text != stripped:
                warnings.append("date_prefix_removed")
            text = stripped
            if x["mode"] != memory_mode(m, current, timeline=timeline):
                errors.append("wrong_mode")
            errors.extend(
                memory_text_errors(text, m, current, anniversaries, timeline=timeline, language=language)
            )
            if obsolete_words(text):
                errors.append("obsolete_words")
            if first_time_count(text, language) and not any(
                first_time_count(m.get(k) or "", language)
                for k in ("title", "happened", "why", "later", "reading_line")
            ):
                errors.append(MEMORY_FIRST_TIME_PROBLEM)
            if language == "zh" and reader_user_word(QUOTED.sub("", text)):
                errors.append("user_word")
            if person_word(text):
                errors.append("person_word")
            if not timeline:
                key_problem = key_quote_check(text, m, current)
                if key_problem == "key_quote_missing":
                    errors.append(key_problem)
                elif key_problem:
                    warnings.append(key_problem)
            if HE_WORD.search(text):
                warnings.append("he_word")
            if COUNT_PATTERN.search(text):
                warnings.append("counts_in_memory")
            if not errors:
                valid[mid] = text
        if errors:
            issues[mid] = errors
    if any(mid not in expected for mid in actual):
        issues = {mid: ["unexpected_memory_id"] for mid in expected}
        valid = {}
    return valid, issues, warnings


def call_memory_lines(state, current, memory_ids, caller, examples_text, run_dir):
    timeline = bool(state.get("memory_timeline_version"))
    if timeline:
        from .layer2_timeline import VERSION, review, review_retry_reason
    attempts_before = _attempt_count(caller)
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    by_id = {m["memory_id"]: m for m in state["memories"]}
    for mid in memory_ids:
        memory = by_id[mid]
        if memory.get("manual_base") is None and (
            memory.get("line_mode") == "manual" or memory.get("origin") == "manual"
        ):
            memory["manual_base"] = memory.get("reading_line") or memory["happened"]
    selected = sorted(
        [by_id[mid] for mid in memory_ids if by_id[mid]["status"] == "current"],
        key=lambda m: (m["date_start"], m["memory_id"]),
    )
    metrics = dict(
        requested=len(selected),
        written=0,
        faded=0,
        fallback=0,
        api_attempt_count=0,
        warnings=[],
        first_time_hits=0,
        rule_metrics=dict(
            line_quotes_stripped=0,
            key_quote_missing_initial=0,
            key_quote_missing_kept_old=0,
            key_quote_too_long=0,
            person_word=0,
            user_word=0,
        ),
    )
    for i in range(0, len(selected), 10):
        batch = selected[i : i + 10]
        pending = batch
        accepted = {}
        japanese_fallback = {}
        issues = {}
        result = None
        for retry in range(2):
            if not pending:
                break
            language = normalize_reply_language(getattr(caller, "language", None))
            task = memory_task(
                pending,
                current,
                state.get("anniversaries", {}).get("line", ""),
                timeline=timeline,
                language=language,
            )
            if retry:
                task += localized_text(language, "\n\n【上一次的问题】\n",
                                       "\n\n【Previous issues】\n", "\n\n【前回の問題】\n") + "\n".join(
                    problem_messages(
                        "memory_lines",
                        result,
                        issues,
                        memories=pending,
                        current=current,
                        timeline=timeline,
                        language=language,
                    )
                )
            try:
                metrics["api_attempt_count"] += 1
                result = caller.call(
                    "memory_lines",
                    prompt("memory_lines", "" if timeline else examples_text, language=language),
                    task,
                    Path(run_dir)
                    / "memory_lines"
                    / f"batch_{i // 10 + 1:02d}"
                    / f"pass_{retry + 1}"
                    / "attempts",
                )
                memory_map = {m["memory_id"]: memory_source(m) for m in pending}
                for row in result["lines"] if not timeline else ():
                    if row["memory_id"] in memory_map:
                        source = memory_map[row["memory_id"]]
                        source_text = "\n".join(
                            source.get(k) or ""
                            for k in (
                                "title",
                                "happened",
                                "why",
                                "later",
                                "manual_base",
                            )
                        )
                        row["text"], count = strip_line_quotes(row["text"], source_text)
                        metrics["rule_metrics"]["line_quotes_stripped"] += count
                valid, issues, warnings = check_memory_lines(
                    result,
                    pending,
                    current,
                    state.get("anniversaries", {}).get("line", ""),
                    timeline=timeline,
                    language=language,
                )
                if retry and issues:
                    for mid, reasons in list(issues.items()):
                        if reasons == ["precise_body_date"]:
                            original = next(
                                row
                                for row in result["lines"]
                                if row["memory_id"] == mid
                            )
                            fixed = copy.deepcopy(original)
                            fixed["text"] = coarse_temporal(
                                fixed["text"],
                                current,
                                anniversaries=state.get("anniversaries", {}).get(
                                    "line", ""
                                ),
                            )
                            memory = next(m for m in pending if m["memory_id"] == mid)
                            repaired, still_bad, _ = check_memory_lines(
                                dict(
                                    schema_version=result["schema_version"],
                                    lines=[fixed],
                                ),
                                [memory],
                                current,
                                state.get("anniversaries", {}).get("line", ""),
                                timeline=timeline,
                                language=language,
                            )
                            if not still_bad:
                                valid.update(repaired)
                                del issues[mid]
                                metrics.setdefault("date_repairs", []).append(
                                    dict(
                                        memory_id=mid,
                                        before=original["text"],
                                        after=fixed["text"],
                                    )
                                )
                if timeline:
                    proposed = {
                        m["memory_id"]: m for m in pending if m["memory_id"] in valid
                    }
                    failures = review(
                        [(m, valid[mid]) for mid, m in proposed.items()],
                        "一句",
                        caller,
                        Path(run_dir)
                        / "memory_lines"
                        / f"batch_{i // 10 + 1:02d}"
                        / f"pass_{retry + 1}"
                        / "review",
                    )
                    for mid, reason in failures.items():
                        if language == "zh":
                            issues[mid] = ["原意不合：" + reason]
                        else:
                            issues[mid] = [
                                "speaker_inconsistent:" + review_retry_reason(reason, language)
                            ]
                        del valid[mid]
                for mid, text in list(valid.items()):
                    if chars := introduced_characters(language, (text,)):
                        if retry:
                            retained_japanese_characters("background/memory_lines", chars)
                            warnings.append("japanese_characters_retained:" + chars)
                        else:
                            japanese_fallback[mid] = valid.pop(mid)
                            issues[mid] = ["japanese_characters:" + chars]
                accepted.update(valid)
                for code in ("person_word", "user_word"):
                    metrics["rule_metrics"][code] += sum(
                        errors.count(code) for errors in issues.values()
                    )
                metrics["rule_metrics"]["key_quote_too_long"] += warnings.count(
                    "key_quote_too_long"
                )
                if not retry:
                    metrics["rule_metrics"]["key_quote_missing_initial"] += sum(
                        "key_quote_missing" in errors for errors in issues.values()
                    )
                metrics["warnings"].extend(warnings)
                save_json(
                    Path(run_dir)
                    / "memory_lines"
                    / f"batch_{i // 10 + 1:02d}"
                    / f"pass_{retry + 1}"
                    / "validation.json",
                    dict(issues=issues, warnings=warnings),
                )
                if not retry:
                    metrics["first_time_hits"] += sum(
                        MEMORY_FIRST_TIME_PROBLEM in x for x in issues.values()
                    )
                pending = [m for m in pending if m["memory_id"] not in valid]
            except Exception as exc:
                if getattr(exc, "fatal_trial", False):
                    raise
                metrics["warnings"].append("memory_call_failed")
                break
        for mid, text in japanese_fallback.items():
            if mid not in accepted:
                chars = introduced_characters(language, (text,))
                retained_japanese_characters("background/memory_lines", chars)
                metrics["warnings"].append("japanese_characters_retained:" + chars)
                accepted[mid] = text
        for m in batch:
            mid = m["memory_id"]
            if mid in accepted:
                previous = m.get("reading_line")
                mode = memory_mode(m, current, timeline=timeline)
                if previous:
                    m["previous_versions"].append(
                        dict(field="reading_line", text=previous, until=iso(current))
                    )
                if timeline:
                    m["reading_line_version"] = VERSION
                    m.pop("timeline_shortened_on", None)
                    metrics.setdefault("shortened_ids", []).append(mid)
                elif mode == "远" and m.get("faded_on") is None:
                    m["faded_on"] = iso(current)
                    metrics["faded"] += 1
                m.update(
                    reading_line=accepted[mid],
                    line_mode=mode,
                    line_written_on=iso(current),
                    line_stale=False,
                )
                m.pop("timeline_fallback_line", None)
                metrics["written"] += 1
            else:
                if timeline:
                    metrics.setdefault("fallback_ids", []).append(mid)
                if timeline and m.get("origin") == "background_event":
                    from .layer2_timeline import background_event_fallback

                    language = normalize_reply_language(getattr(caller, "language", None))
                    m.update(
                        reading_line=background_event_fallback(
                            m, current, language=language
                        ) or None,
                        line_mode="近",
                    )
                elif m["reading_line"] is None:
                    m.update(
                        reading_line=fallback_memory_text(m["title"]), line_mode="近"
                    )
                if "key_quote_missing" in issues.get(mid, []):
                    metrics["rule_metrics"]["key_quote_missing_kept_old"] += 1
                m["line_stale"] = True
                metrics["fallback"] += 1
                metrics["warnings"].append("memory_line_fallback")
                with (Path(run_dir) / "run.log").open("a", encoding="utf8") as log:
                    log.write(
                        json.dumps(
                            {
                                "memory_id": mid,
                                "issues": issues.get(mid, ["call_failed"]),
                                "kept_original": True,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
    if attempts_before is not None:
        metrics["api_attempt_count"] = _attempt_count(caller) - attempts_before
    return metrics


RETIRE_LABELS = {
    "changed_today": ("结束了", "Ended", "終了"),
    "replaced": ("被取代", "Replaced", "差し替え"),
    "plan_done": ("做完了或日子已过", "Completed or the date has passed", "完了または期日を過ぎた"),
    "duplicate": ("重复", "Duplicate", "重複"),
    "stale": ("过了时效", "No longer current", "有効期間を過ぎた"),
    "manual_removed": ("用户亲手删掉", "Removed by the user", "ユーザーが削除"),
    "row_rewrite": ("逐条收起", "Archived row by row", "行ごとに保管"),
}


def block_changes(before, state, block, current, old_hints, *, verbatim_ids=(), language="zh"):
    tr = partial(localized_text, language)
    previous = {f["fact_id"]: f for f in before["facts"]}
    now = {f["fact_id"]: f for f in state["facts"]}
    changes = []
    hints = {}
    for fid, f in now.items():
        old = previous.get(fid)
        here = f["status"] == "current" and f["block"] == block
        was = old and old["status"] == "current" and old["block"] == block
        if here:
            hints[fid] = fact_hints(f, current, language)
        if fid in verbatim_ids:
            continue
        if here:
            if not old:
                changes.append(tr(f"新加：{fid}（{f['topic']}）", f"Added: {fid} ({f['topic']})", f"追加：{fid}（{f['topic']}）"))
            elif old["block"] != block:
                changes.append(tr(f"移进这一块：{fid}（{f['topic']}，从块{old['block']}）", f"Moved in: {fid} ({f['topic']}, from block {old['block']})", f"この欄へ移動：{fid}（{f['topic']}、第{old['block']}欄から）"))
            elif old != f and any(
                old.get(k) != f.get(k)
                for k in (
                    "statement",
                    "topic",
                    "temporal_class",
                    "status",
                    "expected_end_on",
                )
            ):
                changes.append(
                    tr(f"更新：{fid}（{f['topic']}）；原来的说法：{old['statement']}", f"Updated: {fid} ({f['topic']}). Prior statement: {old['statement']}", f"更新：{fid}（{f['topic']}）。前の記述：{old['statement']}")
                )
            if hints[fid] != old_hints.get(fid, "") and hints[fid]:
                changes.append(tr(f"提示有变化：{fid}（{f['topic']}）：{hints[fid]}", f"Hint changed: {fid} ({f['topic']}): {hints[fid]}", f"ヒントが変化：{fid}（{f['topic']}）：{hints[fid]}"))
        if was and not here:
            if f["status"] == "current":
                changes.append(tr(f"移出这一块：{fid}（{f['topic']}，移到块{f['block']}）", f"Moved out: {fid} ({f['topic']}, to block {f['block']})", f"この欄から移動：{fid}（{f['topic']}、第{f['block']}欄へ）"))
            else:
                retirement = f["retired"] or {}
                basis = retirement.get("basis", "")
                label = tr(*RETIRE_LABELS.get(basis, (basis, basis, basis)))
                reason = retirement.get("reason", "")
                topic = f["topic"]
                changes.append(tr(
                    f"退役：{fid}（{topic}）；理由：{label}：{reason}",
                    f"Retired: {fid} ({topic}). Reason: {label}: {reason}",
                    f"取り下げ：{fid}（{topic}）。理由：{label}：{reason}",
                ))
    return changes, hints


def promise_agreement_day(fact):
    return promise_dates.agreement_day(fact)


def ensure_promise_agreement_day(fact):
    return promise_dates.ensure_agreement_day(fact)


def mark_promise_editorial(fact):
    if fact["block"] == 5 and not fact.get("named_resident"):
        ensure_promise_agreement_day(fact)
        fact["promise_statement_source"] = "editorial"


def _backfill_promise_dates(state):
    for fact in state["facts"]:
        if fact["status"] == "current":
            ensure_promise_agreement_day(fact)


def _ledger_promise_date_hint(fact, language="zh"):
    if fact["block"] != 5 or not (stamp := promise_agreement_day(fact)):
        return ""
    label = stamp if language == "zh" else format_memory_date(
        day(stamp), language, with_year=True
    )
    if promise_dates.agreement_is_estimated(fact):
        if _original_promise_dates(fact):
            return ""
        return localized_text(language, f"〔说定日估计：最晚{stamp}〕",
                              f"〔Estimated agreement date: by {label}〕", f"〔推定合意日：遅くとも{label}〕")
    return localized_text(language, f"〔说定日：{stamp}〕",
                          f"〔Agreement date: {label}〕", f"〔合意日：{label}〕")


def _promise_date_labels(facts, current, language="zh"):
    labels = {}
    for fact in facts:
        if alternatives := _original_promise_dates(fact):
            labels[fact["fact_id"]] = alternatives
        elif stamp := promise_agreement_day(fact):
            labels[fact["fact_id"]] = (date_label(stamp, stamp, current, language),)
    return labels


def _original_promise_dates(fact):
    if promise_dates.editorial_statement(fact) or promise_dates.agreement_is_estimated(fact):
        return tuple(dict.fromkeys(promise_dates.written_dates(QUOTED.sub(" ", fact["statement"]))))
    return ()


def _missing_promise_dates(text, source_ids, date_labels, current):
    required = {label for fid in source_ids for label in date_labels.get(fid, ())}
    if not required:
        return []
    year = day(current).year

    dates = {promise_dates.written_date(label, year)
             for label in promise_dates.written_dates(QUOTED.sub(" ", text))} - {None}
    return [] if dates.intersection(promise_dates.written_date(label, year) for label in required) else sorted(required)


def _complete_promise_date(text, fact, label, language="zh"):
    if _original_promise_dates(fact):
        return fallback_line_text(fact["statement"])
    if promise_dates.agreement_is_estimated(fact):
        verb = "说好" if fact.get("kind") == "约定" else "提过"
        en_verb = "agreed" if fact.get("kind") == "约定" else "mentioned"
        ja_verb = "合意済み" if fact.get("kind") == "约定" else "言及済み"
        return localized_text(language, f"到{label}已经{verb}：{text}",
                              f"By {label} ({en_verb}): {text}", f"{label}までに{ja_verb}：{text}")
    return label + localized_text(language, "：", ": ", "：") + text


def _with_promise_dates(
    lines, date_labels, current, verbatim_ids, facts_by_id, *, locked_ids=None, language="zh"
):
    completed = []
    for row in lines:
        sources = row["source_ids"]
        if verbatim_ids.intersection(sources) or (
            locked_ids is not None and not locked_ids.issuperset(sources)
        ):
            completed.append(row)
            continue
        if not any(
            _missing_promise_dates(row["text"], [fid], date_labels, current)
            for fid in sources
        ):
            completed.append(row)
            continue
        if len(sources) == 1:
            repaired = [dict(row)]
        else:
            repaired = [
                dict(
                    text=fallback_line_text(facts_by_id[fid]["statement"]),
                    source_ids=[fid],
                    promise_date_split_from=list(sources),
                )
                for fid in dict.fromkeys(sources)
            ]
        for item in repaired:
            fid = item["source_ids"][0]
            if _missing_promise_dates(item["text"], [fid], date_labels, current):
                item["text"] = _complete_promise_date(
                    item["text"], facts_by_id[fid], date_labels[fid][0], language
                )
        # Count the added bullets and line breaks as well as the added text.
        old_size = len(row["text"]) + 3 - row.get("promise_date_extra_chars", 0)
        new_size = sum(len(item["text"]) + 3 for item in repaired)
        extra = max(0, new_size - old_size)
        # Carry the original size forward proportionally when splitting a row.
        consumed = 0
        for item in repaired:
            previous = consumed * extra // new_size
            consumed += len(item["text"]) + 3
            item["promise_date_extra_chars"] = consumed * extra // new_size - previous
        completed.extend(repaired)
    lines[:] = completed


def _promise_date_hint(fact, labels, language="zh"):
    values = labels.get(fact["fact_id"])
    if not values:
        return ""
    if _original_promise_dates(fact):
        return localized_text(language, "原文日期任选其一：", "Use one original date: ", "原文の日付から一つ選ぶ：") + "、".join(values)
    if promise_dates.agreement_is_estimated(fact):
        return localized_text(language, "说定日估计：最晚", "Estimated agreement date: by ", "推定合意日：遅くとも") + values[0]
    return localized_text(language, "说定日：", "Agreement date: ", "合意日：") + values[0]


def _fact_kind_hint(kind, language):
    labels = {
        "底线": ("hard boundary", "厳守事項"),
        "长久": ("enduring", "長期"),
        "约定": ("agreement", "約束"),
        "现状": ("current", "現状"),
        "一次": ("one-off", "一度限り"),
    }
    english, japanese = labels.get(kind, (kind, kind))
    return localized_text(language, f"种类：{kind}", f"Kind: {english}", f"種別：{japanese}")


def block_task(block, facts, old_lines, changes, hints, current, full, *, language="zh"):
    tr = partial(localized_text, language)
    agreement_labels = _promise_date_labels(facts, current, language) if block == 5 else {}
    rows = [
        "｜".join(
            [
                f["fact_id"],
                f["topic"],
                clean(f["statement"]),
                hints.get(f["fact_id"], "")
                + (
                    tr("；锚点判断：", "; Anchor assessment: ", "；記憶の手がかり判定：")
                    + f["anchor_review"].get("kind", "")
                    + "："
                    + f["anchor_review"]["reason"]
                    if f.get("anchor_review", {}).get("decision") == "keep"
                    and f["anchor_review"].get("reason", "").strip()
                    else ""
                )
                + ("；" + date_hint if (date_hint := _promise_date_hint(f, agreement_labels, language)) else ""),
            ]
        )
        for f in sorted(facts, key=lambda f: (f["topic"], f["fact_id"]))
    ]
    old = (
        tr("无，从头写这一块。", "None. Write this block from scratch.", "なし。最初からこの欄を書く。")
        if full
        else tr(f"共 {len(old_lines)} 行。每行：行号｜内容〔依据〕\n", f"{len(old_lines)} lines: line number｜text〔sources〕\n", f"全{len(old_lines)}行：行番号｜内容〔出典〕\n")
        + "\n".join(
            f"L{i}｜{clean(line['text'])}〔" + "、".join(line["source_ids"]) + "〕"
            for i, line in enumerate(old_lines, 1)
        )
    )
    return "\n\n".join(
        [
            tr(f"【今天】{iso(current)}", f"【Today】{date_label(current, current, current, language)}", f"【今日】{date_label(current, current, current, language)}"),
            tr(f"【这一块】块{block}：{BLOCK_TITLES[block]}", f"【This block】Block {block}: {block_title(block, language)}", f"【この欄】第{block}欄：{block_title(block, language)}"),
            tr(f"【这一块的事实】共 {len(facts)} 条。每行：编号｜主题｜说法｜提示\n", f"【Facts for this block】{len(facts)} facts: ID｜topic｜statement｜hints\n", f"【この欄の事実】全{len(facts)}件：番号｜テーマ｜記述｜ヒント\n")
            + "\n".join(rows),
            tr("【旧版】", "【Previous version】", "【前回版】") + old,
            tr("【这次的变化】\n", "【Changes this time】\n", "【今回の変更】\n") + ("\n".join(changes) or tr("（无）", "(none)", "（なし）")),
        ]
    )


_RECORD_WORDS = re.compile(r"亲手补")
_RENDER_FLAGS = {
    "age_word": re.compile(r"16岁|十六岁"),
    "kinship_word": re.compile(r"凛祢妈"),
    "duplicated_darling": re.compile(r"用户有用户"),
    "zan_word": re.compile(r"咱"),
    "unclear_reference": re.compile(r"^\s*此后|这个蓝图|这个分数"),
}


def render_flags(text):
    flags = [key for key, pattern in _RENDER_FLAGS.items() if pattern.search(text)]
    if _RECORD_WORDS.search(text):
        flags.append("record_provenance")
    return flags


BACKGROUND_LINE_MAX = 80


def background_line_limit(block, sources, recent_ids):
    return (
        100
        if (
            block == 5
            or any(f["fact_id"] in recent_ids for f in sources)
            or (block == 3 and any(f.get("kind") in ("底线", "约定") for f in sources))
        )
        else BACKGROUND_LINE_MAX
    )


def check_block(
    result, block, facts, *, recent_ids=None, allow_overlength=False, current=None, language="zh"
):
    validate_schema("block_render", result, definition=schema("block_render", language=language))
    errors = {}
    warnings = []
    ids = {f["fact_id"] for f in facts}
    agreement_labels = (
        _promise_date_labels(facts, current, language) if block == 5 and current else {}
    )
    if result["block"] != str(block):
        errors["block"] = ["block_mismatch"]
    used = set()
    texts = []
    for i, line in enumerate(result["lines"]):
        text = clean(line["text"])
        texts.append(text)
        row_ids = set(line["source_fact_ids"])
        if agreement_labels and (
            missing := _missing_promise_dates(text, row_ids, agreement_labels, current)
        ):
            errors.setdefault(f"lines[{i}]", []).append(
                "promise_agreement_date:" + "、".join(missing)
            )
        if recent_ids is not None and used & row_ids:
            errors.setdefault(f"lines[{i}]", []).append("fact_repeated_across_lines")
        used.update(row_ids)
        if obsolete_words(text):
            errors.setdefault(f"lines[{i}]", []).append("obsolete_words")
        if re.search(r"[a-z]{2,6}-\d{8}-\d{3}|manual-[0-9a-f]{16}", text):
            errors.setdefault(f"lines[{i}]", []).append("id_in_text")
        if "没再提" in text and not any(
            f["fact_id"] in line["source_fact_ids"]
            and f["temporal_class"] == "transient"
            for f in facts
        ):
            errors.setdefault(f"lines[{i}]", []).append("nontransient_unmentioned")
        if language == "zh" and reader_user_word(QUOTED.sub("", text)):
            errors.setdefault(f"lines[{i}]", []).append("user_word")
        if person_word(text):
            errors.setdefault(f"lines[{i}]", []).append("person_word")
        if HE_WORD.search(text):
            warnings.append("he_word")
        if block == 3 and COUNT_PATTERN.search(text):
            warnings.append("counts_in_relationship")
        if len(text) > 140:
            warnings.append("long_line")
        warnings.extend(render_flags(text))
        if recent_ids is not None and block in (1, 2, 3, 5):
            sources = [f for f in facts if f["fact_id"] in line["source_fact_ids"]]
            base_limit = background_line_limit(block, sources, recent_ids)
            if len(text) > prose_validation_limit(base_limit, language):
                limit = prose_character_limit(base_limit, language)
                if allow_overlength:
                    warnings.append(f"background_line_overlength:{i + 1}:{limit}")
                else:
                    errors.setdefault(f"lines[{i}]", []).append(
                        f"background_line_overlength:{limit}"
                    )
    omitted = {x["fact_id"] for x in result["omitted"]}
    if used | omitted != ids or not used <= ids or not omitted <= ids:
        errors["coverage"] = ["fact_coverage_mismatch"]
    if len(texts) != len(set(texts)):
        errors["lines"] = ["duplicate_lines"]
    if len(omitted) > 2:
        warnings.append("many_omitted")
    if used & omitted:
        warnings.append("used_and_omitted")
    return errors, warnings


def fallback_block(facts, old_lines, changed_ids):
    ids = {f["fact_id"] for f in facts}
    lines = [
        copy.deepcopy(x)
        for x in old_lines
        if set(x["source_ids"]) <= ids and not set(x["source_ids"]) & changed_ids
    ]
    referenced = {fid for x in lines for fid in x["source_ids"]}
    for f in facts:
        if f["fact_id"] not in referenced:
            lines.append(
                dict(
                    text=fallback_line_text(f["statement"]),
                    source_ids=[f["fact_id"]],
                )
            )
    return lines


def _call_block_render(
    state,
    before,
    projection,
    block,
    current,
    caller,
    examples_text,
    run_dir,
    manual_changed=False,
    force_full=False,
    allowed_change_ids=None,
    merge_groups=(),
    verbatim_ids=(),
):
    from . import layer2_limits as limits
    from . import layer2_timeline as timeline

    language = normalize_reply_language(getattr(caller, "language", None))
    attempts_before = _attempt_count(caller)
    old = _projection_map(projection).get(block, {})
    facts = limits.visible_facts(state, block, current)
    resident_warnings = []
    resident_rows = {
        f["fact_id"]: named_resident_row(
            f["fact_id"], f["statement"], warnings=resident_warnings
        )
        for f in facts
        if f.get("named_resident")
    }
    resident_ids = set(resident_rows)
    old_lines = old.get("lines", [])
    if resident_rows:
        exact_lines = []
        for row in old_lines:
            if resident_ids.intersection(row["source_ids"]):
                exact_lines.extend(
                    resident_rows.pop(fid)
                    for fid in row["source_ids"]
                    if fid in resident_rows
                )
            else:
                exact_lines.append(row)
        old_lines = exact_lines + list(resident_rows.values())
    changes, hints = block_changes(
        before,
        state,
        block,
        current,
        old.get("hint_snapshot", {}),
        verbatim_ids=verbatim_ids,
        language=language,
    )
    decision33 = bool(state.get("memory_timeline_version"))
    recent_ids = None
    newly_aged = set()
    if decision33 and block in (1, 2, 3, 5):
        by_id = {f["fact_id"]: f for f in state["facts"]}
        mentions = {
            f["fact_id"]: timeline.last_fact_mention(
                f, current, by_id, include_edits=False
            )
            for f in facts
        }
        recent_ids = {
            fid
            for fid, stamp in mentions.items()
            if timeline._age(current, stamp) < timeline.EVENT_DAYS
        }
        for fact in facts:
            fid = fact["fact_id"]
            parts = [hints.get(fid, ""), _fact_kind_hint(fact.get("kind", ""), language)]
            if fid in recent_ids:
                parts.append(localized_text(language, "最近提到", "Mentioned recently", "直近に言及"))
            hints[fid] = "；".join(part for part in parts if part)
        previous_day = state.get("as_of_date")
        if (
            previous_day
            and day(previous_day) < day(current)
            and old.get("rendered_on") != iso(current)
        ):
            split_groups = {}
            for row in old_lines:
                if original_sources := row.get("promise_date_split_from"):
                    split_groups.setdefault(tuple(original_sources), set()).update(
                        row["source_ids"]
                    )
            for row in old_lines:
                ids = set(row["source_ids"])
                original_sources = tuple(row.get("promise_date_split_from", ()))
                if original_sources and split_groups[original_sources] == set(original_sources):
                    # A local split must not advance the old row's aging date.
                    ids = split_groups[original_sources]
                if (
                    ids
                    and ids <= mentions.keys()
                    and not (ids & recent_ids)
                    and any(
                        timeline._age(previous_day, mentions[fid]) < timeline.EVENT_DAYS
                        for fid in ids
                    )
                ):
                    newly_aged.update(ids - resident_ids)
        if newly_aged:
            changes.append(localized_text(language, "已满十天，改成一句总括：",
                                          "Now ten days old: summarize in one sentence: ",
                                          "10日経過、一文に要約：") + "、".join(sorted(newly_aged)))
    display = {f["fact_id"]: limits.display_policy(f, current)[0] for f in facts}
    verbatim_ids = (set(verbatim_ids) & display.keys()) | resident_ids
    agreement_labels = _promise_date_labels(facts, current, language) if block == 5 else {}
    ledger_label = localized_text(language, "账本", "Ledger: ", "台帳：")
    review_facts = [
        dict(f, statement=f"{f['statement']}（{ledger_label}{_promise_date_hint(f, agreement_labels, language)}）")
        if f["fact_id"] in agreement_labels
        else f
        for f in facts
    ]
    previous_display = old.get("display_snapshot", {})
    policy_changed = {
        fid
        for fid, mode in display.items()
        if mode != previous_display.get(fid, "full")
    }
    faded_limit = BACKGROUND_LINE_MAX if decision33 else 60
    facts_by_id = {f["fact_id"]: f for f in facts}
    for row in old_lines:
        faded = {fid for fid in row["source_ids"] if display.get(fid) == "faded"}
        repaired = "promise_date_extra_chars" in row
        if faded and not repaired and (
            len(row["text"]) > faded_limit
            or has_unallowed_body_date(
                row["text"],
                [
                    facts_by_id[fid]["statement"]
                    for fid in row["source_ids"]
                    if fid in facts_by_id
                ],
            )
        ):
            policy_changed.update(faded)
    if policy_changed or set(previous_display) - set(display):
        changes.append(localized_text(language, "显示分档发生变化", "The display tier changed.", "表示区分が変わった。"))
    full = (
        force_full
        or not old.get("lines")
        or projection.get("schema_version") != PROJECTION_VERSION
    )
    metadata = dict(
        block=block,
        title=BLOCK_TITLES[block],
        lines=[],
        omitted=[],
        rendered_on=iso(current),
        render_mode="full" if full else "rewrite",
        hint_snapshot=hints,
        display_snapshot=display,
        shortening_unchanged=limits.shortening_records(state, old),
        needs_rerender=False,
    )
    if not facts:
        return metadata, dict(
            mode="unchanged", lines=0, omitted=0, warnings=[], api_attempt_count=0
        )
    requested = set(allowed_change_ids or ()) & display.keys()
    if (
        not full
        and not changes
        and not manual_changed
        and not old.get("needs_rerender")
        and hints == old.get("hint_snapshot", {})
        and not state.get("length_request")
        and not policy_changed
        and not requested
        and old_lines == old.get("lines", [])
        and not any(set(row["source_ids"]) - set(display) for row in old_lines)
    ):
        output = copy.deepcopy(old)
        if agreement_labels:
            _with_promise_dates(
                output["lines"], agreement_labels, current, verbatim_ids, facts_by_id, language=language
            )
        output["render_mode"] = "unchanged"
        output["shortening_unchanged"] = limits.shortening_records(state, old)
        return output, dict(
            mode="unchanged",
            lines=len(output["lines"]),
            omitted=len(output.get("omitted", [])),
            warnings=resident_warnings,
            api_attempt_count=0,
        )
    allowed = requested | policy_changed | newly_aged
    allowed |= {fid for group in merge_groups for fid in group}
    fixed = limits.unchanged_ids(before, facts) - allowed
    fixed.update(verbatim_ids)
    locked = [
        copy.deepcopy(row)
        for row in old_lines
        if set(row["source_ids"]) <= set(display)
        and row["source_ids"]
        and set(row["source_ids"]) <= fixed
    ]
    locked_ids = {fid for row in locked for fid in row["source_ids"]}
    editable = [f for f in facts if f["fact_id"] not in locked_ids]
    editable_ids = {f["fact_id"] for f in editable}
    editable_old = [
        row
        for row in old_lines
        if row not in locked and set(row["source_ids"]) & editable_ids
    ]
    task = block_task(block, editable, editable_old, changes, hints, current, full, language=language)
    tr = partial(localized_text, language)
    task += tr(
        "\n【局部回答】只返回输入事实对应的新行；未交给你的旧行由程序拼回，不要输出它们。",
        "\n【Partial answer】Return new lines for the facts provided. The program restores other old lines.",
        "\n【部分回答】提示された事実に対応する新しい行だけを返す。提示されていない行はプログラムが戻す。",
    )
    task += (
        tr("\n【显示要求】所有输入事实必须引用；行长按最近提到和种类核对：",
           "\n【Display requirements】Cite all input facts. Check length against recency and kind: ",
           "\n【表示要件】全入力事実を参照し、直近の言及と種別で行長を確認する：")
        if decision33
        else tr("\n【显示要求】所有输入事实必须引用；faded行不超过60字，只写月或旬：",
                "\n【Display requirements】Cite all input facts. Faded lines use at most 180 characters, with dates limited to the month or part of the month: ",
                "\n【表示要件】全入力事実を参照する。faded は60文字以内、日付は月か旬まで：")
    ) + json.dumps({fid: display[fid] for fid in editable_ids}, ensure_ascii=False)
    if state.get("length_request"):
        task += tr("\n【超限写短】保持原意及全部来源，尽量写短：",
                   "\n【Shorten to fit】Preserve meaning and all sources. Use as few characters as possible: ",
                   "\n【上限に合わせて短縮】原意と全出典を保ち、なるべく短くする：") + json.dumps(
            state["length_request"], ensure_ascii=False
        )
    save_json(
        Path(run_dir) / "blocks" / str(block) / "selection.json",
        dict(
            editable_ids=sorted(editable_ids),
            locked_ids=sorted(locked_ids),
            reasons=dict(
                allowed=sorted(allowed),
                changed=sorted(set(display) - limits.unchanged_ids(before, facts)),
            ),
        ),
    )
    if not editable:
        if agreement_labels:
            _with_promise_dates(locked, agreement_labels, current, verbatim_ids, facts_by_id, language=language)
        metadata["lines"] = locked
        return metadata, dict(
            mode="unchanged",
            lines=len(locked),
            omitted=0,
            warnings=resident_warnings,
            api_attempt_count=0,
        )
    if merge_groups:
        task += (
            tr("\n【要合并的一组】每组的事实合成比旧版更少的行，每个编号仍须作为来源，原规矩逐条保留：\n",
               "\n【Groups to merge】Use fewer lines for each group and cite each ID. Preserve every original rule.\n",
               "\n【統合する組】各組を以前より少ない行にまとめ、各番号を参照し、元のルールをすべて残す。\n")
            + json.dumps(merge_groups, ensure_ascii=False)
        )
    warnings = []
    attempts = 0
    rule_metrics = dict(line_quotes_stripped=0, person_word=0, user_word=0)
    fallback_codes = set()
    japanese_fallback = None
    for retry in range(2):
        try:
            attempts += 1
            value = caller.call(
                "block_render",
                prompt("block_render", "" if decision33 else examples_text, language=language),
                task,
                Path(run_dir)
                / "blocks"
                / str(block)
                / f"pass_{retry + 1}"
                / "attempts",
            )
            fact_map = {f["fact_id"]: f for f in editable}
            for row in value["lines"]:
                source = "\n".join(
                    fact_map[fid]["statement"]
                    for fid in row["source_fact_ids"]
                    if fid in fact_map
                )
                row["text"], count = strip_line_quotes(
                    _background_row_text(row["text"], language), source
                )
                rule_metrics["line_quotes_stripped"] += count
            problems, warnings = check_block(
                value,
                block,
                editable,
                recent_ids=recent_ids,
                allow_overlength=bool(retry),
                current=current,
                language=language,
            )
            for code in ("person_word", "user_word"):
                rule_metrics[code] += sum(
                    errors.count(code) for errors in problems.values()
                )
            if not problems:
                value["lines"] = limits.splice_rewritten_rows(
                    old_lines, locked, value["lines"]
                )
                problems.update(
                    limits.check_daily_block(
                        value, facts, old_lines, locked, current, decision33=decision33
                    )
                )
            request = state.get("length_request")
            if (
                request
                and request["block"] == block
                and len("\n".join("- " + row["text"] for row in value["lines"]))
                > request["target"]
            ):
                warnings.append("block_length_target")
            if not problems:
                problems.update(
                    limits.review_block(
                        value,
                        review_facts,
                        old_lines,
                        caller,
                        Path(run_dir) / "blocks" / str(block) / f"pass_{retry + 1}",
                        # Length control selects candidates to shorten, not to re-audit.
                        review_ids=(
                            () if request and request["block"] == block
                            else requested - locked_ids
                        ),
                    )
                )
            for group_index, group in enumerate(merge_groups):
                ids = set(group)
                original_count = sum(
                    bool(set(row["source_ids"]) & ids) for row in old_lines
                )
                new_count = sum(
                    bool(set(row["source_fact_ids"]) & ids) for row in value["lines"]
                )
                used_ids = {
                    fid for row in value["lines"] for fid in row["source_fact_ids"]
                }
                if new_count >= original_count:
                    problems[f"merge[{group_index}]"] = ["merge_group_not_reduced"]
                if not ids <= used_ids:
                    problems.setdefault(f"merge[{group_index}]", []).append(
                        "merge_group_missing_sources"
                    )
            if not problems and not block_preserved(value, locked):
                problems["protected_lines"] = ["protected_line_changed"]
            if not problems:
                locked_keys = {(row["text"], tuple(row["source_ids"])) for row in locked}
                for index, row in enumerate(value["lines"]):
                    if (row["text"], tuple(row["source_fact_ids"])) in locked_keys:
                        continue
                    if chars := introduced_characters(language, (row["text"],)):
                        if retry:
                            retained_japanese_characters("background/block_render", chars)
                            warnings.append("japanese_characters_retained:" + chars)
                        else:
                            problems[f"lines[{index}]"] = ["japanese_characters:" + chars]
                if problems:
                    japanese_fallback = copy.deepcopy(value)
            save_json(
                Path(run_dir)
                / "blocks"
                / str(block)
                / f"pass_{retry + 1}"
                / "validation.json",
                dict(issues=problems, warnings=resident_warnings + warnings),
            )
            fallback_codes = {
                code.split(":", 1)[0] for codes in problems.values() for code in codes
            }
            if not problems:
                locked_rows = {
                    (tuple(row["source_ids"]), row["text"]): row for row in locked
                }
                metadata["lines"] = [
                    locked_rows.get(
                        (tuple(x["source_fact_ids"]), x["text"]),
                        dict(text=x["text"], source_ids=x["source_fact_ids"]),
                    )
                    for x in value["lines"]
                ]
                metadata["omitted"] = value["omitted"]
                new_by_id = {f["fact_id"]: f for f in facts}
                oldfacts = {f["fact_id"]: f for f in before["facts"]}
                for line in old_lines:
                    sources = line["source_ids"]
                    if all(
                        fid in new_by_id
                        and fid in oldfacts
                        and new_by_id[fid]["statement"] == oldfacts[fid]["statement"]
                        and hints.get(fid, "")
                        == old.get("hint_snapshot", {}).get(fid, "")
                        for fid in sources
                    ) and line["text"] not in [x["text"] for x in metadata["lines"]]:
                        warnings.append("unchanged_old_line_reworded")
                break
            if retry == 0:
                task = _repair_task(
                    task,
                    dict(
                        value,
                        lines=[
                            r
                            for r in value["lines"]
                            if not any(
                                r["text"] == row["text"]
                                and r["source_fact_ids"] == row["source_ids"]
                                for row in locked
                            )
                        ],
                    ),
                    problems,
                    kind="block_render",
                    facts=editable,
                    language=language,
                )
        except Exception as exc:
            if getattr(exc, "fatal_trial", False):
                raise
            warnings = ["block_call_failed"]
            fallback_codes.add("block_call_failed")
            break
    else:
        problems = True
    if not metadata["lines"] and japanese_fallback is not None:
        metadata["lines"] = [
            dict(text=row["text"], source_ids=row["source_fact_ids"])
            for row in japanese_fallback["lines"]
        ]
        metadata["omitted"] = japanese_fallback["omitted"]
        chars = introduced_characters(language, (row["text"] for row in metadata["lines"]))
        retained_japanese_characters("background/block_render", chars)
        warnings.append("japanese_characters_retained:" + chars)
    if not metadata["lines"]:
        fallback, debt = limits.fallback_checked(
            before, facts, old_lines, current, verbatim_ids=verbatim_ids
        )
        metadata.update(
            lines=fallback,
            pending_fact_ids=debt,
            omitted=[],
            render_mode="fallback",
            needs_rerender=True,
        )
        warnings.append("block_render_fallback")
    if agreement_labels:
        _with_promise_dates(
            metadata["lines"],
            agreement_labels,
            current,
            verbatim_ids,
            facts_by_id,
            locked_ids=None if metadata["render_mode"] == "fallback" else locked_ids,
            language=language,
        )
    if attempts_before is not None:
        attempts = _attempt_count(caller) - attempts_before
    return metadata, dict(
        mode=metadata["render_mode"],
        lines=len(metadata["lines"]),
        omitted=len(metadata["omitted"]),
        warnings=resident_warnings + warnings,
        rule_metrics=rule_metrics,
        fallback_reason_codes=sorted(fallback_codes)
        if metadata["render_mode"] == "fallback"
        else [],
        api_attempt_count=attempts,
    )


def call_block_render(
    state, before, projection, block, current, caller, examples_text, run_dir, **options
):
    from . import layer2_limits as limits

    doors = [
        f
        for f in limits.visible_facts(state, block, current)
        if f.get("kind") in ("门", "大意")
    ]
    if not doors:
        return _call_block_render(
            state,
            before,
            projection,
            block,
            current,
            caller,
            examples_text,
            run_dir,
            **options,
        )
    ids = {f["fact_id"] for f in doors}
    regular_state = dict(
        state, facts=[f for f in state["facts"] if f["fact_id"] not in ids]
    )
    regular_before = dict(
        before, facts=[f for f in before["facts"] if f["fact_id"] not in ids]
    )
    regular_projection = copy.deepcopy(projection)
    for entry in regular_projection.get("blocks", []):
        entry["lines"] = [r for r in entry["lines"] if not set(r["source_ids"]) & ids]
    value, metrics = _call_block_render(
        regular_state,
        regular_before,
        regular_projection,
        block,
        current,
        caller,
        examples_text,
        run_dir,
        **options,
    )
    value["lines"].extend(
        dict(text=f["statement"], source_ids=[f["fact_id"]]) for f in doors
    )
    value.setdefault("display_snapshot", {}).update({fid: "full" for fid in ids})
    metrics["lines"] = len(value["lines"])
    return value, metrics


def assemble_memories(state, current, *, previous_rows=(), language="zh"):
    if state.get("memory_timeline_version"):
        from .layer2_timeline import assemble

        return assemble(state, current, previous_rows=previous_rows, language=language)
    lines = []
    if state["anniversaries"]["line"]:
        lines.append(
            dict(
                text=localized_text(language, *ANNIVERSARY_LABELS) + state["anniversaries"]["line"],
                source_ids=["anniversaries"],
            )
        )
    for m in sorted(state["memories"], key=lambda m: (m["date_start"], m["memory_id"])):
        if m["status"] == "current":
            lines.append(
                dict(
                    text=memory_display_date(m, state, current, language)
                    + localized_text(language, "：", ": ", "：")
                    + (m["reading_line"] or m["title"]),
                    source_ids=[m["memory_id"]],
                )
            )
    return dict(
        block=4,
        title=block_title(4, language),
        lines=lines,
        omitted=[],
        rendered_on=iso(current),
        render_mode="assembled",
        hint_snapshot={},
        needs_rerender=False,
    )


def render_overview(projection):
    language = projection.get("language", "zh")
    return "\n\n".join(
        "### "
        + block_title(int(b["block"]), language)
        + "\n"
        + "\n".join("- " + _background_row_text(clean(x["text"]), language) for x in b["lines"])
        for b in sorted(projection["blocks"], key=lambda b: int(b["block"]))
        if b["lines"]
    )


def _finish(state, projection, metrics, current):
    discard_legacy_memory_targets(state)
    metrics["compression_target_count"] = 0
    metrics["over_after_limits"] = (
        metrics.get("length_limits", {}).get("after", {}).get("excess", {})
    )
    planning_excess = metrics.get("length_limits", {}).get(
        "excess_for_shortening", metrics["over_after_limits"]
    )
    state["prior_length_excess"] = {str(k): val for k, val in planning_excess.items()}
    state["as_of_date"] = iso(current)
    projection["as_of_date"] = iso(current)
    if projection.get("language", "zh") != "zh":
        for block in projection["blocks"]:
            block["title"] = block_title(int(block["block"]), projection["language"])
    metrics.update(
        current_fact_count=sum(f["status"] == "current" for f in state["facts"]),
        memory_count=sum(m["status"] == "current" for m in state["memories"]),
        overview_characters=len(render_overview(projection)),
    )
    metrics["he_word_count"] = metrics.get("memory_lines", {}).get(
        "warnings", []
    ).count("he_word") + sum(
        b.get("warnings", []).count("he_word")
        for b in metrics.get("blocks", {}).values()
    )
    totals = Counter()

    def collect(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "rule_metrics":
                    totals.update(
                        {k: v for k, v in value.items() if isinstance(v, int)}
                    )
                else:
                    collect(value)
        elif isinstance(node, list):
            for value in node:
                collect(value)

    collect(metrics)
    metrics["v5_rule_metrics"] = dict(totals)
    return state, projection, metrics


def initial_render(state, as_of, caller, examples_text, run_dir):
    state = copy.deepcopy(state)
    discard_legacy_memory_targets(state)
    _backfill_promise_dates(state)
    projection = dict(
        schema_version=PROJECTION_VERSION, as_of_date=iso(as_of), blocks=[], warnings=[]
    )
    metrics = dict(
        pipeline="v2",
        manual_edits={},
        ledger_update={},
        review_due={},
        blocks={},
        warnings=[],
    )
    metrics["memory_lines"] = call_memory_lines(
        state, as_of, memories_to_write(state, as_of), caller, examples_text, run_dir
    )
    for b in FACT_BLOCKS:
        block, m = call_block_render(
            state,
            state,
            projection,
            b,
            as_of,
            caller,
            examples_text,
            run_dir,
            force_full=True,
        )
        projection["blocks"].append(block)
        metrics["blocks"][str(b)] = m
    language = normalize_reply_language(getattr(caller, "language", None))
    projection["blocks"].append(assemble_memories(state, as_of, language=language))
    projection["blocks"].sort(key=lambda b: b["block"])
    if language != "zh":
        projection["language"] = language
    return _finish(state, projection, metrics, as_of)


def process_day(
    state,
    base_projection,
    current_day,
    diary_text,
    edited_overview,
    caller,
    examples_text,
    run_dir,
    *,
    allow_backdated=False,
    history=None,
    included_diary_days=None,
    read_diary=None,
):
    if not allow_backdated and day(current_day) <= day(state["as_of_date"]):
        raise runtime.Layer2RuntimeError("v2_day_must_advance")
    language = normalize_reply_language(getattr(caller, "language", None))
    state = copy.deepcopy(state)
    discard_legacy_memory_targets(state)
    _backfill_promise_dates(state)
    run_dir = Path(run_dir)
    with failure_stage("读手改的个人背景"):
        projection, changed, manual, manual_metrics = apply_manual_edits(
            state, base_projection, edited_overview, current_day, language=language
        )
        save_json(run_dir / "manual_edits.json", manual)
    before = copy.deepcopy(state)
    from .layer2_promise_migration import MARKER, migrate_promises

    migration = None
    if not state["facts"]:
        state[MARKER] = True
    elif not state.get(MARKER) and history is not None and (Path(history) / "diaries").is_dir():
        with failure_stage("复核旧约定"):
            migration = migrate_promises(state, current_day, caller, run_dir, history=history)
    extras_before = getattr(caller, "format_extras_removed", 0)
    extras_before = extras_before if isinstance(extras_before, int) else 0
    with failure_stage("更新账本"):
        update, ledger_metrics = call_ledger_update(
            state,
            current_day,
            diary_text,
            caller,
            examples_text,
            run_dir,
            manual,
            included_diary_days=included_diary_days,
        )
    metrics = dict(
        pipeline="v2",
        manual_edits=manual_metrics,
        ledger_update=ledger_metrics,
        blocks={},
        warnings=[],
    )
    if migration is not None:
        metrics["promise_premise_migration"] = migration
        if migration.get("warning"):
            metrics["warnings"].append(migration["warning"])
    if state.get("memory_timeline_version"):
        from . import layer2_plans
        from .layer2_timeline import advance, sort_events

        changed_ids = set(ledger_metrics.get("changed_fact_ids", ()))
        with failure_stage("事件分拣"):
            metrics["event_sort"] = sort_events(
                state,
                current_day,
                caller,
                run_dir / "event_sort",
                fact_ids=changed_ids,
            )
        with failure_stage("核对计划去留"):
            metrics["plan_retention"] = layer2_plans.decide(
                state,
                current_day,
                caller,
                run_dir / "plan_retention",
                changed_ids=changed_ids,
            )
    with failure_stage("判事实去留"):
        metrics["fact_retention"] = decide_fact_retention(
            state, current_day, caller, run_dir, history=history, read_diary=read_diary
        )
        if not state.get("memory_timeline_version"):
            metrics["retention"] = decide_retention(state, current_day, caller, run_dir)
    if state.get("classification_v8_done"):
        from .layer2_aging import before_render

        with failure_stage("合并旧事实"):
            metrics["aging"] = before_render(
                state, current_day, caller, run_dir, history=history, read_diary=read_diary
            )
    if state.get("memory_timeline_version"):
        metrics["memory_lines"], metrics["memory_weight"] = advance(
            state, current_day, caller, examples_text, run_dir,
            history=history, read_diary=read_diary, language=language,
        )
    else:
        with failure_stage("写回忆句"):
            metrics["memory_lines"] = call_memory_lines(
                state,
                current_day,
                memories_to_write(state, current_day, language=language),
                caller,
                examples_text,
                run_dir,
            )
    from .layer2_door_diary import summarize

    diary_audits = [
        record["diary_review"]
        for record in metrics.get("aging", {}).get("consolidation", ())
    ]
    if "memory_weight" in metrics:
        diary_audits.append(metrics["memory_weight"]["diary_review"])
    metrics["door_diary_review"] = summarize(diary_audits)
    save_json(
        run_dir / "door_diary_review.json",
        dict(metrics=metrics["door_diary_review"], reviews=diary_audits),
    )
    output = dict(
        schema_version=PROJECTION_VERSION,
        as_of_date=iso(current_day),
        blocks=[],
        warnings=[],
    )
    for b in FACT_BLOCKS:
        with failure_stage(f"排版第 {b} 栏"):
            block, m = call_block_render(
                state,
                before,
                projection,
                b,
                current_day,
                caller,
                examples_text,
                run_dir,
                manual_changed=b in changed,
                **({"force_full": True} if b == 5 and migration and migration["applied"] else {}),
            )
        output["blocks"].append(block)
        metrics["blocks"][str(b)] = m
    with failure_stage("排版第 4 栏"):
        previous_rows = _projection_map(projection).get(4, {}).get("lines", ())
        output["blocks"].append(
            assemble_memories(state, current_day, previous_rows=previous_rows, language=language)
        )
    output["blocks"].sort(key=lambda b: b["block"])
    if language != "zh":
        output["language"] = language
    due = set(ledger_metrics["review_due_ids"])
    retired = {x["fact_id"] for x in update["retired_facts"]}
    reviewed = {x["fact_id"] for x in update["reviewed_facts"]}
    updated = {x["fact_id"] for x in update["updated_facts"]}
    metrics["review_due"] = dict(
        selected=len(due),
        retired=len(due & retired),
        reviewed=len(due & reviewed),
        updated=len(due & updated),
        unhandled=len(due - retired - reviewed - updated),
    )
    from . import layer2_limits as limits

    with failure_stage("核对个人背景篇幅"):
        metrics["display_policy"] = limits.apply_display_policy(state, current_day)
        metrics["length_limits"] = limits.enforce_limits(
            state, output, current_day, caller, examples_text, run_dir
        )
    extras = getattr(caller, "format_extras_removed", 0)
    degraded_items = degradation.entries(metrics)
    if degraded_items:
        metrics["degraded_items"] = degraded_items
        save_json(run_dir / "degraded_items.json", degraded_items)
    metrics["rule_metrics"] = {
        "format_extras_removed": max(0, extras - extras_before)
        if isinstance(extras, int)
        else 0
    }
    return _finish(state, output, metrics, current_day)


def deepseek_request_schema(source):
    """Preserve data properties named title through the shared converter.

    The legacy converter strips schema metadata recursively, including a
    property literally named title. Protect that property name only while
    converting; the request and local validation retain the frozen schema.
    """
    marker = "__layer2_title_property__"

    def rename(node, before, after):
        if isinstance(node, dict):
            result = {key: rename(value, before, after) for key, value in node.items()}
            properties = result.get("properties")
            if isinstance(properties, dict) and before in properties:
                if after in properties:
                    raise runtime.Layer2RuntimeError("v2_schema_property_collision")
                properties[after] = properties.pop(before)
            return result
        if isinstance(node, list):
            return [rename(value, before, after) for value in node]
        return copy.deepcopy(node)

    protected = rename(source, "title", marker)
    converted = runtime.cloud_runner._deepseek_strict_schema(protected)
    return rename(converted, marker, "title")


def remove_format_extras(definition, value, path=(), *, root=None):
    root = definition if root is None else root
    if "$ref" in definition:
        resolved = root
        for part in definition["$ref"].removeprefix("#/").split("/"):
            resolved = resolved[part.replace("~1", "/").replace("~0", "~")]
        definition = resolved
    removed = []
    if isinstance(value, dict):
        properties = definition.get("properties", {})
        complete = set(definition.get("required", [])) <= value.keys()
        if definition.get("additionalProperties") is False:
            for key in list(value):
                if key not in properties and (
                    complete or value[key] in ("", None, [], {})
                ):
                    del value[key]
                    removed.append(dict(path=list(path), field=key))
        for key in value:
            if key in properties:
                removed.extend(
                    remove_format_extras(
                        properties[key], value[key], (*path, key), root=root
                    )
                )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            removed.extend(
                remove_format_extras(
                    definition.get("items", {}), child, (*path, index), root=root
                )
            )
    return removed


def _format_issues(definition, value):
    return list(Draft202012Validator(definition).iter_errors(value))


def _format_preservation_rules(definition, value, issues, evidence_source=None):
    """Hold valid known data fixed while the model repairs invalid syntax."""
    bad = [
        tuple(e.absolute_path)
        for e in issues
        if e.validator
        not in {"additionalProperties", "required", "minItems", "maxItems"}
    ]
    rules = []

    def walk(node, current, path=()):
        if any(path[: len(p)] == p for p in bad):
            return
        if "$ref" in node:
            node = definition["$defs"][node["$ref"].rsplit("/", 1)[-1]]
        if node.get("type") == "object" and isinstance(current, dict):
            known = node.get("properties", {})
            rules.append(("members", path, [key for key in current if key in known]))
            for key in current:
                if key in known:
                    walk(known[key], current[key], (*path, key))
        elif node.get("type") == "array" and isinstance(current, list):
            size = min(
                max(len(current), node.get("minItems", 0)),
                node.get("maxItems", len(current)),
            )
            rules.append(("length", path, size))
            if size == len(current):
                for index, item in enumerate(current):
                    walk(node.get("items", {}), item, (*path, index))
        else:
            if (
                evidence_source is not None
                and len(path) >= 2
                and path[-2] == "evidence_excerpts"
                and isinstance(current, str)
                and not evidence([current], evidence_source)
            ):
                # An unsupported quotation is not valid content to pin. Its
                # changed replacement must pass the diary-evidence check.
                # An unchanged quote is not a formatting content change;
                # the regular semantic validator still checks its evidence.
                rules.append(("evidence", path, (current, evidence_source)))
            else:
                rules.append(("value", path, copy.deepcopy(current)))

    walk(definition, value)
    return rules


def _format_changed_paths(value, rules):
    changed = []
    for kind, path, expected in rules:
        try:
            actual = value
            for part in path:
                actual = actual[part]
            valid = (
                all(key in actual for key in expected)
                if kind == "members"
                else len(actual) == expected
                if kind == "length"
                else (actual == expected[0] or bool(evidence([actual], expected[1])))
                if kind == "evidence"
                else actual == expected
            )
        except (KeyError, IndexError, TypeError):
            valid = False
        if not valid:
            changed.append(list(path))
    return changed


def _format_repair_task(original, anchor, issues, *, language="zh"):
    if language != "zh":
        tr = partial(localized_text, language)
        headings = tr(
            "",
            "\n\n【Repair formatting without reconsidering content】\n"
            "The previous candidate did not match the tool format. Fix only the format issues below. "
            "Keep the selected facts and memories, valid field values, and list items. "
            "Do not reconsider which items to remember or replace them with empty lists. "
            "The tool arguments must still satisfy the original format. Only excerpts specifically "
            "identified as unmatched may be replaced with actual verbatim diary text.\n"
            "【Issues to repair】\n",
            "\n\n【形式のみ修正。内容の判定をやり直さない】\n"
            "前回の候補はツール形式に不適合だった。以下の形式の問題だけを直す。"
            "選んだ事実や思い出、有効なフィールド値、リストの項目を保つ。記憶するかを再判定せず、"
            "空リストに置き換えない。修正後もツールの引数形式をすべて守る。"
            "明示的に不一致と示された抜粋だけ、日記にある原文に置き換えてよい。\n"
            "【修正点】\n",
        )
        guidance = {
            "invalid_evidence_quote": tr("", "Copy an exact diary excerpt.", "日記の一致する原文を逐字引用する。"),
            "restore_original_valid_content": tr("", "Restore the original valid value.", "元の有効な値に戻す。"),
            "additionalProperties": tr("", "Remove only the extra fields.", "余分なフィールドだけを取り除く。"),
            "required": tr("", "Supply the missing required fields.", "不足している必須フィールドを補う。"),
            "minItems": tr("", "Meet the minimum list size.", "リストの最小件数を守る。"),
            "maxItems": tr("", "Meet the maximum list size.", "リストの最大件数を守る。"),
            "minLength": tr("", "Meet the minimum character count.", "最小文字数を守る。"),
            "maxLength": tr("", "Meet the maximum character count.", "最大文字数を守る。"),
            "enum": tr("", "Choose an allowed value.", "許可された値を選ぶ。"),
            "type": tr("", "Use the required value type.", "指定の型で提出する。"),
            "pattern": tr("", "Use the required pattern.", "指定の表記を使う。"),
            "format": tr("", "Use the required format.", "指定の形式を使う。"),
        }
        return (
            original + headings
            + "\n".join(
                json.dumps(item["path"], ensure_ascii=False) + ": "
                + guidance.get(item["rule"], tr("", "Correct this field only.", "この項目だけを直す。"))
                + (" " + json.dumps(wire_label(item["path"][-1] if item["path"] else None, item["expected"], language), ensure_ascii=False) if "expected" in item else "")
                for item in issues
            )
            + tr("", "\n【Original candidate】\n", "\n【修正対象の元の候補】\n")
            + json.dumps(wire_values(anchor, language), ensure_ascii=False)
        )


    messages = []
    for item in issues:
        path = item["path"]
        value = anchor
        try:
            for part in path:
                value = value[part]
        except (KeyError, IndexError, TypeError):
            value = None
        location = "工具参数" + "".join(
            f"[{p}]" if isinstance(p, int) else "." + p for p in path
        )
        rule = item["rule"]
        if rule == "invalid_evidence_quote":
            text = f"{location}：证据“{str(value)[:20]}”在日记里找不到原文；照日记一字不改地复制，其他合法内容照旧"
        elif rule == "restore_original_valid_content":
            text = (
                location
                + "：原先合法的内容被改动了；恢复为原值 "
                + json.dumps(item["expected"], ensure_ascii=False)
            )
        elif rule == "additionalProperties":
            names = re.findall(r"'([^']+)'", item.get("message", ""))
            text = (
                location
                + "：多了格式不允许的字段 "
                + "、".join(names)
                + "；只删除这些多余字段，原有合法内容照旧"
            )
        elif rule == "required":
            text = location + "：缺少格式要求的字段；补齐字段，原有合法内容照旧"
        elif rule in ("minItems", "maxItems"):
            text = (
                location
                + f"：列表交了 {len(value) if isinstance(value, list) else 0} 项，数量不符合工具格式；按格式要求的数量提交"
            )
        elif rule in ("minLength", "maxLength"):
            text = (
                location
                + f"：文字有 {len(value) if isinstance(value, str) else 0} 个字，不符合该字段的字数要求；按格式规定调整"
            )
        elif rule == "enum":
            text = location + "：填写的值不在格式允许的选项里；从该字段的规定选项中选择"
        elif rule == "type":
            text = location + "：值的类型不对；按格式要求提交文字、数字、列表或对象"
        elif rule in ("pattern", "format"):
            text = location + "：填写方式不符合格式；按该字段规定的写法提交"
        else:
            text = location + "：不符合工具格式；只修正这一项的格式，其他合法内容照旧"
        messages.append(text)
    return (
        original
        + "\n\n【格式修正，不重新判断内容】\n"
        + (
            "上一份候选因格式不合要求而未被接收。只修正下面列出的格式错误；"
            "保留已经选择的事实和回忆、合法字段的值及列表项目，不重新决定是否值得记，"
            "不要用空列表替代已有项目。修正后的工具参数仍须完整符合原格式。\n"
            "只有下面明确指出原文不匹配的摘录可以改成日记中确实存在的原句，其他合法内容照旧。\n"
            "【需要修正的问题】\n"
            + "\n".join(f"{i}. {text}" for i, text in enumerate(messages, 1))
            + "\n【待修正的原候选】\n"
            + json.dumps(anchor, ensure_ascii=False)
        )
    )


class ModelOutputLength(runtime.Layer2RuntimeError):
    fatal_trial = True


class ModelCaller:
    def __init__(self, settings, reasoning_effort="high", before_request=None, *, language="zh"):
        if runtime.cloud_runner.claude_transport.enabled(settings):
            raise runtime.Layer2RuntimeError("v2_provider_not_supported")
        self.settings = settings
        self.reasoning_effort = reasoning_effort
        self.before_request = before_request
        self.language = language
        self.attempt_count = 0
        self.format_extras_removed = 0
        self._evidence_source = None

    def set_evidence_source(self, diary_text):
        self._evidence_source = diary_text

    def call(
        self,
        kind,
        system_prompt,
        task_prompt,
        attempts_dir,
        *,
        definition=None,
        max_attempts=3,
        tool_name=None,
    ):
        settings = self.settings
        definition = schema(kind, language=self.language) if definition is None else definition
        url = runtime.cloud_runner._request_url_for_settings(settings)
        name = tool_name or TOOL_NAMES[kind]
        if self.language == "zh":
            description = definition["description"] if tool_name else TOOL_DESCRIPTIONS[kind]
        else:
            description = localized_text(self.language, "", "Submit the requested result.",
                                         "指定された処理結果を提出する。")
        if settings.llm_provider == "deepseek_llm":
            function = dict(
                name=name,
                description=description,
                strict=True,
                parameters=wire_schema(deepseek_request_schema(definition), self.language),
            )
        else:
            function = dict(
                name=name,
                description=description,
                parameters=dict(
                    type="object",
                    additionalProperties=False,
                    required=["result_json"],
                    properties={
                        "result_json": dict(
                            type="string",
                            description=localized_text(
                                self.language, "严格符合任务格式的完整 JSON 对象文本",
                                "Complete JSON object as text, matching the task schema.",
                                "タスク形式に厳密に従う完全な JSON オブジェクトのテキスト。",
                            ),
                        )
                    },
                ),
            )
            task_prompt += localized_text(self.language, "\n\n【输出格式】\n",
                                          "\n\n【Output format】\n", "\n\n【出力形式】\n") + json.dumps(
                wire_schema(definition, self.language), ensure_ascii=False
            )
        payload = dict(
            model=settings.model,
            messages=[
                dict(role="system", content=system_prompt),
                dict(role="user", content=task_prompt),
            ],
            max_tokens=settings.max_output_tokens,
            tools=[dict(type="function", function=function)],
        )
        if settings.llm_provider == "deepseek_llm":
            payload.update(
                thinking=dict(type="enabled"), reasoning_effort=self.reasoning_effort
            )
        else:
            payload.update(
                temperature=settings.temperature,
                tool_choice=dict(type="function", function=dict(name=name)),
            )
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + settings.llm_api_key,
        }
        for key, header in [
            ("organization_id", "OpenAI-Organization"),
            ("project_id", "OpenAI-Project"),
        ]:
            if getattr(settings, key, None):
                headers[header] = getattr(settings, key)
        anchor = None
        anchor_attempt = None
        anchor_rules = []
        anchor_issues = []
        repair_issues = []
        last_error = None
        for attempt in range(1, max_attempts + 1):
            attempt_payload = copy.deepcopy(payload)
            if anchor_attempt is not None:
                attempt_payload["messages"][1]["content"] = _format_repair_task(
                    task_prompt, anchor, repair_issues, language=self.language
                )
            attempt_dir = Path(attempts_dir) / f"attempt_{attempt:02d}"
            attempt_dir.mkdir(parents=True, exist_ok=False)
            if repair_issues:
                save_json(
                    attempt_dir / "validation.json", dict(format_issues=repair_issues)
                )
            if self.before_request:
                self.before_request(kind, attempt_payload, attempt_dir)
            self.attempt_count += 1
            save_json(
                attempt_dir / "request_metadata.json",
                dict(
                    attempt=attempt,
                    model=settings.model,
                    provider=settings.llm_provider,
                    base_url=runtime.cloud_runner._safe_base_url(settings.base_url),
                    request_endpoint=runtime.cloud_runner._safe_base_url(url),
                    request_payload=attempt_payload,
                    credential_written=False,
                    timeout_seconds=settings.timeout_seconds,
                    format_anchor_attempt=anchor_attempt,
                ),
            )
            try:
                response = runtime.provider_adapter._post_json(
                    url,
                    attempt_payload,
                    headers,
                    settings.timeout_seconds,
                    attempt_dir / "response.json",
                    proxy_url=settings.proxy_url,
                )
                choice = response["choices"][0]
                if choice.get("finish_reason") == "length":
                    if kind == "consolidation":
                        raise ModelOutputLength("v2_output_truncated:consolidation")
                    raise runtime.Layer2RuntimeError("v2_output_truncated")
                calls = choice["message"].get("tool_calls", [])
                if len(calls) != 1 or calls[0]["function"]["name"] != name:
                    raise runtime.Layer2RuntimeError("v2_expected_tool_missing")
                value = json.loads(calls[0]["function"]["arguments"])
                if settings.llm_provider != "deepseek_llm":
                    value = json.loads(value["result_json"])
                value = wire_values(value, self.language, decode=True)
                if kind == "boundary_kind":
                    # P2b owns the single retry and whole-batch fallback.
                    save_json(attempt_dir / "tool_arguments.json", value)
                    return value
                removed = remove_format_extras(definition, value)
                if removed:
                    self.format_extras_removed += len(removed)
                    save_json(attempt_dir / "format_extras_removed.json", removed)
                issues = _format_issues(definition, value)
                if issues:
                    if anchor_attempt is None:
                        anchor = copy.deepcopy(value)
                        anchor_attempt = attempt
                        anchor_rules = _format_preservation_rules(
                            definition,
                            anchor,
                            issues,
                            self._evidence_source if kind == "ledger_update" else None,
                        )
                        anchor_issues = [
                            dict(
                                path=list(e.absolute_path),
                                rule=e.validator,
                                message=e.message
                                if e.validator == "additionalProperties"
                                else e.validator,
                            )
                            for e in issues[:20]
                        ]
                        anchor_issues += [
                            dict(path=list(path), rule="invalid_evidence_quote")
                            for rule, path, _ in anchor_rules
                            if rule == "evidence"
                        ]
                    current_issues = [
                        dict(
                            path=list(e.absolute_path),
                            rule=e.validator,
                            message=e.message
                            if e.validator == "additionalProperties"
                            else e.validator,
                        )
                        for e in issues[:20]
                    ]
                    repair_issues = anchor_issues + [
                        item for item in current_issues if item not in anchor_issues
                    ]
                    raise runtime.Layer2RuntimeError(
                        "v2_schema_invalid:" + str(list(issues[0].absolute_path))
                    )
                validate_schema(kind, value, definition=definition)
                changed = _format_changed_paths(value, anchor_rules)
                if changed:
                    # Each retry still repairs the original anchor. Retain its
                    # schema errors when also reporting unwanted content edits.
                    repair_issues = list(anchor_issues)
                    for path in changed[:20]:
                        expected = anchor
                        for part in path:
                            expected = expected[part]
                        repair_issues.append(
                            dict(
                                path=path,
                                rule="restore_original_valid_content",
                                expected=expected,
                            )
                        )
                    raise runtime.Layer2RuntimeError(
                        "v2_format_repair_changed_content:" + str(changed[:20])
                    )
                save_json(attempt_dir / "tool_arguments.json", value)
                return value
            except Exception as exc:
                if getattr(exc, "fatal_trial", False):
                    raise
                last_error = exc
                record = dict(error_type=type(exc).__name__, reason=str(exc))
                if getattr(exc, "provider_message", ""):
                    # The service's own sentence about the refusal, already key-free.
                    record["provider_message"] = exc.provider_message
                save_json(attempt_dir / "error.json", record)
                if attempt < max_attempts:
                    time.sleep(min(attempt * 2, 5))
        code = (
            "v2_call_failed_three_attempts:"
            if max_attempts == 3
            else "v2_call_failed_once:"
        )
        failure = runtime.Layer2RuntimeError(code + kind)
        remember_model_failure(failure, last_error, settings.llm_provider)
        if anchor_attempt is not None and degradation.is_response_format_failure(
            failure
        ):
            failure.recoverable_format_anchor = anchor
        raise failure


def publish_v2(
    layer2_root,
    state,
    projection,
    as_of,
    diary_sha256,
    run_id,
    metrics,
    provider_safe,
    *,
    bootstrap=False,
    transition=False,
    examples_text=None,
    diary_through=None,
    expected_pointer=None,
):
    """Publish a background. diary_sha256 is the digest of the last consumed diary.

    Set diary_through only to carry a verified earlier diary cursor into a
    reconciled background. Daily workers pin their input pointer across model work.
    """
    root = Path(layer2_root)
    with ExitStack() as locks:
        if diary_through is not None:
            locks.enter_context(runtime._daily_lock(root, iso(as_of)))
        # V1 migration holds its own lock outside the archived source tree.
        if not transition:
            locks.enter_context(runtime._daily_lock(root, "publication"))
        pointer = root / "current.json"
        previous = pointer.read_bytes() if pointer.is_file() else None
        if expected_pointer is not None and (previous or b"") != expected_pointer:
            raise runtime.Layer2RuntimeError("layer2_source_changed_before_publish")
        metadata = {}
        if diary_through is not None:
            through = iso(diary_through)
            base = load_layer2_publication(root.parent)
            if (
                base.diagnostics["status"] != "loaded"
                or base.diagnostics["as_of_date"] != through
                or base.diagnostics["diary_through"] != through
                or base.diagnostics["diary_sha256"] != diary_sha256
                or runtime.layer2_publication_status(through, root.parent) != "current"
                or load_current_layer2_context(root.parent).context != base.context
            ):
                raise runtime.Layer2RuntimeError("reconciliation_base_changed")
            stamp = iso(as_of)
            if (
                through >= stamp
                or state["as_of_date"] != stamp
                or projection["as_of_date"] != stamp
            ):
                raise runtime.Layer2RuntimeError("reconciliation_dates_invalid")
            metadata["diary_through"] = through
        return _write_publication(
            root,
            state,
            projection,
            as_of,
            diary_sha256,
            run_id,
            metrics,
            provider_safe,
            examples_text,
            transition,
            previous,
            metadata,
        )


def _write_publication(
    root,
    state,
    projection,
    as_of,
    diary_sha256,
    run_id,
    metrics,
    provider_safe,
    examples_text,
    transition,
    previous,
    metadata,
):
    publications = root / "publications"
    publications.mkdir(parents=True, exist_ok=True)
    staging = publications / (".staging-" + run_id)
    target = publications / (iso(as_of) + "_" + run_id)
    pointer = root / "current.json"
    if staging.exists() or target.exists():
        raise runtime.Layer2RuntimeError("publication_run_id_conflict")
    staging.mkdir()
    names = {
        "background": "background.json",
        "projection_result": "projection_result.json",
        "model_facing_overview": "model_facing_overview.md",
        "model_context_preview": "model_context_preview.md",
        "publication_metrics": "publication_metrics.json",
    }
    try:
        save_json(staging / "background.json", state)
        save_json(staging / "projection_result.json", projection)
        save_json(staging / "publication_metrics.json", metrics)
        language = projection.get("language", "zh")
        overview = render_overview(projection)
        (staging / "model_facing_overview.md").write_text(
            overview, encoding="utf-8", newline="\n"
        )
        context = (
            format_layer2_context(iso(as_of), overview)
            if language == "zh"
            else format_layer2_publication_context(iso(as_of), overview, language)
        )
        (staging / "model_context_preview.md").write_text(
            context + "\n",
            encoding="utf-8",
            newline="\n",
        )
        if examples_text is None:
            examples_text = load_examples(root, transition=transition)
        built_in = isinstance(examples_text, _BuiltInExamples)
        hash_text = examples_text if built_in else examples_text.replace("\r\n", "\n")
        if built_in and language != "zh":
            hash_text = localized_prompt_path(DEFAULT_EXAMPLES_PATH, language).read_bytes().decode()
        prompt_hash = {
            k: hashlib.sha256(prompt(k, language=language).encode()).hexdigest()
            for k in TOOL_NAMES
        }
        prompt_hash["examples"] = hashlib.sha256(hash_text.encode("utf-8")).hexdigest()
        manifest = dict(
            schema_version=PUBLICATION_VERSION,
            pipeline="v2",
            status="published",
            published_at=runtime._iso_now(),
            as_of_date=iso(as_of),
            diary_sha256=diary_sha256,
            **({"language": language} if language != "zh" else {}),
            **metadata,
            provider=provider_safe,
            prompt_sha256=prompt_hash,
            examples_source="built_in" if built_in else "user",
            schema_sha256={
                k: hashlib.sha256(
                    schema_path(k)
                    .read_text(encoding="utf-8")
                    .replace("\r\n", "\n")
                    .encode()
                ).hexdigest()
                for k in TOOL_NAMES
            },
            files={
                k: dict(name=name, sha256=sha256_file(staging / name))
                for k, name in names.items()
            },
        )
        save_json(staging / "manifest.json", manifest)
        staging.rename(target)
        runtime._write_json_atomic(
            pointer,
            dict(
                schema_version=runtime.POINTER_SCHEMA_VERSION,
                updated_at=runtime._iso_now(),
                as_of_date=iso(as_of),
                **metadata,
                publication=target.relative_to(root).as_posix(),
                manifest_sha256=sha256_file(target / "manifest.json"),
            ),
        )
        loaded = load_layer2_publication(root.parent)
        if loaded.diagnostics["status"] != "loaded":
            raise runtime.Layer2RuntimeError("post_publication_verification_failed")
        runtime._write_bytes_atomic(
            root / "current_layer2.md", (loaded.context.rstrip() + "\n").encode()
        )
    except Exception:
        if previous is None:
            pointer.unlink(missing_ok=True)
        else:
            runtime._write_bytes_atomic(pointer, previous)
        if staging.exists():
            shutil.rmtree(staging)
        if target.exists():
            # Historical readers also scan publication directories directly.
            shutil.rmtree(target)
        raise
    return target


def _bootstrap_diaries(diary, current):
    """Select recent approved diaries for a single ledger update."""
    from .diary_review import diary_approval_status

    candidates = {}
    for path in diary.parent.glob("diary_????-??-??.txt"):
        try:
            stamp = day(path.stem.removeprefix("diary_"))
        except ValueError:
            continue
        if stamp <= current and path.is_file():
            candidates[stamp] = path
    if current not in candidates:
        raise runtime.Layer2RuntimeError("diary_missing_or_empty")

    parts, hashes, skipped = {}, {}, []
    remaining = BOOTSTRAP_MAX_DIARY_CHARACTERS
    for stamp, path in sorted(candidates.items(), reverse=True):
        name = iso(stamp)
        header = "【日记日期】" + name + "\n"
        available = remaining - len(header) - (2 if parts else 0)
        if len(parts) == BOOTSTRAP_MAX_DIARIES or available <= 0:
            skipped.append(name)
            continue
        # Startup has already checked the target diary. Older drafts can also
        # exist at the top level, so use the same approval policy as startup.
        if stamp != current and diary_approval_status(
            diary.parent.parent, name, path
        ) not in {"approved", "changed"}:
            skipped.append(name)
            continue
        original_stat = path.stat()
        with path.open(encoding="utf-8") as source:
            text = source.read() if stamp == current else source.read(available + 1)
        if not text.strip():
            if stamp == current:
                raise runtime.Layer2RuntimeError("diary_missing_or_empty")
            skipped.append(name)
            continue
        if stamp != current and len(text) > available:
            skipped.append(name)
            # Keep a contiguous recent set when the remaining text will not fit.
            remaining = 0
            continue
        digest = sha256_file(path)
        verified_stat = path.stat()
        if (original_stat.st_size, original_stat.st_mtime_ns, original_stat.st_ino) != (
            verified_stat.st_size, verified_stat.st_mtime_ns, verified_stat.st_ino
        ):
            raise runtime.Layer2RuntimeError("layer2_source_changed_before_publish")
        parts[name] = text
        hashes[path] = digest
        remaining = available - len(text)
    dates = sorted(parts)
    return parts, hashes, dict(
        included_diary_days=dates,
        skipped_diary_days=sorted(skipped),
    )


def _bound_bootstrap_request(_kind, payload, _directory):
    # Also bound retries and evidence reviews, which may repeat source text.
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(body) > BOOTSTRAP_MAX_REQUEST_BYTES:
        raise runtime.Layer2RuntimeError("bootstrap_request_too_large")


def run_daily_layer2_update_v2(memory_day, history_root, config_path, settings):
    history = Path(history_root).resolve()
    root = history / "layer2"
    current = day(memory_day)
    pointer = root / "current.json"
    pointer_before = pointer.read_bytes() if pointer.is_file() else b""
    status = runtime.layer2_publication_status(memory_day, history)
    if status == "current":
        return dict(status="already_current", memory_day=memory_day)
    if status == "stale":
        raise runtime.Layer2RuntimeError(
            "same_day_diary_changed_manual_review_required"
        )
    if status == "invalid":
        raise runtime.Layer2RuntimeError("current_layer2_publication_invalid")
    loaded = load_layer2_publication(history)
    bootstrap = loaded.diagnostics["status"] == "missing"
    if bootstrap:
        from .layer2_timeline import VERSION as TIMELINE_VERSION

        previous_day = iso(current - timedelta(days=1))
        diary_through = previous_day
        state = dict(
            schema_version=LEDGER_VERSION,
            as_of_date=previous_day,
            facts=[],
            memories=[],
            anniversaries=dict(line="", origin="", updated_on=None, previous=[]),
            last_update={},
            # A new ledger has no historical facts that need reclassification.
            classification_v8_done=True,
            classification_v8_on=previous_day,
            memory_timeline_version=TIMELINE_VERSION,
        )
        projection = dict(
            schema_version=PROJECTION_VERSION,
            as_of_date=previous_day,
            blocks=[],
            warnings=[],
        )
    else:
        manifest = runtime._read_json(loaded.background_path.parent / "manifest.json")
        if (
            manifest.get("pipeline", "v1") == "v1"
            and settings.enabled
            and settings.pipeline == "v2"
        ):
            from .layer2_v1_transition import run_v1_transition

            return run_v1_transition(memory_day, history, config_path, settings)
        if manifest.get("pipeline") != "v2":
            raise runtime.Layer2RuntimeError("v2_requires_v2_base_publication")
        state = runtime._read_json(loaded.background_path)
        projection = runtime._read_json(
            loaded.background_path.parent / "projection_result.json"
        )
        diary_through = manifest.get("diary_through", state["as_of_date"])
    if current <= day(diary_through) or current < day(state["as_of_date"]):
        raise runtime.Layer2RuntimeError("v2_day_must_advance")
    with failure_stage("读日记"):
        diary = history / "diaries" / ("diary_" + memory_day + ".txt")
        run_metadata = {}
        bootstrap_reader = None
        if bootstrap:
            parts, diary_hashes, selection = _bootstrap_diaries(diary, current)
            run_metadata = dict(bootstrap=True, **selection)
            included_days = selection["included_diary_days"]
            text = "\n\n".join(f"【日记日期】{stamp}\n{parts[stamp]}" for stamp in included_days)

            def bootstrap_reader(stamp):
                try:
                    return parts[stamp]
                except KeyError:
                    raise FileNotFoundError(stamp) from None
        else:
            if not diary.is_file() or not diary.read_text(encoding="utf-8").strip():
                raise runtime.Layer2RuntimeError("diary_missing_or_empty")
            from .layer2_limits import pending_diaries
            from .layer2_door_diary import read_diary

            text, included_days = pending_diaries(
                diary_through, current, lambda stamp: read_diary(history, stamp)
            )
            diary_hashes = {diary: sha256_file(diary)}
        diary_hash = diary_hashes[diary]
    editable = root / runtime.CURRENT_CONTEXT_NAME
    # Without a base, workers for different dates must also exclude each other.
    with runtime._daily_lock(root, "bootstrap" if bootstrap else memory_day):
        if bootstrap:
            with failure_stage("发布个人背景"):
                if pointer.exists() or pointer.is_symlink():
                    raise runtime.Layer2RuntimeError(
                        "layer2_source_changed_before_publish"
                    )
                if editable.exists() or editable.is_symlink():
                    raise runtime.Layer2RuntimeError(
                        "existing_editable_background_requires_manual_review"
                    )
        with failure_stage("准备更新账本"):
            cloud_settings, safe = runtime._settings_for_cloud(Path(config_path), settings)
        examples = load_examples(root)
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:10]
        run_dir = root / "runs" / memory_day / run_id
        save_json(
            run_dir / "run.json",
            {
                "status": "running",
                "memory_day": memory_day,
                "provider": safe,
                "diary_sha256": diary_hash,
                "included_diary_days": included_days,
                **run_metadata,
            },
        )
        try:
            language = reply_language_from_conf(config_path)
            caller = ModelCaller(
                cloud_settings, settings.reasoning_effort,
                **({"language": language} if language != "zh" else {}),
                **({"before_request": _bound_bootstrap_request} if bootstrap else {}),
            )
            edited = (
                None
                if bootstrap
                else runtime._extract_model_facing_overview(
                    load_current_layer2_context(history).context
                )
            )
            allowed = source_characters(history, included_days or (memory_day,), language)
            with background_source(allowed):
                state, projection, metrics = process_day(
                    state,
                    projection,
                    current,
                    text,
                    edited,
                    caller,
                    examples,
                    run_dir,
                    history=history,
                    included_diary_days=included_days,
                    allow_backdated=current == day(state["as_of_date"]),
                    read_diary=bootstrap_reader,
                )
            with failure_stage("发布个人背景"):
                pointer_changed = (
                    pointer.exists() or pointer.is_symlink()
                    if bootstrap
                    else pointer.read_bytes() != pointer_before
                )
                if pointer_changed or any(
                    not path.is_file() or sha256_file(path) != digest
                    for path, digest in diary_hashes.items()
                ):
                    raise runtime.Layer2RuntimeError(
                        "layer2_source_changed_before_publish"
                    )
                if bootstrap and (editable.exists() or editable.is_symlink()):
                    raise runtime.Layer2RuntimeError(
                        "existing_editable_background_requires_manual_review"
                    )
                metrics["api_attempt_count"] = caller.attempt_count
                save_json(run_dir / "metrics.json", metrics)
                if bootstrap and not render_overview(projection).strip():
                    result = dict(status="no_publishable_content", memory_day=memory_day)
                    save_json(run_dir / "run.json", {**result, **run_metadata})
                    return result
                target = publish_v2(
                    root,
                    state,
                    projection,
                    current,
                    diary_hash,
                    run_id,
                    metrics,
                    safe,
                    bootstrap=bootstrap,
                    expected_pointer=pointer_before,
                    examples_text=examples,
                )
            pruned = runtime._prune_retained_runtime(
                root, current, settings.audit_retention_days
            )
            result = dict(
                status="published",
                memory_day=memory_day,
                publication=str(target),
                pipeline="v2",
                pruned=pruned,
            )
            if metrics.get("degraded_items"):
                result["degraded_items"] = metrics["degraded_items"]
            save_json(run_dir / "run.json", {**result, **run_metadata})
            return result
        except Exception as exc:
            if bootstrap:
                exc.layer2_bootstrap = True
            save_json(
                run_dir / "run.json",
                dict(
                    status="pending",
                    pending_diary_days=included_days,
                    memory_day=memory_day,
                    error_type=type(exc).__name__,
                    error=str(exc),
                    **run_metadata,
                ),
            )
            raise


from .layer2_fading import (  # noqa: E402
    anniversary_body_date,
    block_preserved,
    decide_retention,
    decide_fact_retention,
    coarse_temporal,
)
