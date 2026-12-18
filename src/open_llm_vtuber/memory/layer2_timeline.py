"""Layer 2's date-based memory timeline and one-time snapshot migration."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import timedelta
from pathlib import Path

from loguru import logger

from .memory_wire import wire_values
from ..prompt_locale import (
    EN_MEMORY_DATE_PATTERN,
    MONTH_NAMES,
    localized_text,
    parse_memory_date,
)
from ..reply_language import normalize_reply_language, prose_character_limit, prose_validation_limit
from . import layer2_aging as aging
from . import layer2_degradation as degradation
from . import layer2_door_diary as diary
from . import layer2_limits as limits
from . import layer2_v2 as v
from .memory_status_report import failure_stage

VERSION = 2
EVENT_DAYS = 10
LINE_LIMIT = 60
BATCH_SIZE = 8
STEPS = (
    "manual",
    "classification",
    "row_rewrites",
    "event_sort",
    "plan_retention",
    "memory_timeline",
    "render",
    "length_limits",
)
_CONDITION = re.compile(
    r"(?:如果|假如|要是|若|只要|除非|一旦|万一|等到|等)"
    r"([^，,。；;！？：]{1,60}?)(?:[，,]?(?:就|才|再|则|必须)|[时后](?=[，,]))"
)
_UNRESOLVED_CONDITION = re.compile(
    r"(?:如果|假如|要是|若|等到|等)(?:真(?:的)?)?(?:有|到)?"
    r"(?:那一?天|那一?次|那个时候|那时候)"
)
_ANNIVERSARY_DATE = re.compile(
    r"(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]"
)
_EN_MONTH = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_EN_DAY = r"(?:[12][0-9]|3[01]|0?[1-9])(?:st|nd|rd|th)?"
_EN_BODY_DATE = re.compile(
    rf"\b(?:(?:as of|on|by|from|to|until|through|before|after|since)\s+)?"
    rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|(?:{_EN_MONTH})\.?\s+{_EN_DAY}(?:,?\s+\d{{4}})?"
    rf"|{_EN_DAY}\s+(?:{_EN_MONTH})(?:\s+\d{{4}})?)\b",
    re.IGNORECASE,
)
_ISO_EVENT_DATE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_EN_IDENTITY_LEAD = re.compile(r"^The user is an?\s", re.IGNORECASE)


def _age(current, stamp):
    return (v.day(current) - v.day(stamp)).days


def review_retry_reason(reason, language):
    """Localize review feedback produced by the program, keeping the model's reason."""
    if reason == "原意审未能完成":
        return localized_text(
            language, reason, "The source consistency check did not complete.",
            "出典との整合確認が完了しなかった。",
        )
    prefix = "门名和日记对不上："
    if reason.startswith(prefix):
        return localized_text(
            language, prefix, "The doorway name disagrees with the diary: ",
            "扉名が日記と一致しない：",
        ) + reason[len(prefix):]
    return reason


def _request(kind, rows, errors, caller, directory):
    language = getattr(caller, "language", "zh")
    if kind == "memory_weight":
        errors = {mid: review_retry_reason(reason, language) for mid, reason in errors.items()}
    task = json.dumps(wire_values(rows, language), ensure_ascii=False) + localized_text(
        language, "\n【只改这些编号和问题】\n",
        "\n【Repair only these IDs and issues】\n", "\n【該当番号と問題だけを修正】\n",
    )
    return degradation.recover_rows(
        caller,
        kind,
        v.prompt(kind, language=language),
        task + json.dumps(errors, ensure_ascii=False),
        directory,
        list_key="decisions",
    )


def _coverage(input_ids, rows, field):
    counts = Counter(row[field] for row in rows)
    unexpected = counts.keys() - input_ids
    if unexpected:
        return {item_id: "unexpected_id" for item_id in input_ids}
    return {
        item_id: "id_missing_or_duplicate"
        for item_id in input_ids
        if counts[item_id] != 1
    }


def decision_errors(input_ids, decisions, rejected, field):
    errors = _coverage(input_ids, decisions, field)
    format_errors = degradation.decision_format_errors(rejected, input_ids, field)
    for item_id in format_errors:
        errors.setdefault(item_id, "id_missing_or_duplicate")
    return errors, format_errors


def _source(memory):
    view = v.memory_source(memory)
    if view.get("origin") == "background_event":
        for name in ("title", "happened", "why", "later"):
            view[name] = v.fallback_memory_text(view.get(name) or "")
    return {
        name: view.get(name)
        for name in (
            "memory_id",
            "date_start",
            "date_end",
            "title",
            "happened",
            "why",
            "later",
        )
    }


def review(rows, label, caller, directory, *, diary_sources=None, format_errors=None):
    """Reuse the v8 review response and coverage check."""
    if not rows:
        return {}
    format_failures = [] if format_errors is not None else None
    try:
        failures = aging.review_rows(
            "timeline_review",
            [
                dict(
                    type=label,
                    text=text,
                    source=(diary_sources or {}).get(m["memory_id"]) or _source(m),
                )
                for m, text in rows
            ],
            caller,
            directory,
            **(
                {"format_failures": format_failures}
                if format_failures is not None
                else {}
            ),
        )
    except (ValueError, v.runtime.Layer2RuntimeError) as exc:
        if getattr(exc, "fatal_trial", False):
            raise
        failures = dict.fromkeys(range(len(rows)), "原意审未能完成")
        if format_failures is not None and degradation.is_response_format_failure(exc):
            format_failures.append(
                (range(len(rows)), degradation.format_code(exc), "batch")
            )
    for indices, code, _ in format_failures or ():
        for index in indices:
            format_errors[rows[index][0]["memory_id"]] = code
            failures[index] = "原意审未能完成"
    return {rows[index][0]["memory_id"]: reason for index, reason in failures.items()}


def _sources(fact, by_id):
    parent_id = fact.get("split_from")
    return (by_id[parent_id], fact) if parent_id else (fact,)


def last_fact_mention(fact, current, by_id, *, include_edits=True):
    """Use real source days and applied editorial revisions, including split sources."""
    sources = _sources(fact, by_id)
    dates = {
        v.iso(stamp)
        for source in sources
        for key in ("source_dates", "mentioned_on")
        for stamp in source.get(key, ())
        if v.day(stamp) <= v.day(current)
    }
    dates.update(
        revision["until"]
        for source in sources
        for revision in source.get("previous_statements", ())
        if include_edits
        and revision.get("reason") == "row_rewrite"
        and revision["until"] <= min(v.iso(current), source["last_updated_on"])
    )
    if not include_edits:
        dates.update(
            v.display_last_mentioned(source)
            for source in sources
            if source.get("row_rewrite_clock")
        )
        dates = {stamp for stamp in dates if v.day(stamp) <= v.day(current)}
    first = min(v.iso(source["first_observed_on"]) for source in sources)
    return max(dates, default=min(first, v.iso(current)))


def _source_span(fact, current, by_id):
    sources = _sources(fact, by_id)
    dates = [
        v.iso(d)
        for source in sources
        for d in source.get("source_dates", ())
        if v.day(d) <= v.day(current)
    ]
    first = min(
        dates, default=min(v.iso(sources[0]["first_observed_on"]), v.iso(current))
    )
    if len(sources) > 1:
        latest = max(dates, default=first)
        return latest, latest
    last = first if fact["kind"] == "一次" else max(dates, default=first)
    return first, last


def written_dates(statement):
    return [
        (int(year) if year else None, int(month), int(day))
        for pattern in (_ANNIVERSARY_DATE, _ISO_EVENT_DATE)
        for year, month, day in pattern.findall(statement)
    ]


def verified_event_date(value, statement, current):
    if not value:
        return None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("event_date_invalid")
    try:
        stamp = v.day(value)
    except ValueError:
        raise ValueError("event_date_invalid") from None
    if stamp > v.day(current):
        raise ValueError("event_date_in_future")
    numeric_match = any(
        (year is None or year == stamp.year)
        and month == stamp.month
        and day == stamp.day
        for year, month, day in written_dates(statement)
    )
    english_match = any(
        parse_memory_date(written, default_year=stamp.year) == stamp
        for written in re.findall(rf"\b{EN_MEMORY_DATE_PATTERN}\b", statement)
    )
    if not (numeric_match or english_match):
        raise ValueError("event_date_not_in_statement")
    return stamp.isoformat()


def _needs_agreement_repair(original, agreement, siblings):
    text = agreement["statement"]
    if _UNRESOLVED_CONDITION.search(text) and any(
        child["kind"] in ("一次", "现状") for child in siblings
    ):
        return True
    # An explicit condition moved into a different piece is still a broken split.
    return any(
        condition not in text
        and any(condition in child["statement"] for child in siblings)
        for condition in _CONDITION.findall(original["statement"])
    )


def repair_split_agreements(state, current, directory, *, language="zh"):
    by_id = {fact["fact_id"]: fact for fact in state["facts"]}
    repaired = []
    audit_path = Path(directory) / "agreement-repair-audit.json"
    for fid, original in by_id.items():
        retirement = original.get("retired") or {}
        if retirement.get("basis") != "split":
            continue
        children = [by_id[cid] for cid in retirement["into"] if cid in by_id]
        if not any(child["status"] == "current" for child in children):
            continue
        if not any(
            _needs_agreement_repair(
                original,
                child,
                [sibling for sibling in children if sibling is not child],
            )
            for child in children
            if child["kind"] == "约定" and child["status"] == "current"
        ):
            continue
        try:
            repair = aging.unsplit_agreement(by_id, fid, current, language=language)
        except (KeyError, ValueError) as exc:
            v.runtime._write_json_atomic(
                audit_path,
                dict(repaired=repaired, failed=dict(fact_id=fid, reason=str(exc))),
            )
            raise v.runtime.Layer2RuntimeError(
                f"timeline_unsplit_failed:{fid}"
            ) from exc
        repaired.append(dict(original_id=fid, **repair))
    v.runtime._write_json_atomic(audit_path, dict(repaired=repaired))
    return repaired


def _shared_event_evidence(fact, memory, source_date):
    """Count distinct matching excerpts from the source day being sorted."""

    def excerpts(item):
        normalized = set()
        for entry in item.get("evidence_history", ()):
            if entry["source_date"] != source_date:
                continue
            for text in entry["evidence_excerpts"]:
                normalized.add(
                    "".join(
                        char
                        for char in unicodedata.normalize("NFKC", text)
                        if not char.isspace()
                        and not unicodedata.category(char).startswith("P")
                    )
                )
        normalized.discard("")
        return normalized

    if memory["date_end"] != source_date:
        return 0
    existing = excerpts(memory)
    return sum(
        any(text in other or other in text for other in existing)
        for text in excerpts(fact)
    )


def sort_events(state, current, caller, directory, *, fact_ids=None):
    language = normalize_reply_language(getattr(caller, "language", None))
    by_id = {f["fact_id"]: f for f in state["facts"]}
    classification = state.get("classification_v8_done")
    fallback = (
        set(classification.get("fallback", ()))
        if isinstance(classification, dict)
        else set()
    )
    candidates = {
        fid: f
        for fid, f in by_id.items()
        if f["status"] == "current"
        and not f.get("named_resident")
        and f["block"] in v.FACT_BLOCKS
        and f.get("kind") in ("现状", "一次")
        and (fact_ids is None or fid in fact_ids or f.get("pending_event_sort"))
    }
    skipped = sorted(candidates.keys() & fallback)
    candidates = {fid: f for fid, f in candidates.items() if fid not in fallback}
    spans = {
        fid: _source_span(fact, current, by_id) for fid, fact in candidates.items()
    }
    rows = [
        dict(
            fact_id=fid,
            block=f["block"],
            kind=f["kind"],
            source_date=spans[fid][1],
            statement=f["statement"],
        )
        for fid, f in candidates.items()
    ]
    audit = dict(
        batches=0,
        selected_ids=list(candidates),
        skipped_classification_fallback=skipped,
        decisions=[],
        retries=[],
        unresolved=[],
        folded_into=[],
    )
    for offset in range(0, len(rows), BATCH_SIZE):
        pending = rows[offset : offset + BATCH_SIZE]
        audit["batches"] += 1
        errors = {}
        for attempt in range(2):
            by_id = {row["fact_id"]: row for row in pending}
            result, rejected = _request(
                "event_sort",
                pending,
                errors,
                caller,
                Path(directory)
                / f"batch_{offset // BATCH_SIZE + 1:02d}"
                / str(attempt),
            )
            v.validate_schema("event_sort", result)
            decisions = result["decisions"]
            errors, format_errors = decision_errors(
                by_id.keys(), decisions, rejected, "fact_id"
            )
            for choice in decisions:
                fid = choice["fact_id"]
                if fid in errors or fid not in by_id:
                    continue
                dest = choice["destination"]
                start, stamp = spans[fid]
                fact = candidates[fid]
                record = dict(choice)
                # A move retires the whole row, including any standing identity
                # at its start. A later anecdote cannot make that safe.
                if (
                    language == "en"
                    and dest != "background"
                    and fact["kind"] == "现状"
                    and fact.get("temporal_class") in ("ongoing", "persistent")
                    and _EN_IDENTITY_LEAD.match(fact["statement"])
                ):
                    record.update(
                        model_destination=dest,
                        destination="background",
                        event_date=None,
                        reason="The row includes the user's standing identity.",
                    )
                    dest = "background"
                try:
                    event_date = verified_event_date(
                        record.get("event_date"), fact["statement"], current
                    )
                except ValueError as exc:
                    errors[fid] = str(exc)
                    continue
                if event_date:
                    start = stamp = event_date
                age = _age(current, stamp)
                if dest == "archive" and age < EVENT_DAYS:
                    errors[fid] = "date_outside_destination"
                    continue
                if dest == "memory":
                    source_date = spans[fid][1]
                    matches = [
                        (count, memory)
                        for memory in state["memories"]
                        if memory["status"] == "current"
                        if (count := _shared_event_evidence(fact, memory, source_date))
                    ]
                    if matches:
                        count, memory = min(
                            matches,
                            key=lambda match: (
                                -match[0],
                                match[1].get("origin") != "daily",
                                match[1]["memory_id"],
                            ),
                        )
                        mid = memory["memory_id"]
                        memory["source_fact_ids"] = list(
                            dict.fromkeys([*memory.get("source_fact_ids", ()), fid])
                        )
                        memory["source_dates"] = sorted(
                            set(memory.get("source_dates", ()))
                            | set(fact.get("source_dates") or [start])
                            | {
                                entry["source_date"]
                                for entry in fact["evidence_history"]
                            }
                        )
                        history = memory.setdefault("evidence_history", [])
                        seen = {
                            (entry["source_date"], entry["evidence_type"], text)
                            for entry in history
                            for text in entry["evidence_excerpts"]
                        }
                        for entry in fact["evidence_history"]:
                            prefix = (entry["source_date"], entry["evidence_type"])
                            new_excerpts = []
                            for text in entry["evidence_excerpts"]:
                                key = (*prefix, text)
                                if key not in seen:
                                    seen.add(key)
                                    new_excerpts.append(text)
                            if new_excerpts:
                                history.append(
                                    dict(entry, evidence_excerpts=new_excerpts)
                                )
                        audit["folded_into"].append(
                            dict(fact_id=fid, memory_id=mid, shared_excerpts=count)
                        )
                    else:
                        mid = v.next_id("mem", start, state["memories"], "memory_id")
                        original = v.fallback_memory_text(fact["statement"])
                        title = _event_clauses(original, language=language)[0]
                        memory = v._blank_memory(
                            mid,
                            start,
                            stamp,
                            title,
                            original,
                            "",
                            "",
                            current,
                            origin="background_event",
                        )
                        memory.update(
                            source_fact_ids=[fid],
                            source_dates=fact.get("source_dates") or [start],
                            evidence_history=copy.deepcopy(fact["evidence_history"]),
                            reading_line=background_event_fallback(
                                memory, current, language=language
                            ) or None,
                            line_mode="近",
                            line_written_on=v.iso(current),
                        )
                        if event_date:
                            memory["event_date"] = event_date
                        state["memories"].append(memory)
                    v._retire(fact, current, "event_to_memory", choice["reason"], mid)
                    record["memory_id"] = mid
                elif dest == "archive":
                    v._retire(fact, current, "event_archived", choice["reason"])
                fact.pop("pending_event_sort", None)
                audit["decisions"].append(record)
            if not errors:
                break
            pending = [row for row in pending if row["fact_id"] in errors]
            audit["retries" if attempt == 0 else "unresolved"].append(errors)
            if attempt == 1:
                for fid in errors:
                    degradation.defer(candidates[fid], "pending_event_sort")
                degradation.note_errors(audit, "event_sort", errors | format_errors)
    if audit.get("degraded"):
        v.save_json(Path(directory) / "decisions_audit.json", audit)
    return audit


def _weight_errors(row, memory, diary_source=None, *, language="zh"):
    name = row["name"].strip()
    if not row["reason"].strip():
        return "empty_reason"
    if row["weight"] == "light":
        return "light_has_name" if name else None
    if not name or len(name) > prose_validation_limit(25, language) or "\n" in name:
        return "name_length"
    if (language == "zh" and v.reader_user_word(name)) or v.person_word(name) or v.obsolete_words(name):
        return "name_language"
    source = diary_source["diaries"] if diary_source else _source(memory)
    original = "\n".join(str(value or "") for value in source.values())
    if any(
        not v.source_quote_allowed(quote, original)
        for quote, _, _ in v.quote_spans(name)
    ):
        return "invented_quote"
    if v.first_time_count(name, language) and not v.first_time_count(original, language):
        return "invented_first_time"
    return None


def _weight_retry_message(code, name, language="zh"):
    if normalize_reply_language(language) != "zh":
        limit = prose_character_limit(25, language)
        feedback = {
            "name_language": (
                f"Use a name under {limit} characters with the correct subject and no first or second person or relative dates outside quotations.",
                f"{limit}文字以内で主体を正しく示し、引用外の一人称・二人称と相対日付を避ける。",
            ),
            "name_length": (
                f"For heavy, give one line of at most {limit} characters stating who did what.",
                f"heavy なら誰が何をしたか一行{limit}文字以内で書く。",
            ),
            "invented_quote": (
                "Quote only the exact source text. If unsuitable, remove the quotation marks.",
                "引用するのは原文にある発言だけ。適切な原文がなければ引用符を外す。",
            ),
            "invented_first_time": (
                "The source does not explicitly say it was a first. Remove the claim and identify the event.",
                "根拠に初めてと明記されていない。「初めて」を外し、出来事を示す。",
            ),
            "empty_reason": (
                "Give one reason based on information in the memory.", "思い出の記述だけを使って理由を一文書く。",
            ),
            "light_has_name": (
                "Use an empty name for light. Choose heavy only if it merits a name.",
                "light の name は空にする。名前を残すべきときだけ heavy とする。",
            ),
            "id_missing_or_duplicate": (
                "Submit exactly one decision per input ID.", "入力番号ごとに一件だけ決定を出す。",
            ),
            "unexpected_id": (
                "Answer only input IDs, exactly once each.", "提示された番号だけに一度ずつ答える。",
            ),
        }
        if code in feedback:
            return localized_text(language, "", *feedback[code])
        return code

    reader = v.READER_NAME
    intro = f"上次的名字「{name}」没通过："
    if code == "name_language":
        parts = [intro]
        if hits := v.person_word_matches(name):
            people = "、".join(f"“{word}”" for word in hits)
            parts.append(
                f"引号外有{people}，名字里引号外不用“你”“我”“咱”，"
                f"指 {reader} 写 {reader}，指凛祢写凛祢，"
                f"“咱妈”“咱爸”写成 {reader}的母亲、{reader}的父亲；"
            )
        if v.reader_user_word(name):
            parts.append(f"写了“用户”，指 {reader} 的地方写 {reader}；")
        if hits := v.obsolete_words(name):
            words = "、".join(f"“{word}”" for word in hits)
            parts.append(f"有{words}这种过些天就不准的说法，名字里不写相对的日子；")
        parts.append(
            f"改完整个名字仍不超过 25 个字（{reader} 算 {len(reader)} 个字），"
            "太长就换个更短的说法。"
        )
        return "".join(parts)
    if code == "name_length":
        if not name:
            return "判 heavy 要给名字：不超过 25 个字，写明谁做的、做了什么。"
        if len(name) > 25:
            return (
                f"上次的名字「{name}」有 {len(name)} 个字，超过 25 个字"
                f"（{reader} 算 {len(reader)} 个字）。换个更短的说法，只留谁做的、做了什么。"
            )
        return "上次的名字分成了几行：名字只写一行，不超过 25 个字。"
    if code == "invented_quote":
        return (
            intro + "引号里的话在给你的来源里找不到原字。"
            "引号里只放来源里的原话，照原字；没有合适的原话就不用引号。"
        )
    if code == "invented_first_time":
        return (
            intro + "写了“第一次”这类说法，可给你的来源里没有明写是第一次。"
            "名字里去掉它，直接说这件事。"
        )
    return {
        "empty_reason": "上次没写理由：每件给一句理由，只用这件回忆里已有的话。",
        "light_has_name": "上次判了 light 却填了名字：light 的 name 填空字符串；觉得该留名字就判 heavy。",
        "id_missing_or_duplicate": "上次这个编号没有恰好回答一次：每个输入编号给一条决定，不多不少。",
        "unexpected_id": "上次的回答里有输入里没有的编号：只回答输入里的编号，每个恰好一次。",
    }.get(code, code)


def _append_to_door(state, memory, name):
    month = memory["date_end"][:7]
    door_id = "memory-door-" + month
    door = state.setdefault("memory_doors", {}).setdefault(
        month, dict(door_id=door_id, month=month, door_sources=[], names=[])
    )
    door["door_sources"].append(memory["memory_id"])
    door["names"].append(name.strip())
    memory["faded_into"] = door_id


def _anniversary_hints(line, memory, language="zh"):
    first, last = v.day(memory["date_start"]), v.day(memory["date_end"])
    matches = list(v.ANNIVERSARY_DATE.finditer(line))
    result = []
    for i, match in enumerate(matches):
        if not any(
            (stamp := v.promise_dates.written_date(match[0], year)) and first <= stamp <= last
            for year in range(first.year, last.year + 1)
        ):
            continue
        end = matches[i + 1].start() if i + 1 < len(matches) else len(line)
        suffix = line[match.end() : end].strip()
        parenthetical = re.match(r"[（(]([^）)]+)[）)]", suffix)
        if parenthetical:
            name = parenthetical[1]
        else:
            name = re.split(r"[、，,；;。！？]", suffix, maxsplit=1)[0].strip()
            name = name.lstrip("：:").removeprefix("是").strip()
        if not name:
            prefix = re.split(r"[、，,；;。！？]", line[: match.start()])[-1].strip()
            name = prefix.rstrip("：:").split("定在", 1)[0] or match[0]
        result.append(localized_text(language, f"落在纪念日上（{name}）",
                                     f"Falls on a listed special date ({name})", f"記念日に当たる（{name}）"))
    return list(dict.fromkeys(result))


def _deferred_for_diary(memory, current):
    today = v.iso(current)
    last = memory.get("door_diary_deferral", {})
    if last.get("on") == today:
        return last["days"] >= 3
    yesterday = v.iso(v.day(current) - timedelta(days=1))
    days = last["days"] + 1 if last.get("on") == yesterday else 1
    memory["door_diary_deferral"] = dict(on=today, days=days)
    return days >= 3


def weigh_memories(state, memories, current, caller, directory, *, history=None, read_diary=None, language=None):
    language = normalize_reply_language(language or getattr(caller, "language", None))
    anniversaries = state.get("anniversaries", {}).get("line", "")
    audit = dict(
        batches=0,
        selected_ids=[m["memory_id"] for m in memories],
        heavy_ids=[],
        light_ids=[],
        retried_ids=[],
        deferred_ids=[],
    )
    diary_audit = dict(checks=[], calls=0, repaired=[], not_collected=[], downgraded=[])
    audit["diary_review"] = diary_audit
    for offset in range(0, len(memories), BATCH_SIZE):
        pending = memories[offset : offset + BATCH_SIZE]
        audit["batches"] += 1
        retry_messages, accepted = {}, {}
        diary_errors, diary_sources = set(), {}
        deferred = {}
        for attempt in range(2):
            by_id = {m["memory_id"]: m for m in pending}
            work = (
                Path(directory) / f"batch_{offset // BATCH_SIZE + 1:02d}" / str(attempt)
            )
            rows = []
            for memory in pending:
                row = dict(**_source(memory), reading_line=memory.get("reading_line"))
                if memory["memory_id"] in diary_sources:
                    row.update(diary_sources[memory["memory_id"]])
                hints = _anniversary_hints(anniversaries, memory, language)
                if hints:
                    row["anniversary_hint"] = "；".join(hints)
                rows.append(row)
            result, rejected = _request(
                "memory_weight", rows, retry_messages, caller, work
            )
            v.validate_schema("memory_weight", result)
            choices = result["decisions"]
            errors, format_errors = decision_errors(
                by_id.keys(), choices, rejected, "memory_id"
            )
            valid = {}
            for choice in choices:
                mid = choice["memory_id"]
                if mid not in by_id or mid in errors:
                    continue
                problem = _weight_errors(
                    choice, by_id[mid], diary_sources.get(mid),
                    language=language,
                )
                if problem:
                    errors[mid] = problem
                else:
                    valid[mid] = choice
            local_errors = errors.copy()
            review_format_errors = {}
            semantic_errors = review(
                [
                    (by_id[mid], row["name"])
                    for mid, row in valid.items()
                    if row["weight"] == "heavy"
                ],
                "门名",
                caller,
                work / "review",
                diary_sources=diary_sources,
                format_errors=review_format_errors,
            )
            errors.update(semantic_errors)
            if attempt == 1:
                # On a diary-directed retry the existing semantic check also uses
                # the diary. A rejection there leaves the same mismatch unresolved.
                for mid in diary_sources.keys() & semantic_errors.keys():
                    if semantic_errors[mid] in (
                        "原意审未能完成",
                        "review_coverage_mismatch",
                    ):
                        continue
                    if _deferred_for_diary(by_id[mid], current):
                        valid[mid] = dict(
                            weight="light", reason="door_diary_unresolved"
                        )
                        diary_audit["downgraded"].append(mid)
                        del errors[mid]
            if read_diary is not None or history is not None:
                items = {
                    mid: diary.event_row(
                        _source(by_id[mid]),
                        row["name"],
                        read_diary or (lambda stamp: diary.read_diary(history, stamp)),
                    )
                    for mid, row in valid.items()
                    if mid not in errors and row["weight"] == "heavy"
                }
                verdicts = diary.review(
                    "door_diary_review",
                    items,
                    caller,
                    work / "diary_review",
                    diary_audit,
                )
                for mid, record in verdicts.items():
                    verdict, reason = record["verdict"], record["reason"]
                    if verdict == "consistent":
                        if mid in diary_errors:
                            diary_audit["repaired"].append(mid)
                    elif verdict == "failed":
                        valid.pop(mid)
                        audit["deferred_ids"].append(mid)
                        if code := record.get("degraded_code"):
                            deferred[mid] = ("door_diary_review", code)
                        diary_errors.add(mid)
                    else:
                        diary_errors.add(mid)
                        if attempt == 0:
                            diary_sources[mid] = {
                                key: items[mid][0][key]
                                for key in ("diaries", "previous_day")
                            }
                        elif _deferred_for_diary(by_id[mid], current):
                            valid[mid] = dict(
                                weight="light", reason="door_diary_unresolved"
                            )
                            diary_audit["downgraded"].append(mid)
                            continue
                        errors[mid] = "门名和日记对不上：" + reason
            accepted.update(
                {mid: row for mid, row in valid.items() if mid not in errors}
            )
            if not errors:
                break
            audit["retried_ids" if attempt == 0 else "deferred_ids"].extend(
                sorted(errors)
            )
            pending = [m for m in pending if m["memory_id"] in errors]
            if attempt == 0:
                names = {row["memory_id"]: row["name"].strip() for row in choices}
                retry_messages = {
                    mid: _weight_retry_message(reason, names.get(mid, ""), getattr(caller, "language", "zh"))
                    if mid in local_errors and mid not in semantic_errors
                    else reason
                    for mid, reason in errors.items()
                }
            if attempt == 1:
                deferred.update(
                    {
                        mid: (
                            "timeline_review"
                            if mid in semantic_errors
                            else "memory_weight",
                            format_errors.get(
                                mid, review_format_errors.get(mid, reason)
                            ),
                        )
                        for mid, reason in errors.items()
                        if reason != "原意审未能完成" or mid in review_format_errors
                    }
                )
        diary_audit["not_collected"].extend(
            mid
            for mid in sorted(diary_errors)
            if accepted.get(mid, {}).get("weight") != "heavy"
        )
        # Append in source-date order, including when a name only passed the retry.
        for memory in memories[offset : offset + BATCH_SIZE]:
            mid = memory["memory_id"]
            if mid not in accepted:
                if mid in deferred:
                    step, code = deferred[mid]
                    previous = memory.get("pending_memory_weight", {})
                    memory["pending_memory_weight"] = dict(
                        count=previous.get("count", 0) + 1,
                        keep_previous_line=(
                            previous.get("keep_previous_line", False)
                            or _age(current, memory["date_end"]) == EVENT_DAYS
                        ),
                    )
                    degradation.note(audit, step, [mid], code)
                continue
            memory.pop("pending_memory_weight", None)
            choice = accepted[mid]
            memory["faded_on"] = v.iso(current)
            memory["timeline_weight"] = dict(
                weight=choice["weight"], reason=choice["reason"]
            )
            if choice["weight"] == "heavy":
                _append_to_door(state, memory, choice["name"])
            audit[choice["weight"] + "_ids"].append(mid)
    if audit.get("degraded"):
        v.save_json(Path(directory) / "decisions_audit.json", audit)
    return audit


def memory_window(state, current):
    visible = sorted(
        (
            m
            for m in state["memories"]
            if m["status"] == "current" and not m.get("faded_on")
        ),
        key=lambda m: (m["date_end"], m["date_start"], m["memory_id"]),
    )
    near = [m for m in visible if 0 <= _age(current, m["date_end"]) < EVENT_DAYS]
    aged = [m for m in visible if _age(current, m["date_end"]) >= EVENT_DAYS]
    return near, aged


def advance(state, current, caller, examples, directory, *, history=None, read_diary=None, language=None):
    language = normalize_reply_language(language or getattr(caller, "language", None))
    state["memory_timeline_version"] = VERSION
    near, aged = memory_window(state, current)
    lines = [
        memory["memory_id"]
        for memory in near
        if (
            memory.get("reading_line_version") != VERSION
            or memory.get("line_stale")
            or not memory.get("reading_line")
            or v.memory_text_errors(
                memory["reading_line"], memory, current, timeline=True, language=language
            )
        )
    ]
    with failure_stage("写回忆句"):
        metrics = v.call_memory_lines(
            state, current, lines, caller, examples, directory
        )
        metrics["selected_ids"] = lines
    with failure_stage("判回忆轻重"):
        return metrics, weigh_memories(
            state,
            aged,
            current,
            caller,
            Path(directory) / "memory_weight",
            history=history,
            read_diary=read_diary,
            language=language,
        )


def assemble(state, current, *, previous_rows=(), language="zh"):
    lines = []
    anniversary = state["anniversaries"]["line"]
    if anniversary:
        lines.append(dict(text=localized_text(language, *v.ANNIVERSARY_LABELS) + anniversary, source_ids=["anniversaries"]))
    for _, door in sorted(state.get("memory_doors", {}).items()):
        lines.append(memory_door_line(door, language=language))
    memories, aged = memory_window(state, current)
    prior_by_id = {
        row["source_ids"][0]: row
        for row in previous_rows
        if len(row["source_ids"]) == 1
    }
    held = [
        prior_by_id[m["memory_id"]]
        for m in aged
        if m.get("pending_memory_weight", {}).get("keep_previous_line")
        and m["memory_id"] in prior_by_id
    ]
    lines.extend(held)
    for memory in memories:
        text = short_fallback(memory, current, language=language)
        if not text:
            continue
        date = v.date_label(memory["date_start"], memory["date_end"], current, language)
        lines.append(dict(text=date + localized_text(language, "：", ": ", "：") + text, source_ids=[memory["memory_id"]]))
    return dict(
        block=4,
        title=v.block_title(4, language),
        lines=lines,
        omitted=[],
        rendered_on=v.iso(current),
        render_mode="assembled",
        hint_snapshot={},
        needs_rerender=False,
    )


def memory_door_line(door, *, language="zh"):
    year, month = door["month"].split("-")
    # Keep all reverse links to the source memories even when the display
    # names of two of those memories happen to be identical.
    label = localized_text(
        language, f"门｜{year}年{int(month)}月：",
        f"Door｜{MONTH_NAMES[int(month) - 1]} {year}: ", f"扉｜{year}年{int(month)}月：",
    )
    return dict(
        text=label + localized_text(language, "、", " / ", "、").join(dict.fromkeys(door["names"])),
        source_ids=[door["door_id"]],
    )


def apply_manual_door_edits(state, added, removed, current, changes, *, language="zh"):
    """Treat an existing monthly door as an edit of its labels and reverse links."""
    doors = state.get("memory_doors", {})
    rows_by_source = {tuple(row["source_ids"]): row for row in removed}
    removed_doors = {
        month: door
        for month, door in doors.items()
        if (door["door_id"],) in rows_by_source
    }
    revised = {}
    ambiguous_deletion = False
    for text in added:
        match = re.fullmatch(r"(?:门|扉)｜([0-9]{4})年([0-9]{1,2})月：(.+)", text)
        english = re.fullmatch(r"Door｜(" + "|".join(MONTH_NAMES) + r") ([0-9]{4}): (.+)", text)
        if match:
            month = f"{match[1]}-{int(match[2]):02d}"
            names = [name.strip() for name in match[3].split("、")]
        elif english:
            month = f"{english[2]}-{MONTH_NAMES.index(english[1]) + 1:02d}"
            names = [name.strip() for name in english[3].split(" / ")]
        else:
            month, names = "", []
        if month not in removed_doors:
            # An invalid date, changed month or unidentifiable line may be an edit.
            # Keep unmatched old doors because a deletion cannot be inferred here.
            logger.warning("[第二层记忆] manual_door_unmatched_line")
            ambiguous_deletion = True
            continue
        revised.setdefault(month, []).append(names)

    rows = []
    for month, door in removed_doors.items():
        door_id = door["door_id"]
        old_row = rows_by_source.pop((door_id,))
        if month not in revised:
            if ambiguous_deletion:
                rows.append(old_row)
            else:
                del doors[month]
                changes.append(localized_text(language, f"块4 删了门：{door_id}", f"Block 4, removed doorway {door_id}.", f"第4欄の扉 {door_id} を削除。"))
            continue
        replacement = revised[month]
        old_names = list(dict.fromkeys(door["names"]))
        if (
            len(replacement) != 1
            or not all(replacement[0])
            or len(door["names"]) != len(door["door_sources"])
        ):
            logger.warning("[第二层记忆] manual_door_invalid_edit:{}", door_id)
            rows.append(old_row)
            continue
        names = replacement[0]
        if len(names) == len(old_names):
            rename = dict(zip(old_names, names))
            for name in old_names:
                if name != rename[name]:
                    door.setdefault("previous_names", []).append(
                        dict(name=name, until=v.iso(current))
                    )
            door["names"] = [rename[name] for name in door["names"]]
            if names != old_names:
                changes.append(localized_text(language, f"块4 改了门名：{door_id}", f"Block 4, edited the names in doorway {door_id}.", f"第4欄の扉名 {door_id} を修正。"))
        elif (
            len(names) < len(old_names)
            and len(set(names)) == len(names)
            and (set(names) <= set(old_names))
        ):
            kept = [
                (name, source)
                for name, source in zip(door["names"], door["door_sources"])
                if name in names
            ]
            door["names"] = [name for name, _ in kept]
            door["door_sources"] = [source for _, source in kept]
            changes.append(localized_text(language, f"块4 删了门名：{door_id}", f"Block 4, removed a name in doorway {door_id}.", f"第4欄の扉名 {door_id} の名前を削除。"))
        else:
            logger.warning("[第二层记忆] manual_door_invalid_edit:{}", door_id)
            rows.append(old_row)
            continue
        rows.append(memory_door_line(door, language=language))

    rows.extend(rows_by_source.values())
    return rows


def _localized_sentence(text, language):
    if language == "en":
        text = re.sub(r"\s*[,;:]+\s*(?=[.!?。！？]?$)", "", text).rstrip()
        if not text:
            return ""
    punctuation = {
        "en": {"。": ".", "！": "!", "？": "?"},
        "ja": {".": "。", "!": "！", "?": "？"},
    }[language]
    if text[-1] in punctuation:
        return text[:-1] + punctuation[text[-1]]
    if text.endswith((".", "。", "！", "？", "!", "?")):
        return text
    return text + ("." if language == "en" else "。")


def short_fallback(memory, current, *, language="zh"):
    if memory.get("origin") == "background_event":
        reading = (memory.get("reading_line") or "").strip()
        if reading:
            if language != "zh":
                reading = _localized_sentence(reading, language)
            elif not reading.endswith(("。", "！", "？", "!", "?")):
                reading += "。"
        if (
            reading
            and not memory.get("line_stale")
            and _valid_event_line(reading, memory, current, language=language)
        ):
            return reading
        return background_event_fallback(memory, current, language=language)
    for source in (memory.get("reading_line"), memory.get("happened"), memory["title"]):
        if not source:
            continue
        text = v.fallback_memory_text(v.clean(source))
        if not v.memory_text_errors(text, memory, current, timeline=True, language=language) and not (
            v.reader_user_word(text) or v.person_word(text) or v.obsolete_words(text)
        ):
            return text
    return ""


def _body_date_pattern(language):
    if language == "en":
        return _EN_BODY_DATE
    if language == "ja":
        return re.compile(rf"(?:{v.BODY_DATE.pattern})(?:には|から|まで|より|に|の|は)?、?")
    return v.BODY_DATE


def _without_body_dates(text, *, language="zh"):
    edge = r"[\s，、；：,;:~～\-—]"
    dates = _body_date_pattern(language)

    def remove_date(match):
        if match.lastgroup == "date":
            return ""
        bracket = match[0]
        parts = dates.split(bracket[1:-1])
        if len(parts) == 1:
            return bracket
        remaining = "".join(parts)
        if re.fullmatch(rf"(?:{edge}|[至到])*", remaining):
            return ""
        if re.fullmatch(edge + "*", parts[0]):
            remaining = re.sub("^" + edge + "+", "", remaining)
        if re.fullmatch(edge + "*", parts[-1]):
            remaining = re.sub(edge + "+$", "", remaining)
        return bracket[0] + remaining + bracket[-1]

    result = re.sub(
        rf"（[^（）()]*）|\([^（）()]*\)|(?P<date>{dates.pattern})",
        remove_date,
        text,
        flags=dates.flags,
    )
    if language == "en" and result != text:
        result = re.sub(r"[ \t]+([,;:.!?])", r"\1", result)
        result = re.sub(r"[ \t]{2,}", " ", result).lstrip(" ,")
        return result[:1].upper() + result[1:]
    return result


def _event_clauses(text, *, language="zh"):
    text = _without_body_dates(v.fallback_memory_text(text), language=language)
    edge = " ，、。：；！？." if language == "en" else " ，、。：；！？"
    return [
        part.strip(edge)
        for part in re.split(r"[，。；！？,;!?\n]+", text)
        if part.strip(edge)
    ] or [""]


def _valid_event_line(text, memory, current, *, language="zh"):
    return not (
        v.memory_text_errors(text, memory, current, timeline=True, language=language)
        or _body_date_pattern(language).search(text)
        or v.reader_user_word(text)
        or v.person_word(text)
        or v.obsolete_words(text)
    )


def background_event_fallback(memory, current, *, language="zh"):
    text = _without_body_dates(v.fallback_memory_text(memory["happened"]), language=language)
    text = re.split(r"[。！？!?\n]", text, maxsplit=1)[0].strip(" ，、：；")
    ends = [
        len(text),
        *(m.start() for m in reversed(list(re.finditer(r"[，；,;]", text)))),
    ]
    for end in ends:
        body = text[:end].rstrip(" ，、：；")
        if not body:
            continue
        sentence = (
            body + "。" if language == "zh" else _localized_sentence(body, language)
        )
        if _valid_event_line(sentence, memory, current, language=language):
            return sentence
    return ""


def reshape_once(
    state,
    projection,
    current,
    caller,
    examples,
    directory,
    *,
    edited_overview=None,
    rewrite_document=None,
    rewrite_reference=None,
):
    """Reshape a supplied publication and atomically save each completed step."""
    from . import layer2_plans, layer2_row_rewrites

    directory = Path(directory)
    language = normalize_reply_language(getattr(caller, "language", None))
    if (rewrite_document is None) != (rewrite_reference is None):
        raise v.runtime.Layer2RuntimeError("rewrite_inputs_missing")
    identity = hashlib.sha256(
        json.dumps(
            [
                state,
                projection,
                v.iso(current),
                edited_overview,
                rewrite_document,
                rewrite_reference,
            ],
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    checkpoint = directory / "reshape-checkpoint.json"
    state, projection = copy.deepcopy(state), copy.deepcopy(projection)
    original = copy.deepcopy(state)
    audits = {}
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if (
            saved["source"] != identity
            or tuple(saved["steps"]) != STEPS[: len(saved["steps"])]
        ):
            raise v.runtime.Layer2RuntimeError("timeline_checkpoint_source_mismatch")
        state, projection, audits = saved["state"], saved["projection"], saved["steps"]
        original = saved["before_facts"]
    elif state.get("memory_timeline_version"):
        raise v.runtime.Layer2RuntimeError("timeline_already_migrated")

    edits = (
        layer2_row_rewrites.parse_table(rewrite_document)
        if rewrite_document is not None
        else ()
    )
    for step in STEPS[len(audits) :]:
        path = directory / step
        if step == "manual":
            projection, _, _, audit = v.apply_manual_edits(
                state, projection, edited_overview, current, language=language
            )
            original = copy.deepcopy(state)
        elif step == "classification":
            audit = aging.classify_once(state, current, caller, path)
        elif step == "row_rewrites":
            audit = (
                layer2_row_rewrites.apply_table(
                    state, rewrite_reference, rewrite_document, current, directory
                )
                if rewrite_document is not None
                else dict(skipped=True)
            )
        elif step == "event_sort":
            repairs = repair_split_agreements(state, current, path, language=language)
            audit = sort_events(state, current, caller, path)
            audit["agreement_repairs"] = repairs
        elif step == "plan_retention":
            audit = layer2_plans.decide(state, current, caller, path, migration=True)
        elif step == "memory_timeline":
            state["memory_timeline_version"] = VERSION
            for memory in state["memories"]:
                if memory["status"] != "current":
                    continue
                if memory.get("faded_on"):
                    memory["legacy_faded_on"] = memory.pop("faded_on")
            lines, weights = advance(state, current, caller, examples, path, language=language)
            audit = dict(memory_lines=lines, memory_weight=weights)
        elif step == "render":
            slots = layer2_row_rewrites.dictated_slots(
                state, projection, edits, current
            )
            projection, verbatim_ids, companions = (
                layer2_row_rewrites.prepare_dictated_projection(projection, slots)
            )
            output = copy.deepcopy(projection)
            output["blocks"] = []
            metrics = {}
            for block in v.FACT_BLOCKS:
                rendered, metric = v.call_block_render(
                    state,
                    original,
                    projection,
                    block,
                    current,
                    caller,
                    examples,
                    path,
                    allowed_change_ids=companions,
                    verbatim_ids=verbatim_ids,
                )
                output["blocks"].append(rendered)
                metrics[str(block)] = metric
            output["blocks"].append(assemble(state, current, language=language))
            output["blocks"].sort(key=lambda block: block["block"])
            projection, audit = output, dict(blocks=metrics)
        else:
            fixed = limits.unchanged_ids(original, state["facts"])
            pinned = {
                row["source_ids"][0]
                for group in layer2_row_rewrites.dictated_slots(
                    state, projection, edits, current
                ).values()
                for rows in group.values()
                for row in rows
            }
            touched = {
                block: {
                    fid
                    for row in v._projection_map(projection)[block]["lines"]
                    if not set(row["source_ids"]) <= fixed
                    for fid in row["source_ids"]
                    if fid not in pinned
                }
                for block in (1, 2, 3)
            }
            shortened = limits.enforce_limits(
                state,
                projection,
                current,
                caller,
                examples,
                path,
                changeable_ids=touched,
            )
            state, projection, audit = v._finish(
                state, projection, dict(length_limits=shortened), current
            )
        audits[step] = audit
        v.runtime._write_json_atomic(
            checkpoint,
            dict(
                source=identity,
                state=state,
                projection=projection,
                before_facts=original,
                steps=audits,
            ),
        )
    return state, projection, audits
