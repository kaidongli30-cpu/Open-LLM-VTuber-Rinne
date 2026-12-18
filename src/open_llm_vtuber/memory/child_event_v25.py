"""Opt-in v25 generation: few, short daily events with program-enforced limits.

v25 keeps the v24 checks (anchors, quotation provenance, similar titles) and adds
the rules decided on 2026-11-19: a day holds 0 to ``MAX_EVENTS`` events, each
description is at most ``MAX_DESCRIPTION_CHARS`` characters (whitespace not
counted), and an empty day is a valid, published result.

This module only reuses v23/v24 helpers; the v23/v24 code paths are untouched.
A call is made at most twice per day: the first attempt and one rewrite, either
because the output was not valid JSON for the schema, or because it broke the
count/length rules or a v24 check.

Added on 2026-11-20 (the prompt text stays v25):
* a description that looks cut off (it does not end with a sentence-final mark, or it
  has fewer than ``MIN_DESCRIPTION_CHARS`` characters) is sent back like any other
  flagged event, and the retry text then also says to use Chinese quotation marks only;
* when a rewrite of single events leaves more problems on an event than the first
  attempt had (counted as the events would be published, after the program's own
  quote repair), the first attempt's event is kept and the review says so.

Added on 2026-11-21 (the thinking run's English quotes cut three descriptions in half):
* the output format sent to the local model (Ollama) gives ``description`` a ``pattern``
  (``hooks.finished_description_pattern``): no plain ``"`` or ``'`` and no backslash inside
  (quotations use the Chinese marks), and the last character is a sentence-final mark other
  than the two plain quote marks. Other providers get the format as before;
* with that local output pattern, a description that has a full stop but stops where a
  quotation would start (a speech verb right before the full stop, or a colon followed by
  a sentence-final mark) counts as cut off: ``description_dangling_end``;
* a day whose description is still cut off after the rewrite (``description_no_end_mark``,
  ``description_dangling_end`` or ``description_too_short``) is not published at all:
  ``stage_v25`` raises ``CutOffFailed`` ("截断失败、待重跑"), what is already published stays
  as it is and the day is simply written again by a later run. The thinking draft is never
  used to mend it.

Added on 2026-11-21 (the first real day of the full rewrite lost its good first answer):
* when the rewrite call itself fails (no answer, cut by the loop brake of the local provider,
  timeout, any provider error except the stop time), the first attempt is published as it
  is, like a rewrite that came back worse: the program's checks still run on it (a cut-off
  description or broken quotation marks still keep the day from being published), the
  flags that were sent back stay in the review, and the review and the manifest say that the
  rewrite call failed. A failure of the first call, or of the format retry that has no valid
  first answer behind it, still skips the day. The stop time is never swallowed: the day is
  then written again by a later run.

Added on 2026-11-22 (MON-172 A0: the new card format of the full rewrite):
* a day holds 0 to ``MAX_EVENTS`` (5) events, and the output format allows ``SCHEMA_MAX_EVENTS``
  (7): more than 5 still means one rewrite of the whole day, then the first 5 are kept;
* every event also carries two scene fields, ``scene_places`` (at most 2 words) and
  ``scene_things`` (at most 6): the places and things of that one event, copied from the day's
  diary, later the "door" that lets a spoken word bring the event back. They belong to v25 only
  (``daily.MEMORY_FIELDS``, v2.3 and v24 are unchanged). The output format and
  ``validate_response`` check the structure only (both present, arrays of strings); everything
  else about the words is the program's own check, ``check_scene``: it deletes a word that is
  not in the diary, is a name or a pronoun, is too long, repeats or is over the count, and records
  what it deleted and why. A scene problem never fails, retries or skips a day;
* the card TXT gets one line right under ``时间：`` (``daily_child_events.scene_line``), and the
  review lists each event's scene as the model wrote it and as it was kept.

Added on 2026-11-22 (MON-172 A0b: the first trial's scenes came from other events' sentences and
from the places 凛祢 and 用户 are in every day):
* three scene rules of the prompts changed (the scene words are copied from the sentences that tell
  this one event; "家里" and "宿舍" are no scene unless the diary is more specific; a new place,
  sight or thing counts as a new fact against the last 14 days' event names), and ``check_scene``
  got two more rules for the places. Like the others they only delete a word and record why, they
  never retry or skip a day: ``location_unclear`` (the event's ``location_check`` says the diary
  does not name the place: no place word stays, the things do) and ``everyday_place`` (a place
  word that is only "家", "家里", "宿舍" or "宿舍里" goes, before the count, so it takes up none of
  the 2 places).
"""

from __future__ import annotations

import json
import time
from functools import partial
from pathlib import Path

from . import child_event_hooks as hooks
from . import daily_child_events as daily
from .child_event_trial import DayFormatSkip
from .child_event_v24 import recent_titles, writer_settings
from ..prompt_locale import localized_prompt_path, localized_text
from ..reply_language import prose_character_limit, prose_validation_limit, reply_language_from_conf
from .daily_child_event_providers import (
    DEADLINE_ERROR,
    DailyChildEventGenerationResult,
    DailyChildEventProviderError,
    allows_ollama_fallback,
    default_daily_child_event_settings,
    generate_with_provider,
)

PROMPT_VERSION = "v25"
SYSTEM_PROMPT_NAME = "child_event_system_v25.txt"
TASK_PROMPT_NAME = "child_event_task_v25.txt"
# "Check first, write later": the same task text with the
# four fact checks ahead of the title and the description in the JSON example.
TASK_PROMPT_FIELDS_FIRST_NAME = "child_event_task_v25_fieldsfirst.txt"
# The two scene fields (2026-11-22, MON-172 A0): v25 only, so they are not in
# ``daily.MEMORY_FIELDS`` (v2.3 and v24 keep their format).
SCENE_FIELDS = ("scene_places", "scene_things")
# The order the model writes one event in.  The schema's property order is the order
# the model generates in, so the same order goes into the ``format`` sent to Ollama.
# Everything that reads an event (checks, validation, publication) goes by key name.
# The scene fields come right after ``description``: title and description are written
# first, exactly as before.
FIELDS_FIRST_ORDER = (
    "type",
    "source_fact",
    "subject_check",
    "time_check",
    "location_check",
    "title",
    "description",
    *SCENE_FIELDS,
    "why_independent",
    "salience_check",
    "inference_check",
)
assert set(FIELDS_FIRST_ORDER) == set(daily.MEMORY_FIELDS) | set(SCENE_FIELDS)
# The plain (not "checks first") order: ``daily.MEMORY_FIELDS`` with the scene fields after
# ``description``. It is the order of the plain output format, of the plain task text's JSON
# example and of the events ``validate_response`` returns.
PLAIN_ORDER = (
    "type",
    "title",
    "description",
    *SCENE_FIELDS,
    "why_independent",
    *daily.CHECK_FIELDS,
)
assert set(PLAIN_ORDER) == set(FIELDS_FIRST_ORDER) and len(PLAIN_ORDER) == len(
    FIELDS_FIRST_ORDER
)
# Static limits (2026-11-19; the day's count raised from 3 to 5 on 2026-11-22).
MAX_EVENTS = 5
MAX_DESCRIPTION_CHARS = 150
# A description under this many characters (whitespace not counted) is taken for a cut-off
# stub (decided 2026-11-20 after the thinking run's 24-character 11-07 stub).
MIN_DESCRIPTION_CHARS = 40
# What the model's output format allows. It is wider than MAX_EVENTS on purpose:
# the program, not the grammar, enforces "more than 5: rewrite once, then keep
# the first 5", so the review can show what the writer really did.
SCHEMA_MAX_EVENTS = 7
# The scene words (2026-11-22): how many one event may carry, how long a word may be, and the
# words that are never a scene (names and pronouns, compared without spaces, case-insensitive).
SCENE_LIMITS = {"scene_places": 2, "scene_things": 6}
SCENE_WORD_MAX_CHARS = 12
SCENE_BLOCKED_WORDS = ("凛祢", "用户", "老婆", "我", "你", "他", "她")
# The places that are no scene because 凛祢 and 用户 are in them every day (2026-11-22, MON-172
# A0b): a place word that is one of these, with all spaces and one leading "在" taken out, goes.
# A more specific place that only contains one of them ("宿舍阳台") stays.
SCENE_EVERYDAY_PLACES = ("家", "家里", "宿舍", "宿舍里")
# An event whose ``location_check`` starts with this (spaces taken out) says the diary does not name
# the place it happened in; the prompts teach the model to write exactly this phrase.
LOCATION_UNCLEAR_PREFIX = "原文未明确"
# Why a scene word was deleted: the code kept in ``validation["scene"]`` and the plain words
# the review shows.
SCENE_REASON_TEXT = {
    "location_unclear": "这件事原文没写明地点",
    "empty": "空词",
    "too_long": f"超过 {SCENE_WORD_MAX_CHARS} 个字",
    "name_or_pronoun": "是人名或称呼",
    "not_in_diary": "当天日记里没有这个词",
    "duplicate": "同一件事里重复",
    "everyday_place": "天天待的笼统地方",
    "over_count": f"超出个数（地点最多 {SCENE_LIMITS['scene_places']} 个，东西最多 {SCENE_LIMITS['scene_things']} 个）",
}

__all__ = [
    "CutOffFailed",
    "FIELDS_FIRST_ORDER",
    "MAX_DESCRIPTION_CHARS",
    "MAX_EVENTS",
    "MIN_DESCRIPTION_CHARS",
    "PLAIN_ORDER",
    "PROMPT_VERSION",
    "SCENE_FIELDS",
    "TASK_PROMPT_FIELDS_FIRST_NAME",
    "call_writer",
    "check_scene",
    "cut_off_failure",
    "event_schema",
    "generate_day",
    "stage_v25",
    "validate_response",
    "writer_settings",
]


class CutOffFailed(daily.ValidationError):
    """A description is still cut off after the rewrite: the day is not published.

    A ``ValidationError`` like the quotation-mark failure (the readers of the skipped days
    already know it); its own name makes the log and the rewrite tool's result say why.
    """


def event_schema(
    day: str, fields_first: bool = False, *, finished_descriptions: bool = False, language="zh"
) -> dict:
    """The output format of one call.

    ``finished_descriptions`` adds the ``pattern`` that keeps a description from stopping
    in the middle of the writing (``hooks.finished_description_pattern``). Only the
    description gets it, not the title or the check fields; ``call_writer`` asks for it
    only when the call goes to the local model.

    Every event has the two scene fields (``SCENE_FIELDS``): required arrays of strings that
    say how many words at most (``maxItems``) and nothing about the words themselves; how long a
    word may be, and every other rule on the words, is the program's (``check_scene``).
    """
    schema = daily.event_json_schema(
        day, min_memories=0, max_memories=SCHEMA_MAX_EVENTS, language=language
    )
    items = schema["properties"]["memories"]["items"]
    properties = dict(items["properties"])
    for field in SCENE_FIELDS:
        properties[field] = {
            "type": "array",
            "maxItems": SCENE_LIMITS[field],
            "items": {"type": "string"},
        }
    order = FIELDS_FIRST_ORDER if fields_first else PLAIN_ORDER
    items["properties"] = {field: properties[field] for field in order}
    items["required"] = list(order)
    if finished_descriptions:
        items["properties"]["description"]["pattern"] = (
            hooks.finished_description_pattern(language)
        )
    return schema


def _take_scenes(raw) -> list[dict[str, list[str]]]:
    """Take the scene fields out of every event of a parsed answer, checking only the structure.

    Both fields must be there and must be arrays of strings; that is all. The events are left
    without them so that ``daily.validate_model_response`` can keep its exact-fields check. A
    shape this does not know (root or events not an object or list) is left for that check to name.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("memories"), list):
        return []
    scenes = []
    for index, item in enumerate(raw["memories"], 1):
        if not isinstance(item, dict):
            return []
        scene = {}
        for field in SCENE_FIELDS:
            if field not in item:
                raise daily.ValidationError(f"memory_{index}.{field}_missing")
            value = item.pop(field)
            if not isinstance(value, list) or not all(
                isinstance(word, str) for word in value
            ):
                raise daily.ValidationError(
                    f"memory_{index}.{field}_must_be_string_array"
                )
            scene[field] = list(value)
        scenes.append(scene)
    return scenes


def validate_response(text: str, day: str, *, language=None):
    """Strict schema check; a day may hold 0 to SCHEMA_MAX_EVENTS events.

    The scene fields are checked for structure only (present, arrays of strings); the events
    come back in ``PLAIN_ORDER`` with the two lists exactly as the model wrote them.
    """
    raw = json.loads(text)
    removed = isinstance(raw, dict) and raw.get("type") == "json_object"
    if removed:
        del raw["type"]
    scenes = _take_scenes(raw)
    normalized = daily.validate_model_response(
        json.dumps(raw, ensure_ascii=False),
        day,
        min_memories=0,
        max_memories=SCHEMA_MAX_EVENTS,
        language=reply_language_from_conf() if language is None else language,
    )
    normalized["memories"] = [
        {
            field: scene[field] if field in scene else item[field]
            for field in PLAIN_ORDER
        }
        for item, scene in zip(normalized["memories"], scenes, strict=True)
    ]
    return normalized, int(removed)


def _without_space(text: str) -> str:
    return "".join(text.split())


def _location_unclear(item) -> bool:
    """The event's ``location_check`` starts with ``LOCATION_UNCLEAR_PREFIX`` (spaces taken out)."""
    location = item.get("location_check")
    return isinstance(location, str) and _without_space(location).casefold().startswith(
        (LOCATION_UNCLEAR_PREFIX, "notspecifiedinthesource", "原文に明記なし")
    )


def _is_everyday_place(compact: str) -> bool:
    """A place word (spaces already out) that is only one of ``SCENE_EVERYDAY_PLACES``.

    One leading "在" does not count, so "在家里" is "家里"; "宿舍阳台" is not one of them.
    """
    return compact.removeprefix("在") in SCENE_EVERYDAY_PLACES


def check_scene(item, diary, language="zh") -> tuple[dict[str, list[str]], list[dict[str, str]]]:
    """The program's check of one event's scene words: ``(kept, removed)``.

    Each word, with all spaces taken out, has to appear as it is in the day's diary (also
    without spaces), may not be a name or a pronoun (``SCENE_BLOCKED_WORDS``, the whole word),
    may not repeat inside the event (places and things together), and may not be empty or
    longer than ``SCENE_WORD_MAX_CHARS``; of the words that pass, only the first
    ``SCENE_LIMITS`` per field are kept.

    Two more rules are for the places only (2026-11-22, MON-172 A0b). An event whose
    ``location_check`` starts with "原文未明确" (spaces taken out; the diary does not name the
    place) keeps no place at all, whatever the words are (``location_unclear``, looked at first;
    the things stay). A place word that is only "家", "家里", "宿舍" or "宿舍里", once the spaces
    and one leading "在" are taken out, is deleted (``everyday_place``); that comes before the
    count, so such a word takes up none of the 2 places and a later place can move up. "宿舍阳台"
    is more specific and stays.

    Every deleted word comes back in ``removed`` with its reason code (``SCENE_REASON_TEXT``).
    Nothing here can fail or retry a day.
    """
    diary_text = _without_space(diary)
    blocked = {_without_space(word).casefold() for word in SCENE_BLOCKED_WORDS}
    everyday = SCENE_EVERYDAY_PLACES
    if language == "en":
        blocked.update(("rinne", "theuser", "user", "i", "you", "he", "she", "they"))
        everyday = ("home", "athome", "dorm", "thedorm", "dormitory", "thedormitory")
    elif language == "ja":
        blocked.update(("凜祢", "ユーザー", "私", "あなた", "彼", "彼女"))
        everyday = ("家", "自宅", "寮", "家の中", "寮の中")
    kept: dict[str, list[str]] = {}
    removed: list[dict[str, str]] = []
    seen: set[str] = set()
    unclear = _location_unclear(item)
    for field in SCENE_FIELDS:
        is_place = field == "scene_places"
        words: list[str] = []
        for word in item.get(field) or []:
            compact = _without_space(word)
            if is_place and unclear:
                reason = "location_unclear"
            elif not compact:
                reason = "empty"
            elif len(compact) > prose_validation_limit(SCENE_WORD_MAX_CHARS, language):
                reason = "too_long"
            elif compact.casefold() in blocked:
                reason = "name_or_pronoun"
            elif compact not in diary_text:
                reason = "not_in_diary"
            elif compact in seen:
                reason = "duplicate"
            elif is_place and (
                _is_everyday_place(compact) or compact.casefold() in everyday
            ):
                reason = "everyday_place"
            elif len(words) >= SCENE_LIMITS[field]:
                reason = "over_count"
            else:
                seen.add(compact)
                words.append(" ".join(word.split()))
                continue
            removed.append({"field": field, "word": word, "reason": reason})
        kept[field] = words
    return kept, removed


def item_issues(
    item, diary, recent, frequencies, count, *, finished_descriptions=True, language="zh"
) -> list[str]:
    """The v24 checks plus the v25 length limit, the "I" check and the cut-off check."""
    return (
        hooks.check_event(item, diary, recent, frequencies, count)
        + hooks.length_reasons(item, prose_validation_limit(MAX_DESCRIPTION_CHARS, language))
        + hooks.cut_reasons(
            item, prose_character_limit(MIN_DESCRIPTION_CHARS, language),
            finished_descriptions=finished_descriptions, language=language
        )
        + hooks.first_person_reasons(item, language)
    )


def day_issues(
    memories, diary, recent, frequencies, count, *, finished_descriptions=None, language="zh"
) -> list[list[str]]:
    """One reason list per event: its own checks plus "same event as an earlier one"."""
    if finished_descriptions is None:
        finished_descriptions = [True] * len(memories)
    issues = [
        item_issues(
            item, diary, recent, frequencies, count, finished_descriptions=constrained, language=language
        )
        for item, constrained in zip(memories, finished_descriptions, strict=True)
    ]
    for index, extra in enumerate(hooks.same_event_reasons(memories)):
        issues[index] = issues[index] + extra
    return issues


def _local_fallback(settings):
    base = default_daily_child_event_settings()
    if settings.local_timeout_seconds:
        base = base.model_copy(update={"timeout_seconds": settings.local_timeout_seconds})
    return base


def _writer_schema(day, settings, fields_first=False, language="zh") -> dict:
    """The output format for the model ``settings`` names: only the local model (Ollama)
    gets the ``pattern`` on the description; the other providers get the plain format."""
    return event_schema(
        day, fields_first, finished_descriptions=settings.llm_provider == "ollama_llm",
        language=language
    )


def call_writer(
    day,
    system,
    task,
    run_dir,
    settings,
    caller=generate_with_provider,
    fields_first=False,
    *,
    schema=None,
    language="zh",
):
    """One writer call; the local model may get its own, longer timeout."""
    run_dir.mkdir(parents=True, exist_ok=True)
    if settings.llm_provider == "ollama_llm" and settings.local_timeout_seconds:
        settings = settings.model_copy(
            update={"timeout_seconds": settings.local_timeout_seconds}
        )
    fallback = False
    used_schema = (
        schema if schema is not None else _writer_schema(day, settings, fields_first, language)
    )
    try:
        result = caller(
            day,
            system,
            task,
            run_dir,
            settings,
            used_schema,
        )
    except DailyChildEventProviderError:
        if settings.llm_provider != "deepseek_llm" or not allows_ollama_fallback():
            raise
        fallback = True
        # The fallback is the local model, so its format carries the pattern even though
        # the remote call's did not.
        settings = _local_fallback(settings)
        used_schema = (
            schema if schema is not None else _writer_schema(day, settings, fields_first, language)
        )
        result = caller(
            day,
            system,
            task,
            run_dir / "fallback",
            settings,
            used_schema,
        )
    pattern = (
        used_schema.get("properties", {})
        .get("memories", {})
        .get("items", {})
        .get("properties", {})
        .get("description", {})
        .get("pattern")
    )
    finished_descriptions = (
        settings.llm_provider == "ollama_llm"
        and pattern == hooks.finished_description_pattern(language)
    )
    return DailyChildEventGenerationResult(
        result.text,
        result.metadata | {
            "fallback_used": fallback,
            "finished_descriptions": finished_descriptions,
        },
    )


def _task_prompt_name(fields_first=False) -> str:
    return TASK_PROMPT_FIELDS_FIRST_NAME if fields_first else TASK_PROMPT_NAME


def _prompts(day, diary, recent, fields_first=False, *, language=None):
    if language is None:
        language = reply_language_from_conf()
    system = localized_prompt_path(daily.PROMPT_ROOT / SYSTEM_PROMPT_NAME, language).read_text(
        encoding="utf8"
    )
    task = localized_prompt_path(daily.PROMPT_ROOT / _task_prompt_name(fields_first), language).read_text(
        encoding="utf8"
    )
    task = task.replace("{MEMORY_DAY}", day).replace("{DIARY_TEXT}", diary)
    task = task.replace("{RECENT_TITLES}", json.dumps(recent, ensure_ascii=False))
    sources = hooks._quotes(diary)[0]
    task = task.replace(
        "{ALLOWED_QUOTES}",
        json.dumps(sources, ensure_ascii=False) if sources else localized_text(
            language, "今天不要用引号", "Do not use quotation marks today.", "今日はかぎ括弧を使わない。"
        ),
    )
    return system, task


def _same_event_number(reasons):
    """The 1-based number of the earlier event this one repeats, or None."""
    for reason in reasons:
        if reason.startswith(hooks.SAME_EVENT_PREFIX):
            return int(reason.removeprefix(hooks.SAME_EVENT_PREFIX))
    return None


def _in_writing_order(item, fields_first=False):
    """The event as the writer sees it: keys in the order its output format uses."""
    if not fields_first:
        return item
    return {field: item[field] for field in FIELDS_FIRST_ORDER}


def _failed_items(memories, issues, diary, fields_first=False, language="zh"):
    failed = []
    for index, reasons in enumerate(issues):
        if not reasons:
            continue
        entry = {
            "item": _in_writing_order(memories[index], fields_first),
            "reasons": reasons,
            "quote_feedback": hooks.quote_feedback(memories[index], diary, language),
        }
        earlier = _same_event_number(reasons)
        if earlier is not None:
            # The writer answers each call on its own: show it the event it repeats.
            entry["same_event_as"] = {
                "number": earlier,
                "title": memories[earlier - 1]["title"],
                "description": memories[earlier - 1]["description"],
            }
        failed.append(entry)
    return failed


_LENGTH_RULE = (
    f"\n字数规矩：描述不超过{MAX_DESCRIPTION_CHARS}字（不算空白）；小事80字左右，"
    "第一句说清是哪一次，只留认得出这一次的一两个细节，过程不一步步写。"
)
# Added to every rewrite request, whatever the reason (decided 2026-11-20 after 11-16:
# a rewrite that only dropped the quote marks kept the wrong speaker).
_SPEAKER_RECHECK = (
    "\n重写时逐句重新核对：这句话是谁说的、这件事是谁做的。"
    "日记里的“我”是凛祢，日记里“他说……”是用户说的。"
)
_FIRST_PERSON_RULE = (
    "\n人称规矩：标了 description_first_person 的条目，描述里引号以外出现了“我”（含“我们”）；"
    "改用第三人称（凛祢／用户），别照抄日记里的“我”。引号里的原话不算。"
)
_CUT_RULE = (
    "\n完整规矩：标了 description_no_end_mark 或 description_too_short 的条目，描述像是写到一半就断了"
    f"（结尾不是句末标点，或不足{MIN_DESCRIPTION_CHARS}字）；请把整段描述从头完整重写，"
    "把这一次的事交代清楚，最后一句以句末标点结尾。"
)
# A description that ends in 说。 / 问。 / 道。 / 喊。 or in a colon and a mark: the sentence
# stops where the words that were said would start.
_DANGLING_RULE = (
    "\n收尾规矩：标了 description_dangling_end 的条目，描述停在“说／道／问／喊”或冒号上，"
    "话没写完就收了尾；请把整段描述从头重写：要引用的话就把话写完整、放进中文“”里，"
    "或者改成转述，最后一句把这件事交代完整，不要停在“说”字或冒号上。"
)
# The usual cause of a cut-off description (a plain " closes the JSON string) and of
# unbalanced quotation marks, so it goes into every retry that carries either.
_QUOTE_MARK_RULE = "\n引号一律用中文“”，不要用英文双引号。"
_SAME_EVENT_INTRO = (
    "\n重复规矩：标了 same_event_as_earlier:N 的条目，和同一天的第N件讲的是同一件事"
    "（条目里的 same_event_as 是第N件的原文）。同一件事只记一件。"
)
_SAME_EVENT_DAY_RULE = _SAME_EVENT_INTRO + "整天重写时把重复的合并成一件，或去掉重复的那件。"
_SAME_EVENT_REWRITE_RULE = (
    _SAME_EVENT_INTRO
    + "请把这一条改成这一天另一件日记里确有的、不同的事；没有别的事可写，就保持原样不改。"
)
_SAME_EVENT_DROP_RULE = (
    _SAME_EVENT_INTRO
    + "请二选一：①把这一条改成这一天另一件日记里确有的、不同的事；"
    "②这一天没有别的值得单独记的事，就让 memories 返回空数组 []"
    "（这一种例外于上面的“保持条目件数”）。"
)


_RULE_TRANSLATIONS = {
    _LENGTH_RULE: (
        "\nLength rule: Keep descriptions within 450 characters excluding whitespace. Aim for around 240 for a small event. In the first sentence, say which occasion it was. Keep only one or two identifying details and leave out the step-by-step account.",
        "\n文字数の決まり：説明は空白を除いて150字以内。小さな出来事は80字程度。一文目でどの回かを伝え、見分けられる細部を一つか二つだけ残し、経緯を一つずつ書かない。",
    ),
    _SPEAKER_RECHECK: (
        "\nWhen rewriting, check again sentence by sentence who said each line and who did each thing. In the diary, ‘I’ is Rinne and ‘he said…’ is what the user said.",
        "\n書き直すときは、この言葉を誰が言い、この行動を誰がしたかを一文ずつ確認し直す。日記の「私」は凜祢で、「彼が言った……」はユーザーの発言。",
    ),
    _FIRST_PERSON_RULE: (
        "\nPronoun rule: An entry marked description_first_person contains ‘I’ or ‘we’ outside quotes. Rewrite in the third person (Rinne/the user), without copying the diary's ‘I’. Words inside direct quotes do not count.",
        "\n人称の決まり：description_first_person の項目には、引用の外に「私」（「私たち」を含む）がある。日記の「私」を写さず、第三人称（凜祢／ユーザー）で書き直す。引用内の原文は対象外。",
    ),
    _CUT_RULE: (
        "\nCompleteness rule: An entry marked description_no_end_mark or description_too_short appears to stop halfway through (no sentence-ending punctuation or fewer than 120 characters). Rewrite the whole description from the start, tell what happened this time clearly, and end with sentence-ending punctuation.",
        "\n完全性の決まり：description_no_end_mark または description_too_short の項目は、文末の句読点がないか40字未満で、途中で切れたように見える。説明全体を最初から書き直し、この回の出来事を明確に述べ、最後の文を文末の句読点で終える。",
    ),
    _DANGLING_RULE: (
        "\nEnding rule: An entry marked description_dangling_end stopped at a speech verb such as ‘said’, ‘asked’ or ‘shouted’, or at a colon, before finishing what was said. Rewrite the whole description from the start. Either finish the quotation inside curly double quotes “”, or paraphrase it. Finish the event's account in the last sentence without stopping at the speech verb or colon.",
        "\n結びの決まり：description_dangling_end の項目は「言った」「尋ねた」「叫んだ」などの発話動詞やコロンで発言の途中のまま終わっている。説明全体を最初から書き直す。引用するなら最後まで書いて「」に入れ、そうでなければ言い換える。最後の文で出来事を伝えきり、発話動詞やコロンで止めない。",
    ),
    _QUOTE_MARK_RULE: (
        "\nUse curly double quotation marks “” for all quotations. Do not use straight double quotes.",
        "\n引用はすべてかぎ括弧「」を使い、半角の二重引用符は使わない。",
    ),
    _SAME_EVENT_INTRO: (
        "\nRepetition rule: An entry marked same_event_as_earlier:N covers the same event as the day's Nth entry (same_event_as shows that entry). Record the same event only once.",
        "\n重複の決まり：same_event_as_earlier:N の項目は同じ日のN件目と同じ出来事を述べている（same_event_as はN件目の元の内容）。同じ出来事は一件だけ記録する。",
    ),
    "same_event_day": (
        " When rewriting the whole day, merge the duplicates into one entry or drop the duplicate.",
        "一日全体を書き直すときは重複を一件にまとめるか、重複した一方を削る。",
    ),
    "same_event_rewrite": (
        " Replace this entry with a different event that actually occurs in the day's diary. If there is no other event to use, leave the entry as it is.",
        "この項目は、当日の日記に実際にある別の出来事に書き換える。ほかに書ける出来事がなければ、元のままにする。",
    ),
    "same_event_drop": (
        " Choose one: ① replace this entry with a different event that actually occurs in the day's diary, or ② if nothing else is worth a separate entry, return an empty memories array [] (an exception to keeping the same number of entries above).",
        "次のどちらかを選ぶ。①当日の日記に実際にある別の出来事に書き換える。②ほかに独立して残す価値のある出来事がなければ、memories に空配列 [] を返す（上の「件数を保つ」の例外）。",
    ),
}


def _rule(language, text, translation_key=None):
    en, ja = _RULE_TRANSLATIONS[translation_key or text]
    return localized_text(language, text, en, ja)


def _repeats_an_earlier_event(reasons) -> bool:
    return _same_event_number(reasons) is not None


def _is_cut_reason(reason) -> bool:
    return reason.startswith(
        ("description_no_end_mark", "description_too_short", "description_dangling_end")
    )


def _may_drop(issues, failed) -> bool:
    """True when every sent-back event repeats an earlier one, so [] is a fair answer."""
    return bool(failed) and all(_repeats_an_earlier_event(issues[i]) for i in failed)


def _extra_rules(kind, issues, failed, language="zh") -> str:
    """The plain-words rule for each kind of problem that is being sent back."""
    from .japanese_output import japanese_feedback

    reasons = [reason for item in issues for reason in item]
    chars = "".join(sorted(set("".join(reason.split(":", 1)[1] for reason in reasons
                                      if reason.startswith("japanese_characters:")))))
    text = "\n" + japanese_feedback(chars) if chars else ""
    if any(reason.startswith("description_too_long") for reason in reasons):
        text += _rule(language, _LENGTH_RULE)
    if any(reason.startswith("description_first_person") for reason in reasons):
        text += _rule(language, _FIRST_PERSON_RULE)
    cut = any(_is_cut_reason(reason) for reason in reasons)
    if any(
        reason.startswith(("description_no_end_mark", "description_too_short"))
        for reason in reasons
    ):
        text += _rule(language, _CUT_RULE)
    if any(reason.startswith("description_dangling_end") for reason in reasons):
        text += _rule(language, _DANGLING_RULE)
    if cut or any("malformed_quotes" in reason for reason in reasons):
        text += _rule(language, _QUOTE_MARK_RULE)
    if any(reason.startswith(hooks.SAME_EVENT_PREFIX) for reason in reasons):
        if kind == "count":
            text += _rule(language, _SAME_EVENT_INTRO)
            text += _rule(language, _SAME_EVENT_DAY_RULE.removeprefix(_SAME_EVENT_INTRO), "same_event_day")
        elif _may_drop(issues, failed):
            text += _rule(language, _SAME_EVENT_INTRO)
            text += _rule(language, _SAME_EVENT_DROP_RULE.removeprefix(_SAME_EVENT_INTRO), "same_event_drop")
        else:
            text += _rule(language, _SAME_EVENT_INTRO)
            text += _rule(language, _SAME_EVENT_REWRITE_RULE.removeprefix(_SAME_EVENT_INTRO), "same_event_rewrite")
    return text


def _blocks_publication(reason) -> bool:
    """True for the reasons that make ``stage_v25`` skip the whole day: quotation marks."""
    return "quote_" in reason or "malformed_quotes" in reason


def cut_off_failure(validation, normalized) -> str | None:
    """Why the day must not be published because a description is still cut off, or None.

    ``validation["cut_off"]`` lists the events that still read as cut off once the
    rewrite is in (``description_no_end_mark``, ``description_dangling_end`` or
    ``description_too_short``). A half
    sentence cannot be understood (2026-11-17), so such a day is not published: it is
    recorded as "截断失败、待重跑" and written again later; a rewrite that came back cut
    while the first attempt was complete never gets here (``_merge_rewrites`` keeps the
    first attempt). The text of the cut event is in ``normalized.json`` and the saved
    answers of the run folder; nothing is made up from the thinking.
    """
    parts = []
    for index in validation["cut_off"]:
        description = normalized["memories"][index]["description"]
        parts.append(
            f"第{index + 1}件{hooks.description_length(description)}字，"
            f"结尾「{description.rstrip()[-10:]}」"
        )
    if not parts:
        return None
    return "v25_cut_off_failed:截断失败、待重跑（" + "；".join(parts) + "）"


def _cost(reasons):
    """What an event's reason codes weigh, heaviest first.

    1. reasons that would make ``stage_v25`` skip the whole day (broken quotation marks);
    2. whether the description reads as cut off: half a sentence cannot be understood
       (2026-11-17: short is fine, but it has to be readable), so it weighs more than
       a few small flags;
    3. how many reason codes there are in all.
    """
    return (
        sum(_blocks_publication(reason) for reason in reasons),
        int(any(_is_cut_reason(reason) for reason in reasons)),
        len(reasons),
    )


def _merge_rewrites(
    memories, finished, failed, answered, rewrite_finished, published_issues
):
    """Put each rewritten event where the sent-back one was, unless the rewrite is worse.

    "Worse" is judged on ``_cost``: first more reasons that would make ``stage_v25`` skip
    the day (broken quotation marks), then a description that reads as cut off against
    one that does not, then more reason codes in all. Both sides are counted as the event would be published
    (``published_issues``: after the program's own quote repair), so a first attempt
    whose only fault was a quotation that the repair turns into narration anyway counts
    as clean, and a rewrite that trades it for a new fault does not win. A rewrite that
    is as good or better is used, as before. ``memories`` is changed in place; the events
    kept from the first attempt are returned for the review.
    """
    first_attempt = list(memories)
    first_finished = list(finished)
    for index, item in zip(failed, answered):
        memories[index] = item
        finished[index] = rewrite_finished
    before = published_issues(first_attempt, first_finished)
    after = published_issues(memories, finished)
    kept = []
    for index in failed:
        if _cost(after[index]) > _cost(before[index]):
            kept.append(
                {
                    "index": index,
                    "first_attempt": first_attempt[index],
                    "first_attempt_reasons": before[index],
                    "rewrite": memories[index],
                    "rewrite_reasons": after[index],
                }
            )
            memories[index] = first_attempt[index]
            finished[index] = first_finished[index]
    return kept


def _retry_task(task, kind, memories, issues, diary, fields_first=False, language="zh"):
    failed = _failed_items(memories, issues, diary, fields_first, language)
    rules = _extra_rules(kind, issues, [i for i, reasons in enumerate(issues) if reasons], language)
    if kind == "count":
        text = localized_text(
            language,
            f"\n上次写了{len(memories)}件，超过一天{MAX_EVENTS}件的上限。"
            f"请整天重新判断：只留有自己记忆点、以后提起能认出是哪一次的至多{MAX_EVENTS}件，"
            "按值得记的程度从高到低排；几乎天天都有的互动和别的小事留在日记里，写进merged_or_discarded。"
            "只输出规定的根字段。",
            f"\nThe last answer contained {len(memories)} events and exceeded the daily limit of {MAX_EVENTS}. "
            f"Reassess the whole day. Keep at most {MAX_EVENTS} events that have distinctive details and can be recognized later. "
            "Order them from most to least worth remembering. Leave near-daily interactions and other small moments in the diary and record them in merged_or_discarded. Output only the specified root fields.",
            f"\n前の回答は{len(memories)}件で、一日の上限{MAX_EVENTS}件を超えた。"
            f"一日全体を見直し、その回ならではの手がかりがあり、あとでどの回か分かる出来事を最大{MAX_EVENTS}件残す。"
            "残す価値が高い順に並べ、ほぼ毎日のやり取りやほかの小さな出来事は日記に残して merged_or_discarded に記す。指定のルートフィールドだけを出力する。",
        )
        if failed:
            text += localized_text(
                language, "\n上次已发现的问题条目，重写时一并改正：\n",
                "\nAlso fix these issues already found in the previous answer:\n",
                "\n前の回答で見つかった以下の問題も、書き直すときに直す：\n",
            ) + json.dumps(failed, ensure_ascii=False)
        return task + text + rules + _rule(language, _SPEAKER_RECHECK)
    return (
        task
        + localized_text(
            language, "\n只重写以下不合格条目，保持条目顺序和件数；不新增其他事件。\n",
            "\nRewrite only the entries below that failed checks. Keep their order and number. Do not add any other events.\n",
            "\n以下の確認を通らなかった項目だけを書き直す。順番と件数を保ち、ほかの出来事は加えない。\n",
        )
        + json.dumps(failed, ensure_ascii=False)
        + rules
        + _rule(language, _SPEAKER_RECHECK)
    )


def generate_day(day, diary, recent, frequencies, count, call, fields_first=False, *, language=None):
    """Return ``(normalized, validation, metadata)`` for one day, 0 to ``MAX_EVENTS`` (5) events.

    Each event leaves with its scene words checked by ``check_scene``: the lists in
    ``normalized`` are the kept words, ``validation["scene"]`` has, per event, the words as
    the model wrote them, the words kept, and every word deleted with its reason.
    """
    if language is None:
        language = reply_language_from_conf()
    system, task = _prompts(day, diary, recent, fields_first, language=language)

    from .japanese_output import event_characters, retained_japanese_characters

    def issues_of(memories, finished):
        issues = day_issues(
            memories, diary, recent, frequencies, count, finished_descriptions=finished, language=language
        )
        for row, reasons in zip(memories, issues):
            if chars := event_characters(language, row):
                reasons.append("japanese_characters:" + chars)
        return issues

    def published_issues(memories, finished):
        """The same, for the events as they would be published (after the quote repair)."""
        return issues_of(
            [hooks.remove_unmatched_quotes(m, diary, language)[0] for m in memories],
            finished,
        )

    def finished_for(answer):
        # Callers that inject a plain result retain the original checks.
        return answer.metadata.get("finished_descriptions", True)

    attempts = []
    retry = "none"
    result = call(system, task, 0)
    try:
        normalized, removed = validate_response(result.text, day, language=language)
        finished = [finished_for(result)] * len(normalized["memories"])
        attempts.append(
            {
                "call": 0,
                "result": "ok",
                "count": len(normalized["memories"]),
                "issues": issues_of(normalized["memories"], finished),
            }
        )
        may_retry = True
    except (ValueError, RuntimeError) as exc:
        attempts.append(
            {"call": 0, "result": "schema_invalid", "issues": ["schema_invalid"]}
        )
        retry = "format"
        result = call(
            system,
            task
            + localized_text(
                language, "\n上次输出未通过严格 JSON 检查：",
                "\nThe previous output failed strict JSON validation: ",
                "\n前の出力は厳密なJSONチェックを通らなかった：",
            )
            + str(exc)
            + localized_text(
                language, "\n按原要求重写一次，只输出规定的根字段。",
                "\nRewrite once following the original requirements. Output only the specified root fields.",
                "\n元の要件に従って一度書き直し、指定のルートフィールドだけを出力する。",
            )
            + _rule(language, _SPEAKER_RECHECK),
            1,
        )
        try:
            normalized, removed = validate_response(result.text, day, language=language)
        except (ValueError, RuntimeError) as final:
            raise DayFormatSkip(str(final)) from final
        finished = [finished_for(result)] * len(normalized["memories"])
        attempts.append(
            {
                "call": 1,
                "kind": "format",
                "result": "ok",
                "count": len(normalized["memories"]),
                "issues": issues_of(normalized["memories"], finished),
            }
        )
        may_retry = False

    first = attempts[-1]
    first_count = first["count"]
    first_failed = sum(bool(reasons) for reasons in first["issues"])
    sent_back = 0
    dropped_same_event = []
    kept_first_attempt = []
    rewrite_call_failed = None
    if may_retry:
        memories = normalized["memories"]
        issues = first["issues"]
        too_many = bool(hooks.count_reasons(len(memories), MAX_EVENTS))
        failed = [i for i, reasons in enumerate(issues) if reasons]
        if too_many or failed:
            retry = "count" if too_many else "items"
            sent_back = len(memories) if too_many else len(failed)
            record = {"call": 1, "kind": retry}
            answer = None
            try:
                answer = call(
                    system,
                    _retry_task(task, retry, memories, issues, diary, fields_first, language),
                    1,
                )
            except DailyChildEventProviderError as exc:
                if str(exc) == DEADLINE_ERROR:
                    # The stop time is not a failed rewrite: the day is written again later.
                    raise
                # The rewrite call itself failed (no answer, cut by the loop brake, timeout,
                # ...). The first valid output stays, like a rewrite that came back worse; the
                # flags that were sent back stay too, and the review says what happened.
                record["result"] = "retry_call_failed"
                record["error"] = str(exc)[:200]
                rewrite_call_failed = {"kind": retry, "error": str(exc)[:200]}
            if answer is not None:
                try:
                    repaired, repaired_removed = validate_response(answer.text, day, language=language)
                    if retry == "items":
                        answered = repaired["memories"]
                        if not answered and _may_drop(issues, failed):
                            # Every sent-back event repeated an earlier one and the writer
                            # found nothing else worth a card: the repeats go.
                            dropped_same_event = [memories[i] for i in failed]
                            for index in reversed(failed):
                                del memories[index]
                                del finished[index]
                        elif len(answered) != len(failed):
                            raise ValueError("retry_count_mismatch")
                        else:
                            kept_first_attempt = _merge_rewrites(
                                memories, finished, failed, answered, finished_for(answer),
                                published_issues,
                            )
                    else:
                        normalized = repaired
                        finished = [finished_for(answer)] * len(repaired["memories"])
                    removed += repaired_removed
                    result = answer
                    record["result"] = "ok"
                except (ValueError, RuntimeError):
                    # Keep the first valid output if rewriting breaks the schema.
                    record["result"] = "retry_schema_invalid"
            record["issues"] = issues_of(normalized["memories"], finished)
            record["count"] = len(normalized["memories"])
            attempts.append(record)

    memories = normalized["memories"]
    dropped = memories[MAX_EVENTS:]
    normalized["memories"] = memories = memories[:MAX_EVENTS]

    stripped = 0
    conversions = []
    for index, item in enumerate(memories):
        memories[index], converted = hooks.remove_unmatched_quotes(item, diary, language)
        if converted:
            conversions.append(
                {"before": item, "after": memories[index], "count": converted}
            )
        stripped += converted
    scenes = []
    for index, item in enumerate(memories):
        kept, deleted = check_scene(item, diary, language)
        scenes.append(
            {
                "written": {
                    field: list(item.get(field) or []) for field in SCENE_FIELDS
                },
                "kept": kept,
                "removed": deleted,
            }
        )
        memories[index] = {**item, **kept}
    issues = issues_of(memories, finished[:MAX_EVENTS])
    for row in memories:
        retained_japanese_characters("events/v25", event_characters(language, row))
    validation = {
        "scene": scenes,
        "conversions": conversions,
        "quotes_removed": stripped,
        "format_echo_removed": removed,
        "attempts": attempts,
        "issues": issues,
        "retry": retry,
        "first_count": first_count,
        "first_failed": first_failed,
        "sent_back_count": sent_back,
        "dropped_extra": dropped,
        "dropped_same_event": dropped_same_event,
        "kept_first_attempt": kept_first_attempt,
        "rewrite_call_failed": rewrite_call_failed,
        "over_length": [
            index
            for index, reasons in enumerate(issues)
            if any(reason.startswith("description_too_long") for reason in reasons)
        ],
        "cut_off": [
            index
            for index, reasons in enumerate(issues)
            if any(_is_cut_reason(reason) for reason in reasons)
        ],
    }
    return normalized, validation, result.metadata


_RETRY_TEXT = {
    "none": "没有退回重写",
    "format": "第一次输出格式不合格，退回重写了一次",
    "count": f"件数超过{MAX_EVENTS}件，带原因退回整天重写了一次",
    "items": "有不合格的条目，带原因退回重写了一次",
}


def _reasons_text(reasons) -> str:
    return "、".join(reasons) or "没有毛病（引号问题程序已转成转述）"


# What a failed rewrite call says in the review (the code is the provider's own error text).
_CALL_FAILURE_TEXT = {
    "thinking_loop": "模型在思考里一直重复同一小段，被程序切断",
    "provider_empty_response": "模型没有给出答案",
    "ollama_output_truncated": "模型写到输出上限还没写完",
}


def _call_failure_text(error: str) -> str:
    if error in _CALL_FAILURE_TEXT:
        return _CALL_FAILURE_TEXT[error]
    if "TimeoutError" in error:
        return "等模型等得超时了"
    return "模型这一次没有给出结果"


def scene_counts(validation) -> dict[str, int]:
    """How many scene words the model wrote, the program kept and the program deleted."""
    scenes = validation.get("scene") or []
    return {
        "written": sum(
            len(entry["written"][field]) for entry in scenes for field in SCENE_FIELDS
        ),
        "kept": sum(
            len(entry["kept"][field]) for entry in scenes for field in SCENE_FIELDS
        ),
        "removed": sum(len(entry["removed"]) for entry in scenes),
    }


def _words_text(words) -> str:
    return "、".join(words) or "（没有）"


def _scene_review_lines(validation, normalized) -> list[str]:
    """Per event: the scene as the model wrote it, as it was kept, and every deleted word."""
    scenes = validation.get("scene") or []
    if not scenes:
        return []
    lines = ["", "### 景（以后触景生情的门）：模型原样写的，和最后留下的"]
    for index, entry in enumerate(scenes):
        lines.append(f"- 第 {index + 1} 件：{normalized['memories'][index]['title']}")
        for label, key in (("模型原样写的", "written"), ("最后留下的", "kept")):
            lines.append(
                f"  - {label}：地点 {_words_text(entry[key]['scene_places'])}；"
                f"东西 {_words_text(entry[key]['scene_things'])}"
            )
        for deleted in entry["removed"]:
            kind = "地点" if deleted["field"] == "scene_places" else "东西"
            lines.append(
                f"  - 程序删掉的{kind}：{deleted['word']}（{SCENE_REASON_TEXT[deleted['reason']]}）"
            )
    return lines


def _review_addendum(validation, normalized) -> str:
    failed_call = validation.get("rewrite_call_failed")
    retry_text = _RETRY_TEXT[validation["retry"]]
    if failed_call:
        retry_text += "，但重写那一次调用失败了（见下）"
    lines = [
        "",
        "## v25 程序检查",
        f"- 最后留下：{len(normalized['memories'])} 件"
        f"（模型第一次写了 {validation['first_count']} 件；上限 {MAX_EVENTS} 件，"
        f"描述上限 {MAX_DESCRIPTION_CHARS} 字，不算空白）",
        f"- 退回重写：{retry_text}",
    ]
    if validation.get("scene"):
        counts = scene_counts(validation)
        lines.append(
            f"- 景：模型写了 {counts['written']} 个词，留下 {counts['kept']} 个，程序删掉 {counts['removed']} 个（见下）"
        )
    if failed_call:
        lines += [
            "",
            "### 重写那一次调用失败，用的是第一遍写的结果（请核对）",
            f"- 失败原因：{failed_call['error']}（{_call_failure_text(failed_call['error'])}）",
            "- 第一遍被挑出的毛病没有改成，留在下面“仍标出的问题”里",
        ]
    if not normalized["memories"]:
        lines.append(
            "- 这一天没有单独记的事：没有一件算得上“几个月后仔细想想还想得起来”。"
            "细节仍在当天日记里；舍弃的细节见上面的“主要细节”。"
        )
    if validation["dropped_extra"]:
        lines += ["", f"### 程序截掉的件（超过 {MAX_EVENTS} 件，只留前 {MAX_EVENTS} 件）"]
        for item in validation["dropped_extra"]:
            lines.append(f"- {item['title']}：{item['description']}")
    if validation["dropped_same_event"]:
        lines += ["", "### 同一件事写了两遍，重写时模型把重复的那件删掉了"]
        for item in validation["dropped_same_event"]:
            lines.append(f"- {item['title']}：{item['description']}")
    if validation["over_length"]:
        lines += ["", f"### 描述超过 {MAX_DESCRIPTION_CHARS} 字，重写后仍超，留着没改"]
        for index in validation["over_length"]:
            description = normalized["memories"][index]["description"]
            lines.append(
                f"- 第 {index + 1} 件：{hooks.description_length(description)} 字"
            )
    if validation["cut_off"]:
        lines += [
            "",
            f"### 描述像是被截断的（不足 {MIN_DESCRIPTION_CHARS} 字，或结尾不是句末标点，"
            "或停在说／道／问／喊、冒号上），重写后仍如此，留着没改",
        ]
        for index in validation["cut_off"]:
            description = normalized["memories"][index]["description"]
            lines.append(
                f"- 第 {index + 1} 件：{hooks.description_length(description)} 字，"
                f"结尾是「{description.rstrip()[-10:]}」"
            )
    if validation["kept_first_attempt"]:
        lines += [
            "",
            "### 重写后毛病比第一遍重（引号毛病、描述被截断，或毛病更多），留了第一遍写的那件（请核对）",
        ]
        for entry in validation["kept_first_attempt"]:
            lines.append(
                f"- 第 {entry['index'] + 1} 件：第一遍 "
                f"{_reasons_text(entry['first_attempt_reasons'])}；重写后 "
                f"{_reasons_text(entry['rewrite_reasons'])}"
            )
            lines.append(f"  - 重写的标题：{entry['rewrite']['title']}")
            lines.append(f"  - 重写的描述：{entry['rewrite']['description']}")
    flagged = [(i, reasons) for i, reasons in enumerate(validation["issues"]) if reasons]
    if flagged:
        lines += ["", "### 仍标出的问题（没再改，留着请核对）"]
        for index, reasons in flagged:
            lines.append(f"- 第 {index + 1} 件：{'、'.join(reasons)}")
    lines += _scene_review_lines(validation, normalized)
    lines += [
        "",
        "已改成转述，说话人请核对：" + str(validation["quotes_removed"]),
        json.dumps(validation, ensure_ascii=False, indent=2),
    ]
    return "\n".join(lines) + "\n"


def _use_segmentation_cache(directory) -> bool:
    if hooks._posseg is None:
        return False
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    hooks._posseg.dt.tokenizer.tmp_dir = str(directory.resolve())
    return True


def stage_v25(
    day,
    history,
    staging,
    run_dir,
    settings,
    generator=None,
    caller=None,
    *,
    recent=None,
    jieba_cache=None,
    fields_first=False,
    language=None,
):
    """Generate one day and stage it for publication; returns the manifest.

    ``recent`` (titles of the preceding 14 days) and ``jieba_cache`` let a rehearsal
    supply its own titles and keep every write out of ``history``. When
    ``fields_first`` is enabled, the task and output put checks before the title
    and the manifest records that order.
    """
    if language is None:
        language = reply_language_from_conf()
    history = Path(history)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / "run.log"
    segmented = _use_segmentation_cache(
        jieba_cache or history / ".memory_runtime_cache/jieba"
    )
    daily._append_log(log, "jieba" if segmented else "没用分词")
    diary_path = history / "diaries" / f"diary_{day}.txt"
    diary = diary_path.read_text(encoding="utf8")
    frequencies, count = hooks.build_document_frequency(
        [
            p.read_text(encoding="utf8")
            for p in sorted((history / "diaries").glob("diary_*.txt"))
        ]
    )
    if recent is None:
        recent = recent_titles(day, history / "events/child_events")
    writer = caller or partial(generate_with_provider, think=settings.think)
    used = []

    def call(system, task, attempt):
        call_dir = run_dir / str(attempt)
        call_dir.mkdir(parents=True, exist_ok=True)
        if generator:
            result = daily._coerce_generation_result(
                generator(day, system, task, call_dir)
            )
        else:
            result = call_writer(
                day,
                system,
                task,
                call_dir,
                settings,
                writer,
                fields_first,
                **({"language": language} if language != "zh" else {}),
            )
        used.append(result.metadata)
        daily._append_log(
            log,
            f"CALL attempt={attempt} provider={result.metadata.get('llm_provider')} model={result.metadata.get('model')}",
        )
        return result

    started = time.monotonic()
    from .japanese_output import background_source, source_characters

    with background_source(source_characters(history, (day,), language)):
        normalized, validation, metadata = generate_day(
            day, diary, recent, frequencies, count, call, fields_first, language=language
        )
    daily._write_json(run_dir / "normalized.json", normalized)
    daily._write_json(run_dir / "validation.json", validation)
    if any(
        _blocks_publication(reason)
        for reasons in validation["issues"]
        for reason in reasons
    ):
        raise daily.ValidationError("v25_quote_validation_failed")
    cut_off = cut_off_failure(validation, normalized)
    if cut_off:
        daily._append_log(log, f"NOT_PUBLISHED {cut_off}")
        raise CutOffFailed(cut_off)
    manifest = daily._stage_publication(
        staging, day, diary_path, normalized, time.monotonic() - started, metadata, language=language
    )
    review = staging / f"审阅_{day}.md"
    daily._write_text(
        review,
        review.read_text(encoding="utf8").replace("+ v2.3", f"+ {PROMPT_VERSION}", 1)
        + _review_addendum(validation, normalized),
    )
    manifest.update(
        prompt_version=PROMPT_VERSION,
        system_prompt_sha256=daily.sha256_file(
            localized_prompt_path(daily.PROMPT_ROOT / SYSTEM_PROMPT_NAME, language)
        ),
        task_prompt_sha256=daily.sha256_file(
            localized_prompt_path(daily.PROMPT_ROOT / _task_prompt_name(fields_first), language)
        ),
        fallback_used=any(m.get("fallback_used", False) for m in used),
        writer_calls=used,
        retry=validation["retry"],
        first_event_count=validation["first_count"],
        rejected_count=validation["first_failed"],
        sent_back_count=validation["sent_back_count"],
        dropped_extra_count=len(validation["dropped_extra"]),
        over_length_count=len(validation["over_length"]),
        cut_off_count=len(validation["cut_off"]),
        kept_first_attempt_count=len(validation["kept_first_attempt"]),
        rewrite_call_failed_count=int(bool(validation["rewrite_call_failed"])),
        flagged_count=sum(bool(x) for x in validation["issues"]),
        quotes_removed=validation["quotes_removed"],
        scene_written_count=scene_counts(validation)["written"],
        scene_kept_count=scene_counts(validation)["kept"],
        scene_removed_count=scene_counts(validation)["removed"],
        long_title_count=sum(len(x["title"]) > prose_character_limit(30, language) for x in normalized["memories"]),
        anchor_count=sum("title_missing_anchor" not in x for x in validation["issues"]),
    )
    if fields_first:
        manifest["field_order"] = "checks_before_title"
    manifest["review_file"]["sha256"] = daily.sha256_file(review)
    daily._write_json(staging / daily.MANIFEST_FILENAME, manifest)
    daily._validate_manual_event_files(staging, day, diary_path)
    return manifest
