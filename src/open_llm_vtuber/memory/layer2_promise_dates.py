"""Track when an agreement was made, independently of later edits to its row."""

import re
from datetime import date

from ..prompt_locale import EN_MEMORY_DATE_PATTERN, parse_memory_date


NEW_AGREEMENT = "新说定："
NEW_AGREEMENT_PREFIXES = (NEW_AGREEMENT, "New agreement:", "新たな合意：")
ESTIMATED = "estimated"
_DIARY_TYPES = {"diary", "v1", "旧个人背景"}
_PROGRESS = re.compile(r"前提.{0,5}(?:已|发生)|(?:只是|记录|补充)进展|部分.{0,3}(?:完成|兑现)")
_NEW_TERMS = re.compile(r"新说定|重新(?:说好|约)|改约|新约定")
_CHINESE_DIGITS = str.maketrans("〇零一二三四五六七八九两", "001234567892")
_DATE = re.compile(
    r"(?<!\d)(?:(\d{4}|[〇零一二三四五六七八九]{4})\s*年\s*)?"
    r"(\d{1,2}|[一二三四五六七八九十两]+)\s*月\s*(\d{1,2}|[一二三四五六七八九十两]+)\s*[日号]"
)
_AGREEMENT_AFTER_DATE = re.compile(r"^[^。！？；，、\n：:]{0,14}?(?:说好|约好|说定|约定|答应)")


def _number(text):
    if "十" in text:
        tens, ones = text.split("十", 1)
        return int(tens.translate(_CHINESE_DIGITS) or 1) * 10 + int(ones.translate(_CHINESE_DIGITS) or 0)
    return int(text.translate(_CHINESE_DIGITS))


def _as_date(match, year):
    explicit, month, day = match.groups()
    try:
        return date(_number(explicit) if explicit else year, _number(month), _number(day))
    except ValueError:
        return None


_WRITTEN_DATE = re.compile(rf"{_DATE.pattern}|\b{EN_MEMORY_DATE_PATTERN}\b")
_AGREEMENT_EN = re.compile(r"\b(?:agreed|promised|committed|settled)\b", re.I)
_AGREEMENT_JA = re.compile(r"約束|合意|と決め|と答え")


def written_date(text, year):
    match = _DATE.fullmatch(text)
    return _as_date(match, year) if match else parse_memory_date(text, default_year=year)


def written_dates(text):
    return [match[0] for match in _WRITTEN_DATE.finditer(text)]


def manual_agreement_day(statement, current):
    """Prefer the date of an agreement over other dates in a handwritten row."""
    today = current if isinstance(current, date) else date.fromisoformat(current)
    matches = list(_WRITTEN_DATE.finditer(statement))
    past = []
    for index, match in enumerate(matches):
        stamp = written_date(match[0], today.year)
        if stamp is None or stamp > today:
            continue
        next_date = matches[index + 1].start() if index + 1 < len(matches) else len(statement)
        suffix = statement[match.end():next_date].lstrip(" ，,:：\t")
        if _AGREEMENT_AFTER_DATE.match(suffix):
            return stamp.isoformat()
        if match[0][0].isascii() and match[0][0].isalpha():
            previous_date = matches[index - 1].end() if index else 0
            preceding = re.split(r"[.!?;]", statement[previous_date:match.start()])[-1]
            if _AGREEMENT_EN.search(preceding) or _AGREEMENT_EN.search(re.split(r"[.!?;]", suffix)[0]):
                return stamp.isoformat()
        elif "ユーザー" in statement and _AGREEMENT_JA.search(re.split(r"[。！？；]", suffix, maxsplit=1)[0]):
            return stamp.isoformat()
        past.append(stamp)
    return min(past).isoformat() if past else None


def _diary_entries(fact):
    return [
        entry for entry in fact.get("evidence_history", ())
        if entry.get("evidence_type") in _DIARY_TYPES and entry.get("source_date")
    ]


def _agreement(fact):
    stored = fact.get("promise_agreed_on")
    source = fact.get("promise_agreed_on_source")
    if source and stored:
        return date.fromisoformat(stored).isoformat(), source

    updated = fact.get("last_updated_on")
    if (
        fact.get("origin") == "manual" and updated
        and fact.get("promise_statement_source") != "diary"
        and updated != (fact.get("row_rewrite_clock") or {}).get("stamped_on")
    ):
        if stamp := manual_agreement_day(fact["statement"], updated):
            return stamp, "manual"

    entries = _diary_entries(fact)
    evidence_days = {entry["source_date"] for entry in entries}
    if not fact.get("evidence_history") and fact.get("origin") != "manual":
        # The earliest ledgers kept only source dates. Never substitute a write timestamp.
        evidence_days.update(fact.get("source_dates", ()))
    source = ESTIMATED if len(evidence_days) > 1 else "legacy"
    if stored:
        return date.fromisoformat(stored).isoformat(), source
    progress = {
        row.get("until") for row in fact.get("previous_statements", ())
        if _PROGRESS.search(reason := row.get("reason") or "") and not _NEW_TERMS.search(reason)
    }
    dated = [
        entry for entry in entries
        if entry["source_date"] not in progress and not entry.get("promise_progress")
    ]
    exact = [
        entry["source_date"] for entry in dated
        if any(text.strip() == fact["statement"].strip() for text in entry.get("evidence_excerpts", ()))
    ]
    if dated:
        return max(exact or [entry["source_date"] for entry in dated]), source
    if not entries:
        return max(evidence_days - progress, default=None), source
    return None, source


def agreement_day(fact):
    return _agreement(fact)[0]


def agreement_is_estimated(fact):
    stamp, source = _agreement(fact)
    return stamp is not None and source == ESTIMATED


def ensure_agreement_day(fact):
    if fact.get("block") == 5 and not fact.get("named_resident"):
        stamp, source = _agreement(fact)
        if stamp:
            fact.update(promise_agreed_on=stamp, promise_agreed_on_source=source)
            return stamp
    return None


def record_manual_agreement_day(fact, current):
    if fact.get("block") == 5 and not fact.get("named_resident"):
        if stamp := manual_agreement_day(fact["statement"], current):
            fact.update(promise_agreed_on=stamp, promise_agreed_on_source="manual")


def editorial_statement(fact):
    if fact.get("origin") == "manual":
        return True
    if source := fact.get("promise_statement_source"):
        return source == "editorial"
    updated = fact.get("last_updated_on")
    if updated and updated == (fact.get("row_rewrite_clock") or {}).get("stamped_on"):
        return True
    return bool(fact.get("previous_statements")) and not any(
        entry["source_date"] == updated for entry in _diary_entries(fact)
    )
