"""Give the existing ledger review queue evidence for expiring prerequisites."""

import re
from datetime import date


_CONDITION = re.compile(r"等|之后|以后|下次|结束|完成|完.{0,12}(?:后|要|再)")
_NAME = re.compile(r"用户|凛祢|两人|他们|一起|当时|那天|今天|这次|说好|已经")
_WORDS = re.compile(r"[\u3400-\u9fffA-Za-z0-9]+")


def _terms(text):
    return {
        word[i : i + 3]
        for word in _WORDS.findall(_NAME.sub(" ", text))
        for i in range(len(word) - 2)
    }


def expiring_premises(state, current, event_days):
    """Match distinctive wording, with dated evidence as a second signal."""
    if not state.get("memory_timeline_version"):
        return {}
    plans = [
        fact for fact in state["facts"]
        if fact["status"] == "current" and fact["block"] == 5
        and not fact.get("named_resident") and _CONDITION.search(fact["statement"])
    ]
    if not plans:
        return {}
    previous = date.fromisoformat(state["as_of_date"])
    expiring = []
    for memory in state["memories"]:
        try:
            end = date.fromisoformat(memory["date_end"])
        except ValueError:
            # The timeline validates its own dates at its usual stage.
            continue
        if (
            memory["status"] == "current"
            and not memory.get("faded_on")
            and 0 <= (previous - end).days < event_days <= (current - end).days
        ):
            expiring.append(memory)
    if not expiring:
        return {}

    matches = {}
    for fact in plans:
        words = _terms(fact["statement"])
        evidence_days = set(fact.get("source_dates", ()))
        for memory in expiring:
            title = _terms(memory["title"])
            events = _terms(memory.get("happened", ""))
            if words & title or (
                evidence_days.intersection(memory.get("source_dates", ()))
                and len(words & events) >= 2
            ):
                matches.setdefault(fact["fact_id"], []).append(memory)
    return matches


def premise_diary_parts(matches):
    """Only reuse literal excerpts already attached to a matched memory."""
    result = {}
    for fid, memories in matches.items():
        days = {}
        for memory in memories:
            for row in memory.get("evidence_history", ()):
                if (
                    row.get("evidence_type") == "diary"
                    and row.get("source_date")
                    and row.get("evidence_excerpts")
                ):
                    days.setdefault(row["source_date"], []).extend(row["evidence_excerpts"])
        result[fid] = {stamp: "\n\n".join(dict.fromkeys(items)) for stamp, items in days.items()}
    return result
