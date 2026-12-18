"""Review current block 5 facts under the separate plan policy."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from ..prompt_locale import localized_text
from . import layer2_degradation as degradation
from . import layer2_timeline as timeline
from . import layer2_v2 as v

KEEP = {"scheduled_future", "recent", "active_condition", "established_plan"}
FADE = {"passing_idea", "finished_or_expired"}
POLICY_VERSION = 1


def _scheduled_dates(fact, judged):
    if end := fact.get("expected_end_on"):
        return (end,)
    if judged.get("kind") != "scheduled_future" or not judged.get("on"):
        return ()
    reference = v.day(judged["on"])
    dates = set()
    for year, month, day in timeline.written_dates(fact["statement"]):
        years = [year] if year is not None else [reference.year, reference.year + 1]
        for candidate_year in years:
            try:
                stamp = date(candidate_year, month, day)
            except ValueError:
                continue
            if stamp >= reference:
                dates.add(stamp.isoformat())
                break
    return dates


def select_plans(state, current, *, migration=False, changed_ids=()):
    by_id = {row["fact_id"]: row for row in state["facts"]}
    changed_ids = set(changed_ids)
    selected = []
    for fact in by_id.values():
        if (
            fact["block"] != 5
            or fact["status"] != "current"
            or fact.get("named_resident")
        ):
            continue
        stamp = timeline.last_fact_mention(fact, current, by_id)
        judged = fact.get("plan_retention", {})
        age = timeline._age(current, stamp)
        previous = judged.get("on")
        expired = any(
            end < v.iso(current) and (not previous or previous <= end)
            for end in _scheduled_dates(fact, judged)
        )
        mentioned_again = stamp > judged.get("last_mentioned_on", previous or "")
        if (
            migration
            or judged.get("policy_version") != POLICY_VERSION
            or judged.get("kind") not in KEEP | FADE
            or fact["fact_id"] in changed_ids
            or fact.get("pending_plan_retention")
            or fact["last_updated_on"] > (previous or "")
            or mentioned_again
            or (judged.get("kind") == "recent" and age >= timeline.EVENT_DAYS)
            or expired
        ):
            selected.append((fact, stamp))
    return selected


def _plan_input(fact, stamp, today, by_id):
    # A split copies the parent's entire passage, including other plans.
    parent = by_id.get(fact.get("split_from"), {})
    history = reversed(fact.get("evidence_history", []))
    latest = max(
        (entry for entry in history if entry["source_date"] <= today),
        key=lambda entry: entry["source_date"],
        default=None,
    )
    row = dict(
        fact_id=fact["fact_id"],
        statement=fact["statement"],
        today=today,
        last_mentioned_on=stamp,
        expected_end_on=fact.get("expected_end_on"),
        latest_evidence=[],
    )
    if latest:
        field = (
            "shared_passage"
            if latest in parent.get("evidence_history", [])
            else "latest_evidence"
        )
        row[field] = [latest]
    return row


def _quote_sources(row):
    yield row["statement"]
    for entry in row["latest_evidence"]:
        yield from entry.get("evidence_excerpts", [])


def _reason_quotes_row(reason, row, current_rows):
    text = reason.strip()
    closing = {"「": "」", "“": "”", '"': '"'}.get(text[:1])
    if not closing:
        return False
    quote, _, explanation = text[1:].partition(closing)
    if not explanation.strip():
        return False
    # Shared parent passages cannot identify which child is under review.
    length = sum(char.isalnum() for char in quote)
    if not length or not any(
        quote == source or (length >= 4 and quote in source)
        for source in _quote_sources(row)
    ):
        return False
    # A common list heading cannot identify either item, even on a one-row retry.
    return not any(
        quote in source
        for other in current_rows
        if other["fact_id"] != row["fact_id"]
        for source in _quote_sources(other)
    )


def decide(state, current, caller, directory, *, migration=False, changed_ids=()):
    selected = select_plans(
        state, current, migration=migration, changed_ids=changed_ids
    )
    audit = dict(
        batches=0, selected_ids=[f["fact_id"] for f, _ in selected], decisions=[]
    )
    accepted = {}
    if not selected:
        return audit
    by_id = {fact["fact_id"]: fact for fact in state["facts"]}
    # Even retained, deferred, and named plans can own the same excerpt.
    current_rows = {
        f["fact_id"]: _plan_input(
            f, timeline.last_fact_mention(f, current, by_id), v.iso(current), by_id
        )
        for f in by_id.values()
        if f["block"] == 5 and f["status"] == "current"
    }
    for offset in range(0, len(selected), timeline.BATCH_SIZE):
        batch = selected[offset : offset + timeline.BATCH_SIZE]
        pending = [current_rows[f["fact_id"]] for f, _ in batch]
        audit["batches"] += 1
        errors = {}
        for attempt in range(2):
            if attempt:
                for i, row in enumerate(pending):
                    if errors[row["fact_id"]] == "reason_quote_must_match_this_fact":
                        retry = dict(
                            row,
                            quotable_text=list(_quote_sources(row)),
                            quote_instruction=localized_text(
                                getattr(caller, "language", "zh"),
                                "首引只从 quotable_text 中的一段逐字截取。",
                                "Copy the opening quotation verbatim from a single passage in quotable_text.",
                                "冒頭の引用は quotable_text の一箇所から一字一句写す。",
                            ),
                        )
                        retry.pop("shared_passage", None)
                        pending[i] = retry
            result, rejected = timeline._request(
                "plan_retention",
                pending,
                errors,
                caller,
                Path(directory)
                / f"batch_{offset // timeline.BATCH_SIZE + 1:02d}"
                / str(attempt),
            )
            v.validate_schema("plan_retention", result)
            choices = result["decisions"]
            inputs = {row["fact_id"]: row for row in pending}
            ids = set(inputs)
            recent_ids = {
                row["fact_id"]
                for row in pending
                if timeline._age(current, row["last_mentioned_on"])
                < timeline.EVENT_DAYS
            }
            errors, format_errors = timeline.decision_errors(
                ids, choices, rejected, "fact_id"
            )
            for choice in choices:
                fid = choice["fact_id"]
                if fid in errors or fid not in ids:
                    continue
                kinds = KEEP if choice["decision"] == "keep" else FADE
                if choice["kind"] not in kinds or not choice["reason"].strip():
                    errors[fid] = "plan_decision_reason_mismatch"
                elif choice["kind"] == "recent" and fid not in recent_ids:
                    errors[fid] = "recent_requires_mention_within_10_days"
                elif not _reason_quotes_row(
                    choice["reason"], inputs[fid], current_rows.values()
                ):
                    errors[fid] = "reason_quote_must_match_this_fact"
                else:
                    accepted[fid] = choice
            if not errors:
                break
            pending = [row for row in pending if row["fact_id"] in errors]
        if errors:
            degradation.note_errors(audit, "plan_retention", errors | format_errors)

    for fact, stamp in selected:
        fid = fact["fact_id"]
        if fid not in accepted:
            degradation.defer(fact, "pending_plan_retention")
            continue
        fact.pop("pending_plan_retention", None)
        choice = accepted[fid]
        record = dict(
            **choice,
            policy_version=POLICY_VERSION,
            on=v.iso(current),
            last_mentioned_on=stamp,
        )
        fact["plan_retention"] = record
        audit["decisions"].append(record)
    if audit.get("degraded"):
        v.save_json(Path(directory) / "decisions_audit.json", audit)
    return audit
