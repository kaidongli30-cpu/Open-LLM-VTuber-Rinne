"""Approved diary evidence for the two Layer 2 door reviews."""

import json
from collections import Counter
from datetime import timedelta

from .memory_wire import wire_values


def read_diary(history, stamp):
    return (history / "diaries" / f"diary_{stamp}.txt").read_text(encoding="utf-8")


def _diaries(days, read):
    diaries, missing = {}, []
    for stamp in days:
        try:
            text = read(stamp)
        except (OSError, UnicodeError):
            text = ""
        if text.strip():
            diaries[stamp] = text
        else:
            missing.append(stamp)
    return diaries, missing


def event_row(source, name, read):
    from . import layer2_v2 as v

    start, end = v.day(source["date_start"]), v.day(source["date_end"])
    span = (end - start).days + 1
    days = (
        [v.iso(start), v.iso(end)]
        if span > 3
        else [v.iso(start + timedelta(days=i)) for i in range(span)]
    )
    diaries, missing = _diaries(days, read)
    previous_day, _ = _diaries([v.iso(start - timedelta(days=1))], read)
    return dict(
        name=name, source=source, diaries=diaries, previous_day=previous_day
    ), missing


def fact_row(text, sources, read):
    days, facts = set(), []
    for fact in sources:
        excerpts = {}
        for entry in fact.get("evidence_history", ()):
            if entry.get("evidence_type", "diary") not in ("diary", "mention"):
                continue
            original = entry.get("evidence_excerpts")
            if original:
                excerpts.setdefault(entry["source_date"], []).extend(original)
        days.update(sorted(excerpts, reverse=True)[:2])
        facts.append(
            dict(
                statement=fact["statement"],
                evidence={
                    stamp: list(dict.fromkeys(parts))
                    for stamp, parts in excerpts.items()
                },
            )
        )
    diaries, missing = _diaries(sorted(days)[-6:], read)
    return dict(text=text, facts=facts, diaries=diaries), missing


def review(kind, items, caller, directory, audit):
    from . import layer2_degradation as degradation
    from . import layer2_v2 as v

    pending, rows = [], []
    for key, (row, missing) in items.items():
        record = dict(
            item=key,
            diary_days=list(row["diaries"]),
            diary_missing=missing,
            verdict="skipped",
        )
        if "previous_day" in row:
            record["used_previous_day"] = bool(row["diaries"] and row["previous_day"])
        audit["checks"].append(record)
        if row["diaries"]:
            rows.append(dict(index=len(rows), **row))
            pending.append(record)
    if not rows:
        return {}
    audit["calls"] += 1
    system = v.prompt(kind, language=getattr(caller, "language", "zh"))
    try:
        result, rejected = degradation.recover_rows(
            caller,
            kind,
            system,
            json.dumps(wire_values(rows, getattr(caller, "language", "zh")), ensure_ascii=False),
            directory,
            list_key="rows",
        )
        v.validate_schema(kind, result)
        returned = result["rows"]
        counts = Counter(row["index"] for row in returned)
        if counts.keys() - range(len(pending)):
            raise ValueError("diary_review_coverage_mismatch")
        rejected_indices = {
            row["index"]: code
            for row, code in rejected
            if isinstance(row, dict) and type(row.get("index")) is int
        }
    except (ValueError, v.runtime.Layer2RuntimeError) as exc:
        if getattr(exc, "fatal_trial", False):
            raise
        for record in pending:
            record.update(verdict="failed", reason="日记复核未能完成")
    else:
        for index, record in enumerate(pending):
            if index in rejected_indices or counts[index] != 1:
                record.update(
                    verdict="failed",
                    reason="日记复核未能完成",
                    degraded_code=rejected_indices.get(
                        index, "diary_review_coverage_mismatch"
                    ),
                )
        for row in returned:
            record = pending[row["index"]]
            if "degraded_code" not in record:
                record.update(verdict=row["verdict"], reason=row["reason"])
    return {record["item"]: record for record in pending}


def summarize(audits):
    summary = Counter(
        calls=0,
        checked=0,
        wrong=0,
        not_found=0,
        repaired=0,
        not_collected=0,
        diary_missing=0,
        skipped=0,
        invalid=0,
        failed=0,
        downgraded=0,
    )
    missing = set()
    for audit in audits:
        counts = {}
        for check in audit["checks"]:
            counts.setdefault(check["verdict"], set()).add(check["item"])
            missing.update(check["diary_missing"])
        summary["checked"] += len(
            set().union(
                *(counts.get(key, ()) for key in ("consistent", "wrong", "not_found"))
            )
        )
        for key in ("wrong", "not_found", "skipped", "invalid", "failed"):
            summary[key] += len(counts.get(key, ()))
        for key in ("repaired", "not_collected", "downgraded"):
            summary[key] += len(audit.get(key, ()))
        summary["calls"] += audit["calls"]
    summary["diary_missing"] = len(missing)
    return dict(summary)
