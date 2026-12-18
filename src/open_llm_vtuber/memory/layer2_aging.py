"""Typed fact migration, semantic checks, consolidation and the daily gate."""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from datetime import timedelta
from pathlib import Path

from .memory_wire import wire_label, wire_values
from ..prompt_locale import localized_text

KINDS = ("底线", "约定", "长久", "现状", "一次")
DOOR_KINDS = ("门", "大意")
PERIODS = {
    "约定": (30, 60),
    "一次": (30, 30),
    "现状": (60, 60),
    "门": (90, 180),
    "大意": (90, 180),
}


def clear_review(fact):
    history = copy.deepcopy(fact.get("anchor_review", {}).get("history", []))
    fact.pop("anchor_review", None)
    if history:
        fact["anchor_review"] = {"history": history}
    fact.pop("faded_on", None)


def today_fades(state, current):
    return [
        f
        for f in state["facts"]
        if f.get("kind") != "底线"
        and f.get("anchor_review", {}).get("faded_on") == str(current)
    ]


def mark_fade(fact, current, reason, *, into=None, stage="gate"):
    record = fact.setdefault("anchor_review", {})
    record.setdefault("history", []).append(
        dict(on=str(current), decision="fade", kind="none", reason=reason, stage=stage)
    )
    record.update(
        last_updated_on=fact["last_updated_on"],
        stage=stage,
        decision="fade",
        kind="none",
        reason=reason,
        on=str(current),
        faded_on=str(current),
    )
    if into:
        fact["faded_into"] = into


def _is_model_judgment(record):
    # Old gate/door writes could leave the prior numeric stage on the current record.
    return (
        type(record.get("stage")) is int
        and record.get("decision") in ("keep", "fade")
        and record.get("reason") not in ("gate", "door", "gate_undo")
    )


def last_model_judgment(fact):
    record = fact.get("anchor_review", {})
    if _is_model_judgment(record):
        return record
    return next(
        (row for row in reversed(record.get("history", [])) if _is_model_judgment(row)),
        {},
    )


def long_fact_ids(state):
    return {
        fact["fact_id"]
        for fact in state.get("facts", [])
        if fact.get("kind") == "长久" and fact.get("block") != 5
    }


def protected_from_aging(fact, long_ids=()):
    kind = fact.get("kind")
    return (
        fact.get("named_resident", False)
        or kind == "底线"
        or (kind == "长久" and fact.get("block") != 5)
        or (
            kind in DOOR_KINDS
            and any(fid in long_ids for fid in fact.get("door_sources", ()))
        )
    )


def fact_due(fact, current, long_ids=()):
    from . import layer2_v2 as v

    if protected_from_aging(fact, long_ids):
        return False
    first, again = PERIODS[fact["kind"]]
    previous = last_model_judgment(fact).get("on")
    due = v.day(v.last_mentioned(fact)) + timedelta(days=first)
    if previous:
        due = max(due, v.day(previous) + timedelta(days=again))
    return v.day(current) >= due


def review_rows(kind, rows, caller, directory, *, format_failures=None):
    """Return rejected indexes, optionally recording structural failures and scope."""
    from . import layer2_v2 as v

    if not rows:
        return {}
    packet = [dict(index=i, **r) for i, r in enumerate(rows)]
    args = (
        kind,
        v.prompt(kind, language=getattr(caller, "language", "zh")),
        json.dumps(wire_values(packet, getattr(caller, "language", "zh")), ensure_ascii=False),
        Path(directory),
    )
    definition = v.schema("block_review")
    if format_failures is None:
        value = caller.call(*args, definition=definition)
        v.validate_schema("block_review", value)
        rejected = []
    else:
        from .layer2_degradation import recover_rows

        value, rejected = recover_rows(
            caller, *args, list_key="rows", definition=definition
        )
        v.validate_schema("block_review", value, definition=definition)
    returned = value["rows"]
    if rejected:
        rejected_indices = [
            raw.get("index") if isinstance(raw, dict) else None for raw, _ in rejected
        ]
        indices = [row["index"] for row in returned] + rejected_indices
        if any(type(i) is not int for i in indices) or Counter(indices) != Counter(
            range(len(rows))
        ):
            code = "review_coverage_mismatch"
            format_failures.append((range(len(rows)), code, "batch"))
            return dict.fromkeys(range(len(rows)), code)
        for i, (_, code) in zip(rejected_indices, rejected):
            format_failures.append(((i,), code, "item"))
        return {
            **dict(zip(rejected_indices, (code for _, code in rejected))),
            **{
                row["index"]: row["reason"] for row in returned if not row["consistent"]
            },
        }
    if Counter(r["index"] for r in returned) != Counter(range(len(rows))):
        return {i: "review_coverage_mismatch" for i in range(len(rows))}
    return {r["index"]: r["reason"] for r in returned if not r["consistent"]}


def update_reviews(result, state, problems, caller, directory, cache, audit):
    """Review only valid operations; exact triples reuse a first-pass approval."""
    facts = {f["fact_id"]: f for f in state["facts"]}
    proposed = {x["temp_id"]: x for x in result["added_facts"]}
    proposed.update({x["fact_id"]: x for x in result["updated_facts"]})
    rows, paths, fingerprints = [], [], []
    if "$" in problems:
        return
    is_retry = bool(audit["rounds"])
    for key in ("updated_facts", "retired_facts"):
        for index, op in enumerate(result[key]):
            path = f"{key}[{index}]"
            old = facts.get(op["fact_id"])
            if path in problems or not old:
                continue
            if key == "updated_facts":
                if op["kind"] != "底线" and int(op["block"]) != 3 and old["block"] != 3:
                    continue
                new = op["statement"]
            else:
                if op["basis"] not in ("replaced", "duplicate") or (
                    old.get("kind") != "底线" and old["block"] != 3
                ):
                    continue
                target = proposed.get(op["replaced_by"], facts.get(op["replaced_by"]))
                if not target:
                    continue
                new = target["statement"]
            row = dict(
                old=old["statement"],
                new=new,
                evidence_excerpts=op.get("evidence_excerpts", []),
            )
            fingerprint = json.dumps(
                [key, op["fact_id"], row], ensure_ascii=False, sort_keys=True
            )
            if cache.get(fingerprint) is True:
                continue
            rows.append(row)
            paths.append((path, op["fact_id"]))
            fingerprints.append(fingerprint)
    format_failures = []
    if rows:
        round_no = len(audit["rounds"])
        assert round_no < 2
        failed = review_rows(
            "fact_change_review",
            rows,
            caller,
            Path(directory) / "change_review" / str(round_no),
            format_failures=format_failures,
        )
        audit["rounds"].append(
            dict(
                selected=[fid for _, fid in paths],
                rejected=[paths[i][1] for i in failed],
            )
        )
        for i, (path, fid) in enumerate(paths):
            cache[fingerprints[i]] = i not in failed
            if i in failed:
                problems.setdefault(path, []).append(
                    "new_old_inconsistent:" + failed[i]
                )
                audit["rejected"].append(
                    dict(fact_id=fid, round=round_no + 1, reason=failed[i])
                )
    else:
        failed = {}
    if format_failures or audit.get("degraded"):
        from .layer2_degradation import note

        pending_updates = cache.setdefault("format_rejected_updates", set())
        approved = {path for i, (path, _) in enumerate(paths) if i not in failed}
        approved_ids = {fid for path, fid in paths if path in approved}
        affected = {paths[i][1] for indices, _, _ in format_failures for i in indices}
        pending_updates.difference_update(
            fid
            for path, fid in paths
            if path in approved and path.startswith("updated_facts[")
        )
        pending_updates.update(
            paths[i][1]
            for indices, _, _ in format_failures
            for i in indices
            if paths[i][0].startswith("updated_facts[")
        )
        previous = audit.pop("degraded", [])
        pending_ids = {fid for item in previous for fid in item["ids"]}
        for key in ("updated_facts", "retired_facts"):
            for i, op in enumerate(result[key]):
                path = f"{key}[{i}]"
                if (
                    op["fact_id"] in pending_ids
                    and path not in approved
                    and path not in problems
                ):
                    problems[path] = ["new_old_inconsistent:review_not_approved"]
        submitted_updates = {op["fact_id"] for op in result["updated_facts"]}
        for i, op in enumerate(result["retired_facts"]):
            target = op["replaced_by"]
            # Pin dependency rejection before restore_valid_operations. The
            # ledger's final check covers targets that are still submitted.
            if target in pending_updates and (
                not is_retry or target not in submitted_updates
            ):
                problems.setdefault(f"retired_facts[{i}]", []).append(
                    "replacement_update_rejected"
                )
        for item in previous:
            kept = [fid for fid in item["ids"] if fid not in approved_ids | affected]
            if kept:
                note(audit, item["step"], kept, item["code"], scope=item["scope"])
        for indices, code, scope in format_failures:
            note(
                audit,
                "fact_change_review",
                [paths[i][1] for i in indices],
                code,
                scope=scope,
            )


def restoration_issues(initial, original, revised, state):
    """A changed reviewed operation must reach round two rather than be pinned."""
    issues = copy.deepcopy(initial)
    facts = {f["fact_id"]: f for f in state["facts"]}
    for key in ("updated_facts", "retired_facts"):
        for i, old in enumerate(original[key]):
            fact = facts.get(old["fact_id"], {})
            relevant = fact.get("block") == 3 or fact.get("kind") == "底线"
            if key == "updated_facts":
                relevant |= int(old["block"]) == 3 or old["kind"] == "底线"
            else:
                relevant &= old["basis"] in ("replaced", "duplicate")
            new = next(
                (x for x in revised[key] if x["fact_id"] == old["fact_id"]), None
            )
            if relevant and new is not None and new != old:
                issues.setdefault(f"{key}[{i}]", []).append("new_old_recheck_required")
    return issues


def validate_mentions(result, state, diary_text):
    from . import layer2_v2 as v

    facts = {
        f["fact_id"]
        for f in state["facts"]
        if f["status"] == "current" and f.get("kind") not in DOOR_KINDS
    }
    handled = {
        x["fact_id"] for k in ("updated_facts", "retired_facts") for x in result[k]
    }
    handled |= {x["temp_id"] for x in result["added_facts"]}
    accepted, dropped, seen = [], [], set()
    for op in result.get("mentioned_facts", []):
        fid = op["fact_id"]
        excerpts = v.evidence(op["evidence_excerpts"], diary_text)
        code = (
            "mention_not_in_catalog"
            if fid not in facts
            else "mention_already_handled"
            if fid in handled
            else "mention_duplicate"
            if fid in seen
            else "mention_evidence_mismatch"
            if len(excerpts) != len(op["evidence_excerpts"])
            else None
        )
        if code:
            dropped.append(dict(fact_id=fid, code=code))
        else:
            accepted.append(op)
            seen.add(fid)
    result["mentioned_facts"] = accepted
    return dropped


def classification_issues(value, batch):
    expected = {f["fact_id"] for f in batch}
    rows = value.get("facts", [])
    counts = Counter(r.get("fact_id") for r in rows)
    errors = {}
    if set(counts) - expected:
        errors["$"] = ["classification_extra_id"]
    for fid in expected:
        matches = [r for r in rows if r.get("fact_id") == fid]
        codes = []
        if counts[fid] != 1:
            codes.append("classification_id_exactly_once")
        else:
            pieces = matches[0].get("pieces", [])
            if not 1 <= len(pieces) <= 4:
                codes.append("classification_piece_count")
            for p in pieces:
                if p.get("kind") not in KINDS:
                    codes.append("classification_kind")
                text = p.get("statement", "")
                if not text.startswith(("用户", "凛祢")) or len(text) > 150:
                    codes.append("classification_statement")
        if codes:
            errors[fid] = codes
    return errors


def classify_once(state, current, caller, directory):
    from . import layer2_v2 as v

    if state.get("classification_v8_done"):
        return state["classification_v8_done"]
    pending = [f for f in state["facts"] if f["status"] == "current"]
    audit = dict(
        batches=0,
        split=[],
        fallback=[],
        fallback_details=[],
        retries=0,
        rejected=[],
        kinds={},
        call_failures=[],
        rounds=[],
    )
    for offset in range(0, len(pending), 8):
        batch = pending[offset : offset + 8]
        audit["batches"] += 1
        task = "\n".join(
            f"{f['fact_id']}｜{f['block']}｜{f['topic']}｜{f['statement']}"
            for f in batch
        )
        approved, problems, last_pieces, first_pieces = {}, {}, {}, {}
        for attempt in range(2):
            try:
                value = caller.call(
                    "classification",
                    v.prompt("classification", language=getattr(caller, "language", "zh")),
                    task
                    + localized_text(getattr(caller, "language", "zh"), "\n【只改这些编号和问题】\n", "\n【Repair only these IDs and issues】\n", "\n【該当番号と問題だけを修正】\n")
                    + json.dumps(problems, ensure_ascii=False),
                    Path(directory) / "classification" / str(offset) / str(attempt),
                )
            except Exception as exc:
                if not attempt or getattr(exc, "fatal_trial", False):
                    raise
                last_pieces = copy.deepcopy(first_pieces)
                code = "classification_rewrite_call_failed"
                affected = [f["fact_id"] for f in batch if f["fact_id"] not in approved]
                problems = {fid: [code] for fid in affected}
                audit["call_failures"].append(
                    dict(
                        batch=offset // 8 + 1,
                        fact_ids=affected,
                        code=code,
                        error_type=type(exc).__name__,
                    )
                )
                break
            problems = classification_issues(value, batch)
            available = {
                r["fact_id"]: r["pieces"]
                for r in value.get("facts", [])
                if r.get("fact_id") in {f["fact_id"] for f in batch}
            }
            last_pieces.update(available)
            if not attempt:
                first_pieces = copy.deepcopy(available)
            audit["rounds"].append(
                dict(
                    batch=offset // 8 + 1,
                    attempt=attempt + 1,
                    facts=[
                        dict(
                            fact_id=fid,
                            pieces=[
                                dict(kind=p["kind"], characters=len(p["statement"]))
                                for p in pieces
                            ],
                        )
                        for fid, pieces in available.items()
                    ],
                    issues={
                        fid: [code.split(":", 1)[0] for code in codes]
                        for fid, codes in problems.items()
                    },
                )
            )
            split_rows, split_ids = [], []
            for fact in batch:
                fid = fact["fact_id"]
                if fid in approved or fid in problems or "$" in problems:
                    continue
                pieces = available[fid]
                if len(pieces) == 1:
                    approved[fid] = pieces
                else:
                    split_ids.append(fid)
                    split_rows.append(
                        dict(
                            old=fact["statement"],
                            new="\n".join(p["statement"] for p in pieces),
                            evidence_excerpts=[],
                        )
                    )
            try:
                failed = review_rows(
                    "fact_change_review",
                    split_rows,
                    caller,
                    Path(directory)
                    / "classification_review"
                    / str(offset)
                    / str(attempt),
                )
            except Exception as exc:
                if not attempt or getattr(exc, "fatal_trial", False):
                    raise
                last_pieces = copy.deepcopy(first_pieces)
                code = "classification_recheck_call_failed"
                affected = [f["fact_id"] for f in batch if f["fact_id"] not in approved]
                problems = {fid: [code] for fid in affected}
                audit["call_failures"].append(
                    dict(
                        batch=offset // 8 + 1,
                        fact_ids=affected,
                        code=code,
                        error_type=type(exc).__name__,
                    )
                )
                break
            for i, fid in enumerate(split_ids):
                if i in failed:
                    problems[fid] = ["new_old_inconsistent:" + failed[i]]
                else:
                    approved[fid] = available[fid]
            if not problems:
                break
            if attempt == 0:
                audit["retries"] += 1
            audit["rejected"].append(
                dict(batch=offset, attempt=attempt + 1, issues=problems)
            )
        for fact in batch:
            fid = fact["fact_id"]
            pieces = approved.get(fid)
            if pieces is None:
                guesses = last_pieces.get(fid, [])
                if not guesses or any(p.get("kind") not in KINDS for p in guesses):
                    raise ValueError("classification_unresolved:" + fid)
                kind = (
                    "底线"
                    if any(p["kind"] == "底线" for p in guesses)
                    else guesses[0]["kind"]
                )
                pieces = [dict(kind=kind, statement=fact["statement"])]
                audit["fallback"].append(fid)
                audit["fallback_details"].append(
                    dict(
                        batch=offset // 8 + 1,
                        fact_id=fid,
                        kind=kind,
                        codes=[
                            code.split(":", 1)[0]
                            for code in problems.get(fid, problems.get("$", []))
                        ],
                    )
                )
            if len(pieces) == 1:
                fact["kind"] = pieces[0]["kind"]
                if fact["kind"] == "底线":
                    fact["block"] = 3
                    clear_review(fact)
                continue
            replacements = []
            for piece in pieces:
                new = copy.deepcopy(fact)
                new_id = v.next_id("fct", current, state["facts"], "fact_id")
                new.update(
                    fact_id=new_id,
                    kind=piece["kind"],
                    statement=piece["statement"],
                    retired=None,
                    status="current",
                    split_from=fid,
                )
                if new["kind"] == "底线":
                    new["block"] = 3
                    clear_review(new)
                state["facts"].append(new)
                replacements.append(new_id)
            v._retire(fact, current, "split", "kind_split", replacements)
            audit["split"].append(dict(fact_id=fid, replacements=replacements))
    audit["kinds"] = dict(
        Counter(f["kind"] for f in state["facts"] if f["status"] == "current")
    )
    state["classification_v8_done"] = audit
    state["classification_v8_on"] = str(current)
    v.save_json(Path(directory) / "classification-audit.json", audit)
    return audit


def _merge_fact_evidence(target, sources):
    for key in ("source_dates", "mentioned_on"):
        values = set(target.get(key, ()))
        for source in sources:
            values.update(source.get(key, ()))
        if values:
            target[key] = sorted(values)
    for source in sources:
        for item in source["evidence_history"]:
            if item not in target["evidence_history"]:
                target["evidence_history"].append(copy.deepcopy(item))


def unsplit_agreement(facts, original_id, current, *, updated_id=None, language="zh"):
    """Restore an untouched split, or append its condition to the edited child."""
    from . import layer2_v2 as v

    original = facts[original_id]
    retirement = original.get("retired") or {}
    if original["block"] not in v.FACT_BLOCKS or retirement.get("basis") != "split":
        raise ValueError("unsplit_parent_mismatch")
    children = [facts[fid] for fid in retirement["into"]]
    if any(
        child["status"] != "current" or child.get("split_from") != original_id
        for child in children
    ):
        raise ValueError("unsplit_child_mismatch")
    agreements = [child for child in children if child["kind"] == "约定"]
    if len(agreements) != 1:
        raise ValueError("unsplit_agreement_count")
    agreement = agreements[0]
    if updated_id is None:
        if any(
            child["last_updated_on"] != original["last_updated_on"]
            or child["previous_statements"] != original["previous_statements"]
            for child in children
        ):
            raise ValueError("unsplit_child_changed")
        target = original
        retired = children
        target.update(status="current", retired=None, kind="约定")
        target["anchor_review"] = copy.deepcopy(agreement.get("anchor_review", {}))
        clear_review(target)
        target.setdefault("anchor_review", {}).setdefault("history", []).append(
            dict(stage="unsplit", on=str(current), reason="unsplit")
        )
    else:
        if agreement["fact_id"] != updated_id or len(children) != 2:
            raise ValueError("unsplit_edited_child_mismatch")
        target = agreement
        v.mark_promise_editorial(target)
        retired = [child for child in children if child is not target]
        target["previous_statements"].append(
            dict(statement=target["statement"], until=str(current), reason="unsplit")
        )
        statement = target["statement"]
        separator = {"en": "; ", "ja": "、"}.get(language, "；")
        first = statement.removesuffix("。") if language == "zh" else statement.rstrip(".!?。！？")
        target["statement"] = first + separator + retired[0]["statement"]
    _merge_fact_evidence(target, retired)
    for child in retired:
        v._retire(child, current, "unsplit", "unsplit", target["fact_id"])
    return dict(
        fact_id=target["fact_id"], retired=[child["fact_id"] for child in retired]
    )


def _boundary_issues(value, batch):
    expected = set(batch)
    if not isinstance(value, dict) or set(value) != {"facts"}:
        return {"$": "boundary_result_shape"}
    rows = value["facts"]
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("fact_id"), str)
        for row in rows
    ):
        return {"$": "boundary_row_shape"}
    counts = Counter(row["fact_id"] for row in rows)
    problems = {
        fid: "boundary_id_count"
        for fid in expected | counts.keys()
        if counts[fid] != int(fid in expected)
    }
    for row in rows:
        fid = row["fact_id"]
        if (
            set(row) != {"fact_id", "kind", "reason"}
            or row["kind"] not in ("底线", "现状")
            or not isinstance(row["reason"], str)
            or not row["reason"].strip()
        ):
            problems.setdefault(fid, "boundary_row_invalid")
    return problems


def reclassify_boundaries(state, caller, directory):
    """P2b for replay only. A twice-invalid batch keeps every original kind."""
    from . import layer2_v2 as v

    by_id = {fact["fact_id"]: fact for fact in state["facts"]}
    pending = [
        f for f in by_id.values() if f["status"] == "current" and f["kind"] == "底线"
    ]
    audit = dict(facts=[], retries=[], fallback=[])
    changes = []
    for offset in range(0, len(pending), 8):
        batch = pending[offset : offset + 8]
        ids = [f["fact_id"] for f in batch]
        system = v.prompt("boundary_kind", language=getattr(caller, "language", "zh"))
        task = "\n".join(
            f"{f['fact_id']}｜{f['block']}｜{f['topic']}｜{f['statement']}"
            for f in batch
        )
        problems = {}
        for attempt in range(2):
            retry = (
                localized_text(getattr(caller, "language", "zh"), "\n【只改这些编号和问题】\n", "\n【Repair only these IDs and issues】\n", "\n【該当番号と問題だけを修正】\n")
                + json.dumps(problems, ensure_ascii=False, sort_keys=True)
                if problems
                else ""
            )
            value = caller.call(
                "boundary_kind",
                system,
                task + retry,
                Path(directory) / str(offset) / str(attempt),
            )
            problems = _boundary_issues(value, ids)
            if not problems:
                break
            if attempt == 0:
                audit["retries"].append(dict(ids=ids, issues=problems))
        if problems:
            audit["fallback"].extend(ids)
            rows = {
                fid: dict(kind="底线", reason="boundary_invalid_after_rewrite")
                for fid in ids
            }
        else:
            rows = {row["fact_id"]: row for row in value["facts"]}
        for fact in batch:
            fid = fact["fact_id"]
            kind = rows[fid]["kind"]
            block = fact["block"]
            if kind == "现状" and fact.get("split_from"):
                block = by_id[fact["split_from"]]["block"]
            changes.append((fact, kind, block))
            audit["facts"].append(
                dict(
                    fact_id=fid,
                    old_kind="底线",
                    new_kind=kind,
                    block=block,
                    reason=rows[fid]["reason"],
                )
            )
    for fact, kind, block in changes:
        fact.update(kind=kind, block=block)
    return audit


def consolidation_candidates(state, block, current):
    from . import layer2_v2 as v

    return [
        f
        for f in state["facts"]
        if f["status"] == "current"
        and f["block"] == block
        and not f.get("named_resident")
        and f.get("kind") in KINDS[1:]
        and not f.get("anchor_review", {}).get("faded_on")
        and not f.get("faded_on")
        and v.day(v.last_mentioned(f)) < v.day(current) - timedelta(days=90)
        and (
            f["kind"] == "长久"
            or f.get("anchor_review", {}).get("decision") == "keep"
            or any(
                h.get("decision") == "keep"
                for h in f.get("anchor_review", {}).get("history", [])
            )
        )
    ]


def consolidation_issues(
    groups, candidates, block, quota, *, decision33=False, check_total_quota=True
):
    from . import layer2_v2 as v

    ids = {f["fact_id"] for f in candidates}
    counts = Counter(fid for g in groups for fid in g.get("sources", []))
    errors = {}
    for i, group in enumerate(groups):
        sources = group.get("sources", [])
        codes = []
        if len(sources) < 2 or any(s not in ids or counts[s] != 1 for s in sources):
            codes.append("consolidation_source_invalid")
        if check_total_quota and sum(counts.values()) > quota:
            codes.append("consolidation_quota_exceeded")
        if (
            group.get("kind") not in DOOR_KINDS
            or block == 1
            and group.get("kind") != "门"
        ):
            codes.append("consolidation_kind")
        text = group.get("text", "")
        door = group.get("kind") == "门"
        limit = (
            (100 if block == 3 and not door else 80)
            if decision33
            else (120 if door else 150)
        )
        if not text or len(text) > limit:
            codes.append("consolidation_length")
        if decision33:
            statements = [f["statement"] for f in candidates if f["fact_id"] in sources]
            if v.has_unallowed_body_date(text, statements):
                codes.append("consolidation_precise_date")
            birthdays = {
                match
                for statement in statements
                for match in re.findall(
                    r"生日[是为在：:]?(\d{1,2}月\d{1,2}日)", statement
                )
            }
            if any(("生日" + stamp) not in text for stamp in birthdays):
                codes.append("consolidation_birthday_missing")
        if v.reader_user_word(text):
            codes.append("user_word")
        if v.person_word(text):
            codes.append("person_word")
        if codes:
            errors[i] = codes
    return errors


def _consolidation_sources(row, candidate_ids):
    sources = row.get("sources") if isinstance(row, dict) else None
    if not isinstance(sources, list) or not sources:
        return None
    if any(not isinstance(fid, str) or fid not in candidate_ids for fid in sources):
        return None
    return tuple(sorted(set(sources)))


def consolidate(
    state, block, current, caller, directory, *, early=False, history=None, read_diary=None
):
    from . import layer2_door_diary as diary
    from . import layer2_v2 as v
    from .layer2_degradation import note, recover_rows

    audit = dict(block=block, groups=[], rejected=[], truncated=False, selected=0)
    diary_audit = dict(checks=[], calls=0, repaired=[], not_collected=[])
    audit["diary_review"] = diary_audit
    last = state.setdefault("consolidation_last_on", {}).get(str(block))
    if last and (v.day(current) - v.day(last)).days < (7 if early else 30):
        return audit
    if (
        not last
        and not early
        and block == 3
        and v.day(current) < v.day(state["classification_v8_on"]) + timedelta(days=2)
    ):
        return audit
    quota = 10 - len(today_fades(state, current))
    candidates = consolidation_candidates(state, block, current)
    if len(candidates) < 2 or quota < 2:
        return audit
    audit["selected"] = len(candidates)
    state["consolidation_last_on"][str(block)] = str(current)
    candidate_ids = {f["fact_id"] for f in candidates}
    language = getattr(caller, "language", "zh")
    task = (
        localized_text(
            getattr(caller, "language", "zh"),
            f"【今天】{current}\n【这次最多收起】{quota} 条\n【够老的几条】\n",
            f"【Today】{current}\n【Maximum to consolidate】{quota} facts\n【Eligible older rows】\n",
            f"【今日】{current}\n【今回まとめる上限】{quota}件\n【対象の古い行】\n",
        )
        + "\n".join(
            f"{f['fact_id']}｜{wire_label('kind', f['kind'], language)}｜"
            f"{v.last_mentioned(f)}｜{f['statement']}"
            for f in candidates
        )
        + localized_text(getattr(caller, "language", "zh"), "\n【这一栏别的行（只读）】\n", "\n【Other rows in this block (read only)】\n", "\n【この欄の他の行（参照のみ）】\n")
        + "\n".join(
            f["statement"]
            for f in state["facts"]
            if f["block"] == block
            and f["status"] == "current"
            and f["fact_id"] not in candidate_ids
        )
    )
    decision33 = bool(state.get("memory_timeline_version"))
    general = "consolidation" if decision33 else "consolidation_legacy"
    system = v.prompt(general, language=getattr(caller, "language", "zh")) + "\n\n" + v.prompt("consolidation_" + str(block), language=getattr(caller, "language", "zh"))
    approved, problems = {}, {}
    sources_by_id = {fact["fact_id"]: fact for fact in candidates}
    diary_errors, diary_sources = set(), {}
    failed_sources = set()
    deferred_groups, unknown_sources = {}, False
    for attempt in range(2):
        try:
            value, rejected = recover_rows(
                caller,
                "consolidation",
                system,
                task
                + localized_text(getattr(caller, "language", "zh"), "\n【只改这些组和问题】\n", "\n【Repair only these groups and issues】\n", "\n【該当組と問題だけを修正】\n")
                + json.dumps(problems, ensure_ascii=False)
                + (
                    localized_text(getattr(caller, "language", "zh"), "\n【退回的组所用日记】\n", "\n【Diaries for returned groups】\n", "\n【差し戻した組の日記】\n")
                    + json.dumps(
                        [
                            dict(sources=key, **row)
                            for key, row in diary_sources.items()
                        ],
                        ensure_ascii=False,
                    )
                    if diary_sources
                    else ""
                ),
                Path(directory) / "consolidation" / str(block) / str(attempt),
                list_key="groups",
            )
            v.validate_schema("consolidation", value)
        except v.ModelOutputLength:
            audit["truncated"] = True
            diary_audit["not_collected"].extend(sorted(diary_errors))
            return audit
        groups = value["groups"]
        malformed = [
            (_consolidation_sources(row, candidate_ids), code) for row, code in rejected
        ]
        if any(sources is None for sources, _ in malformed):
            unknown_sources = True
            problems = {"$": ["consolidation_source_invalid"]}
            audit["rejected"].append(dict(attempt=attempt + 1, issues=problems))
            continue
        problems = {}
        invalid_proposal_sources = set()
        for key, code in malformed:
            deferred_groups[key] = ("consolidation", code, "item")
            problems["sources:" + "|".join(key)] = [code]
            invalid_proposal_sources.update(key)

        degraded = bool(deferred_groups or unknown_sources)
        problems.update(
            consolidation_issues(
                groups,
                candidates,
                block,
                quota,
                decision33=decision33,
                check_total_quota=not degraded,
            )
        )
        if degraded:
            used = {s for key in approved for s in key}
            for i, group in enumerate(groups):
                key = tuple(sorted(group["sources"]))
                if i in problems or key in approved:
                    continue
                if (
                    invalid_proposal_sources.intersection(key)
                    or used.intersection(key)
                    or any(
                        old != key and not set(old).isdisjoint(key)
                        for old in deferred_groups
                    )
                ):
                    problems[i] = ["consolidation_source_invalid"]
        valid_indices = [
            i
            for i in range(len(groups))
            if i not in problems
            and tuple(sorted(groups[i]["sources"])) not in approved
            and not failed_sources.intersection(groups[i]["sources"])
        ]
        keys = {i: tuple(sorted(groups[i]["sources"])) for i in valid_indices}
        format_failures = []
        bad = review_rows(
            "consolidation_review",
            [
                dict(
                    text=groups[i]["text"],
                    facts=(
                        list(diary_sources[keys[i]]["diaries"].values())
                        if keys[i] in diary_sources
                        else [
                            f["statement"]
                            for f in candidates
                            if f["fact_id"] in groups[i]["sources"]
                        ]
                    ),
                )
                for i in valid_indices
            ],
            caller,
            Path(directory) / "consolidation_review" / str(block) / str(attempt),
            format_failures=format_failures,
        )
        for indices, code, scope in format_failures:
            for j in indices:
                deferred_groups[keys[valid_indices[j]]] = (
                    "consolidation_review",
                    code,
                    scope,
                )
        for j, i in enumerate(valid_indices):
            if j in bad:
                problems[i] = ["consolidation_inconsistent:" + bad[j]]
        verdicts = {}
        if read_diary is not None or history is not None:
            items = {
                keys[i]: diary.fact_row(
                    groups[i]["text"],
                    [sources_by_id[fid] for fid in keys[i]],
                    read_diary or (lambda stamp: diary.read_diary(history, stamp)),
                )
                for i in valid_indices
                if i not in problems
            }
            verdicts = diary.review(
                "consolidation_diary_review",
                items,
                caller,
                Path(directory)
                / "consolidation_diary_review"
                / str(block)
                / str(attempt),
                diary_audit,
            )
        failed = {}
        for i in valid_indices:
            if i in problems:
                continue
            key = keys[i]
            record = verdicts.get(key, {})
            verdict = record.get("verdict")
            if verdict == "failed":
                diary_errors.add(key)
                failed_sources.update(key)
                failed[i] = [record["reason"]]
                if record.get("degraded_code"):
                    note(audit, "consolidation_review", key, record["degraded_code"])
                continue
            if verdict == "wrong":
                diary_errors.add(key)
                if attempt == 0:
                    diary_sources[key] = items[key][0]
                problems[i] = [localized_text(
                    getattr(caller, "language", "zh"), "这一句和日记对不上：",
                    "This summary disagrees with the diary: ", "この一文は日記と一致しない：",
                ) + record["reason"]]
                continue
            used = {s for g in approved.values() for s in g["sources"]}
            if used.intersection(key) or len(used) + len(key) > quota:
                problems[i] = ["consolidation_quota_or_overlap"]
                continue
            approved[key] = copy.deepcopy(groups[i])
            deferred_groups.pop(key, None)
            if key in diary_errors and verdict == "consistent":
                diary_audit["repaired"].append(key)
        if problems or failed:
            audit["rejected"].append(
                dict(attempt=attempt + 1, issues=problems | failed)
            )
        if not problems:
            break
    used = {s for key in approved for s in key}
    if unknown_sources and candidate_ids - used:
        note(
            audit,
            "consolidation",
            candidate_ids - used,
            "consolidation_source_invalid",
            scope="batch",
        )
    batch_review_ids = {}
    for key, (step, code, scope) in deferred_groups.items():
        if scope == "batch":
            batch_review_ids.setdefault((step, code), set()).update(key)
        else:
            note(audit, step, key, code)
    for (step, code), ids in batch_review_ids.items():
        note(audit, step, ids, code, scope="batch")
    diary_audit["not_collected"].extend(sorted(diary_errors - approved.keys()))
    facts = {f["fact_id"]: f for f in state["facts"]}
    for group in approved.values():
        sources = [facts[fid] for fid in group["sources"]]
        fid = v.next_id("fct", current, state["facts"], "fact_id")
        new = v._blank_fact(
            fid, block, group["kind"], group["text"], current, kind=group["kind"]
        )
        new["door_sources"] = group["sources"]
        new["source_dates"] = sorted({d for f in sources for d in f["source_dates"]})
        state["facts"].append(new)
        for fact in sources:
            mark_fade(fact, current, "door", into=fid, stage="door")
        audit["groups"].append(
            dict(fact_id=fid, kind=group["kind"], sources=group["sources"])
        )
    return audit


def gate(state, current):
    from . import layer2_v2 as v

    audit = dict(gate_fades=[], gate_overrides=[], gate_short={})
    excess = state.get("prior_length_excess", {})
    kind_order = {"一次": 0, "现状": 1, "约定": 2, "门": 3, "大意": 3}
    long_ids = long_fact_ids(state)
    today = v.day(current)
    # In timeline publications plan_retention already owns block 5 visibility.
    for block in ((1, 3) if state.get("memory_timeline_version") else (1, 3, 5)):
        needed = excess.get(str(block), excess.get(block, 0))
        if not needed:
            continue
        removed = sum(
            len(f["statement"])
            for f in today_fades(state, current)
            if f["block"] == block
        )
        ordered = []
        for fact in state["facts"]:
            record = fact.get("anchor_review", {})
            kind = fact.get("kind")
            previous = last_model_judgment(fact)
            if (
                fact["status"] != "current"
                or fact["block"] != block
                or kind not in kind_order
                or protected_from_aging(fact, long_ids)
                or record.get("faded_on")
                or fact.get("faded_on")
                or v.day(v.last_mentioned(fact)) >= today - timedelta(days=60)
                or kind in DOOR_KINDS
                and v.day(fact["first_observed_on"]) >= today - timedelta(days=90)
                or not (
                    previous.get("decision") == "fade"
                    or not previous
                    and kind == "一次"
                )
            ):
                continue
            order = (
                0 if previous else 1,
                kind_order[kind],
                v.last_mentioned(fact),
                fact["fact_id"],
            )
            ordered.append((order, fact, previous))
        for _, fact, previous in sorted(ordered, key=lambda item: item[0]):
            if removed >= needed or len(today_fades(state, current)) >= 10:
                break
            row = dict(
                fact_id=fact["fact_id"],
                kind=fact.get("kind"),
                last_mentioned=v.last_mentioned(fact),
                previous_judgment={
                    key: previous[key] for key in ("on", "decision", "kind")
                }
                if previous
                else None,
            )
            mark_fade(fact, current, "gate")
            audit["gate_fades"].append(row)
            removed += len(fact["statement"])
        if removed < needed:
            audit["gate_short"][str(block)] = needed - removed
    return audit


def before_render(state, current, caller, directory, *, history=None, read_diary=None):
    audits = []
    for block in (1, 3):
        early = bool(state.get("prior_length_excess", {}).get(str(block), 0))
        audits.append(
            consolidate(
                state, block, current, caller, directory,
                early=early, history=history, read_diary=read_diary,
            )
        )
    degraded = [item for audit in audits for item in audit.get("degraded", ())]
    if degraded:
        from . import layer2_v2 as v

        v.save_json(
            Path(directory) / "consolidation" / "decisions_audit.json",
            dict(degraded=degraded),
        )
    return dict(consolidation=audits, **gate(state, current))
