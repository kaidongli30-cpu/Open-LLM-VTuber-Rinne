"""Length and display policy for caller-owned Layer 2 snapshots."""

from __future__ import annotations

from datetime import timedelta
import copy
import json

from .memory_wire import wire_values

from ..prompt_locale import localized_text
from pathlib import Path

BLOCK_LIMITS = {1: 3400, 2: 2800, 3: 2700, 4: 4700, 5: 1900, 6: 400}
TOTAL_LIMIT = 16000


def last_mentioned(fact):
    from .layer2_v2 import last_mentioned as mentioned

    return mentioned(fact)


def display_policy(fact, current):
    from . import layer2_v2 as v

    if fact["status"] != "current":
        return "hidden", "not_current"
    if fact.get("named_resident"):
        return "full", "named_resident"
    if fact.get("kind") == "底线":
        return "full", "boundary"
    if fact["block"] == 5 and (plan := fact.get("plan_retention")):
        return (
            ("hidden", "plan_fade")
            if plan["decision"] == "fade"
            else ("full", "plan_keep")
        )
    anchor = fact.get("anchor_review", {})
    if (
        fact["block"] in (1, 3, 5, 6)
        and anchor.get("last_updated_on") == fact.get("last_updated_on")
        and anchor.get("faded_on")
    ):
        return "hidden", "anchor_fade"
    mentioned = v.day(v.display_last_mentioned(fact))
    long_term = fact.get("kind") == "长久"
    if not long_term and fact["block"] == 2 and fact["temporal_class"] != "persistent":
        if mentioned < v.months_before(current, 3):
            return "hidden", "unmentioned_three_months"
        if mentioned < v.day(current) - timedelta(days=14):
            return "faded", "unmentioned_fourteen_days"
    if not long_term and fact["block"] == 5 and fact.get("expected_end_on"):
        end = v.day(fact["expected_end_on"])
        if v.day(current) > end + timedelta(days=14) and mentioned <= end:
            return "hidden", "expired_fourteen_days_unmentioned"
    return "full", "current"


def apply_display_policy(state, current):
    from . import layer2_v2 as v

    records = []
    for fact in state["facts"]:
        mode, reason = display_policy(fact, current)
        previous = fact.get("display_policy", {}).get("mode", "full")
        fact["display_policy"] = dict(mode=mode, reason=reason, on=v.iso(current))
        if mode != previous:
            records.append(dict(id=fact["fact_id"], mode=mode, reason=reason))
    return records


def block_sizes(projection):
    return {
        int(block["block"]): len(
            "\n".join("- " + row["text"] for row in block["lines"])
        )
        for block in projection["blocks"]
    }


def size_audit(projection):
    from . import layer2_v2 as v

    sizes = block_sizes(projection)
    total = len(v.render_overview(projection))
    return dict(
        blocks=sizes,
        total=total,
        excess={
            b: max(0, sizes.get(b, 0) - limit) for b, limit in BLOCK_LIMITS.items()
        },
        total_excess=max(0, total - TOTAL_LIMIT),
    )


def _size_for_shortening(projection):
    audit = size_audit(projection)
    # These were locally required display changes. They must not buy another
    # model call now, or make tomorrow's aging pass run early.
    repair_chars = sum(
        row.get("promise_date_extra_chars", 0)
        for block in projection["blocks"]
        if int(block["block"]) == 5
        for row in block["lines"]
    )
    if repair_chars:
        audit["blocks"][5] -= repair_chars
        audit["excess"][5] = max(0, audit["blocks"][5] - BLOCK_LIMITS[5])
        audit["total"] -= repair_chars
        audit["total_excess"] = max(0, audit["total"] - TOTAL_LIMIT)
    return audit


def shortening_order(state, block):
    return [
        f["fact_id"]
        for f in sorted(
            (
                f
                for f in state["facts"]
                if f["status"] == "current"
                and f["block"] == block
                and not f.get("named_resident")
                and f.get("kind") not in ("底线", "门", "大意")
            ),
            key=lambda f: (last_mentioned(f), f["fact_id"]),
        )
    ]


def early_diary_candidates(state, current):
    from . import layer2_v2 as v

    return [
        m
        for m in sorted(
            state["memories"], key=lambda m: (m["date_end"], m["memory_id"])
        )
        if m["status"] == "current"
        and v.memory_mode(m, current) == "远"
        and not v.retention_protected(m, state)
        and m.get("retention", {}).get("decision") == "diary_only"
    ]


def inherit_anchor_decisions(state, previous):
    registry = {
        m["memory_id"]: copy.deepcopy(m["retention"])
        for m in previous["memories"]
        if m.get("retention")
    }
    state["anchor_decision_registry"] = registry
    for memory in state["memories"]:
        if memory["memory_id"] in registry:
            memory["retention"] = copy.deepcopy(registry[memory["memory_id"]])
            memory["anchor_decision_source"] = "part1b"


def ensure_anchor_decision(memory, state, current, caller, run_dir):
    from .layer2_fading import decide_retention

    if not memory.get("retention"):
        inherited = state.get("anchor_decision_registry", {}).get(memory["memory_id"])
        if inherited:
            memory["retention"] = copy.deepcopy(inherited)
            memory["anchor_decision_source"] = "part1b"
        else:
            single = dict(state, memories=[memory])
            decide_retention(
                single,
                current,
                caller,
                Path(run_dir) / "anchor_review" / memory["memory_id"],
                preview_before=str(current),
            )
            if memory.get("retention"):
                memory["anchor_decision_source"] = "本次补判"
    return memory.get("retention", {}).get("decision")


def visible_facts(state, block, current):
    return [
        f
        for f in state["facts"]
        if f["block"] == block and display_policy(f, current)[0] != "hidden"
    ]


def unchanged_ids(before, facts):
    old = {f["fact_id"]: f for f in before["facts"]}
    keys = (
        "statement",
        "topic",
        "status",
        "block",
        "temporal_class",
        "expected_end_on",
    )
    return {
        f["fact_id"]
        for f in facts
        if f["fact_id"] in old
        and all(f.get(k) == old[f["fact_id"]].get(k) for k in keys)
    }


def policy_locked(before, facts, old_lines, current, allowed=()):
    fixed = unchanged_ids(before, facts) - set(allowed)
    return [
        copy.deepcopy(row)
        for row in old_lines
        if row["source_ids"] and set(row["source_ids"]) <= fixed
    ]


def fallback_checked(before, facts, old_lines, current, *, verbatim_ids=()):
    from . import layer2_v2 as v

    # Fading alone does not invalidate yesterday's wording in this fallback.
    lines = policy_locked(before, facts, old_lines, current)
    if verbatim_ids:
        verbatim = set(verbatim_ids)
        lines = [
            row
            for row in old_lines
            if row["text"]
            and (
                row in lines
                or (row["source_ids"] and set(row["source_ids"]) <= verbatim)
            )
        ]
    covered = {fid for row in lines for fid in row["source_ids"]}
    debt = []
    for fact in facts:
        if fact["fact_id"] in covered:
            continue
        text = v.fallback_line_text(fact["statement"])
        lines.append(dict(text=text, source_ids=[fact["fact_id"]]))
    if verbatim_ids:
        original_rows = {(tuple(row["source_ids"]), row["text"]): row for row in lines}
        lines = [
            original_rows[(tuple(row["source_fact_ids"]), row["text"])]
            for row in splice_rewritten_rows(
                old_lines,
                [],
                [dict(text=r["text"], source_fact_ids=r["source_ids"]) for r in lines],
            )
        ]
    return lines, debt


def check_daily_block(value, facts, old_lines, locked, current, *, decision33=False):
    from . import layer2_v2 as v

    errors = {}
    used = {fid for row in value["lines"] for fid in row["source_fact_ids"]}
    missing = {f["fact_id"] for f in facts} - used
    if missing:
        errors["coverage"] = ["fact_coverage_mismatch"]
    if not v.block_preserved(value, locked):
        errors["unchanged"] = ["unchanged_line_modified"]
    if decision33:
        return errors
    repaired_locks = {
        tuple(row["source_ids"]) for row in locked if "promise_date_extra_chars" in row
    }
    for index, row in enumerate(value["lines"]):
        if tuple(row["source_fact_ids"]) in repaired_locks:
            continue
        sources = [f for f in facts if f["fact_id"] in row["source_fact_ids"]]
        if sources and any(display_policy(f, current)[0] == "faded" for f in sources):
            if len(row["text"]) > 60 or v.has_unallowed_body_date(
                row["text"], [f["statement"] for f in sources]
            ):
                errors.setdefault(f"lines[{index}]", []).append(
                    "faded_line_limit_or_date"
                )
    return errors


def review_block(value, facts, old_lines, caller, directory, *, review_ids=()):
    from . import layer2_v2 as v

    rows = []
    original_indices = []
    for index, row in enumerate(value["lines"]):
        source_ids = set(row["source_fact_ids"])
        if source_ids.isdisjoint(review_ids) and any(
            row["text"] == old["text"]
            and source_ids == set(old["source_ids"])
            for old in old_lines
        ):
            continue
        rows.append(
            dict(
                index=len(rows),
                text=row["text"],
                facts=[
                    v.review_fact_text(f["statement"])
                    for f in facts
                    if f["fact_id"] in row["source_fact_ids"]
                ],
            )
        )
        original_indices.append(index)
    if not rows:
        return {}
    review_prompt = v.prompt("block_review", language=getattr(caller, "language", "zh"))
    if review_ids:
        review_prompt += localized_text(
            getattr(caller, "language", "zh"),
            "\n本次点名复核。若来源同时写了本人尚在考虑的选择和这样选的理由，"
            "请在 reason 中引出阅读行自身表达该选择未定的短语，核对未定的是同一个行动。"
            "若只能引出理由、条件，或不确定的是另一件事，判不一致。意思清楚即可，无须照抄来源。",
            "\nReview the specified lines. If the source gives both an undecided option and a reason for considering it, "
            "quote the phrase in the reading line that leaves that same action undecided in reason. "
            "If the line only gives reasons or conditions, or leaves a different action undecided, mark inconsistent. "
            "Clear meaning suffices; the line need not reproduce the source verbatim.",
            "\n指定行を再確認する。出典に検討中の選択肢と理由があれば、同じ行動について未確定と分かる"
            "閲覧行自体の語句を reason に抜き出す。理由・条件しかない、または未確定なのが別の行動なら"
            "不一致とする。意味が明確なら出典の逐字転記は不要。",
        )
    result = caller.call(
        "block_review",
        review_prompt,
        json.dumps(wire_values(rows, getattr(caller, "language", "zh")), ensure_ascii=False),
        Path(directory) / "review",
    )
    v.validate_schema("block_review", result)
    v.save_json(Path(directory) / "review-result.json", result)
    if len(result["rows"]) != len(rows) or {r["index"] for r in result["rows"]} != {
        r["index"] for r in rows
    }:
        return {"review": ["review_coverage_mismatch"]}
    return {
        f"lines[{original_indices[r['index']]}]": [
            "speaker_inconsistent:" + r["reason"]
        ]
        for r in result["rows"]
        if not r["consistent"]
    }


def shortening_records(state, prior):
    """Keep no-progress records only while all source revisions still match."""
    facts = {f["fact_id"]: f for f in state["facts"]}
    return {
        fid: copy.deepcopy(record)
        for fid, record in prior.get("shortening_unchanged", {}).items()
        if fid in facts
        and facts[fid].get("last_updated_on") == record["last_updated_on"]
    }


def select_shortening(state, prior, block, current, excess, *, changeable=None):
    """Select complete editable rows totaling at least four times the excess."""
    ordered = shortening_order(state, block)
    eligible = {f["fact_id"] for f in visible_facts(state, block, current)} & set(
        ordered
    )
    if changeable is not None:
        eligible &= changeable
    skipped = set(shortening_records(state, prior))
    selected, counted = set(), set()
    characters = 0
    for fid in ordered:
        for index, row in enumerate(prior.get("lines", [])):
            ids = set(row["source_ids"])
            if (
                fid not in ids
                or index in counted
                or not ids <= eligible
                or ids & skipped
            ):
                continue
            counted.add(index)
            selected.update(ids)
            characters += len(row["text"])
        if characters >= max(excess, 1) * 4:
            break
    return [fid for fid in ordered if fid in selected]


def splice_rewritten_rows(old_lines, locked, rewritten):
    """Place rewritten rows at their earliest shared source's old position."""
    positions = {}
    for index, row in enumerate(old_lines):
        for fid in row["source_ids"]:
            positions.setdefault(fid, index)
    rows = [dict(text=r["text"], source_fact_ids=r["source_ids"]) for r in locked]
    rows += rewritten
    return sorted(
        rows,
        key=lambda r: min(
            (positions[fid] for fid in r["source_fact_ids"] if fid in positions),
            default=len(old_lines),
        ),
    )


def enforce_limits(
    state, projection, current, caller, examples, run_dir, *, changeable_ids=None
):
    from . import layer2_v2 as v

    v.discard_legacy_memory_targets(state)
    audit = dict(before=size_audit(projection), shortened=[], merged=[], diary=[])
    # Try a bounded oldest-first prefix. Other lines remain locked.
    for block in v.FACT_BLOCKS:
        prior = v._projection_map(projection).get(block, {})
        planning = _size_for_shortening(projection)
        size = planning["blocks"].get(block, 0)
        if size <= BLOCK_LIMITS[block] and not planning["total_excess"]:
            continue
        target = min(BLOCK_LIMITS[block], max(0, size - planning["total_excess"]))
        changeable = changeable_ids.get(block) if changeable_ids is not None else None
        selected = select_shortening(
            state, prior, block, current, size - target, changeable=changeable
        )
        if changeable is not None and not selected:
            continue
        state["length_request"] = dict(
            block=block, target=target, oldest_first=selected
        )
        try:
            new, metrics = v.call_block_render(
                state,
                state,
                projection,
                block,
                current,
                caller,
                examples,
                Path(run_dir) / "limits",
                allowed_change_ids=selected,
            )
        finally:
            state.pop("length_request", None)
        records = shortening_records(state, prior)
        if new.get("render_mode") != "fallback":
            facts = {f["fact_id"]: f for f in state["facts"]}
            for row in prior.get("lines", []):
                if not set(row["source_ids"]) & set(selected):
                    continue
                if any(
                    row["text"] == result["text"]
                    and set(row["source_ids"]) == set(result["source_ids"])
                    for result in new["lines"]
                ):
                    for fid in row["source_ids"]:
                        records[fid] = dict(
                            on=v.iso(current),
                            last_updated_on=facts[fid].get("last_updated_on"),
                        )
        new["shortening_unchanged"] = records
        projection["blocks"] = [
            new if int(b["block"]) == block else b for b in projection["blocks"]
        ]
        audit["shortened"].append(dict(block=block, ids=selected, metrics=metrics))
    audit["after"] = size_audit(projection)
    effective_excess = _size_for_shortening(projection)["excess"]
    if effective_excess != audit["after"]["excess"]:
        audit["excess_for_shortening"] = effective_excess
    v.save_json(Path(run_dir) / "length-audit.json", audit)
    return audit


def pending_diaries(as_of, current, read_diary):
    from . import layer2_v2 as v

    dates, parts = [], []
    stamp = v.day(as_of) + timedelta(days=1)
    while stamp <= v.day(current):
        name = v.iso(stamp)
        try:
            text = read_diary(name)
        except FileNotFoundError:
            stamp += timedelta(days=1)
            continue
        dates.append(name)
        parts.append("【日记日期】" + name + "\n" + text)
        stamp += timedelta(days=1)
    return "\n\n".join(parts), dates


def restore_valid_operations(prepared, original, issues, keys):
    """Pin valid first-pass operations when content repair re-submits a packet."""
    restored = []
    for key in keys:
        if key in issues:
            continue
        valid = [
            copy.deepcopy(op)
            for i, op in enumerate(original[key])
            if f"{key}[{i}]" not in issues and "$" not in issues
        ]

        def identity(op):
            for field in ("fact_id", "memory_id", "temp_id"):
                if field in op:
                    return field, op[field]
            return json.dumps(op, ensure_ascii=False, sort_keys=True)

        for op in valid:
            index = next(
                (
                    i
                    for i, current in enumerate(prepared[key])
                    if identity(current) == identity(op)
                ),
                None,
            )
            if index is None:
                prepared[key].append(op)
                index = len(prepared[key]) - 1
            else:
                prepared[key][index] = op
            restored.append((key, index))
    return restored
