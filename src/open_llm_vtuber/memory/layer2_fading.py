"""Fading policy helpers. All functions operate on caller-owned snapshots."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from .memory_wire import wire_values

from ..prompt_locale import localized_text
from .layer2_degradation import note, recover_rows


def _retention_response(caller, kind, task, directory, ids, id_key):
    from . import layer2_v2 as v

    packet, rejected = recover_rows(
        caller, kind, v.prompt(kind, language=getattr(caller, "language", "zh")), task, directory, list_key="decisions"
    )
    if not rejected:
        v.validate_schema(kind, packet)

    rows, errors = {}, {}
    batch_error = None
    for row in packet["decisions"]:
        item_id = row[id_key]
        if item_id not in ids:
            batch_error = "retention_unrecognized_id"
        elif item_id in rows:
            errors[item_id] = "retention_duplicate_id"
        else:
            rows[item_id] = row
    for raw, code in rejected:
        item_id = raw.get(id_key) if isinstance(raw, dict) else None
        if isinstance(item_id, str) and item_id in ids:
            errors[item_id] = code
        else:
            batch_error = code
    for item_id in ids:
        if item_id not in rows:
            errors.setdefault(item_id, "retention_missing_id")
    valid = {item_id: row for item_id, row in rows.items() if item_id not in errors}
    return valid, errors, batch_error


def _note_retention_errors(audit, step, ids, accepted, errors, batch_error):
    unresolved = [item_id for item_id in ids if item_id not in accepted]
    if not unresolved:
        return
    if batch_error:
        note(audit, step, ids, batch_error, scope="batch")
    else:
        for item_id in unresolved:
            note(audit, step, [item_id], errors[item_id])


def anniversary_body_date(value, line):
    # Exact date tokens, not numeric substring matches.
    def parts(text):
        return re.findall(r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})[日号]", text)

    dates = parts(value)
    return bool(dates) and any(
        (not y or not yy or y == yy) and m == mm and d == dd
        for y, m, d in dates
        for yy, mm, dd in parts(line)
    )


def protected_block_lines(facts, old, allowed_change_ids=None):
    return [
        copy.deepcopy(row)
        for row in old
        if row["source_ids"]
        and allowed_change_ids is not None
        and not set(row["source_ids"]) & set(allowed_change_ids)
    ]


def block_preserved(value, locked):
    return all(
        any(
            row["text"] == prior["text"]
            and set(row["source_fact_ids"]) == set(prior["source_ids"])
            for row in value["lines"]
        )
        for prior in locked
    )


def memory_retention_stage(memory, current):
    from . import layer2_v2 as v

    cached = memory.get("retention", {})
    if not cached.get("stage"):
        return "一周" if v.memory_mode(memory, current) == "远" else None
    if cached["decision"] != "keep" or cached.get("kind") not in (
        "大事难关",
        "出门心意",
    ):
        return None
    seen = {r.get("stage") for r in memory.get("retention_history", [])} | {
        cached["stage"]
    }
    for months, stage in ((3, "三个月"), (6, "半年")):
        if (
            v.day(memory["date_end"]) <= v.months_before(current, months)
            and stage not in seen
        ):
            return stage
    return None


def decide_retention(state, current, caller, run_dir, preview_before=None):
    from . import layer2_v2 as v

    pending = []
    stages = {}
    obsolete_decisions = {}
    audit = dict(
        classified=0,
        stages={k: 0 for k in ("一周", "三个月", "半年")},
        kinds={},
        decisions={"keep": 0, "diary_only": 0},
        retention_left_undecided=[],
        reason_mismatch_initial_ids=[],
        reason_mismatch_unaccepted_ids=[],
    )
    for memory in state["memories"]:
        if memory["status"] != "current":
            continue
        cached = memory.get("retention", {})
        obsolete = cached.get("source") == "manual" or cached.get("reason") in (
            "用户手写，按决定8保留",
            "纪念日或已判定留下",
        )
        if obsolete:
            obsolete_decisions[memory["memory_id"]] = cached
            memory.pop("retention", None)
            cached = {}
        stage = memory_retention_stage(memory, current)
        preview = bool(preview_before and memory["date_end"] <= preview_before)
        if not stage:
            # A near-memory preview becomes effective when it first reaches far.
            if (
                cached.get("stage")
                and cached["decision"] == "diary_only"
                and v.memory_mode(memory, current) == "远"
            ):
                memory["status"] = "diary_only"
                memory.setdefault("diary_only_on", v.iso(current))
            if not preview or cached.get("stage"):
                continue
            stage = "一周"
        stages[memory["memory_id"]] = stage
        pending.append(memory)
    for offset in range(0, len(pending), 10):
        batch = pending[offset : offset + 10]
        source = {m["memory_id"]: v.memory_source(m) for m in batch}
        texts = {
            mid: m["title"] + m["happened"] + m["why"] for mid, m in source.items()
        }
        rows = []
        for mid, m in source.items():
            stage = stages[mid]
            rows.append(
                {
                    **{
                        key: m.get(key)
                        for key in (
                            "memory_id",
                            "title",
                            "happened",
                            "why",
                            "later",
                            "reading_line",
                            "date_start",
                            "date_end",
                        )
                    },
                    "stage": stage,
                    "kind": "" if stage == "一周" else m["retention"]["kind"],
                    "previous_reason": ""
                    if stage == "一周"
                    else m["retention"]["reason"],
                    "anchor_hint": localized_text(
                        getattr(caller, "language", "zh"),
                        "落在纪念日上，通常有锚点",
                        "This falls on a listed special date and may have a strong anchor.",
                        "記念日の思い出なので、強い手がかりがあるかもしれない。",
                    )
                    if v.anniversary_memory(m, state)
                    else "",
                }
            )
        task = json.dumps(wire_values(rows, getattr(caller, "language", "zh")), ensure_ascii=False)
        accepted, issues = {}, []
        for attempt in range(2):
            result, codes, batch_error = _retention_response(
                caller,
                "retention",
                task + "\n" + json.dumps(issues, ensure_ascii=False),
                Path(run_dir) / "retention" / str(offset) / str(attempt),
                source,
                "memory_id",
            )
            if result is None:
                break
            issues = []
            for memory in batch:
                mid = memory["memory_id"]
                if mid in accepted:
                    continue
                row = result.get(mid)
                errors = []
                if row is None:
                    errors.append("每个输入编号恰好一次")
                else:
                    kind, decision, reason = (
                        row.get("kind"),
                        row.get("decision"),
                        row.get("reason", ""),
                    )
                    if (
                        kind
                        not in (
                            "大日子",
                            "大事难关",
                            "出门心意",
                            "心里话",
                            "亲密",
                            "小事",
                        )
                        or decision not in ("keep", "diary_only")
                        or not reason.strip()
                    ):
                        errors.append("种类和去留要符合格式，理由不能为空")
                    elif stages[mid] == "一周":
                        if (
                            kind in ("心里话", "亲密", "小事")
                            and decision != "diary_only"
                        ) or (kind == "大日子" and decision != "keep"):
                            errors.append(
                                "心里话、亲密、小事只能交给日记；大日子只能留下"
                            )
                    elif kind != memory["retention"]["kind"]:
                        errors.append("种类必须和上一次一样，只判去留")
                    other = v.reason_mismatch(
                        reason,
                        texts[mid],
                        {key: text for key, text in texts.items() if key != mid},
                    )
                    if other:
                        errors.append(
                            f"理由说的像是 {other} 那条，只说这一件自己为什么留下或交给日记"
                        )
                        audit[
                            "reason_mismatch_initial_ids"
                            if attempt == 0
                            else "reason_mismatch_unaccepted_ids"
                        ].append(mid)
                    if not errors:
                        accepted[mid] = row
                    else:
                        codes[mid] = (
                            "retention_reason_mismatch"
                            if other
                            else "retention_invalid_decision"
                        )
                if errors:
                    issues.append(mid + "：" + "；".join(errors))
            if not issues:
                break
        _note_retention_errors(audit, "retention", source, accepted, codes, batch_error)
        for memory in batch:
            mid = memory["memory_id"]
            if mid not in accepted:
                if mid in obsolete_decisions:
                    memory["retention"] = obsolete_decisions[mid]
                audit["retention_left_undecided"].append(mid)
                continue
            row = accepted[mid]
            v.record_retention(
                memory,
                row["decision"],
                row["reason"],
                current,
                kind=row["kind"],
                stage=stages[mid],
                preview=v.memory_mode(memory, current) == "近",
            )
            audit["classified"] += 1
            audit["stages"][stages[mid]] += 1
            audit["kinds"][row["kind"]] = audit["kinds"].get(row["kind"], 0) + 1
            audit["decisions"][row["decision"]] += 1
    audit["reason_mismatch_initial"] = len(audit["reason_mismatch_initial_ids"])
    audit["reason_mismatch_unaccepted"] = len(audit["reason_mismatch_unaccepted_ids"])
    if "degraded" in audit:
        v.save_json(Path(run_dir) / "retention" / "decisions_audit.json", audit)
    return audit


def _number(value):
    if value.isdigit():
        return int(value)
    table = dict(zip("零〇一二两三四五六七八九", (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
    if "十" in value:
        a, b = value.split("十", 1)
        return (table.get(a, 1) * 10) + table.get(b, 0)
    return table[value]


def coarse_temporal(text, current, *, dates=True, anniversaries=""):
    from . import layer2_v2 as v

    def clock(match):
        value = match.group()
        return (
            (value.split("点")[0] + "点过后")
            if "点" in value
            else value.split(":")[0] + "点过后"
        )

    text = v.CLOCK.sub(clock, text)

    def stamp(match):
        value = match.group()
        if anniversary_body_date(value, anniversaries):
            return value
        m = re.search(
            r"([一二三四五六七八九十0-9]+)月([一二三四五六七八九十0-9]+)[日号]", value
        )
        return (
            value[: m.start()]
            + f"{_number(m[1])}月"
            + (
                "上旬"
                if _number(m[2]) <= 10
                else "中旬"
                if _number(m[2]) <= 20
                else "下旬"
            )
        )

    return v.BODY_DATE.sub(stamp, text) if dates else text


def temporal_free(text):
    from . import layer2_v2 as v

    text = v.CLOCK.sub("", text)
    text = re.sub(r"[零〇一二两三四五六七八九十百0-9]+点过后", "", text)
    text = v.BODY_DATE.sub("", text)
    return re.sub(r"(?:\d{4}年)?\d{1,2}月[上中下]旬", "", text)


def cleanup_once(
    state,
    projection,
    current,
    caller,
    examples,
    run_dir,
    corrections=None,
    *,
    history=None,
):
    """Idempotent one-time migration on a snapshot, never publishes it."""
    from . import layer2_v2 as v

    state, projection = copy.deepcopy(state), copy.deepcopy(projection)
    if state.get("fading_cleanup_v1"):
        return state, projection, {"already_done": True}
    changes = []
    anniversary_line = state.get("anniversaries", {}).get("line", "")
    for family, key, field in [
        ("memories", "memory_id", "reading_line"),
        ("facts", "fact_id", "statement"),
    ]:
        for item in state[family]:
            if item["status"] != "current" or not (
                item.get("origin") == "manual" or item.get("line_mode") == "manual"
            ):
                continue
            old = item.get(field) or ""
            dated = (
                v.memory_mode(item, current) != "近"
                if family == "memories"
                else v.day(item["last_updated_on"])
                < v.day(current) - v.timedelta(days=14)
            )
            new = coarse_temporal(
                old, current, dates=dated, anniversaries=anniversary_line
            )
            if temporal_free(old) != temporal_free(new):
                raise ValueError("manual_temporal_preservation_failed")
            if old != new:
                item[field] = new
                changes.append(
                    dict(kind="manual_temporal", id=item[key], before=old, after=new)
                )
                for block in projection["blocks"]:
                    for row in block["lines"]:
                        if row["source_ids"] == [item[key]]:
                            if family == "facts" and row["text"] == old:
                                row["text"] = new
                            elif family == "memories":
                                prefix = v.MANUAL_PREFIX.match(row["text"])
                                if prefix:
                                    row["text"] = prefix[1] + "：" + new
    corrections = corrections or {}
    state.setdefault("manual_retention_decisions", {}).update(
        copy.deepcopy(corrections.get("retention", {}))
    )
    for edit in corrections.get("facts", []):
        f = next((f for f in state["facts"] if f["fact_id"] == edit["id"]), None)
        if f is None:
            continue
        if f["statement"] != edit["after"]:
            source_lines = [
                row["text"]
                for block in projection["blocks"]
                for row in block["lines"]
                if row["source_ids"] == [f["fact_id"]]
            ]
            if edit["before"] not in source_lines:
                raise ValueError("explicit_fact_correction_baseline_mismatch")
            v.mark_promise_editorial(f)
            f["previous_statements"].append(
                dict(
                    statement=f["statement"],
                    until=v.iso(current),
                    reason="手动更正",
                )
            )
            f["statement"] = edit["after"]
            changes.append(dict(kind="explicit_fact", id=f["fact_id"]))
        for block in projection["blocks"]:
            for row in block["lines"]:
                if row["source_ids"] == [f["fact_id"]]:
                    row["text"] = edit["after"]
    for extra in corrections.get("memories", []):
        existing = next(
            (m for m in state["memories"] if m["memory_id"] == extra["memory_id"]), None
        )
        if existing is None:
            m = v._blank_memory(
                extra["memory_id"],
                extra["date_start"],
                extra["date_end"],
                extra["title"],
                extra["happened"],
                extra["why"],
                "",
                current,
                origin="manual",
            )
            m.update(
                reading_line=extra["reading_line"],
                line_mode="manual",
                line_written_on=v.iso(current),
            )
            m["evidence_history"].append(
                v._evidence_entry("2026-11-16", [extra["reading_line"]], "用户口述")
            )
            state["memories"].append(m)
            changes.append(dict(kind="supplement", id=m["memory_id"]))
        elif existing.get("reading_line") != extra["reading_line"]:
            raise ValueError("supplement_id_occupied")
    metrics = {"changes": changes}
    metrics["fact_retention"] = decide_fact_retention(
        state, current, caller, run_dir, history=history
    )
    metrics["retention"] = decide_retention(state, current, caller, run_dir)
    metrics["memory_lines"] = v.call_memory_lines(
        state, current, v.memories_to_write(state, current), caller, examples, run_dir
    )
    old_projection = copy.deepcopy(projection)
    for block in v.FACT_BLOCKS:
        prior = v._projection_map(projection).get(block, {})
        facts = {
            f["fact_id"]: f
            for f in state["facts"]
            if f["block"] == block and f["status"] == "current"
        }
        allowed = set()
        rows = prior.get("lines", [])
        for row in rows:
            sources = [facts[fid] for fid in row["source_ids"] if fid in facts]
            if "以后没再提" in row["text"] and not any(
                f["temporal_class"] == "transient" for f in sources
            ):
                allowed.update(row["source_ids"])
        if block in (3, 5):
            for i, left in enumerate(rows):
                for right in rows[i + 1 :]:
                    same_topics = {
                        facts[fid]["topic"]
                        for fid in left["source_ids"]
                        if fid in facts
                    } & {
                        facts[fid]["topic"]
                        for fid in right["source_ids"]
                        if fid in facts
                    }
                    common = v.SequenceMatcher(
                        None,
                        left["text"].replace("用户", ""),
                        right["text"].replace("用户", ""),
                    ).find_longest_match()
                    if same_topics or common.size >= 6:
                        allowed.update(left["source_ids"] + right["source_ids"])
        merge_groups = []
        for group in corrections.get("merge_groups", {}).get(str(block), []):
            # A historical snapshot cannot contain facts first learned on a
            # later replay day. Defer them; never inject future facts.
            available = [fid for fid in group if fid in facts]
            deferred = sorted(set(group) - set(available))
            if deferred:
                metrics.setdefault("deferred_group_ids", {})[str(block)] = deferred
            if sum(bool(set(row["source_ids"]) & set(available)) for row in rows) > 1:
                merge_groups.append(available)
            allowed.update(available)
        allowed.update(e["id"] for e in corrections.get("facts", []))
        # Unrelated lines stay locked even though each block is visited once.
        prior["needs_rerender"] = True
        output, detail = v.call_block_render(
            state,
            state,
            projection,
            block,
            current,
            caller,
            examples,
            Path(run_dir) / "cleanup_blocks",
            allowed_change_ids=allowed,
            merge_groups=merge_groups,
        )
        projection["blocks"] = [
            output if int(b["block"]) == block else b for b in projection["blocks"]
        ]
        metrics.setdefault("blocks", {})[str(block)] = detail
        metrics.setdefault("allowed_changes", {})[str(block)] = sorted(allowed)
    projection["blocks"] = [b for b in projection["blocks"] if int(b["block"]) != 4] + [
        v.assemble_memories(state, current)
    ]
    projection["blocks"].sort(key=lambda b: int(b["block"]))
    from . import layer2_limits as limits

    metrics["display_policy"] = limits.apply_display_policy(state, current)
    metrics["length_limits"] = limits.enforce_limits(
        state, projection, current, caller, examples, run_dir
    )
    state["fading_cleanup_v1"] = dict(on=v.iso(current))
    v.save_json(Path(run_dir) / "cleanup_changes.json", metrics)
    v.save_json(Path(run_dir) / "before_blocks.json", old_projection)
    return state, projection, metrics


def fact_anchor_stage(fact, current):
    """The most recent due checkpoint; a delayed first run needs one judgment."""
    from . import layer2_v2 as v

    if fact.get("kind"):
        from .layer2_aging import PERIODS

        return PERIODS.get(fact["kind"], (0, 0))[0]
    age = (v.day(current) - v.day(fact["last_updated_on"])).days
    return max((n for n in (30, 90, 180) if age >= n), default=0)


def fact_retention_task(batch, current, history=None, *, read_diary=None, language="zh"):
    """Current facts plus archival evidence and deduplicated source-day diaries."""
    from . import layer2_v2 as v
    from .layer2_aging import last_model_judgment

    rows, diaries = [], {}
    for fact in batch:
        previous = last_model_judgment(fact)
        excerpts = [
            dict(
                source_date=entry["source_date"],
                evidence_type=entry["evidence_type"],
                evidence_excerpts=copy.deepcopy(entry.get("evidence_excerpts", [])),
            )
            for entry in fact.get("evidence_history", [])
            if entry.get("evidence_type") in ("diary", "v1", "mention")
            and entry.get("source_date")
        ]
        days = sorted(
            {
                entry["source_date"]
                for entry in excerpts
                if entry["evidence_type"] in ("diary", "v1")
            }
        )
        endpoints = sorted({days[0], days[-1]}) if days else []
        available = []
        for stamp in endpoints:
            if read_diary is None and history is None:
                continue
            stamp = v.iso(stamp)
            if stamp not in diaries:
                try:
                    if read_diary is None:
                        path = Path(history) / "diaries" / ("diary_" + stamp + ".txt")
                        diaries[stamp] = path.read_text(encoding="utf-8")
                    else:
                        diaries[stamp] = read_diary(stamp)
                except FileNotFoundError:
                    diaries[stamp] = None
            if diaries[stamp] is not None:
                available.append(stamp)
        rows.append(
            dict(
                fact_id=fact["fact_id"],
                statement=fact["statement"],
                last_updated_on=fact["last_updated_on"],
                kind=fact.get("kind", ""),
                last_mentioned=v.last_mentioned(fact),
                previous_judgment={
                    k: previous.get(k, "") for k in ("on", "decision", "kind", "reason")
                },
                today=v.iso(current),
                days_since_mention=(
                    v.day(current) - v.day(v.last_mentioned(fact))
                ).days,
                block_title=v.block_title(fact["block"], language),
                topic=fact["topic"],
                temporal_class=fact["temporal_class"],
                expected_end_on=fact.get("expected_end_on") or "",
                evidence_history=excerpts,
                diary_dates=available,
            )
        )
    shared = [
        dict(source_date=stamp, text=text)
        for stamp, text in sorted(diaries.items())
        if text is not None
    ]
    return (
        json.dumps(wire_values(rows, language), ensure_ascii=False)
        + localized_text(
            language, "\n【来源日记（同批去重）】\n",
            "\n【Source diaries (deduplicated per batch)】\n",
            "\n【出典の日記（バッチ内で重複除去）】\n",
        )
        + json.dumps(shared, ensure_ascii=False)
    )


def decide_fact_retention(state, current, caller, run_dir, *, history=None, read_diary=None):
    """Judge anchors independently of shortening; queue at most ten fades daily."""
    from . import layer2_v2 as v
    from .layer2_aging import (
        clear_review,
        fact_due,
        long_fact_ids,
        protected_from_aging,
    )

    long_ids = long_fact_ids(state)
    pending = []
    active = []
    mismatch_initial, mismatch_unaccepted = [], []
    audit = {}
    for fact in state.get("facts", []):
        if (
            fact["status"] != "current"
            or fact["block"] not in (1, 3, 5, 6)
            or (fact["block"] == 5 and state.get("memory_timeline_version"))
            or protected_from_aging(fact, long_ids)
        ):
            continue
        if fact.get("expected_end_on") and v.day(fact["expected_end_on"]) >= v.day(
            current
        ):
            continue
        record = fact.get("anchor_review", {})
        if record.get("last_updated_on") != fact["last_updated_on"]:
            if fact.get("kind"):
                clear_review(fact)
            else:
                fact.pop("anchor_review", None)
            record = fact.get("anchor_review", {})
        stage = fact_anchor_stage(fact, current)
        final = record.get("decision") == "fade" or (
            not fact.get("kind")
            and record.get("decision") == "keep"
            and record.get("kind") == "anchor"
        )
        if fact.get("kind"):
            due = fact_due(fact, current, long_ids)
        else:
            due = stage and stage > record.get("stage", 0)
        if not final and due:
            pending.append(fact)
        active.append(fact)
    pending.sort(key=lambda f: (f["last_updated_on"], f["fact_id"]))
    for offset in range(0, len(pending), 8):
        batch = pending[offset : offset + 8]
        task = fact_retention_task(
            batch, current, history, read_diary=read_diary,
            language=getattr(caller, "language", "zh"),
        )
        texts = {f["fact_id"]: f["topic"] + f["statement"] for f in batch}
        problems = []
        accepted = {}
        for attempt in range(2):
            rows, codes, batch_error = _retention_response(
                caller,
                "fact_retention",
                task + "\n" + json.dumps(problems),
                Path(run_dir) / "fact_retention" / str(offset) / str(attempt),
                texts,
                "fact_id",
            )
            for fid, row in rows.items():
                if not row["reason"].strip() or not (
                    (row["decision"] == "keep" and row["kind"] in ("anchor", "in_use"))
                    or (row["decision"] == "fade" and row["kind"] == "none")
                ):
                    codes[fid] = "fact_retention_invalid_decision"
            shape_error = bool(codes or batch_error)
            problems = (
                [
                    "每个输入编号恰好一次，理由不能为空；keep 的 kind 必须为 anchor 或 in_use，fade 必须为 none"
                ]
                if shape_error
                else []
            )
            for fid, row in rows.items():
                if fid in accepted or fid in codes:
                    continue
                other = (
                    v.reason_mismatch(
                        row["reason"],
                        texts[fid],
                        {key: text for key, text in texts.items() if key != fid},
                    )
                    if row["decision"] == "fade"
                    else None
                )
                if other:
                    codes[fid] = "retention_reason_mismatch"
                    (mismatch_initial if attempt == 0 else mismatch_unaccepted).append(
                        fid
                    )
                    if not shape_error:
                        problems.append(
                            f"{fid} 的淡出理由说的像是 {other} 那条：只说这一条自己为什么不再要紧"
                        )
                else:
                    accepted[fid] = row
            if not problems:
                break
        _note_retention_errors(
            audit, "fact_retention", texts, accepted, codes, batch_error
        )
        for fact in batch:
            row = accepted.get(fact["fact_id"])
            if row is None:
                continue
            old = fact.get("anchor_review", {})
            decision_history = copy.deepcopy(old.get("history", []))
            decision_history.append(
                dict(
                    stage=fact_anchor_stage(fact, current),
                    decision=row["decision"],
                    kind=row["kind"],
                    reason=row["reason"],
                    on=v.iso(current),
                )
            )
            fact["anchor_review"] = dict(
                last_updated_on=fact["last_updated_on"],
                stage=fact_anchor_stage(fact, current),
                decision=row["decision"],
                kind=row["kind"],
                reason=row["reason"],
                on=v.iso(current),
                history=decision_history,
            )
            if old.get("faded_on") and row["decision"] == "fade":
                fact["anchor_review"]["faded_on"] = old["faded_on"]
    count_today = sum(
        f.get("kind") != "底线"
        and f.get("anchor_review", {}).get("faded_on") == v.iso(current)
        for f in state["facts"]
    )
    fades = []
    for fact in sorted(active, key=lambda f: (f["last_updated_on"], f["fact_id"])):
        record = fact.get("anchor_review", {})
        if (
            record.get("decision") == "fade"
            and not record.get("faded_on")
            and count_today < 10
        ):
            record["faded_on"] = v.iso(current)
            count_today += 1
        if record.get("faded_on") == v.iso(current):
            fades.append(
                dict(
                    fact_id=fact["fact_id"],
                    reason=record["reason"],
                    date=record["faded_on"],
                )
            )
    audit.update(
        classified=len(pending),
        classified_by_kind=dict(
            __import__("collections").Counter(f.get("kind", "未分类") for f in pending)
        ),
        reason_mismatch_initial_ids=mismatch_initial,
        reason_mismatch_unaccepted_ids=mismatch_unaccepted,
        reason_mismatch_initial=len(mismatch_initial),
        reason_mismatch_unaccepted=len(mismatch_unaccepted),
        faded=fades,
        queued=[
            f["fact_id"]
            for f in active
            if f.get("anchor_review", {}).get("decision") == "fade"
            and not f["anchor_review"].get("faded_on")
        ],
    )
    v.save_json(Path(run_dir) / "fact-anchor-audit.json", audit)
    return audit
