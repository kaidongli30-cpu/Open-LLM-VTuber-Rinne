"""Read, verify and apply a local editorial table without logging its prose."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from . import layer2_v2 as v

FACT_ID = re.compile(r"(?:[a-z]+-\d{8}-\d{3}|manual-[a-f0-9]{16})(?![\w-])")
SHORT_IDS = re.compile(r"^(?:[ \u3000]*[、,，][ \u3000]*\d{3}(?!\d))+")
RETIRE_REASON = "细节，按原则收起"


class RewriteMismatch(v.runtime.Layer2RuntimeError):
    fatal_trial = True


@dataclass(frozen=True)
class RowEdit:
    fact_id: str
    action: str
    source: str
    statement: str


def identifiers(cell):
    result = []
    for match in FACT_ID.finditer(cell):
        ident = match[0]
        result.append(ident)
        if ident.startswith("manual-"):
            continue
        abbreviated = SHORT_IDS.match(cell[match.end() :])
        if abbreviated:
            prefix = ident[:-3]
            result.extend(
                prefix + suffix for suffix in re.findall(r"\d{3}", abbreviated[0])
            )
    return result


def parse_table(document, *, first_line=1):
    edits = []
    seen = set()
    for number, line in enumerate(document.splitlines(), first_line):
        line = line.strip()
        if not line.startswith("|") or not line.endswith("|"):
            continue
        cells = [cell.strip() for cell in line[1:-1].split("|")]
        if len(cells) not in (4, 5):
            if identifiers(line):
                raise RewriteMismatch(f"rewrite_table_column_count:{number}")
            continue
        targets, operation, text = cells[-3:]
        ids = identifiers(targets)
        if not ids:
            if identifiers(line):
                raise RewriteMismatch(f"rewrite_table_id_cell:{number}")
            continue
        if len(ids) != 1:
            raise RewriteMismatch(f"rewrite_table_multiple_ids:{number}")
        ident = ids[0]
        if "／" in text:
            raise RewriteMismatch(f"rewrite_table_slash:{number}")
        if ident in seen:
            raise RewriteMismatch(f"rewrite_table_duplicate_id:{number}")
        if operation.startswith("改写") and text and text != "—":
            action = "rewrite"
        elif operation.startswith("收起") and text in ("", "—", "-"):
            action = "retire"
        else:
            raise RewriteMismatch(f"rewrite_table_action:{number}")
        source = "用户口述" if "用户口述" in operation else "按原则"
        edits.append(
            RowEdit(ident, action, source, text if action == "rewrite" else "")
        )
        seen.add(ident)
    if not edits:
        raise RewriteMismatch("rewrite_table_no_edits")
    return edits


def fingerprint(statement):
    return hashlib.sha256(statement.encode("utf-8")).hexdigest()


def _statement_index(state):
    return {row["fact_id"]: row for row in state["facts"]}


def stamp_rewrite_date(fact, current):
    v.mark_promise_editorial(fact)
    current = v.iso(current)
    fact["row_rewrite_clock"] = {
        "prior": v.display_update_day(fact),
        "stamped_on": current,
    }
    fact["last_updated_on"] = current


def stamp_applied_rewrites(state, edits, current):
    """Date editorial changes already applied by an earlier migration."""
    facts = _statement_index(state)
    rewrites = [edit for edit in edits if edit.action == "rewrite"]
    mismatches = [
        edit.fact_id
        for edit in rewrites
        if facts.get(edit.fact_id, {}).get("statement") != edit.statement
    ]
    if mismatches:
        raise RewriteMismatch("rewrite_statement_mismatch:" + ",".join(mismatches))
    for edit in rewrites:
        stamp_rewrite_date(facts[edit.fact_id], current)


def dictated_slots(state, projection, edits, current):
    """Group current verbatim rows by their old block and row position."""
    from .layer2_limits import display_policy

    facts = _statement_index(state)
    blocks = v._projection_map(projection)
    positions = {}
    for block, entry in blocks.items():
        for index, row in enumerate(entry["lines"]):
            for ident in row["source_ids"]:
                positions.setdefault((block, ident), index)
    slots = {}
    for edit in edits:
        if edit.action != "rewrite" or edit.source != "用户口述":
            continue
        fact = facts[edit.fact_id]
        if (
            fact["statement"] != edit.statement
            or display_policy(fact, current)[0] == "hidden"
        ):
            continue
        reading = v.fallback_line_text(edit.statement)
        if len(reading) > v.BACKGROUND_LINE_MAX or v.has_unallowed_body_date(
            reading, [edit.statement]
        ):
            continue
        block = fact["block"]
        index = positions.get((block, edit.fact_id))
        if index is None:
            index = positions.get(
                (block, fact.get("split_from")),
                len(blocks.get(block, {}).get("lines", [])),
            )
        slots.setdefault(block, {}).setdefault(index, []).append(
            dict(text=reading, source_ids=[edit.fact_id])
        )
    return slots


def prepare_dictated_projection(projection, slots):
    """Insert verbatim rows and leave companion sources in the adjacent slot."""
    result = dict(projection)
    result["blocks"] = [dict(block) for block in projection["blocks"]]
    blocks = v._projection_map(result)
    verbatim, companions = set(), set()
    for block, edits in slots.items():
        if block not in blocks:
            entry = dict(block=block, lines=[])
            blocks[block] = entry
            result["blocks"].append(entry)
        entry = blocks[block]
        lines = entry["lines"]
        ids = {
            ident
            for rows in edits.values()
            for row in rows
            for ident in row["source_ids"]
        }
        verbatim.update(ids)
        arranged = []
        for index, row in enumerate(lines):
            exact = edits.get(index)
            remaining = [ident for ident in row["source_ids"] if ident not in ids]
            if exact:
                arranged.extend(exact)
                if remaining:
                    companions.update(remaining)
                    # The mixed row also contains the dictation. Only its other
                    # fact IDs are carried into the model's old-row context.
                    arranged.append(dict(text="", source_ids=remaining))
            elif remaining == row["source_ids"]:
                arranged.append(row)
            elif remaining:
                companions.update(remaining)
                arranged.append(dict(text="", source_ids=remaining))
        arranged.extend(edits.get(len(lines), ()))
        entry["lines"] = arranged
    return result, verbatim, companions


def apply_table(state, comparison, document, current, directory):
    edits = parse_table(document)
    reference = _statement_index(comparison)
    facts = _statement_index(state)
    audit_path = Path(directory) / "逐条改写-audit.json"
    failures = []
    for edit in edits:
        ident = edit.fact_id
        old = reference.get(ident)
        fact = facts.get(ident)
        if not old or not fact or fact["status"] != "current":
            failures.append(dict(fact_id=ident, code="missing_or_inactive"))
        elif old["statement"] != fact["statement"]:
            failures.append(dict(fact_id=ident, code="statement_mismatch"))
        elif edit.action == "retire" and fact.get("kind") == "底线":
            failures.append(dict(fact_id=ident, code="boundary_cannot_retire"))
    if failures:
        v.runtime._write_json_atomic(audit_path, dict(applied=[], failures=failures))
        raise RewriteMismatch(
            "rewrite_reference_mismatch:" + ",".join(row["fact_id"] for row in failures)
        )

    audit = []
    for edit in edits:
        ident = edit.fact_id
        fact = facts[ident]
        old = fact["statement"]
        if edit.action == "rewrite":
            v.ensure_promise_agreement_day(fact)
            fact["previous_statements"].append(
                dict(
                    statement=old,
                    until=v.iso(current),
                    reason="row_rewrite",
                )
            )
            fact["statement"] = edit.statement
            stamp_rewrite_date(fact, current)
        else:
            v._retire(fact, current, "row_rewrite", RETIRE_REASON)
        audit.append(
            dict(
                fact_id=ident,
                action=edit.action,
                source=edit.source,
                old_sha256=fingerprint(old),
                new_sha256=fingerprint(edit.statement)
                if edit.action == "rewrite"
                else None,
            )
        )
    v.runtime._write_json_atomic(audit_path, dict(applied=audit, failures=[]))
    return dict(applied=audit, failures=[])
