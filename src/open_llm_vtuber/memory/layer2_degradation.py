"""Keep validated siblings when a model response contains a malformed row."""

from collections import defaultdict
import re


def is_response_format_failure(exc):
    if getattr(exc, "fatal_trial", False):
        return False
    cause = getattr(exc, "memory_model_error", None) or exc
    return type(cause).__name__ == "Layer2RuntimeError" and str(cause).startswith(
        ("v2_schema_invalid:", "v2_format_repair_changed_content:")
    )


def format_code(exc):
    cause = getattr(exc, "memory_model_error", None) or exc
    return str(cause).split(":", 1)[0]


def recover_packet(
    caller,
    kind,
    system,
    task,
    directory,
    *,
    list_keys,
    definition=None,
    inspect_result=True,
):
    from . import layer2_v2 as v

    options = {} if definition is None else {"definition": definition}
    definition = v.schema(kind, language=getattr(caller, "language", "zh")) if definition is None else definition
    try:
        packet = caller.call(kind, system, task, directory, **options)
    except v.runtime.Layer2RuntimeError as exc:
        if not is_response_format_failure(exc):
            raise
        recovered = _split_bad_rows(
            getattr(exc, "recoverable_format_anchor", None), definition, list_keys, v
        )
        if recovered is None:
            raise
        return recovered
    if inspect_result:
        recovered = _split_bad_rows(packet, definition, list_keys, v)
        if recovered is not None:
            return recovered
    return packet, []


def _split_bad_rows(packet, definition, list_keys, v):
    if not isinstance(packet, dict):
        return None
    if any(not isinstance(packet.get(key), list) for key in list_keys):
        return None
    rejected = {}
    for issue in v._format_issues(definition, packet):
        path = list(issue.absolute_path)
        if len(path) < 2 or path[0] not in list_keys or type(path[1]) is not int:
            return None
        rejected.setdefault((path[0], path[1]), f"v2_schema_invalid:{issue.validator}")
    if not rejected:
        return None
    filtered = {
        **packet,
        **{
            key: [row for i, row in enumerate(packet[key]) if (key, i) not in rejected]
            for key in list_keys
        },
    }
    if v._format_issues(definition, filtered):
        return None
    return filtered, [
        (key, index, packet[key][index], code)
        for (key, index), code in rejected.items()
    ]


def recover_rows(caller, kind, system, task, directory, *, list_key, definition=None):
    packet, rejected = recover_packet(
        caller,
        kind,
        system,
        task,
        directory,
        list_keys=(list_key,),
        definition=definition,
    )
    return packet, [(row, code) for _, _, row, code in rejected]


def decision_format_errors(rejected, expected, id_key):
    return {
        row[id_key]: code
        for row, code in rejected
        if isinstance(row, dict)
        and isinstance(row.get(id_key), str)
        and row[id_key] in expected
    }


def note(audit, step, ids, code, *, scope="item"):
    # Only validated identifiers and short error codes go back to the server.
    if not re.fullmatch(r"[A-Za-z0-9_:-]{1,100}", code):
        code = "unclassified_response_error"
    ids = sorted(
        {
            str(item)
            for item in ids
            if re.fullmatch(r"[A-Za-z0-9_:\[\]-]{1,100}", str(item))
        }
    )
    records = audit.setdefault("degraded", [])
    record = dict(step=step, ids=ids, code=code, scope=scope)
    if record not in records:
        records.append(record)


def note_errors(audit, step, errors):
    by_code = defaultdict(list)
    for item, code in errors.items():
        by_code[code].append(item)
    for code, ids in by_code.items():
        note(audit, step, ids, code)


def defer(item, key):
    item[key] = item.get(key, 0) + 1


WARNING_CODES = {
    "ledger_update": "layer2_ledger_item_kept",
    "fact_change_review": "layer2_fact_change_review_kept",
    "event_sort": "layer2_event_sort_kept",
    "plan_retention": "layer2_plan_retention_kept",
    "fact_retention": "layer2_fact_retention_deferred",
    "retention": "layer2_memory_judgment_deferred",
    "memory_weight": "layer2_memory_judgment_deferred",
    "timeline_review": "layer2_memory_judgment_deferred",
    "door_diary_review": "layer2_memory_judgment_deferred",
    "consolidation": "layer2_consolidation_group_kept",
    "consolidation_review": "layer2_consolidation_group_kept",
    "consolidation_diary_review": "layer2_consolidation_group_kept",
}


def warning_summary(items):
    if not isinstance(items, list):
        return ""
    parts = []
    for entry in items:
        if not isinstance(entry, dict) or not isinstance(entry.get("step"), str):
            continue
        step, ids, code = entry["step"], entry.get("ids"), entry.get("code")
        if step in WARNING_CODES and isinstance(ids, list) and isinstance(code, str):
            verified = {}
            note(verified, step, ids, code)
            item = verified["degraded"][0]
            parts.append(
                f"{WARNING_CODES[step]} {step} {','.join(item['ids'])} {item['code']}"
            )
    return " | ".join(parts)


def entries(metrics):
    collected = []

    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "degraded":
                    collected.extend(child)
                else:
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(metrics)
    return collected
