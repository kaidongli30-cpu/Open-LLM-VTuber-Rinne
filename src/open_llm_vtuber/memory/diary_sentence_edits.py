"""Apply MON-240 exact, once-only sentence replacements to a diary."""

import json
import re

from .memory_wire import diary_fields

FENCE = re.compile(r"\A```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*\Z", re.I | re.S)
KEYS = ("原句", "改成", "错在哪", "依据")
MESSAGE_ID = re.compile(r"M[0-9]{3,}\Z")
# The checker often copies a sentence with the other kind of quotation marks.
# One character maps to one character, so positions in the diary stay valid.
QUOTES = str.maketrans("“”「」‘’", "\"\"\"\"''")


def parse_edits(body, language='zh'):
    if not isinstance(body, str):
        raise ValueError("Missing text response")
    cleaned = body.strip()
    wrapper = FENCE.fullmatch(cleaned)
    if wrapper:
        cleaned = wrapper[1]
    obj = diary_fields(json.loads(cleaned), language, decode=True)
    if not isinstance(obj, dict) or not isinstance(obj.get("问题"), list):
        raise ValueError("Missing problem array")
    return obj["问题"]


def occurrences(text, phrase):
    matches = []
    start = text.find(phrase)
    while start != -1:
        matches.append([start, start + len(phrase)])
        start = text.find(phrase, start + 1)
    return matches


def apply_edits(original, edits):
    rows = []
    for number, change in enumerate(edits, 1):
        row = {"序号": number, "原范围": None, "新范围": None}
        rows.append(row)
        if not isinstance(change, dict):
            row.update(状态="清单项无效", 返回原项=change)
            continue
        row.update({key: change.get(key) for key in KEYS})
        if (
            not isinstance(row["原句"], str)
            or not row["原句"]
            or not isinstance(row["改成"], str)
            or not isinstance(row["错在哪"], str)
            or not isinstance(row["依据"], list)
            or any(
                not isinstance(ref, str) or not MESSAGE_ID.fullmatch(ref)
                for ref in row["依据"]
            )
        ):
            row["状态"] = "清单项无效"
            continue
        hits = occurrences(original, row["原句"]) or occurrences(
            original.translate(QUOTES), row["原句"].translate(QUOTES)
        )
        row["匹配位置"] = hits
        if not hits:
            row["状态"] = "找不到"
        elif len(hits) > 1:
            row["状态"] = "出现多次"
        else:
            row["原范围"] = hits[0]
            row["状态"] = "原句和改成相同" if row["原句"] == row["改成"] else "待套用"

    candidates = sorted(
        (row for row in rows if row["状态"] == "待套用"),
        key=lambda row: row["原范围"],
    )
    for i, row in enumerate(candidates):
        start, end = row["原范围"]
        for other in candidates[i + 1 :]:
            if other["原范围"][0] >= end:
                break
            row["状态"] = other["状态"] = "与另一改动重叠"

    parts = []
    last = delta = 0
    for row in candidates:
        if row["状态"] != "待套用":
            continue
        start, end = row["原范围"]
        replacement = row["改成"]
        parts.extend((original[last:start], replacement))
        row["新范围"] = [start + delta, start + delta + len(replacement)]
        row["状态"] = "已替换" if replacement else "已删除"
        delta += len(replacement) - (end - start)
        last = end
    parts.append(original[last:])
    return "".join(parts), rows
