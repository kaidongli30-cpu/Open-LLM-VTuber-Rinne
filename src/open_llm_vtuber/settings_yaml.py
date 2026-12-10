"""Locate YAML nodes with ruamel; splice only authorized values in the source."""

from __future__ import annotations

import json

from ruamel.yaml import YAML
from ruamel.yaml.nodes import MappingNode, ScalarNode, SequenceNode

from .mcpp.server_names import SEARCH_SERVER_NAME, canonical_server_name


def parse(text):
    yaml = YAML(typ="rt")
    yaml.allow_duplicate_keys = False
    data = yaml.load(text)
    return data, yaml.compose(text)


def _child(node, key):
    if not isinstance(node, MappingNode) or node.anchor:
        raise ValueError("invalid_parent")
    pairs = [(k, v) for k, v in node.value if k.value == key]
    if len(pairs) > 1 or any(k.value == "<<" for k, _ in node.value):
        raise ValueError("ambiguous_mapping")
    return pairs[0][1] if pairs else None


def _scalar(value, style=None, *, flow=False):
    if isinstance(value, str) and style == "'":
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, str) and style is None and value and "\n" not in value:
        # Keep a plain scalar plain when YAML would still read it as this string.
        try:
            loaded = YAML(typ="safe").load("[" + value + "]" if flow else value)
            if (
                (loaded == [value] and type(loaded[0]) is str)
                if flow
                else (type(loaded) is str and loaded == value)
            ):
                return value
        except Exception:
            pass
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _search(text, node, enabled):
    """Preserve every unrelated sequence item, including its quoting/comments."""
    if not isinstance(node, SequenceNode) or node.anchor:
        raise ValueError("invalid_sequence")
    if any(not isinstance(n, ScalarNode) or n.anchor for n in node.value):
        raise ValueError("invalid_sequence")
    matches = [
        i for i, n in enumerate(node.value)
        if canonical_server_name(n.value) == SEARCH_SERVER_NAME
    ]
    if (
        not enabled
        and matches
        and len(matches) == len(node.value)
        and not node.flow_style
    ):
        start = text.rfind("\n", 0, node.start_mark.index) + 1
        end = text.find("\n", node.value[-1].end_mark.index)
        end = len(text) if end < 0 else end + 1
        comments = []
        for line in text[start:end].splitlines():
            if "#" in line:
                comments.append(" " * node.start_mark.column + line[line.index("#") :])
        # Indentless YAML sequences share their parent's key column. An empty
        # flow sequence needs a deeper indent to remain that key's value.
        replacement = (
            "\n".join(comments + [" " * (node.start_mark.column + 2) + "[]"]) + "\n"
        )
        return text[:start] + replacement + text[end:]
    if enabled:
        if matches:
            for i in reversed(matches):
                item = node.value[i]
                if item.value != SEARCH_SERVER_NAME:
                    text = (
                        text[:item.start_mark.index]
                        + _scalar(SEARCH_SERVER_NAME, item.style, flow=node.flow_style)
                        + text[item.end_mark.index:]
                    )
            return text
        if node.flow_style:
            pos = node.end_mark.index - 1
            prefix = ", " if node.value else ""
            return text[:pos] + prefix + _scalar(SEARCH_SERVER_NAME, '"') + text[pos:]
        last = node.value[-1]
        pos = text.find("\n", last.end_mark.index)
        pos = len(text) if pos < 0 else pos + 1
        indent = node.start_mark.column
        addition = " " * indent + '- ' + _scalar(SEARCH_SERVER_NAME, '"') + '\n'
        if pos and text[pos - 1] != "\n":
            addition = "\n" + addition
        return text[:pos] + addition + text[pos:]
    edits = []
    for i in matches:
        item = node.value[i]
        start, end = item.start_mark.index, item.end_mark.index
        if node.flow_style:
            # The comma belongs to the removed item, not its neighbor's text.
            if i + 1 < len(node.value):
                comma = text.index(",", end, node.value[i + 1].start_mark.index)
                end = comma + 1
            elif i:
                start = text.rfind(",", node.value[i - 1].end_mark.index, start)
        else:
            start = text.rfind("\n", 0, start) + 1
            line_end = text.find("\n", end)
            line_end = len(text) if line_end < 0 else line_end
            tail = text[end:line_end]
            if "#" in tail:
                edits.append(
                    (start, line_end, " " * node.start_mark.column + tail.lstrip())
                )
                continue
            end = min(len(text), line_end + 1)
        edits.append((start, end, ""))
    merged = []
    for start, end, replacement in edits:
        if merged and start <= merged[-1][1] and not replacement and not merged[-1][2]:
            previous = merged.pop()
            merged.append((previous[0], max(previous[1], end), ""))
        else:
            merged.append((start, end, replacement))
    for start, end, replacement in reversed(merged):
        text = text[:start] + replacement + text[end:]
    return text


def _last_descendant(node):
    while isinstance(node, (MappingNode, SequenceNode)) and node.value:
        last = node.value[-1]
        node = last[1] if isinstance(node, MappingNode) else last
    return node


def _block_insert_position(text, node, indent, *, after_content=False):
    """Where a new child line of a block mapping goes.

    By default this is the start of the line holding the mapping's end mark.
    With ``after_content``, blank lines and less-indented comments in front of
    that line (the next section's header) stay below the new lines, unless the
    mapping ends in a block scalar whose trailing lines may be its value.
    """
    pos = (
        node.end_mark.index
        if node.end_mark.index == len(text)
        else node.end_mark.index - node.end_mark.column
    )
    last = _last_descendant(node)
    if not after_content or (isinstance(last, ScalarNode) and last.style in ("|", ">")):
        return pos
    while pos > 0:
        end = pos - 1 if text[pos - 1] == "\n" else pos
        start = text.rfind("\n", 0, end) + 1
        line = text[start:end]
        stripped = line.lstrip(" ")
        outer_comment = stripped.startswith("#") and len(line) - len(stripped) < indent
        if stripped and not outer_comment:
            break
        pos = start
    return pos


def _add_branch(text, node, keys, value):
    """Add missing parent mappings and the leaf under existing mapping ``node``."""
    if node.flow_style:
        rendered = _scalar(value, flow=True)
        for key in reversed(keys[1:]):
            rendered = "{" + key + ": " + rendered + "}"
        pos = node.end_mark.index - 1
        addition = (", " if node.value else "") + keys[0] + ": " + rendered
        return text[:pos] + addition + text[pos:]
    indent = node.value[0][0].start_mark.column
    pos = _block_insert_position(text, node, indent, after_content=True)
    lines = [
        " " * (indent + 2 * depth) + key + ":" for depth, key in enumerate(keys[:-1])
    ]
    lines.append(
        " " * (indent + 2 * (len(keys) - 1)) + keys[-1] + ": " + _scalar(value)
    )
    addition = "\n".join(lines) + "\n"
    if pos and text[pos - 1] != "\n":
        addition = "\n" + addition
    return text[:pos] + addition + text[pos:]


def replace_value(text, path, value, *, search=False, create_parents=False):
    """Reject missing/aliased parents; add a missing leaf to that parent only.

    With ``create_parents``, missing parents are added as block mappings (or
    nested flow mappings inside a flow parent) under the deepest existing one.
    Existing parents must still be plain, unaliased mappings.
    """
    _, node = parse(text)
    for depth, key in enumerate(path[:-1]):
        child = _child(node, key)
        if child is None and create_parents:
            return _add_branch(text, node, path[depth:], value)
        node = child
    leaf = _child(node, path[-1])
    if leaf is not None:
        if leaf.anchor:
            raise ValueError("aliased_value")
        if search:
            return _search(text, leaf, value)
        if not isinstance(leaf, ScalarNode):
            raise ValueError("invalid_scalar")
        style = leaf.style
        if leaf.tag == "tag:yaml.org,2002:null" and leaf.value == "":
            # ruamel may place the zero-width null at the *next sibling*, or
            # before an inline comment. Locate the colon from its key instead.
            key = next(k for k, v in node.value if v is leaf)
            pos = text.index(":", key.end_mark.index) + 1
            return (
                text[:pos]
                + " "
                + _scalar(value, style, flow=node.flow_style)
                + text[pos:]
            )
        return (
            text[: leaf.start_mark.index]
            + _scalar(value, style, flow=node.flow_style)
            + text[leaf.end_mark.index :]
        )
    rendered = _scalar(
        [SEARCH_SERVER_NAME] if search and value else [] if search else value,
        flow=node.flow_style,
    )
    if node.flow_style:
        pos = node.end_mark.index - 1
        addition = (", " if node.value else "") + path[-1] + ": " + rendered
    else:
        indent = node.value[0][0].start_mark.column
        pos = _block_insert_position(text, node, indent, after_content=create_parents)
        addition = " " * indent + path[-1] + ": " + rendered + "\n"
        if pos and text[pos - 1] != "\n":
            addition = "\n" + addition
    return text[:pos] + addition + text[pos:]
