"""Pure three-step diary transformations, ported from the MON-229/233/240 replays."""

import json
from pathlib import Path
import re

MODEL = "deepseek-v4-flash"
MAX_TOKENS = 98304
READ, WRITE, CHECK = "read", "write", "check"
PROMPTS = {
    READ: "read_day_v5.txt",
    WRITE: "write_diary_v3.txt",
    CHECK: "check_diary_v1.txt",
}

READ_END = "\n\n请照要求读懂这一天，只输出 JSON。"
WRITE_END = "\n\n请根据以上材料，以园神凛祢的口吻直接写今天的日记正文。"
CHECK_END = "\n\n请照要求逐句核对上面这篇日记，只输出 JSON。"
REMOVED = {"起因", "结果", "凛祢的心情"}


def _load_names():
    try:
        private = Path(__file__).with_name("diary_three_step_private.json")
        return json.loads(private.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {
            "user_label": "用户",
            "user_name": "用户",
            "aliases": [],
            "user_in_record": "用户",
            "vocatives": [],
            "record_heading": (
                "【逐句记录（先读过这一天的人按消息顺序记下的；只用来核对谁对谁做了什么，不是写作范例。"
                "叙述已经换成凛祢自己的口吻：“我”是凛祢，对方仍写作“用户”；“原话”栏是聊天原文，没有换）】"
            ),
            "prompt_dir": "diary_three_step_prompts/neutral",
        }


_NAMES = _load_names()
USER_NAME = _NAMES["user_name"]
USER_IN_RECORD = _NAMES["user_in_record"]
USER_NAMES = (USER_NAME, *_NAMES["aliases"])
USER_NAME_PATTERN = "|".join(map(re.escape, USER_NAMES))
PROMPT_DIR = Path(__file__).parent / _NAMES["prompt_dir"]

QUOTE_PAIRS = {"「": "」", "“": "”", "『": "』"}
SPEAKERS = {_NAMES["user_label"]: (USER_NAME, "凛祢"), "凛祢": ("凛祢", USER_NAME)}
MESSAGE_SPLIT = re.compile(r"(?m)^(?=\[M\d{3,}\] )")
MESSAGE_HEAD = re.compile(
    r"\[M\d{3,}\] (" + "|".join(map(re.escape, SPEAKERS)) + r")：(【[^】]*】)?"
)

VERBATIM = {"原话", "原话片段", "原话里的写法", "消息", "消息范围", "时间", "type"}
WHO = {"凛祢": "我", USER_NAME: USER_IN_RECORD}
RINNE, USER, VOCATIVE = "\x01", "\x02", "\x03"
QUOTES = re.compile(r"“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’")
VOCATIVES = tuple(map(re.compile, _NAMES["vocatives"]))
APPOS_R = re.compile(r"你\s?凛祢")
APPOS_U = re.compile(r"你\s?" + re.escape(USER_NAME) + r"\s?")
NAME = re.compile("|".join((USER_NAME_PATTERN, "凛祢", RINNE, USER)))
USER_SPAN = re.compile(r" ?(" + USER_NAME_PATTERN + r") ?")
SPEECH = re.compile(r"说|问|答|喊|道")
CLAUSE_END = "；;。"
SUBJECT_BEFORE = "，,；;。）)"


def _tag_message(text, me, you):
    quotes = []
    parts = []
    for index, char in enumerate(text):
        parts.append(char)
        if char in QUOTE_PAIRS:
            quotes.append(QUOTE_PAIRS[char])
        elif quotes and quotes[-1] == char:
            quotes.pop()
        elif not quotes and char in "我你" and text[index + 1 : index + 2] != "们":
            parts.append("〈" + (me if char == "我" else you) + "〉")
    return "".join(parts)


def build_read_user(day, source_context):
    """Keep references untouched, then tag the actual target-day messages."""
    material = f"以下是 {day} 这一天的全部材料：\n\n{source_context}{READ_END}"
    # As in the research material builder, tag only the section after the day heading.
    heading = (
        f"【目标记忆日：{day}的原始聊天（按消息时间筛选；这是今天日记的主要依据）】\n"
    )
    prefix, boundary, chat = material.partition(heading)
    if not boundary:
        return material
    parts = []
    for piece in MESSAGE_SPLIT.split(chat):
        header = MESSAGE_HEAD.match(piece)
        if header:
            parts.append(
                piece[: header.end()]
                + _tag_message(
                    piece[header.end() :],
                    *SPEAKERS[header[1]],
                )
            )
        else:
            parts.append(piece)
    return prefix + boundary + "".join(parts)


def _reported_speaker(text, pos):
    start = max(text.rfind(char, 0, pos) for char in CLAUSE_END) + 1
    clause = text[start:pos]
    verbs = list(SPEECH.finditer(clause))
    if not verbs:
        return None
    head = clause[: verbs[-1].start()]
    names = []
    for match in NAME.finditer(head):
        before = head[: match.start()].rstrip(" ")
        if not before or before[-1] in SUBJECT_BEFORE:
            names.append(match[0])
    if not names:
        return None
    return USER if names[-1] in (*USER_NAMES, USER) else RINNE


def _first_person_plain(text):
    for pattern in VOCATIVES:
        text = pattern.sub(lambda match: "".join(match.groups()) + VOCATIVE, text)
    text = APPOS_R.sub(RINNE, text)
    text = APPOS_U.sub(USER, text)
    parts = []
    for index, char in enumerate(text):
        if (
            char in "我你"
            and text[index + 1 : index + 2] != "们"
            and not (char == "我" and index and text[index - 1] == "自")
        ):
            speaker = _reported_speaker(text, index)
            if speaker == USER:
                char = USER if char == "我" else RINNE
            elif speaker == RINNE and char == "你":
                char = USER
        parts.append(char)
    return USER_SPAN.sub(USER, "".join(parts)).replace("凛祢", RINNE)


def _first_person_text(value):
    parts, last = [], 0
    for match in QUOTES.finditer(value):
        parts.append(_first_person_plain(value[last : match.start()]))
        parts.append(match[0])
        last = match.end()
    parts.append(_first_person_plain(value[last:]))
    return (
        "".join(parts)
        .replace(RINNE, "我")
        .replace(USER, USER_IN_RECORD)
        .replace(VOCATIVE, USER_NAME)
    )


def _first_person(value, verbatim=False):
    if isinstance(value, dict):
        return {
            key: WHO[item]
            if key == "谁"
            else _first_person(item, verbatim or key in VERBATIM)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_first_person(item, verbatim) for item in value]
    if isinstance(value, str) and not verbatim:
        return _first_person_text(value)
    return value


def build_record(story):
    if not isinstance(story, dict) or "这一天" not in story:
        raise ValueError("missing diary story overview")
    events = story.get("事件")
    if not isinstance(events, list) or any(
        not isinstance(event, dict) or not REMOVED <= event.keys() for event in events
    ):
        raise ValueError("invalid diary story events")
    record = {key: value for key, value in story.items() if key != "这一天"}
    record["事件"] = [
        {key: value for key, value in event.items() if key not in REMOVED}
        for event in events
    ]
    return _first_person(record)


def record_json(record):
    return json.dumps(record, ensure_ascii=False, indent=1)


def build_write_user(day, read_user, record):
    prefix = f"以下是 {day} 这一天的全部材料：\n\n"
    if not read_user.startswith(prefix) or not read_user.endswith(READ_END):
        raise ValueError("unexpected diary material envelope")
    return (
        f"以下是{day}这一天生成日记所需的全部材料：\n\n"
        + read_user.removesuffix(READ_END)
        + "\n\n"
        + _NAMES["record_heading"]
        + "\n"
        + record_json(record)
        + WRITE_END
    )


def build_check_user(day, write_user, draft):
    return write_user + f"\n\n【要检查的日记：{day}】\n" + draft + CHECK_END


def request_body(stage, user, language="zh"):
    prompt = (PROMPT_DIR / PROMPTS[stage]).read_bytes()
    if stage != READ and language != "zh":
        from ..reply_language import localize_written_prompt

        # Reading the day stays in Chinese; the diary and its check follow the reply language.
        prompt = localize_written_prompt(
            prompt.decode("utf-8"), language, scale_prose=True
        ).encode("utf-8")
    payload = {"model": MODEL}
    if stage == READ:
        payload["temperature"] = 0.1
    payload["max_tokens"] = MAX_TOKENS
    if stage == READ:
        payload["response_format"] = {"type": "json_object"}
    payload["thinking"] = {"type": "enabled"}
    payload["messages"] = [
        {"role": "system", "content": prompt.decode("utf-8")},
        {"role": "user", "content": user},
    ]
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
