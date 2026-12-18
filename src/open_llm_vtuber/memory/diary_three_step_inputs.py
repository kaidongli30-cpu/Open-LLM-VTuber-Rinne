"""Pure three-step diary transformations, ported from the MON-229/233/240 replays."""

import json
from pathlib import Path
import re

from src.open_llm_vtuber.prompt_locale import localized_prompt_path, localized_text
from src.open_llm_vtuber.reply_language import normalize_reply_language
from src.open_llm_vtuber.memory.diary_locale import diary_chat_heading, diary_display_day

from src.open_llm_vtuber.memory.memory_wire import diary_fields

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
NEUTRAL_DIARY_PROMPTS = Path(__file__).parent / "diary_three_step_prompts" / "neutral"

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


_LOCAL_MESSAGE_HEAD = re.compile(
    r"\[M\d{3,}\] (The user|Rinne|ユーザー|凜祢)(?:: |：)(?:【[^】]*】|\[[^\]\n]*\])?[ \t]*"
)
_LOCAL_PRONOUNS = {
    "en": re.compile(
        r'「[^」]*」|“[^”]*”|『[^』]*』|‘[^’]*’|"[^"\n]*"|'
        r"\b(?:I|me|my|mine|you|your|yours)\b(?![ \t]+(?:all|both)\b)", re.I
    ),
    "ja": re.compile(r"「[^」]*」|“[^”]*”|『[^』]*』|私(?!たち|達)|あなた(?!たち|達)"),
}


def _tag_localized_message(text, speaker, language):
    if language == "en":
        user, rinne = "the user", "Rinne"
        first_person = {"i", "me", "my", "mine"}
    else:
        user, rinne = "ユーザー", "凜祢"
        first_person = {"私"}
    me, you = (rinne, user) if speaker == rinne else (user, rinne)

    def annotate(match):
        word = match[0]
        if word[0] in '「“『‘"':
            return word
        return f"{word}〈{me if word.lower() in first_person else you}〉"

    return _LOCAL_PRONOUNS[language].sub(annotate, text)


def _read_envelope(day, language):
    label = diary_display_day(day, language)
    return (
        localized_text(
            language,
            f"以下是 {label} 这一天的全部材料：\n\n",
            f"Here is all the material for {label}:\n\n",
            f"以下は{label}の全資料です。\n\n",
        ),
        localized_text(
            language, READ_END,
            "\n\nRead and understand the day as instructed. Output only JSON.",
            "\n\n指示に従って一日を読み解き、JSONだけを出力してください。",
        ),
    )


def build_read_user(day, source_context, language="zh"):
    """Keep references untouched, then tag the actual target-day messages."""
    language = normalize_reply_language(language)
    start, end = _read_envelope(day, language)
    material = start + source_context
    # As in the research material builder, tag only the section after the day heading.
    heading = diary_chat_heading(day, language)
    prefix, boundary, chat = material.partition(heading)
    if not boundary:
        return material + end
    header_pattern = MESSAGE_HEAD if language == "zh" else _LOCAL_MESSAGE_HEAD
    parts = []
    for piece in MESSAGE_SPLIT.split(chat):
        header = header_pattern.match(piece)
        if header:
            message = piece[header.end():]
            tagged = (
                _tag_message(message, *SPEAKERS[header[1]])
                if language == "zh"
                else _tag_localized_message(message, header[1], language)
            )
            parts.append(piece[:header.end()] + tagged)
        else:
            parts.append(piece)
    return prefix + boundary + "".join(parts) + end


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


def _localized_record_speakers(value, speakers):
    """Keep localized narration and evidence verbatim; project the structural speaker."""
    if isinstance(value, dict):
        return {
            key: speakers[item] if key == "谁" else _localized_record_speakers(item, speakers)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_localized_record_speakers(item, speakers) for item in value]
    return value


def build_record(story, language="zh"):
    story = diary_fields(story, language, decode=True)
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
    if normalize_reply_language(language) == "zh":
        return _first_person(record)
    user = localized_text(language, "用户", "the user", "ユーザー")
    rinne = localized_text(language, "我", "I", "私")
    speakers = {
        "用户": user, "ユーザー": user, "The user": user, "the user": user, USER_NAME: user,
        "凛祢": rinne, "凜祢": rinne, "Rinne": rinne,
    }
    return _localized_record_speakers(record, speakers)


def record_json(record):
    return json.dumps(record, ensure_ascii=False, indent=1)


def build_write_user(day, read_user, record, language="zh"):
    prefix, read_end = _read_envelope(day, language)
    if not read_user.startswith(prefix) or not read_user.endswith(read_end):
        raise ValueError("unexpected diary material envelope")
    label = diary_display_day(day, language)
    return (
        localized_text(
            language,
            f"以下是{label}这一天生成日记所需的全部材料：\n\n",
            f"Here is all the material for writing the diary for {label}:\n\n",
            f"以下は{label}の日記を書くための全資料です。\n\n",
        )
        + read_user.removesuffix(read_end)
        + "\n\n"
        + localized_text(
            language,
            _NAMES["record_heading"],
            "[Sentence-by-sentence record, taken in message order by someone who read the day. "
            "Use it to check who did what to whom. Read it from Rinne's perspective. "
            'Rinne is “I” and the other person is “the user”. The exact_quote and exact_excerpt fields contain exact chat quotations.]',
            "【一文ずつの記録。一日を読んだ人がメッセージ順に記したもので、誰が誰に何をしたかの確認用です。"
            "凜祢の目線で読み、凜祢は「私」、相手は「ユーザー」です。「発言の原文」と「原文の抜粋」は会話原文です。】",
        )
        + "\n"
        + record_json(diary_fields(record, language))
        + localized_text(
            language, WRITE_END,
            "\n\nUse the material above to write today's diary directly in Sonogami Rinne's voice.",
            "\n\n以上の資料をもとに、園神凜祢の声で今日の日記本文をそのまま書いてください。",
        )
    )


def build_check_user(day, write_user, draft, language="zh"):
    label = diary_display_day(day, language)
    heading = localized_text(
        language, f"【要检查的日记：{label}】",
        f"[Diary to check: {label}]", f"【確認する日記：{label}】",
    )
    end = localized_text(
        language, CHECK_END,
        "\n\nCheck the diary above sentence by sentence as instructed. Output only JSON.",
        "\n\n指示に従って上の日記を一文ずつ確認し、JSONだけを出力してください。",
    )
    return f"{write_user}\n\n{heading}\n{draft}{end}"


def request_body(stage, user, language="zh"):
    language = normalize_reply_language(language)
    directory = PROMPT_DIR if language == "zh" else NEUTRAL_DIARY_PROMPTS
    prompt = localized_prompt_path(directory / PROMPTS[stage], language).read_bytes()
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
