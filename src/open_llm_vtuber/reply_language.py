"""The language Rinne writes her replies in (chat text and subtitles).

Her voice stays Japanese whatever is picked: Chinese and English replies go through the translator before TTS,
Japanese replies go to TTS as they are. "zh" is the default and leaves every prompt and the translation exactly as
they were.

The persona and the other prompts are still written in Chinese. For English or Japanese replies only the one rule
that fixes the reply language is swapped; full English and Japanese prompts can be added later without changing
callers.
"""

from __future__ import annotations

import re
from typing import Literal

from loguru import logger

ReplyLanguage = Literal["zh", "en", "ja"]
REPLY_LANGUAGES: tuple[ReplyLanguage, ...] = ("zh", "en", "ja")
DEFAULT_REPLY_LANGUAGE: ReplyLanguage = "zh"

# The persona's own rule, e.g. "【回复必须使用简体中文】，即使我用日语与你说话，你也必须用中文回复我。"
_ZH_REPLY_RULE = re.compile(r"^([ \t]*)【回复必须使用简体中文】[^\n]*$", re.MULTILINE)

_REPLY_RULES: dict[str, str] = {
    "en": (
        "【回复必须使用英语】无论我用中文、日语还是英语与你说话，你都必须用自然的英语回复我。（）里的动作描写也用英语写。"
        "人设、背景和回忆里的「用户」「the user」「ユーザー」都指我，直接跟我说话时用 you 或人设另定的昵称，别用这些标签叫我。"
    ),
    "ja": (
        "【回复必须使用日语】无论我用中文、英语还是日语与你说话，你都必须用自然的日语回复我。（）里的动作描写也用日语写。"
        "人设、背景和回忆里的「用户」「the user」「ユーザー」都指我，直接跟我说话时用「あなた」、自然省略称呼或沿用人设另定的昵称，别用这些标签叫我。"
    ),
}

# How the Chinese prompts name each language ("请用{name}写出…").
REPLY_LANGUAGE_NAMES_ZH: dict[str, str] = {"zh": "简体中文", "en": "英语", "ja": "日语"}

# Used for English replies when no translation prompt is configured; the default prompt is Chinese to Japanese.
EN_TO_JA_SYSTEM_PROMPT = (
    "你是英译日专用翻译引擎。把输入完整翻译成自然、口语化且符合女性语气的日语。"
    "只输出本条输入对应的日语译文，不解释，不复述原文，不添加输入中不存在的信息。"
    "忠实保持原句的信息、指代和语气，不增强、不削弱。"
)

_WRITTEN_RULE = (
    "【书写语言】新写的正文、标题、摘要、事件和记忆条目用自然的{name}。"
    "原样复制的引用、原文证据、已有条目和专名保持原文。"
    "JSON 键、固定选项值、编号、标记、日期格式和结构标签照旧。"
    "事件卡保留「记忆类型：事件」「记忆类型：瞬间」「事件名称：」「时间：」"
    "「景：」「来源：」等固定标签，日期仍用 YYYY年M月D日。"
    "周记和月记标题保留【主题名｜关键日期：M月D日】的外壳，"
    "无内容时逐字使用原定的「本周没有形成…」或「本月没有形成…」整句。"
    "个人背景的日期标签仍用 M月D日；正文如需保留生日的具体日期，生日后紧接 M月D日。"
)

_LENGTH_WITH_UNIT = re.compile(r"(\d+)(个?)(?:中文字符|字符|汉字|字)")

MEMORY_USER_NAMES = {"zh": "用户", "en": "The user", "ja": "ユーザー"}
_MEMORY_NAME_RULES = {
    "en": "新写的记忆正文中，用户统一写 the user（句首 The user），凛祢统一写 Rinne。",
    "ja": "新写的记忆正文中，用户统一写「ユーザー」，凛祢统一写「凜祢」。",
}


def memory_name_rule(language: str) -> str:
    if language == "zh":
        return ""
    return (
        "\n【正文称呼】" + _MEMORY_NAME_RULES[language]
        + "旧示例和修正意见里的称呼也按这条写。原样照抄的引用和原文证据不改，日期标签仍用 M月D日。\n"
    )


def prose_character_limit(limit: int, language: object) -> int:
    # Spaces and longer words need more room in English. Japanese uses the
    # existing character allowance for its compact mixed-script writing.
    return limit * 3 if normalize_reply_language(language) == "en" else limit

_current: ReplyLanguage = DEFAULT_REPLY_LANGUAGE


def normalize_reply_language(value: object) -> ReplyLanguage:
    """'ja', 'JA', 'ja-JP' → 'ja'; anything unknown → 'zh', so an odd value never changes behaviour."""
    if isinstance(value, str):
        primary = re.split(r"[-_]", value.strip().lower(), maxsplit=1)[0]
        if primary in REPLY_LANGUAGES:
            return primary  # type: ignore[return-value]
    return DEFAULT_REPLY_LANGUAGE


def configured_reply_language(value: object) -> ReplyLanguage:
    language = normalize_reply_language(value)
    if language == "zh" and (
        not isinstance(value, str) or not re.fullmatch(r"zh(?:[-_].*)?", value.strip(), re.I)
    ):
        logger.warning("Unrecognized character_config.reply_language; using zh")
    return language


def apply_reply_language(prompt: str, language: object) -> str:
    """Swap the persona's reply-language rule; append one when the persona has none."""
    language = normalize_reply_language(language)
    if language == "zh":
        return prompt
    rule = _REPLY_RULES[language]
    if _ZH_REPLY_RULE.search(prompt):
        return _ZH_REPLY_RULE.sub(lambda match: match.group(1) + rule, prompt, count=1)
    return f"{prompt.rstrip()}\n\n{rule}\n"


def translation_needed(language: object) -> bool:
    """Japanese replies already suit the Japanese voice, so the translator is skipped for them."""
    return normalize_reply_language(language) != "ja"


def set_current_reply_language(language: object) -> None:
    """Kept for prompts built outside the service context (proactive remarks)."""
    global _current
    _current = normalize_reply_language(language)


def current_reply_language() -> ReplyLanguage:
    return _current


def reply_language_from_conf(conf_path: object = None) -> ReplyLanguage:
    """Read character_config.reply_language for memory jobs that run apart from the server.

    Anything missing or unreadable means 'zh', so a broken file never changes how memory is written.
    """
    try:
        from pathlib import Path

        import yaml

        if conf_path is None:
            from .data_paths import config_path

            conf_path = config_path()
            if not Path(conf_path).exists():
                conf_path = Path(__file__).resolve().parents[2] / "conf.yaml"
        data = yaml.safe_load(Path(str(conf_path)).read_text(encoding="utf-8-sig"))
        character = data.get("character_config") if isinstance(data, dict) else None
        if isinstance(character, dict) and "reply_language" in character:
            return configured_reply_language(character["reply_language"])
    except Exception:
        pass
    return DEFAULT_REPLY_LANGUAGE


def localize_written_prompt(
    text: str, language: object, *, add_rule: bool = True, scale_prose: bool = False
) -> str:
    """Point a Chinese memory-writing prompt at the chosen language; 'zh' returns it unchanged."""
    language = normalize_reply_language(language)
    if language == "zh":
        return text
    name = REPLY_LANGUAGE_NAMES_ZH[language]
    localized = (
        text.replace("用简体中文书写，不要用日语", f"用{name}书写")
        .replace("具体中文名称", f"具体{name}名称")
        .replace("简体中文", name)
    )
    if scale_prose:
        localized = _LENGTH_WITH_UNIT.sub(
            lambda match: f"{prose_character_limit(int(match[1]), language)}{match[2]}字符",
            localized,
        )
    else:
        localized = localized.replace("中文字符", "字符").replace("汉字", "字符")
    if not add_rule:
        return localized
    return f"{localized.rstrip()}\n\n{_WRITTEN_RULE.format(name=name)}\n"


def localize_messages(messages: list, language: object) -> list:
    """Localize the system message of a chat request for memory writing; 'zh' returns it unchanged."""
    language = normalize_reply_language(language)
    if language == "zh":
        return messages
    localized = []
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "system":
            message = {
                **message,
                "content": localize_written_prompt(
                    str(message.get("content", "")), language
                ),
            }
        localized.append(message)
    return localized
