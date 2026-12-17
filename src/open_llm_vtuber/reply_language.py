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

ReplyLanguage = Literal["zh", "en", "ja"]
REPLY_LANGUAGES: tuple[ReplyLanguage, ...] = ("zh", "en", "ja")
DEFAULT_REPLY_LANGUAGE: ReplyLanguage = "zh"

# The persona's own rule, e.g. "【回复必须使用简体中文】，即使我用日语与你说话，你也必须用中文回复我。"
_ZH_REPLY_RULE = re.compile(r"^([ \t]*)【回复必须使用简体中文】[^\n]*$", re.MULTILINE)

_REPLY_RULES: dict[str, str] = {
    "en": "【回复必须使用英语】无论我用中文、日语还是英语与你说话，你都必须用自然的英语回复我。（）里的动作描写也用英语写。",
    "ja": "【回复必须使用日语】无论我用中文、英语还是日语与你说话，你都必须用自然的日语回复我。（）里的动作描写也用日语写。",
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
    "【书写语言】这次要写出的日记、标题、摘要、事件和记忆条目等自然语言内容一律用{name}写。"
    "聊天记录、旧日记和旧记忆里的中文只当作材料来读，写进正文时也要写成{name}。"
    "JSON 键名、事件编号、以 @@ 或 [ 开头的标记、固定的选项值和输出格式保持原样，不要翻译。"
    "篇幅上限照原来的字符数计算。"
)

_current: ReplyLanguage = DEFAULT_REPLY_LANGUAGE


def normalize_reply_language(value: object) -> ReplyLanguage:
    """'ja', 'JA', 'ja-JP' → 'ja'; anything unknown → 'zh', so an odd value never changes behaviour."""
    if isinstance(value, str):
        primary = re.split(r"[-_]", value.strip().lower(), maxsplit=1)[0]
        if primary in REPLY_LANGUAGES:
            return primary  # type: ignore[return-value]
    return DEFAULT_REPLY_LANGUAGE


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
        if isinstance(character, dict):
            return normalize_reply_language(character.get("reply_language"))
    except Exception:
        pass
    return DEFAULT_REPLY_LANGUAGE


def localize_written_prompt(
    text: str, language: object, *, add_rule: bool = True
) -> str:
    """Point a Chinese memory-writing prompt at the chosen language; 'zh' returns it unchanged."""
    language = normalize_reply_language(language)
    if language == "zh":
        return text
    name = REPLY_LANGUAGE_NAMES_ZH[language]
    localized = (
        text.replace("用简体中文书写，不要用日语", f"用{name}书写")
        .replace("具体中文名称", f"具体{name}名称")
        .replace("中文字符", "字符")
        .replace("简体中文", name)
    )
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
