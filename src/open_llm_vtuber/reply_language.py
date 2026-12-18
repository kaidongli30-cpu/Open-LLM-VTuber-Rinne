"""The language Rinne writes her replies in (chat text and subtitles).

Her voice stays Japanese whatever is picked: Chinese and English replies go through the translator before TTS,
Japanese replies go to TTS as they are. "zh" is the default and leaves every prompt and the translation exactly as
they were.

The shipped public persona has full English and Japanese versions. Custom personas retain the reply-language
rule fallback.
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

# Used for English replies when no translation prompt is configured; the default prompt is Chinese to Japanese.
EN_TO_JA_SYSTEM_PROMPT = (
    "You translate from English to Japanese. Translate the entire input into natural, conversational "
    "Japanese in a feminine voice. Output only the Japanese translation for this input. Do not explain, "
    "repeat the source text, or add information absent from the input. Faithfully preserve the original "
    "information, references, and tone without strengthening or softening them."
)

MEMORY_USER_NAMES = {"zh": "用户", "en": "The user", "ja": "ユーザー"}


def prose_character_limit(limit: int, language: object) -> int:
    """Return the character budget used in prompts and fixed prose limits."""
    return limit * 3 if normalize_reply_language(language) == "en" else limit


def prose_validation_limit(limit: int, language: object) -> int:
    """Allow modest Japanese overage when validating model-written memory."""
    if normalize_reply_language(language) == "ja":
        return limit * 13 // 10
    return prose_character_limit(limit, language)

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
