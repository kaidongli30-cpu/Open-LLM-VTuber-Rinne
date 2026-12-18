"""Language for backend text shown by the desktop client."""

from .prompt_locale import localized_text
from .reply_language import normalize_reply_language


def context_reply_language(context) -> str:
    character = getattr(context, "character_config", None)
    return normalize_reply_language(getattr(character, "reply_language", None))


_ERROR_MESSAGES = {
    "websocket": ("Could not process this request. Please try again.", "このリクエストを処理できませんでした。もう一度お試しください。"),
    "config": ("Could not switch character configuration.", "キャラクター設定を切り替えられませんでした。"),
    "response": ("Could not process the reply. Please try again.", "返答を処理できませんでした。もう一度お試しください。"),
    "conversation": ("The conversation could not continue. Please try again.", "会話を続けられませんでした。もう一度お試しください。"),
    "group_member": ("A member could not respond in the group conversation.", "グループ内のメンバーが返答できませんでした。"),
    "group": ("The group conversation could not continue.", "グループでの会話を続けられませんでした。"),
}


def ui_error_message(language: object, error_kind: str, original: str) -> str:
    english, japanese = _ERROR_MESSAGES[error_kind]
    return localized_text(language, original, english, japanese)
