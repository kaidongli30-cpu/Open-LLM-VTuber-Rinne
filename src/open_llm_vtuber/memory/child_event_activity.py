"""Share only the time of the latest user input between desktop and QQ."""

from pathlib import Path

from loguru import logger

from ..data_paths import character_history_root


def activity_path(history_root: Path) -> Path:
    return history_root / ".memory_runtime_cache" / ".last_user_activity"


def note_child_event_activity(
    conf_uid: str, text: str = "", *, has_media: bool = False
) -> None:
    if conf_uid != "rinne_01" or not (
        has_media or (isinstance(text, str) and text.strip())
    ):
        return
    try:
        path = activity_path(character_history_root(conf_uid))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    except OSError as exc:
        logger.warning("[每日子事件] 无法记录用户开口：{}", exc)
