"""The “陪听” switches: the settings window's, the right-click tick, the consent."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any

from ..data_paths import config_path, configured_data_root
from ..watch_together.state import read_watching, write_watching


def music_folder(root: Path) -> Path:
    """Where the songs are kept: with the user's data, so an update keeps them."""

    return (configured_data_root() or Path(root)) / "Rinne_musics" / "听过的歌"


def recorder_config(root: Path) -> Path:
    """The conf.yaml the recorder reads; it starts without any environment."""

    if configured_data_root() is not None:
        return config_path()
    return Path(root).resolve() / "conf.yaml"


def available(root: Path) -> bool:
    """Listening together needs Windows; the folder appears when it is turned on."""
    return os.name == "nt"


def listen_enabled(agent_config: Any) -> bool:
    """The settings window's switch, independent of the one for videos."""
    media = getattr(agent_config, "media_analysis", None)
    return getattr(media, "listen_enabled", False) is True


def together_folder(music: Path) -> Path:
    return Path(music) / ".陪听"


def is_on(music: Path) -> bool:
    return read_watching(together_folder(music) / "state.json")


def set_on(music: Path, value: bool) -> None:
    path = together_folder(music) / "state.json"
    write_watching(path, value, datetime.now().astimezone())


def _consent_path(music: Path) -> Path:
    return together_folder(music) / "consent.json"


def consent(music: Path) -> dict:
    """What the user agreed to in the pop-up, or nothing."""

    try:
        value = json.loads(_consent_path(music).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) and value.get("accepted") is True else {}


def save_consent(music: Path, *, no_prompt: bool, language: str = "") -> None:
    path = _consent_path(music)
    path.parent.mkdir(parents=True, exist_ok=True)
    value = {
        "accepted": True,
        "no_prompt": bool(no_prompt),
        "language": language if language in ("zh", "en", "ja") else "",
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    os.replace(temporary, path)


def forget_consent(music: Path) -> None:
    """On turning off: ask again next time, unless the user said not to."""

    if not consent(music).get("no_prompt"):
        _consent_path(music).unlink(missing_ok=True)
