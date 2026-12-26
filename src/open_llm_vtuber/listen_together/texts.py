"""What the recorder's icon says, in the three languages of the client."""

from __future__ import annotations

import ctypes
from pathlib import Path

from .switch import consent

WORDS = {
    "zh": {
        "name": "凛祢的音乐",
        "paused": "凛祢的音乐：录音暂停了",
        "retrying": "凛祢的音乐：出了点问题，正在重试",
        "full": "凛祢的音乐：硬盘快满了，先不录",
        "recording": "正在录：{}",
        "have": "这首已经有了，不再录：{}",
        "waiting": "凛祢的音乐：等你放歌",
        "pause": "暂停录音",
        "resume": "继续录音",
        "open": "打开音乐文件夹",
        "quit": "退出",
    },
    "en": {
        "name": "Rinne's Music",
        "paused": "Rinne's Music: recording paused",
        "retrying": "Rinne's Music: something went wrong, retrying",
        "full": "Rinne's Music: disk almost full, not recording",
        "recording": "Recording: {}",
        "have": "Already saved, not recording: {}",
        "waiting": "Rinne's Music: play a song",
        "pause": "Pause recording",
        "resume": "Resume recording",
        "open": "Open music folder",
        "quit": "Quit",
    },
    "ja": {
        "name": "凜祢の音楽",
        "paused": "凜祢の音楽：録音を一時停止中",
        "retrying": "凜祢の音楽：エラーが起きたため再試行中",
        "full": "凜祢の音楽：空き容量が少ないため録音しません",
        "recording": "録音中：{}",
        "have": "保存済みのため録音しません：{}",
        "waiting": "凜祢の音楽：曲の再生を待っています",
        "pause": "録音を一時停止",
        "resume": "録音を再開",
        "open": "音楽フォルダーを開く",
        "quit": "終了",
    },
}


def of(language: str) -> dict[str, str]:
    return WORDS.get(language, WORDS["zh"])


def language_of(music: Path) -> str:
    """The client's language when it turned 陪听 on, else Windows' own."""

    chosen = consent(music).get("language")
    if chosen in WORDS:
        return chosen
    primary = ctypes.WinDLL("kernel32").GetUserDefaultUILanguage() & 0x3FF
    return {0x04: "zh", 0x11: "ja"}.get(primary, "en")
