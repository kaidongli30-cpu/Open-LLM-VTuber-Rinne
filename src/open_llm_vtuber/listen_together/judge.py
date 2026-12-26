"""Is this Bilibili video something to listen to? A model reads the title.

Where the translator already runs a small local model, that one answers;
elsewhere the user's own Gemini is asked, with the title and nothing else.
Keep what is made to be listened to (joke 音MAD too), not ordinary videos, and
nothing doubtful. Offering the local model "不确定" made it answer that almost
every time, so it only gets 是 or 否; 59 of 60 trial titles were right.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
from typing import Callable
import urllib.request

from loguru import logger
import yaml

from ..video_analysis import media_settings, resolve_gemini_connection
from ..watch_together.perception import GeminiClient, GeminiError
from ..watch_together.usage import meter_of
from .listener import DAILY_CAP_RMB, DAILY_CAP_USD, ListenLedger, charge
from .switch import together_folder

# What Gemini already answered, so one title is only asked (and paid) once.
ANSWERS = "标题判断.json"

PROMPT = """判断一个B站视频是不是“放来听的音乐”。
是：歌曲、纯音乐、配乐、翻唱、演奏、混音、音MAD、鬼畜歌曲。标题只写“作者 - 曲名”或只有一个曲名的，也是。
否：有人在讲话或打游戏的视频，比如直播、教程、评测、解说、访谈、反应、日常。标题里提到音乐，但内容是在谈论它，也是否。

标题：REDALiCE - ALiVE
答：是
标题：REDALiCE 采访全程中字
答：否
标题：【鬼畜】诸葛亮唱RAP
答：是
标题：诸葛亮骂王朗 原片逐句讲解
答：否
标题：{title}
答："""

# These are named with a song title, often punned, and a ♿ in it.
# They get their own question; teaching the general one made it too generous.
OTTO = re.compile("电棍|otto|♿", re.IGNORECASE)
NOT_A_SONG = re.compile("直播|录像|回放|切片|合集|名场面")
OTTO_PROMPT = """判断一个关于电棍（otto）的B站视频是不是音MAD（拿他的声音做的歌）。
是：音MAD。标题里主要是一个歌名、曲名、电影名或游戏名，常被改成谐音梗，常夹着♿，前面常有“电棍：”“【电棍】”“【OTTO】”。没有别的线索时，只要像个作品名，就是。
否：他在直播、打游戏、聊天、吃东西，或者录像、回放、切片、合集、盘点、名场面、评价、解说、教程。标题是一句话在讲他做了什么，也是否。

标题：♿菊次郎的夏体♿
答：是
标题：【电棍】今天的直播笑死我了♿
答：否
标题：电棍：♿ And ♿!!
答：是
标题：电棍解说：这波团战怎么打
答：否
标题：【补档】电棍：♿星寄穿越♿
答：是
标题：音MAD是怎么做的？电棍篇
答：否
标题：{title}
答："""


def _post(url: str, body: dict | None, timeout: float) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as reply:
        return json.load(reply)


class GeminiJudge:
    """The same question, put to the user's own Gemini. None when it cannot be."""

    def __init__(
        self, config: Path, music: Path, *, client: Callable = GeminiClient
    ) -> None:
        self._config, self._folder = Path(config), together_folder(music)
        self._client = client

    def __call__(self, title: str) -> bool | None:
        known = self._answers().get(title)
        if isinstance(known, bool):
            return known
        try:
            answer = self._ask(title)
        except Exception as exc:  # noqa: BLE001 - waiting is always safe
            logger.warning("[陪听] 标题这次没问成：{}", type(exc).__name__)
            return None
        if answer is not None:
            self._remember(title, answer)
        return answer

    def _ask(self, title: str) -> bool | None:
        data = yaml.safe_load(self._config.read_text(encoding="utf-8"))
        media = data["character_config"]["agent_config"]["media_analysis"]
        settings = media_settings(media, resolve_gemini_connection(media))
        client = self._client(settings)
        meter = meter_of(client)
        # Read afresh each time: the backend writes into the same account.
        ledger = ListenLedger(
            self._folder / "usage.jsonl", DAILY_CAP_RMB, daily_cap_usd=DAILY_CAP_USD
        )
        if meter.over_cap(ledger, settings.model):
            return None
        usage, result, charged, seconds, text = {}, "ok", True, None, ""
        try:
            reply = asyncio.run(client.generate(
                settings.model, [{"text": PROMPT.format(title=title)}],
                max_output_tokens=1024,
            ))
            text, usage, seconds = reply.text, reply.usage, reply.seconds
        except GeminiError as exc:
            usage, result, charged = exc.usage or {}, exc.code, exc.maybe_charged
            logger.warning("[陪听] Gemini 没判断成：{}", exc.code)
        charge(
            ledger, meter, "title", settings.model, usage,
            charged=charged, seconds=seconds, result=result,
        )
        word = text.strip().lstrip("*「“\"'")[:1]
        return {"是": True, "否": False}.get(word)

    def _answers(self) -> dict:
        try:
            value = json.loads(
                (self._folder / ANSWERS).read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def _remember(self, title: str, answer: bool) -> None:
        path = self._folder / ANSWERS
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            temporary.write_text(
                json.dumps(self._answers() | {title: answer}, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(temporary, path)
        except OSError as exc:
            logger.warning("[陪听] 判断结果没记下：{}", type(exc).__name__)


def local_model(config: Path) -> dict | None:
    """The translator's settings, only where translation really uses Ollama."""

    try:
        data = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        translator = data["character_config"]["tts_preprocessor_config"][
            "translator_config"
        ]
        settings = translator["ollama_local"]
        used = translator["translate_provider"] == "ollama_local"
        return settings if used and settings["api_url"] and settings["model"] else None
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        return None


def make_judge(config: Path, music: Path) -> Callable[[str], bool | None]:
    settings = local_model(config)
    return GeminiJudge(config, music) if settings is None else TitleJudge(settings)


class TitleJudge:
    """True or False, or None when the local model cannot be asked right now."""

    def __init__(self, settings: dict, *, request: Callable = _post) -> None:
        self.settings, self._request = settings, request

    @classmethod
    def from_config(cls, path: Path) -> "TitleJudge":
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        tts = config["character_config"]["tts_preprocessor_config"]
        return cls(tts["translator_config"]["ollama_local"])

    def __call__(self, title: str) -> bool | None:
        if not OTTO.search(title):
            return self._ask(PROMPT, title)
        if NOT_A_SONG.search(title):
            return False
        return self._ask(OTTO_PROMPT, title) or self._ask(PROMPT, title)

    def _ask(self, prompt: str, title: str) -> bool | None:
        settings = self.settings
        url, model = settings["api_url"], settings["model"]
        try:
            loaded = self._request(url.rsplit("/", 1)[0] + "/ps", None, 5)
            in_use = any(m.get("name") == model for m in loaded.get("models", ()))
            # Her translator uses this model: same num_ctx, or Ollama reloads
            # it. Loaded only for this question, it soon leaves the GPU again.
            keep = settings.get("keep_alive", "10m") if in_use else "20s"
            reply = self._request(
                url,
                {
                    "model": model,
                    "messages": [
                        {"role": "user", "content": prompt.format(title=title)}
                    ],
                    "stream": False,
                    "think": False,
                    "keep_alive": keep,
                    "options": {
                        "temperature": 0,
                        "num_ctx": settings.get("num_ctx", 2048),
                        "num_predict": 8,
                    },
                },
                90,
            )
            return reply["message"]["content"].strip().startswith("是")
        except (OSError, KeyError, ValueError):
            return None
