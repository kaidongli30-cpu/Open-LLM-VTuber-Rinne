"""Gemini hears the music and writes down what it feels like."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import replace
import os
from pathlib import Path
import subprocess
from typing import Sequence

from loguru import logger
import numpy as np

from ..watch_together.perception import GeminiError
from ..watch_together.usage import (
    GOOGLE_ROUTE, Price, UsageLedger, gemini_usage_tokens, meter_of,
)
from . import prompts
from .ear import RATE

RMB_PER_USD = 7.2
DAILY_CAP_RMB = 22.0  # about 3 US dollars; reaching it only makes her quiet
DAILY_CAP_USD = 4.0  # the same, for listening through Google's own Gemini


class ListenLedger(UsageLedger):
    """Counts the official brain's dollars in ¥ too, so one limit covers them.

    What Google's own Gemini costs stays in dollars, under its own limit.
    """

    function = "listen"

    def record(self, *, route: str, rmb: float = 0.0, usd: float = 0.0, **rest):
        if route != GOOGLE_ROUTE:
            rmb += usd * RMB_PER_USD
        return super().record(route=route, rmb=rmb, usd=usd, **rest)


def charge(
    ledger: UsageLedger, meter, kind: str, model: str, usage: dict,
    *, charged: bool, seconds: float | None, result: str,
) -> None:
    """Write one Gemini request into the day's account."""

    used_in, used_out = gemini_usage_tokens(usage)
    if usage:
        price = meter.cost(model, used_in, used_out)
    else:
        price = meter.worst(model) if charged else Price()
    ledger.record(
        kind=kind, model=model, route=meter.route, rmb=price.rmb, usd=price.usd,
        tokens=dict(prompt=used_in, output=used_out), seconds=seconds,
        result=result, estimated=charged and not usage,
    )


def small_mp3(source: Path | np.ndarray) -> bytes:
    """Mono 48 kbit/s: enough to hear the mood, and quick to send."""

    if isinstance(source, np.ndarray):
        given, data = ["-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "-"], source.tobytes()
    else:
        given, data = ["-i", str(source)], None
    return subprocess.run(
        ["ffmpeg", "-v", "error", *given, "-vn", "-ac", "1", "-b:a", "48k", "-f", "mp3", "-"],
        input=data, stdin=None if data is not None else subprocess.DEVNULL,
        check=True, capture_output=True, timeout=60,
        creationflags=0x08004000 if os.name == "nt" else 0,
    ).stdout


class Listener:
    def __init__(self, gemini, model: str, ledger: UsageLedger, language: object) -> None:
        self._gemini, self._model = gemini, model
        self._ledger, self._language = ledger, language
        self._meter = replace(meter_of(gemini), relay_route="gemini")

    async def song(self, path: Path, title: str) -> prompts.Notes | None:
        text = await self._ask("song", path, prompts.song_prompt(title, self._language))
        return prompts.parse_notes(text)

    async def piece(
        self, sound: np.ndarray, title: str, start: float, end: float,
        before: Sequence[prompts.Part],
    ) -> tuple[str, int] | None:
        prompt = prompts.piece_prompt(title, start, end, before, self._language)
        return prompts.parse_piece(await self._ask("piece", sound, prompt))

    async def _ask(self, kind: str, source, prompt: str) -> str:
        if self._meter.over_cap(self._ledger, self._model):
            logger.info("[陪听] 今天的花费到上限了，先不听了")
            return ""
        try:
            sound = await asyncio.to_thread(small_mp3, source)
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("[陪听] 这段声音没转成 mp3：{}", type(exc).__name__)
            return ""
        data = base64.b64encode(sound).decode("ascii")
        parts = [{"inline_data": {"mime_type": "audio/mp3", "data": data}}, {"text": prompt}]
        text, usage, result, charged, seconds = "", {}, "ok", True, None
        try:
            reply = await self._gemini.generate(self._model, parts)
            text, usage, seconds = reply.text, reply.usage, reply.seconds
        except GeminiError as exc:
            usage, result, charged = exc.usage or {}, exc.code, exc.maybe_charged
            logger.warning("[陪听] Gemini 没听成：{}", exc.code)
        charge(
            self._ledger, self._meter, kind, self._model, usage,
            charged=charged, seconds=seconds, result=result,
        )
        return text
