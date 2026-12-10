"""Prices, the usage ledger and the daily ¥ cap for the watch-together mode.

Every paid request of the mode (perception, the speak decision, its content
checks, the closing summary) is one JSON line in ``usage.jsonl``. A day runs
from 03:00 to 03:00, the same boundary the diaries use, so a late film is
never cut in half at midnight.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ..memory.message_time_context import memory_day_for_timestamp

# Relay Gemini, USD per 1M tokens (input, output); output includes thinking.
GEMINI_PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash": (1.5, 9.0),
    "gemini-3.6-flash": (1.5, 7.5),
    "gemini-3.7-flash": (0.75, 3.75),
    "gemini-3.8-flash": (0.75, 3.75),
}
# An unknown model is priced like the dearest Gemini the relay offers.
UNKNOWN_GEMINI_PRICE = (2.0, 12.0)
GEMINI_GROUP_RATIO = 1.5
# Assumed size of one perception request when no usage was returned.
PERCEPTION_WORST_PROMPT_TOKENS = 20_000
PERCEPTION_WORST_OUTPUT_TOKENS = 4_096
# Rough ¥ for one official-route content check of a decision (estimate).
OFFICIAL_CHECK_RMB = 0.01


def gemini_rmb(model: str, prompt_tokens: int, output_tokens: int) -> float:
    price_in, price_out = GEMINI_PRICES.get(model, UNKNOWN_GEMINI_PRICE)
    return (
        (max(0, prompt_tokens) * price_in + max(0, output_tokens) * price_out)
        / 1e6
        * GEMINI_GROUP_RATIO
    )


def gemini_worst_rmb(model: str) -> float:
    return gemini_rmb(
        model, PERCEPTION_WORST_PROMPT_TOKENS, PERCEPTION_WORST_OUTPUT_TOKENS
    )


def gemini_usage_tokens(usage: dict[str, Any] | None) -> tuple[int, int]:
    """(prompt, output incl. thoughts) from a Gemini ``usageMetadata``."""

    usage = usage or {}

    def number(key: str) -> int:
        try:
            return max(0, int(usage.get(key) or 0))
        except (TypeError, ValueError):
            return 0

    return number("promptTokenCount"), number("candidatesTokenCount") + number(
        "thoughtsTokenCount"
    )


def relay_opus_rmb(
    *,
    uncached: int,
    cached: int = 0,
    cache_write: int = 0,
    output: int = 0,
    cache_write_1h: int = 0,
) -> float:
    """CC-kiro group Opus 4.6: 0.5 × (uncached×5 + hit×0.5 + write×6.25 + out×25).

    ``cache_write`` counts every cache write; its ``cache_write_1h`` part is
    priced at twice the input price (10) instead of 6.25.
    """

    one_hour = min(max(0, cache_write_1h), max(0, cache_write))
    return (
        0.5
        * (
            max(0, uncached) * 5
            + max(0, cached) * 0.5
            + (max(0, cache_write) - one_hour) * 6.25
            + one_hour * 10
            + max(0, output) * 25
        )
        / 1e6
    )


def relay_usage_tokens(usage: dict[str, Any] | None) -> dict[str, int] | None:
    """Read an OpenAI-compatible usage block, including Anthropic cache fields.

    Returns None when the relay sent no usage, so the caller estimates.
    """

    if not isinstance(usage, dict) or not usage:
        return None

    def number(value: Any) -> int:
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0

    details = usage.get("prompt_tokens_details")
    details = details if isinstance(details, dict) else {}
    prompt = number(usage.get("prompt_tokens") or usage.get("input_tokens"))
    cached = number(
        details.get("cached_tokens") or usage.get("cache_read_input_tokens")
    )
    one_hour = number(usage.get("claude_cache_creation_1_h_tokens"))
    # The relay reports cache writes as prompt_tokens_details
    # .cached_creation_tokens and again as claude_cache_creation_5_m/1_h_tokens
    # (seen 2026-10-31); the same count can appear twice, so take the largest.
    cache_write = max(
        number(details.get("cached_creation_tokens")),
        number(usage.get("claude_cache_creation_5_m_tokens")) + one_hour,
        number(usage.get("cache_creation_input_tokens")),
    )
    output = number(usage.get("completion_tokens") or usage.get("output_tokens"))
    if usage.get("input_tokens") is not None and usage.get("prompt_tokens") is None:
        # Anthropic style: input_tokens excludes cache reads and writes.
        prompt += cached + cache_write
    uncached = max(0, prompt - cached - cache_write)
    return dict(
        prompt=prompt,
        uncached=uncached,
        cached=cached,
        cache_write=cache_write,
        cache_write_1h=min(one_hour, cache_write),
        output=output,
    )


# Measured 2026-10-31: a 50,877-character watch request was 89,233 tokens
# (about 1.75 per character), so the fallback counts 2 per character.
ESTIMATED_TOKENS_PER_CHAR = 2.0


def estimate_tokens_from_chars(characters: int) -> int:
    """Fallback when no usage arrives: characters × 2, rounded up."""

    return int(max(0, characters) * ESTIMATED_TOKENS_PER_CHAR) + 1


def memory_day(now: datetime) -> str:
    return memory_day_for_timestamp(now).isoformat()


class UsageLedger:
    """Append-only ledger with an in-memory total for the current day."""

    def __init__(
        self,
        path: Path,
        daily_cap_rmb: float,
        *,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.path = Path(path)
        self.daily_cap_rmb = float(daily_cap_rmb)
        self._now = now
        self._lock = threading.Lock()
        self._day: str | None = None
        self._spent = 0.0

    def _load_day(self, day: str) -> float:
        total = 0.0
        if not self.path.exists():
            return total
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("day") == day:
                try:
                    total += float(row.get("rmb") or 0)
                except (TypeError, ValueError):
                    continue
        return total

    def spent_today(self, now: datetime | None = None) -> float:
        day = memory_day(now or self._now())
        with self._lock:
            if self._day != day:
                self._day = day
                self._spent = self._load_day(day)
            return self._spent

    def would_exceed(self, estimate_rmb: float, now: datetime | None = None) -> bool:
        return self.spent_today(now) + max(0.0, estimate_rmb) > self.daily_cap_rmb

    def record(
        self,
        *,
        kind: str,
        model: str,
        route: str,
        rmb: float = 0.0,
        usd: float = 0.0,
        tokens: dict[str, int] | None = None,
        seconds: float | None = None,
        result: str = "ok",
        estimated: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        moment = now or self._now()
        day = memory_day(moment)
        row = dict(
            at=moment.isoformat(timespec="seconds"),
            day=day,
            kind=kind,
            model=model,
            route=route,
            tokens=tokens or {},
            rmb=round(float(rmb), 6),
            usd=round(float(usd), 6),
            seconds=None if seconds is None else round(float(seconds), 3),
            result=result,
            estimated=bool(estimated),
        )
        self.spent_today(moment)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if self._day == day:
                self._spent += row["rmb"]
        return row
