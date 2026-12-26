"""Google's own OpenAI-compatible endpoint as a selectable chat brain (MON-346).

The prompt, history and tool loop are the relay's; only the client, the tool
call signatures, the error rules and the ledger are Google's. Address, key and
model come from ``llm_configs.gemini_llm``.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from time import monotonic

import httpx
from loguru import logger
from openai import APIConnectionError, APIError, APITimeoutError, NOT_GIVEN

from ..agent.stateless_llm.openai_compatible_llm import AsyncLLM
from .record_storage import append_row
from ..usage_functions import ledger_tag

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
LEDGER_NAME = "google_usage.jsonl"
# USD per million tokens: input, output (thinking included), cache read.
# Google's price page, 2026-12-23; there is no cache write charge.
PRICES = {"gemini-4-neon": (3.0, 15.0, 0.15)}
_UNPRICED_WARNED: set[str] = set()
# Accepted by Google when a tool call has no signature of its own.
SKIP_SIGNATURE = "skip_thought_signature_validator"


def carry_thought_signatures(api_calls: list[dict], calls: list) -> None:
    """Send each call's ``extra_content`` back to Google, and to Google only.

    With several calls only the first is signed. A message with no signature
    at all is refused, so the first call then gets Google's placeholder.
    """
    for entry, call in zip(api_calls, calls):
        extra = getattr(call, "extra_content", None)
        if extra:
            entry["extra_content"] = extra
    if api_calls and not any(
        ((entry.get("extra_content") or {}).get("google") or {}).get(
            "thought_signature"
        )
        for entry in api_calls
    ):
        extra = dict(api_calls[0].get("extra_content") or {})
        extra["google"] = dict(
            extra.get("google") or {}, thought_signature=SKIP_SIGNATURE
        )
        api_calls[0]["extra_content"] = extra


class GoogleRouteFailure(RuntimeError):
    """Only a category crosses the runtime boundary, never provider prose."""

    def __init__(self, category: str):
        self.category = category
        super().__init__(category)


def filled_value(value) -> str:
    """A real key or model name, or "" for blanks and template placeholders.

    Keys and model names are plain ASCII without spaces, so a sentence such as
    'Your Gemini API Key' or a Chinese note counts as not filled in.
    """
    if not isinstance(value, str):
        return ""
    value = value.strip()
    folded = value.casefold()
    if (
        not value
        or not value.isascii()
        or any(c.isspace() or ord(c) < 32 for c in value)
        or folded.startswith(("your", "<", "$", "sk-xxx"))
        or folded in {"none", "null", "somethingelse", "xxx", "api_key"}
    ):
        return ""
    return value


# Lowest first. Gemini models cannot switch thinking off.
REASONING_EFFORTS = ("minimal", "low", "medium", "high", "xhigh")
# What Google's documentation lists per model (checked 2026-12-23).
MODEL_EFFORTS = {
    "gemini-4-neon": ("low", "medium", "high", "xhigh"),
    "gemini-4-hydrogen": ("low", "medium", "high", "xhigh"),
    "gemini-helium": REASONING_EFFORTS,
    "gemini-4-carbon": ("low", "medium", "high"),
}
# Offered in the settings window for a model name that is not listed above.
UNLISTED_MODEL_EFFORTS = ("low", "medium", "high")
_BAD_EFFORT_WARNED: set[str] = set()


def reasoning_effort(value) -> str | None:
    """The configured thinking level; None sends nothing (Google's default)."""
    if value is None or value == "":
        return None
    if value in REASONING_EFFORTS:
        return value
    shown = repr(value)[:40]
    if shown not in _BAD_EFFORT_WARNED:
        _BAD_EFFORT_WARNED.add(shown)
        logger.warning(
            "[Google] reasoning_effort 写的是 {}，只能填 {} 或留空；这次当没填",
            shown,
            "、".join(REASONING_EFFORTS),
        )
    return None


def model_effort(model: str, effort: str | None) -> str | None:
    """Leave out a level a listed model lacks: Google would answer 400."""
    levels = MODEL_EFFORTS.get(model)
    if effort is None or levels is None or effort in levels:
        return effort
    note = model + ":" + effort
    if note not in _BAD_EFFORT_WARNED:
        _BAD_EFFORT_WARNED.add(note)
        logger.warning(
            "[Google] 型号 {} 不支持思考档位 {}（能填 {}）；这次当没填",
            model,
            effort,
            "、".join(levels),
        )
    return None


def google_settings(config) -> dict | None:
    """Connection settings from a ``gemini_llm`` section, None until filled."""
    if hasattr(config, "model_dump"):
        config = config.model_dump()
    if not isinstance(config, dict):
        return None
    key = filled_value(config.get("llm_api_key"))
    model = filled_value(config.get("model"))
    if not key or not model:
        return None
    base = str(config.get("base_url") or "").strip() or DEFAULT_BASE_URL
    temperature = config.get("temperature")
    model = model.removeprefix("models/")
    effort = reasoning_effort(config.get("reasoning_effort"))
    return dict(
        base_url=base,
        api_key=key,
        model=model,
        temperature=1.0 if temperature is None else float(temperature),
        proxy_url=config.get("proxy_url") or None,
        reasoning_effort=model_effort(model, effort),
    )


def settings_fingerprint(settings: dict | None) -> str:
    """Cache key part: address, model and a key digest, never the key."""
    if not settings:
        return ""
    return json.dumps(
        [
            settings["base_url"],
            settings["model"],
            settings["temperature"],
            settings["proxy_url"],
            settings.get("reasoning_effort"),
            hashlib.sha256(settings["api_key"].encode()).hexdigest()[:12],
        ]
    )


def _count(value) -> int:
    return value if type(value) is int and value > 0 else 0


def usage_counts(usage: dict | None) -> dict:
    """Google's ``completion_tokens`` leaves thinking out; the total has it."""
    usage = usage or {}
    details = usage.get("prompt_tokens_details") or {}
    prompt = _count(usage.get("prompt_tokens"))
    completion = _count(usage.get("completion_tokens"))
    total = _count(usage.get("total_tokens"))
    output = max(completion, total - prompt) if total else completion
    return dict(
        input_tokens=prompt,
        cached_tokens=min(prompt, _count(details.get("cached_tokens"))),
        cache_write_tokens=0,
        output_tokens=output,
        reasoning_tokens=output - completion,
    )


def usage_cost(model: str, counts: dict) -> float:
    price = PRICES.get(model)
    if price is None:
        if model not in _UNPRICED_WARNED:
            _UNPRICED_WARNED.add(model)
            logger.warning("[Google] 价目表里没有型号 {}：只记 token，金额记 0", model)
        return 0.0
    input_usd, output_usd, cached_usd = price
    return (
        (counts["input_tokens"] - counts["cached_tokens"]) * input_usd
        + counts["cached_tokens"] * cached_usd
        + counts["output_tokens"] * output_usd
    ) / 1_000_000


def error_category(exc: BaseException) -> str:
    """Map a transport error to the route's existing error categories."""
    if isinstance(exc, GoogleRouteFailure):
        return exc.category
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, APITimeoutError)) or (
        isinstance(exc, httpx.TimeoutException)
    ):
        return "timeout"
    if isinstance(exc, (APIConnectionError, httpx.HTTPError, OSError)):
        return "connection"
    if not isinstance(exc, APIError):
        return "provider_error"
    status = getattr(exc, "status_code", None)
    if status in (401, 403) or (status == 400 and re.search(r"(?i)api.?key", str(exc))):
        return "authentication"
    if status == 402:
        return "quota"
    if status == 429:
        return "rate_limit"
    if status is not None and status >= 500:
        return "upstream_5xx"
    return "provider_error"


def _plain(value) -> dict:
    if isinstance(value, dict):
        return value
    dump = getattr(value, "model_dump", None)
    return dump() if callable(dump) else {}


def _safety_notes(payload: dict) -> dict:
    """Block and filter fields only; reply text is never copied."""
    notes = {}
    rows = [payload, *(c for c in payload.get("choices") or [] if isinstance(c, dict))]
    for row in rows:
        for key, value in row.items():
            if value and re.search(r"(?i)safety|feedback|filter|block", key):
                notes[key] = json.dumps(value, ensure_ascii=False, default=str)[:300]
        for part in (row.get("delta"), row.get("message")):
            if isinstance(part, dict) and part.get("refusal"):
                notes["refusal"] = "present"
    return notes


class GoogleLLM(AsyncLLM):
    """One routed turn's client. Never shared with the relay's ``self._llm``."""

    raise_errors = True
    # The usage numbers come last, so read the whole stream before a tool runs.
    finish_tool_calls_at_end = True
    keeps_tool_call_extra = True

    def __init__(self, settings: dict, ledger_path: str | Path):
        super().__init__(
            model=settings["model"],
            base_url=settings["base_url"],
            llm_api_key=settings["api_key"],
            temperature=settings["temperature"],
            proxy_url=settings["proxy_url"],
            # A timed-out request may still be billed; do not send it twice.
            upstream_max_attempts=1,
        )
        self.ledger_path = Path(ledger_path)
        self.usage_rows: list[dict] = []
        self._requests: list[dict] = []
        self.reasoning_effort = settings.get("reasoning_effort")

    def _thinking_request_kwargs(self) -> dict:
        # AsyncLLM merges this into all three of its request paths.
        if not self.reasoning_effort:
            return {}
        return {"reasoning_effort": self.reasoning_effort}

    def _stream_request_kwargs(self) -> dict:
        return {"stream_options": {"include_usage": True}}

    def _begin_response(self) -> None:
        self._requests.append(
            dict(started=monotonic(), ttft=None, usage=None, finish=None, safety={})
        )

    def _observe_response(self, response) -> None:
        if not self._requests:
            return
        record = self._requests[-1]
        if record["ttft"] is None:
            record["ttft"] = round(monotonic() - record["started"], 6)
        payload = _plain(response)
        if payload.get("usage"):
            record["usage"] = payload["usage"]
        for choice in payload.get("choices") or []:
            if isinstance(choice, dict) and choice.get("finish_reason"):
                record["finish"] = str(choice["finish_reason"])
        record["safety"].update(_safety_notes(payload))

    def _write_rows(self, category: str, emitted: bool) -> None:
        requests, self._requests = self._requests, []
        for number, record in enumerate(requests):
            last = number == len(requests) - 1
            counts = usage_counts(record["usage"])
            row = dict(
                time=datetime.now(timezone.utc).isoformat(),
                provider="google",
                model=self.model,
                **counts,
                estimated_usd=usage_cost(self.model, counts),
                usage_unknown=record["usage"] is None,
                dispatched=True,
                ttft_seconds=record["ttft"],
                total_seconds=round(monotonic() - record["started"], 6),
                stop_reason=record["finish"],
                error_category=category if last else "",
                emitted_text=emitted if last else False,
                **ledger_tag(),
            )
            self.usage_rows.append(row)
            try:
                os.makedirs(self.ledger_path.parent, exist_ok=True)
                append_row(self.ledger_path, row, lock_name=".state.lock")
            except (OSError, RuntimeError, ValueError):
                logger.warning("[Google] 记账失败，本轮回复照常")

    async def chat_completion(self, messages, system=None, tools=NOT_GIVEN):
        category, emitted, produced = "", False, False
        stream = super().chat_completion(messages, system=system, tools=tools)
        try:
            async for item in stream:
                produced = produced or bool(
                    item.strip() if isinstance(item, str) else item
                )
                emitted = emitted or (isinstance(item, str) and bool(item))
                yield item
            if not produced:
                for record in self._requests:
                    logger.warning(
                        "[Google] 空回复：finish_reason={}，安全拦截说明={}，用量={}",
                        record["finish"],
                        record["safety"] or "无",
                        usage_counts(record["usage"]) if record["usage"] else "未返回",
                    )
        except asyncio.CancelledError:
            category = "cancelled"
            raise
        except Exception as exc:
            category = error_category(exc)
            logger.warning(
                "[Google] 请求失败：类别={}，类型={}，状态码={}",
                category,
                type(exc).__name__,
                getattr(exc, "status_code", None),
            )
            raise GoogleRouteFailure(category) from None
        finally:
            await stream.aclose()
            self._write_rows(category, emitted)
