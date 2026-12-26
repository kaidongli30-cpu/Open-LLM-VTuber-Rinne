"""What each paid model call was for.

The DeepSeek and relay balances only say how much money left the account. One
line per call, saying which of Rinne's functions made it, is what lets today's
usage split that money by function. Nothing here may break the call it notes.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date
from urllib.parse import urlsplit

from loguru import logger

CHAT = "chat"
WATCH = "watch"
LISTEN = "listen"
QQ = "qq"
MEMORY = "memory"

# Their money is read from the official ledgers, not from a balance.
_LEDGER_HOSTS = {
    "api.anthropic.com",
    "api.openai.com",
    "generativelanguage.googleapis.com",
}
# Only the proportions between DeepSeek's own calls matter, so these are
# weights per million tokens, not a price list.
_DEEPSEEK_WEIGHTS = (1.0, 0.1, 2.0)  # input, cached input, output

_FUNCTION: ContextVar[str | None] = ContextVar("rinne_usage_function", default=CHAT)


def current_function() -> str | None:
    return _FUNCTION.get()


@contextmanager
def usage_function(name: str | None):
    """Count the calls made inside for ``name``; None for a caller that records itself."""

    token = _FUNCTION.set(name)
    try:
        yield
    finally:
        try:
            _FUNCTION.reset(token)
        except ValueError:
            # An abandoned generator may be closed from another context.
            pass


def ledger_tag() -> dict:
    """Extra fields for an official ledger row; an ordinary chat turn adds none."""

    name = current_function()
    return {} if name in (None, CHAT) else {"function": name}


def billed_provider(url: object) -> str | None:
    """"deepseek" or "relay" when the call is paid from a balance, else None."""

    try:
        host = (urlsplit(str(url or "")).hostname or "").casefold().rstrip(".")
        if not host or host in _LEDGER_HOSTS:
            return None
        if host == "api.deepseek.com":
            return "deepseek"
        from .config_merge import _local_address

        return None if _local_address(str(url)) else "relay"
    except Exception:  # noqa: BLE001 - an odd address is simply not counted
        return None


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def text_chars(messages: object) -> int:
    """How long the words of a request are; pictures and sound are not words."""

    total = 0
    try:
        for message in messages or []:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                total += len(content)
            elif isinstance(content, list):
                total += sum(
                    len(part["text"])
                    for part in content
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                )
    except TypeError:
        return total
    return total


def record_model_call(
    url: object,
    model: object,
    *,
    usage: object = None,
    request_chars: int = 0,
    response_chars: int = 0,
    function: str | None = None,
) -> None:
    """Note one balance-paid model call; anything paid another way is ignored."""

    try:
        provider = billed_provider(url)
        function = function or current_function()
        if provider is None or function is None:
            return

        from .usage_today import record_extra_usage
        from .watch_together.usage import (
            estimate_tokens_from_chars,
            gemini_rmb,
            relay_opus_rmb,
            relay_usage_tokens,
        )

        usage = usage if isinstance(usage, dict) else None
        if usage and "promptTokenCount" in usage:  # Gemini's own field names
            usage = dict(
                prompt_tokens=_count(usage.get("promptTokenCount")),
                completion_tokens=_count(usage.get("candidatesTokenCount"))
                + _count(usage.get("thoughtsTokenCount")),
            )
        tokens = relay_usage_tokens(usage)
        if tokens is None:
            tokens = dict(
                uncached=estimate_tokens_from_chars(request_chars),
                output=estimate_tokens_from_chars(response_chars),
            )
        uncached = tokens.get("uncached", 0)
        cached = tokens.get("cached", 0)
        written = tokens.get("cache_write", 0)
        output = tokens.get("output", 0)
        if provider == "deepseek" and (hit := _count((usage or {}).get("prompt_cache_hit_tokens"))):
            hit = min(hit, uncached + cached)
            uncached, cached = uncached + cached - hit, hit
        model = str(model or "")
        if provider == "deepseek":
            into, kept, out = _DEEPSEEK_WEIGHTS
            weight = (uncached * into + cached * kept + output * out) / 1e6
        elif "gemini" in model.casefold():
            weight = gemini_rmb(model, uncached + cached + written, output)
        else:
            weight = relay_opus_rmb(
                uncached=uncached,
                cached=cached,
                cache_write=written,
                cache_write_1h=tokens.get("cache_write_1h", 0),
                output=output,
            )
        record_extra_usage(
            dict(
                provider=provider,
                purpose=function,
                model=model,
                calls=1,
                input_tokens=uncached + cached + written,
                cached_tokens=cached,
                output_tokens=output,
                estimated_rmb=round(weight, 6),
            )
        )
    except Exception as error:  # noqa: BLE001 - bookkeeping never stops the call
        logger.warning("[今日用量] 记这次调用的用途失败：{}", type(error).__name__)


def record_media_call(url: object, model: object, body: object) -> None:
    """Note a picture or video read by Gemini, from the body of its reply.

    Google's own key has no balance to read and no other ledger holds these
    calls, so they are priced here in dollars. Through a relay the balance pays.
    """

    try:
        usage = body.get("usageMetadata") if isinstance(body, dict) else None
        function = current_function()
        from .watch_together.usage import GOOGLE_HOST, gemini_usage_tokens, google_usd

        if (urlsplit(str(url or "")).hostname or "").casefold() != GOOGLE_HOST:
            record_model_call(url, model, usage=usage)
            return
        prompt, output = gemini_usage_tokens(usage)
        if function is None or not (prompt or output):
            return
        from .usage_today import record_extra_usage

        record_extra_usage(
            dict(
                provider="google",
                purpose=function,
                model=str(model or ""),
                calls=1,
                input_tokens=prompt,
                output_tokens=output,
                estimated_usd=round(
                    google_usd(str(model or ""), prompt, output, date.today()), 6
                ),
            )
        )
    except Exception as error:  # noqa: BLE001 - bookkeeping never stops the call
        logger.warning("[今日用量] 记看图看视频的花费失败：{}", type(error).__name__)
