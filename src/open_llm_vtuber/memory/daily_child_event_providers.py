"""Provider adapters for the independent daily child-event worker.

The adapters return untrusted model text.  Publication and schema validation
remain in ``daily_child_events`` so every provider follows the same safety
path.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from ..config_manager.utils import read_yaml
from ..data_paths import config_path as default_config_path
from ..config_manager.daily_child_event import DailyChildEventGenerationConfig
from .memory_llm_fallback import (
    DEEPSEEK_HOST,
    OFFICIAL_ANTHROPIC_HOST,
    MemoryModelOverride,
    deepseek_request_fields,
    is_usable_api_key,
    load_deepseek_llm_settings,
    load_memory_model_override,
    may_send_request,
    official_request_fields,
)
from .provider_message import MAX_BODY_BYTES, provider_error_message
from ..usage_functions import MEMORY, record_model_call


DEFAULT_CONFIG_PATH = Path("conf.yaml")
# DeepSeek thinking counts reasoning tokens against max_tokens; give it a 64K
# floor (matching layer2) without raising the shared max_output_tokens that
# local Ollama passes as num_predict.
_DEEPSEEK_THINKING_MIN_OUTPUT_TOKENS = 65536
_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens", "max_output_tokens"})


class DailyChildEventProviderError(RuntimeError):
    """A provider request failed before event validation or publication.

    ``provider_message`` is the service's own sentence about an HTTP error, with
    key-like pieces removed; it is empty when there is none.
    """

    provider_message = ""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_local_ollama = ContextVar("daily_local_ollama", default=None)
_online_writer = ContextVar("daily_online_writer", default=False)


@contextlib.contextmanager
def online_writer_only(required: bool = True):
    token = _online_writer.set(required)
    try:
        yield
    finally:
        _online_writer.reset(token)


def allows_ollama_fallback() -> bool:
    return not _online_writer.get()


def check_writer_route(settings: DailyChildEventGenerationConfig) -> None:
    if _online_writer.get() and settings.llm_provider == "ollama_llm":
        raise DailyChildEventProviderError("online_event_writer_unavailable")


@contextlib.contextmanager
def local_ollama_only(should_stop):
    """Isolate a local trial from proxies, redirects and provider fallback."""
    token = _local_ollama.set(should_stop)
    try:
        yield
    finally:
        _local_ollama.reset(token)


def _open_ollama(request, *, timeout):
    if _local_ollama.get() is None:
        return urllib.request.urlopen(request, timeout=timeout)
    url = urllib.parse.urlsplit(request.full_url)
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"}:
        raise DailyChildEventProviderError("ollama_loopback_required")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    return opener.open(request, timeout=timeout)


def _check_ollama_stop() -> None:
    callback = _local_ollama.get()
    if callback is not None and callback():
        raise DailyChildEventProviderError("local_ollama_interrupted")


DEADLINE_ERROR = "run_deadline_reached"
_stream_deadline: float | None = None


@contextlib.contextmanager
def stream_deadline(epoch_seconds: float | None):
    """Stop talking to the local model once the wall clock passes ``epoch_seconds``.

    Only an explicit trial run sets this (nothing in the live worker does): a call is
    not started after the deadline, and a stream that is still coming is cut at its
    next piece, which closes the connection so Ollama stops generating.
    """
    global _stream_deadline
    earlier = _stream_deadline
    _stream_deadline = epoch_seconds
    try:
        yield
    finally:
        _stream_deadline = earlier


def _deadline_passed() -> bool:
    return _stream_deadline is not None and time.time() >= _stream_deadline


# A thinking model can fall into a loop and write the same few characters over and over
# (MON-169, 2026-11-21: a character count that went "+1+1+1..." for eleven minutes and left
# no answer). A stream whose end is one unit of 1 to ``LOOP_MAX_UNIT`` characters repeated
# ``LOOP_MIN_REPEATS`` times in a row is cut like a stop time is: the connection closes and
# Ollama stops generating. The thinking and the answer are looked at on their own.
LOOP_ERROR = "thinking_loop"
LOOP_MIN_REPEATS = 40
LOOP_MAX_UNIT = 8
_LOOP_WINDOW = LOOP_MIN_REPEATS * LOOP_MAX_UNIT


def repeating_tail(text: str) -> str | None:
    """The unit the end of ``text`` repeats ``LOOP_MIN_REPEATS`` times in a row, or None.

    The unit has 1 to ``LOOP_MAX_UNIT`` characters (the shortest that fits is returned).
    Only the end of the text counts: a repeat earlier in the text that was followed by
    something else is not a loop. It does not matter where in the unit the text stops.
    """
    for size in range(1, LOOP_MAX_UNIT + 1):
        need = size * LOOP_MIN_REPEATS
        if len(text) < need:
            return None
        tail = text[-need:]
        if tail[size:] == tail[:-size]:
            return text[-size:]
    return None


@dataclass(frozen=True)
class DailyChildEventGenerationResult:
    """Untrusted provider text plus safe, non-secret call metadata."""

    text: str
    metadata: dict[str, Any]


def default_daily_child_event_settings() -> DailyChildEventGenerationConfig:
    """Return the backwards-compatible local Ollama configuration."""

    return DailyChildEventGenerationConfig()


def load_daily_child_event_settings(
    config_path: str | Path | None = None,
) -> DailyChildEventGenerationConfig:
    """Load only the daily-event section without logging the full config.

    The worker is a child process and should not validate the whole application
    configuration.  Missing sections intentionally use the safe legacy
    default, which keeps older user configurations runnable.
    """

    path = default_config_path() if config_path is None else Path(config_path)
    if not path.is_file():
        return default_daily_child_event_settings()
    try:
        raw = read_yaml(str(path)) or {}
        section = raw.get("character_config", {}).get(
            "daily_child_event_generation", {}
        )
        if not isinstance(section, dict):
            raise ValueError("daily_child_event_generation must be a mapping")
        settings = DailyChildEventGenerationConfig.model_validate(section)
    except Exception as exc:
        raise DailyChildEventProviderError(
            f"invalid_daily_child_event_config:{type(exc).__name__}"
        ) from exc
    # Keep the loader's existing contract for the local-only backfill tool.
    # Live writers resolve overrides and provider order in writer_settings.
    if settings.writer_order == "deepseek_first":
        return settings
    return apply_events_memory_model(settings, path)


def memory_model_endpoint_base(override: MemoryModelOverride) -> str:
    """A base URL that ``_append_endpoint`` turns into the endpoint as typed.

    A base ending in ``/v1`` already works. Any other typed path (for example
    ``/api/paas/v4``) is passed as the full chat endpoint, which
    ``_append_endpoint`` keeps unchanged.
    """

    if override.base_url.endswith("/v1"):
        return override.base_url
    return override.chat_url


def apply_events_memory_model(
    settings: DailyChildEventGenerationConfig, config_path: str | Path | None
) -> DailyChildEventGenerationConfig:
    """Swap in the events job's own model; other event settings stay as configured."""

    override = load_memory_model_override("events", config_path)
    if override is None:
        return settings
    if override.host == OFFICIAL_ANTHROPIC_HOST:
        # Native Messages API: the compatible API rejects the JSON response format.
        provider, base_url = "claude_llm", override.base_url
    elif override.host == DEEPSEEK_HOST:
        provider, base_url = "deepseek_llm", memory_model_endpoint_base(override)
    else:
        provider, base_url = (
            "openai_compatible_llm",
            memory_model_endpoint_base(override),
        )
    return settings.model_copy(
        update={
            "llm_provider": provider,
            "base_url": base_url,
            "llm_api_key": override.api_key,
            "model": override.model,
            "proxy_url": None,
            "organization_id": None,
            "project_id": None,
        }
    )


def _safe_base_url(value: str) -> str:
    """Return a log-safe endpoint without query strings or fragments."""

    parsed = urllib.parse.urlsplit(str(value or "").strip())
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", "")
    )


def _append_endpoint(base_url: str, suffix: str) -> str:
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        raise DailyChildEventProviderError("provider_base_url_is_empty")
    if base.endswith(suffix):
        # Already the full endpoint (a memory model typed with another path).
        return base
    if base.endswith("/v1"):
        return f"{base}{suffix}"
    return f"{base}/v1{suffix}"


def _ollama_generate_url(base_url: str) -> str:
    parsed = urllib.parse.urlsplit(str(base_url or "").strip())
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3].rstrip("/")
    if path.endswith("/api"):
        path = f"{path}/generate"
    else:
        path = f"{path}/api/generate"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _metadata(settings: DailyChildEventGenerationConfig) -> dict[str, Any]:
    return {
        "llm_provider": settings.llm_provider,
        "model": settings.model,
        "base_url": _safe_base_url(settings.base_url),
        "temperature": settings.temperature,
        "max_output_tokens": settings.max_output_tokens,
        "timeout_seconds": settings.timeout_seconds,
        "options": {
            "top_p": settings.top_p,
            "top_k": settings.top_k,
            "presence_penalty": settings.presence_penalty,
            "num_ctx": settings.num_ctx,
        },
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8", newline="\n")


def _write_request_metadata(
    run_dir: Path,
    settings: DailyChildEventGenerationConfig,
    schema: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    metadata = _metadata(settings)
    metadata.update(
        {
            "prompt_version": "v2.3-neutral",
            "format": schema,
            "request_kind": "daily_child_event_generation",
        }
    )
    # Keep the request shape useful for diagnosis while never writing the API
    # key or authorization headers to disk.
    metadata["request_payload"] = {
        key: value
        for key, value in payload.items()
        if key not in {"headers", "llm_api_key", "api_key"}
    }
    _write_json(run_dir / "request_metadata.json", metadata)


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    response_path: Path,
    proxy_url: str | None = None,
) -> dict[str, Any]:
    # Same object for every host except the official Anthropic and OpenAI APIs.
    payload = official_request_fields(payload, url)
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        if proxy_url:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
            )
            response_context = opener.open(request, timeout=timeout)
        elif urllib.parse.urlsplit(url).hostname == "api.deepseek.com":
            # Official DeepSeek defaults to a direct connection, even when
            # Windows or the process environment advertises a system proxy.
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            response_context = opener.open(request, timeout=timeout)
        else:
            response_context = urllib.request.urlopen(request, timeout=timeout)
        with response_context as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        error = DailyChildEventProviderError(f"provider_http_error:{exc.code}")
        error.provider_message = _http_error_message(exc)
        raise error from exc
    except (
        urllib.error.URLError,
        http.client.IncompleteRead,
        TimeoutError,
        OSError,
    ) as exc:
        raise DailyChildEventProviderError(
            f"provider_connection_error:{type(exc).__name__}"
        ) from exc
    if not raw.strip():
        raise DailyChildEventProviderError("provider_empty_response")
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DailyChildEventProviderError("provider_response_not_json") from exc
    if not isinstance(value, dict):
        raise DailyChildEventProviderError("provider_response_root_not_object")
    record_model_call(
        url, payload.get("model"), usage=value.get("usage"),
        request_chars=len(request.data), response_chars=len(raw), function=MEMORY,
    )
    _write_json(response_path, value)
    return value


def _http_error_message(exc: urllib.error.HTTPError) -> str:
    """What the service wrote about the error: its reply only, never our request."""

    try:
        return provider_error_message(exc.read(MAX_BODY_BYTES))
    except Exception:
        return ""
    finally:
        with contextlib.suppress(Exception):
            exc.close()


def _check_openai_finish_reason(value: dict[str, Any]) -> None:
    choices = value.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return
    reason = choices[0].get("finish_reason")
    if isinstance(reason, str) and reason.strip().casefold() in _TRUNCATED_FINISH_REASONS:
        raise DailyChildEventProviderError("provider_output_truncated")


def _check_claude_stop_reason(value: dict[str, Any]) -> None:
    reason = value.get("stop_reason")
    if isinstance(reason, str) and reason.strip().casefold() == "max_tokens":
        raise DailyChildEventProviderError("provider_output_truncated")


def _text_from_openai_response(value: dict[str, Any]) -> str:
    choices = value.get("choices")
    if not isinstance(choices, list) or not choices:
        raise DailyChildEventProviderError("provider_choices_missing")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise DailyChildEventProviderError("provider_message_missing")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        fragments = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        return "".join(fragments)
    raise DailyChildEventProviderError("provider_content_missing")


def _text_from_claude_response(value: dict[str, Any]) -> str:
    content = value.get("content")
    if not isinstance(content, list):
        raise DailyChildEventProviderError("provider_content_missing")
    fragments = [
        item.get("text", "")
        for item in content
        if isinstance(item, dict)
        and item.get("type") == "text"
        and isinstance(item.get("text"), str)
    ]
    return "".join(fragments)


def _ollama_keep_alive(value: float) -> int | str:
    if value < 0:
        return -1
    return f"{int(value)}s"


def _generate_with_ollama(
    memory_day: str,
    system_prompt: str,
    task_prompt: str,
    run_dir: Path,
    settings: DailyChildEventGenerationConfig,
    schema: dict[str, Any],
    *,
    think: bool | str = False,
) -> DailyChildEventGenerationResult:
    """One streamed ``/api/generate`` call.

    ``think`` goes into the request as given. With thinking on, Ollama sends its
    thinking in a separate ``thinking`` field in the stream, which is kept in ``response.stream.jsonl`` but never becomes
    part of the answer text (only the ``response`` pieces do).
    """
    options = {
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "top_k": settings.top_k,
        "presence_penalty": settings.presence_penalty,
        "num_ctx": settings.num_ctx,
        "num_predict": settings.max_output_tokens,
    }
    payload = {
        "model": settings.model,
        "system": system_prompt,
        "prompt": task_prompt,
        "stream": True,
        "think": think,
        "keep_alive": _ollama_keep_alive(settings.keep_alive),
        "format": schema,
        "options": options,
    }
    _write_request_metadata(run_dir, settings, schema, payload)
    request = urllib.request.Request(
        _ollama_generate_url(settings.base_url),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    fragments: list[str] = []
    final_chunk: dict[str, Any] | None = None
    stream_path = run_dir / "response.stream.jsonl"
    # The last ``_LOOP_WINDOW`` characters and the running total of each channel (loop brake).
    tails = {"thinking": "", "response": ""}
    totals = {"thinking": 0, "response": 0}
    pieces = 0
    if _deadline_passed():
        raise DailyChildEventProviderError(DEADLINE_ERROR)
    _check_ollama_stop()
    try:
        with (
            _open_ollama(
                request, timeout=settings.timeout_seconds
            ) as response,
            stream_path.open("w", encoding="utf-8", newline="") as stream,
        ):
            for raw_line in response:
                _check_ollama_stop()
                if _deadline_passed():
                    raise DailyChildEventProviderError(DEADLINE_ERROR)
                line = raw_line.decode("utf-8", errors="strict").strip()
                if not line:
                    continue
                stream.write(line + "\n")
                stream.flush()
                pieces += 1
                chunk = json.loads(line)
                if "error" in chunk:
                    raise DailyChildEventProviderError(
                        "ollama_stream_error:provider_returned_error"
                    )
                thought = chunk.get("thinking")
                if think is False and isinstance(thought, str) and thought.strip():
                    # The request says think=false.  A model that thinks anyway would
                    # burn the whole timeout at local speed: stop at the first word
                    # (the chunk is already in response.stream.jsonl as evidence).
                    raise DailyChildEventProviderError("ollama_thinking_not_disabled")
                fragment = chunk.get("response")
                if isinstance(fragment, str):
                    fragments.append(fragment)
                for channel, piece in (("thinking", thought), ("response", fragment)):
                    if not isinstance(piece, str) or not piece:
                        continue
                    totals[channel] += len(piece)
                    tails[channel] = (tails[channel] + piece)[-_LOOP_WINDOW:]
                    unit = repeating_tail(tails[channel])
                    if unit is not None:
                        # What the stream file holds up to here is the evidence; the call
                        # fails like any other call that gave no usable answer.
                        _write_json(
                            run_dir / "loop_brake.json",
                            {
                                "error": LOOP_ERROR,
                                "channel": channel,
                                "unit": unit,
                                "min_repeats": LOOP_MIN_REPEATS,
                                "stream_pieces": pieces,
                                "characters_so_far": dict(totals),
                            },
                        )
                        raise DailyChildEventProviderError(LOOP_ERROR)
                if chunk.get("done") is True:
                    final_chunk = chunk
    except urllib.error.HTTPError as exc:
        raise DailyChildEventProviderError(f"provider_http_error:{exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DailyChildEventProviderError(
            f"provider_connection_error:{type(exc).__name__}"
        ) from exc
    finally:
        if settings.unload_at_exit:
            _try_unload_ollama(settings)
    if final_chunk is None:
        raise DailyChildEventProviderError("ollama_stream_incomplete")
    if final_chunk.get("done_reason") == "length":
        raise DailyChildEventProviderError("ollama_output_truncated")
    text = "".join(fragments)
    if not text.strip():
        raise DailyChildEventProviderError("provider_empty_response")
    _write_text(run_dir / "response.txt", text)
    _write_json(run_dir / "final_chunk.json", final_chunk)
    return DailyChildEventGenerationResult(text=text, metadata=_metadata(settings))


def _try_unload_ollama(settings: DailyChildEventGenerationConfig) -> None:
    payload = {
        "model": settings.model,
        "prompt": "",
        "keep_alive": 0,
        "stream": False,
    }
    request = urllib.request.Request(
        _ollama_generate_url(settings.base_url),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _open_ollama(request, timeout=min(settings.timeout_seconds, 10)):
            pass
    except Exception:
        # Unloading is cleanup only.  It must never replace a generation
        # result or turn a successful publication into a failed one.
        return


def _generate_with_openai_compatible(
    memory_day: str,
    system_prompt: str,
    task_prompt: str,
    run_dir: Path,
    settings: DailyChildEventGenerationConfig,
    schema: dict[str, Any],
    *,
    think: bool = False,
) -> DailyChildEventGenerationResult:
    del memory_day
    payload = {
        "model": settings.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task_prompt},
        ],
        "temperature": settings.temperature,
        "max_tokens": settings.max_output_tokens,
        "response_format": {"type": "json_object"},
    }
    payload.update(deepseek_request_fields(settings.model, settings.base_url))
    if think and "thinking" in payload:
        payload["thinking"] = {"type": "enabled"}
        payload["max_tokens"] = max(
            payload["max_tokens"], _DEEPSEEK_THINKING_MIN_OUTPUT_TOKENS
        )
    _write_request_metadata(run_dir, settings, schema, payload)
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.llm_api_key}",
    }
    if settings.organization_id:
        headers["OpenAI-Organization"] = settings.organization_id
    if settings.project_id:
        headers["OpenAI-Project"] = settings.project_id
    value = _post_json(
        _append_endpoint(settings.base_url, "/chat/completions"),
        payload,
        headers,
        settings.timeout_seconds,
        run_dir / "response.json",
        proxy_url=settings.proxy_url,
    )
    _check_openai_finish_reason(value)
    text = _text_from_openai_response(value)
    if not text.strip():
        raise DailyChildEventProviderError("provider_empty_response")
    _write_text(run_dir / "response.txt", text)
    return DailyChildEventGenerationResult(text=text, metadata=_metadata(settings))


def _generate_with_claude(
    memory_day: str,
    system_prompt: str,
    task_prompt: str,
    run_dir: Path,
    settings: DailyChildEventGenerationConfig,
    schema: dict[str, Any],
) -> DailyChildEventGenerationResult:
    del memory_day
    payload = {
        "model": settings.model,
        "system": system_prompt,
        "messages": [{"role": "user", "content": task_prompt}],
        "temperature": settings.temperature,
        "max_tokens": settings.max_output_tokens,
    }
    _write_request_metadata(run_dir, settings, schema, payload)
    headers = {
        "Content-Type": "application/json",
        "x-api-key": settings.llm_api_key,
        "anthropic-version": "2023-06-01",
    }
    value = _post_json(
        _append_endpoint(settings.base_url, "/messages"),
        payload,
        headers,
        settings.timeout_seconds,
        run_dir / "response.json",
        proxy_url=settings.proxy_url,
    )
    _check_claude_stop_reason(value)
    text = _text_from_claude_response(value)
    if not text.strip():
        raise DailyChildEventProviderError("provider_empty_response")
    _write_text(run_dir / "response.txt", text)
    return DailyChildEventGenerationResult(text=text, metadata=_metadata(settings))


def generate_with_provider(
    memory_day: str,
    system_prompt: str,
    task_prompt: str,
    run_dir: Path,
    settings: DailyChildEventGenerationConfig,
    schema: dict[str, Any],
    *,
    think: bool = False,
) -> DailyChildEventGenerationResult:
    """Call the selected provider exactly once and return untrusted text."""

    check_writer_route(settings)
    if _local_ollama.get() is not None and settings.llm_provider != "ollama_llm":
        raise DailyChildEventProviderError("local_ollama_provider_required")
    if settings.llm_provider == "deepseek_llm":
        deepseek = load_deepseek_llm_settings()
        if deepseek is not None:
            updates = {}
            settings_key = deepseek.get("llm_api_key")
            if not is_usable_api_key(settings.llm_api_key) and is_usable_api_key(
                settings_key
            ):
                updates["llm_api_key"] = settings_key
            for name in ("proxy_url", "base_url", "model"):
                if not str(getattr(settings, name) or "").strip() and deepseek.get(name):
                    updates[name] = deepseek[name]
            settings = settings.model_copy(update=updates)

    try:
        if settings.llm_provider != "ollama_llm" and not may_send_request(
            settings.base_url, settings.llm_api_key
        ):
            logger.warning("[记忆整理] 每日事件或提起说法没有能用的钥匙，这次不写")
            raise DailyChildEventProviderError("api_key_missing")
        if settings.llm_provider == "ollama_llm":
            return _generate_with_ollama(
                memory_day, system_prompt, task_prompt, run_dir, settings, schema, think=think
            )
        if settings.llm_provider == "claude_llm":
            return _generate_with_claude(
                memory_day, system_prompt, task_prompt, run_dir, settings, schema
            )
        if settings.llm_provider in {
            "lmstudio_llm",
            "openai_compatible_llm",
            "openai_llm",
            "gemini_llm",
            "zhipu_llm",
            "deepseek_llm",
            "groq_llm",
            "mistral_llm",
        }:
            return _generate_with_openai_compatible(
                memory_day, system_prompt, task_prompt, run_dir, settings, schema, think=think
            )
    except DailyChildEventProviderError as exc:
        exc.memory_provider = settings.llm_provider
        raise
    raise DailyChildEventProviderError(
        f"unsupported_daily_child_event_provider:{settings.llm_provider}"
    )
