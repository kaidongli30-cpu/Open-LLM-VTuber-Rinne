"""Local-only, write-only-secret settings messages.

Network checks run only for explicit settings test requests. Reading
configuration never substitutes environment values in the text to be saved.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from urllib.parse import urlsplit

from loguru import logger
import requests

from .config_manager import utils as config_utils
from .data_paths import config_path
from .config_manager.agent import MediaAnalysisConfig, OpenAIOfficialRouteConfig
from .config_manager.layer2_memory import Layer2MemoryGenerationConfig
from .memory.daily_child_event_providers import load_daily_child_event_settings
from .memory.diary_three_step import three_step_available
from .memory.diary_three_step_inputs import MODEL as FLASH_DIARY_MODEL
from .memory.memory_llm_fallback import (
    DEEPSEEK_HOST,
    MEMORY_JOBS,
    OFFICIAL_ANTHROPIC_HOST,
    memory_model_override_from_section,
    memory_models_section,
    normalize_memory_base_url,
    official_host,
)
from .official_route.google_route import (
    DEFAULT_BASE_URL,
    MODEL_EFFORTS,
    REASONING_EFFORTS,
    UNLISTED_MODEL_EFFORTS,
    filled_value,
)
from .official_route.model_profiles import (
    MODEL_PROFILES,
    OPENAI_MODEL_PROFILES,
    configuration_issue,
)
from .official_route.record_storage import process_lock
from .reply_language import REPLY_LANGUAGES, normalize_reply_language
from .settings_yaml import parse, replace_value
from .listen_together import autostart, runtime as listening
from .listen_together.switch import available as listening_available
from .listen_together.switch import consent as listening_consent
from .listen_together.switch import music_folder
from .mcpp.server_names import search_enabled, set_search_enabled
from .usage_today import _key
from .video_analysis import resolve_gemini_connection, media_settings

AGENT = ("character_config", "agent_config")
BMA = AGENT + ("agent_settings", "basic_memory_agent")
LLMS = AGENT + ("llm_configs",)
OFFICIAL = BMA + ("official_route",)
MEDIA = AGENT + ("media_analysis",)
PATHS = {
    "reply_language": ("character_config", "reply_language"),
    "deepseek_key": LLMS + ("deepseek_llm", "llm_api_key"),
    "relay_key": LLMS + ("openai_compatible_llm", "llm_api_key"),
    "gemini_key": MEDIA + ("api_key",),
    "llm_provider": BMA + ("llm_provider",),
    "search_enabled": BMA + ("mcp_enabled_servers",),
    "cny_line": BMA + ("usage_today", "cny_reminder_line"),
    "usd_line": BMA + ("usage_today", "usd_reminder_line"),
    "relay_base_url": LLMS + ("openai_compatible_llm", "base_url"),
    "relay_model": LLMS + ("openai_compatible_llm", "model"),
    "anthropic_model": OFFICIAL + ("model",),
    "anthropic_thinking": OFFICIAL + ("thinking",),
    "anthropic_effort": OFFICIAL + ("effort",),
    "openai_model": OFFICIAL + ("openai", "model"),
    "openai_effort": OFFICIAL + ("openai", "effort"),
    # The Google chat route; gemini_key above is the separate video-watching one.
    "google_key": LLMS + ("gemini_llm", "llm_api_key"),
    "google_model": LLMS + ("gemini_llm", "model"),
    "google_effort": LLMS + ("gemini_llm", "reasoning_effort"),
    "media_enabled": MEDIA + ("enabled",),
    "listen_enabled": MEDIA + ("listen_enabled",),
    "own_calendar_enabled": BMA + ("own_calendar_enabled",),
    "gemini_base_url": MEDIA + ("base_url",),
    "gemini_model": MEDIA + ("model",),
}
# MON-134: each memory job's own model. These parents may be missing (no
# migration), so saving one creates them.
MEMORY_MODELS = ("character_config", "memory_models")
for _job in MEMORY_JOBS:
    PATHS["memory_" + _job + "_base_url"] = MEMORY_MODELS + (_job, "base_url")
    PATHS["memory_" + _job + "_key"] = MEMORY_MODELS + (_job, "api_key")
    PATHS["memory_" + _job + "_model"] = MEMORY_MODELS + (_job, "model")
del _job
MEMORY_TARGETS = {"memory_" + job: job for job in MEMORY_JOBS}
ANTHROPIC_VERSION = "2023-06-01"
FORWARD_HEADERS = {
    "forwarded",
    "x-forwarded-for",
    "x-real-ip",
    "cf-connecting-ip",
    "true-client-ip",
    "x-forwarded-host",
}
_VALIDATION_LOCK = threading.Lock()


class SettingsError(Exception):
    def __init__(self, code, field=None):
        self.code = code
        self.field = field if field in PATHS or field == "route" else None
        super().__init__(code)


def _get(data, path, default=None):
    for key in path:
        if not isinstance(data, dict) or key not in data:
            return default
        data = data[key]
    return data


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _resolved(value):
    if not isinstance(value, str):
        return ""
    return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m[1], ""), value)


def _metadata(value, *, expand=True):
    value = _key(_resolved(value) if expand else value)
    result = {"filled": bool(value)}
    if len(value) >= 12:
        result["last4"] = value[-4:]
    return result


def _official_filled(name):
    if os.environ.get(name):
        return True
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                return bool(winreg.QueryValueEx(key, name)[0])
        except (OSError, ImportError):
            pass
    return False


def _gemini_ready(media) -> bool:
    """An address and a key, Google's own or a relay's."""

    media = media if isinstance(media, dict) else {}
    return resolve_gemini_connection(media).status == "ok"


def _gemini_key(data):
    media = _get(data, MEDIA, {})
    return resolve_gemini_connection(media if isinstance(media, dict) else {}).api_key


def _host(url):
    try:
        return (urlsplit(str(url or "")).hostname or "").casefold()
    except ValueError:
        return ""


def _diary_default_settings(conf_path):
    """The diary writer's default model, resolved the way the writer does."""
    import diary_generator  # project-root module; the server runs from there

    return diary_generator.default_llm_settings(conf_path=conf_path)


def _memory_official(section):
    """An official API host, or an Anthropic official key, in a job's fields."""
    if not isinstance(section, dict):
        return False
    if official_host(normalize_memory_base_url(section.get("base_url"))):
        return True
    return _key(_resolved(section.get("api_key", ""))).startswith("sk-ant-")


def _model_name(value):
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 200
        or any(c.isspace() or ord(c) < 32 for c in value)
    ):
        raise ValueError("invalid_model")
    return value


def _listed_models(response):
    """Model names in a /models reply, or None when it lists none we can read."""
    try:
        body = response.json()
    except ValueError:
        return None
    items = body.get("data", body.get("models")) if isinstance(body, dict) else body
    if not isinstance(items, list):
        return None
    names = set()
    for item in items:
        values = (
            [item]
            if isinstance(item, str)
            else [item.get(name) for name in ("id", "name", "model")]
            if isinstance(item, dict)
            else []
        )
        for value in values:
            if isinstance(value, str) and value:
                names.add(value)
                names.add(value.removeprefix("models/"))
    return names or None


def _model_listed(model, names):
    # A dated id such as claude-sonnet-4-5-20250929 also answers its alias.
    dated = re.compile(re.escape(model) + r"-\d{8}")
    return model in names or any(dated.fullmatch(name) for name in names)


def _test_memory_model(config_data, job, key, base_url, model):
    section = _get(config_data, MEMORY_MODELS + (job,), {})
    section = section if isinstance(section, dict) else {}
    secret = _clean_key(key) or _key(_resolved(section.get("api_key", "")))
    base = normalize_memory_base_url(
        _url(base_url if base_url is not None else section.get("base_url") or "")
    )
    model = _model_name(model if model is not None else section.get("model") or "")
    headers = {}
    params = None
    if _host(base) == OFFICIAL_ANTHROPIC_HOST:
        headers["anthropic-version"] = ANTHROPIC_VERSION
        if secret:
            headers["x-api-key"] = secret
        params = {"limit": 1000}
    elif secret:
        headers["Authorization"] = "Bearer " + secret
    response = requests.get(
        base + "/models",
        headers=headers,
        params=params,
        timeout=(5, 10),
        allow_redirects=False,
    )
    try:
        if response.status_code in {401, 403}:
            return "invalid_key"
        if response.status_code != 200:
            return "error"
        names = _listed_models(response)
        if names is None or _model_listed(model, names):
            return "ok"
        return "model_missing"
    finally:
        response.close()


def _test_google(config_data, key, model):
    """List Google's models with the chat route's key. Free of charge."""
    section = _get(config_data, LLMS + ("gemini_llm",), {})
    section = section if isinstance(section, dict) else {}
    secret = _clean_key(key) or filled_value(
        _resolved(section.get("llm_api_key", ""))
    )
    if not secret:
        return "invalid_key"
    base = _url(str(section.get("base_url") or "").strip() or DEFAULT_BASE_URL)
    model = filled_value(model if model is not None else section.get("model"))
    kwargs = dict(
        headers={"Authorization": "Bearer " + secret},
        timeout=(5, 10),
        allow_redirects=False,
    )
    if section.get("proxy_url"):
        proxy = section["proxy_url"]
        kwargs["proxies"] = {"http": proxy, "https": proxy}
    response = requests.get(base + "/models", **kwargs)
    try:
        # Google answers a wrong key with 400 as well as 401 and 403.
        if response.status_code in {400, 401, 403}:
            return "invalid_key"
        if response.status_code != 200:
            return "error"
        names = _listed_models(response)
        if not model or names is None or model.removeprefix("models/") in names:
            return "ok"
        return "model_missing"
    finally:
        response.close()


def _url(value):
    if not isinstance(value, str) or any(c.isspace() or ord(c) < 32 for c in value):
        raise ValueError("invalid_url")
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"https", "http"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or "?" in value
        or "#" in value
        or "\\" in value
        or (
            parsed.scheme == "http"
            and parsed.hostname not in {"127.0.0.1", "localhost"}
        )
    ):
        raise ValueError("invalid_url")
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError("invalid_port")
    return value.rstrip("/")


def _gemini_settings_url(value):
    """Validate the literal address sent by Settings before resolving the draft."""
    if not isinstance(value, str):
        raise ValueError("https_address_required")
    address = value.strip()
    if not address.lower().startswith("https://") or "${" in address:
        raise ValueError("https_address_required")
    _url(address)
    return address


def _authority(value, *, ipv6=True, port_required=False):
    names = (
        r"(?:127\.0\.0\.1|localhost|\[::1\])" if ipv6 else r"(?:127\.0\.0\.1|localhost)"
    )
    match = re.fullmatch(names + r"(?::([0-9]{1,5}))?", value, re.IGNORECASE)
    return bool(
        match
        and (match[1] is not None or not port_required)
        and (match[1] is None or 1 <= int(match[1]) <= 65535)
    )


def _header_items(websocket):
    headers = websocket.headers
    raw = getattr(headers, "raw", None)
    return (
        [(k.decode("latin1").lower(), v.decode("latin1")) for k, v in raw]
        if raw is not None
        else [(k.lower(), v) for k, v in headers.items()]
    )


def local_refusal_reason(websocket, *, enable_proxy=False):
    """Return only a fixed category, using the same admission rules as before."""
    if enable_proxy:
        return "proxy"
    peer = getattr(websocket, "client", None)
    ip = getattr(peer, "host", None)
    if ip not in {"127.0.0.1", "::1", "::ffff:127.0.0.1"}:
        return "peer"
    items = _header_items(websocket)
    if any(k in FORWARD_HEADERS for k, _ in items):
        return "forwarded"
    hosts = [v for k, v in items if k == "host"]
    origins = [v for k, v in items if k == "origin"]
    if len(hosts) != 1 or not _authority(hosts[0]):
        return "host"
    if len(origins) > 1:
        return "origin"
    if not origins or origins[0] == "file://":
        return None
    if origins[0].startswith("http://") and _authority(
        origins[0][7:], ipv6=False, port_required=True
    ):
        return None
    return "origin"


def is_local(websocket, *, enable_proxy=False):
    return local_refusal_reason(websocket, enable_proxy=enable_proxy) is None


def _log_origin(websocket):
    """Bound untrusted Origin text and prevent control-character log injection."""
    try:
        origins = [v for k, v in _header_items(websocket) if k == "origin"]
        if not origins:
            return "none"
        if len(origins) > 1:
            return "multiple"
        return "".join(c if " " <= c <= "~" else "?" for c in origins[0][:80])
    except Exception:
        return "?"


def log_settings_refusal(websocket, code, *, field=None, reason=None):
    if code == "not_local":
        logger.warning(
            "[设置] refused code=not_local reason={} origin={}",
            reason,
            _log_origin(websocket),
        )
    elif field in PATHS or field == "route":
        logger.warning("[设置] refused code={} field={}", code, field)
    else:
        logger.warning("[设置] refused code={}", code)


class _QuietValidationLogger:
    # validate_config must never send an input-bearing validation exception to a
    # sink, including if its diagnostic format changes later. This is synchronous
    # and restored before yielding to another coroutine.
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@contextmanager
def _quiet_validation():
    with _VALIDATION_LOCK:
        previous = config_utils.logger
        config_utils.logger = _QuietValidationLogger()
        try:
            yield
        finally:
            config_utils.logger = previous


def test_key(
    config_data: dict,
    target: str,
    key: str = "",
    base_url: str | None = None,
    model: str | None = None,
) -> str:
    """Explicit free GET only; return a safe status. Does not read conf.yaml.

    Parent step 14 may call this synchronously with an in-memory raw YAML dict.
    Empty key uses the stored key; base_url only overrides the relay endpoint
    or a memory job's endpoint; model is only checked for a memory job, whose
    reply may also be ``model_missing``.
    """
    try:
        if target in MEMORY_TARGETS:
            return _test_memory_model(
                config_data, MEMORY_TARGETS[target], key, base_url, model
            )
        if target == "google":
            return _test_google(config_data, key, model)
        if target not in {"deepseek", "relay"}:
            raise SettingsError("invalid_value")
        key = _clean_key(key)
        provider = "deepseek_llm" if target == "deepseek" else "openai_compatible_llm"
        settings = _get(config_data, LLMS + (provider,), {})
        secret = key or _key(_resolved(settings.get("llm_api_key", "")))
        if not secret:
            return "invalid_key"
        url = _url(
            settings.get("base_url", "https://api.deepseek.com")
            if target == "deepseek"
            else base_url
            if base_url is not None
            else settings.get("base_url", "")
        )
        if target == "deepseek" and urlsplit(url).hostname != "api.deepseek.com":
            raise SettingsError("invalid_value", "relay_base_url")
        proxy = settings.get("proxy_url") if target == "deepseek" else None
        kwargs = dict(
            headers={"Authorization": "Bearer " + secret},
            timeout=(5, 10),
            allow_redirects=False,
        )
        # Explicitly disable inherited proxies for DeepSeek, as its runtime does.
        if target == "deepseek":
            kwargs["proxies"] = {"http": proxy or "", "https": proxy or ""}
        response = requests.get(url + "/models", **kwargs)
        try:
            if response.status_code == 200:
                return "ok"
            return "invalid_key" if response.status_code in {401, 403} else "error"
        finally:
            response.close()
    except requests.Timeout:
        return "timeout"
    except requests.ConnectionError:
        return "unreachable"
    except Exception as exc:
        logger.warning("[设置] test error type={}", type(exc).__name__)
        return "error"


def _clean_key(value):
    if not isinstance(value, str):
        raise ValueError("invalid_key")
    value = value.strip()
    if len(value) > 512 or any(
        c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value
    ):
        raise ValueError("invalid_key")
    return value


class SettingsAPI:
    def __init__(
        self,
        conf_path=None,
        *,
        startup_revision=None,
        enable_proxy=False,
        diary_defaults=None,
    ):
        self.path = config_path() if conf_path is None else Path(conf_path)
        self.startup_revision = startup_revision
        self.enable_proxy = enable_proxy
        # Callable(conf_path) -> MemoryLLMSettings; None = the diary writer's.
        self.diary_defaults = diary_defaults

    @classmethod
    def at_startup(cls, conf_path=None, *, enable_proxy=False):
        conf_path = config_path() if conf_path is None else Path(conf_path)
        try:
            revision = _digest(Path(conf_path).read_bytes())
        except OSError as exc:
            logger.warning("[设置] startup error type={}", type(exc).__name__)
            revision = None
        return cls(conf_path, startup_revision=revision, enable_proxy=enable_proxy)

    def _read(self):
        raw = self.path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
            raise SettingsError("validation_failed")
        data, _ = parse(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise SettingsError("validation_failed")
        return raw, data

    async def _test_video_connection(self, data, message):
        from .watch_together.diagnostics import check_gemini
        from .watch_together.perception import GeminiClient

        media = _get(data, MEDIA, {})
        if not isinstance(media, dict):
            media = {}
        try:
            address = _gemini_settings_url(message["base_url"])
        except ValueError:
            return "https_address_required"
        try:
            key = _clean_key(message.get("key", ""))
        except ValueError:
            return "invalid_key"
        model = message["model"]
        if not isinstance(model, str):
            return "model_missing"

        connection = resolve_gemini_connection(
            media, draft={"base_url": address, "model": model, "api_key": key},
        )
        if connection.status == "invalid_url":
            return "https_address_required"
        if connection.status != "ok":
            return connection.status
        settings = media_settings(media, connection)
        return await check_gemini(GeminiClient(settings), settings.model)

    async def handle(self, websocket, context, message):
        """Own every exception, including send failures; never escape to generic logs."""
        refusal_reason = None
        try:
            refusal_reason = local_refusal_reason(
                websocket, enable_proxy=self.enable_proxy
            )
            if refusal_reason is not None:
                raise SettingsError("not_local")
            raw, data = self._read()
            if _get(data, ("system_config", "enable_proxy"), False):
                refusal_reason = "proxy"
                raise SettingsError("not_local")
            runtime = getattr(
                getattr(context, "agent_engine", None), "_official_route_runtime", None
            )
            kind = message.get("type")
            if kind == "settings-read":
                reply = await self._snapshot(raw, data, runtime)
            elif kind == "settings-test-key":
                target = message.get("target")
                if target == "gemini":
                    if "base_url" not in message or "model" not in message:
                        raise SettingsError("invalid_value")
                    status = await self._test_video_connection(data, message)
                else:
                    if (
                        target not in {"deepseek", "relay", "google"}
                        and target not in MEMORY_TARGETS
                    ):
                        raise SettingsError("invalid_value")
                    if target in MEMORY_TARGETS:
                        self._check_memory_test(data, target, message)
                    try:
                        _clean_key(message.get("key", ""))
                        if target == "relay" and message.get("base_url") is not None:
                            _url(message["base_url"])
                    except (TypeError, ValueError):
                        raise SettingsError("invalid_value") from None
                    status = await asyncio.to_thread(
                        test_key,
                        data,
                        target,
                        message.get("key", ""),
                        message.get("base_url"),
                        message.get("model")
                        if target in MEMORY_TARGETS or target == "google"
                        else None,
                    )
                reply = {
                    "type": "settings-test-result",
                    "target": target,
                    "status": status,
                }
                logger.info("[设置] test status={}", status)
            elif kind == "settings-save":
                reply = await self._save(message, runtime)
            else:
                raise SettingsError("invalid_value")
        except SettingsError as exc:
            reply = {"type": "settings-error", "code": exc.code, "field": exc.field}
            log_settings_refusal(
                websocket, exc.code, field=exc.field, reason=refusal_reason
            )
        except Exception as exc:
            reply = {"type": "settings-error", "code": "write_failed", "field": None}
            logger.warning("[设置] error type={}", type(exc).__name__)
        try:
            await websocket.send_text(
                json.dumps(reply, ensure_ascii=False, allow_nan=False)
            )
        except Exception as exc:
            logger.warning("[设置] send error type={}", type(exc).__name__)

    def _check_memory_test(self, data, target, message):
        """Refuse a memory-job test with its field, before any network use."""
        section = _get(data, MEMORY_MODELS + (MEMORY_TARGETS[target],), {})
        section = section if isinstance(section, dict) else {}
        for name, check in (
            ("key", _clean_key),
            ("base_url", _url),
            ("model", _model_name),
        ):
            field = target + "_" + name
            value = message.get(name, "" if name == "key" else None)
            if name != "key":
                if value is None:
                    # Not in the form: test the saved value as it is.
                    value = section.get(name)
                    if not isinstance(value, str) or not value.strip():
                        raise SettingsError("memory_incomplete", field)
                    continue
                if value == "":
                    raise SettingsError("memory_incomplete", field)
            try:
                check(value)
            except (TypeError, ValueError):
                raise SettingsError("invalid_value", field) from None

    def _memory_models(self, data):
        """Per memory job: where its model comes from now, and the model."""
        states = {}
        for job in MEMORY_JOBS:
            try:
                states[job] = self._memory_state(data, job, states)
            except Exception as exc:
                logger.warning(
                    "[设置] memory status error job={} type={}",
                    job,
                    type(exc).__name__,
                )
                states[job] = {"source": "default", "model": None, "official": False}
        return states

    def _memory_state(self, data, job, earlier):
        section = memory_models_section(data, job)
        official = _memory_official(section)
        override = memory_model_override_from_section(section)
        if job == "events":
            from .memory.child_event_v24 import writer_settings

            settings = load_daily_child_event_settings(self.path)
            if not settings.enabled:
                return {"source": "off", "model": None, "official": official}
            writer = writer_settings(settings, self.path)
            deepseek = (
                writer.llm_provider == "deepseek_llm"
                or _host(writer.base_url) == DEEPSEEK_HOST
            )
            # A filled override wins over the default writer order.
            if override is not None:
                source = "custom"
            else:
                source = "deepseek" if deepseek else "default"
            return {"source": source, "model": writer.model, "official": official}
        if job == "diary" and three_step_available(self.path):
            return {
                "source": "default",
                "model": FLASH_DIARY_MODEL,
                "official": official,
            }
        if job == "layer2":
            raw = _get(data, ("character_config", "layer2_memory_generation"), {})
            switch = Layer2MemoryGenerationConfig.model_validate(
                dict(raw) if isinstance(raw, dict) else {}
            )
            if not switch.enabled:
                return {"source": "off", "model": None, "official": official}
        if override is not None:
            return {"source": "custom", "model": override.model, "official": official}
        if job == "compaction":
            # The compaction worker still uses the legacy diary writer's settings.
            if three_step_available(self.path):
                diary = self._legacy_diary_state(data)
            else:
                diary = earlier.get("diary") or {"source": "default", "model": None}
            source = "default" if diary["source"] == "custom" else diary["source"]
            return {"source": source, "model": diary["model"], "official": official}
        if job == "diary":
            return self._legacy_diary_state(data) | {"official": official}
        from .memory.layer2_runtime import layer2_has_key

        if not layer2_has_key(self.path, switch):
            return {"source": "nokey", "model": None, "official": official}
        provider = switch.provider_config_name
        provider_settings = _get(data, LLMS + (provider,), {})
        base_url = (
            provider_settings.get("base_url")
            if isinstance(provider_settings, dict)
            else None
        )
        deepseek = provider == "deepseek_llm" or _host(base_url) == DEEPSEEK_HOST
        return {
            "source": "deepseek" if deepseek else "default",
            "model": switch.model,
            "official": official,
        }

    def _legacy_diary_state(self, data):
        section = memory_models_section(data, "diary")
        override = memory_model_override_from_section(section)
        if override is not None:
            return {"source": "custom", "model": override.model}
        settings = (self.diary_defaults or _diary_default_settings)(self.path)
        if settings.source == "none":
            return {"source": "nokey", "model": None}
        deepseek = (
            settings.source == "deepseek_llm"
            or _host(settings.api_url) == DEEPSEEK_HOST
        )
        return {
            "source": "deepseek" if deepseek else "default",
            "model": settings.model,
        }

    async def _route(self, data, runtime):
        if not _get(data, OFFICIAL + ("enabled",), False):
            return None
        if runtime is None:
            raise SettingsError("write_failed", "route")
        return (await runtime.state.snapshot())["route"]

    async def _snapshot(self, raw, data, runtime):
        values = {
            field: _get(data, path)
            for field, path in PATHS.items()
            if not field.endswith("_key")
        }
        values["reply_language"] = normalize_reply_language(values["reply_language"])
        defaults = OpenAIOfficialRouteConfig()
        if _get(data, OFFICIAL + ("openai",)) is None:
            values["openai_model"] = defaults.model
            values["openai_effort"] = defaults.effort
        values["search_enabled"] = search_enabled(
            _get(data, PATHS["search_enabled"], []) or []
        )
        # Null hides the switch where listening together cannot work.
        listen = None
        if listening_available(Path.cwd()):
            listen = self._listen_state(data)
            values["listen_enabled"] = listen.pop("enabled")
        else:
            values["listen_enabled"] = None
        # An older file without the line is the same as off.
        values["own_calendar_enabled"] = values["own_calendar_enabled"] is True
        values["anthropic_thinking"] = bool(
            values["anthropic_thinking"]
            or getattr(
                MODEL_PROFILES.get(values["anthropic_model"]), "always_thinking", False
            )
        )
        keys = {
            name: _metadata(_get(data, PATHS[name + "_key"], ""))
            for name in ("deepseek", "relay")
        }
        keys["gemini"] = _metadata(_gemini_key(data), expand=False)
        # Template placeholder text counts as not filled in.
        keys["google"] = _metadata(
            filled_value(_resolved(_get(data, PATHS["google_key"], ""))), expand=False
        )
        values["google_model"] = filled_value(values["google_model"])
        if values["google_effort"] not in REASONING_EFFORTS:
            values["google_effort"] = None
        for job in MEMORY_JOBS:
            keys["memory_" + job] = _metadata(
                _get(data, PATHS["memory_" + job + "_key"], "")
            )
        keys["anthropic"] = {"filled": _official_filled("RINNE_OFFICIAL_ANTHROPIC_KEY")}
        keys["openai"] = {"filled": _official_filled("RINNE_OPENAI_API_KEY")}
        revision = _digest(raw)
        return {
            "type": "settings-snapshot",
            "revision": revision,
            "pending_restart": revision != self.startup_revision,
            "official_route_enabled": bool(_get(data, OFFICIAL + ("enabled",), False)),
            "use_mcpp": bool(_get(data, BMA + ("use_mcpp",), False)),
            "route": await self._route(data, runtime),
            "listen": listen,
            "values": values,
            "keys": keys,
            "memory_models": self._memory_models(data),
            "models": {
                "anthropic": [
                    {
                        "id": name,
                        "efforts": sorted(p.efforts),
                        "always_thinking": p.always_thinking,
                    }
                    for name, p in MODEL_PROFILES.items()
                ],
                "openai": [
                    {"id": name, "efforts": sorted(p.efforts)}
                    for name, p in OPENAI_MODEL_PROFILES.items()
                ],
                # Lowest first; "*" stands for a model name not listed here.
                "google": [
                    {"id": name, "efforts": list(efforts)}
                    for name, efforts in (
                        *MODEL_EFFORTS.items(),
                        ("*", UNLISTED_MODEL_EFFORTS),
                    )
                ],
            },
        }

    @staticmethod
    def _listen_enabled(data) -> bool:
        default = MediaAnalysisConfig.model_fields["listen_enabled"].default
        return _get(data, PATHS["listen_enabled"], default) is True

    def _listen_state(self, data) -> dict:
        """The box shows ticked only when the recorder may really run."""

        root = Path.cwd()
        hand = autostart.hand_managed()
        remembered = listening_consent(music_folder(root)).get("no_prompt") is True
        media = _get(data, MEDIA, {})
        return {
            "enabled": listening.allowed(self._listen_enabled(data), root),
            "consent_needed": not (hand or remembered),
            "gemini_ready": _gemini_ready(media),
        }

    def _check_listen(self, data, replacement, message) -> dict | None:
        """Turning listening on needs the user's Gemini and the pop-up's yes.

        Returns that yes (``None`` when nothing is being turned on).
        """

        root = Path.cwd()
        if message["changes"].get("listen_enabled") is not True:
            return None
        if autostart.hand_managed() or listening.allowed(
            self._listen_enabled(data), root
        ):
            return None
        candidate, _ = parse(replacement.decode("utf-8"))
        if not _gemini_ready(_get(candidate, MEDIA, {})):
            raise SettingsError("listen_needs_gemini", "listen_enabled")
        given = message.get("listen_consent")
        if isinstance(given, dict) and given.get("accepted") is True:
            return {
                "no_prompt": given.get("no_prompt") is True,
                "language": str(given.get("language", "")),
            }
        kept = listening_consent(music_folder(root))
        if kept.get("no_prompt") is True:
            return {"no_prompt": True, "language": kept.get("language", "")}
        raise SettingsError("listen_consent_required", "listen_enabled")

    async def _switch_listening(self, message, consent) -> bool | None:
        """Start or stop the recorder once conf.yaml is written.

        False when it was turned on but the recorder could not be started.
        """

        wanted = message["changes"].get("listen_enabled")
        root = Path.cwd()
        try:
            if consent is not None:
                return await asyncio.to_thread(
                    functools.partial(autostart.enable, root, **consent)
                )
            if wanted is False and not autostart.hand_managed():
                await listening.stop_all()
                await asyncio.to_thread(autostart.disable, root)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[设置] listening switch error type={}", type(exc).__name__)
            return False if consent is not None else None
        return None

    def _prepare(self, data, text, changes):
        if not isinstance(changes, dict) or any(
            k not in PATHS and k != "route" for k in changes
        ):
            raise SettingsError("invalid_value")
        official = bool(_get(data, OFFICIAL + ("enabled",), False))
        normalized = {}
        for field, value in changes.items():
            try:
                if field == "route":
                    if not official:
                        raise SettingsError("official_route_off", field)
                    if value not in ("anthropic", "openai", "google", "apinebula"):
                        raise ValueError("invalid_route")
                    continue
                if (
                    field.startswith(("anthropic_", "openai_", "google_"))
                    and not official
                ):
                    raise SettingsError("official_route_off", field)
                memory = field.startswith("memory_")
                # Require the actual source parent even for a blank/no-op key.
                # A memory job's missing parents are created on save instead.
                if not memory and not isinstance(_get(data, PATHS[field][:-1]), dict):
                    raise ValueError("missing_parent")
                if memory and (
                    value is None or (value == "" and not field.endswith("_key"))
                ):
                    # Clear (a key clears only with null). Nothing to clear =
                    # nothing written, so no empty section is created.
                    if _get(data, PATHS[field]) in (None, ""):
                        continue
                    value = ""
                elif field.endswith("_key"):
                    value = _clean_key(value)
                    if not value:
                        continue
                elif field in {
                    "search_enabled", "anthropic_thinking", "media_enabled", "listen_enabled",
                    "own_calendar_enabled",
                }:
                    if type(value) is not bool:
                        raise ValueError("invalid_boolean")
                    if (
                        field == "search_enabled"
                        and value
                        and not _get(data, BMA + ("use_mcpp",), False)
                    ):
                        raise ValueError("tools_disabled")
                elif field in {"cny_line", "usd_line"}:
                    if value in (None, ""):
                        value = None
                    elif (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or not 0 < value <= 100000
                    ):
                        raise ValueError("invalid_number")
                elif field == "gemini_base_url":
                    try:
                        value = _gemini_settings_url(value)
                    except ValueError:
                        raise SettingsError("https_address_required", field) from None
                elif field == "gemini_model":
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError("invalid_value")
                    value = value.strip()
                elif field.endswith("_base_url"):
                    value = _url(value)
                elif field.endswith("_effort"):
                    value = None if value == "" else value
                    if value is not None and not isinstance(value, str):
                        raise ValueError("invalid_effort")
                    if field == "google_effort" and value not in (
                        None,
                        *REASONING_EFFORTS,
                    ):
                        raise ValueError("invalid_effort")
                elif field.endswith("_model"):
                    _model_name(value)
                elif field == "llm_provider":
                    if official or value not in (
                        "deepseek_llm",
                        "openai_compatible_llm",
                    ):
                        raise ValueError("invalid_provider")
                elif field == "reply_language" and value not in REPLY_LANGUAGES:
                    raise ValueError("invalid_reply_language")
                text = replace_value(
                    text,
                    PATHS[field],
                    value,
                    search=field == "search_enabled",
                    # Their parents exist; this only keeps a new line above the
                    # next section's comments.
                    create_parents=memory
                    or field in ("listen_enabled", "google_effort", "own_calendar_enabled"),
                )
                normalized[field] = value
            except SettingsError:
                raise
            except Exception:
                raise SettingsError("invalid_value", field) from None
        draft = {
            PATHS[field][-1]: value
            for field, value in normalized.items() if field.startswith("gemini_")
        }
        if draft:
            media = _get(data, MEDIA, {})
            if "api_key" in draft and "base_url" not in draft:
                # A saved key needs its own saved address, even if a complete
                # legacy environment pair currently works.
                draft["base_url"] = media.get("base_url")
            connection = resolve_gemini_connection(media, draft=draft)
            if connection.status == "new_key_required":
                raise SettingsError("new_key_required", "gemini_key")
            if "base_url" in draft:
                if connection.status == "invalid_url":
                    code = "https_address_required" if "gemini_base_url" in normalized else "invalid_value"
                    raise SettingsError(code, "gemini_base_url")
            if "api_key" in draft and not connection.api_key:
                raise SettingsError("invalid_value", "gemini_key")
            if "model" in draft:
                try:
                    _model_name(connection.model)
                except ValueError:
                    raise SettingsError("invalid_value", "gemini_model") from None
        candidate, _ = parse(text)
        for field, value in normalized.items():
            actual = _get(candidate, PATHS[field])
            if field == "search_enabled":
                old = _get(data, PATHS[field], [])
                expected = set_search_enabled(old, value)
            else:
                expected = value
            if actual != expected:
                raise SettingsError("validation_failed", field)
        for job in MEMORY_JOBS:
            prefix = "memory_" + job + "_"
            if not any(field.startswith(prefix) for field in changes):
                continue
            # Base URL and model take effect together: both filled or both empty.
            section = _get(candidate, MEMORY_MODELS + (job,))
            section = section if isinstance(section, dict) else {}
            filled = {
                name: isinstance(section.get(name), str)
                and bool(section.get(name).strip())
                for name in ("base_url", "model")
            }
            if filled["base_url"] != filled["model"]:
                missing = "model" if filled["base_url"] else "base_url"
                raise SettingsError("memory_incomplete", prefix + missing)
        if any(f.startswith(("anthropic_", "openai_")) for f in normalized):
            for provider, path in (
                ("anthropic", OFFICIAL),
                ("openai", OFFICIAL + ("openai",)),
            ):
                values = dict(_get(candidate, path, {}) or {})
                if provider == "openai":
                    # Mirror the optional Pydantic subtree's effective default.
                    values = OpenAIOfficialRouteConfig().model_dump() | values
                if configuration_issue(values, provider) is not None:
                    raise SettingsError("invalid_value", provider + "_model")
        if "llm_provider" in normalized:
            provider = normalized["llm_provider"]
            settings = _get(candidate, LLMS + (provider,), {})
            if not _key(_resolved(settings.get("llm_api_key", ""))):
                raise SettingsError("invalid_value", "llm_provider")
            if provider == "openai_compatible_llm":
                try:
                    _url(settings.get("base_url", ""))
                    model = settings.get("model", "")
                    if not model or any(c.isspace() for c in model):
                        raise ValueError("missing_model")
                except Exception:
                    raise SettingsError("invalid_value", "llm_provider") from None
        try:
            with _quiet_validation():
                config_utils.validate_config(candidate)
        except Exception as exc:
            logger.warning("[设置] validation error type={}", type(exc).__name__)
            raise SettingsError("validation_failed") from None
        return text.encode("utf-8"), normalized

    def _write(self, raw, replacement):
        backups = self.path.parent / "conf_backups"
        backups.mkdir(exist_ok=True)
        name = "conf.before-settings-" + datetime.now().strftime("%Y%m%d-%H%M%S")
        # Exclusive creation preserves every backup even within the same second.
        number = 0
        while True:
            backup = backups / (name + (f"-{number}" if number else "") + ".yaml")
            try:
                with backup.open("xb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                break
            except FileExistsError:
                number += 1
        fd, temporary = tempfile.mkstemp(
            prefix=".settings-", suffix=".tmp", dir=self.path.parent
        )
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(replacement)
                stream.flush()
                os.fsync(stream.fileno())
            for attempt in range(11):
                try:
                    os.replace(temporary, self.path)
                    break
                except PermissionError:
                    if attempt == 10:
                        raise
                    time.sleep(0.2)
            if _digest(self.path.read_bytes()) != _digest(replacement):
                raise OSError("verification_failed")
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return backup.name

    async def _save(self, message, runtime):
        with process_lock(self.path.with_name(".settings.lock")):
            raw, data = self._read()
            if _digest(raw) != message.get("revision"):
                raise SettingsError("changed_on_disk")
            replacement, normalized = self._prepare(
                data, raw.decode("utf-8"), message.get("changes")
            )
            consent = self._check_listen(data, replacement, message)
            route = message["changes"].get("route")
            if route is not None and runtime is None:
                raise SettingsError("write_failed", "route")
        try:
            selected = await self._route(data, runtime)
            if route is not None:
                if not all(
                    callable(getattr(runtime.state, method, None))
                    for method in ("set_manual", "render_status", "snapshot")
                ):
                    raise TypeError("invalid_runtime")
                if selected not in {
                    "anthropic",
                    "openai",
                    "google",
                    "apinebula",
                }:
                    raise ValueError("invalid_route")
        except Exception as exc:
            logger.warning("[设置] route preflight error type={}", type(exc).__name__)
            raise SettingsError("write_failed", "route") from None
        with process_lock(self.path.with_name(".settings.lock")):
            if self.path.read_bytes() != raw:
                raise SettingsError("changed_on_disk")
            if replacement != raw:
                backup = self._write(raw, replacement)
                logger.info(
                    "[设置] save ok fields={} backup={}",
                    ",".join(sorted(normalized)),
                    backup,
                )
        if route is not None:
            try:
                await runtime.state.set_manual(route)
                await runtime.state.render_status()
                selected = await self._route(data, runtime)
            except Exception as exc:
                # The conf transaction may already be committed. A route-scoped
                # error tells the caller to reread its snapshot, not claim that
                # every change was rolled back.
                logger.warning("[设置] route error type={}", type(exc).__name__)
                raise SettingsError("write_failed", "route") from None
        started = await self._switch_listening(message, consent)
        revision = _digest(replacement)
        reply = {
            "type": "settings-saved",
            "revision": revision,
            # The listening service only starts with a connection.
            "restart_needed": revision != self.startup_revision or consent is not None,
            "route": selected,
        }
        if started is not None:
            reply["listen_started"] = started
        return reply
