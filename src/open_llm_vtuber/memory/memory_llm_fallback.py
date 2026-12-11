"""Resolve memory-generation credentials without changing configured providers."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from ..config_manager.utils import read_yaml
from ..data_paths import config_path, configured_data_root


DEFAULT_CONF_PATH = Path(__file__).resolve().parents[3] / "conf.yaml"
_DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
MEMORY_JOBS = ("diary", "compaction", "layer2", "events")
OFFICIAL_ANTHROPIC_HOST = "api.anthropic.com"
OFFICIAL_OPENAI_HOST = "api.openai.com"
DEEPSEEK_HOST = "api.deepseek.com"
# Official endpoints count thinking/reasoning tokens against the output cap.
_OFFICIAL_MIN_OUTPUT_TOKENS = 16000
# The smallest output limit among current Claude models (Haiku 4.5: 64K).
_ANTHROPIC_MAX_OUTPUT_TOKENS = 64000
_UNUSABLE_KEYS = frozenset({
    "z", "default_api_key", "your_api_key_here", "your_api_key",
    "your-api-key", "none", "somethingelse",
})
_ENV_REFERENCE = re.compile(r"\$\{([^{}]+)\}")


@dataclass(frozen=True)
class MemoryLLMSettings:
    api_key: str | None = field(repr=False)
    api_url: str | None
    model: str | None
    proxy_url: str | None
    source: Literal["own", "deepseek_llm", "custom", "none"]


@dataclass(frozen=True)
class MemoryModelOverride:
    """A memory job's own endpoint from ``character_config.memory_models``."""

    base_url: str
    api_key: str = field(repr=False)
    model: str

    @property
    def chat_url(self) -> str:
        return self.base_url + "/chat/completions"

    @property
    def host(self) -> str:
        return (urlsplit(self.base_url).hostname or "").casefold()


def is_usable_api_key(value) -> bool:
    """Inspect a key or environment reference without modifying the input value."""
    seen = set()
    while isinstance(value, str):
        candidate = value.strip()
        if not candidate or any(character.isspace() for character in candidate):
            return False
        if candidate.casefold() in _UNUSABLE_KEYS:
            return False
        reference = _ENV_REFERENCE.fullmatch(candidate)
        if reference is None:
            return True
        variable = reference.group(1)
        if variable in seen:
            return False
        seen.add(variable)
        value = os.getenv(variable)
    return False


def may_send_request(url, api_key) -> bool:
    """Whether a model request the server makes on its own may go out.

    A server on this computer or the local network needs no key. Anywhere
    else is only reached with a usable key, so nothing is sent without one.
    """
    from ..config_merge import _local_address

    return is_usable_api_key(api_key) or _local_address(url)


def _resolve_conf_path(conf_path=None) -> Path:
    if conf_path is not None:
        return Path(conf_path)
    if configured_data_root() is not None:
        return config_path()
    return DEFAULT_CONF_PATH


def load_deepseek_llm_settings(conf_path=None) -> dict | None:
    """Read the settings-window provider through the project's YAML reader."""
    try:
        settings = read_yaml(str(_resolve_conf_path(conf_path)))
        for name in ("character_config", "agent_config", "llm_configs", "deepseek_llm"):
            if not isinstance(settings, dict) or name not in settings:
                return None
            settings = settings[name]
        return dict(settings) if isinstance(settings, dict) else None
    except Exception:
        # Missing, unreadable or invalid configuration must preserve the old path.
        # Do not log exception text: it can contain configuration values.
        return None


def resolve_memory_llm(*, api_key, api_url, model, proxy_url=None, conf_path=None):
    """Keep usable own settings; otherwise borrow all DeepSeek provider fields."""
    if is_usable_api_key(api_key):
        return MemoryLLMSettings(api_key, api_url, model, proxy_url, "own")
    settings = load_deepseek_llm_settings(conf_path)
    if settings is not None and is_usable_api_key(settings.get("llm_api_key")):
        base_url = settings.get("base_url")
        if not isinstance(base_url, str) or not base_url.strip():
            base_url = _DEFAULT_DEEPSEEK_BASE_URL
        return MemoryLLMSettings(
            settings["llm_api_key"],
            base_url.rstrip("/") + "/chat/completions",
            settings.get("model"),
            settings.get("proxy_url"),
            "deepseek_llm",
        )
    return MemoryLLMSettings(api_key, api_url, model, proxy_url, "none")


def is_deepseek_endpoint(model, api_url) -> bool:
    model_is_deepseek = isinstance(model, str) and model.casefold().startswith("deepseek")
    try:
        hostname = urlsplit(api_url or "").hostname
    except (ValueError, TypeError, AttributeError):
        hostname = None
    return model_is_deepseek or hostname == "api.deepseek.com"


def deepseek_request_fields(model, api_url) -> dict:
    """Add only the thinking switch, and only for a DeepSeek model or host."""
    if is_deepseek_endpoint(model, api_url):
        return {"thinking": {"type": "disabled"}}
    return {}


def normalize_memory_base_url(value) -> str:
    """Return a base URL without a trailing slash or ``/chat/completions``.

    A bare host gets ``/v1``. A typed path, or a typed full endpoint (even one
    directly under the host), is kept exactly as typed.
    """
    text = str(value or "").strip().rstrip("/")
    if text.casefold().endswith("/chat/completions"):
        return text[: -len("/chat/completions")].rstrip("/")
    try:
        parsed = urlsplit(text)
    except ValueError:
        return text
    if parsed.scheme and parsed.netloc and not parsed.path:
        return urlunsplit((parsed.scheme, parsed.netloc, "/v1", "", ""))
    return text


def _plain_key(value) -> str:
    """Expand one ``${VAR}`` reference; never log the value."""
    if not isinstance(value, str):
        return ""
    candidate = value.strip()
    reference = _ENV_REFERENCE.fullmatch(candidate)
    if reference is not None:
        return (os.getenv(reference.group(1)) or "").strip()
    return candidate


def memory_model_override_from_section(section) -> MemoryModelOverride | None:
    """Read one job's mapping; both base_url and model must be filled."""
    if not isinstance(section, dict):
        return None
    base_url = normalize_memory_base_url(section.get("base_url"))
    model = section.get("model")
    model = model.strip() if isinstance(model, str) else ""
    if not base_url or not model:
        return None
    return MemoryModelOverride(base_url, _plain_key(section.get("api_key")), model)


def memory_models_section(settings, job):
    """Return ``character_config.memory_models.<job>`` from a parsed config."""
    if job not in MEMORY_JOBS:
        raise ValueError(f"unknown memory job: {job}")
    for name in ("character_config", "memory_models", job):
        if not isinstance(settings, dict) or name not in settings:
            return None
        settings = settings[name]
    return settings


def load_memory_model_override(job, conf_path=None) -> MemoryModelOverride | None:
    """Read a job's own model; missing or unreadable configuration means none."""
    if job not in MEMORY_JOBS:
        raise ValueError(f"unknown memory job: {job}")
    try:
        settings = read_yaml(str(_resolve_conf_path(conf_path)))
        return memory_model_override_from_section(memory_models_section(settings, job))
    except Exception:
        # Do not log exception text: it can contain configuration values.
        return None


def apply_memory_model_override(job, default: MemoryLLMSettings, conf_path=None):
    """Use the job's own model when one is configured, otherwise ``default``."""
    override = load_memory_model_override(job, conf_path)
    if override is None:
        return default
    return MemoryLLMSettings(
        override.api_key, override.chat_url, override.model, None, "custom"
    )


def deepseek_memory_settings(conf_path=None) -> MemoryLLMSettings | None:
    """The settings-window DeepSeek provider, or None without a usable key."""
    settings = resolve_memory_llm(
        api_key=None, api_url=None, model=None, conf_path=conf_path
    )
    return settings if settings.source == "deepseek_llm" else None


def official_host(url) -> str | None:
    """Return the official API host a URL points at, if any."""
    try:
        host = (urlsplit(str(url or "")).hostname or "").casefold()
    except ValueError:
        return None
    if host in {OFFICIAL_ANTHROPIC_HOST, OFFICIAL_OPENAI_HOST}:
        return host
    return None


def official_request_fields(payload: dict, url) -> dict:
    """Adapt a chat request for the official APIs; other hosts are untouched.

    Newer official models reject sampling parameters, count thinking against
    the output cap, and (OpenAI) only accept ``max_completion_tokens``. For any
    other host the same dict object is returned, so existing requests stay
    byte-identical.
    """
    host = official_host(url)
    if host is None:
        return payload
    adjusted = dict(payload)
    adjusted.pop("temperature", None)
    adjusted.pop("top_p", None)
    tokens = adjusted.pop("max_tokens", None)
    completion_tokens = adjusted.pop("max_completion_tokens", None)
    if tokens is None:
        tokens = completion_tokens
    if tokens is None:
        return adjusted
    if isinstance(tokens, int) and not isinstance(tokens, bool):
        tokens = max(tokens, _OFFICIAL_MIN_OUTPUT_TOKENS)
        if host == OFFICIAL_ANTHROPIC_HOST:
            tokens = min(tokens, _ANTHROPIC_MAX_OUTPUT_TOKENS)
    if host == OFFICIAL_ANTHROPIC_HOST:
        adjusted["max_tokens"] = tokens
    else:
        adjusted["max_completion_tokens"] = tokens
    return adjusted
