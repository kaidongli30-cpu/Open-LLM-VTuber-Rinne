"""Create the optional route without changing the existing relay configuration."""

import os
from pathlib import Path

from .runtime import OfficialRouteRuntime
from .full_context import FullContextChecker
from .google_route import google_settings, settings_fingerprint
from ..data_paths import character_history_root

_RUNTIMES = {}


def create_official_route(
    config,
    relay_llm,
    llm_provider,
    llm_config,
    conf_uid="rinne_01",
    *,
    google_config=None,
):
    values = (
        config.model_dump() if hasattr(config, "model_dump") else dict(config or {})
    )
    if not values.get("enabled", False):
        return None
    chat_check_mode = values.get("chat_check_mode", "two_pass")
    if chat_check_mode not in ("two_pass", "explicit_only", "full_context"):
        raise ValueError("invalid_chat_check_mode")
    if not os.environ.get("RINNE_OFFICIAL_ANTHROPIC_KEY") and os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                os.environ["RINNE_OFFICIAL_ANTHROPIC_KEY"] = winreg.QueryValueEx(
                    key, "RINNE_OFFICIAL_ANTHROPIC_KEY"
                )[0]
        except (OSError, ImportError):
            pass
    root = character_history_root(conf_uid)
    from .openai_client import read_openai_api_key

    if not os.environ.get("RINNE_OPENAI_API_KEY"):
        key = read_openai_api_key()
        if key:
            os.environ["RINNE_OPENAI_API_KEY"] = key
    data_dir = Path(values.get("data_dir") or root / "official_route").resolve()
    if os.environ.get("RINNE_DATA_ROOT"):
        # Test data roots always win over a literal production data_dir.
        data_dir = (root / "official_route").resolve()
    google = google_settings(google_config)
    cache_key = (
        str(data_dir),
        values.get("model"),
        values.get("thinking"),
        FullContextChecker.POLICY_VERSION,
        chat_check_mode,
        values.get("route", "anthropic"),
        values.get("effort"),
        values.get("first_text_timeout_seconds", 40),
        str(values.get("openai", {})),
        settings_fingerprint(google),
    )
    if cache_key in _RUNTIMES:
        return _RUNTIMES[cache_key]
    checker = FullContextChecker(data_dir / "content_delivery_full_context.jsonl")
    runtime = OfficialRouteRuntime(values, data_dir, relay_llm, checker, google=google)
    _RUNTIMES[cache_key] = runtime
    return runtime
