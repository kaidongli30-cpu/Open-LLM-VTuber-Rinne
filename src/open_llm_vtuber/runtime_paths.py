"""Paths and early environment setup for client-installed runtime pieces.

Only the standard library is imported here: run_server calls this module
before importing anything that may initialize Hugging Face's cache constants.
"""

from __future__ import annotations

import ntpath
import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path


RINNE_RUNTIME_ROOT_ENV = "RINNE_RUNTIME_ROOT"


def configured_runtime_root(
    environment: Mapping[str, str] | None = None,
) -> Path | None:
    values = os.environ if environment is None else environment
    raw = str(values.get(RINNE_RUNTIME_ROOT_ENV, "")).strip()
    if not raw:
        return None
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise ValueError(f"{RINNE_RUNTIME_ROOT_ENV} must be an absolute path")
    return root.resolve(strict=False)


def runtime_model_path(
    value: str | None, environment: Mapping[str, str] | None = None
) -> str | None:
    """Redirect only model-relative paths; preserve legacy spellings exactly."""
    root = configured_runtime_root(environment)
    if root is None or not value:
        return value
    normalized = value.replace("\\", "/")
    if ntpath.isabs(value) or Path(value).is_absolute():
        return value
    if normalized.startswith("./models/"):
        normalized = normalized[2:]
    if not normalized.startswith("models/"):
        return value
    return str(root.joinpath(*normalized.split("/")))


def default_model_cache(
    legacy: str | Path, environment: Mapping[str, str] | None = None
) -> Path:
    root = configured_runtime_root(environment)
    return Path(legacy) if root is None else root / "models" / "huggingface"


def configure_model_environment(
    program_root: str | Path,
    environment: MutableMapping[str, str] | None = None,
) -> None:
    """Set caches before third-party imports, retaining the old unset mode."""
    values = os.environ if environment is None else environment
    root = configured_runtime_root(values)
    models = (Path(program_root) if root is None else root) / "models"
    # The old entry point unconditionally assigned these two variables.
    values["HF_HOME"] = str(models)
    values["MODELSCOPE_CACHE"] = str(models)
    if root is not None:
        values["HF_HUB_CACHE"] = str(models / "huggingface")
        values.setdefault("HF_HUB_OFFLINE", "1")
        values.setdefault("TRANSFORMERS_OFFLINE", "1")


def missing_runtime_asr_files(asr_config) -> list[str]:
    """Check the selected installed SenseVoice files without loading a model."""
    if configured_runtime_root() is None:
        return []
    if asr_config.asr_model != "sherpa_onnx_asr":
        return []
    settings = asr_config.sherpa_onnx_asr
    if settings is None or settings.model_type != "sense_voice":
        return []
    paths = (
        runtime_model_path(settings.sense_voice),
        runtime_model_path(settings.tokens),
    )
    return [str(path) for path in paths if not path or not Path(path).is_file()]
