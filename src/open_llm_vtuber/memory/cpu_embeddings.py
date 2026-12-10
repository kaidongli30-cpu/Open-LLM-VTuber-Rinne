"""Reuse the CPU copy of the embedding model within one backend process."""

from pathlib import Path
from threading import Lock
from typing import Any

_models: dict[tuple[str, Path], Any] = {}
_lock = Lock()


def cpu_embedding_model(name: str, cache: Path, *, local_only: bool = False) -> Any:
    key = (name, cache.resolve())
    with _lock:
        if key not in _models:
            from sentence_transformers import SentenceTransformer

            _models[key] = SentenceTransformer(
                name, cache_folder=str(key[1]), device="cpu", local_files_only=local_only
            )
        return _models[key]
