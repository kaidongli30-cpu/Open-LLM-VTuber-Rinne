"""Read-only parsing and retrieval workers for published child-event TXT files."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from contextlib import nullcontext
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from loguru import logger

from ..prompt_locale import format_memory_date, localized_text
from ..reply_language import current_reply_language
from .child_event_card import card_field_value, card_field_pattern, card_label
from .agent_types import MemoryCandidate
from .cpu_embeddings import cpu_embedding_model
from .read_only_tools import _compact, _features
from .recall_gpu import ON_DEMAND, RecallGpuRuntime
from .semantic_index import semantic_index_ready, semantic_scores


_DATE_DIRECTORY = re.compile(r"^20\d{2}-\d{2}-\d{2}$")
_EVENT_NAME = card_field_pattern("title")
_SOURCE_DIARY = card_field_pattern("diary")
_EVENT_SCENE = card_field_pattern("scene")


def _embedding_prefix(language):
    return localized_text(
        language,
        "为这个句子生成表示以用于检索相关文章：",
        "Represent this sentence for searching relevant passages: ",
        "関連する文章を検索できるように、この文の表現を生成してください：",
    )


@dataclass(frozen=True)
class ChildEventRecord:
    candidate_id: str
    date: str
    filename: str
    title: str
    summary: str
    source_diary: str
    path: Path
    # The text after "景：" on a v25 card (places and things of the event); "" for a card
    # without that line.
    scene: str = ""

    @property
    def search_text(self) -> str:
        text = f"{self.filename}\n{self.title}\n{self.summary}"
        # A card without a scene keeps exactly the text it always had (the semantic index's
        # fingerprint is made from it).
        return f"{text}\n{self.scene}" if self.scene else text

    def to_candidate(self, score: float, language="zh") -> MemoryCandidate:
        scene = card_label("scene", language) + self.scene + "\n" if self.scene else ""
        label_date = self.date if language == "zh" else format_memory_date(
            date.fromisoformat(self.date), language, with_year=True
        )
        return MemoryCandidate(
            candidate_id=self.candidate_id,
            source_kind="child_event",
            source_file=self.filename,
            period=self.date,
            snippet=(
                f"{card_label('title', language)}{self.title}\n"
                f"{card_label('time', language)}{label_date}\n{scene}{self.summary}"
            ),
            score=max(0.0, min(1.0, score)),
            chunk_index=0,
            source_refs=(self.source_diary,),
        )


def _parse_event(path: Path, date_value: str, root: Path) -> ChildEventRecord:
    resolved = path.resolve(strict=True)
    if path.is_symlink() or not resolved.is_relative_to(root):
        raise ValueError(f"child event escapes root: {path}")
    content = resolved.read_text(encoding="utf-8").strip()
    name_match = _EVENT_NAME.search(content)
    source_match = _SOURCE_DIARY.search(content)
    if not (name_match and name_match.group(1).strip() and source_match and source_match.group(1).strip()):
        raise ValueError(f"invalid child event fields: {path}")
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", content)]
    summary = paragraphs[1] if len(paragraphs) >= 2 else ""
    if not summary or card_field_value(summary, "source") is not None:
        raise ValueError(f"missing child event summary: {path}")
    # The scene line sits in the header paragraph, right under the time (no blank line).
    scene_match = _EVENT_SCENE.search(paragraphs[0])
    relative = resolved.relative_to(root).as_posix()
    return ChildEventRecord(
        candidate_id=f"child_event:{relative}",
        date=date_value,
        filename=path.name,
        title=name_match.group(1).strip(),
        summary=summary,
        source_diary=source_match.group(1).strip(),
        path=resolved,
        scene=scene_match.group(1).strip() if scene_match else "",
    )


class ChildEventSearchTools:
    """Read-only keyword and local-embedding search over event TXT files."""

    def __init__(
        self,
        child_event_root: str | Path,
        *,
        model_cache_dir: str | Path,
        index_cache_dir: str | Path,
        gpu_runtime: RecallGpuRuntime | None = None,
    ) -> None:
        self.root = Path(child_event_root).resolve(strict=True)
        self.model_cache_dir = Path(model_cache_dir).expanduser().resolve()
        self.index_cache_dir = Path(index_cache_dir).expanduser().resolve()
        self._gpu_runtime = gpu_runtime
        self.records: dict[str, ChildEventRecord] = {}
        self.scan_warnings: list[str] = []
        self._feature_cache: dict[str, Counter[str]] = {}
        self._semantic_model: Any | None = None
        self._semantic_embeddings: Any | None = None
        self._semantic_ids: tuple[str, ...] = ()
        self._semantic_runtime: dict[str, Any] = {}
        self._semantic_language = "zh"
        self._scan()

    def _scan(self) -> None:
        for date_dir in sorted(self.root.iterdir()):
            if not date_dir.is_dir() or not _DATE_DIRECTORY.fullmatch(date_dir.name):
                continue
            txt_dir = date_dir / "事件TXT"
            if not txt_dir.is_dir():
                continue
            for path in sorted(txt_dir.glob("*.txt")):
                try:
                    record = _parse_event(path, date_dir.name, self.root)
                except (OSError, UnicodeError, ValueError) as exc:
                    self.scan_warnings.append(str(exc))
                    continue
                self.records[record.candidate_id] = record
                self._feature_cache[record.candidate_id] = _features(
                    record.search_text
                )

    @property
    def candidate_count(self) -> int:
        return len(self.records)

    @staticmethod
    def _date_bounds(
        start_date: str | date | None,
        end_date: str | date | None,
    ) -> tuple[date | None, date | None]:
        if (start_date is None) != (end_date is None):
            raise ValueError("start_date and end_date must be provided together")
        if start_date is None:
            return None, None
        start = (
            start_date
            if isinstance(start_date, date)
            else date.fromisoformat(start_date)
        )
        end = (
            end_date
            if isinstance(end_date, date)
            else date.fromisoformat(end_date)  # type: ignore[arg-type]
        )
        if end < start:
            raise ValueError("end_date cannot be before start_date")
        return start, end

    @property
    def semantic_runtime(self) -> dict[str, Any]:
        return dict(self._semantic_runtime)

    def search_keyword(
        self,
        query: str,
        *,
        top_k: int = 10,
        start_date: str | date | None = None,
        end_date: str | date | None = None,
    ) -> list[MemoryCandidate]:
        if not query.strip():
            raise ValueError("query must not be empty")
        query_features = _features(query)
        if not query_features:
            return []
        start, end = self._date_bounds(start_date, end_date)
        document_frequency: Counter[str] = Counter()
        for features in self._feature_cache.values():
            document_frequency.update(features.keys())
        document_count = len(self.records)
        weighted_query: dict[str, float] = {}
        for feature, count in query_features.items():
            idf = math.log(
                (document_count + 1) / (document_frequency[feature] + 1)
            ) + 1.0
            weighted_query[feature] = idf * (len(feature) ** 1.35) * min(count, 2)
        denominator = sum(weighted_query.values()) or 1.0
        compact_query = _compact(query)
        ranked: list[tuple[float, ChildEventRecord]] = []
        for candidate_id, record in self.records.items():
            if (
                start is not None
                and end is not None
                and not start <= date.fromisoformat(record.date) <= end
            ):
                continue
            features = self._feature_cache[candidate_id]
            raw_score = 0.0
            long_matches = 0
            for feature, weight in weighted_query.items():
                frequency = features.get(feature, 0)
                if not frequency:
                    continue
                raw_score += weight * (1.0 + math.log(frequency))
                if len(feature) >= 3:
                    long_matches += 1
            score = min(1.0, raw_score / denominator)
            if long_matches >= 2:
                score = min(1.0, score + min(0.12, long_matches * 0.01))
            if len(compact_query) >= 4 and compact_query in _compact(record.search_text):
                score = min(1.0, score + 0.25)
            if score > 0.0:
                ranked.append((score, record))
        ranked.sort(key=lambda item: (-item[0], item[1].date, item[1].filename))
        return [record.to_candidate(score, current_reply_language()) for score, record in ranked[:top_k]]

    def _fingerprint(self, model_name: str, language="zh") -> str:
        digest = hashlib.sha256(model_name.encode("utf-8"))
        if language != "zh":
            digest.update(_embedding_prefix(language).encode("utf-8"))
        for candidate_id in sorted(self.records):
            record = self.records[candidate_id]
            digest.update(candidate_id.encode("utf-8"))
            digest.update(record.search_text.encode("utf-8"))
        return digest.hexdigest()

    def warm_semantic_index(self, model_name: str, device: str = "cpu") -> None:
        language = current_reply_language()
        if self._semantic_model is not None and self._semantic_language == language:
            return
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self.index_cache_dir.mkdir(parents=True, exist_ok=True)
        fingerprint = self._fingerprint(model_name, language)
        safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)
        if language != "zh":
            safe_model += f"_{language}"
        index_path = self.index_cache_dir / f"child_events_{safe_model}.npz"
        metadata_path = self.index_cache_dir / f"child_events_{safe_model}.json"
        ids = tuple(sorted(self.records))
        started = time.perf_counter()
        def load_model() -> Any:
            if device in ("cpu", ON_DEMAND):
                return cpu_embedding_model(model_name, self.model_cache_dir, local_only=True)
            return SentenceTransformer(
                model_name,
                cache_folder=str(self.model_cache_dir),
                device=device,
                local_files_only=True,
            )

        runtime = self._gpu_runtime if device == ON_DEMAND else None
        if runtime is not None:
            model = runtime.model("embedding", model_name, load_model)
        else:
            model = load_model()
        model_seconds = time.perf_counter() - started
        embeddings = None
        cache_hit = False
        if index_path.is_file() and metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata.get("fingerprint") == fingerprint and metadata.get("ids") == list(ids):
                    loaded = np.load(index_path)
                    embeddings = np.asarray(loaded["embeddings"], dtype=np.float32)
                    cache_hit = embeddings.shape[0] == len(ids)
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                embeddings = None
                cache_hit = False
        build_started = time.perf_counter()
        if embeddings is None:
            texts = [
                _embedding_prefix(language) + self.records[item].search_text
                for item in ids
            ]
            with runtime.cpu_only() if runtime is not None else nullcontext():
                embeddings = np.asarray(
                    model.encode(
                        texts,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        device="cpu" if device == ON_DEMAND else device,
                    ),
                    dtype=np.float32,
                )
            np.savez_compressed(index_path, embeddings=embeddings)
            metadata_path.write_text(
                json.dumps(
                    {"fingerprint": fingerprint, "ids": list(ids)},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        self._semantic_model = model
        self._semantic_language = language
        self._semantic_embeddings = embeddings
        self._semantic_ids = ids
        self._semantic_runtime = {
            "model_name": model_name,
            "device": device,
            "model_load_seconds": round(model_seconds, 3),
            "index_build_seconds": round(time.perf_counter() - build_started, 3),
            "cache_hit": cache_hit,
            "candidate_count": len(ids),
            "index_path": str(index_path),
        }

    def search_semantic(
        self,
        query: str,
        *,
        top_k: int = 10,
        model_name: str = "BAAI/bge-base-zh-v1.5",
        device: str = "cpu",
        start_date: str | date | None = None,
        end_date: str | date | None = None,
    ) -> list[MemoryCandidate]:
        if not query.strip():
            raise ValueError("query must not be empty")
        start, end = self._date_bounds(start_date, end_date)
        if not self.records:
            logger.info("每日事件检索：还没有记忆，返回空结果")
            return []
        self.warm_semantic_index(model_name, device)
        if not semantic_index_ready(self._semantic_embeddings, len(self._semantic_ids)):
            return []
        if self._semantic_model is None or self._semantic_embeddings is None:
            raise RuntimeError("semantic index is unavailable")

        query_embedding = self._semantic_model.encode(
            _embedding_prefix(self._semantic_language) + query.strip(),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            device="cpu" if device == ON_DEMAND else device,
        )
        scores = semantic_scores(self._semantic_embeddings, query_embedding)
        if scores is None:
            return []
        ranked = sorted(
            (
                (float(scores[index]), self.records[candidate_id])
                for index, candidate_id in enumerate(self._semantic_ids)
                if (
                    start is None
                    or end is None
                    or start <= date.fromisoformat(
                        self.records[candidate_id].date
                    ) <= end
                )
            ),
            key=lambda item: (-item[0], item[1].date, item[1].filename),
        )
        return [
            record.to_candidate(max(0.0, min(1.0, score)), current_reply_language())
            for score, record in ranked[:top_k]
        ]
