"""CPU fallback search across sentences of published event cards."""

from __future__ import annotations

from .child_event_card import HEADER_LABELS

import hashlib
import re
from bisect import bisect_left
from pathlib import Path

from .flash_event_match import CardMatch
from .flash_semantic import _MODEL_QUERY, _encode, _vectors

EXPLICIT_RECALL_INTENTS = frozenset({"guess", "plan", "recall", "reference"})
_SENTENCE = re.compile(r"[。！？!?；;\n]+")
_MINIMUM = 0.65
_MARGIN = 0.035


class FlashBodyIndex:
    def __init__(self, sources, names, model, model_name: str, cache_path: Path):
        import numpy as np

        self.model = model
        labels = tuple(dict.fromkeys(name for name in (*names, "用户") if name))
        names_pattern = "|".join(re.escape(name) for name in sorted(labels, key=len, reverse=True))
        self._names = re.compile(names_pattern, re.IGNORECASE)
        inputs, keys, cards = {}, [], []
        for card, (path, _) in sorted(sources.items(), key=lambda item: item[0].identifier):
            heading = self._clean("。".join(part for part in (card.title, card.scene) if part))
            body = "\n".join(
                line for line in card.body.splitlines()
                if not line.startswith(HEADER_LABELS)
            )
            sentences = (self._clean(line) for line in _SENTENCE.split(body))
            texts = tuple(dict.fromkeys(text for text in (heading, *sentences) if text))
            if not texts:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            key = hashlib.sha256(
                "\0".join(("flash-body-v1", model_name, digest, *texts)).encode("utf-8")
            ).hexdigest()
            inputs[key] = texts
            keys.append(key)
            cards.append(card)
        cached, self.built_cards = _vectors(cache_path, inputs, model)
        entries = [cached[key] for key in keys]
        self.cards = tuple(cards)
        self.days = tuple(card.day for card in cards)
        self.starts = np.cumsum([0, *(len(rows) for rows in entries[:-1])])
        self.matrix = np.concatenate(entries) if entries else None

    def _clean(self, text: str) -> str:
        return " ".join(self._names.sub("", text).split()).strip("。")

    def match(self, text: str, previous: str, day) -> CardMatch | None:
        import numpy as np

        count = bisect_left(self.days, day)
        query = "。".join(
            part for part in (self._clean(text[:360]), self._clean(previous[-180:])) if part
        )
        if count < 2 or self.matrix is None or not query or not _MODEL_QUERY.acquire(blocking=False):
            return None
        try:
            vector = _encode(self.model, [query])[0]
            stop = self.starts[count] if count < len(self.starts) else len(self.matrix)
            scores = np.maximum.reduceat(
                np.einsum("ij,j->i", self.matrix[:stop], vector), self.starts[:count]
            )
            first = int(scores.argmax())
            strongest = float(scores[first])
            scores[first] = -np.inf
            if strongest >= _MINIMUM and strongest - float(scores.max()) >= _MARGIN:
                return CardMatch(self.cards[first], (), "semantic_body", strongest)
            return None
        finally:
            _MODEL_QUERY.release()
