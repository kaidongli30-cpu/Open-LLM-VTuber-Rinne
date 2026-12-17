"""Match short, generated ways of referring to an event using the CPU."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .flash_event_match import (
    CardMatch, _terms, content_word, normalized, without_participant_terms, without_spoken_fillers,
)
from .flash_event_time import without_calendar_words

if TYPE_CHECKING:
    from .flash_recall import EventCard

_RUN = re.compile(r"[一-鿿]+|[a-z0-9]+")
_HAN = re.compile(r"[一-鿿]+")
_SHORT_REFERENCE = re.compile(r"(?:那[天次]|那[家件个笔回本把份张条间][一-鿿]{1,2})$")
_REFERENCE_CUE = re.compile(r"那[家件个笔回本把份张条间][一-鿿]{1,2}|那[天次]")


def _indexed_text(text: str, language: str = "zh") -> str:
    return without_participant_terms(
        without_spoken_fillers(normalized(without_calendar_words(text))), language
    )


def _trigrams(text: str, excluded: frozenset[str]):
    return {
        run[i : i + 3]
        for run in _HAN.findall(text)
        for i in range(len(run) - 2)
        if run[i : i + 3] not in excluded
    }


def _features(text: str, excluded: frozenset[str], language="zh"):
    return set(_terms(text, excluded, language)), _trigrams(text, excluded)


def _compact(text: str) -> str:
    return "".join(_RUN.findall(text))


def _separate_evidence(text: str, keys: list[str]) -> bool:
    # Overlapping fragments of the same expression are only one observation.
    hits = [(key, text.find(key), text.rfind(key)) for key in keys]
    return any(
        left != right and start >= 0 and start + len(left) <= end
        for left, start, _ in hits for right, _, end in hits
    )


@dataclass(frozen=True)
class _Phrase:
    card: EventCard
    exact: str
    words: frozenset[str]
    trigrams: frozenset[str]


class HintMatchIndex:
    def __init__(self, excluded: frozenset[str], language="zh"):
        self.excluded = excluded
        self.language = language
        self.paths: dict[EventCard, tuple[Path, int, int]] = {}
        self.summaries: dict[EventCard, str] = {}
        self.phrases: list[_Phrase] = []
        self.postings: dict[str, list[int]] = defaultdict(list)
        self.frequency: Counter[str] = Counter()
        self.exact_frequency: Counter[str] = Counter()
        self.references: dict[str, set[EventCard]] = defaultdict(set)

    def _compact(self, text):
        if self.language == "ja":
            return re.sub(r"[^一-鿿ぁ-ゖァ-ヺーa-z0-9]", "", text)
        if self.language == "en":
            return " " + " ".join(_RUN.findall(text)) + " "
        return _compact(text)

    def add(self, card: EventCard, path: Path, summary: str | None, mentions: tuple[str, ...]) -> None:
        stat = path.stat()
        self.paths[card] = (path, stat.st_mtime_ns, stat.st_size)
        if summary:
            self.summaries[card] = summary
        seen, exact = set(), set()
        for phrase in dict.fromkeys((*mentions, summary or "")):
            text = _indexed_text(phrase, self.language)
            compact = self._compact(text)
            if _SHORT_REFERENCE.fullmatch(compact):
                self.references[compact].add(card)
                continue
            words, trigrams = _features(text, self.excluded, self.language)
            if not words and not trigrams:
                continue
            features = words | trigrams
            seen.update(features)
            exact.add(compact)
            position = len(self.phrases)
            self.phrases.append(_Phrase(card, compact, frozenset(words), frozenset(trigrams)))
            for feature in features:
                self.postings[feature].append(position)
        self.frequency.update(seen)
        self.exact_frequency.update(exact)

    def _current(self, card: EventCard) -> bool:
        path, mtime, size = self.paths[card]
        try:
            stat = path.stat()
            return (stat.st_mtime_ns, stat.st_size) == (mtime, size)
        except OSError:
            return False

    def summary(self, card: EventCard) -> str:
        if card in self.summaries and self._current(card):
            return self.summaries[card]
        return card.title or Path(card.filename).stem

    def match(self, text, previous, day, common_cue=None, semantic_support=frozenset()) -> list[CardMatch]:
        if not self.phrases:
            return []
        text = _indexed_text(text[:800], self.language)
        previous = _indexed_text(previous[-320:], self.language)
        best = self._match_phrases(text, previous, day, common_cue, semantic_support)
        if previous and _REFERENCE_CUE.search(text):
            compact = self._compact(text)
            referenced = {
                card: reference for reference, cards in self.references.items()
                if reference in compact for card in cards
            }
            if referenced:
                for card, support in self._match_phrases(previous, "", day, common_cue).items():
                    if card in referenced and card not in best:
                        best[card] = CardMatch(
                            card, (*support.keys, referenced[card]),
                            "published_mention_followup", support.score - 1,
                        )
        return [match for match in best.values() if self._current(match.card)]

    def _match_phrases(self, text: str, previous: str, day, common_cue, semantic_support=frozenset()) -> dict[EventCard, CardMatch]:
        tags = _terms(text, self.excluded, self.language)
        query_words, query_characters = set(tags), _trigrams(text, self.excluded)
        compact = self._compact(text)
        limit = max(3, min(24, len(self.paths) // 25))
        features = {key for key in query_words | query_characters if self.frequency[key] <= limit}
        positions = {position for key in features for position in self.postings.get(key, ())}
        if not positions:
            return {}
        prior_words, prior_characters = _features(previous, self.excluded, self.language)
        best = {}
        evidence = defaultdict(set)
        confirmed = set()
        substantive = {
            word for word, tag in tags.items() if content_word(tag)
        } if semantic_support else set()
        for position in positions:
            phrase = self.phrases[position]
            if phrase.card.day >= day:
                continue
            words = phrase.words & query_words & features
            chars = phrase.trigrams & query_characters & features
            if not words and not chars:
                continue
            common_only = common_cue is not None and all(common_cue(key, day) for key in words | chars)
            if common_only:
                if phrase.card not in semantic_support or not (words & substantive):
                    continue
                confirmed.add(phrase.card)
            evidence[phrase.card].update(words | chars)
            exact = (
                len(phrase.exact) >= 5 and phrase.exact in compact
                and self.exact_frequency[phrase.exact] <= limit
            )
            if not exact and not (len(words) >= 2 or len(chars) >= 2):
                continue
            coverage = len(words | chars) / len(phrase.words | phrase.trigrams)
            if not exact and coverage < 0.42:
                continue
            prior = len((phrase.words & prior_words) | (phrase.trigrams & prior_characters))
            score = 5.0 + 4.0 * coverage + 2.0 * exact + 0.4 * min(prior, 3)
            match = CardMatch(
                phrase.card, tuple(sorted(words or chars)),
                "semantic_confirmed_mention" if common_only else "published_mention", score,
            )
            if phrase.card not in best or score > best[phrase.card].score:
                best[phrase.card] = match

        rare_limit = max(2, limit // 4)
        for card, shared in evidence.items():
            if card in best:
                continue
            ordered = sorted(
                shared, key=lambda key: (-len(key), self.frequency[key], key)
            )
            independent = []
            for key in ordered:
                if not any(key in longer for longer in independent):
                    independent.append(key)
            if (
                len(independent) >= 2
                and any(len(key) >= 3 and self.frequency[key] <= rare_limit for key in independent)
                and any(key in query_words for key in independent)
                and _separate_evidence(text, independent)
            ):
                best[card] = CardMatch(
                    card, tuple(independent),
                    "semantic_confirmed_mention" if card in confirmed else "published_mentions_agree",
                    5.0 + 0.35 * min(len(independent), 4),
                )
        return best
