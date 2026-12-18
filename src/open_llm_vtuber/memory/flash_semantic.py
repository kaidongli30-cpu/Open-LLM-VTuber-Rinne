"""Optional CPU embeddings over published flash-recall titles and hints."""

from __future__ import annotations

from .child_event_card import HEADER_LABELS

import hashlib
import json
import re
import tempfile
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, NamedTuple
from zipfile import BadZipFile

from ..official_route.record_storage import process_lock
from .cpu_embeddings import cpu_embedding_model
from .flash_event_match import _OTHER_OWNER
from .flash_event_time import time_cue, without_calendar_words

if TYPE_CHECKING:
    from datetime import date

    from .flash_event_time import TimeCue
    from .flash_recall import EventCard, RecallIndex

DEFAULT_EMBEDDING = "BAAI/bge-base-zh-v1.5"
_FORMAT = "flash-semantic-v1"
_GUESS = re.compile(
    r"猜(?:猜|一下|一猜)?[，、 ]*(?:我(?:们)?(?:接下来|待会儿?|最后)?"
    r"(?:要|会|去|想|选|打算|准备|决定|是想)|去哪|打算|准备用|接下来)"
)
_KNOWN_PLAN = re.compile(
    r"约好|说好|原定|之前说(?:的|要)|(?:照|按)(?:原来的|说好的|聊过的|"
    r"(?:以前|之前|上回)说的)"
)
_PLAN_CARD = re.compile(r"约[好了定]|计划|打算|安排|提议|准备|商量|预订|订好|决定|说好")
_ASK = re.compile(r"[?？]|吗\s*$|么\s*$|呢\s*$|(?:哪[一里儿座家个天趟件]|多少|怎么|是谁|什么|几[天个次号月笔项])")
_LOOK = re.compile(r"^(?:你)?(?:快看|看看这个|看这个|给你看)|发给你看")
_GREET = re.compile(r"^\s*(?:早上好|晚上好|早安|晚安|嗨|哈喽|你好)[呀啊哦呢~！!。\s]*$")
_HYPOTHETICAL = re.compile(r"^(?:假设|假如|举个例子|打个比方)")
_OUTSIDE_REPORT = re.compile(
    r"(?:给|帮|替)(?:同组|同班|隔壁)?(?:邻居|同学|朋友|同事|室友|别人)|"
    r"^(?:去年|前年|前天|昨[天晚]|今天|上周|上个月)[^，。？！]{0,6}"
    r"(?:同学|同事|室友|邻居|别人)(?:自己|刚|去|在|说)"
)
_DEICTIC = re.compile(r"那[个位件家本条处回笔]")
_CUE_WORDS = re.compile(
    r"还记得|你记得|记不记得|有没有印象|回想一下|上[次回]|"
    r"你猜(?:猜|一下)?|仔细想想|再想想|说过|来着|那会儿|那天|那次"
)
_MEMORY_CHECK = re.compile(
    r"记不记得|(?:还|不)?记得|记没记住|记不住|记不起(?:来)?|有没有印象|"
    r"想没想起来|想(?:不|得)?起(?:来)?|能不能想起(?:来)?|"
    r"忘没忘|忘了没有|忘记没|忘记了?|忘了|没忘"
)
_CHECK_FILLER = re.compile(
    r"(?:你|我|咱们|还|如果|假如|要是|就算|即使|不管|是不是|到底|也|都|完全|真的|"
    r"没有|没关系|没事|没问题|不要紧|不重要|不用勉强|就算了|都行|可以|"
    r"那|能|不|的|了|吗|嘛|呢|啊|呀|吧)*"
)
_BARE = re.compile(r"(?:接下来|待会儿?|去哪[里儿]?|哪里|哪儿|什么|那个地方|那个|那件事|"
                   r"这件事|那个人|那东西|那家|那件|那笔|准备|打算|计划|我|你|我们|"
                   r"了|啊|呀|么|吗|呢|吧|是|过|想|要|去)+")
_TEXT = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")
_SENTENCES = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?")
_CLAUSE_BREAK = re.compile(r"[，,]+")
_FOCUSED_INTENTS = frozenset({"guess", "plan", "recall", "reference"})
_MODEL_QUERY = Lock()
_WHOLE_FOCUS_RANK = 5
_WHOLE_FOCUS_FLOOR = 0.64


class SemanticRanks(NamedTuple):
    whole: list[tuple[EventCard, float, float]]
    best: list[tuple[EventCard, float, float]]


def clearly_new(text: str) -> bool:
    return bool(_LOOK.search(text) or _GREET.fullmatch(text) or _HYPOTHETICAL.search(text))


def semantic_intent(text: str, cue: TimeCue) -> str | None:
    if clearly_new(text):
        return None
    if _GUESS.search(text):
        return "guess"
    if _KNOWN_PLAN.search(text):
        return "plan"
    if _ASK.search(text) and (cue.reference or cue.start is not None or _DEICTIC.search(text)):
        return "recall"
    if cue.reference and not cue.fresh_report:
        return "reference"
    if not (cue.fresh_report or _OTHER_OWNER.search(text) or _OUTSIDE_REPORT.search(text)):
        if len(_payload(without_calendar_words(text))) >= 11:
            return "implicit"
    return None


def _payload(text: str) -> str:
    return "".join(_TEXT.findall(_BARE.sub("", text)))


def _only_memory_check(text: str) -> bool:
    if not _MEMORY_CHECK.search(text):
        return False
    remaining = "".join(_TEXT.findall(_MEMORY_CHECK.sub("", text)))
    return _CHECK_FILLER.fullmatch(remaining) is not None


def _focused_queries(text: str, day: date):
    # Keep a sentence as well as its last clause when a short opener supplies
    # a date or a referent. Do not use a passing comment as a separate question.
    focuses = {}
    for sentence in _SENTENCES.findall(text):
        clause = _CLAUSE_BREAK.split(sentence)[-1]
        for part in (sentence, clause):
            part = part.strip()
            if not part or part == text.strip() or _only_memory_check(part):
                continue
            cue = time_cue(part, day)
            intent = semantic_intent(part, cue)
            # A bare instruction to follow a plan depends on the preceding clause.
            if intent == "plan" and len(_payload(_KNOWN_PLAN.sub("", part))) < 6:
                continue
            if intent in _FOCUSED_INTENTS and (_ASK.search(part) or intent in {"guess", "plan"}):
                focuses[part] = (cue, intent)
    return list(focuses.items())[-3:]


def _encode(model, texts):
    return model.encode(
        texts, batch_size=16, show_progress_bar=False, convert_to_numpy=True,
        normalize_embeddings=True, device="cpu",
    )


def _vectors(cache_path: Path, inputs: dict, model):
    import numpy as np

    with process_lock(cache_path.with_suffix(".lock"), timeout=300, poll_interval=0.1):
        cached = {}
        dimension = getattr(model, "get_embedding_dimension", None)
        dimensions = dimension() if dimension else model.get_sentence_embedding_dimension()
        try:
            with np.load(cache_path, allow_pickle=False) as saved:
                for key, texts in inputs.items():
                    if key in saved:
                        rows = saved[key]
                        if rows.shape == (len(texts), dimensions) and rows.dtype == np.float32:
                            cached[key] = rows
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            cached.clear()
        missing = {key: texts for key, texts in inputs.items() if key not in cached}
        if missing:
            encoded = _encode(model, [text for texts in missing.values() for text in texts])
            offset = 0
            for key, texts in missing.items():
                cached[key] = encoded[offset : offset + len(texts)]
                offset += len(texts)
            with tempfile.NamedTemporaryFile(dir=cache_path.parent, suffix=".npz", delete=False) as handle:
                path = Path(handle.name)
                try:
                    np.savez_compressed(handle, **cached)
                    handle.close()
                    path.replace(cache_path)
                finally:
                    handle.close()
                    path.unlink(missing_ok=True)
        return cached, len(missing)


class FlashSemanticIndex:
    def __init__(
        self, index: RecallIndex, names: tuple[str, ...], model_name: str,
        model_cache: Path, cache_path: Path,
    ):
        import numpy as np

        self.names = tuple(dict.fromkeys(name for name in (*names, "用户") if name))
        self.model = cpu_embedding_model(model_name, model_cache, local_only=True)
        cards, inputs, plan_tag = [], {}, []
        for card, (path, hint) in index.semantic_sources.items():
            body = " ".join(
                line for line in card.body.splitlines()
                if not line.startswith(HEADER_LABELS)
            )
            title = self.clean(card.title or path.stem)
            summary = self.clean(hint.summary if hint and hint.summary else body[:100])
            # Keep the canonical description separate from the possible future phrasings.
            phrases = [f"{title}。{summary}".strip("。")]
            if hint:
                phrases.extend(self.clean(phrase) for phrase in hint.mentions)
            texts = tuple(dict.fromkeys(phrase for phrase in phrases if len(_payload(phrase)) >= 4))
            if not texts:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if hint and hint.sha256 != digest:
                continue
            hint_digest = hashlib.sha256(
                json.dumps((hint.summary, hint.mentions) if hint else None, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            key = hashlib.sha256(
                "\0".join((_FORMAT, model_name, digest, hint_digest, *texts)).encode("utf-8")
            ).hexdigest()
            inputs[key] = texts
            cards.append((card, key))
            plan_tag.append(bool(_PLAN_CARD.search(f"{card.title} {body}")))
        self.cards = tuple(card for card, _ in cards)
        self.plans = plan_tag
        cached, self.built_cards = _vectors(cache_path, inputs, self.model)
        entries = [cached[key] for _, key in cards]
        self.starts = np.cumsum([0, *(len(rows) for rows in entries[:-1])])
        self.matrix = np.concatenate(entries) if entries else None

    def clean(self, text: str) -> str:
        for name in self.names:
            text = re.sub(re.escape(name), "", text, flags=re.IGNORECASE)
        return without_calendar_words(text)

    def rank(
        self, text: str, previous: str, day: date, cue: TimeCue, intent: str | None,
    ) -> SemanticRanks:
        import numpy as np

        if self.matrix is None or not _MODEL_QUERY.acquire(blocking=False):
            return SemanticRanks([], [])
        try:
            context = self.clean(previous[-220:])
            queries = {}
            groups = []
            parts = [(text, (cue, intent))]
            if intent in _FOCUSED_INTENTS:
                parts.extend(_focused_queries(text, day))
            for number, (part, (part_cue, part_intent)) in enumerate(parts):
                clean = _CUE_WORDS.sub("", self.clean(part)).strip(" ：，？。！？")
                useful = len(_payload(clean)) >= 4
                with_context = part_intent in _FOCUSED_INTENTS and len(_payload(context)) >= 6
                if not (useful or with_context):
                    continue
                texts = [clean] if useful else []
                if with_context:
                    texts.append(f"{context}。{clean}" if useful else context)
                positions = [queries.setdefault(query, len(queries)) for query in texts]
                groups.append((number, positions, part_cue, part_intent))
            if not queries:
                return SemanticRanks([], [])
            rows = np.einsum("ij,kj->ki", self.matrix, _encode(self.model, list(queries)))
            scores = np.maximum.reduceat(rows, self.starts, axis=1)
            whole = []
            focused = []
            for number, positions, part_cue, part_intent in groups:
                current = scores[positions[0]]
                if len(positions) == 2:
                    # Earlier turns can resolve a reference or introduce another event.
                    current = np.maximum(current, 0.65 * current + 0.35 * scores[positions[1]])
                ranked = self._rank_cards(current, day, part_cue, part_intent)
                if number == 0:
                    whole = ranked
                elif ranked:
                    focused.append(ranked)
            return SemanticRanks(whole, _supported_focus(whole, focused))
        finally:
            _MODEL_QUERY.release()

    def _rank_cards(self, similarity, day: date, cue: TimeCue, intent: str | None):
        ranked = []
        for position, card in enumerate(self.cards):
            if card.day >= day:
                continue
            score = float(similarity[position])
            prior = 0.005 * cue.bonus(card.day)
            if intent in {"guess", "plan"} and self.plans[position]:
                prior += 0.04 if (day - card.day).days <= 14 else 0.015
            ranked.append((card, score, score + prior))
        return sorted(ranked, key=lambda row: (row[2], row[0].identifier), reverse=True)


def _focus_strength(ranked) -> float:
    # Judge the lead within each question. A good match for a different clause
    # should not count as competition for this one.
    gap = ranked[0][2] - ranked[1][2] if len(ranked) > 1 else 0.08
    return ranked[0][1] + min(gap, 0.08)


def _supported_focus(whole, focused):
    if not whole or not focused:
        return whole
    supported = {card for card, raw, _ in whole[:_WHOLE_FOCUS_RANK] if raw >= _WHOLE_FOCUS_FLOOR}
    eligible = [whole]
    for ranked in focused:
        if ranked[0][0] not in supported:
            continue
        # A close second can also be handed out by the near-tie gate.
        if len(ranked) > 1 and ranked[1][0] not in supported and (
            min(ranked[0][1], ranked[1][1]) >= 0.71 and ranked[0][2] - ranked[1][2] <= 0.035
        ):
            continue
        eligible.append(ranked)
    return max(eligible, key=_focus_strength)
