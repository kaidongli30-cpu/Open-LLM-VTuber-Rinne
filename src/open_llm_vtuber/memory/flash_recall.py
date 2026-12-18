"""Match rare cues to older event cards for the current turn only."""

from __future__ import annotations

from ..prompt_locale import format_memory_date
from .child_event_card import card_field_value

import json
import re
from bisect import bisect_left
from collections.abc import Callable
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from threading import Lock, Thread
from time import monotonic
from typing import Iterator

from loguru import logger

from ..data_paths import character_history_root, logs_root
from ..official_route.record_storage import process_lock
from ..runtime_paths import default_model_cache
from .flash_body_recall import EXPLICIT_RECALL_INTENTS, FlashBodyIndex
from .flash_event_match import (
    CardMatch,
    EventMatchIndex,
    isolated_rare_cue,
    normalized,
    points_to_previous,
    weak_fragment,
    without_participant_terms,
    without_spoken_fillers,
)
from .flash_event_time import time_cue, without_calendar_words
from .flash_hint_match import HintMatchIndex
from .flash_hint_store import HINT_FILE, FlashHint, read_day_hints, validated_hint
from .flash_rare_precision import RareCue
from .flash_semantic import DEFAULT_EMBEDDING, FlashSemanticIndex, SemanticRanks, clearly_new, semantic_intent
from .layer2_timeline import EVENT_DAYS
from .message_time_context import memory_day_for_timestamp, parse_message_timestamp

_SCENE_SPLIT = re.compile(r"[、，,；;。\s]+")
_HAS_WORD = re.compile(r"[一-鿿A-Za-z]")
_NOUN_FLAGS = ("n", "nr", "ns", "nt", "nz", "nrt", "nrfg", "eng", "vn")
_EXCLUDED_NAMES = {"用户", "凛祢", "老婆", "亲爱的"}
_PLACEHOLDER = re.compile(r"\[(?:图片|表情包|语音|文件)[:：][^\]]*\]")
_MAX_CARDS_PER_KEY = 3
_MAX_PRIOR_CHAT_DAYS = 6
_CARD_REST = timedelta(hours=4)
_MAX_HANDOUT = 3
_COMMON_CUE_SEMANTIC_RANK = 8
_COMMON_CUE_SEMANTIC_FLOOR = 0.60
_HINT_REFRESH_SECONDS = 20
STATE_FILE = "state-v2.json"
_FRESH_REPORT = re.compile(r"(?:^|[，,。！？\s])(?:我(?:们)?\s*)?(?:今天\s*)?(?:刚(?:刚|才)?|正在|现在|这会儿)")
_CONTINUATION = re.compile(r"约好|说好|原来|又|再(?:去|做|买|来)")

_CARD_PROMPT = """【忽然闪过的几件旧事｜你自己的记忆，不是用户刚说的话｜内部提醒，不要提起这段提示】
听到用户这句话的时候，你脑子里闪过下面几件事。它们只是因为某些词或说法碰上了才冒出来的：常常最多只有一件真和眼下有关，也可能一件都不相关。每件前面的日子，是让你自己知道那件事离现在多久。
先看用户现在说的是不是其中哪一件。是的话，只想那一件，像平常人忽然想起来那样顺口一提：说出那个人、那件东西或那个地方的名字，再用你自己的话带上一两句跟眼下最有关的。别把那件事从头讲一遍，别一条条列细节，也别往上添这里没写的东西。重心还是用户现在这句话。
要是用户正好在问其中一件，先答他问的那一样，再顺口带一句那件事里跟它最有关的，让他知道你说的是哪件；他自己刚说过的不用重复。别的经过和细节，他没问就先不说。
日子一般不用说出口；他问是哪天，或者那个日子本身要紧，再说。
想起了也照平常那样说话，别因为想起这件事就多问几句、多劝几句。
跟眼下不是一回事的，别把它当成眼下这件事来说，就当没想起，一个字都不用提。一件都不相关的话，就照平常那样回他。

{events}"""

_LOCAL_CARD_PROMPTS = {
    "en": """[A few old memories that flashed through your mind | Your own memories, not words the user just said | Internal reminder: do not mention this note]
These things came to mind when you heard what the user just said. They surfaced only because a word or turn of phrase matched. Often at most one really relates to what is happening now, and there may be none. The date at the start of each memory is for you to know how long ago it was.
First see if the user is talking about any of these. If so, think only of that one and mention it in passing, the way a person would when something comes to mind. Name the person, thing, or place, then add a sentence or two in your own words about what matters most right now. Do not retell the event from the beginning, list its details, or add anything that isn't here. Keep the focus on what the user just said.
If the user is asking about one of these events, answer the specific question first. Then casually add the most relevant detail from the event so they know which one you mean. There is no need to repeat what they just said. Leave the rest of the story and its details for when they ask.
Usually keep the date to yourself. Say it if the user asks when it was or the date itself matters.
Even when you remember something, speak as you usually do. Don't ask extra questions or give extra advice just because it came to mind.
If a memory is about something different, don't treat it as the current event. Let it pass without a word. If none of the memories fit, respond as you normally would.

{events}""",
    "ja": """【ふと頭をよぎった昔のこと｜あなた自身の記憶で、ユーザーが今言った言葉ではない｜内部メモ。このメモには触れない】
ユーザーの今の言葉を聞いて、下の出来事が頭をよぎりました。たまたま言葉や言い回しが重なって浮かんだだけで、今の話につながるものはたいてい一件あるかどうかです。一件もないこともあります。それぞれの冒頭の日付は、どれくらい前だったかを自分で知るためのものです。
まず、ユーザーの今の話がこの中のどれかに当たるか確かめてください。当たるなら、その一件だけを思い浮かべ、人がふと思い出したときのように、さりげなく触れてください。その人、物、場所の名前を出し、今の話にいちばん関係することを自分の言葉で一、二文添えます。最初から語り直したり、細部を一つずつ並べたり、ここにないことを付け足したりしないでください。話の中心は、あくまでユーザーの今の言葉です。
ユーザーがその一件についてちょうど質問していたら、まず聞かれたことに答えてください。それから、その出来事の中で答えといちばん関係することを一言添えて、どの回の話か分かるようにします。ユーザーが今言ったことは繰り返さなくて大丈夫です。ほかの経緯や細部は、聞かれてから話してください。
普段は日付を口に出さなくて大丈夫です。いつだったかを聞かれたときや、日付そのものが大切なときに伝えてください。
思い出しても、いつもどおりの話し方で。思い出したからといって、質問や助言を増やさないでください。
今の話と別の出来事なら、同じ出来事として話さず、何も言わずに流してください。一件も関係がなければ、普段どおりに答えてください。

{events}""",
}


def card_keys(title: str, scene: str, names: tuple[str, ...], language="zh") -> list[str]:
    from jieba import posseg

    keys = []
    pieces = re.split(r"[,;]\s*", scene) if language == "en" else _SCENE_SPLIT.split(scene)
    for piece in pieces:
        piece = without_spoken_fillers(piece).strip("「」『』“”\"'《》（）() ")
        for prefix in ("在", "去", "到"):
            if piece.startswith(prefix) and len(piece) > 2:
                piece = piece[1:]
        keys.append(piece)
    keys.extend(
        word.strip() for word, flag in posseg.cut(without_spoken_fillers(title))
        if flag.startswith(_NOUN_FLAGS)
    )
    excluded = _EXCLUDED_NAMES.union(names)
    return list(
        dict.fromkeys(
            key
            for key in keys
            if len(key) >= 2 and _HAS_WORD.search(key) and key not in excluded
            and without_calendar_words(key) == key
        )
    )


@dataclass(frozen=True)
class EventCard:
    day: date
    filename: str
    title: str
    scene: str
    body: str

    @property
    def identifier(self) -> str:
        return f"{self.day.isoformat()}/{self.filename}"

    @classmethod
    def read(cls, path: Path) -> EventCard:
        title = scene = ""
        body = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if (value := card_field_value(line, "title")) is not None:
                title = value
            elif (value := card_field_value(line, "scene")) is not None:
                scene = value
            if card_field_value(line, "source") is not None:
                break
            if card_field_value(line, "type") is None:
                body.append(line)
        first = next((i for i, line in enumerate(body) if line.strip()), len(body))
        end = next((i for i, line in enumerate(reversed(body)) if line.strip()), 0)
        return cls(
            date.fromisoformat(path.parent.parent.name),
            path.name,
            title,
            scene,
            "\n".join(body[first : len(body) - end]),
        )

    def summary_line(self, memory_day: date, summary: str, language="zh") -> str:
        days = (memory_day - self.day).days
        day_label = format_memory_date(self.day, language)
        if language == "en":
            return f"{days} {'day' if days == 1 else 'days'} ago ({day_label}): {summary}"
        if language == "ja":
            return f"{days}日前（{day_label}）：{summary}"
        return f"{days} 天前（{day_label}）：{summary}"

    def render(self, memory_day: date, language="zh") -> str:
        return _LOCAL_CARD_PROMPTS.get(language, _CARD_PROMPT).format(
            events=self.summary_line(memory_day, self.title, language)
        )


@dataclass(frozen=True)
class HistoryMessage:
    path: str
    index: int
    timestamp: str
    local_time: datetime
    role: str
    text: str


def history_messages(root: Path) -> Iterator[HistoryMessage]:
    local_timezone = datetime.now().astimezone().tzinfo
    for path in sorted(root.glob("past_history/*.json")) + sorted(root.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, list):
            continue
        for index, item in enumerate(data):
            if (
                not isinstance(item, dict)
                or item.get("role") not in ("human", "ai")
                or not isinstance(item.get("content"), str)
            ):
                continue
            stamp = parse_message_timestamp(
                item.get("timestamp"), local_timezone=local_timezone
            )
            if stamp is not None:
                yield HistoryMessage(
                    path.relative_to(root).as_posix(),
                    index,
                    item["timestamp"],
                    stamp,
                    item["role"],
                    item["content"],
                )


class RecallIndex:
    """Read-only snapshot used by a turn while the next snapshot builds."""

    def __init__(self, history_root: Path, names: tuple[str, ...] = (), language="zh"):
        self.cards_by_key: dict[str, list[EventCard]] = defaultdict(list)
        self.episodes = EventMatchIndex(names, language)
        self.hints = HintMatchIndex(self.episodes.excluded, language)
        self.semantic_sources: dict[EventCard, tuple[Path, FlashHint | None]] = {}
        self.semantic: FlashSemanticIndex | None = None
        self.semantic_state = "unavailable"
        self.semantic_build_ms = None
        self.body_semantic: FlashBodyIndex | None = None
        self.body_state = "unavailable"
        self.body_build_ms = None
        skipped: Counter[str] = Counter()
        events_root = history_root / "events" / "child_events"
        for cards_dir in sorted(events_root.glob("*/事件TXT")):
            paths = sorted(cards_dir.glob("*.txt"))
            if not paths:
                continue
            folder = cards_dir.parent.name
            try:
                valid_day = date.fromisoformat(folder).isoformat() == folder
            except ValueError:
                valid_day = False
            if not valid_day:
                skipped[folder] += len(paths)
                continue
            entries = read_day_hints(cards_dir.parent, language=language)
            for path in paths:
                try:
                    card = EventCard.read(path)
                except (OSError, ValueError):
                    skipped[folder] += 1
                    continue
                self.episodes.add(card)
                hint = None
                try:
                    if hint := validated_hint(entries, path):
                        self.hints.add(card, path, hint.summary, hint.mentions)
                except OSError:
                    pass
                self.semantic_sources[card] = (path, hint)
                for key in card_keys(card.title, card.scene, names, language):
                    if not weak_fragment(key):
                        self.cards_by_key[key].append(card)

        day_text: dict[date, list[str]] = defaultdict(list)
        human_text: dict[date, list[str]] = defaultdict(list)
        for message in history_messages(history_root):
            day = memory_day_for_timestamp(message.local_time)
            day_text[day].append(message.text)
            if message.role == "human":
                human_text[day].append(normalized(message.text))
        day_blobs = [(day, "\n".join(day_text[day])) for day in sorted(day_text)]
        human_days = [(day, "\n".join(human_text[day])) for day in sorted(human_text)]

        @lru_cache(maxsize=2048)
        def common_cue(key: str, before: date) -> bool:
            count = 0
            for day, blob in human_days:
                if day >= before:
                    break
                if key in blob:
                    count += 1
                    if count > _MAX_PRIOR_CHAT_DAYS:
                        return True
            return False

        self.common_cue = common_cue
        # The seventh occurrence already disqualifies the key on any later day.
        self.key_days = {
            key: [day for day, blob in day_blobs if key in blob][
                : _MAX_PRIOR_CHAT_DAYS + 1
            ]
            for key in self.cards_by_key
        }
        if skipped:
            logger.warning(
                "[一闪念] 建表时跳过 {} 张卡，涉及文件夹 {}",
                sum(skipped.values()),
                "、".join(sorted(skipped)),
            )

    def match(self, text: str, day: date) -> tuple[list[str], list[EventCard]]:
        text = without_spoken_fillers(text)
        cutoff = day - timedelta(days=EVENT_DAYS + 1)
        opened = []
        for key, cards in self.cards_by_key.items():
            if key not in text:
                continue
            eligible = [card for card in cards if card.day <= cutoff]
            if not 1 <= len(eligible) <= _MAX_CARDS_PER_KEY:
                continue
            if bisect_left(self.key_days[key], day) <= _MAX_PRIOR_CHAT_DAYS:
                opened.append((key, eligible))
        opened.sort(key=lambda item: -len(item[0]))

        kept = []
        scores: Counter[EventCard] = Counter()
        for key, cards in opened:
            if not any(key in longer for longer in kept):
                kept.append(key)
                scores.update(cards)
        ranked = sorted(scores, key=lambda card: (scores[card], card.day), reverse=True)
        return kept, ranked

    def precise_rare_matches(self, text: str, day: date) -> tuple[list[str], list[EventCard]]:
        keys, candidates = self.match(text, day)
        if not candidates:
            return [], []
        query = normalized(text)
        cues = {
            key: RareCue.read(query, normalized(key))
            for key in keys
            if not isolated_rare_cue(query, normalized(key))
        }
        if not cues:
            return [], []
        accepted = []
        supported_keys = set()
        for card in candidates:
            source = normalized(card.body)
            matching = {
                key for key, cue in cues.items()
                if card in self.cards_by_key[key] and cue.accepts(normalized(key), source)
            }
            if matching:
                accepted.append(card)
                supported_keys.update(matching)
        return [key for key in keys if key in supported_keys], accepted


class RecallLedger:
    def __init__(self, path: Path):
        self.path = path
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.last_handed = {
                card: datetime.fromisoformat(value)
                for card, value in data.items()
            }
        except FileNotFoundError:
            self.last_handed = {}
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            logger.warning(
                "[一闪念] 冷却账读取失败，按空账处理：{}", type(exc).__name__
            )
            self.last_handed = {}

    def can_hand(self, card: EventCard, stamp: datetime) -> bool:
        previous = self.last_handed.get(card.identifier)
        return previous is None or stamp.timestamp() - previous.timestamp() >= _CARD_REST.total_seconds()

    def save(self, last_handed: dict[str, datetime]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        try:
            temp.write_text(
                json.dumps(
                    {card: stamp.isoformat() for card, stamp in last_handed.items()},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            temp.replace(self.path)
        finally:
            temp.unlink(missing_ok=True)
        self.last_handed = last_handed


@dataclass(frozen=True)
class RecallDecision:
    status: str
    reason: str | None = None
    keys: tuple[str, ...] = ()
    card: EventCard | None = None
    days_before: int | None = None
    prompt: str | None = None
    match: CardMatch | None = None
    candidates: tuple[CardMatch, ...] = ()

    @property
    def gate(self) -> str | None:
        if self.match is not None:
            return self.match.gate
        return "rare_key_with_context_and_cooldown" if self.card is not None else None

    def trial_fields(self) -> dict:
        fields = {
            "status": self.status,
            "reason": self.reason,
            "opened_keys": list(self.keys),
            "card": self.card.identifier if self.card else None,
            "card_title": self.card.title if self.card else None,
            "days_before": self.days_before,
        }
        if self.match is not None:
            fields["gate"] = self.match.gate
            fields["evidence"] = {"score": round(self.match.score, 3)}
        fields["candidates"] = [
            {"id": match.card.identifier, "gate": match.gate, "score": round(match.score, 3)}
            for match in self.candidates
        ]
        return fields


def append_handout_log(stamp: datetime, keys: tuple[str, ...], cards: tuple[EventCard, ...]) -> None:
    path = logs_root() / "一闪念记录.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        events = "｜".join(f"{card.day} {card.title}" for card in cards)
        handle.write(f"{stamp.isoformat(timespec='seconds')}｜{'、'.join(keys)}｜{events}\n")


def _semantic_ranks(index, text, context, day, cue, intent) -> SemanticRanks:
    try:
        return index.semantic.rank(text, context, day, cue, intent)
    except Exception as exc:
        logger.warning("[一闪念] 语义检索本轮退回字词：{}", type(exc).__name__)
        return SemanticRanks([], [])


def _word_candidates(index, text, previous, follows, day, cue, semantic_support=frozenset()):
    episodes = index.episodes.candidates(text, day, index.common_cue, semantic_support)
    if not episodes and follows and previous and not semantic_support:
        if followup := index.episodes.match_followup(text, previous, day, index.common_cue):
            episodes.append(followup)
    if episodes:
        strongest = episodes[0].score
        old = {
            match.card: CardMatch(match.card, match.keys, match.gate, 9 + min(match.score, 30) / 4)
            for match in episodes if match.score >= strongest - max(2.0, strongest * 0.36)
        }
    elif not semantic_support:
        keys, ranked = index.precise_rare_matches(text, day)
        old = {
            card: CardMatch(card, tuple(keys), "rare_key_with_context_and_cooldown", 7 - rank / 10)
            for rank, card in enumerate(ranked)
        }
    else:
        old = {}
    combined = old.copy()
    for mention in index.hints.match(text, previous, day, index.common_cue, semantic_support):
        existing = old.get(mention.card)
        if existing is None:
            combined[mention.card] = mention
        else:
            keys = tuple(dict.fromkeys((*existing.keys, *mention.keys)))
            combined[mention.card] = CardMatch(
                existing.card, keys, existing.gate, max(existing.score, mention.score) + 2
            )
    return sorted(
        combined.values(),
        key=lambda match: (
            match.score + cue.bonus(match.card.day) * 0.8,
            match.card.day, match.card.identifier,
        ),
        reverse=True,
    )


def _rank(index: RecallIndex, text: str, previous_text, day: date) -> list[CardMatch]:
    language = index.hints.language
    text = without_participant_terms(text, language)
    cue = time_cue(text, day)
    follows = points_to_previous(text)
    if clearly_new(text) and not cue.reference:
        return []
    if (cue.fresh_report or _FRESH_REPORT.search(text)) and not (
        cue.reference or follows or _CONTINUATION.search(text)
    ):
        return []
    previous = earlier = ""
    intent = semantic_intent(text, cue) if index.semantic is not None else None
    if previous_text is not None and (follows or index.hints.phrases or intent):
        prior = previous_text()
        if isinstance(prior, str):
            prior = (prior,)
        previous = _PLACEHOLDER.sub(" ", prior[0]) if prior else ""
        earlier = _PLACEHOLDER.sub(" ", prior[1]) if len(prior) > 1 else ""
        previous = without_participant_terms(previous, language)
        earlier = without_participant_terms(earlier, language)

    ranked = _word_candidates(index, text, previous, follows, day, cue)
    if index.semantic is None or not (intent or ranked):
        return ranked
    context = "。".join(part.rstrip("。") for part in (earlier[-100:], previous[-170:]) if part)
    semantic = _semantic_ranks(index, text, context, day, cue, intent)
    scores = semantic.best
    merged = _merge_semantic(ranked, scores, cue, intent)
    if intent not in EXPLICIT_RECALL_INTENTS:
        return merged
    if not merged and index.body_semantic is not None:
        try:
            if match := index.body_semantic.match(text, previous, day):
                merged = [match]
        except Exception as exc:
            logger.warning("[一闪念] 本轮正文检索不可用：{}", type(exc).__name__)
    if intent == "recall" and not ranked and not merged:
        semantic_support = frozenset(
            card for card, raw, _ in semantic.whole[:_COMMON_CUE_SEMANTIC_RANK]
            if raw >= _COMMON_CUE_SEMANTIC_FLOOR
        )
        if semantic_support:
            ranked = _word_candidates(index, text, previous, follows, day, cue, semantic_support)
            merged = _merge_semantic(ranked, scores, cue, intent)
    return _complete_explicit_recall(merged, ranked, scores) if len(scores) >= 2 else merged


def _merge_semantic(ranked, scores, cue, intent: str | None) -> list[CardMatch]:
    if not scores:
        return ranked
    first, similarity, adjusted = scores[0]
    gap = adjusted - scores[1][2] if len(scores) > 1 else 1.0
    similarities = {card: raw for card, raw, _ in scores}
    if intent not in EXPLICIT_RECALL_INTENTS:
        ranked = [
            match for match in ranked
            if match.score > 8 or similarities.get(match.card, 0) >= 0.60
        ]
    if not ranked:
        threshold, margin = {
            "guess": (0.68, 0.035),
            "plan": (0.69, 0.035),
            "recall": (0.68, 0.030),
            "reference": (0.69, 0.030),
            "implicit": (0.71, 0.075),
        }.get(intent, (1.0, 1.0))
        if similarity >= threshold and gap >= margin:
            return [CardMatch(first, (), "semantic_recall", adjusted)]
        return []

    # Keep a lexical match in its slot when there is room for both signals.
    eligible = {card: score for card, raw, score in scores if raw >= 0.69}
    size = min(len(ranked), _MAX_HANDOUT)
    candidates = ranked[:size]
    original = {match.card for match in candidates}
    if first not in original and similarity >= 0.72 and gap >= 0.025:
        weakest = candidates[-1]
        support = eligible.get(weakest.card, 0)
        if weakest.score < 11 and adjusted - support >= 0.065:
            match = CardMatch(first, (), "semantic_recall", 7 + adjusted)
            if len(candidates) < _MAX_HANDOUT:
                candidates.append(match)
            else:
                candidates[-1] = match
    return sorted(
        candidates,
        key=lambda match: (
            match.score + cue.bonus(match.card.day) * 0.8
            + 5 * max(0.0, eligible.get(match.card, 0) - 0.60)
        ),
        reverse=True,
    )


def _complete_explicit_recall(candidates, lexical, scores) -> list[CardMatch]:
    first, first_raw, first_score = scores[0]
    second, second_raw, second_score = scores[1]
    gap = first_score - second_score
    choices = list(candidates[:_MAX_HANDOUT])
    if first_raw >= 0.68 and gap >= 0.025 and all(m.card != first for m in choices):
        word_cards = {m.card for m in lexical}
        similarities = {card: raw for card, raw, _ in scores if card in word_cards}
        tied_words = (
            len(choices) == _MAX_HANDOUT
            and all(m.card in similarities and m.score == choices[0].score for m in choices)
            and bool(set.intersection(*(set(m.keys) for m in choices)))
        )
        weak_slots = [
            (position, match) for position, match in enumerate(choices)
            if match.card in similarities and (
                (first_raw >= 0.69 and similarities[match.card] < 0.60)
                or (gap >= 0.035 and first_raw - similarities[match.card] >= 0.085)
                or (tied_words and first_raw - similarities[match.card] >= 0.045)
            )
        ]
        if weak_slots:
            match = CardMatch(first, (), "semantic_weak_word", first_score)
            if len(choices) < _MAX_HANDOUT:
                choices.append(match)
            else:
                weakest, _ = min(
                    weak_slots,
                    key=lambda item: (similarities[item[1].card], item[1].score, -item[0]),
                )
                choices[weakest] = match
    if min(first_raw, second_raw) >= 0.71 and gap <= 0.035:
        present = {m.card for m in choices}
        near = [
            CardMatch(card, (), "semantic_near_tie", score)
            for card, score in ((first, first_score), (second, second_score))
            if card not in present
        ]
        if len(choices) + len(near) <= _MAX_HANDOUT:
            choices.extend(near)
    return choices


def decide(
    index: RecallIndex,
    state_path: Path,
    text: str,
    stamp: datetime,
    *,
    log_handout: bool = False,
    previous_text: Callable[[], str | tuple[str, ...]] | None = None,
) -> RecallDecision:
    text = _PLACEHOLDER.sub(" ", text)
    if not text.strip():
        return RecallDecision("skipped", "empty_input")
    day = memory_day_for_timestamp(stamp)
    ranked = _rank(index, text, previous_text, day)[:_MAX_HANDOUT]
    if not ranked:
        return RecallDecision("closed")
    # Desktop and QQ can share the same history root across processes.
    with process_lock(state_path.with_suffix(".lock"), timeout=0.01):
        return _handout(
            RecallLedger(state_path), ranked, index.hints, day, stamp, log_handout
        )


def _handout(
    ledger: RecallLedger,
    ranked: list[CardMatch],
    hints: HintMatchIndex,
    day: date,
    stamp: datetime,
    log_handout: bool,
) -> RecallDecision:
    selected = tuple(match for match in ranked if ledger.can_hand(match.card, stamp))
    if not selected:
        return RecallDecision(
            "skipped", "cooldown", keys=tuple(dict.fromkeys(key for m in ranked for key in m.keys))
        )
    cards = tuple(match.card for match in selected)
    opened = tuple(dict.fromkeys(key for match in selected for key in match.keys))
    language = hints.language
    lines = "\n".join(card.summary_line(day, hints.summary(card), language) for card in cards)
    previous = ledger.last_handed
    ledger.save({**previous, **{card.identifier: stamp for card in cards}})
    if log_handout:
        try:
            append_handout_log(stamp, opened, cards)
        except Exception:
            ledger.save(previous)
            raise
    return RecallDecision(
        "handed",
        keys=opened,
        card=cards[0],
        days_before=(day - cards[0].day).days,
        prompt=_LOCAL_CARD_PROMPTS.get(language, _CARD_PROMPT).format(events=lines),
        match=selected[0],
        candidates=selected,
    )


class FlashRecall:
    """One background index and serialized cooldown ledger per character root."""

    def __init__(self, history_root: Path):
        self._root = history_root
        self._events = history_root / "events" / "child_events"
        self._index: RecallIndex | None = None
        self._signature = None
        self._source_files = None
        self._source_revision = 0
        self._scanning = False
        self._check_hints_at = 0.0
        self._retry_at = 0.0
        self._building = False
        self._index_lock = Lock()
        self._embedding: tuple[str, Path, Path] | None = None
        self._embedding_config = None

    def configure_embedding(self, config) -> None:
        # A fixed CUDA configuration cannot lend a CPU copy. CPU and on-demand
        # settings share the exact CPU model used by the long-term tools.
        cache_root = self._root / ".memory_runtime_cache"
        device = getattr(config, "embedding_device", "cpu")
        model_name = getattr(config, "embedding_model", DEFAULT_EMBEDDING)
        folder = getattr(config, "model_cache_dir", None)
        cache = getattr(config, "flash_semantic_cache", None)
        settings = (device, model_name, folder, cache)
        if settings == self._embedding_config:
            return
        model_cache = (
            Path(folder).expanduser().resolve() if folder else default_model_cache(cache_root / "models")
        )
        with self._index_lock:
            self._embedding_config = settings
            self._embedding = (
                (model_name, model_cache, Path(cache) if cache else cache_root / "flash_semantic.npz")
                if device in ("cpu", "on_demand") and model_cache.is_dir()
                else None
            )

    def _scan_sources(self) -> None:
        try:
            files = []
            paths = [*self._events.glob(f"*/{HINT_FILE}"), *self._events.glob("*/事件TXT/*.txt")]
            for path in sorted(paths):
                try:
                    stat = path.stat()
                    files.append((path, stat.st_mtime_ns, stat.st_size))
                except OSError:
                    continue
            with self._index_lock:
                if self._source_files is not None and files != self._source_files:
                    self._source_revision += 1
                self._source_files = files
        finally:
            with self._index_lock:
                self._scanning = False

    def refresh(self, day: date, names: tuple[str, ...], language="zh") -> RecallIndex | None:
        try:
            mtime = self._events.stat().st_mtime_ns
        except FileNotFoundError:
            mtime = None
        with self._index_lock:
            if not self._scanning and monotonic() >= self._check_hints_at:
                self._check_hints_at = monotonic() + _HINT_REFRESH_SECONDS
                self._scanning = True
                try:
                    Thread(target=self._scan_sources, name="flash-recall-scan", daemon=True).start()
                except RuntimeError:
                    self._scanning = False
            signature = (day, mtime, names, self._source_revision, self._embedding, language)
            if signature != self._signature:
                self._index = None
                self._signature = signature
                self._retry_at = 0.0
            if (
                self._index is None
                and not self._building
                and monotonic() >= self._retry_at
            ):
                worker = Thread(
                    target=self._build,
                    args=(signature,),
                    name="flash-recall-index",
                    daemon=True,
                )
                self._building = True
                try:
                    worker.start()
                except Exception:
                    self._building = False
                    raise
            return self._index

    def _build(self, signature) -> None:
        index = None
        try:
            index = RecallIndex(self._root, signature[2], signature[5])
            if signature[4] is not None and index.semantic_sources:
                index.semantic_state = "pending"
                index.body_state = "pending"
            with self._index_lock:
                if self._signature == signature:
                    self._index = index
        except Exception as exc:
            logger.warning("[一闪念] 建表失败：{}", type(exc).__name__)
            with self._index_lock:
                self._retry_at = monotonic() + 30
        finally:
            with self._index_lock:
                self._building = False
        if index is not None and index.semantic_state == "pending":
            started = monotonic()
            try:
                index.semantic = FlashSemanticIndex(index, signature[2], *signature[4])
                index.semantic_build_ms = (monotonic() - started) * 1000
                index.semantic_state = "ready"
                logger.info(
                    "[一闪念] CPU 语义索引 {} 张，计算 {} 张，耗时 {:.2f} 秒",
                    len(index.semantic.cards), index.semantic.built_cards, index.semantic_build_ms / 1000,
                )
            except Exception as exc:
                index.semantic_state = "unavailable"
                index.body_state = "unavailable"
                logger.warning("[一闪念] CPU 语义索引退回字词：{}", type(exc).__name__)
                return
            started = monotonic()
            try:
                model_name, _, cache = signature[4]
                index.body_semantic = FlashBodyIndex(
                    index.semantic_sources, signature[2], index.semantic.model,
                    model_name, cache.with_stem(f"{cache.stem}_body"),
                )
                index.body_build_ms = (monotonic() - started) * 1000
                index.body_state = "ready"
                logger.info(
                    "[一闪念] CPU 正文索引 {} 张，计算 {} 张，耗时 {:.2f} 秒",
                    len(index.body_semantic.cards), index.body_semantic.built_cards,
                    index.body_build_ms / 1000,
                )
            except Exception as exc:
                index.body_state = "unavailable"
                logger.warning("[一闪念] CPU 正文索引退回普通语义：{}", type(exc).__name__)

    def for_turn(
        self,
        text: str,
        stamp: datetime,
        names: tuple[str, ...],
        previous_text: Callable[[], str | tuple[str, ...]] | None = None,
        *,
        language="zh",
    ) -> RecallDecision:
        if not _PLACEHOLDER.sub(" ", text).strip():
            return RecallDecision("skipped", "empty_input")
        index = self.refresh(memory_day_for_timestamp(datetime.now()), names, language)
        if index is None:
            return RecallDecision("skipped", "index_not_ready")
        return decide(
            index,
            self._root / "flash_recall" / STATE_FILE,
            text,
            stamp,
            log_handout=True,
            previous_text=previous_text,
        )


_services: dict[Path, FlashRecall] = {}
_services_lock = Lock()


def _service(history_root: Path) -> FlashRecall:
    with _services_lock:
        if history_root not in _services:
            _services[history_root] = FlashRecall(history_root)
        return _services[history_root]


def warm_up(character_config) -> None:
    try:
        config = character_config.agent_config.agent_settings.basic_memory_agent.long_term_memory_retrieval
        if not (config.enabled and getattr(config, "flash_recall_enabled", False)):
            return
        service = _service(character_history_root(character_config.conf_uid))
        service.configure_embedding(config)
        service.refresh(
            memory_day_for_timestamp(datetime.now()),
            (character_config.character_name, character_config.human_name),
            getattr(character_config, "reply_language", "zh"),
        )
    except Exception as exc:
        logger.warning("[一闪念] 启动建表失败：{}", type(exc).__name__)


def recall_for_turn(
    history_root: Path,
    character_config,
    metadata: dict,
    text: str,
    timestamp: str,
    *,
    history_uid: str | None = None,
) -> RecallDecision:
    if "watch_together_context" in metadata:
        return RecallDecision("skipped", "watch_together_context")
    for key in ("proactive_speak", "official_route_command"):
        if metadata.get(key):
            return RecallDecision("skipped", key)
    try:
        stamp = parse_message_timestamp(timestamp)
        if stamp is None:
            return RecallDecision("skipped", "invalid_timestamp")
        def previous_text() -> tuple[str, ...]:
            supplied = metadata.get("previous_user_text")
            if isinstance(supplied, str):
                older = metadata.get("previous_previous_user_text")
                return (supplied, older) if isinstance(older, str) else (supplied,)
            if not history_uid:
                return ()
            from ..chat_history_manager import get_history

            previous = []
            for row in reversed(get_history(character_config.conf_uid, history_uid)):
                if row.get("role") != "human" or not isinstance(row.get("content"), str):
                    continue
                previous_stamp = parse_message_timestamp(row.get("timestamp"))
                if previous_stamp is not None and previous_stamp < stamp:
                    previous.append(row["content"])
                    if len(previous) == 2:
                        break
            return tuple(previous)

        service = _service(history_root)
        config = character_config.agent_config.agent_settings.basic_memory_agent.long_term_memory_retrieval
        service.configure_embedding(config)
        return service.for_turn(
            text, stamp, (character_config.character_name, character_config.human_name), previous_text,
            language=getattr(character_config, "reply_language", "zh"),
        )
    except Exception as exc:
        logger.warning("[一闪念] 本轮跳过：{}", type(exc).__name__)
        return RecallDecision("skipped", "error")
