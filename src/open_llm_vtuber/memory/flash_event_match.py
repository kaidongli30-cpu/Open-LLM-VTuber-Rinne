"""Find specific evidence in published event cards for the current utterance."""

from __future__ import annotations

from .child_event_card import HEADER_LABELS

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

from .flash_event_time import without_calendar_words

if TYPE_CHECKING:
    from .flash_recall import EventCard

_CLAUSES = re.compile(r"[^，。！？；、,;!?\n]+")
_CHINESE = re.compile(r"[一-鿿]+")
_PRODUCT = re.compile(r"[a-z][a-z0-9_+.#-]*")
_EN_WORD = re.compile(r"[a-z][a-z0-9_+#-]*")
_JA_RUN = re.compile(r"[一-鿿ぁ-ゖァ-ヺー]+")
_EN_STOP = frozenset(
    "about also and are been but can could did does for from had has have her here him his how "
    "into its just like me might more my now one only our out said she should some than that the "
    "their them then there these they this those through too use was were what when where which "
    "who will with would you your not remember yesterday today".split()
)
_JA_STOP = frozenset("について しました していた だった と思う のこと それは これは あれは という でした いった".split())
_PARTICIPANT_TERMS = re.compile(
    r"(?<![a-z0-9])(?:rinne|(?:the\s+)?user|darling|dear(?:est)?|honey|sweetheart|"
    r"sweetie|babe|baby|(?:my\s+)?(?:wife|love))(?![a-z0-9])|"
    r"ユーザー|ユ一ザ一|使用者|凜祢|凛祢|りんね|リンネ|ダーリン|ハニー|奥さん|"
    r"親愛なる|あなた|用户|亲爱的?|老婆",
    re.IGNORECASE,
)
_QUANTITY = re.compile(
    r"(?<![a-z0-9])\d+(?:\.\d+)?(?:千万|百万|十万|万|千|日元|元|块钱)(?![a-z0-9])"
)
_FRAGMENT = re.compile(
    r"(?:v(?:er(?:sion)?)?[.-]?\d+(?:\.\d+)*|[kmgt](?:i?b)?|"
    r"\d+(?:\.\d+)?[kmgt](?:i?b)?|pro|max|plus|mini|[a-z]盘)"
)
_REFERENCE = re.compile(
    r"之前|以前|当时|上次|上回|前天|昨[天晚]|那[天晚次回年件把张份个笔]|"
    r"还记得|记不记得|说过|说起|说到|来着"
)
_FOLLOWUP = re.compile(r"那(?:间|家|把|件|张|趟|笔|份|套|辆|本|副|次|条)")
_CATEGORY = re.compile(r"什么(?:样的|才?算)|哪[种类]|(?:算不算|属于|本意|什么意思)")
_CONTINUING = re.compile(r"还(?:是|在|得|要)|仍(?:然|旧|在)|(?:又|再)[^，。！？]{0,8}(?:了|一遍|一次)")
_OTHER_OWNER = re.compile(
    r"(?:邻居|同学|朋友|同事|室友|别人)(?:家|自己)?的|"
    r"(?:帮|替|给|陪)(?:我(?:的)?|一个)?(?:邻居|同学|朋友|同事|室友|别人)"
)
_SPOKEN_FILLER = re.compile(
    r"是不是|想不起来|一直在|(?:我)?(?:跟|和|对)你(?:说|讲)(?:过|了)?|我跟你|"
    r"你(?:刚)?(?:说|讲)过|[你我](?:定|说|提|讲|问)的"
)
_STOP = frozenset(
    """darling 亲爱 亲爱的 老婆 时候 事情 东西 问题 已经 现在 之前 以后 后来
    其实 结果 最后 一直 今天 明天 昨天 一起 自己 怎么 什么 知道 记得 觉得
    回来 还有 没有 可能 还是 然后 开始 结束 时间 看到 出来 发现 听到
    看见 感觉 差不多 打算 安排 计划 决定 准备 以为 喜欢 听见 回家 继续
    告诉 想到 意思 发生 说话 明白 应该 过去 出去 起来 想起 希望 估计
    记忆 当时 以前 这样 好像 确认 测试""".split()
)


def normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def weak_fragment(key: str) -> bool:
    return bool(_FRAGMENT.fullmatch(normalized(key)))


def without_spoken_fillers(text: str) -> str:
    """Remove conversational glue from word evidence, while preserving clause cues."""
    return _SPOKEN_FILLER.sub(" ", text)


def content_word(tag: str) -> bool:
    return tag.startswith(("n", "v", "a", "eng"))


def without_participant_terms(text: str, language: str) -> str:
    return text if language == "zh" else _PARTICIPANT_TERMS.sub(" ", text)


def _terms(text: str, excluded: frozenset[str], language="zh"):
    if language != "zh":
        text = without_participant_terms(without_calendar_words(text), language)
        words = {
            word: "eng" for word in _EN_WORD.findall(text)
            if len(word) >= 3 and word not in _EN_STOP and word not in excluded
            and not weak_fragment(word)
        }
        if language == "ja":
            for run in _JA_RUN.findall(text):
                for i in range(len(run) - 2):
                    word = run[i : i + 3]
                    if word not in _JA_STOP and word not in excluded:
                        words[word] = "n"
            # Two kanji often name a concrete subject by themselves.
            words.update((word, "n") for word in _CHINESE.findall(text)
                         if len(word) == 2 and word not in excluded)
        return words
    from jieba import get_FREQ, posseg

    text = without_spoken_fillers(without_calendar_words(text))
    terms = {quantity: "quantity" for quantity in _QUANTITY.findall(text)}
    previous = None
    for word, tag in posseg.cut(text):
        if len(word) >= 2 and word not in excluded and not weak_fragment(word):
            if _PRODUCT.fullmatch(word) or (
                _CHINESE.fullmatch(word) and tag.startswith(("n", "v", "a", "t", "b", "l", "i"))
            ):
                terms[word] = tag
                if tag == "n" and len(word) == 3 and (get_FREQ(word[1:]) or 0) >= 30:
                    suffix = word[1:]
                    if suffix not in excluded and _CHINESE.fullmatch(suffix):
                        terms.setdefault(suffix, "noun_suffix")
        # A short expression can be segmented differently in a title and in
        # conversation. Join short tokens without cutting a name in half.
        if previous is not None:
            left, left_tag = previous
            if len(left) == 1 and left_tag.startswith(("n", "v", "a")):
                pairs = ()
                if len(word) == 1 and tag.startswith(("n", "v", "m", "t")):
                    pairs = (left + word,)
                elif len(word) == 2 and tag.startswith("t"):
                    pairs = (left + word[:1], left + word)
                for pair in pairs:
                    if pair not in excluded and _CHINESE.fullmatch(pair):
                        terms.setdefault(pair, "compound")
        previous = word, tag
    return terms


def _passages(text: str):
    # Put neighboring clauses together to retain subject and action without
    # treating unrelated details on opposite ends of a card as corroboration.
    prior = ""
    for clause in _CLAUSES.findall(text):
        if len(clause) > 120:
            for start in range(0, len(clause), 60):
                yield clause[start:start + 120]
                if start + 120 >= len(clause):
                    break
        elif prior and len(prior) + len(clause) <= 120:
            yield prior + "，" + clause
        else:
            yield clause
        prior = clause


def _independent(words, frequency):
    kept = []
    for word in sorted(words, key=lambda word: (-len(word), frequency[word], word)):
        if not any(word in longer for longer in kept):
            kept.append(word)
    return kept


@dataclass(frozen=True)
class CardMatch:
    card: EventCard
    keys: tuple[str, ...]
    gate: str
    score: float


class EventMatchIndex:
    def __init__(self, names: tuple[str, ...], language="zh"):
        self.language = language
        self.excluded = _STOP.union(normalized(name) for name in names if name)
        self.passages: list[tuple[EventCard, frozenset[str]]] = []
        self.titles: dict[EventCard, frozenset[str]] = {}
        self.postings: dict[str, list[int]] = defaultdict(list)
        self.frequency: Counter[str] = Counter()

    def add(self, card: EventCard) -> None:
        body = " ".join(
            line for line in card.body.splitlines()
            if not line.startswith(HEADER_LABELS)
        )
        title = frozenset(_terms(normalized(card.title), self.excluded, self.language))
        self.titles[card] = title
        seen = set()
        for terms in (title, *(
            frozenset(_terms(passage, self.excluded, self.language))
            for passage in _passages(normalized(body))
        )):
            if not terms:
                continue
            position = len(self.passages)
            self.passages.append((card, terms))
            for word in terms:
                self.postings[word].append(position)
            seen.update(terms)
        self.frequency.update(seen)

    def match(self, text: str, day: date, common_cue=None) -> tuple[CardMatch | None, str | None]:
        ranked = self.candidates(text, day, common_cue)
        if len(ranked) > 1 and ranked[0].score - ranked[1].score < 1.0:
            return None, "ambiguous_event"
        return (ranked[0], None) if ranked else (None, None)

    def candidates(self, text: str, day: date, common_cue=None, semantic_support=frozenset()) -> list[CardMatch]:
        best: dict[EventCard, CardMatch] = {}
        size = len(self.titles)
        common_limit = min(30, max(3, size // 18))
        distinctive_limit = min(8, max(2, size // 75))
        for passage in _passages(normalized(text)):
            query = _terms(passage, self.excluded, self.language)
            reference = bool(_REFERENCE.search(passage))
            continuing = bool(_CONTINUING.search(passage))
            if _CATEGORY.search(passage) or _OTHER_OWNER.search(passage):
                continue
            positions = {
                position for word in query if self.frequency[word] <= common_limit
                for position in self.postings.get(word, ())
            }
            for position in positions:
                card, local = self.passages[position]
                days_before = (day - card.day).days
                if days_before < 1:
                    continue
                title = self.titles[card]
                keys = _independent(
                    (word for word in local.intersection(query) if self.frequency[word] <= common_limit),
                    self.frequency,
                )
                subjects = [
                    word for word in keys
                    if query[word].startswith(("n", "b", "t", "eng")) or word in title
                ]
                if not subjects:
                    continue
                has_specific_support = reference or any(
                    len(word) >= 3 or query[word].startswith(("v", "a", "t", "quantity"))
                    for word in keys
                )
                if len(keys) >= 2 and has_specific_support:
                    gate = "corroborated_episode"
                elif any(
                    word in title and self.frequency[word] <= distinctive_limit
                    and (common_cue is None or not common_cue(word, day))
                    and (
                        len(word) >= 3
                        or (days_before <= 3 and reference)
                        or (days_before <= 4 and continuing and query[word].startswith("n"))
                    )
                    for word in subjects
                ):
                    gate = "distinctive_title"
                elif card in semantic_support and common_cue is not None and any(
                    word in title and self.frequency[word] <= distinctive_limit
                    and content_word(query[word]) and common_cue(word, day)
                    for word in subjects
                ):
                    gate = "semantic_confirmed_title"
                else:
                    continue
                score = sum(
                    min(6.0, math.log2((size + 1) / self.frequency[word]))
                    + (1.5 if word in title else 0.0)
                    for word in keys
                )
                if days_before <= 4 and (reference or continuing):
                    score += 1.6
                match = CardMatch(card, tuple(keys), gate, score)
                if card not in best or score > best[card].score:
                    best[card] = match
        return sorted(best.values(), key=lambda match: (match.score, match.card.identifier), reverse=True)

    def match_followup(self, text: str, previous: str, day: date, common_cue=None) -> CardMatch | None:
        match, _ = self.match(previous, day, common_cue)
        if match is None:
            return None
        query = normalized(text)
        if _OTHER_OWNER.search(query) or _CATEGORY.search(query):
            return None
        # References borrow the previous topic only if the current turn also
        # contains one of the terms that supported that same card.
        query_terms = _terms(query, self.excluded, self.language)
        linked = tuple(
            word for word in match.keys
            if word in query_terms and query_terms[word] != "quantity"
        )
        if not linked:
            return None
        return CardMatch(match.card, linked, "corroborated_previous_turn", match.score)


def points_to_previous(text: str) -> bool:
    return _FOLLOWUP.search(text) is not None


def isolated_rare_cue(text: str, key: str) -> bool:
    from jieba import posseg

    if len(key) > 2 or text.strip(" ！？!?。") == key or _REFERENCE.search(text):
        return False
    if _CATEGORY.search(text) or _OTHER_OWNER.search(text):
        return True
    return any(
        word == key and tag.startswith("nr")
        for word, tag in posseg.cut(text)
    ) or bool(re.search(r"(?:想|要|打算)(?:吃|喝|买|找)", text))
