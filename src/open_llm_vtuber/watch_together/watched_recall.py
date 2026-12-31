"""What was watched together, handed to one chat turn when the words call for it
(MON-348).

Only local files under ``watch_together`` are read; nothing is asked of a model
and nothing is written. Nothing is carried from turn to turn either: a turn that
does not point at a film gets nothing at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
import re
import threading
import time

from loguru import logger

from ..memory.message_time_context import (
    memory_day_for_timestamp,
    parse_message_timestamp,
)
from ..prompt_locale import localized_text
from ..reply_language import normalize_reply_language
from .perception import PROMPT_VERSION
from .settings import AUTOSAVE_SECONDS
from .series_cast import MIN_SLICES, _mention, _records, is_name
from .state import watch_root

# A whole card may not be longer than this; then dialogue goes, then the film
# said later is cut down to its summary and the stretch the words point at.
CARD_LIMIT = 12000
# Characters of a film's summary, and of a film that was cut down.
CARD_CHARS = 1500
# Consecutive 45 s slices around the best match; their dialogue goes along.
WINDOW_SLICES = 10
# Seconds of a slice that may be missing from what was played (seeks, rounding).
UNWATCHED_TOLERANCE = 3.0
# A record still marked interrupted and saved this lately is the film on now.
RUNNING_SECONDS = 2.5 * AUTOSAVE_SECONDS
# Older words of the user than this are a different conversation.
FOLLOW_MINUTES = 30

_EPISODE_CODE = re.compile(r"(?<![A-Za-z0-9])S(\d{1,2})[ ._-]*E(\d{1,3})", re.I)
_NUMBER = r"[0-9零一二两三四五六七八九十]{1,3}"
_SEASON_WORD = re.compile(rf"第\s*({_NUMBER})\s*[季期]|season\s*(\d{{1,2}})", re.I)
_EPISODE_WORD = re.compile(
    rf"第\s*({_NUMBER})\s*[集话話]|(?<![A-Za-z])(?:episode|ep)\s*(\d{{1,3}})", re.I
)
_LAST_EPISODE = re.compile(
    r"上一[集话話]|上集(?![市团合体结中])|前一集|前回|(?:previous|last) episode", re.I
)
# Pointing at a film without naming it: "昨晚看的那部", "昨天那部电影".
_DAY_WORD = r"(昨天|昨晚|昨夜|前天|今天|今晚|刚才|刚刚|上次|那天|那晚)"
_POINTER = re.compile(
    rf"{_DAY_WORD}[^，。！？,!?]{{0,6}}?(?:看的|看过的|陪看的)"
    r"(?=(?:那|这)?[部集场]|电影|片子|番|剧场版|动画|剧情|[，。！？,!?]|$)"
    rf"|{_DAY_WORD}(?:那|这)(?:[部集]|场电影)"
    r"|(?:一起看|看过|看的|陪看)的?(?:那|这)(?:[部集]|场电影)"
)
# While a film is on, only an earlier one said outright is handed over.
_EARLIER = re.compile(
    r"上一[集话話]|上集(?![市团合体结中])|前一集|之前看|以前看|上次看|昨[天晚]看|前天看"
)
# Going on about what was just said. "剧情" alone may be about another film
# ("复习一下那部的剧情"), so those words follow only in a question.
_REFERS_BACK = re.compile(r"他们|她们|记不记得|还记得|当时|那段|那一段|那个时候")
_ASKS_MORE = re.compile(
    r"剧情|情节|后来|然后呢|结局|结尾|去了哪|最后(?!一?[个集次张天步部场])"
)
_QUESTION = re.compile(r"[？?]|[吗呢么]|什么|怎么|哪|谁|记得")
_CLAUSE_BREAK = re.compile(r"[，。！？,!?；;、\n]|\.(?!\d)")
_SENTENCE_END = re.compile(r"[。！？!?\n]")
# Words that bring in a second film: "…，还有昨晚那部".
_ANOTHER = re.compile(
    r"和|跟|与|还有|以及|然后|另外|顺便|接着|分别|\band\b|\bthen\b", re.I
)
_BOOK_TITLE = re.compile(r"《[^》]*》")
# Words before "第二季" or "第一集" that are not part of the series' name.
_NOT_TITLE = frozenset(
    "是 在 看 看过 看的 陪看 说 讲 讲讲 说说 记得 还记得 有 没有 知道 考 考你 问 问题 一题 部 集".split()
)
# May stand between the series' name and the mark: "…那部第二季".
_AFTER_TITLE = frozenset("的 那 这 部 那部 这部 里 里面".split())
# Shorter than this, what stands before an episode mark may well be a happening.
TITLE_CHARS = 4
_CREDITS = re.compile(r"演职员|制作名单|工作人员名单|staff roll|end credits", re.I)
# Words that point at the act of asking or watching, not at anything on screen.
_NOT_CONTENT = frozenset(
    "记得 记住 记不记得 还记得 剧情 情节 内容 里面 当时 时候 昨天 昨晚 前天 今天 刚才 上次"
    " 两个 一起 我们 你们 他们 她们 什么 怎么 为什么 知道 觉得 喜欢 最后 结局 结尾 后来 然后"
    " 电影 片子 动画 剧场版 那部 这部 一集 上一集 第一集 一季 时间 地方 东西 事情 感觉 一下"
    " 可以 不是 就是 还是 现在 好像 真的 有点 这个 那个 一个 出来 起来 看到 看过 凛祢 darling"
    # What people say around a question, not part of any story.
    " 没有 问题 接下来 看来 下来 知道 一题 这题 考考 考你 考试 测试 忘记 忘了 有点忘 想不起 想起"
    " 想起来 告诉 回忆 复习 讲讲 说说 聊聊 问问 请问 给我 跟我 咱们 这么 那么 其实 想要 可能"
    " 应该 是不是 有没有 记不清 大概 好的 明白 确认 然后 之前 以前 这次 那次 这集 那集 来着"
    " 怎么回事 怎么样 怎样"
    " 全部 搞完 搞定 提问 重述 复述 分别 顺便 一遍 从头 不对 再来 接着 还有 好了 对了"
    # What the user may call her.
    " 老婆 老公 亲爱 亲爱的 宝贝 宝宝 媳妇 honey dear".split()
)
_SKIP_TITLE_WORDS = frozenset(
    "movie season episode bluray webrip remux special final theater series".split()
)
# A name said only to say which film: "万由里裁决里面", "万由里那部".
_AS_TITLE = r"[^，。！？,!?和跟与的在]{0,4}(?:里面|里头|里|剧场版|那部|那一部|篇)"
_AFTER_NAME = re.compile(r"的?(?:剧场版|那部|那一部)")


@dataclass(frozen=True)
class Watched:
    card: str | None
    status: str
    reason: str = ""
    film: str = ""
    slices: tuple[int, ...] = ()
    # A second film asked about in the same words: ((name, slices),).
    more: tuple[tuple[str, tuple[int, ...]], ...] = ()
    # Films handed over from start to finish. ``slices`` are then the ones whose
    # dialogue went along; for any other film, the only ones handed over.
    full: tuple[str, ...] = ()

    @property
    def shown(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return () if self.card is None else ((self.film, self.slices), *self.more)

    def trial_fields(self) -> dict:
        fields = dict(status=self.status, reason=self.reason)
        if self.card is not None:
            fields.update(
                film=self.film, slices=list(self.slices), full=list(self.full)
            )
        if self.more:
            fields["more"] = [dict(film=f, slices=list(s)) for f, s in self.more]
        return fields


@dataclass
class Film:
    key: str  # first eight characters of the video fingerprint
    name: str
    watched: list
    days: set
    last_seen: datetime
    summaries: list
    records: list
    texts: list
    names: dict  # name -> slices that mention it
    own: set = field(default_factory=set)  # names no other film has

    @property
    def code(self) -> tuple[int, int] | None:
        match = _EPISODE_CODE.search(self.name)
        return (int(match[1]), int(match[2])) if match else None

    @property
    def title_words(self) -> list[str]:
        words = []
        for part in re.split(r"[\s._\-—·【】\[\]()（）《》]+", self.name):
            if re.search(r"\d", part):
                continue
            chinese = len(re.findall(r"[一-鿿ぁ-ヿ]", part))
            latin = part.isascii() and part.isalpha() and len(part) >= 5
            if chinese >= 3 or (latin and part.casefold() not in _SKIP_TITLE_WORDS):
                words.append(part)
        return words


def _number(text: str) -> int | None:
    if text.isdigit():
        return int(text)
    digits = dict(zip("零一二三四五六七八九", range(10))) | {"两": 2}
    if "十" not in text:
        return digits.get(text)
    tens, _, ones = text.partition("十")
    return digits.get(tens, 1) * 10 + digits.get(ones, 0)


def _season_said(text: str) -> int | None:
    if match := _EPISODE_CODE.search(text):
        return int(match[1])
    if match := _SEASON_WORD.search(text):
        return _number(match[1] or match[2])
    return None


def _clause_start(text: str, at: int) -> int:
    return max((b.end() for b in _CLAUSE_BREAK.finditer(text, 0, at)), default=0)


def _without_title(line: str, names) -> str:
    """Take the name of the film or series out before looking for happenings.

    Episode files are often just "S02E01", so the series' name is told from
    where it stands: right before the season or episode mark.
    """

    line = _BOOK_TITLE.sub(" ", line)
    mark = (
        _SEASON_WORD.search(line)
        or _EPISODE_WORD.search(line)
        or _EPISODE_CODE.search(line)
    )
    if not mark:
        return line
    from jieba import posseg

    pairs = list(posseg.cut(line[: mark.start()]))
    while pairs and (pairs[-1].word in _AFTER_TITLE or not pairs[-1].word.strip()):
        pairs.pop()
    title = ""
    while pairs and pairs[-1].word not in _NOT_TITLE:
        flag = pairs[-1].flag
        if not (flag == "eng" or flag[:1] in ("n", "v", "a", "i", "j", "l")):
            break
        title = pairs.pop().word + title
    if len(title) < TITLE_CHARS or any(name in title for name in names):
        return line
    return line.replace(title, " ")


def _titled_by(name: str, rest: str, films: list) -> bool:
    """ "万由里裁决": a name followed by a word no film uses names a film."""

    if _AFTER_NAME.match(rest):
        return True
    from jieba import posseg

    following = next(iter(posseg.cut(rest)), None)
    return bool(
        following
        and len(following.word) >= 2
        and following.flag[:1] in ("n", "v")
        and following.word not in _NOT_CONTENT
        and not any(following.word in f.names for f in films)
        and not any(following.word in text for f in films for text in f.texts)
    )


def _title_mentions(said: str, films: list) -> list[tuple[str, int, int]]:
    """``(name, start, end)`` where a name is part of what a film is called.

    Only somebody who is in one film can be in its title: 士道 is in all of them.
    """

    return [
        (name, match.start(), match.end())
        for name in {n for f in films for n in f.own}
        for match in _mention(name).finditer(said)
        if _titled_by(name, said[match.end() :], films)
    ]


def _references(text: str, films: list) -> list[tuple[int, int, bool]]:
    """Where the words point at a film: ``(start, end, only "那部")``, in order."""

    spans = [(m.start(), m.end(), False) for m in _EPISODE_CODE.finditer(text)]
    spans += [(m.start(), m.end(), False) for m in _LAST_EPISODE.finditer(text)]
    for match in _EPISODE_WORD.finditer(text):
        start = match.start()
        for season in _SEASON_WORD.finditer(text, 0, start):
            if start - season.end() <= 2:
                start = season.start()
        spans.append((start, match.end(), False))
    for word in {w for f in films for w in f.title_words}:
        found = re.finditer(re.escape(word), text, re.I)
        spans += [(m.start(), m.end(), False) for m in found]
    spans += [(start, end, False) for _, start, end in _title_mentions(text, films)]
    spans += [(m.start(), m.end(), True) for m in _POINTER.finditer(text)]

    merged: list[tuple[int, int, bool]] = []
    for start, end, vague in sorted(spans):
        if merged:
            a, b, was_vague = merged[-1]
            gap = text[b:start]
            # "昨晚那部，就是万由里裁决" names one film twice.
            same = start < b or (
                (vague or was_vague)
                and not (_ANOTHER.search(gap) or _SENTENCE_END.search(gap))
            )
            if same:
                merged[-1] = (a, max(b, end), vague and was_vague)
                continue
        merged.append((start, end, vague))
    return merged


def _stretches(text: str, spans: list) -> list[str]:
    """For each reference, the words from its clause up to the next one's."""

    starts = []
    for i, (at, _, _) in enumerate(spans):
        start = _clause_start(text, at)
        starts.append(at if i and start < spans[i - 1][1] else start)
    return [text[a:b] for a, b in zip(starts, [*starts[1:], len(text)])]


def _covered(intervals: list, start: float, end: float) -> bool:
    missing, at = 0.0, start
    for a, b in sorted(intervals):
        if b <= at or a >= end:
            continue
        missing += max(0.0, a - at)
        at = max(at, b)
    return missing + max(0.0, end - at) <= UNWATCHED_TOLERANCE


def _gist(record: dict) -> str:
    """What was said in a slice; empty when nothing was."""

    said = str(record.get("dialogue_gist") or "").strip()
    return "" if said.startswith(("无台词", "No dialogue", "台詞なし")) else said


def _line(record: dict, gist: bool) -> str:
    text = str(record.get("clip_summary") or "").strip()
    said = _gist(record) if gist else ""
    return f"{text} {said}" if said else text


def _said(name: str, text: str) -> bool:
    """The name is there, not as a piece of a longer word (士道 in 武士道)."""

    spans = [match.span() for match in _mention(name).finditer(text)]
    if not spans or name[0].isascii():
        return bool(spans)
    import jieba

    longer = [
        (start, end)
        for _, start, end in jieba.tokenize(text, HMM=False)
        if end - start > len(name)
    ]
    return any(not any(s <= a and b <= e for s, e in longer) for a, b in spans)


def _ordinary_word(name: str) -> bool:
    """A character name that is also an everyday word (折纸, 隐者)."""

    import jieba
    from jieba import posseg

    jieba.initialize()
    if not jieba.dt.FREQ.get(name):
        return False
    pairs = list(posseg.cut(name))
    return not (len(pairs) == 1 and pairs[0].flag in ("nr", "nrt", "ns", "nz"))


class WatchedRecall:
    """Reads the watch records of one character; re-reads a file when it changes."""

    def __init__(self, history_root: str | Path) -> None:
        self.watch_dir = watch_root(history_root)
        self._lock = threading.Lock()
        self._files: dict[Path, tuple[tuple, object]] = {}

    # ----- reading -----

    def _cached(self, path: Path, signature: tuple, read):
        held = self._files.get(path)
        if held is None or held[0] != signature:
            held = self._files[path] = (signature, read())
        return held[1]

    def _session(self, path: Path) -> dict | None:
        def read():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return dict(
                    key=path.stem.rsplit("_", 1)[1],
                    name=str(data["name"]),
                    watched=[(float(a), float(b)) for a, b in data["watched"]],
                    total=float(data["total"]),
                    started=datetime.fromisoformat(data["started_at"]),
                    summary=str(data.get("summary") or "").strip(),
                    interrupted=data.get("end_reason") == "interrupted",
                    saved=stat.st_mtime,
                )
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                logger.warning(
                    "[看过的片子] 一份会话记录读不了，跳过：{}，{}",
                    path.name,
                    type(exc).__name__,
                )
                return None

        stat = path.stat()
        return self._cached(path, (stat.st_mtime_ns, stat.st_size), read)

    def _slices(self, folder: Path) -> list[dict]:
        signature = tuple(
            sorted(
                (p.name, p.stat().st_mtime_ns, p.stat().st_size)
                for p in folder.glob("*.json")
            )
        )
        return self._cached(folder, signature, lambda: _records(folder, PROMPT_VERSION))

    def films(
        self, language: object = "zh", *, without_running: bool = False
    ) -> list[Film]:
        """Every film with something that was really played, oldest first."""

        language = normalize_reply_language(language)
        sessions: dict[str, list[dict]] = {}
        for path in sorted((self.watch_dir / "sessions").glob("*.json")):
            if not (session := self._session(path)):
                continue
            # The one being watched is saved as it goes; it is not an earlier one.
            if (
                without_running
                and session["interrupted"]
                and time.time() - session["saved"] < RUNNING_SECONDS
            ):
                continue
            sessions.setdefault(session["key"], []).append(session)
        cache = self.watch_dir / "perception_cache"
        if not sessions or not cache.is_dir():
            return []
        folders = {p.name[:8]: p for p in cache.iterdir() if p.is_dir()}
        films = []
        for key, seen in sessions.items():
            watched = [span for s in seen for span in s["watched"]]
            if not watched:
                continue
            folder = folders.get(key)
            # The folder PerceptionCache would use for this language.
            if folder is not None and language != "zh":
                folder = folder / language
            total = max(s["total"] for s in seen)
            records = []
            if folder is not None and folder.is_dir():
                for record in self._slices(folder):
                    try:
                        start = float(record["start"])
                        end = min(start + float(record["duration"]), total)
                    except (KeyError, TypeError, ValueError):
                        continue
                    if _covered(watched, start, end):
                        records.append(record)
            seen.sort(key=lambda s: s["started"])
            films.append(
                Film(
                    key=key,
                    name=seen[-1]["name"],
                    watched=watched,
                    days={
                        memory_day_for_timestamp(s["started"].astimezone())
                        for s in seen
                        if s["watched"]
                    },
                    last_seen=seen[-1]["started"],
                    # A film watched in several sittings has one per sitting.
                    summaries=list(
                        dict.fromkeys(s["summary"] for s in seen if s["summary"])
                    ),
                    records=records,
                    texts=[_line(r, True) for r in records],
                    names={},
                )
            )
        films.sort(key=lambda f: f.last_seen)
        self._name_people(films)
        return films

    def _name_people(self, films: list[Film]) -> None:
        """Every film's characters, looked for in every film."""

        introduced = {
            str(item.get("name") or "").strip()
            for film in films
            for record in film.records
            for item in record.get("new_cast") or []
            if isinstance(item, dict)
        }
        names = [n for n in introduced if len(n) >= 2 and is_name(n)]
        patterns = {name: _mention(name) for name in names}
        for film in films:
            for name, pattern in patterns.items():
                count = sum(bool(pattern.search(text)) for text in film.texts)
                if count >= MIN_SLICES:
                    film.names[name] = count
        for film in films:
            film.own = {n for n in film.names if sum(n in f.names for f in films) == 1}

    # ----- choosing -----

    def for_turn(
        self,
        text: str,
        now: datetime,
        *,
        previous_texts=lambda: (),
        watching: bool = False,
        language: object = "zh",
    ) -> Watched:
        with self._lock:
            films = self.films(language, without_running=watching)
        if not films:
            return Watched(None, "nothing", "no_records")
        if watching and not _EARLIER.search(text):
            return Watched(None, "nothing", "watching")
        hit = self._point(text, films, now)
        said = text
        if several := self._several(text, films, now):
            return self._card(*several, language)
        if hit is None and (
            _REFERS_BACK.search(text)
            or (_ASKS_MORE.search(text) and _QUESTION.search(text))
        ):
            for earlier in previous_texts():
                if hit := self._point(earlier, films, now):
                    said = f"{earlier}\n{text}"
                    break
        if hit is None:
            return Watched(None, "nothing", "not_about_a_film")
        reason, candidates, names = self._resolve(hit, text, said)
        if not (film := self._pick(candidates, names, said)):
            return Watched(None, "nothing", "no_record_of_that")
        return self._card([(film, names, said)], reason, language)

    def _resolve(self, hit: tuple, text: str, said: str) -> tuple:
        reason, candidates, names = hit
        season = _season_said(text)
        if season is not None and reason in ("name", "pointer"):
            candidates = [f for f in candidates if f.code and f.code[0] == season]
        names |= {n for f in candidates for n in f.names if _said(n, said)}
        return reason, candidates, names

    def _pick(self, candidates: list, names: set, said: str) -> Film | None:
        """The film whose slices match best; the latest one seen on a tie."""

        usable = [f for f in candidates if f.records]
        return max(
            usable,
            key=lambda f: (
                self._best_window(f, self._terms(said, names, f))[0],
                f.last_seen,
            ),
            default=None,
        )

    def _several(self, text: str, films: list[Film], now: datetime):
        """``(picks, how)`` when one sentence asks about more than one film."""

        spans = _references(text, films)
        if len(spans) < 2:
            return None
        picks: dict[str, tuple] = {}
        how, missing = "", False
        for stretch in _stretches(text, spans):
            hit = self._point(stretch, films, now)
            if hit is None:
                continue
            reason, candidates, names = self._resolve(hit, stretch, stretch)
            if not (film := self._pick(candidates, names, stretch)):
                missing = True
                continue
            how = how or reason
            if held := picks.get(film.key):
                _, held_names, said = held
                names, stretch = names | held_names, said + stretch
            picks[film.key] = (film, names, stretch)
        # One film named twice is left to the whole sentence.
        if len(picks) < 2 and not (picks and missing):
            return None
        return list(picks.values())[:2], how

    def _point(self, text: str, films: list[Film], now: datetime):
        """``(how, films meant, names said)``, or None when no film is meant."""

        today = memory_day_for_timestamp(now)
        day = self._day_said(text, today)
        named = {n for f in films for n in f.names if _said(n, text)}
        season, episode = _season_said(text), None
        if match := _EPISODE_CODE.search(text):
            episode = int(match[2])
        elif match := _EPISODE_WORD.search(text):
            episode = _number(match[1] or match[2])
        if episode is not None:
            picked = [
                f
                for f in films
                if f.code
                and (season is None or f.code[0] == season)
                and (episode is None or f.code[1] == episode)
                and (not named or named & set(f.names) or not f.records)
            ]
            return "episode", picked[-1:] if season is None else picked, set()
        if _LAST_EPISODE.search(text):
            episodes = [f for f in films if f.code and f.records]
            return "last_episode", episodes[-1:], set()
        titled = [
            f
            for f in films
            if any(w.casefold() in text.casefold() for w in f.title_words)
        ]
        if titled:
            return "title", titled, set()
        heads = {name for name, _, _ in _title_mentions(text, films)}
        if _POINTER.search(text):
            if named:
                candidates = [f for f in films if named & set(f.names)]
            else:
                candidates = [f for f in films if f.records]
            if day is not None:
                candidates = [f for f in candidates if day in f.days]
            return "pointer", candidates if named else candidates[-1:], named
        # "万由里裁决" is one film, whoever else is named beside it.
        if heads:
            candidates = [f for f in films if heads & f.own]
            candidates.sort(key=lambda f: sum(f.names.get(n, 0) for n in heads))
            return "title", candidates[-1:], named
        # An everyday word that is also somebody's name needs a second clue.
        sure = {n for n in named if not _ordinary_word(n)} or (
            named if len(named) > 1 else set()
        )
        if not sure:
            return None
        candidates = [f for f in films if sure & set(f.names)]
        if day is not None:
            candidates = [f for f in candidates if day in f.days] or candidates
        return "name", candidates, sure

    @staticmethod
    def _day_said(text: str, today: date) -> date | None:
        for words, ago in (
            (("前天",), 2),
            (("昨天", "昨晚", "昨夜"), 1),
            (("今天", "今晚", "刚才", "刚刚"), 0),
        ):
            if any(word in text for word in words):
                return today - timedelta(days=ago)
        return None

    # ----- the card -----

    def _terms(self, said: str, names: set, film: Film) -> dict[str, float]:
        """What to look for in this film's slices, rarer words weighing more."""

        from jieba import posseg

        skip = {w.casefold() for w in film.title_words}
        words = set()
        for line in said.split("\n"):
            line = _without_title(line, film.names)
            # Nor the title's own pieces (时空 out of 时空恋旅人).
            for title in film.title_words:
                line = re.sub(re.escape(title), " ", line, flags=re.I)
            for pair in posseg.cut(line):
                word = pair.word.strip().casefold()
                if (
                    len(word) >= 2
                    and pair.flag[:1] in ("n", "v", "a", "i", "l", "e")
                    and word not in _NOT_CONTENT
                    and word not in skip
                    and not any(word in n or n in word for n in film.names)
                ):
                    words.add(word)
        # A name inside a film's title is not somebody being asked about.
        for name in names & set(film.names):
            plain = [
                m
                for m in _mention(name).finditer(said)
                if not re.match(_AS_TITLE, said[m.end() :])
                and not (name in film.own and _titled_by(name, said[m.end() :], [film]))
            ]
            if plain:
                words.add(name)
        total = len(film.texts)
        weights = {}
        for word in words:
            found = sum(word.casefold() in t.casefold() for t in film.texts)
            if found:
                weights[word] = math.log(total / found) + 0.1
        return weights

    def _best_window(self, film: Film, terms: dict) -> tuple[float, list[int]]:
        scores = self._scores(film, terms)
        if not any(scores):
            return 0.0, []
        width = min(WINDOW_SLICES, len(scores))
        start = max(
            range(len(scores) - width + 1),
            key=lambda i: (sum(scores[i : i + width]), max(scores[i : i + width])),
        )
        window = list(range(start, start + width))
        # Keep one neighbour on each side of what matched.
        matched = [i for i in window if scores[i]]
        window = list(range(max(0, matched[0] - 1), min(len(scores), matched[-1] + 2)))
        return sum(scores[i] for i in window), window

    @staticmethod
    def _scores(film: Film, terms: dict) -> list[float]:
        return [
            sum(w for word, w in terms.items() if word.casefold() in text.casefold())
            for text in film.texts
        ]

    def _card(self, picks: list, reason: str, language) -> Watched:
        """Each film from start to finish, so nothing hangs on guessing a part."""

        plans = [self._plan(*pick, language) for pick in picks]
        plans = [plan for plan in plans if plan[1] or plan[2]]
        if not plans:
            return Watched(None, "nothing", "no_record_of_that")
        names = [plan[0].name for plan in plans]
        head = self._head(names, language)

        def render(full: list[bool], talk: bool) -> tuple[str, list]:
            body, shown = [head], []
            for plan, whole in zip(plans, full):
                film = plan[0]
                if whole:
                    slices, parts = self._all_of(plan, talk, language)
                else:
                    slices, parts = self._part_of(plan, language)
                body += [f"《{film.name}》"] * (len(plans) > 1) + parts
                shown.append((film.name, slices))
            return "\n".join(body), shown

        full, talk = [True] * len(plans), True
        card, shown = render(full, talk)
        if len(card) > CARD_LIMIT:
            talk = False
            card, shown = render(full, talk)
        for later in reversed(range(len(plans))):
            if len(card) <= CARD_LIMIT:
                break
            full[later] = False
            card, shown = render(full, talk)
        return Watched(
            card,
            "handed",
            reason,
            film=names[0],
            slices=shown[0][1],
            more=tuple(shown[1:]),
            full=tuple(name for name, whole in zip(names, full) if whole),
        )

    def _plan(self, film: Film, names: set, said: str, language) -> tuple:
        """``(film, summary line, story slices, pointed-at stretch, its scores)``."""

        overall = ""
        if film.summaries:
            each = CARD_CHARS // 2 // len(film.summaries)
            overall = localized_text(language, "整部：", "Overall: ", "全体：")
            overall += " ".join(s[:each] for s in film.summaries)
        terms = self._terms(said, names, film)
        _, window = self._best_window(film, terms)
        story = [
            i
            for i, r in enumerate(film.records)
            if not _CREDITS.search(str(r.get("clip_summary") or ""))
        ]
        return film, overall, story, window, self._scores(film, terms)

    @staticmethod
    def _all_of(plan: tuple, talk: bool, language) -> tuple[tuple, list[str]]:
        """Every slice's picture in order, then what was said in the stretch."""

        film, overall, story, window, _ = plan
        parts = [overall] if overall else []
        if story:
            parts.append(
                localized_text(
                    language,
                    "从头到尾，按先后：",
                    "From start to finish, in order:",
                    "最初から最後まで、順番に：",
                )
            )
            parts += [f"- {t}" for i in story if (t := _line(film.records[i], False))]
        said = [i for i in window if i in story and _gist(film.records[i])]
        if not (talk and said):
            return (), parts
        parts.append(
            localized_text(
                language,
                "其中几段说了什么：",
                "What was said in a few of those parts:",
                "そのうちいくつかの場面の会話：",
            )
        )
        parts += [f"- {_gist(film.records[i])}" for i in said]
        return tuple(int(film.records[i].get("index", i)) for i in said), parts

    def _part_of(self, plan: tuple, language) -> tuple[tuple, list[str]]:
        """For a card grown too long: the summary and one stretch of the film."""

        film, overall, story, window, scores = plan
        parts = [overall] if overall else []
        room = CARD_CHARS - len(overall)
        pointed = bool(window)
        if pointed:
            # Too long: give up the weaker end, so it stays one stretch.
            while (
                len(window) > 1
                and sum(len(_line(film.records[i], False)) for i in window) > room
            ):
                weaker_first = scores[window[0]] <= scores[window[-1]]
                window = window[1:] if weaker_first else window[:-1]
        elif not overall:
            window = story[:: max(1, math.ceil(len(story) / (2 * WINDOW_SLICES)))]
        lines = self._lines(film, window, room)
        if lines and pointed and len(lines) < len(film.records):
            parts.append(
                localized_text(
                    language,
                    "其中一段（只是中间的一部分，前后还有别的；别把这一段的头尾说成整部的开头和结尾）：",
                    "One stretch of it (only part of the whole, with more before or "
                    "after; do not speak of where it starts and stops as the beginning "
                    "and end of the whole):",
                    "その中の一場面（途中の一部分だけで、前後にも続きがあります。"
                    "この部分の始まりと終わりを、全体の始まりと終わりのように話さないでください）：",
                )
            )
        parts += [f"- {line}" for line in lines.values()]
        return tuple(int(film.records[i].get("index", i)) for i in lines), parts

    @staticmethod
    def _head(names: list[str], language) -> str:
        zh = "".join(f"《{n}》" for n in names)
        two = len(names) > 1
        return localized_text(
            language,
            f"【你和 用户 一起看过的{zh}｜你自己的记忆，不是 用户 刚说的话】\n"
            "这是你们一起看过的，自然地聊。下面没写到的就照实说记不清，不要编；"
            "别念时间，也别提记录。跟眼下这句话不相干的部分不用提。"
            + ("两部分开写着，别把这一部的事说到那一部上。" if two else ""),
            f"[{' and '.join(names)}, which you watched with 用户 | your own memory, "
            "not something 用户 just said]\nYou saw this together, so talk about "
            "it naturally. For anything not written below, say you do not remember "
            "it clearly and do not make it up. Do not read out times or mention any "
            "record. Leave out whatever has nothing to do with these words."
            + (
                " They are written apart; do not mix one up with the other."
                if two
                else ""
            ),
            f"【用户と一緒に見た{zh}｜あなた自身の記憶で、用户の今の発言ではありません】\n"
            "一緒に見たものなので自然に話してください。下に書かれていないことは、"
            "よく覚えていないと正直に言い、作らないでください。時刻を読み上げたり、"
            "記録に触れたりしないでください。今の話と関係ない部分は出さなくて構いません。"
            + ("二本は分けて書いてあるので、混ぜないでください。" if two else ""),
        )

    @staticmethod
    def _lines(film: Film, window: list[int], budget: int) -> dict[int, str]:
        """In film order. Every slice's picture first, then what was said in it."""

        picked: dict[int, str] = {}
        used = 0
        for i in window:
            line = _line(film.records[i], False)
            if line and used + len(line) <= budget:
                picked[i] = line
                used += len(line)
        for i in list(picked):
            line = _line(film.records[i], True)
            if used + len(line) - len(picked[i]) <= budget:
                used += len(line) - len(picked[i])
                picked[i] = line
        return picked


_SERVICES: dict[Path, WatchedRecall] = {}


def recall_watched(
    history_root: str | Path,
    character_config,
    metadata: dict,
    text: str,
    timestamp: str,
    *,
    history_uid: str | None = None,
) -> Watched:
    """The card for one chat turn. Turns the program starts itself get none."""

    for key in ("proactive_speak", "official_route_command", "program_turn"):
        if metadata.get(key):
            return Watched(None, "skipped", key)
    if metadata.get("skip_history"):
        return Watched(None, "skipped", "skip_history")
    try:
        now = parse_message_timestamp(timestamp)
        if now is None or not str(text or "").strip():
            return Watched(None, "skipped", "no_words")
        root = Path(history_root)
        if not (watch_root(root) / "sessions").is_dir():
            return Watched(None, "nothing", "no_records")

        def previous_texts() -> list[str]:
            if not history_uid:
                return []
            from ..chat_history_manager import get_history

            found = []
            for row in reversed(get_history(character_config.conf_uid, history_uid)):
                if row.get("role") != "human" or not isinstance(
                    row.get("content"), str
                ):
                    continue
                said_at = parse_message_timestamp(row.get("timestamp"))
                if said_at is None or said_at >= now:
                    continue
                if now - said_at > timedelta(minutes=FOLLOW_MINUTES):
                    break
                found.append(row["content"])
                if len(found) == 2:
                    break
            return found

        service = _SERVICES.get(root)
        if service is None:
            service = _SERVICES[root] = WatchedRecall(root)
        return service.for_turn(
            str(text),
            now,
            previous_texts=previous_texts,
            watching="watch_together_context" in metadata,
            language=getattr(character_config, "reply_language", "zh"),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("[看过的片子] 本轮跳过：{}", type(exc).__name__)
        return Watched(None, "skipped", "error")
