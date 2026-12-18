"""Opt-in v24 event checks; no runtime, file, model, or network side effects.

Document frequency counts diaries, not occurrences. Chinese words use jieba's
dictionary POS segmentation (HMM disabled) when installed. Otherwise a small,
conservative longest-match lexical dictionary is used. Unknown characters are
skipped, never emitted as arbitrary substrings or whole unsegmented sentences.
This fallback deliberately misses unknown rare words: quote them to make an
explicit source-backed hook. Both paths exclude common words and address names.

The caller supplies titles from the preceding 14 calendar days (not 14 items),
and owns retry/review policy. Checks establish quotation provenance, not semantic
speaker attribution; v24 prompts require the latter separately.
"""

from __future__ import annotations

from ..prompt_locale import localized_text

import re
from difflib import SequenceMatcher
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence

try:
    import jieba.posseg as _posseg
except ImportError:
    _posseg = None


_COMMON = frozenset(
    "讨论 聊天 聊 谈论 分享 亲密 互动 日常 约定 关系 未来 生活 心情 感受 "
    "话题 计划 今天 昨天 明天 一起 事情 感觉 时候 继续 开始 结束 开心 高兴 "
    "喜欢 关心 拥抱 晚安 问候 陪伴 学习 工作 进度 内容 故事 事件 记忆 "
    "我们 他们 自己 一个 一次 这次 那次 这个 那个 什么 怎么 因为 所以 然后".split()
)
_NAMES = frozenset(
    "凛祢 凛音 用户 darling Rinne rinne "
    "老婆 老公 亲爱的 宝贝 亲亲 丈夫 妻子 未婚妻 未婚夫 恋人 先生 女士 "
    "我 你 他 她 你们 爸爸 妈妈 哥哥 姐姐 弟弟 妹妹 用户 助手 叙述者".split()
)
_EXCLUDED = _COMMON | _NAMES
# Lexical entries, not generated n-grams. Keep longest compound entries first
# during scanning so e.g. a compound is not credited as a made-up suffix.
_LEXICON = frozenset(
    "热牛奶 牛奶 奶茶 咖啡 红茶 绿茶 可可 蛋糕 饼干 面包 汉堡 便当 苹果 "
    "草莓 巧克力 冰淇淋 蛋包饭 拉面 寿司 砂糖 盐罐 杯子 玻璃杯 保温杯 "
    "陶瓷杯 花瓶 雨伞 围巾 手套 外套 衬衫 裙子 鞋子 戒指 项链 手链 "
    "纽扣 拉链 钥匙 门锁 相机 照片 相册 录音 录像 视频 电影 小说 诗集 "
    "书签 书店 图书馆 博物馆 美术馆 水族馆 动物园 游乐园 公园 花园 "
    "海边 海滩 车站 机场 港口 商场 超市 餐厅 咖啡馆 居酒屋 电影院 "
    "喷泉 摩天轮 旋转木马 过山车 烟花 彩虹 流星 雪人 樱花 银杏 玫瑰 "
    "向日葵 郁金香 萤火虫 企鹅 海豚 猫咪 小狗 蝴蝶 鲸鱼 水母 贝壳 "
    "车票 机票 护照 签证 毕业 毕业论文 论文 考试 成绩 课程 报告 答辩 "
    "实验 样品 晶体 金刚石 钻石 光谱 电极 电路 激光 显微镜 仿真 "
    "代码 项目 软件 模型 缓存 索引 服务器 数据库 提示词 日记 周记 月记 "
    "键盘 鼠标 屏幕 耳机 麦克风 扬声器 电池 手机 电脑 平板 打印机 "
    "黑屏 蓝屏 故障 断电 停电 漏水 烫伤 扭伤 迷路 迟到 误车 礼物 "
    "生日 纪念日 婚礼 旅行 爬山 野餐 露营 地图 菜谱 食谱 拼图 积木 "
    "红围巾 蓝围巾 缝纫 针线 手工 刺绣 钢琴 吉他 乐谱 演唱会 歌词".split()
)
_DICTIONARY = sorted(_LEXICON | _EXCLUDED, key=lambda word: (-len(word), word))
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_ENGLISH = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
_DIGITS = re.compile(r"\d+(?:[.,:/-]\d+)*|[零〇一二两三四五六七八九十百千万亿]+")
_PAIRS = {
    "“": "”",
    "‘": "’",
    "「": "」",
    "『": "』",
    '"': '"',
    "'": "'",
}
_CLOSERS = frozenset(_PAIRS.values())


def _normalize(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKC", text)
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def _words(text: str) -> set[str]:
    if _posseg is not None:
        return {
            word
            for word, tag in _posseg.cut(text, HMM=False)
            if len(word) >= 2
            and _HAN.fullmatch(word)
            and word not in _EXCLUDED
            and tag != "x"
        }
    result = set()
    for match in _HAN.finditer(text):
        run = match.group()
        index = 0
        while index < len(run):
            word = next((w for w in _DICTIONARY if run.startswith(w, index)), None)
            if word is None:
                index += 1
            else:
                if len(word) >= 2 and word not in _EXCLUDED:
                    result.add(word)
                index += len(word)
    return result


def _quotes(text: str) -> tuple[list[str], bool]:
    """Parse balanced/nested quotation and book-title marks; fail closed."""
    stack: list[tuple[str, int]] = []
    spans = []
    malformed = False
    for index, char in enumerate(text):
        # Apostrophes within English words are not quotation delimiters.
        if char in {"'", "’"} and 0 < index < len(text) - 1:
            if text[index - 1].isascii() and text[index - 1].isalpha():
                if text[index + 1].isascii() and text[index + 1].isalpha():
                    continue
        if stack and char == _PAIRS[stack[-1][0]]:
            _, start = stack.pop()
            content = text[start + 1 : index]
            if _normalize(content):
                spans.append(content)
            else:
                malformed = True
        elif char in _PAIRS:
            stack.append((char, index))
        elif char in _CLOSERS:
            malformed = True
    return spans, malformed or bool(stack)


def quote_allowed(quote, diary):
    return any(_normalize(quote) in _normalize(source) for source in _quotes(diary)[0])


def narrative_pronouns(text):
    if '你' in text or '她' in text:
        return text
    text = text.replace('我们', '凛祢和用户').replace('我', '凛祢')
    return re.sub(r'(?<!其|吉)他(?!们|人)', '用户', text)


def numeric_tokens(text):
    for match in _DIGITS.finditer(text):
        token = match.group()
        if token.isascii() or len(token) >= 2:
            yield token
        elif text[max(0, match.start()-1):match.start()] == '第':
            yield token
        elif token != '一' and re.match(r'(?:期|下|次|年|月|天|号|岁|节|点|遍|周|个月|个小时)', text[match.end():]):
            yield token


def quote_feedback(item, diary, language="zh"):
    feedback = []
    separators = r"[.!?。！？\n]" if language == "en" else r"[。！？\n]"
    sentences = [s.strip() for s in re.split(separators, diary) if s.strip()]
    for field in ('title', 'description'):
        for quote in _quotes(item[field])[0]:
            if not quote_allowed(quote, diary):
                closest = max(sentences, key=lambda s: SequenceMatcher(None, _normalize(quote), _normalize(s)).ratio(), default='')
                feedback.append({'field': field, 'unmatched': quote, 'closest_diary': closest,
                                 'instruction': localized_text(
                                     language,
                                     '这句未在日记自己的引号中，只在叙述里或无来源；请改为不带引号的转述，日记的我写凛祢、他写用户，不编造',
                                     "This line does not occur inside quotation marks in the diary. It appears only in the narration or has no source. Paraphrase without quotes, using Rinne for the diary's ‘I’ and the user for ‘he’. Do not invent anything.",
                                     "この文は日記の引用内にはなく、地の文にしかないか、根拠がない。かぎ括弧を使わず言い換え、日記の「私」は凜祢、「彼」はユーザーと書く。創作しない。",
                                 )})
    return feedback


def remove_unmatched_quotes(item, diary, language="zh"):
    """Convert unsupported quotes to narration under the explicit trial policy."""
    result = dict(item)
    removed = 0
    for field in ('title', 'description'):
        text = result[field]
        for quote in _quotes(text)[0]:
            if not quote_allowed(quote, diary):
                for opening, closing in _PAIRS.items():
                    wrapped = opening + quote + closing
                    occurrences = text.count(wrapped)
                    removed += occurrences
                    if language == "en":
                        quote_text = re.sub(r"\bI\b", "Rinne", quote)
                        quote_text = re.sub(r"\b[Hh]e\b", "the user", quote_text)
                    elif language == "ja":
                        quote_text = re.sub(r"彼(?!女|ら)", "ユーザー", quote)
                        quote_text = re.sub(r"私(?!立|用|信|服|語|的|物|生活|有|費)", "凜祢", quote_text)
                    else:
                        quote_text = narrative_pronouns(quote)
                    text = text.replace(wrapped, quote_text)
        result[field] = text
    return result, removed


def build_document_frequency(diaries: list[str]) -> tuple[Counter[str], int]:
    """Return Chinese lexical document frequencies and corpus diary count."""
    frequencies: Counter[str] = Counter()
    for diary in diaries:
        frequencies.update(_words(diary))
    return frequencies, len(diaries)


def _non_generic(text: str) -> bool:
    # Remove complete common/name tokens, not arbitrary character substrings.
    remaining = text
    for word in sorted(_EXCLUDED, key=lambda value: (-len(value), value)):
        if word.isascii():
            remaining = re.sub(rf"\b{re.escape(word)}\b", "", remaining, flags=re.I)
        else:
            remaining = remaining.replace(word, "")
    return bool(_normalize(remaining))


def anchors(title: str, diary: str, frequencies: Counter[str], count: int) -> set[str]:
    """Return normalized, source-backed hooks; rarity is strictly below 5%."""
    result = set()
    normalized_diary = _normalize(diary)
    quoted, malformed = _quotes(title)
    if not malformed:
        result.update(
            _normalize(quote).casefold()
            for quote in quoted
            if _normalize(quote) in normalized_diary and _non_generic(quote)
        )
    result.update(_normalize(book).casefold() for book in re.findall(r"《([^《》]+)》", title)
                  if _normalize(book) in normalized_diary and _non_generic(book))
    numeric_diary, numeric_title = diary, title
    for name in sorted(_NAMES, key=len, reverse=True):
        numeric_diary = numeric_diary.replace(name, "")
        numeric_title = numeric_title.replace(name, "")
    diary_digits = set(numeric_tokens(unicodedata.normalize("NFKC", numeric_diary)))
    result.update(
        token
        for token in numeric_tokens(unicodedata.normalize("NFKC", numeric_title))
        if token in diary_digits
    )
    diary_english = {word.casefold() for word in _ENGLISH.findall(diary)}
    result.update(
        word.casefold()
        for word in _ENGLISH.findall(title)
        if word.casefold() not in {name.casefold() for name in _NAMES}
        and word.casefold() in diary_english
    )
    if count > 0:
        result.update(
            word
            for word in _words(title) & _words(diary)
            if 0 < frequencies[word] * 20 < count
        )
    return result


def _bigrams(text: str) -> set[str]:
    normalized = _normalize(text).casefold()
    return {normalized[index : index + 2] for index in range(len(normalized) - 1)}


def check_event(
    item: Mapping[str, object],
    diary: str,
    recent_titles: Sequence[str],
    frequencies: Counter[str],
    count: int,
) -> list[str]:
    """Return stable reason codes without leaking diary/title text.

    Empty means these hook checks passed, not that semantic facts or speakers
    have been independently verified. Similarity is character-bigram Jaccard
    >= .6; every similar prior title must lack at least one current hook.
    """
    reasons = []
    for field in ("title", "description"):
        if not isinstance(item.get(field), str) or not item[field].strip():
            reasons.append(f"{field}_missing")
    if reasons:
        return reasons
    title = str(item["title"])
    for field in ("title", "description"):
        quoted, malformed = _quotes(str(item[field]))
        if malformed:
            reasons.append(f"{field}_malformed_quotes")
        for index, quote in enumerate(quoted):
            if not quote_allowed(quote, diary):
                reasons.append(f"{field}_quote_not_in_diary:{index}")
    hooks = anchors(title, diary, frequencies, count)
    if not hooks:
        reasons.append("title_missing_anchor")
    current = _bigrams(title)
    for index, prior in enumerate(recent_titles):
        old = _bigrams(prior)
        union = current | old
        # Integer comparison includes exactly .6 without floating point drift.
        if union and len(current & old) * 5 >= len(union) * 3:
            prior_normalized = _normalize(prior).casefold()
            if not any(hook not in prior_normalized for hook in hooks):
                reasons.append(f"similar_title_without_new_anchor:{index}")
    return reasons


def description_length(text: str) -> int:
    """Characters left after removing all whitespace (the ruler of the event stats)."""
    return len(re.sub(r"\s", "", text))


def length_reasons(item: Mapping[str, object], limit: int) -> list[str]:
    """v25: a reason code when the description is longer than `limit` characters."""
    description = item.get("description")
    if not isinstance(description, str):
        return []
    length = description_length(description)
    return [f"description_too_long:{length}"] if length > limit else []


# The marks a finished description may end with: sentence-final punctuation, or the closing
# mark of a quotation or bracket (the sentence then ends inside it).
END_MARKS = frozenset("。！？…!?.）)】") | _CLOSERS
# The two plain (ASCII) quote marks: neither may be written inside a description for the local
# model, nor end it (see ``finished_description_pattern``); Chinese quotation marks only.
_PLAIN_QUOTES = frozenset("\"'")
# A description that stops right where a quotation or a list would start, but has a full stop put
# behind it (decided 2026-11-21 with the pattern, which makes the writer end every description
# with a mark): a speech verb right before the full stop ("…凛祢咬着牙说。"), or a colon followed
# by a sentence-final mark ("…凛祢说：。").
_DANGLING_END = re.compile(
    "[说道问喊][。.]$|[：:][" + "".join(re.escape(mark) for mark in sorted(END_MARKS)) + "]$"
)
# ...except when the full stop follows one of these: they finish a sentence although they end in
# 说/道/问 ("…什么都没说。", "…到那天再说。", "…不知道。"). Decided 2026-11-21 after the 4-day run,
# when a measurement on the 697 published events found 6 such finished sentences (0.9%): the
# first eight are the words of that decision, 能回来说 is the sixth event's ending ("…不顺心能回来说。",
# a bare 回来说 stays flagged: "…他回来说。" is a half sentence). A half sentence like "…咬着牙说。"
# is still flagged. The list is matched at the very end of the text, right before the full stop.
FINISHED_SPEECH_ENDINGS = (
    "没说",
    "再说",
    "多说",
    "不说",
    "别说",
    "知道",
    "味道",
    "追问",
    "能回来说",
)


def _is_dangling_end(text: str) -> bool:
    """``text`` (no trailing blanks) stops where the words that were said would start."""
    if not _DANGLING_END.search(text):
        return False
    # The colon form never ends in a word of the list (a colon stands right before the mark).
    return not (text[-1] in "。." and text[:-1].endswith(FINISHED_SPEECH_ENDINGS))


def finished_description_pattern(language="zh") -> str:
    """JSON-schema ``pattern`` for a description that cannot stop in the middle of the writing.

    For the local model only (Ollama turns ``format`` into a grammar): neither a plain ``"``
    nor a plain ``'`` nor a backslash can be written inside the string (quotations then have
    to use the Chinese marks), and the string can only be closed after one of ``END_MARKS``
    other than the two plain quote marks. Why: the thinking model plans its text with a
    plain ``"``; written into the JSON string it ends the string right there and the rest is
    never produced (2026-11-21: 11-07, 11-18 and a rewrite of 09-09). A ``"`` or ``'`` that
    ends the text is not allowed either, although ``END_MARKS`` has them (a ``"`` would close
    the string for the wrong reason). The marks are sorted so that every run sends the same
    bytes.
    """
    if language == "en":
        return r'^[^"\\]*[' + "".join(sorted(END_MARKS - _PLAIN_QUOTES)) + "]$"
    return '^[^"\'\\\\]*[' + "".join(sorted(END_MARKS - _PLAIN_QUOTES)) + "]$"


def cut_reasons(
    item: Mapping[str, object], minimum: int, *, finished_descriptions: bool = True, language="zh"
) -> list[str]:
    """v27: reason codes when a description looks cut off in the middle of the writing.

    ``description_too_short:N``: fewer than ``minimum`` characters (whitespace not counted).
    ``description_no_end_mark``: the last character is not a sentence-final mark.
    ``description_dangling_end``: it has a sentence-final mark, but the text stops where a
    quotation would start: a speech verb (说 道 问 喊) right before the full stop, or a
    colon followed by a sentence-final mark. Check this when the local output pattern
    required that mark in order to close the string. A few
    words that finish a sentence although they end in 说/道/问 (``FINISHED_SPEECH_ENDINGS``:
    没说, 再说, 知道, 追问 ...) are let through.

    Why: a local model that plans its text with a plain ``"`` writes that mark into the JSON
    string, which ends the string right there (2026-11-20, the thinking run of 11-07: the
    whole description came out as "…公园。长椅前"). Nothing else in the checks notices
    such a stub, because a half sentence has no quotation mark left to be unbalanced.
    A missing or blank description is ``check_event``'s business, not this check's.
    """
    description = item.get("description")
    if not isinstance(description, str) or not description.strip():
        return []
    reasons = []
    length = description_length(description)
    if length < minimum:
        reasons.append(f"description_too_short:{length}")
    text = description.rstrip()
    if text[-1] not in END_MARKS:
        reasons.append("description_no_end_mark")
    elif finished_descriptions and (
        _is_dangling_end(text) if language == "zh"
        else bool(re.search(r"[:：][.!?。！？]$", text))
        or language == "en" and bool(re.search(r"\b(?:said|asked|shouted|told)\.$", text, re.I))
    ):
        reasons.append("description_dangling_end")
    return reasons


def count_reasons(count: int, limit: int) -> list[str]:
    """v25: a reason code when one day holds more events than `limit`."""
    return [f"too_many_events:{count}"] if count > limit else []


# ------------------------------------------------- v25: the events of one day together

SAME_EVENT_PREFIX = "same_event_as_earlier:"
_NARRATION_NAMES = re.compile("凛祢|darling", re.IGNORECASE)
# Fewer distinct bigrams than this is too little text to tell two events apart.
_SAME_EVENT_MIN_BIGRAMS = 10
# Two descriptions tell one event when they share at least 1/5 of all their bigrams or
# at least 2/5 of the smaller one's. Measured on 2026-11-20 with both names removed:
# 303 pairs of old formal events stayed at or below .10 / .23; the one real duplicate
# (the local model wrote one night twice) reached .26 / .54.
_SAME_EVENT_JACCARD = (1, 5)
_SAME_EVENT_CONTAINMENT = (2, 5)


def _description_bigrams(item: Mapping[str, object]) -> set[str]:
    description = item.get("description")
    if not isinstance(description, str):
        return set()
    return _bigrams(_NARRATION_NAMES.sub("", description))


def same_event_reasons(items: Sequence[Mapping[str, object]]) -> list[list[str]]:
    """v25: one reason list per event of the day, in order.

    A later event whose description tells the same event as an earlier one gets
    ``same_event_as_earlier:K`` (K is the 1-based number of the most alike earlier
    event). Only the later one of a pair is flagged. Descriptions are compared as sets
    of character bigrams with the names 凛祢 and 用户 removed; descriptions with
    fewer than 10 distinct bigrams are never flagged.
    """
    grams = [_description_bigrams(item) for item in items]
    result: list[list[str]] = [[] for _ in items]
    for later in range(1, len(items)):
        best: tuple[float, int] | None = None
        for earlier in range(later):
            first, second = grams[earlier], grams[later]
            smaller = min(len(first), len(second))
            if smaller < _SAME_EVENT_MIN_BIGRAMS:
                continue
            shared, union = len(first & second), len(first | second)
            alike = (
                shared * _SAME_EVENT_JACCARD[1] >= union * _SAME_EVENT_JACCARD[0]
                or shared * _SAME_EVENT_CONTAINMENT[1]
                >= smaller * _SAME_EVENT_CONTAINMENT[0]
            )
            if alike and (best is None or shared / union > best[0]):
                best = (shared / union, earlier + 1)
        if best is not None:
            result[later].append(f"{SAME_EVENT_PREFIX}{best[1]}")
    return result


# ------------------------------------------------------ v25: who is telling the event

# Words that contain 我 without being the first-person pronoun.
_SELF_WORDS = ("自我", "忘我", "无我", "本我", "超我", "小我", "大我")
_BOOK_TITLE = re.compile(r"《[^《》]*》")


def outside_quotes(text: str) -> str:
    """``text`` without its quotations (marks included) and its 《book titles》.

    Same delimiters and apostrophe rule as ``_quotes``. An opening mark that is never
    closed leaves its text in place; ``check_event`` flags such text as malformed.
    """
    stack: list[tuple[str, int]] = []
    cuts: list[tuple[int, int]] = []
    for index, char in enumerate(text):
        if char in {"'", "’"} and 0 < index < len(text) - 1:
            if text[index - 1].isascii() and text[index - 1].isalpha():
                if text[index + 1].isascii() and text[index + 1].isalpha():
                    continue
        if stack and char == _PAIRS[stack[-1][0]]:
            _, start = stack.pop()
            if not stack:
                cuts.append((start, index + 1))
        elif char in _PAIRS:
            stack.append((char, index))
    kept: list[str] = []
    position = 0
    for start, end in cuts:
        kept.append(text[position:start])
        position = end
    kept.append(text[position:])
    return _BOOK_TITLE.sub("", "".join(kept))


def first_person_reasons(item: Mapping[str, object], language="zh") -> list[str]:
    """v25: ``description_first_person:N`` when 我 (我们 included) shows up N times
    outside quotations.

    The diaries are 凛祢's own "I"; an event card tells the same thing in the third
    person (凛祢 / 用户). Words that merely contain 我 (自我, 忘我 ...) do not count.
    """
    description = item.get("description")
    if not isinstance(description, str):
        return []
    text = outside_quotes(description)
    if language == "en":
        count = len(re.findall(r"\b(?:I|me|my|mine|myself|we|us|our|ours|ourselves)\b", text, re.I))
    elif language == "ja":
        count = len(re.findall(r"私(?!立|用|信|服|語|的|物|生活|有|費)", text))
    else:
        for word in _SELF_WORDS:
            text = text.replace(word, "")
        count = text.count("我")
    return [f"description_first_person:{count}"] if count else []
