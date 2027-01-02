"""Fixed watch-together texts, request blocks and reply parsing (MON-98).

The WATCH constants are registered in ``official_route.program_text`` so the
official gate treats them as fixed program lines. Variable lines are separate
text blocks: each one is checked on its own and a repeated line reuses its
check record.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Iterable, Sequence

from ..prompt_locale import localized_text
from ..reply_language import normalize_reply_language, prose_character_limit
from .perception import DEFAULT_MUSIC_PULL, MAX_CAST, mmss, parse_mmss

WATCH_DECISION_HEADER = """【一起看】
（这一次只输出一个 JSON 对象，不用聊天回复。）
你正和用户一起看片子，你们都是第一次看。就算你觉得自己知道这部作品，也当作第一次看，不要说出还没演到的情节；只根据下面写到的内容说话，不要编造没出现的细节。
看的时候你话很少，一集大概说一两句，留给你最想跟用户说的瞬间。开口机会大约每十二分钟多一次，最多攒两次；这一段没有特别触动你的瞬间，就把机会留到后面。
像一个会欣赏作品的观众那样看：剧里的人招人讨厌、做了坏事，是作品有意这样塑造的，你看在眼里就好，不用骂他，也不用替谁打抱不平；画面上明摆着的事也不用复述。想说的时候，说你自己真实的感受：气氛带给你的感觉、配乐明显把你的情绪带起来的时候（普通的背景音乐不用提）、作品对现实生活的刻画、没想到的转折（吓到就说吓到，惊讶就说惊讶）。
开口选在一件事刚过去、或者一场戏刚结束换场的空当；紧张的戏演到一半时先别说，等它告一段落。突然吓人或意外的那一下，可以轻轻叫一声。
话要短，一般不超过二十个字，像靠在用户身边小声说的；只能说那一刻和之前已经看到的内容。
JSON 的格式：{"speak": true 或 false, "why": "不超过15字", "at": "mm:ss（开口才填：这一段里你开口的时刻，要在那件事发生之后，也不能早于最早时刻）", "expression": "focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry 之一（开口才填）", "line": "（开口才填）"}
以下是程序按画面整理的记录："""

WATCH_EVENT_HEADER = """【一起看】
（这一次只输出一个 JSON 对象，不用聊天回复。）
你正和用户一起看片子，你们都是第一次看。就算你觉得自己知道这部作品，也当作第一次看，不要说出还没演到的情节；只根据下面写到的内容说话，不要编造没出现的细节。
刚刚发生了一件事，你可以说一句，也可以不说；不想说，speak 就填 false。
像一个会欣赏作品的观众那样看：剧里的人招人讨厌、做了坏事，是作品有意这样塑造的，你看在眼里就好，不用骂他，也不用替谁打抱不平；画面上明摆着的事也不用复述。想说的时候，说你自己真实的感受：气氛带给你的感觉、作品对现实生活的刻画、没想到的转折（吓到就说吓到，惊讶就说惊讶）。
话要短，一般不超过二十个字，像靠在用户身边小声说的；只能说那一刻和之前已经看到的内容。
JSON 的格式：{"speak": true 或 false, "why": "不超过15字", "expression": "focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry 之一（开口才填）", "line": "（开口才填）"}
以下是程序按画面整理的记录："""

WATCH_EVENT_STARTED = "刚刚发生：用户开始放了。"
WATCH_EVENT_PAUSED = "刚刚发生：用户把画面暂停了。"
WATCH_EVENT_SEEK_FORWARD = "刚刚发生：用户把进度往后拖了，中间那一段你们没看。"
WATCH_EVENT_SEEK_BACKWARD = "刚刚发生：用户把进度往回拖了。"
WATCH_EVENT_ENDED = "刚刚发生：片子放完了。"

WATCH_CHAT_HEADER = """【一起看】
（你正和用户一起看片子。下面是程序按画面整理的记录，只供参考；回答用户说的话就好。就算你觉得自己知道这部作品，也不要说出还没演到的情节。）"""

WATCH_DECISION_HEADER_EN = """[Watching together]
(Output only one JSON object this time. Do not send a chat reply.)
You are watching a film with the user, and it is the first time for both of you. Even if you think you know this work, treat it as a first viewing. Do not spoil anything you haven't seen yet. Speak only from the record below, and don't make up details that haven't appeared.
You talk very little while watching, about one or two remarks per episode. Save them for the moments you most want to share with the user. You gain roughly one chance to speak every twelve minutes and can save up to two. If nothing in this segment moves you in particular, save the chance for later.
Watch as someone who appreciates the work. If someone on screen is unlikeable or does something wrong, the work has chosen to portray them that way. Take it in without scolding anyone or taking sides. There's no need to repeat what is already clear on screen. When you do speak, share what you actually felt: the mood the scene gave you, when the music clearly stirs your emotions (no need to mention ordinary background music), how the work portrays real life, or a turn you didn't expect (say so if it scared or surprised you).
Speak just after something happens or in the gap when a scene ends and the next begins. If a tense scene is still playing out, wait for it to settle. You can give a quiet little exclamation at a sudden scare or surprise.
Keep it short, usually under 60 characters, as if murmuring beside the user. Speak only about what you've seen up to and including that moment.
JSON format: {"speak": true or false, "why": "at most 45 characters", "at": "mm:ss (only if speaking: the time in this segment when you speak, after the event and no earlier than the earliest allowed time)", "expression": "one of focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry (only if speaking)", "line": "(only if speaking)"}
Here is the record assembled by the program from the video:"""

WATCH_DECISION_HEADER_JA = """【一緒に見る】
（今回はJSONオブジェクトを一つだけ出力してください。会話としては返答しないでください。）
今、ユーザーと一緒に映像を見ています。二人とも初めて見ます。作品を知っていると思っても初見として扱い、まだ映っていない展開は話さないでください。以下に書かれたことだけをもとに話し、出てきていない細部を作らないでください。
見ているあいだは口数をごく少なめに。一話でだいたい一、二言、ユーザーにどうしても話したい瞬間のために取っておきます。話せる機会は十二分ほどに一回増え、二回までためられます。この区間にとくに心を動かされた場面がなければ、機会は後に取っておいてください。
作品を味わう観客のように見てください。登場人物がいけ好かなかったり、悪いことをしたりするのは、作品が意図してそう描いているからです。見届けるだけで十分です。相手をののしったり、誰かの代わりに憤ったりする必要はありません。画面を見れば分かることを言い直す必要もありません。話したいときは、雰囲気から感じたこと、劇伴がはっきりと気持ちを揺さぶったとき（普通のBGMには触れなくていい）、現実の暮らしの描き方、思いがけない展開など、自分が実際に感じたことを話してください（怖かったら怖かったと、驚いたら驚いたと言って構いません）。
何かが起きた直後や、場面が終わって切り替わる合間に話してください。緊迫した場面の途中なら、ひと区切りつくまで待ってください。急に怖いことや意外なことが起きた瞬間は、そっと声を上げても構いません。
ユーザーの隣でそっとつぶやくように、普段は二十文字以内で。話せるのは、その瞬間までに見たことだけです。
JSONの形式：{"speak": true または false, "why": "15文字以内", "at": "mm:ss（話すときだけ。この区間で話し始める時刻。出来事の後で、最も早く話せる時刻以降）", "expression": "focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry のいずれか（話すときだけ）", "line": "（話すときだけ）"}
以下はプログラムが映像をもとにまとめた記録です："""

WATCH_EVENT_HEADER_EN = """[Watching together]
(Output only one JSON object this time. Do not send a chat reply.)
You are watching a film with the user, and it is the first time for both of you. Even if you think you know this work, treat it as a first viewing. Do not spoil anything you haven't seen yet. Speak only from the record below, and don't make up details that haven't appeared.
Something just happened. You can say one thing or stay quiet. If you don't want to speak, set speak to false.
Watch as someone who appreciates the work. If someone on screen is unlikeable or does something wrong, the work has chosen to portray them that way. Take it in without scolding anyone or taking sides. There's no need to repeat what is already clear on screen. When you do speak, share what you actually felt: the mood the scene gave you, how the work portrays real life, or a turn you didn't expect (say so if it scared or surprised you).
Keep it short, usually under 60 characters, as if murmuring beside the user. Speak only about what you've seen up to and including that moment.
JSON format: {"speak": true or false, "why": "at most 45 characters", "expression": "one of focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry (only if speaking)", "line": "(only if speaking)"}
Here is the record assembled by the program from the video:"""

WATCH_EVENT_HEADER_JA = """【一緒に見る】
（今回はJSONオブジェクトを一つだけ出力してください。会話としては返答しないでください。）
今、ユーザーと一緒に映像を見ています。二人とも初めて見ます。作品を知っていると思っても初見として扱い、まだ映っていない展開は話さないでください。以下に書かれたことだけをもとに話し、出てきていない細部を作らないでください。
たった今、出来事がありました。ひと言話しても、黙っていても構いません。話したくなければ speak を false にしてください。
作品を味わう観客のように見てください。登場人物がいけ好かなかったり、悪いことをしたりするのは、作品が意図してそう描いているからです。見届けるだけで十分です。相手をののしったり、誰かの代わりに憤ったりする必要はありません。画面を見れば分かることを言い直す必要もありません。話したいときは、雰囲気から感じたこと、現実の暮らしの描き方、思いがけない展開など、自分が実際に感じたことを話してください（怖かったら怖かったと、驚いたら驚いたと言って構いません）。
ユーザーの隣でそっとつぶやくように、普段は二十文字以内で。話せるのは、その瞬間までに見たことだけです。
JSONの形式：{"speak": true または false, "why": "15文字以内", "expression": "focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry のいずれか（話すときだけ）", "line": "（話すときだけ）"}
以下はプログラムが映像をもとにまとめた記録です："""

WATCH_EVENT_STARTED_EN = "Just happened: The user started playback."
WATCH_EVENT_PAUSED_EN = "Just happened: The user paused playback."
WATCH_EVENT_SEEK_FORWARD_EN = (
    "Just happened: The user skipped forward. Neither of you saw the part in between."
)
WATCH_EVENT_SEEK_BACKWARD_EN = "Just happened: The user skipped backward."
WATCH_EVENT_ENDED_EN = "Just happened: The film ended."

WATCH_EVENT_STARTED_JA = "たった今：ユーザーが再生を始めました。"
WATCH_EVENT_PAUSED_JA = "たった今：ユーザーが映像を一時停止しました。"
WATCH_EVENT_SEEK_FORWARD_JA = (
    "たった今：ユーザーが再生位置を先に進めました。間の部分は二人とも見ていません。"
)
WATCH_EVENT_SEEK_BACKWARD_JA = "たった今：ユーザーが再生位置を巻き戻しました。"
WATCH_EVENT_ENDED_JA = "たった今：映像の再生が終わりました。"

WATCH_CHAT_HEADER_EN = """[Watching together]
(You are watching a film with the user. The program assembled the notes below from the video for reference. Respond to what the user said. Even if you think you know this work, do not spoil anything that hasn't played yet.)"""
WATCH_CHAT_HEADER_JA = """【一緒に見る】
（今、ユーザーと一緒に映像を見ています。以下は映像をもとにプログラムがまとめた参考記録です。ユーザーの話に答えてください。作品を知っていると思っても、まだ映っていない展開は話さないでください。）"""

# Sent to Gemini only (never to the official route), so it is not registered.
SUMMARY_PROMPT = "下面是一段片子按时间整理的内容记录。用不超过 300 字概括看过的部分讲了什么，只写记录里有的，不要猜后面的情节。"
SUMMARY_PROMPT_EN = "The record below describes part of a film in chronological order. Summarize what happened in the part you watched in English, in at most 900 characters. Use only information in the record and don't guess what happens later."
SUMMARY_PROMPT_JA = "以下は映像の内容を時系列に整理した記録です。見た部分で何が起きたかを日本語で300文字以内にまとめてください。記録にあることだけを書き、先の展開は推測しないでください。"

EVENT_LINES = {
    "start": WATCH_EVENT_STARTED,
    "pause": WATCH_EVENT_PAUSED,
    "seek_forward": WATCH_EVENT_SEEK_FORWARD,
    "seek_backward": WATCH_EVENT_SEEK_BACKWARD,
    "end": WATCH_EVENT_ENDED,
}
_EVENT_LINES_EN = {
    "start": WATCH_EVENT_STARTED_EN,
    "pause": WATCH_EVENT_PAUSED_EN,
    "seek_forward": WATCH_EVENT_SEEK_FORWARD_EN,
    "seek_backward": WATCH_EVENT_SEEK_BACKWARD_EN,
    "end": WATCH_EVENT_ENDED_EN,
}
_EVENT_LINES_JA = {
    "start": WATCH_EVENT_STARTED_JA,
    "pause": WATCH_EVENT_PAUSED_JA,
    "seek_forward": WATCH_EVENT_SEEK_FORWARD_JA,
    "seek_backward": WATCH_EVENT_SEEK_BACKWARD_JA,
    "end": WATCH_EVENT_ENDED_JA,
}
_EVENT_LINES = {"zh": EVENT_LINES, "en": _EVENT_LINES_EN, "ja": _EVENT_LINES_JA}

EXPRESSIONS = (
    "focused",
    "neutral",
    "confused",
    "gentle",
    "awkward",
    "happy",
    "worried",
    "surprised",
    "dissatisfaction",
    "flustered",
    "sad",
    "embarrassed",
    "shy",
    "uneasy",
    "angry",
)

FULL_SUMMARY_SLICES = 20
# A moment is noted by its first second and takes a little while to play out.
MOMENT_PLAY_SECONDS = 3.0
PLAYED_TOLERANCE_SECONDS = 0.5
SHORT_SUMMARY_CHARS = 24
SAID_LINES = 3
LONG_LINE_CHARS = 40
MOVE_TOLERANCE_SECONDS = 10.0
# Only music that stirs at least this much is offered as a chance to speak.
MUSIC_MIN_PULL = 2

_MOOD_NAMES = {
    "搞笑": ("funny", "おかしい"),
    "紧张": ("tense", "緊迫"),
    "感人": ("moving", "感動的"),
    "温馨": ("heartwarming", "心温まる"),
    "温情": ("heartwarming", "心温まる"),
    "吓人": ("scary", "怖い"),
    "尴尬": ("awkward", "気まずい"),
    "悬疑": ("suspenseful", "先が気になる"),
    "平淡": ("uneventful", "穏やか"),
}


@dataclass(frozen=True)
class Slice:
    """One perceived 45-second slice as the prompt needs it."""

    start: float
    summary: str = ""
    moments: tuple = ()
    gist: str = ""
    music: tuple = ()


def slices_from_records(records: Iterable[dict]) -> list[Slice]:
    result = []
    for record in records:
        if not record or record.get("status") != "ok":
            continue
        result.append(
            Slice(
                start=float(record.get("start", 0.0)),
                summary=str(record.get("clip_summary") or ""),
                moments=tuple(record.get("moments") or ()),
                gist=str(record.get("dialogue_gist") or ""),
                music=tuple(record.get("music") or ()),
            )
        )
    return sorted(result, key=lambda item: item.start)


def watched_lines(watched: Sequence[Slice], language: object = "zh") -> list[str]:
    """Newest 20 summaries in full, earlier ones cut to 24 characters."""

    lines = []
    cut = len(watched) - FULL_SUMMARY_SLICES
    limit = prose_character_limit(SHORT_SUMMARY_CHARS, language)
    for i, item in enumerate(watched):
        summary = item.summary if i >= cut else item.summary[:limit]
        lines.append(f"[{mmss(item.start)}] {summary}")
    return lines or [
        localized_text(language, "（刚开始）", "(Just started)", "（始まったばかり）")
    ]


def cast_line(cast: Sequence[tuple[str, str]], language: object = "zh") -> str:
    separator = localized_text(language, "；", "; ", "、")
    text = separator.join(
        localized_text(
            language, f"{name}（{desc}）", f"{name} ({desc})", f"{name}（{desc}）"
        )
        for name, desc in list(cast)[:MAX_CAST]
    )
    return localized_text(
        language,
        f"已知人物：{text or '暂无'}",
        f"Known characters: {text or 'None yet'}",
        f"分かっている登場人物：{text or 'まだいません'}",
    )


def said_text(said: Sequence[tuple[float, str]], language: object = "zh") -> str:
    recent = list(said)[-SAID_LINES:]
    separator = localized_text(language, "；", "; ", "、")
    return separator.join(
        f"[{mmss(at)}] {line}" for at, line in recent
    ) or localized_text(
        language, "还没说过", "You haven't spoken yet", "まだ話していません"
    )


def upcoming_lines(window: Sequence[Slice], language: object = "zh") -> list[str]:
    lines = []
    for item in window:
        timed = []
        for moment in item.moments:
            seconds = float(moment.get("t", item.start))
            at = mmss(seconds)
            mood = moment.get("mood", "")
            what = moment.get("what", "")
            mood_en, mood_ja = _MOOD_NAMES.get(str(mood), (mood, mood))
            timed.append(
                (
                    seconds,
                    localized_text(
                        language,
                        f"- {at}（{mood}）{what}",
                        f"- {at} ({mood_en}) {what}",
                        f"- {at}（{mood_ja}）{what}",
                    ),
                )
            )
        stirring = [
            entry
            for entry in item.music
            if entry.get("pull", DEFAULT_MUSIC_PULL) >= MUSIC_MIN_PULL
        ]
        if stirring:
            for entry in stirring:
                seconds = float(entry.get("t", item.start))
                at = mmss(seconds)
                what = entry.get("what", "")
                timed.append(
                    (
                        seconds,
                        localized_text(
                            language,
                            f"- {at}（配乐）{what}",
                            f"- {at} (music) {what}",
                            f"- {at}（音楽）{what}",
                        ),
                    )
                )
            timed.sort(key=lambda pair: pair[0])
        lines.extend(line for _, line in timed)
        if item.gist:
            at = mmss(item.start)
            lines.append(
                localized_text(
                    language,
                    f"台词要点（{at}起）：{item.gist}",
                    f"Dialogue highlights (from {at}): {item.gist}",
                    f"台詞の要点（{at}から）：{item.gist}",
                )
            )
    return lines or [
        localized_text(
            language,
            "（这段没什么特别的）",
            "(Nothing noteworthy in this segment)",
            "（この区間に目立った出来事はありません）",
        )
    ]


def _record_lines(
    name: str, position: float, total: float, watched: Sequence[Slice], language: object
):
    at, duration = mmss(position), mmss(total)
    return [
        localized_text(
            language, f"文件名：{name}", f"File name: {name}", f"ファイル名：{name}"
        ),
        localized_text(
            language,
            f"现在放到：{at}／{duration}",
            f"Playback position: {at}/{duration}",
            f"現在の再生位置：{at}／{duration}",
        ),
        localized_text(
            language,
            "到目前为止一起看过的：",
            "What you've watched together so far:",
            "ここまで一緒に見た内容：",
        ),
        *watched_lines(watched, language),
    ]


def _said_line(said: Sequence[tuple[float, str]], language: object) -> str:
    text = said_text(said, language)
    return localized_text(
        language,
        f"你刚才在这部片里说过的话：{text}",
        f"What you said earlier in this film: {text}",
        f"この映像についてさっき話したこと：{text}",
    )


def decision_blocks(
    *,
    name: str,
    position: float,
    total: float,
    watched: Sequence[Slice],
    cast: Sequence[tuple[str, str]],
    said: Sequence[tuple[float, str]],
    before: Sequence[Slice],
    window: tuple[float, float],
    upcoming: Sequence[Slice],
    budget: int,
    earliest: float,
    language: object = "zh",
) -> list[str]:
    """The 90-second decision message: fixed header, then one block per line."""

    before_text = " / ".join(
        f"[{mmss(item.start)}] {item.summary}" for item in before if item.summary
    )
    start, end = mmss(window[0]), mmss(window[1])
    earliest_label = mmss(earliest)
    return [
        localized_text(
            language,
            WATCH_DECISION_HEADER,
            WATCH_DECISION_HEADER_EN,
            WATCH_DECISION_HEADER_JA,
        ),
        *_record_lines(name, position, total, watched, language),
        cast_line(cast, language),
        _said_line(said, language),
        localized_text(
            language,
            f"这一段之前还会先演：{before_text or '无'}",
            f"What plays before this segment: {before_text or 'None'}",
            f"この区間より前に流れる内容：{before_text or 'なし'}",
        ),
        localized_text(
            language,
            f"接下来这一段（{start}–{end}）会依次出现：",
            f"What comes next in this segment ({start}–{end}), in order:",
            f"次の区間（{start}–{end}）で起こること（順番どおり）：",
        ),
        *upcoming_lines(upcoming, language),
        localized_text(
            language,
            f"剩下的开口机会：{budget} 次",
            f"Chances to speak remaining: {budget}",
            f"残りの話せる機会：{budget}回",
        ),
        localized_text(
            language,
            f"这一段最早能开口的时刻：{earliest_label}",
            f"Earliest time to speak in this segment: {earliest_label}",
            f"この区間で最も早く話せる時刻：{earliest_label}",
        ),
    ]


def event_blocks(
    *,
    event: str,
    name: str,
    position: float,
    total: float,
    watched: Sequence[Slice],
    cast: Sequence[tuple[str, str]],
    said: Sequence[tuple[float, str]],
    seek: tuple[float, float] | None = None,
    language: object = "zh",
) -> list[str]:
    """Start, pause, seek and end chances share one shorter message."""

    blocks = [
        localized_text(
            language, WATCH_EVENT_HEADER, WATCH_EVENT_HEADER_EN, WATCH_EVENT_HEADER_JA
        ),
        *_record_lines(name, position, total, watched, language),
        cast_line(cast, language),
        _said_line(said, language),
        _EVENT_LINES[normalize_reply_language(language)][event],
    ]
    if seek is not None and event in ("seek_forward", "seek_backward"):
        start, end = mmss(seek[0]), mmss(seek[1])
        blocks.append(
            localized_text(
                language,
                f"从 {start} 拖到了 {end}",
                f"Skipped from {start} to {end}",
                f"{start} から {end} へ移動しました",
            )
        )
    return blocks


def _heard_music(recent: Sequence[Slice], position: float, language: object) -> str:
    """One line of the music already played; empty when there was none."""

    heard = sorted(
        (
            (float(entry.get("t", item.start)), entry.get("what", ""))
            for item in recent
            for entry in item.music
        ),
        key=lambda pair: pair[0],
    )
    separator = localized_text(language, "；", "; ", "、")
    text = separator.join(
        f"[{mmss(at)}] {what}" for at, what in heard if at <= position
    )
    if not text:
        return ""
    return localized_text(
        language,
        f"这三分钟里的配乐：{text}",
        f"Music in the last three minutes: {text}",
        f"直近三分間の音楽：{text}",
    )


def _played_lines(
    recent: Sequence[Slice], position: float, total: float, slice_seconds: float
) -> list[str]:
    """What is already on screen: a slice still playing gives no whole summary.

    Its summary was written looking ahead and tells how the slice ends, so only
    the moments that have had time to play out are listed.
    """

    lines = []
    for item in recent:
        end = item.start + slice_seconds
        if total > item.start:
            end = min(end, total)
        if end <= position + PLAYED_TOLERANCE_SECONDS:
            if item.summary:
                lines.append(f"[{mmss(item.start)}] {item.summary}")
            continue
        for moment in item.moments:
            at, what = float(moment.get("t", end)), moment.get("what", "")
            if what and at + MOMENT_PLAY_SECONDS <= position:
                lines.append(f"[{mmss(at)}] {what}")
    return lines


def chat_blocks(
    *,
    name: str,
    playing: bool,
    position: float,
    total: float,
    recent: Sequence[Slice],
    said: Sequence[tuple[float, str]],
    cast: Sequence[tuple[str, str]] = (),
    slice_seconds: float = 45.0,
    language: object = "zh",
) -> list[str]:
    """Hidden block for the user's own chat turns while watching."""

    at, duration = mmss(position), mmss(total)
    text = said_text(said, language)
    music = _heard_music(recent, position, language)
    return [
        localized_text(
            language, WATCH_CHAT_HEADER, WATCH_CHAT_HEADER_EN, WATCH_CHAT_HEADER_JA
        ),
        localized_text(
            language, f"文件名：{name}", f"File name: {name}", f"ファイル名：{name}"
        ),
        localized_text(
            language,
            f"现在：{'在放' if playing else '暂停中'}，放到 {at}／{duration}",
            f"Now: {'Playing' if playing else 'Paused'} at {at}/{duration}",
            f"現在：{'再生中' if playing else '一時停止中'}、{at}／{duration}まで再生",
        ),
        *([cast_line(cast, language)] if cast else []),
        localized_text(
            language,
            "最近三分钟演了：",
            "What played in the last three minutes:",
            "直近三分間に流れた内容：",
        ),
        *_played_lines(recent, position, total, slice_seconds),
        *([music] if music else []),
        localized_text(
            language,
            f"你最近在这部片里说过的话：{text}",
            f"What you said recently in this film: {text}",
            f"この映像について最近話したこと：{text}",
        ),
    ]


def summary_prompt(language: object = "zh") -> str:
    return localized_text(
        language, SUMMARY_PROMPT, SUMMARY_PROMPT_EN, SUMMARY_PROMPT_JA
    )


def saved_watch_summary(
    name: str, position: float, total: float, summary: str, language: object = "zh"
) -> str:
    at, duration = mmss(position), mmss(total)
    return localized_text(
        language,
        f"（和用户一起看了：{name}，看到 {at}／{duration}。看到的内容：{summary}）",
        f"(Watched {name} with the user up to {at}/{duration}. What we watched: {summary})",
        f"（ユーザーと一緒に見た映像：{name}、{at}／{duration}まで。見た内容：{summary}）",
    )


def saved_watch_line(
    name: str, position: float, line: str, language: object = "zh"
) -> str:
    at = mmss(position)
    return localized_text(
        language,
        f"（一起看 {name} {at}）{line}",
        f"(Watching together {name} {at}){line}",
        f"（一緒に見る {name} {at}）{line}",
    )


@dataclass(frozen=True)
class Reply:
    speak: bool
    why: str = ""
    at: float | None = None
    raw_at: str = ""
    expression: str = "neutral"
    line: str = ""
    problem: str = ""


_TAG = re.compile(r"\[([A-Za-z_]+)\]")


def _first_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text or ""):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_reply(text: str, language: object = "zh") -> Reply:
    """First JSON object in the reply; anything unusable means silence."""

    data = _first_object(text)
    if data is None:
        return Reply(speak=False, problem="no_json")
    line = str(data.get("line") or "").strip()
    expression = str(data.get("expression") or "").strip().lower()
    tags = [tag.lower() for tag in _TAG.findall(line)]
    if expression not in EXPRESSIONS:
        expression = next((tag for tag in tags if tag in EXPRESSIONS), "neutral")
    line = _TAG.sub("", line).strip()
    speak = data.get("speak") is True and bool(line)
    raw_at = str(data.get("at") or "").strip()
    problem = ""
    if speak and len(line) > prose_character_limit(LONG_LINE_CHARS, language):
        problem = "long_line"
    return Reply(
        speak=speak,
        why=str(data.get("why") or "").strip(),
        at=parse_mmss(raw_at) if raw_at else None,
        raw_at=raw_at,
        expression=expression if speak else "neutral",
        line=line if speak else "",
        problem=problem,
    )


def earliest_time(
    window_start: float,
    position: float,
    last_line: float | None,
    *,
    offset: float = 60.0,
    min_gap: float = 75.0,
) -> float:
    values = [window_start, position + offset]
    if last_line is not None:
        values.append(last_line + min_gap)
    return max(values)


def resolve_at(
    at: float | None, window: tuple[float, float], earliest: float
) -> tuple[float | None, str]:
    """Move a slightly early line to ``earliest``; drop anything else unusable."""

    if at is None:
        return None, "no_at"
    if at < earliest - MOVE_TOLERANCE_SECONDS:
        return None, "too_early"
    if at < earliest:
        at = earliest
    if at >= window[1]:
        return None, "outside_window"
    return at, ""


__all__ = [
    "EVENT_LINES",
    "EXPRESSIONS",
    "Reply",
    "SUMMARY_PROMPT",
    "Slice",
    "WATCH_CHAT_HEADER",
    "WATCH_DECISION_HEADER",
    "WATCH_EVENT_ENDED",
    "WATCH_EVENT_HEADER",
    "WATCH_EVENT_PAUSED",
    "WATCH_EVENT_SEEK_BACKWARD",
    "WATCH_EVENT_SEEK_FORWARD",
    "WATCH_EVENT_STARTED",
    "chat_blocks",
    "decision_blocks",
    "earliest_time",
    "event_blocks",
    "parse_reply",
    "resolve_at",
    "slices_from_records",
    "upcoming_lines",
    "watched_lines",
]
