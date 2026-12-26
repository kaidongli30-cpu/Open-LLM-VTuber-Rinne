"""Fixed texts and request blocks for listening together (MON-337 B).

Gemini hears the music and writes what it feels like; Rinne reads that and
says two or three things of her own while the song plays.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Sequence

from ..prompt_locale import localized_text
from ..watch_together.prompts import EXPRESSIONS, _first_object

MAX_LINES = 3
_MISSED_SECONDS = 2.0  # a moment this long before she may speak is gone for her
FOLLOW_SECONDS = 12.0  # a line this soon after a change is about that change
LONGEST_LINE = 60
_EXPRESSIONS = "/".join(EXPRESSIONS)

# -- for Gemini ----------------------------------------------------------------

LISTEN_SONG = """把这首歌从头听到尾，记下它在每一段带给人的情绪。这份笔记给一个听不到声音的人看，让她知道这首歌听起来是什么心情。

按情绪的变化分段。每段一两句：这一段是什么感觉，跟上一段比是更紧、更松、更亮还是更沉，哪里特别带劲或特别打动人。声音可以用平常话提一句（“鼓很重”“突然只剩钢琴”）。

人声：普通人听歌，常常听不清在唱什么、念什么，尤其是电子乐里剪过的人声采样。所以把人声当成声音来写：是凶、是甜、是急、是飘，带不带劲。只有慢慢唱、一听就懂的地方，才说一句大意。不抄原句。要是标题说明这是搞怪的音MAD，就把好笑、怪的地方也写出来。

写法：像跟朋友说话那样平实、具体。只写心情，不写听的人的身体反应和动作，不打比方，不堆形容词，不拔高。平淡的地方就说平淡。全部加起来不超过 300 字。

只输出一个 JSON：{"parts": [{"at": "这一段开始的 分:秒", "note": "……"}], "best": "最带劲或最打动人的是哪一下，带上 分:秒", "mood": "整首歌的心情"}"""

LISTEN_SONG_EN = """Listen to this song from start to finish and note the feeling each part gives. The notes are for someone who cannot hear it, so she knows what the song feels like.

Divide it where the feeling changes. One or two sentences per part: how it feels, whether it is tighter, looser, brighter or heavier than before, and what is especially exciting or moving. You may mention the sound in everyday words ("heavy drums", "suddenly only piano").

Voices: people often cannot make out the words, especially chopped samples in electronic music. Treat voices as sound: fierce, sweet, urgent, floating. Give the gist only where the words are slow and plain. Never quote lyrics. If the title shows it is a joke remix, also note what is funny or odd.

Write plainly, as if talking to a friend. Only feelings: no bodily reactions, no comparisons, no piled-up adjectives. Say so when a part is plain. At most 180 words in all.

Output only one JSON object: {"parts": [{"at": "m:ss where the part starts", "note": "..."}], "best": "the most exciting or moving moment, with m:ss", "mood": "the feeling of the whole song"}"""

LISTEN_SONG_JA = """この曲を最初から最後まで聴いて、それぞれの部分がどんな気持ちにさせるかを書き留めてください。音が聞こえない人が読んで、この曲の気分がわかるようにするためのメモです。

気持ちが変わるところで区切ります。一つの部分につき一、二文で、どんな感じか、前より張りつめたか、ゆるんだか、明るいか、重いか、特に盛り上がるところや心を動かすところを書きます。音は普段の言葉で軽く触れてかまいません（「ドラムが重い」「急にピアノだけになる」）。

声について：普通の人は歌詞や語りをよく聞き取れません。電子音楽の切り刻まれた声は特にそうです。声は音として書きます（荒い、甘い、急いでいる、漂う）。ゆっくりで誰にでもわかるところだけ大意を一言。歌詞は書き写しません。題名からネタ系の音MADだとわかるときは、おかしいところや変なところも書きます。

友だちに話すように平易に。気持ちだけを書き、体の反応や動作、たとえ、形容詞の羅列は避けます。平凡なところは平凡と書きます。全部で400字以内。

JSONオブジェクトを一つだけ出力：{"parts": [{"at": "その部分が始まる 分:秒", "note": "……"}], "best": "一番盛り上がる、または心を動かす瞬間（分:秒つき）", "mood": "曲全体の気分"}"""

LISTEN_PIECE = """这是一首正在放的歌里的一段。写下这一段带给人的情绪，给一个听不到声音的人看。
写这一段是什么感觉，跟前面比更紧、更松、更亮还是更沉，哪里带劲或打动人；声音用平常话提一句就好。人声采样多半听不清在说什么，当成声音写（凶、甜、急、飘），不解释、不抄词。像跟朋友说话那样平实，不写听的人的身体动作，不打比方，不夸大。
只输出一个 JSON：{"note": "一两句，不超过60字", "peak": 0到3}
peak：0 和前面差不多；1 有点变化；2 明显变了；3 整首歌目前最抓人的一下。多数段落是 0 或 1。"""

LISTEN_PIECE_EN = """This is a piece of a song that is playing now. Note the feeling it gives, for someone who cannot hear it.
Say how it feels, whether it is tighter, looser, brighter or heavier than before, and what is exciting or moving; mention the sound in everyday words. Treat voice samples as sound (fierce, sweet, urgent, floating): no explaining, no quoting. Write plainly: no bodily reactions, no comparisons, no exaggeration.
Output only one JSON object: {"note": "one or two sentences, at most 35 words", "peak": 0 to 3}
peak: 0 much the same; 1 a slight change; 2 clearly different; 3 the most gripping moment so far. Most pieces are 0 or 1."""

LISTEN_PIECE_JA = """これは今流れている曲の一部分です。音が聞こえない人のために、この部分がどんな気持ちにさせるかを書いてください。
どんな感じか、前より張りつめたか、ゆるんだか、明るいか、重いか、盛り上がるところや心を動かすところを書き、音は普段の言葉で軽く触れます。声のサンプルは音として書き（荒い、甘い、急いでいる、漂う）、説明や書き写しはしません。友だちに話すように平易に。体の反応、たとえ、誇張は避けます。
JSONオブジェクトを一つだけ出力：{"note": "一、二文、80字以内", "peak": 0から3}
peak：0 前とほぼ同じ、1 少し変化、2 はっきり変わった、3 ここまでで一番引き込まれる瞬間。多くは0か1です。"""

# -- for Rinne -----------------------------------------------------------------

LISTEN_KNOWN_HEADER = """【一起听】
（这一次只输出一个 JSON 对象，不用聊天回复。）
你正和 用户 一起听歌，歌还在放。整首歌的记录在下面，挑出你想开口的时刻，话要接在那一下刚过去的时候。
“突然”“这一下”这类话，只在记录里的变化刚过去两三秒内说；标着“赶不上”的瞬间，等你开口时早过去了，别再当成刚发生的说。
记录是程序听歌时写的，只用来让你知道放到了哪里、是什么心情。别照着念，也别像乐评那样讲鼓点、旋律、结构。说你自己的感觉，也可以是跟 用户 有关的话：喜不喜欢、被哪一下打动、想起了什么，或者就是想跟 用户 说的一句话。人声听不清在说什么很正常，不用解释。
像平时跟 用户 说话那样，短，一般不超过二十个字。用大白话，不打比方，不写动作。一首歌说两三句，两句之间隔开一些；没有真想说的就少说。下面附了你最近听歌时说过的话，换别的意思、别的说法。
like 填你自己喜不喜欢这首歌：真的觉得好听才填 true，一般或者不喜欢就填 false。
pause 是万一歌放到一半 用户 突然停下来，你会随口说的一句，写法跟上面一样；不想说就留空。
JSON 的格式：{"like": true 或 false, "pause": "……", "lines": [{"at": "分:秒", "expression": "focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry 之一", "line": "……"}]}，最多三句；没有想说的就给空的 lines。"""

LISTEN_KNOWN_HEADER_EN = """[Listening together]
(Output only one JSON object this time. Do not send a chat reply.)
You are listening to a song with the user, and it is still playing. The notes for the whole song are below. Pick the moments when you want to speak; each line comes just after that moment has passed.
Say things like "suddenly" or "that hit" only within two or three seconds of a change in the notes. Moments marked "too late" will be long gone when you can speak, so don't talk about them as if they had just happened.
The notes were written by a program that heard the song. They only tell you where it is and what it feels like. Don't read them out, and don't talk about drums, melody or structure like a reviewer. Say what you feel, or something about the two of you: whether you like it, what moved you, what it brought to mind, or simply something you want to tell the user. Not catching the words is normal; no need to explain them.
Talk as you usually do with the user, short, usually under 60 characters. Plain words, no comparisons, no described actions. Two or three lines per song, spaced apart; say less if there is nothing you really want to say. What you said about recent songs is attached: say something different, in a different way.
For like, say whether you yourself enjoy this song: true only if you really find it good, false if it is so-so or not for you.
pause is what you would casually say if the user suddenly stopped the song halfway, written the same way; leave it empty if you would say nothing.
JSON format: {"like": true or false, "pause": "...", "lines": [{"at": "m:ss", "expression": "one of focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry", "line": "..."}]}, at most three; an empty list when you have nothing to say."""

LISTEN_KNOWN_HEADER_JA = """【一緒に聴く】
（今回はJSONオブジェクトを一つだけ出力し、チャットの返事はしないでください。）
あなたは相手と一緒に曲を聴いていて、曲はまだ流れています。下に曲全体の記録があります。話したい瞬間を選び、その瞬間が過ぎた直後に言う言葉にしてください。
「急に」「今の」のような言い方は、記録にある変化から二、三秒以内だけにします。「間に合わない」と書かれた瞬間は、話せる頃にはとっくに過ぎているので、今起きたことのように話さないでください。
記録はプログラムが曲を聴いて書いたもので、今どこか、どんな気分かを知るためだけのものです。読み上げたり、評論のようにドラムや旋律や構成を語ったりしないでください。自分の気持ちや、相手との間のことを話します。好きかどうか、どこに心が動いたか、何を思い出したか、ただ伝えたい一言でもかまいません。声が聞き取れないのは普通なので説明はいりません。
いつも相手と話すように短く、普通は三十字以内。普段の言葉で、たとえや動作の描写はなし。一曲で二、三言、間をあけて。本当に言いたいことがなければ少なくてかまいません。最近の曲で言ったことを下に付けたので、別の内容、別の言い方にしてください。
like には自分がこの曲を好きかどうかを入れます。本当にいいと思うときだけ true、普通や好みでないなら false です。
pause は、曲の途中で相手が急に止めたときにふと言う一言です。書き方は上と同じで、言わないなら空にします。
JSONの形式：{"like": true または false, "pause": "……", "lines": [{"at": "分:秒", "expression": "focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry のどれか", "line": "……"}]}、最大三つ。言いたいことがなければ lines は空にします。"""

LISTEN_NEW_HEADER = """【一起听】
（这一次只输出一个 JSON 对象，不用聊天回复。）
你正和 用户 一起听歌，歌还在放。这首歌你是第一次听，后面怎么样你还不知道；说的是刚刚过去的那一下。
下面的记录是程序边听边写的，只用来让你知道是什么心情。别照着念，也别像乐评那样讲鼓点、旋律、结构。说你自己的感觉，也可以是跟 用户 有关的话：喜不喜欢、被哪一下打动、想起了什么，或者就是想跟 用户 说的一句话。人声听不清在说什么很正常，不用解释。
像平时跟 用户 说话那样，短，一般不超过二十个字。用大白话，不打比方，不写动作。没有真想说的，speak 就填 false。下面附了你最近听歌时说过的话，换别的意思、别的说法。
like 填你自己喜不喜欢这首歌：真的觉得好听才填 true，一般或者不喜欢就填 false。
JSON 的格式：{"like": true 或 false, "speak": true 或 false, "why": "不超过15字", "expression": "focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry 之一（开口才填）", "line": "（开口才填）"}"""

LISTEN_NEW_HEADER_EN = """[Listening together]
(Output only one JSON object this time. Do not send a chat reply.)
You are listening to a song with the user, and it is still playing. This is your first time hearing it, so you don't know what comes next; speak about the moment that just passed.
The notes below were written by a program as it listened. They only tell you what it feels like. Don't read them out, and don't talk about drums, melody or structure like a reviewer. Say what you feel, or something about the two of you: whether you like it, what moved you, what it brought to mind, or simply something you want to tell the user. Not catching the words is normal; no need to explain them.
Talk as you usually do with the user, short, usually under 60 characters. Plain words, no comparisons, no described actions. If there is nothing you really want to say, set speak to false. What you said about recent songs is attached: say something different, in a different way.
For like, say whether you yourself enjoy this song: true only if you really find it good, false if it is so-so or not for you.
JSON format: {"like": true or false, "speak": true or false, "why": "at most 45 characters", "expression": "one of focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry (only if speaking)", "line": "(only if speaking)"}"""

LISTEN_NEW_HEADER_JA = """【一緒に聴く】
（今回はJSONオブジェクトを一つだけ出力し、チャットの返事はしないでください。）
あなたは相手と一緒に曲を聴いていて、曲はまだ流れています。この曲を聴くのは初めてで、この先どうなるかはまだ知りません。たった今過ぎた瞬間について話してください。
下の記録はプログラムが聴きながら書いたもので、どんな気分かを知るためだけのものです。読み上げたり、評論のようにドラムや旋律や構成を語ったりしないでください。自分の気持ちや、相手との間のことを話します。好きかどうか、どこに心が動いたか、何を思い出したか、ただ伝えたい一言でもかまいません。声が聞き取れないのは普通なので説明はいりません。
いつも相手と話すように短く、普通は三十字以内。普段の言葉で、たとえや動作の描写はなし。本当に言いたいことがなければ speak を false にします。最近の曲で言ったことを下に付けたので、別の内容、別の言い方にしてください。
like には自分がこの曲を好きかどうかを入れます。本当にいいと思うときだけ true、普通や好みでないなら false です。
JSONの形式：{"like": true または false, "speak": true または false, "why": "20字以内", "expression": "focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry のどれか（話すときだけ）", "line": "（話すときだけ）"}"""

LISTEN_CHAT_HEADER = """【一起听】
（你正和 用户 一起听歌。下面是程序听歌时写的记录，只供参考；回答 用户 说的话就好。）"""

LISTEN_CHAT_HEADER_EN = """[Listening together]
(You are listening to music with the user. Below are notes from a program that heard it, for reference only; just answer what the user says.)"""

LISTEN_CHAT_HEADER_JA = """【一緒に聴く】
（あなたは相手と一緒に曲を聴いています。下はプログラムが曲を聴いて書いた記録で、参考用です。相手の言葉に答えてください。）"""


@dataclass(frozen=True)
class Part:
    at: float
    note: str


@dataclass(frozen=True)
class Notes:
    parts: tuple[Part, ...]
    best: str = ""
    mood: str = ""


@dataclass(frozen=True)
class Line:
    at: float
    expression: str
    text: str


def clock(seconds: float) -> str:
    whole = max(0, int(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


def parse_clock(value: object) -> float | None:
    match = re.search(r"(\d{1,3})[:：](\d{2})", str(value or ""))
    return int(match[1]) * 60 + int(match[2]) if match else None


def song_prompt(title: str, language: object) -> str:
    text = localized_text(language, LISTEN_SONG, LISTEN_SONG_EN, LISTEN_SONG_JA)
    label = localized_text(language, "标题：", "Title: ", "題名：")
    return f"{text}\n\n{label}{title}"


def piece_prompt(title: str, start: float, end: float, before, language: object) -> str:
    text = localized_text(language, LISTEN_PIECE, LISTEN_PIECE_EN, LISTEN_PIECE_JA)
    labels = localized_text(
        language,
        ("标题", "这一段", "前面几段的记录", "（这是开头）"),
        ("Title", "This piece", "Notes so far", "(this is the beginning)"),
        ("題名", "この部分", "ここまでの記録", "（ここが始まり）"),
    )
    earlier = "\n".join(f"{clock(p.at)} {p.note}" for p in before) or labels[3]
    return (
        f"{text}\n\n{labels[0]}：{title}\n{labels[1]}：{clock(start)}～{clock(end)}\n"
        f"{labels[2]}：\n{earlier}"
    )


def parse_notes(text: str) -> Notes | None:
    data = _first_object(text) or {}
    parts = []
    for item in data.get("parts") or []:
        if isinstance(item, dict) and str(item.get("note") or "").strip():
            at = parse_clock(item.get("at"))
            if at is not None:
                parts.append(Part(at, str(item["note"]).strip()))
    if not parts:
        return None
    parts.sort(key=lambda part: part.at)
    return Notes(
        tuple(parts), str(data.get("best") or "").strip(), str(data.get("mood") or "").strip()
    )


def parse_piece(text: str) -> tuple[str, int] | None:
    data = _first_object(text) or {}
    note = str(data.get("note") or "").strip()
    try:
        peak = max(0, min(3, int(data.get("peak") or 0)))
    except (TypeError, ValueError):
        peak = 0
    return (note, peak) if note else None


def _said(said: Sequence[str], language: object) -> str:
    joined = localized_text(language, "；", "; ", "、").join(said)
    return joined or localized_text(language, "还没有", "nothing yet", "まだありません")


def _times(times: int, language: object) -> str:
    if times <= 0:
        return localized_text(
            language,
            "这是你们第一次一起听这首歌，所以别说“每次”“又听到”这种话。",
            "This is the first time the two of you hear this song together, so don’t say “every time” or “again”.",
            "二人でこの曲を聴くのは初めてです。「毎回」「また」のような言い方はしないでください。",
        )
    return localized_text(
        language,
        f"这首歌你们以前一起听过 {times} 次。",
        f"The two of you have heard this song together {times} time(s) before.",
        f"この曲は二人で以前に{times}回聴きました。",
    )


def known_blocks(
    *, title, notes: Notes, total, position, earliest, times, said, language
) -> list[str]:
    late = localized_text(language, "（赶不上）", " (too late)", "（間に合わない）")
    lines = [
        f"{clock(p.at)}{late if p.at < earliest - _MISSED_SECONDS else ''} {p.note}"
        for p in notes.parts
    ]
    return [
        localized_text(
            language, LISTEN_KNOWN_HEADER, LISTEN_KNOWN_HEADER_EN, LISTEN_KNOWN_HEADER_JA
        ),
        localized_text(
            language,
            f"现在放的：{title}（全长 {clock(total)}）\n{_times(times, language)}",
            f"Now playing: {title} (length {clock(total)})\n{_times(times, language)}",
            f"今流れている曲：{title}（長さ {clock(total)}）\n{_times(times, language)}",
        ),
        localized_text(language, "整首的记录：", "Notes for the whole song:", "曲全体の記録：")
        + "\n" + "\n".join([*lines, *filter(None, (notes.best, notes.mood))]),
        localized_text(
            language,
            f"现在放到 {clock(position)}。开口最早从 {clock(earliest)} 开始，最晚到 {clock(total - 4)}。",
            f"It is at {clock(position)} now. Speak no earlier than {clock(earliest)} and no later than {clock(total - 4)}.",
            f"今は {clock(position)} です。話すのは {clock(earliest)} 以降、{clock(total - 4)} までにしてください。",
        ),
        localized_text(
            language,
            f"你最近听歌时说过的话：{_said(said, language)}",
            f"What you said about recent songs: {_said(said, language)}",
            f"最近の曲で言ったこと：{_said(said, language)}",
        ),
    ]


def new_blocks(*, title, parts, position, said, language) -> list[str]:
    return [
        localized_text(
            language, LISTEN_NEW_HEADER, LISTEN_NEW_HEADER_EN, LISTEN_NEW_HEADER_JA
        ),
        localized_text(
            language,
            f"现在放的：{title}，放到 {clock(position)}",
            f"Now playing: {title}, at {clock(position)}",
            f"今流れている曲：{title}、{clock(position)}まで再生",
        ),
        localized_text(language, "已经听到的：", "Heard so far:", "ここまで聴いた内容：")
        + "\n" + "\n".join(f"{clock(p.at)} {p.note}" for p in parts),
        localized_text(
            language,
            f"你最近听歌时说过的话：{_said(said, language)}",
            f"What you said about recent songs: {_said(said, language)}",
            f"最近の曲で言ったこと：{_said(said, language)}",
        ),
    ]


def chat_blocks(
    *, title, state: str, position, parts, mood, said, language
) -> list[str]:
    """Hidden lines for the user's own chat turn; ``parts`` holds only the past."""

    now = {
        "playing": localized_text(language, "在放", "playing", "再生中"),
        "paused": localized_text(language, "暂停中", "paused", "一時停止中"),
        "over": localized_text(language, "刚放完", "just finished", "終わったところ"),
    }[state]
    heard = "\n".join(f"{clock(p.at)} {p.note}" for p in parts)
    blocks = [
        localized_text(
            language, LISTEN_CHAT_HEADER, LISTEN_CHAT_HEADER_EN, LISTEN_CHAT_HEADER_JA
        ),
        localized_text(
            language,
            f"歌：{title}，{now}，放到 {clock(position)}",
            f"Song: {title}, {now}, at {clock(position)}",
            f"曲：{title}、{now}、{clock(position)}まで再生",
        ),
    ]
    if heard:
        blocks.append(
            localized_text(language, "已经放过的部分：", "Played so far:", "ここまで流れた部分：")
            + "\n" + heard
        )
    if mood:
        blocks.append(mood)
    blocks.append(
        localized_text(
            language,
            f"这首歌里你说过的话：{_said(said, language)}",
            f"What you said during this song: {_said(said, language)}",
            f"この曲の間に言ったこと：{_said(said, language)}",
        )
    )
    return blocks


_TAG = re.compile(r"\[[A-Za-z_]+\]")


def _line(data: dict, at: float) -> Line | None:
    text = _TAG.sub("", str(data.get("line") or "")).strip()
    expression = str(data.get("expression") or "").strip().lower()
    if not text or len(text) > LONGEST_LINE * 3:
        return None
    return Line(at, expression if expression in EXPRESSIONS else "neutral", text)


def close_up(lines: list[Line], parts: tuple[Part, ...], earliest: float) -> list[Line]:
    """Bring each line right behind the change it follows."""

    moved: list[Line] = []
    for line in lines:
        before = [p.at for p in parts if 0 < p.at <= line.at + 1]
        at = before[-1] + 1 if before else line.at
        # Two seconds more or less are fine; far behind, it is about something else.
        if at < earliest or not 2 < line.at - at <= FOLLOW_SECONDS:
            at = line.at
        moved.append(replace(line, at=at))
    return moved


def parse_known(text: str, earliest: float, latest: float, gap: float) -> list[Line] | None:
    """Her lines in order, or None when the reply cannot be read."""

    data = _first_object(text)
    if data is None or not isinstance(data.get("lines"), list):
        return None
    lines: list[Line] = []
    found = [(parse_clock(d.get("at")), d) for d in data["lines"] if isinstance(d, dict)]
    for at, item in sorted((p for p in found if p[0] is not None), key=lambda p: p[0]):
        line = _line(item, at)
        if line is None or not earliest <= at <= latest or len(lines) >= MAX_LINES:
            continue
        if lines and at - lines[-1].at < gap:
            continue
        lines.append(line)
    return lines


def parse_new(text: str, at: float) -> Line | None:
    data = _first_object(text) or {}
    return _line(data, at) if data.get("speak") is True else None


def parse_pause(text: str) -> Line | None:
    data = _first_object(text) or {}
    said = data.get("pause")
    return _line({"line": said, "expression": "confused"}, 0.0) if isinstance(said, str) else None


def parse_like(text: str) -> bool | None:
    like = (_first_object(text) or {}).get("like")
    return like if isinstance(like, bool) else None


def saved_line(title: str, at: float, line: str, language: object) -> str:
    return localized_text(
        language,
        f"（一起听 {title} {clock(at)}）{line}",
        f"(Listening together {title} {clock(at)}){line}",
        f"（一緒に聴く {title} {clock(at)}）{line}",
    )
