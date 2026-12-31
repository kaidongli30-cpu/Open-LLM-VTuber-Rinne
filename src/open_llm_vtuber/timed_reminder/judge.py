"""Is this moment something the two of them agreed on? The local 4B decides.

Code finds the moments; the model answers 是 or 否, or picks from several. It runs on this PC, so it costs nothing and nothing leaves the PC.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Callable
import urllib.request

import yaml

from .clock import Moment

AGREED_PROMPT = """凛祢是用户的 AI 伴侣，下面是他们刚才的对话。判断：到了「{phrase}」（{clock}），凛祢该不该主动开口叫用户一声？
是：用户让凛祢到时候叫他、提醒他；凛祢答应到时候叫他；用户说好到那个时间要去做某件事、做到那个时间为止，或者那时候回来。
否：只是提到一个时间，比如车次、电影场次、营业时间、价格、一件事要花多久、已经发生的事、打比方、开玩笑的话；或者在问、还没定下来。

用户：我睡二十分钟，到点喊我。
凛祢：好，睡吧。
时间：二十分钟
答：是

用户：从这里走过去要二十分钟。
凛祢：那不远嘛。
时间：二十分钟
答：否

用户：我先看会书，十点去洗澡。
凛祢：嗯，我陪着你。
时间：十点
答：是

用户：再看半小时书就去吃饭。
凛祢：嗯，看吧。
时间：半小时
答：是

用户：我下楼拿个快递，十分钟回来。
凛祢：外面冷，穿件外套。
时间：十分钟
答：是

用户：周六的票有两点和六点的，哪场有位子买哪场。
凛祢：好，八点开抢，到时候我叫你。
时间：六点
答：否

用户：那家店开到十点。
凛祢：那还来得及。
时间：十点
答：否

{talk}
时间：{phrase}
答："""

# Several times at once (showtimes and “九点我叫你”): asked one by one the model
# lends the promise to every time. Side by side it tells them apart.
PICK_PROMPT = """凛祢是用户的 AI 伴侣。看他们的对话，从提到的时间里挑出：到了哪些时间，凛祢该开口叫用户一声。
算：用户让她叫；她答应叫；用户说好那个时间自己要去做某件事，或者做到那时候为止。
不算：场次、班次、营业时间、还在挑的时间、一件事要花多久、别人的安排、过去的事。
只写时间，用顿号隔开；没有就写“无”。

用户：六点和七点的电影，哪场有座看哪场吧。五点开始卖票。
凛祢：好，五点我叫你。
提到的时间：六点、七点、五点
该叫：五点

用户：那家店九点开门，十点关门。
凛祢：好短啊。
提到的时间：九点、十点
该叫：无

用户：同事十二点才下班，我十点就回来。
凛祢：那我等你吃饭。
提到的时间：十二点、十点
该叫：十点

用户：这课要上一个小时，烦。
凛祢：忍忍。
提到的时间：一个小时
该叫：无

用户：{user}
凛祢：{reply}
提到的时间：{phrases}
该叫："""

DONE_PROMPT = """凛祢答应了到时候叫用户做一件事。看用户后来说的话，判断这件事还用不用叫。
不用：用户说的就是这件事，而且已经做完了、不做了、不用叫了，或者改了时间。
要：用户说的是别的事，或者看不出和这件事有关。

约好的：用户：十点提醒我给妈妈打电话。凛祢：好。
用户后来说：电话打过了，聊了好久
答：不用

约好的：用户：十点提醒我给妈妈打电话。凛祢：好。
用户后来说：碗洗完了，累死
答：要

约好的：用户：我躺半小时，你叫我。凛祢：睡吧。
用户后来说：睡不着，起来了
答：不用

约好的：用户：三点我们出门。凛祢：好呀。
用户后来说：改成四点走吧
答：不用

约好的：用户：三点我们出门。凛祢：好呀。
用户后来说：我不想吃面了
答：要

约好的：{agreement}
用户后来说：{user}
答："""

# Roleplay tags and stage directions only distract a small model.
_NOISE = re.compile(r"\[[^\[\]\n]{1,20}\]|（[^（）]*）|\([^()]*\)")


_CALL = re.compile(
    r"(?<!没)(?<!不)(?<!别)(?<!不用)(?:叫|喊|提醒|催|赶)(?:我|你|一声|一下|醒)|别忘|别让我忘|盯着我"
)
_BACK = re.compile(r"\s*(?:左右|的样子|后|之后|以后|内|之内)?\s*(?:就|能|我就|我)?\s*(?:回来|回|到家)")
_ONE_MORE = re.compile(r"再[^，。！？；\s]{0,3}$")
_UNSURE = re.compile(r"[?？吗]|要不要|他|她|它|如果|才能?")
_CLAUSE = re.compile(r"[，,。！!；;\n]")


_NO_CALL = re.compile(r"(?:不用|不必|别|不要)再?(?:叫|喊|提醒|催)我?")
_MOVED = re.compile(r"改(?:到|成|在|为)")
_SLEEP = re.compile(r"睡|躺|眯|起床|起来|休息")
_AWAKE = re.compile(r"醒了|醒啦|起来了|起来啦|不睡|睡不着|没睡着")
_TIME_PASSING = re.compile(r"^[^，。！？]{0,4}已经[^，。！？]{0,6}点[^，。！？]{0,4}[，。！？]?$")


def called_off_outright(words: str, user: str, *, only: bool) -> bool | None:
    """True or False when the words leave no doubt, None to ask the model."""

    if _TIME_PASSING.match(user):
        return False
    if only and (_NO_CALL.search(user) or _MOVED.search(user)):
        return True
    if _AWAKE.search(user) and _SLEEP.search(words):
        return True
    return None


def said_outright(text: str, moment: Moment, *, his: bool) -> bool:
    """“九点我叫你”, “半小时就回来”, “再躺十分钟”: no need to ask a model."""

    ends = [m.start() for m in _CLAUSE.finditer(text)] + [len(text)]
    begin = max([e + 1 for e in ends if e < moment.start], default=0)
    close = [e for e in ends if e >= moment.end]
    # “十点直播，到时候喊我”: the asking may come in the next clause.
    clause, both = text[begin : close[0]], text[begin : close[min(1, len(close) - 1)]]
    if _UNSURE.search(clause):
        return False
    if _CALL.search(clause) or re.search(r"到时候?|到点", both) and _CALL.search(both):
        return True
    return his and bool(
        _BACK.match(text, moment.end) or _ONE_MORE.search(text[begin : moment.start])
    )


def _post(url: str, body: dict | None, timeout: float) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as reply:
        return json.load(reply)


def spoken(text: str) -> str:
    return " ".join(_NOISE.sub(" ", text).split())


def plain(text: str, limit: int = 220) -> str:
    text = spoken(text)
    return text if len(text) <= limit else "…" + text[-limit:]


def around(text: str, phrase: str, limit: int = 220) -> str:
    """The part of a long line that holds the phrase."""

    text = spoken(text)
    at = text.find(phrase)
    if len(text) <= limit or at < 0:
        return plain(text, limit)
    start = max(0, at - limit // 2)
    return ("…" if start else "") + text[start : start + limit]


class AgreementJudge:
    """True or False, or None when the local model cannot be asked right now."""

    def __init__(self, settings: dict, *, request: Callable = _post) -> None:
        self.settings, self._request = settings, request

    @classmethod
    def from_config(cls, path: Path) -> "AgreementJudge":
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        tts = config["character_config"].get("tts_preprocessor_config") or {}
        translator = tts.get("translator_config") or {}
        # Without the local translator there is no local model to ask: her own
        # card and the plain words (``said_outright``) still work on their own.
        if translator.get("translate_provider") != "ollama_local":
            return cls({})
        return cls(translator.get("ollama_local") or {})

    def agreed(self, exchanges: list[tuple[str, str]], phrase: str, due: datetime) -> bool | None:
        talk = "\n".join(
            f"用户：{around(user, phrase)}\n凛祢：{around(reply, phrase)}"
            for user, reply in exchanges
        )
        return self._ask(
            AGREED_PROMPT.format(talk=talk, phrase=phrase, clock=f"{due:%H:%M}")
        )

    def picked(self, user: str, reply: str, phrases: list[str]) -> set[str] | None:
        """Which of several times in one exchange she should call him at."""

        prompt = PICK_PROMPT.format(
            user=around(user, phrases[0], 320),
            reply=around(reply, phrases[0], 320),
            phrases="、".join(phrases),
        )
        answer = self._answer(prompt, 40)
        if answer is None:
            return None
        return {part.strip() for part in re.split(r"[、，,\s]", answer)} & set(phrases)

    def over(self, words: str, user: str) -> bool | None:
        agreement = words.replace("用户：", "用户：").replace("你：", "凛祢：")
        prompt = DONE_PROMPT.format(agreement=" ".join(agreement.split("\n")), user=plain(user))
        return self._ask(prompt, "不用")

    def answer(self, prompt: str, length: int) -> str | None:
        """A few words from the local model; None when it cannot be asked right now."""
        return self._answer(prompt, length)

    def _ask(self, prompt: str, yes: str = "是") -> bool | None:
        answer = self._answer(prompt, 8)
        return None if answer is None else answer.startswith(yes)

    def _answer(self, prompt: str, length: int) -> str | None:
        settings = self.settings
        if not settings.get("api_url") or not settings.get("model"):
            return None
        url, model = settings["api_url"], settings["model"]
        try:
            loaded = self._request(url.rsplit("/", 1)[0] + "/ps", None, 5)
            in_use = any(m.get("name") == model for m in loaded.get("models", ()))
            # Her translator uses this model: same num_ctx, or Ollama reloads
            # it. Loaded only for this question, it soon leaves the GPU again.
            keep = settings.get("keep_alive", "10m") if in_use else "20s"
            reply = self._request(
                url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "think": False,
                    "keep_alive": keep,
                    "options": {
                        "temperature": 0,
                        "num_ctx": settings.get("num_ctx", 2048),
                        "num_predict": length,
                    },
                },
                90,
            )
            return reply["message"]["content"].strip()
        except (OSError, KeyError, ValueError):
            return None
