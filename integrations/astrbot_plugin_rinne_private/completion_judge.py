"""Local "has the user finished typing?" judge for the QQ quiet-period submit.

The question is answered by a small local model through a loopback-only Ollama
(`127.0.0.1`).  Chat text never leaves this machine and nothing is paid for.
Every failure (switched off, unreachable, too slow, unreadable answer) comes back
as ``unknown``, so the caller submits exactly as it did before this module existed.
Only the verdict, a short reason code and the elapsed time are ever reported; the
text that was judged is neither logged nor kept.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from time import monotonic
from typing import Any, Callable
from urllib.parse import urlsplit

import aiohttp

FINISHED = "finished"
UNFINISHED = "unfinished"
UNKNOWN = "unknown"

DEFAULT_MODEL = "qwen3.5:4b-q4_K_M"
DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT_SECONDS = 4.0
DEFAULT_COLD_TIMEOUT_SECONDS = 15.0

# The live translator talks to the same model with the same context size and keep-alive.
# Matching them lets Ollama keep one loaded copy for both users instead of reloading.
KEEP_ALIVE = "10m"
NUM_CTX = 2048
NUM_PREDICT = 6
# The model counts as warm for a little less than KEEP_ALIVE after the last good answer.
WARM_FOR_SECONDS = 540.0

# Only the end of a long pile matters, and the model's window is small.
MAX_TEXT_CHARS = 400
MAX_REPLY_CHARS = 120

ANSWER_FINISHED = "说完了"
ANSWER_UNFINISHED = "没说完"

JUDGE_SYSTEM_PROMPT = (
    "你是聊天旁观者，只判断一件事：用户在手机上连着发来的这段话，现在是不是已经说完了。\n"
    "这段话是用户分好几条发的，已经按先后顺序连成一段，中间没有标点很正常。凛祢上一次说的话附在前面，只当背景。\n"
    "重点看最后几个字。\n"
    "说完了：最后一句意思完整，对方可以直接接话。很短的话也算说完，比如“嗯”“行”“好的”“收到”“哈哈”“早安”“在忙”；"
    "问句、感叹、没有标点的完整句子也都算说完。\n"
    "没说完：最后一句停在半截，后面明显还要接。常见的有四种：\n"
    "1. 停在连接词上，比如“但是、因为、所以、然后、然后就、不过、其实、如果、结果、于是”；\n"
    "2. 只说了开头，没说做了什么，比如“她、那个人、我们俩、到时候你”；\n"
    "3. 动作后面缺了对象或结果，比如“看见了、借我、打算、想去”；\n"
    "4. 只是开场白，比如“你猜怎么着、说起来、你听我讲”。\n"
    "真拿不准的时候，回答“说完了”。\n"
    "只回答三个字，不要解释：说完了 或者 没说完。"
)

# (凛祢上一次说的话, 用户连着发来的话, 答案)；全部是自己编的通用例句。
JUDGE_EXAMPLES: tuple[tuple[str, str, str], ...] = (
    ("", "好的收到", ANSWER_FINISHED),
    ("", "你猜怎么着", ANSWER_UNFINISHED),
    ("晚上想吃什么呀？", "随便，你定吧", ANSWER_FINISHED),
    ("", "今天去超市买了苹果但是", ANSWER_UNFINISHED),
    ("", "今天地铁人特别多我差点没挤上去", ANSWER_FINISHED),
    ("", "我昨天遇到一个老同学她", ANSWER_UNFINISHED),
    ("我先去睡啦", "早安", ANSWER_FINISHED),
    ("", "你明天能不能陪我去", ANSWER_UNFINISHED),
    ("", "哈哈笑死我了", ANSWER_FINISHED),
    ("", "昨天一直下雨所以", ANSWER_UNFINISHED),
    ("", "你说这个周末要不要去看电影", ANSWER_FINISHED),
    ("在忙什么呀？", "再就是", ANSWER_UNFINISHED),
    ("", "在忙", ANSWER_FINISHED),
    ("", "我刚才看到楼下有只猫然后就", ANSWER_UNFINISHED),
    ("", "没事我自己可以", ANSWER_FINISHED),
    ("", "我觉得吧到时候你", ANSWER_UNFINISHED),
    ("", "我回家煮了面然后看了一会儿剧就睡了", ANSWER_FINISHED),
    ("", "说起来", ANSWER_UNFINISHED),
    ("", "那你早点睡吧", ANSWER_FINISHED),
    ("", "我决定了明年一定要", ANSWER_UNFINISHED),
    ("", "刚下班路上有点堵", ANSWER_FINISHED),
    ("", "他说他不太想去结果", ANSWER_UNFINISHED),
    ("", "嗯行吧", ANSWER_FINISHED),
    ("", "要不是你提醒我我差点", ANSWER_UNFINISHED),
)


class JudgeConfigurationError(ValueError):
    pass


def _require_loopback_base_url(url: str) -> str:
    parsed = urlsplit(str(url).strip())
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1"}:
        raise JudgeConfigurationError("completion judge URL must use loopback HTTP")
    if parsed.username or parsed.password or not parsed.port:
        raise JudgeConfigurationError(
            "completion judge URL must contain only host and port"
        )
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise JudgeConfigurationError("completion judge URL must not have a path")
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    return f"http://{host}:{parsed.port}"


@dataclass(frozen=True, slots=True)
class JudgeResult:
    verdict: str
    seconds: float = 0.0
    # ok | disabled | non_text | empty | timeout | unreachable | http_error | bad_output | backoff
    reason: str = "ok"
    cold: bool = False


def parse_verdict(answer: object) -> str:
    """Strict reading of the model's few-word answer; anything else is `unknown`."""

    if not isinstance(answer, str):
        return UNKNOWN
    value = answer.strip().strip("。.!！「」\"'“”`").strip()
    if value.startswith(ANSWER_UNFINISHED):
        return UNFINISHED
    if value.startswith(ANSWER_FINISHED):
        return FINISHED
    return UNKNOWN


def _turn(previous_reply: str, text: str) -> str:
    lines = []
    reply = previous_reply.strip()
    if reply:
        lines.append(f"凛祢上一次说：「{reply[-MAX_REPLY_CHARS:]}」")
    lines.append(f"用户连着发来：「{text.strip()[-MAX_TEXT_CHARS:]}」")
    return "\n".join(lines)


def build_messages(text: str, previous_reply: str = "") -> list[dict[str, str]]:
    messages = [{"role": "system", "content": JUDGE_SYSTEM_PROMPT}]
    for reply, example, answer in JUDGE_EXAMPLES:
        messages.append({"role": "user", "content": _turn(reply, example)})
        messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": _turn(previous_reply, text)})
    return messages


class CompletionJudge:
    def __init__(
        self,
        *,
        enabled: bool = True,
        model: str = DEFAULT_MODEL,
        url: str = DEFAULT_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        cold_timeout_seconds: float = DEFAULT_COLD_TIMEOUT_SECONDS,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if timeout_seconds <= 0 or cold_timeout_seconds <= 0:
            raise JudgeConfigurationError("completion judge timeouts must be positive")
        if not str(model).strip():
            raise JudgeConfigurationError("completion judge model must not be blank")
        self.enabled = bool(enabled)
        self.model = str(model).strip()
        self.base_url = _require_loopback_base_url(url)
        self.timeout_seconds = float(timeout_seconds)
        self.cold_timeout_seconds = max(
            float(cold_timeout_seconds), self.timeout_seconds
        )
        self._clock = clock
        self._last_ok: float | None = None
        self._session: aiohttp.ClientSession | None = None

    def is_cold(self) -> bool:
        return self._last_ok is None or self._clock() - self._last_ok > WARM_FOR_SECONDS

    def build_payload(self, text: str, previous_reply: str = "") -> dict[str, Any]:
        return {
            "model": self.model,
            "stream": False,
            "think": False,
            "keep_alive": KEEP_ALIVE,
            "options": {
                "temperature": 0,
                "num_predict": NUM_PREDICT,
                "num_ctx": NUM_CTX,
            },
            "messages": build_messages(text, previous_reply),
        }

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(trust_env=False)
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def judge(
        self,
        text: str,
        previous_reply: str = "",
        *,
        ends_with_text: bool = True,
    ) -> JudgeResult:
        if not self.enabled:
            return JudgeResult(UNKNOWN, 0.0, "disabled")
        if not ends_with_text:
            # A picture, file or sticker ends the pile: nothing left to be half-said.
            return JudgeResult(FINISHED, 0.0, "non_text")
        if not str(text).strip():
            return JudgeResult(UNKNOWN, 0.0, "empty")
        cold = self.is_cold()
        timeout = self.cold_timeout_seconds if cold else self.timeout_seconds
        started = self._clock()
        reason, answer = "ok", None
        try:
            session = await self._get_session()
            async with session.post(
                self.base_url + "/api/chat",
                json=self.build_payload(text, previous_reply),
                # A loopback connect is instant when Ollama is up; Windows keeps retrying a refused one for
                # about two seconds, so give up on connecting after one.
                timeout=aiohttp.ClientTimeout(total=timeout, connect=min(timeout, 1.0)),
            ) as response:
                if response.status != 200:
                    reason = "http_error"
                else:
                    body = await response.json(content_type=None)
                    message = body.get("message") if isinstance(body, dict) else None
                    answer = (
                        message.get("content") if isinstance(message, dict) else None
                    )
        except asyncio.TimeoutError as exc:
            # With nothing listening, Windows runs into the connect limit above first: that is "not running".
            never_connected = isinstance(exc, getattr(aiohttp, "ConnectionTimeoutError", ()))
            reason = "unreachable" if never_connected else "timeout"
        except (aiohttp.ClientError, OSError):
            reason = "unreachable"
        except ValueError:
            reason = "bad_output"
        seconds = max(0.0, self._clock() - started)
        if reason != "ok":
            return JudgeResult(UNKNOWN, seconds, reason, cold)
        verdict = parse_verdict(answer)
        if verdict == UNKNOWN:
            return JudgeResult(UNKNOWN, seconds, "bad_output", cold)
        self._last_ok = self._clock()
        return JudgeResult(verdict, seconds, "ok", cold)


class QuietlyAbsentJudge:
    """Stop asking for a while when Ollama is not running or does not have the model."""

    def __init__(
        self,
        judge: CompletionJudge,
        *,
        retry_seconds: float = 600.0,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._judge = judge
        self._retry_seconds = retry_seconds
        self._clock = clock
        self._retry_at = 0.0

    async def judge(
        self,
        text: str,
        previous_reply: str = "",
        *,
        ends_with_text: bool = True,
    ) -> JudgeResult:
        if self._clock() < self._retry_at:
            return JudgeResult(UNKNOWN, 0.0, "backoff")
        result = await self._judge.judge(
            text, previous_reply, ends_with_text=ends_with_text
        )
        if result.reason in {"unreachable", "http_error"}:
            self._retry_at = self._clock() + self._retry_seconds
        return result

    async def close(self) -> None:
        await self._judge.close()
