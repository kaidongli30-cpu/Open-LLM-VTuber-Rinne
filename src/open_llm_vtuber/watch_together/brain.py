"""The watch-together brain request (MON-98 decisions 15, 18, 19).

One request at a time, with the same system prompt a desktop text turn
would get at this moment (persona, Layer 2, recent diaries, scene, rules)
and the current context, plus one new user message of fixed and variable
blocks. Nothing here changes the live agent: no ``_to_messages``, no
memory writes, no tools. The route follows the menu exactly like a chat
turn; APINebula uses a separate relay instance with the brain's settings.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
import json
from time import monotonic
from types import SimpleNamespace
from typing import Any, Awaitable, Callable

from loguru import logger

from ..agent.input_types import BatchInput, TextData, TextSource
from ..memory.message_time_context import (
    add_message_time_context,
    format_current_time_context,
)
from ..reply_language import current_reply_language
from ..usage_functions import WATCH, usage_function
from .usage import (
    OFFICIAL_CHECK_RMB,
    UsageLedger,
    estimate_tokens_from_chars,
    relay_opus_rmb,
    relay_usage_tokens,
)

RELAY_ERROR_PREFIXES = ("Error calling the chat endpoint", "__API_NOT_SUPPORT_TOOLS__")
# Output allowance used for the worst-case estimate and when no usage arrives.
ASSUMED_OUTPUT_TOKENS = 600
BrainBackground = Callable[[datetime], Awaitable[dict]]


def time_notification(now: datetime, language: object = "zh") -> str:
    """The exact current-time block of ``BasicMemoryAgent._to_messages``."""

    return format_current_time_context(now, language)


def merge_same_role(messages: list[dict], language: object = "zh") -> list[dict]:
    """Join neighbours of the same role into one message (a request copy only).

    A later part keeps its own time label inside the joined text, so the
    official view (raw memory) and the relay view read the same.
    """

    merged: list[dict] = []
    for message in messages:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous.get("role") == message.get("role")
            and isinstance(previous.get("content"), str)
            and isinstance(message.get("content"), str)
        ):
            part = message["content"]
            stamp = message.get("timestamp")
            if "timestamp" in previous and isinstance(stamp, str):
                part = add_message_time_context(part, stamp, language=language)
            merged[-1] = {**previous, "content": previous["content"] + "\n\n" + part}
        else:
            merged.append(dict(message))
    return merged


def history_messages(memory: list[dict], language: object = "zh") -> tuple[list[str], list[dict]]:
    """The history loop of ``_to_messages`` (legacy system folded), merged."""

    legacy: list[str] = []
    messages: list[dict] = []
    for message in memory:
        if message.get("role") == "system":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                legacy.append(content.strip())
            continue
        provider_message = {k: v for k, v in message.items() if k != "timestamp"}
        stamp = message.get("timestamp")
        content = provider_message.get("content")
        if isinstance(stamp, str) and isinstance(content, str):
            provider_message["content"] = add_message_time_context(content, stamp, language=language)
        messages.append(provider_message)
    return legacy, merge_same_role(messages, language)


def view_memory(memory: list[dict], language: object = "zh") -> list[dict]:
    """Raw memory for the official route's own history builder, merged."""

    system = [m for m in memory if m.get("role") == "system"]
    turns = [m for m in memory if m.get("role") in ("user", "assistant")]
    return [*system, *merge_same_role(turns, language)]


def compose_system_prompt(agent, metadata: dict, legacy: list[str]) -> str:
    """Same composer and finalizer as a desktop text turn, without tools."""

    from ..agent.agents.basic_memory_agent import BasicMemoryAgent

    composer = SimpleNamespace(
        _system=getattr(agent, "_system", ""),
        _recent_memory_context=getattr(agent, "_recent_memory_context", ""),
        # No tools are sent, so the tool catalogue is left out, as in the
        # official route's own request builder.
        _use_mcpp=False,
    )
    probe = BatchInput(texts=[], metadata=metadata)
    system = BasicMemoryAgent._compose_request_system_prompt(composer, probe, legacy)

    def text(key: str) -> str:
        value = metadata.get(key)
        return value.strip() if isinstance(value, str) else ""

    finalizer = SimpleNamespace(
        _mandatory_response_rules=text("mandatory_response_rules"),
        _scene_continuity_system_instruction=text(
            "scene_continuity_system_instruction"
        ),
        _proactive_screen_observation_instruction="",
        _request_is_proactive=False,
    )
    return BasicMemoryAgent._finalize_request_system_prompt(finalizer, system)


class WatchAgentView:
    """What the official route reads from the agent, for one watch request."""

    def __init__(self, agent, memory: list[dict], system_prompt: str) -> None:
        self._agent = agent
        self._memory = memory
        self._system = getattr(agent, "_system", "")
        self._recent_memory_context = getattr(agent, "_recent_memory_context", "")
        self._watch_system_prompt = system_prompt

    def _to_text_prompt(self, input_data: BatchInput) -> str:
        from ..agent.agents.basic_memory_agent import BasicMemoryAgent

        return BasicMemoryAgent._to_text_prompt(self, input_data)

    def _current_request_system_prompt(self) -> str:
        return self._watch_system_prompt

    def _finalize_request_system_prompt(self, system_prompt: str) -> str:
        return system_prompt


@dataclass
class WatchRequest:
    system: str
    messages: list[dict]
    input_data: BatchInput
    view: WatchAgentView
    user_text: str
    now: datetime
    characters: int = 0

    @property
    def worst_rmb(self) -> float:
        # After a quiet spell the relay writes the whole request to its cache
        # and bills it at 6.25 instead of 5 (seen twice on 2026-10-31).
        return relay_opus_rmb(
            uncached=0,
            cache_write=estimate_tokens_from_chars(self.characters),
            output=ASSUMED_OUTPUT_TOKENS,
        )


def build_request(
    agent, metadata: dict, blocks: list[str], now: datetime
) -> WatchRequest:
    """Pure: copies the context, never touches the agent's turn state."""

    memory = [dict(m) for m in getattr(agent, "_memory", [])]
    language = current_reply_language()
    legacy, history = history_messages(memory, language)
    system = compose_system_prompt(agent, metadata, legacy)
    content = [dict(type="text", text=time_notification(now, language))]
    content += [dict(type="text", text=block) for block in blocks if block]
    messages = [*history, dict(role="user", content=content)]
    request_metadata = dict(metadata, watch_together_request=True)
    input_data = BatchInput(
        texts=[TextData(source=TextSource.INPUT, content=blocks[0])],
        metadata=request_metadata,
    )
    characters = len(
        json.dumps(dict(system=system, messages=messages), ensure_ascii=False)
    )
    return WatchRequest(
        system=system,
        messages=messages,
        input_data=input_data,
        view=WatchAgentView(agent, view_memory(memory, language), system),
        user_text=blocks[0],
        now=now,
        characters=characters,
    )


@dataclass
class BrainResult:
    reply: str = ""
    route: str = "relay"
    reason: str = ""
    provider: str = ""
    fallback_from: str | None = None
    fallback_reason: str | None = None
    seconds: float = 0.0
    rmb: float = 0.0
    usd: float = 0.0
    tokens: dict = field(default_factory=dict)
    estimated: bool = False
    error: str = ""
    official_attempted: bool = False


def make_relay_llm(agent_config):
    """A separate relay instance with the chat brain's provider and settings.

    Built the way ``AgentFactory`` builds ``agent._llm``, so a watch request
    never shares the chat brain's client or its per-turn trace sink.
    """

    from ..agent.stateless_llm_factory import LLMFactory

    provider = agent_config.agent_settings.basic_memory_agent.llm_provider
    llm_config = dict(agent_config.llm_configs.model_dump().get(provider) or {})
    llm_config.pop("interrupt_method", None)
    if not llm_config:
        raise ValueError(f"Configuration not found for LLM provider: {provider}")
    return LLMFactory.create_llm(llm_provider=provider, system_prompt="", **llm_config)


def _relay_reason(category: str) -> str:
    if category in {"check_failed", "gate_blocked", "presend_unrecorded"}:
        return category
    return "official_refusal" if category == "refusal" else "official_error"


class ChatBackground:
    """Read-only copy of the background a desktop text turn gets."""

    def __init__(self, character_config, history_root) -> None:
        self.character_config = character_config
        self.history_root = history_root

    async def __call__(self, now: datetime) -> dict:
        from ..conversations.scene_continuity import (
            decide_scene_continuity_instruction,
        )
        from ..memory.layer2_context import load_current_layer2_context
        from ..memory.mandatory_response_rules import load_mandatory_response_rules
        from ..memory.scene_state import SceneStateStore

        root = self.history_root
        metadata: dict[str, Any] = {"request_received_at": now.isoformat()}
        continuity = await asyncio.to_thread(
            decide_scene_continuity_instruction,
            root,
            source_channel="desktop",
            reference_time=now,
        )
        if continuity.enabled:
            metadata["scene_continuity_system_instruction"] = continuity.instruction
        settings = self.character_config.agent_config.agent_settings.basic_memory_agent
        if getattr(settings, "scene_memory_enabled", False):
            store = SceneStateStore(root)
            snapshot = await asyncio.to_thread(store.load)
            metadata["current_scene_context"] = store.context_text(snapshot)
        layer2 = self.character_config.layer2_memory_generation
        if layer2.enabled and layer2.inject_into_conversation:
            result = await asyncio.to_thread(load_current_layer2_context, root)
            if result.context:
                metadata["layer2_user_background"] = result.context
        rules = await asyncio.to_thread(load_mandatory_response_rules, root)
        if rules.context:
            metadata["mandatory_response_rules"] = rules.context
        return metadata


class WatchBrain:
    """Sends one decision at a time; a cancelled request is settled, not used."""

    def __init__(
        self,
        agent,
        relay_llm,
        *,
        background: BrainBackground,
        ledger: UsageLedger,
        timeout_seconds: float = 80.0,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.agent = agent
        self.relay = relay_llm
        self.background = background
        self.ledger = ledger
        self.timeout_seconds = float(timeout_seconds)
        self.now = now or (lambda: datetime.now().astimezone())
        self._lock = asyncio.Lock()

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    def _runtime(self, force_relay: bool):
        runtime = getattr(self.agent, "_official_route_runtime", None)
        if force_relay or runtime is None or not getattr(runtime, "enabled", False):
            return None
        return runtime

    async def ask(
        self, blocks: list[str], *, kind: str = "decision", force_relay: bool = False
    ) -> BrainResult:
        async with self._lock:
            now = self.now()
            metadata = await self.background(now)
            request = build_request(self.agent, metadata, blocks, now)
            result = BrainResult()
            if self.ledger.would_exceed(request.worst_rmb, now=now):
                result.error = "cap"
                return result
            started = monotonic()
            try:
                with usage_function(getattr(self.ledger, "function", WATCH)):
                    await asyncio.wait_for(
                        self._route(request, result, kind, force_relay),
                        self.timeout_seconds,
                    )
            except asyncio.TimeoutError:
                result.error = "timeout"
                result.reply = ""
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("[陪看] 想一想失败：{}", type(exc).__name__)
                result.error = "error"
                result.reply = ""
            finally:
                result.seconds = round(monotonic() - started, 3)
            return result

    async def _route(
        self, request: WatchRequest, result: BrainResult, kind, force_relay
    ):
        runtime = self._runtime(force_relay)
        if runtime is None:
            result.reason = "manual_relay" if force_relay else "disabled"
            await self._relay(request, result, kind)
            return
        from ..official_route.runtime_client import OfficialRouteFailure

        choice = await runtime.prepare_turn(
            request.view,
            request.input_data,
            request.messages,
            request.user_text,
            set(),
            [],
        )
        finish = {"route": choice.route, "route_reason": choice.reason}
        error = None
        result.official_attempted = bool(
            choice.route == "official" or choice.check_audit
        )
        try:
            if choice.route == "google":
                # Google answers the relay's prompt on its own client.
                finish.update(route="official")
                parts = []
                try:
                    async for item in choice.client.chat_completion(
                        request.messages, system=request.system
                    ):
                        if isinstance(item, str):
                            parts.append(item)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    error = getattr(exc, "category", "provider_error")
                    finish.update(route="relay", route_reason=_relay_reason(error))
                    result.reason = finish["route_reason"]
                    await self._relay(request, result, kind)
                    return
                result.reply = "".join(parts)
                result.route, result.reason = "official", "official"
                result.provider = choice.provider
                return
            if choice.route != "official":
                result.reason = choice.reason
                await self._relay(request, result, kind)
                return
            while True:
                emitted = False
                # The reservation's rule (official_route/runtime.py): her thoughts
                # are minutes apart, so Anthropic's cache has to last an hour.
                cache = (
                    {"cache_ttl": "1h"}
                    if choice.provider == "anthropic"
                    and not request.input_data.metadata.get("proactive_speak")
                    else {}
                )
                try:
                    parts = []
                    async for event in choice.client.chat_completion(
                        choice.messages, choice.system, [], **cache
                    ):
                        if (
                            isinstance(event, dict)
                            and event.get("type") == "text_delta"
                        ):
                            emitted = True
                            parts.append(str(event.get("text") or ""))
                    result.reply = "".join(parts)
                    result.route, result.reason = "official", "official"
                    result.provider = choice.provider
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    category = getattr(exc, "category", "provider_error")
                    if not isinstance(exc, OfficialRouteFailure):
                        logger.warning("[陪看] 官方想一想出错：{}", type(exc).__name__)
                    error = category
                    alternate = (
                        None
                        if emitted or getattr(exc, "emitted_text", False)
                        else await runtime.prepare_alternate(
                            choice,
                            category,
                            request.view,
                            request.input_data,
                            request.messages,
                            request.user_text,
                            set(),
                            [],
                        )
                    )
                    if alternate is not None:
                        choice, error = alternate, None
                        finish = {"route": "official", "route_reason": "official"}
                        continue
                    finish = {"route": "relay", "route_reason": _relay_reason(category)}
                    result.reason = finish["route_reason"]
                    await self._relay(request, result, kind)
                    return
        finally:
            try:
                await runtime.finish_turn(choice, finish, reply="", error=error)
            except Exception as exc:
                logger.warning("[陪看] 结算官方预留失败：{}", type(exc).__name__)
            usd = float(finish.get("official_usd") or 0.0)
            result.usd += usd
            result.fallback_from = finish.get("fallback_from")
            result.fallback_reason = finish.get("fallback_reason")
            if result.official_attempted:
                # The content check runs on the relay; its ¥ is an estimate.
                self.ledger.record(
                    kind="check",
                    model="official_route",
                    route="relay",
                    rmb=OFFICIAL_CHECK_RMB,
                    result=str(finish.get("route_reason", "")),
                    estimated=True,
                    now=request.now,
                )
            if usd or result.route == "official":
                # Official $ follows the route's own daily budget, not the ¥ cap.
                self.ledger.record(
                    kind=kind,
                    model=choice.provider or "official",
                    route="official",
                    usd=usd,
                    result=error or "ok",
                    now=request.now,
                )

    async def _relay(self, request: WatchRequest, result: BrainResult, kind: str):
        rows: list[dict] = []
        push = getattr(self.relay, "push_trace_sink", None)
        token = push(rows.append) if callable(push) else None
        parts: list[str] = []
        started = monotonic()
        outcome = "cancelled"
        try:
            async for chunk in self.relay.chat_completion(
                request.messages, system=request.system
            ):
                if isinstance(chunk, str):
                    parts.append(chunk)
            outcome = "ok"
        finally:
            if token is not None:
                self.relay.reset_trace_sink(token)
            text = "".join(parts)
            if outcome == "ok" and text.startswith(RELAY_ERROR_PREFIXES):
                outcome = "relay_error"
            usage = next(
                (
                    row.get("usage")
                    for row in rows
                    if row.get("event") == "request_completed" and row.get("usage")
                ),
                None,
            )
            tokens = relay_usage_tokens(usage)
            estimated = tokens is None
            if estimated:
                # No usage: count the whole request as a cache write, the
                # dearest way the relay bills input.
                tokens = dict(
                    uncached=0,
                    cached=0,
                    cache_write=estimate_tokens_from_chars(request.characters),
                    output=estimate_tokens_from_chars(len(text))
                    if text
                    else ASSUMED_OUTPUT_TOKENS,
                )
            rmb = relay_opus_rmb(
                uncached=tokens["uncached"],
                cached=tokens["cached"],
                cache_write=tokens["cache_write"],
                cache_write_1h=tokens.get("cache_write_1h", 0),
                output=tokens["output"],
            )
            result.rmb += rmb
            result.tokens = tokens
            result.estimated = estimated
            result.route = "relay"
            self.ledger.record(
                kind=kind,
                model=str(getattr(self.relay, "model", "relay")),
                route="relay",
                rmb=rmb,
                tokens=tokens,
                seconds=monotonic() - started,
                result=outcome,
                estimated=estimated,
                now=request.now,
            )
        if outcome == "relay_error":
            result.error = "relay_error"
            result.reply = ""
        else:
            result.reply = text


__all__ = [
    "BrainResult",
    "ChatBackground",
    "WatchAgentView",
    "WatchBrain",
    "WatchRequest",
    "build_request",
    "compose_system_prompt",
    "history_messages",
    "make_relay_llm",
    "merge_same_role",
    "time_notification",
    "view_memory",
]
