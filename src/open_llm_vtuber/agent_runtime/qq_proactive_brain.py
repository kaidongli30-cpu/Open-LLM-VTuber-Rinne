"""Isolated, read-only QQ proactive request construction (MON-138).

No tools, no official router, no conversation/scene writes. Only commit owns
history. The normal relay composer/finalizer and question guard are reused.
"""
from __future__ import annotations

import asyncio
from copy import copy, deepcopy
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
import json
from loguru import logger

from ..agent.agents.basic_memory_agent import (
    BasicMemoryAgent, _strip_leading_internal_analysis, _strip_answer_number_prefix,
    _strip_provider_control_tokens, _strip_message_time_context_echo,
)
from ..agent.input_types import BatchInput
from ..conversations.attention_slot import (
    CARD_INSTRUCTION_END, CARD_INSTRUCTION_START, REMINDER_HEADER,
    QQ_PROACTIVE_CARD_INSTRUCTION_END, QQ_PROACTIVE_CARD_INSTRUCTION_START,
    QQ_PROACTIVE_REMINDER_HEADER,
    SceneCardStore, append_previous_card_reference, build_response_reminder,
    extract_scene_card, render_previous_card,
)
from ..conversations.scene_continuity import decide_scene_continuity_instruction
from ..data_paths import character_history_root
from ..memory.layer2_context import load_current_layer2_context
from ..memory.mandatory_response_rules import load_mandatory_response_rules
from ..memory.message_time_context import add_message_time_context, memory_day_for_timestamp
from ..reply_language import current_reply_language
from ..usage_functions import usage_function
from ..memory.scene_state import SceneStateStore
from ..memory.session_context import load_cloud_session_memory
from ..memory.turn_memory_refresh import refresh_recent_memory_for_turn, load_layer2_for_turn
from ..watch_together.brain import make_relay_llm, time_notification
from ..watch_together.usage import relay_opus_rmb, relay_usage_tokens, estimate_tokens_from_chars
from .text_turn import (
    QQ_PROACTIVE_FOLLOWUP_CUE, QQ_PROACTIVE_NEW_TOPIC_CUE,
    QQ_PROACTIVE_STICKER_CLAUSE, QQ_REMINDER_CUE, qq_channel_instruction, qq_sticker_pick_hint,
    normalize_qq_response_text,
)

ERROR_PREFIXES = ("Error calling the chat endpoint", "__API_NOT_SUPPORT_TOOLS__")
# Unknown requests keep a conservative reservation, including unfinished retries.
UNKNOWN_OUTPUT_TOKENS = 4096


class ProactiveBrainError(RuntimeError):
    def __init__(self, reason, usage=None):
        super().__init__(reason)
        self.usage = usage or {"tokens": 0, "estimated_cny": 0.0, "question_removed": 0}


@dataclass
class ProactiveRequest:
    system: str
    messages: list
    history: list
    last_user_text: str
    view: object
    metadata: dict
    now: datetime


async def read_background(context, now):
    """Refresh only copies with ordinary turn fallback rules; never call prepare_turn."""
    frozen = copy(context)
    frozen.agent_engine = copy(context.agent_engine)
    agent = frozen.agent_engine
    agent._memory = deepcopy(getattr(agent, "_memory", []))
    root = character_history_root(context.character_config.conf_uid)
    settings = context.character_config.agent_config.agent_settings.basic_memory_agent
    metadata = {"source_channel": "qq", "qq_proactive": True}
    # Ordinary private turns first refresh the shared current-day chat, including
    # desktop turns completed since the last QQ message. Hydrate only this copy.
    if root.exists():
        try:
            retrieval = settings.long_term_memory_retrieval
            snapshot = await asyncio.to_thread(
                load_cloud_session_memory, root,
                recent_memory_days=retrieval.recent_memory_days,
                include_recent_context=retrieval.enabled,
                recent_diary_compaction_enabled=getattr(
                    retrieval, "recent_diary_compaction_enabled", True
                ),
            )
            agent._memory = deepcopy(list(snapshot.messages))
            setter = getattr(agent, "set_recent_memory_context", None)
            if callable(setter):
                setter(snapshot.recent_context)
            frozen.recent_memory_context = snapshot.recent_context
            frozen.recent_memory_diagnostics = deepcopy(snapshot.diagnostics)
        except Exception as exc:
            logger.warning("主动回合共享聊天刷新失败，保留已加载副本：{}", type(exc).__name__)
    try:
        await refresh_recent_memory_for_turn(frozen, root, reference_time=now)
    except (OSError, UnicodeError, ValueError):
        pass  # Ordinary QQ preserves the last successfully loaded context.
    layer = context.character_config.layer2_memory_generation
    if layer.enabled and layer.inject_into_conversation:
        result = await load_layer2_for_turn(frozen, root, loader=load_current_layer2_context)
        if result.context:
            metadata["layer2_user_background"] = result.context
    continuity = decide_scene_continuity_instruction(root, source_channel="qq", reference_time=now)
    if continuity.enabled:
        metadata["scene_continuity_system_instruction"] = continuity.instruction
    if getattr(settings, "scene_memory_enabled", False):
        store = SceneStateStore(root)
        snapshot = await asyncio.to_thread(store.load)
        # prepare_turn with no new user facts changes the logical day only.
        snapshot["memory_day"] = memory_day_for_timestamp(now).isoformat()
        metadata["current_scene_context"] = store.context_text(snapshot)
    rules = await asyncio.to_thread(load_mandatory_response_rules, root)
    if rules.context:
        metadata["mandatory_response_rules"] = rules.context
        if getattr(settings, "response_reminder_enabled", False):
            reminder = build_response_reminder(rules.context)
            if reminder:
                metadata["response_reminder"] = reminder
    if getattr(settings, "scene_card_enabled", False):
        card = await asyncio.to_thread(SceneCardStore(root).load_fresh, now)
        if card is not None:
            metadata["scene_card_previous_text"] = render_previous_card(card["card_lines"], card["written_at"])
        metadata["scene_card_instruction"] = (
            CARD_INSTRUCTION_START if getattr(settings, "scene_card_position", "end") == "start"
            else CARD_INSTRUCTION_END
        )
    # Her own calendar: she reads it before speaking first; she does not write here.
    from ..own_calendar import runtime as calendar_runtime
    own_calendar = await asyncio.to_thread(calendar_runtime.calendar_context, context, now)
    if own_calendar:
        metadata[calendar_runtime.CONTEXT_KEY] = own_calendar
    return agent, metadata


def build_request(agent, metadata, *, kind, minutes=0, hours=0, now_text="", now=None, sticker_store,
                  reminders=()):
    """Use exactly the normal history loop, relay tone composer and finalizer."""
    now = now or datetime.now().astimezone()
    view = copy(agent)
    view._memory = deepcopy(getattr(agent, "_memory", []))
    metadata = deepcopy(metadata)
    metadata.update(source_channel="qq", qq_proactive=True,
                    channel_system_instruction=qq_channel_instruction(sticker_store.root))
    reminder = metadata.get("response_reminder", "")
    if isinstance(reminder, str) and reminder.startswith(REMINDER_HEADER + "\n"):
        metadata["response_reminder"] = QQ_PROACTIVE_REMINDER_HEADER + reminder[len(REMINDER_HEADER):]
    card = metadata.get("scene_card_instruction")
    if card == CARD_INSTRUCTION_START:
        metadata["scene_card_instruction"] = QQ_PROACTIVE_CARD_INSTRUCTION_START
    elif card == CARD_INSTRUCTION_END:
        metadata["scene_card_instruction"] = QQ_PROACTIVE_CARD_INSTRUCTION_END
    if sticker_store.switches()["stickers"]:
        # A few random "everyday" stickers for this turn; only in this request, never in memory.
        metadata["qq_sticker_pick"] = qq_sticker_pick_hint(sticker_store.root)
    history, legacy = [], []
    for item in view._memory:
        if item.get("role") == "system":
            if isinstance(item.get("content"), str) and item["content"].strip():
                legacy.append(item["content"].strip())
            continue
        row = {key: deepcopy(value) for key, value in item.items() if key != "timestamp"}
        if isinstance(item.get("timestamp"), str) and isinstance(row.get("content"), str):
            row["content"] = add_message_time_context(
                row["content"], item["timestamp"], language=current_reply_language()
            )
        history.append(row)
    metadata["_scene_card_in_history"] = append_previous_card_reference(
        history, metadata.get("scene_card_previous_text", ""))
    batch = BatchInput(texts=[], metadata=metadata)
    view._request_legacy_system_messages = legacy
    view._request_system_prompt = BasicMemoryAgent._compose_request_system_prompt(view, batch, legacy)
    view._relay_request_system_base = ""
    view._library_turn_evidence = None
    view._request_is_proactive = False
    view._proactive_screen_observation_instruction = ""
    view._qq_texting_instruction = metadata["channel_system_instruction"].strip()
    view._mandatory_response_rules = metadata.get("mandatory_response_rules", "").strip()
    view._scene_continuity_system_instruction = metadata.get("scene_continuity_system_instruction", "").strip()
    view._active_scene_metadata = metadata
    BasicMemoryAgent._prepare_relay_history(view, history, batch)
    base = view._relay_request_system_base or view._request_system_prompt
    system = BasicMemoryAgent._finalize_request_system_prompt(view, base)
    clause = QQ_PROACTIVE_STICKER_CLAUSE if sticker_store.switches()["stickers"] and sticker_store.available() else ""
    if kind == "followup":
        cue = QQ_PROACTIVE_FOLLOWUP_CUE.format(minutes=int(minutes), sticker_clause=clause)
    elif kind == "new_topic":
        cue = QQ_PROACTIVE_NEW_TOPIC_CUE.format(hours=int(hours), now_text=now_text, sticker_clause=clause)
    elif kind == "reminder" and reminders:
        from ..timed_reminder.prompts import turn_text
        cue = turn_text(reminders, now, QQ_REMINDER_CUE)
    else:
        raise ValueError("invalid_proactive_kind")
    content = [{"type": "text", "text": time_notification(now)}]
    # Same ordinary read-only current-window context, if present.
    from ..data_paths import temp_root
    window = temp_root() / "current_window.txt"
    try:
        title = window.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        title = ""
    if title:
        content.append({"type": "text", "text": f"[系统提示：用户当前正在使用的软件窗口是“{title}”。]"})
    if metadata.get("own_calendar_context"):
        content.append({"type": "text", "text": metadata["own_calendar_context"]})
    for block in metadata.get("watch_together_context", ()) or ():
        if isinstance(block, str) and block.strip():
            content.append({"type": "text", "text": block})
    for key in ("response_reminder", "scene_card_instruction", "qq_sticker_pick"):
        if metadata.get(key):
            content.append({"type": "text", "text": metadata[key]})
    content.append({"type": "text", "text": cue})
    last_user = BasicMemoryAgent._latest_user_text(view._memory)
    return ProactiveRequest(system, [*history, {"role": "user", "content": content}],
                            history, last_user, view, metadata, now)


def _relay_model_rmb(model, *, uncached, cached=0, cache_write=0,
                     cache_write_1h=0, output=0):
    if model == "grok-4.6":
        # Relay /api/pricing observed 2026-11-13: model=1, completion=3,
        # cache=.25, enabled Grok group=.5; input CNY/1M = 2 * 1 * .5.
        # Cache writes (including the 1h subset) cost ordinary input, once.
        return (max(0, uncached) + max(0, cache_write)
                + .25 * max(0, cached) + 3 * max(0, output)) / 1e6
    # Preserve the existing conservative Opus estimate for every other model.
    return relay_opus_rmb(uncached=uncached, cached=cached, cache_write=cache_write,
                          cache_write_1h=cache_write_1h, output=output)


def trace_usage(rows, *, model="", fallback_characters=0, output_limit=UNKNOWN_OUTPUT_TOKENS):
    """Count completed calls and retain worst-case cost for every unbilled attempt."""
    requests = {}
    failed_attempts = {}
    recoveries = {row.get("trace_request_id", row.get("request_index"))
                  for row in rows if row.get("event") == "empty_response_recovery"}
    for index, row in enumerate(rows):
        key = row.get("trace_request_id", row.get("request_index", index))
        event = row.get("event")
        if event == "request_started":
            requests.setdefault(key, row)
        if event == "upstream_failed_attempt":
            previous = failed_attempts.get(key, {})
            if row.get("attempt", 0) >= previous.get("attempt", 0):
                failed_attempts[key] = row
            continue
        if event not in ("request_completed", "request_error"):
            continue
        if key not in requests or requests[key].get("event") == "request_started" or row["event"] == "request_completed":
            requests[key] = row
    for request_id in recoveries:
        requests.setdefault(request_id, {})
    if not requests:
        requests = {0: {}}
    tokens_total, cost, calls = 0, 0.0, 0
    input_total = output_total = 0
    for request_id, row in requests.items():
        tokens = relay_usage_tokens(row.get("usage"))
        worst = dict(uncached=0, cached=0,
                     cache_write=estimate_tokens_from_chars(fallback_characters),
                     output=output_limit)
        primary = tokens or worst
        cost += _relay_model_rmb(model, **{key: primary.get(key, 0) for key in
                                          ("uncached", "cached", "cache_write", "cache_write_1h", "output")})
        input_total += sum(primary.get(key, 0) for key in ("uncached", "cached", "cache_write"))
        output_total += primary.get("output", 0)
        tokens_total += sum(primary.get(key, 0) for key in ("uncached", "cached", "cache_write", "output"))
        attempts = row.get("upstream_attempts") or []
        observed = failed_attempts.get(request_id, {})
        count = max(1, len(attempts), int(observed.get("attempt", 0)))
        if row.get("event") == "request_started" and observed.get("will_retry"):
            count = max(count, int(observed["attempt"]) + 1)
        extra = count - 1
        # An empty stream is followed by the existing non-streaming recovery.
        extra += int(request_id in recoveries or any(item.get("outcome") == "empty_stream" for item in attempts))
        if extra:
            cost += extra * _relay_model_rmb(model, **worst)
            tokens_total += extra * (worst["cache_write"] + output_limit)
            input_total += extra * worst["cache_write"]
            output_total += extra * output_limit
        calls += 1 + extra
    return {"tokens": tokens_total, "estimated_cny": cost, "calls": calls,
            "input_tokens": input_total, "output_tokens": output_total}


async def run_request(request, relay, judge, *, record_usage=None):
    """Only the answer and ordinary question check. No tools and no agent mutation."""
    rows, question_rows, parts = [], [], []
    token = relay.push_trace_sink(rows.append) if callable(getattr(relay, "push_trace_sink", None)) else None
    failure = None
    cancelled = False
    chars = len(json.dumps({"system": request.system, "messages": request.messages}, ensure_ascii=False))
    removed = 0
    try:
        async for event in relay.chat_completion(request.messages, request.system, tools=[]):
            if isinstance(event, str):
                parts.append(event)
            elif isinstance(event, dict) and event.get("type") == "text_delta":
                parts.append(event.get("text", ""))
            else:
                raise ProactiveBrainError("unexpected_provider_event")
    except asyncio.CancelledError:
        failure = "cancelled"
        cancelled = True
    except Exception:
        failure = "relay_error"
    finally:
        if token is not None:
            relay.reset_trace_sink(token)
    raw = "".join(parts)
    # Adapters can turn upstream exceptions into plain text; traces remain decisive.
    if any(row.get("event") == "request_error" for row in rows) or raw.lstrip().startswith(ERROR_PREFIXES):
        failure = "relay_error"
    if not raw.strip():
        failure = failure or "empty_response"
    answer_usage = trace_usage(rows, model=getattr(relay, "model", ""), fallback_characters=chars)
    question_usage = {"tokens": 0, "estimated_cny": 0.0, "calls": 0,
                      "input_tokens": 0, "output_tokens": 0}
    try:
        if failure:
            raise ProactiveBrainError(failure)
        if "[不发]" not in raw:
            raw, _, _ = extract_scene_card(raw)
            for cleaner in (_strip_leading_internal_analysis, _strip_answer_number_prefix,
                            _strip_provider_control_tokens, _strip_message_time_context_echo):
                raw = cleaner(raw)
            # The legacy guard can call the main model again. With no judge,
            # keep the proactive draft and continue through normal formatting.
            if judge is not None and ("？" in raw or "?" in raw):
                judge_token = judge.push_trace_sink(question_rows.append) if callable(getattr(judge, "push_trace_sink", None)) else None
                view = request.view
                view._question_judge_llm = judge
                view._library_turn_evidence = None
                try:
                    # Deliberately no synthetic cue in either messages or _memory.
                    raw = await BasicMemoryAgent._rewrite_repetitive_final_response(
                        view, raw, [dict(role="user", content=request.last_user_text)], request.system)
                finally:
                    if judge_token is not None:
                        judge.reset_trace_sink(judge_token)
                    checks = getattr(view, "_question_checks_this_reply", [])
                    count = sum(getattr(check, "calls", 0) for check in checks)
                    if not checks:
                        count = 1  # Cancelled/unknown inspection may have been billed.
                    if count:
                        question_usage = trace_usage(question_rows, model=getattr(judge, "model", ""),
                                                     fallback_characters=chars)
                        question_usage["calls"] = max(count, question_usage["calls"])
                        if not question_rows and count > 1:
                            question_usage["tokens"] *= count
                            question_usage["estimated_cny"] *= count
                            question_usage["input_tokens"] *= count
                            question_usage["output_tokens"] *= count
                    removed = getattr(view, "_relay_calls_this_reply", {}).get("removed_questions", 0)
            from ..live2d_model import sanitize_preserving_qq_stickers
            sanitizer = getattr(getattr(request.view, "_live2d_model", None), "remove_unknown_emotion_tags", None)
            if callable(sanitizer):
                raw = sanitize_preserving_qq_stickers(raw, sanitizer)
            raw = normalize_qq_response_text(raw)
        if not raw.strip():
            raise ProactiveBrainError("empty_visible_reply")
    except asyncio.CancelledError:
        cancelled = True
        failure = "cancelled"
    except Exception as exc:
        failure = str(exc) if isinstance(exc, ProactiveBrainError) else "reply_processing_error"
    usage = {"tokens": answer_usage["tokens"] + question_usage["tokens"],
             "estimated_cny": answer_usage["estimated_cny"] + question_usage["estimated_cny"],
             "question_removed": removed,
             "calls": answer_usage["calls"] + question_usage["calls"],
             "input_tokens": answer_usage["input_tokens"] + question_usage["input_tokens"],
             "output_tokens": answer_usage["output_tokens"] + question_usage["output_tokens"]}
    if record_usage is not None:
        try:
            record_usage(usage)
        except Exception as exc:
            logger.warning("主动用量记录暂不可写：{}", type(exc).__name__)
    if cancelled:
        error = asyncio.CancelledError()
        error.usage = usage
        raise error
    if failure:
        raise ProactiveBrainError(failure, usage)
    return {"raw_text": raw, **usage}


async def generate_proactive_draft(context, *, kind, minutes=0, hours=0, now_text="", sticker_store,
                                   reminders=()):
    now = datetime.now().astimezone()
    agent, metadata = await read_background(context, now)
    request = build_request(agent, metadata, kind=kind, minutes=minutes, hours=hours,
                            now_text=now_text, now=now, sticker_store=sticker_store,
                            reminders=reminders)
    relay = make_relay_llm(context.character_config.agent_config)
    from ..usage_today import get_usage_meter
    meter = get_usage_meter()
    def record(usage):
        # The existing relay account meter supplies today's CNY total (including
        # retries). This row retains token/call metadata without adding it twice.
        try:
            sticker_store.log("proactive_model_usage", {
                "kind": kind, "tokens": usage["tokens"], "estimated_cny": usage["estimated_cny"]})
        except OSError:
            logger.warning("主动用量日志暂不可写，费用仍随结果返回")
        meter.note_turn("qq")
        meter.record_extra_usage({"provider": "relay", "purpose": "qq_proactive",
                                  "model": str(getattr(relay, "model", "relay")),
                                  "calls": usage["calls"], "input_tokens": usage["input_tokens"],
                                  "output_tokens": usage["output_tokens"],
                                  "estimated_rmb": usage["estimated_cny"]})
        meter.request_refresh()
    try:
        # ``record`` writes the answer and its question check to today's usage,
        # so the clients must not write them a second time.
        with usage_function(None):
            return await run_request(request, relay, getattr(agent, "_question_judge_llm", None),
                                     record_usage=record)
    finally:
        close = getattr(getattr(relay, "client", None), "close", None)
        if callable(close):
            with suppress(Exception):
                result = close()
                if hasattr(result, "__await__"):
                    await result
