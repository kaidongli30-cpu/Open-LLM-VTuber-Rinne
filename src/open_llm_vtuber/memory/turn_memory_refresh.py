"""Refresh published memory once at a turn boundary, without reloading chat."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

from .layer2_context import Layer2ContextResult
from .recent_memory_context import load_recent_memory_context


async def refresh_recent_memory_for_turn(context, history_root, *, reference_time=None):
    """Read only diary context; never replace the agent's conversation history."""
    agent = context.agent_engine
    settings = context.character_config.agent_config.agent_settings.basic_memory_agent.long_term_memory_retrieval
    base_url = str(getattr(getattr(agent, "_llm", None), "base_url", ""))
    if "localhost:11434" in base_url or "127.0.0.1:11434" in base_url:
        return
    if not settings.enabled:
        return
    # Exceptions preserve the already-loaded context. No generation or provider
    # calls take place here, and background completion never mutates an agent.
    result = await asyncio.to_thread(
        load_recent_memory_context,
        history_root,
        days=getattr(settings, "recent_memory_days", 3),
        reference_time=reference_time,
        recent_diary_compaction_enabled=getattr(
            settings, "recent_diary_compaction_enabled", True
        ),
    )
    previous = getattr(agent, "_recent_memory_context", "")
    setter = getattr(agent, "set_recent_memory_context", None)
    if callable(setter) and result.context != previous:
        setter(result.context)
    context.recent_memory_context = result.context
    context.recent_memory_diagnostics = {
        **getattr(context, "recent_memory_diagnostics", {}),
        "memory_day": result.memory_day.isoformat(),
        "window_start": result.window_start.isoformat(),
        "window_end": result.window_end.isoformat(),
        "diary_files": [entry.source_file for entry in result.diary_entries],
        "compacted_diary_files": list(result.compacted_diary_files),
        "full_diary_files": list(result.full_diary_files),
        "missing_diary_dates": list(result.missing_diary_dates),
        "character_count": result.character_count,
        "warnings": list(result.warnings),
    }


async def load_layer2_for_turn(context, history_root, *, loader):
    """Use a newly valid background, otherwise preserve the last valid one."""
    root = str(Path(history_root).resolve())
    cache = getattr(context, "_last_valid_layer2", None)
    try:
        result = await asyncio.to_thread(loader, history_root)
    except (OSError, UnicodeError, ValueError):
        result = Layer2ContextResult("", {"status": "invalid"})
    if result.context:
        context._last_valid_layer2 = (root, result)
        return result
    if cache is not None and cache[0] == root:
        previous = cache[1]
        return replace(
            previous,
            diagnostics={
                **previous.diagnostics,
                "context_source": "last_valid_turn",
                "refresh_status": result.diagnostics.get("status", "invalid"),
            },
        )
    return result
