"""Catalog-only OneBot sticker delivery and one-shot offline test requests."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Mapping
import hashlib
from pathlib import Path

from .companion_store import CompanionStore


async def send_sticker(
    bot,
    allowed_sender_id: str,
    store: CompanionStore,
    name: str,
    *,
    require_enabled: bool = True,
    file_uri: bool = False,
) -> bool:
    """Send original image bytes; never accept a backend-provided file path."""
    sender = str(allowed_sender_id or "").strip()
    if not sender:
        return False
    row = store.find(name, require_enabled=require_enabled)
    if row is None:
        return False
    if bot is None:
        raise ConnectionError("onebot_unavailable")
    path = Path(row["path"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("sticker_hash_mismatch")
    source = path.as_uri() if file_uri else "base64://" + base64.b64encode(data).decode("ascii")
    result = await bot.call_action(
        "send_private_msg",
        user_id=sender,
        message=[{"type": "image", "data": {"file": source, "sub_type": 1}}],
    )
    if isinstance(result, Mapping) and (
        result.get("status", "ok") != "ok" or result.get("retcode", 0) != 0
    ):
        raise RuntimeError("sticker_send_failed")
    store.mark_sent(name)
    return True


async def poll_sticker_test(bot, allowed_sender_id: str, store: CompanionStore) -> bool:
    """Consume before sending, including failures; this helper never retries."""
    try:
        name = store.take_test_request()
        if not name:
            return False
        sent = await send_sticker(
            bot, allowed_sender_id, store, name, require_enabled=False
        )
        if sent:
            store.log("sticker_test_sent", {"sticker": name})
        return sent
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # Exception messages can contain QQ identifiers or request contents.
        store.log("sticker_test_error", {"error_type": type(exc).__name__})
        return False
