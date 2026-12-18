"""Interruptible local worker. Read-only callers use name_candidate only."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx
from loguru import logger

from ..file_library import get_library_root
from ..data_paths import config_path
from ..reply_language import normalize_reply_language, reply_language_from_conf
from .catalog import Catalog, file_id, machine_name, stamp
from .config import MediaNamingConfig
from .ledger import (
    WorkerLock,
    append_record,
    read_ledger,
    read_day_activity,
    append_day_activity,
)
from .pet_visibility import desktop_visible


def mark_conversation(root=None):
    marker = get_library_root(root) / ".naming" / "last_conversation"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


def translation_settings(config=None):
    defaults = {
        "api_url": "http://127.0.0.1:11434/api/chat",
        "model": "qwen3.5:4b-q4_K_M",
        "num_ctx": 2048,
        "keep_alive": "10m",
    }
    try:
        if config is None:
            from ..config_manager.utils import read_yaml, validate_config

            config = validate_config(read_yaml(str(config_path())))
        local = config.character_config.tts_preprocessor_config.translator_config.ollama_local
        if local is not None:
            for key in defaults:
                defaults[key] = getattr(local, key, defaults[key])
    except Exception:
        pass
    return defaults


LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


async def local_model_ready(api_url, model):
    """True only when the local Ollama answers /api/show for this model.

    /api/show only reads model information: it never loads the model into
    memory and never asks it to generate anything. Any failure (cannot connect,
    timeout, not HTTP 200, odd address) means "not ready"; this never raises.
    """
    try:
        parts = urlparse(api_url)
        host = parts.hostname
        # This private worker never contacts remote services, even with a bad setting.
        if parts.scheme not in {"http", "https"} or host not in LOCAL_HOSTS:
            return False
        netloc = f"[{host}]" if ":" in host else host
        if parts.port:
            netloc += f":{parts.port}"
        async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
            response = await client.post(
                f"{parts.scheme}://{netloc}/api/show", json={"model": model}
            )
        return response.status_code == 200
    except Exception:
        return False


class ActivityGate:
    def __init__(
        self, root, quiet_seconds=600, *, visible=desktop_visible, clock=time.time
    ):
        self.root = Path(root)
        self.quiet_seconds = quiet_seconds
        self.visible = visible
        self.clock = clock

    def allowed(self):
        try:
            if self.visible():
                return False
            try:
                last = (self.root / ".naming" / "last_conversation").stat().st_mtime
            except FileNotFoundError:
                return True
            return self.clock() - last >= self.quiet_seconds
        except OSError:
            return False


class ModelUnavailable(Exception):
    """The local model disappeared; do not record an attempt."""


class Paused(Exception):
    """Activity interrupted the attempt; this must never count as failure."""


def destination(candidate, name, *, occupied=()):
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).rstrip(". ")
    if not clean:
        raise ValueError("empty_name")
    stem = datetime.fromtimestamp(candidate.sent_at).strftime("%Y-%m-%d") + " " + clean
    suffix = candidate.path.suffix
    result = candidate.path.with_name(stem + suffix)
    number = 1
    while result.exists() or result in occupied:
        result = candidate.path.with_name(f"{stem} ({number}){suffix}")
        number += 1
    return result


def ledger_record(
    candidate,
    status,
    new_path=None,
    *,
    error=None,
    model="qwen3.5:4b-q4_K_M",
    version="v56",
    extra=None,
):
    new_path = candidate.path if new_path is None else new_path
    new_rel = str(Path(candidate.relative_path).with_name(new_path.name)).replace(
        "\\", "/"
    )
    result = {
        "time": datetime.now().astimezone().isoformat(),
        "file_id": candidate.file_id,
        "kind": candidate.kind,
        "old_relative_path": candidate.relative_path,
        "old_name": candidate.path.name,
        "new_relative_path": new_rel,
        "new_name": new_path.name,
        "sent_at": datetime.fromtimestamp(candidate.sent_at).astimezone().isoformat(),
        "history": str(candidate.history) if candidate.history else None,
        "index": candidate.index,
        "has_chat": candidate.has_chat,
        "model": model,
        "version": version,
        "status": status,
    }
    if extra is not None:
        result.update(extra)
    if error:
        result["error_type"] = error
    return result


class NamingWorker:
    def __init__(
        self,
        root,
        history_roots,
        config=None,
        *,
        gate=None,
        engine=None,
        translator=None,
        work_root=None,
        ready=None,
        day_call=None,
        language=None,
    ):
        self.root = Path(root).resolve()
        self.config = config or MediaNamingConfig()
        self.history_roots = [Path(p) for p in history_roots]
        self.catalog = Catalog(self.root, self.history_roots)
        self.day_call = day_call or self._day_call
        self.language = (
            normalize_reply_language(language) if language is not None else None
        )
        self.gate = gate or ActivityGate(
            self.root, self.config.conversation_quiet_seconds
        )
        self.engine = engine
        self.translator = translator or translation_settings()
        self.work_root = (
            Path(work_root) if work_root else self.root / ".naming" / "work"
        )
        self.last_request = 0.0
        # An async callable returning True/False; tests pass a fake one.
        self.ready = ready or self._local_model_ready
        self._model_up = True

    async def _local_model_ready(self):
        return await local_model_ready(self.config.api_url, self.config.model)

    async def model_available(self):
        """Ask whether the local model can be used; log only when that changes."""
        try:
            up = bool(await self.ready())
        except Exception:
            up = False
        if up != self._model_up:
            self._model_up = up
            if up:
                logger.info("[相册起名] 本机模型恢复")
            else:
                logger.warning("[相册起名] 本机模型连不上，先不起名")
        return up

    async def warm_translation(self):
        if time.monotonic() - self.last_request > 120:
            return
        from urllib.parse import urlparse

        settings = self.translator
        # This private worker never contacts remote services, even with a bad setting.
        if urlparse(settings["api_url"]).hostname not in {
            "127.0.0.1",
            "localhost",
            "::1",
        }:
            return
        try:
            async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
                await client.post(
                    settings["api_url"],
                    json={
                        "model": settings["model"],
                        "messages": [],
                        "stream": False,
                        "keep_alive": settings["keep_alive"],
                        "options": {"num_ctx": settings["num_ctx"], "num_predict": 0},
                    },
                )
        except Exception as exc:
            logger.warning("[相册起名] 翻译预热失败：{}", type(exc).__name__)

    async def _name(self, candidate, work):
        if self.engine is not None:
            return await self.engine(candidate, work)
        from .engine import name_media

        def requested():
            self.last_request = time.monotonic()

        return await name_media(
            candidate,
            work_dir=work,
            model=self.config.model,
            api_url=self.config.api_url,
            on_request=requested,
            version=self.config.version,
            language=self.language or reply_language_from_conf(),
        )

    async def name_candidate(self, candidate):
        """Identical model path for dry-run; no lock, marker or ledger write."""
        if not self.gate.allowed():
            raise Paused()
        self.work_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="item-", dir=self.work_root
        ) as directory:
            return await self._monitored(self._name(candidate, Path(directory)))

    async def _monitored(self, operation):
        task = asyncio.create_task(operation)
        try:
            if not self.gate.allowed():
                raise Paused()
            while not task.done():
                await asyncio.wait({task}, timeout=0.5)
                if not self.gate.allowed():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    await self.warm_translation()
                    raise Paused()
            if not self.gate.allowed():
                await self.warm_translation()
                raise Paused()
            return await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def _day_call(
        self, sid, stage, system, prompt, schema, limit=128, images=None
    ):
        from .transport import OllamaTransport, request_meta

        if not self.gate.allowed():
            raise Paused()
        self.last_request = time.monotonic()
        meta = request_meta(
            system,
            prompt,
            images or [],
            schema,
            {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": limit},
            model=self.config.model,
            phase=stage,
        )
        response = await OllamaTransport(self.config.api_url).request(meta)
        if not response.get("ok"):
            raise RuntimeError(response.get("error_type", "day_request_failed"))
        if response.get("done_reason") == "length":
            raise ValueError("day_response_length")
        return json.loads(response["content"])

    async def get_day_activity(self, candidate, picture, records):
        from .v57_context import prepare_day, name_day

        date = datetime.fromtimestamp(candidate.sent_at).date()
        language = self.language or reply_language_from_conf()
        saved = [
            r
            for r in read_day_activity(self.root)
            if r.get("date") == date.isoformat() and r.get("language", "zh") == language
        ]
        accepted = [r for r in saved if r.get("check") == "ok" and r.get("activity")]
        if accepted:
            return accepted[-1]
        photos, pictures = [], {}
        for record in records:
            sent = stamp(record.get("sent_at"))
            if (
                record.get("version") == "v57"
                and record.get("status") == "renamed"
                and record.get("picture")
                and sent is not None
                and datetime.fromtimestamp(sent).date() == date
            ):
                path = record["new_relative_path"]
                photos.append({"path": path, "sent_at": sent})
                pictures[path] = record["picture"]
        photos.append({"path": candidate.relative_path, "sent_at": candidate.sent_at})
        pictures[candidate.relative_path] = picture
        data = await asyncio.to_thread(
            prepare_day, date, photos, pictures, self.history_roots, language=language
        )
        digest = hashlib.sha256(data["prompt"].encode("utf-8")).hexdigest()
        if saved and saved[-1].get("prompt_sha256") == digest:
            return saved[-1]
        result = await self._monitored(
            name_day(
                date,
                photos,
                pictures,
                self.history_roots,
                self.day_call,
                prepared=data,
                language=language,
            )
        )
        check = result["check"]
        if (
            check not in {"ok", "empty", "no_chat", "length", "forbidden", "anchor"}
            and not check.startswith("coverage:")
            and not await self.model_available()
        ):
            raise ModelUnavailable()
        if not self.gate.allowed():
            raise Paused()
        result.update(
            time=datetime.now().astimezone().isoformat(),
            date=date.isoformat(),
            prompt_sha256=digest,
            pictures=len(photos),
            model=self.config.model,
            version="v57",
        )
        if language != "zh":
            result["language"] = language
        append_day_activity(self.root, result)
        return result

    def still_current(self, candidate):
        try:
            return (
                candidate.path.is_file()
                and machine_name(candidate.path.name)
                and file_id(candidate.path) == candidate.file_id
            )
        except OSError:
            return False

    async def tick(self):
        if not self.config.enabled or not self.gate.allowed():
            return "idle"
        with WorkerLock(self.root) as acquired:
            if not acquired:
                return "locked"
            records = read_ledger(self.root)
            candidates = await asyncio.to_thread(
                self.catalog.candidates,
                records,
                minimum_age=self.config.minimum_age_seconds,
                max_attempts=self.config.maximum_attempts,
            )
            if not candidates or not self.gate.allowed():
                return "idle"
            candidate = candidates[0]
            # A local model that cannot be reached is not this file's fault:
            # write nothing to the ledger so the file is never given up on.
            if not await self.model_available():
                return "unavailable"
            try:
                result = await self.name_candidate(candidate)
                if result.get("error") or result.get("name") in {
                    None,
                    "",
                    "（没起出来）",
                }:
                    raise RuntimeError("naming_failed")
                extra = None
                name = result["name"]
                if self.config.version == "v57":
                    from .v57_context import compose_reason

                    day = (
                        await self.get_day_activity(candidate, name, records)
                        if candidate.has_chat
                        else {}
                    )
                    picture = name
                    name, activity = compose_reason(
                        picture,
                        day.get("activity", ""),
                        language=day.get("language", "zh"),
                    )
                    extra = dict(
                        picture=picture,
                        activity=activity,
                        day_check=day.get("check", ""),
                    )
                if not self.gate.allowed():
                    return "paused"
                if not self.still_current(candidate):
                    return "skipped"
                target = destination(candidate, name)
                os.rename(candidate.path, target)
            except Paused:
                return "paused"
            except ModelUnavailable:
                return "unavailable"
            except Exception as exc:
                # The model may have gone away while it was working.
                if not await self.model_available():
                    return "unavailable"
                append_record(
                    self.root,
                    ledger_record(
                        candidate,
                        "failed",
                        error=type(exc).__name__,
                        model=self.config.model,
                        version=self.config.version,
                    ),
                )
                attempts = (
                    sum(
                        r.get("file_id") == candidate.file_id
                        and r.get("status") == "failed"
                        for r in records
                    )
                    + 1
                )
                if attempts >= self.config.maximum_attempts:
                    append_record(
                        self.root,
                        ledger_record(
                            candidate,
                            "gave_up",
                            error=type(exc).__name__,
                            model=self.config.model,
                            version=self.config.version,
                        ),
                    )
                return "failed"
            try:
                append_record(
                    self.root,
                    ledger_record(
                        candidate,
                        "renamed",
                        target,
                        model=self.config.model,
                        version=self.config.version,
                        extra=extra,
                    ),
                )
            except Exception:
                # Keep old references valid if the ledger cannot be persisted.
                if not candidate.path.exists() and file_id(target) == candidate.file_id:
                    os.rename(target, candidate.path)
                raise
            return "renamed"

    async def run(self):
        while True:
            try:
                await self.tick()
            except Exception as exc:
                logger.warning("[相册起名] 本轮跳过：{}", type(exc).__name__)
            await asyncio.sleep(self.config.poll_seconds)
