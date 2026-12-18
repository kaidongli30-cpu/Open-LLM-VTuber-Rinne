"""Async single-item v56 naming. No album writes and no ledger policy here.

Worker-compatible API::

    await name_media(path, kind, context, work_dir, on_request=callback)

context is None for no dialogue; otherwise it contains history (Path or raw
message list), index, file_id and the original attachment name. A context.txt
string alone cannot replace the original v56 chronological sources.
"""

from __future__ import annotations

import inspect
import json
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path

from ..reply_language import normalize_reply_language
from .prepare import PreparedInput, prepare_media
from .transport import API_URL, MODEL, OllamaTransport, request_meta
from .v56_context import name_context
from .v56_perception import perceive


class V56Engine:
    def __init__(
        self,
        *,
        model=MODEL,
        api_url=API_URL,
        transport=None,
        on_request=None,
        model_root=None,
        version="v56",
        language="zh",
    ):
        if version not in {"v56", "v57"}:
            raise ValueError("unsupported naming version")
        self.version = version
        self.language = normalize_reply_language(language)
        self.model = model
        self.transport = (
            transport if transport is not None else OllamaTransport(api_url)
        )
        self.on_request, self.model_root = on_request, model_root

    async def name_media(
        self,
        item,
        *,
        history=None,
        index=None,
        context=None,
        prepared=None,
        work_dir=None,
        on_request=None,
    ):
        start = time.monotonic()
        if isinstance(item, Mapping):
            x = dict(item)
        else:
            x = {
                key: getattr(item, key)
                for key in (
                    "path",
                    "file_id",
                    "kind",
                    "relative_path",
                    "history",
                    "index",
                    "has_chat",
                )
                if hasattr(item, key)
            }
        x.setdefault("id", x.get("file_id", "media"))
        path = Path(x.get("path", x.get("current", "")))
        x.setdefault("name", path.name)
        if context is not None:
            if not isinstance(context, Mapping):
                raise TypeError(
                    "v56 context requires original history/index, not context.txt alone"
                )
            history = context.get("history", history)
            index = context.get("index", index)
            for key in ("file_id", "name"):
                if key in context:
                    x[key] = context[key]
        if history is None:
            history = x.get("history")
        if index is None:
            index = x.get("index")
        if x.get("has_chat") is False or x.get("history_available") is False:
            history = None
        if isinstance(history, (str, Path)):
            history = json.loads(Path(history).read_text(encoding="utf-8-sig"))
        if history is not None:
            if index is None:
                raise ValueError("history requires a message index")
            x["index"] = index
            attachments = history[index].get("attachments", [])
            target = next(
                (a for a in attachments if a.get("file_id") == x.get("file_id")), None
            )
            if target is None and len(attachments) == 1:
                target = attachments[0]
                x.setdefault("file_id", target.get("file_id"))
            if target:
                x["name"] = target.get("name", x["name"])
        callback = on_request or self.on_request
        artifacts = {}
        requests = []

        async def call(phase, system, prompt, paths, schema, options):
            meta = request_meta(
                system, prompt, paths, schema, options, model=self.model, phase=phase
            )
            requests.append(meta)
            if callback is not None:
                value = callback()
                if inspect.isawaitable(value):
                    await value
            response = await self.transport.request(meta)
            assert response["ok"] and response["done_reason"] != "length"
            return json.loads(response["content"])

        async def visual_call(sid, phase, system, prompt, paths, schema):
            value = await call(
                phase,
                system,
                prompt,
                paths,
                schema,
                {
                    "temperature": 0,
                    "presence_penalty": 1.5,
                    "seed": 42,
                    "num_ctx": 8192,
                    "num_predict": 256,
                },
            )
            return value, 0

        async def context_call(
            sid, stage, system, prompt, schema, limit=128, images=None
        ):
            return await call(
                stage,
                system,
                prompt,
                images or [],
                schema,
                {
                    "temperature": 0.2,
                    "presence_penalty": 0,
                    "repeat_penalty": 1.0,
                    "seed": 42,
                    "num_ctx": 8192,
                    "num_predict": limit,
                },
            )

        async def execute(inputs):
            if isinstance(inputs, Mapping):
                inputs = PreparedInput(**inputs)
            if x["kind"] == "image" and inputs.image is None:
                raise ValueError("prepared image missing")
            if x["kind"] == "video" and inputs.contact_image is None:
                raise ValueError("prepared video contact image missing")
            perception = await perceive(
                x, history, inputs, artifacts, visual_call, language=self.language
            )
            row = perception
            if history is not None and perception["error"] is None:
                context_namer = name_context
                if self.version == "v57":
                    from .v57_context import name_context as context_namer
                row = await context_namer(
                    x,
                    history,
                    perception,
                    artifacts,
                    context_call,
                    language=self.language,
                )
            if self.version == "v57":
                from .v57_context import compose_reason

                row["name"], _ = compose_reason(row["name"], "")
            return dict(
                row,
                perception_error=perception["error"],
                context_available=history is not None,
                seconds=round(time.monotonic() - start, 3),
                duration=inputs.duration,
                model=self.model,
                version=self.version,
                requests=requests,
                artifacts=artifacts,
            )

        if prepared is not None:
            return await execute(prepared)
        if work_dir is None:
            raise ValueError("unprepared media requires an explicit scratch work_dir")
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        # TemporaryDirectory closes only after child cancellation has completed.
        with tempfile.TemporaryDirectory(prefix="v56-", dir=work_dir) as directory:
            try:
                inputs = await prepare_media(
                    path, x["kind"], Path(directory), model_root=self.model_root
                )
                return await execute(inputs)
            except Exception as exc:
                return {
                    "name": "（没起出来）",
                    "error": type(exc).__name__,
                    "perception_error": type(exc).__name__,
                    "seconds": round(time.monotonic() - start, 3),
                    "context_available": history is not None,
                    "model": self.model,
                    "version": self.version,
                    "requests": requests,
                    "artifacts": artifacts,
                }


async def name_media(
    path,
    kind=None,
    context=None,
    work_dir=None,
    *,
    model=MODEL,
    api_url=API_URL,
    transport=None,
    prepared=None,
    contact_image=None,
    transcript=None,
    history=None,
    index=None,
    on_request=None,
    model_root=None,
    version="v56",
    language="zh",
):
    if isinstance(path, (str, Path)):
        item = {"path": Path(path), "kind": kind}
    else:
        item = path
    if prepared is None and contact_image is not None:
        prepared = PreparedInput(
            contact_image=Path(contact_image),
            transcript=transcript if transcript is not None else "（没有声音）",
        )
    return await V56Engine(
        model=model,
        api_url=api_url,
        transport=transport,
        on_request=on_request,
        model_root=model_root,
        version=version,
        language=language,
    ).name_media(
        item,
        context=context,
        history=history,
        index=index,
        prepared=prepared,
        work_dir=work_dir,
    )
