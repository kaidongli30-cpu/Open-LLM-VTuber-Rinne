"""Cancelable local Ollama transport and exact offline recording/replay."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

MODEL = "qwen3.5:4b-q4_K_M"
API_URL = "http://127.0.0.1:11434/api/chat"
MATCH_KEYS = ("model", "system", "prompt", "format", "options", "think", "image_sha256")


def fingerprint(meta):
    canonical = {key: meta.get(key) for key in MATCH_KEYS}
    return hashlib.sha256(
        json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def request_meta(system, prompt, paths, schema, options, *, model=MODEL, phase=""):
    paths = [Path(p) for p in paths]
    return {
        "model": model,
        "system": system,
        "prompt": prompt,
        "image_paths": [str(p) for p in paths],
        "image_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
        "think": False,
        "format": schema,
        "options": options,
        "phase": phase,
    }


def payload(meta):
    images = []
    assert len(meta["image_paths"]) == len(meta["image_sha256"])
    for path, wanted in zip(meta["image_paths"], meta["image_sha256"]):
        data = Path(path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == wanted
        images.append(base64.b64encode(data).decode("ascii"))
    user = {"role": "user", "content": meta["prompt"]}
    if images:
        user["images"] = images
    value = {
        "model": meta["model"],
        "messages": [{"role": "system", "content": meta["system"]}, user],
        "stream": False,
        "think": meta.get("think", False),
        "keep_alive": "60s",
        "options": meta["options"],
    }
    if meta.get("format") is not None:
        value["format"] = meta["format"]
    return value


class Transport(Protocol):
    async def request(self, meta: dict) -> dict: ...


class OllamaTransport:
    def __init__(self, api_url=API_URL):
        url = urlparse(api_url)
        if url.scheme != "http" or url.hostname not in {
            "127.0.0.1",
            "localhost",
            "::1",
        }:
            raise ValueError("media naming requires a local Ollama HTTP endpoint")
        self.api_url = api_url

    async def request(self, meta):
        import httpx

        # Per-request client: cancellation closes response and connection in the
        # async context exits, including cancellation during response generation.
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=300) as client:
                async with client.stream(
                    "POST", self.api_url, json=payload(meta)
                ) as response:
                    response.raise_for_status()
                    result = json.loads(await response.aread())
            return {
                "ok": True,
                "content": result["message"].get("content", ""),
                "done_reason": result.get("done_reason"),
                "prompt_eval_count": result.get("prompt_eval_count"),
                "eval_count": result.get("eval_count"),
            }
        except Exception as exc:
            return {"ok": False, "error_type": type(exc).__name__}


class ReplayMismatch(AssertionError):
    """An exact recorded request was not available (never falls back to HTTP)."""


class ReplayTransport:
    def __init__(self, directories):
        self.records = []
        self.used = set()
        self.requests = []
        for directory in directories:
            for path in sorted(Path(directory).glob("input-*.json")):
                meta = json.loads(path.read_text(encoding="utf-8"))
                suffix = path.name[len("input-") :]
                raw = path.with_name("raw-response-" + suffix)
                response = (
                    raw if raw.is_file() else path.with_name("response-" + suffix)
                )
                self.records.append((fingerprint(meta), path, response, meta))

    async def request(self, meta):
        self.requests.append(copy.deepcopy(meta))
        key = fingerprint(meta)
        for index, (wanted, _, response, _) in enumerate(self.records):
            if index not in self.used and wanted == key:
                self.used.add(index)
                value = json.loads(response.read_text(encoding="utf-8"))
                if "ok" in value:
                    return value
                # Also support a recorded native Ollama response.
                if "message" in value:
                    return {
                        "ok": True,
                        "content": value["message"]["content"],
                        "done_reason": value.get("done_reason"),
                    }
                raise ReplayMismatch("recorded response has no raw model content")
        candidates = [
            record
            for record in self.records
            if record[3].get("phase") == meta.get("phase")
        ]
        different = sorted(
            {
                field
                for record in candidates
                for field in MATCH_KEYS
                if record[3].get(field) != meta.get(field)
            }
        )
        raise ReplayMismatch(
            f"request {meta.get('phase')}: no exact match; differing fields={different}; fingerprint={key}"
        )

    def assert_consumed(self):
        if len(self.used) != len(self.records):
            raise ReplayMismatch(
                f"consumed {len(self.used)}/{len(self.records)} recorded requests"
            )


class RecordingTransport:
    """Record locally into an explicit scratch directory; wrap any transport."""

    def __init__(self, inner, directory):
        self.inner, self.directory, self.count = inner, Path(directory), 0
        self.directory.mkdir(parents=True, exist_ok=True)

    async def request(self, meta):
        self.count += 1
        suffix = f"{self.count:03d}-{meta.get('phase', 'request')}.json"
        (self.directory / ("input-" + suffix)).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        result = await self.inner.request(meta)
        (self.directory / ("raw-response-" + suffix)).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result
