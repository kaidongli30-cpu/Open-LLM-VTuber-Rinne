"""Cost the reviewed provider body; persist only hashes, counts and expiry times.

Token-count endpoints do not generate answers. They must only receive a body
which has already passed the normal final gate. Cache reads are predictions,
backed by successful provider usage, never by the local Sonnet verdict cache.
"""

from __future__ import annotations

import asyncio
import base64
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import struct

from .model_profiles import get_openai_profile, get_profile
from .record_storage import process_lock, replace_text
from .state import TURN_OUTPUT_RESERVE_TOKENS


def safe_decisions(values):
    """Allowlist telemetry at every persistence boundary; no arbitrary prose."""
    numeric = {
        "day_limit_usd",
        "spent_usd",
        "other_reserved_usd",
        "remaining_daily_usd",
        "estimated_usd",
        "shortfall_usd",
        "available_credit_usd",
        "credit_shortfall_usd",
        "input_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "uncached_tokens",
        "output_reserve_tokens",
        "image_count",
        "fallback_image_tokens",
    }
    result = []
    if not isinstance(values, list):
        return result
    for row in (values or [])[-4:]:
        if not isinstance(row, dict):
            continue
        item = {
            k: v
            for k, v in row.items()
            if k in numeric
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v >= 0
        }
        for key, choices in {
            "provider": {"anthropic", "openai"},
            "phase": {"preflight", "reserve"},
            "count_source": {"official_count", "local_fallback", "minimum_output"},
            "reason": {
                "official",
                "daily_budget",
                "credit_floor",
                "credit_expired",
                "credit_not_started",
            },
        }.items():
            if row.get(key) in choices:
                item[key] = row[key]
        sha = row.get("request_sha256", "")
        if (
            isinstance(sha, str)
            and len(sha) == 64
            and all(c in "0123456789abcdef" for c in sha)
        ):
            item["request_sha256"] = sha
        result.append(item)
    return result


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def _plain(value):
    result = deepcopy(value)
    # Only protocol fields: tool schemas/arguments may legitimately contain a
    # property named cache_control, and changing it must invalidate the hash.
    result.pop("cache_control", None)
    for block in (
        result.get("system", []) if isinstance(result.get("system"), list) else []
    ):
        block.pop("cache_control", None)
    for message in result.get("messages", []):
        for block in (
            message.get("content", [])
            if isinstance(message.get("content"), list)
            else []
        ):
            block.pop("cache_control", None)
    return result


def _dimensions(data):
    """Read image headers only; no dependencies, decompression or file writes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        return struct.unpack("<HH", data[6:10])
    if data.startswith(b"\xff\xd8"):
        offset = 2
        while offset + 9 < len(data):
            if data[offset] != 255:
                break
            marker = data[offset + 1]
            offset += 2
            if marker in (0xD8, 0xD9):
                continue
            length = int.from_bytes(data[offset : offset + 2], "big")
            if marker in (0xC0, 0xC1, 0xC2, 0xC3):
                height, width = struct.unpack(">HH", data[offset + 3 : offset + 7])
                return width, height
            if length < 2:
                break
            offset += length
    return None


def local_tokens(body, provider):
    images = []

    def compact(value):
        if isinstance(value, dict):
            if value.get("type") in {"image", "input_image"}:
                raw = value.get("source", {}).get("data", "")
                if not raw:
                    raw = value.get("image_url", "").split(",", 1)[-1]
                try:
                    size = _dimensions(base64.b64decode(raw, validate=True))
                except (ValueError, struct.error):
                    size = None
                if (
                    size
                    and min(size) > 0
                    and provider == "anthropic"
                    and body.get("model")
                    in {
                        "claude-opus-4-6",
                        "claude-sonnet-4-6",
                    }
                ):
                    width, height = size
                    scale = min(
                        1, 1568 / max(size), math.sqrt(1150000 / (width * height))
                    )
                    images.append(math.ceil(width * height * scale * scale / 750))
                else:
                    # Unsupported formats/models retain the old conservative
                    # allowance only when the official counter is unavailable.
                    images.append(math.ceil(32768 * 0.9))
                return ""
            return {k: compact(v) for k, v in value.items()}
        if isinstance(value, list):
            return [compact(v) for v in value]
        return value

    text = compact(body)
    # Compatibility fallback, explicitly reported; it is not an exact tokenizer.
    count = math.ceil(len(json.dumps(text, ensure_ascii=False)) * 0.9) + sum(images)
    return count, len(images), sum(images)


def prefixes(body, provider, namespace):
    """All eligible hash boundaries, plus bodies for explicit count breakpoints."""
    identity = {"provider": provider, "namespace": namespace}
    points, explicit = [], []
    if provider == "anthropic":
        head = {
            k: v
            for k, v in body.items()
            if k not in {"messages", "system", "stream", "max_tokens"}
        }
        system, messages = [], []
        chain = digest(dict(identity, head=_plain(head)))
        image_presence = local_tokens(body, provider)[1] > 0
        windows = []
        blocks = body.get("system", [])
        if isinstance(blocks, str):
            blocks = [dict(type="text", text=blocks)]
        for block in blocks:
            system.append(deepcopy(block))
            content = {k: v for k, v in block.items() if k != "cache_control"}
            chain = digest([chain, "system", content])
            if block.get("cache_control"):
                prefix = dict(head, system=deepcopy(system), messages=[])
                explicit.append(
                    (
                        chain,
                        prefix,
                        3600 if block["cache_control"].get("ttl") == "1h" else 300,
                    )
                )
        for message in body.get("messages", []):
            content = message["content"]
            content = (
                [dict(type="text", text=content)]
                if isinstance(content, str)
                else content
            )
            messages.append(dict(role=message["role"], content=[]))
            chain = digest([chain, "role", message["role"]])
            for block in content:
                messages[-1]["content"].append(deepcopy(block))
                normalized = {k: v for k, v in block.items() if k != "cache_control"}
                chain = digest([chain, "block", normalized])
                key = digest([chain, "images", image_presence])
                points.append(key)
                if block.get("cache_control"):
                    prefix = dict(
                        head, system=deepcopy(system), messages=deepcopy(messages)
                    )
                    explicit.append(
                        (
                            key,
                            prefix,
                            3600 if block["cache_control"].get("ttl") == "1h" else 300,
                        )
                    )
                    windows.append(len(points))
            chain = digest([chain, "end_message"])
        # Only the 20 positions before an explicit breakpoint are looked up.
        eligible = set()
        for end in windows:
            eligible.update(points[max(0, end - 20) : end])
        eligible.update(key for key, prefix, _ in explicit if not prefix["messages"])
        return eligible, explicit
    else:
        head = {
            k: v
            for k, v in body.items()
            if k not in {"input", "stream", "max_output_tokens"}
        }
        # Existing transport uses implicit caching. Do not change its request.
        chain = digest(dict(identity, head=head))
        keys = [chain]
        for item in body.get("input", []):
            chain = digest([chain, item])
            keys.append(chain)
        # Count the reusable boundary before the changing current input. The
        # implicit provider may also cache that new tail, but we never assume it.
        previous = dict(head, input=body.get("input", [])[:-1])
        return set(keys), [(keys[-2] if len(keys) > 1 else keys[0], previous, 1800)]


@dataclass
class CostEstimate:
    details: dict
    confirmed_candidates: list = field(default_factory=list)

    @property
    def usd(self):
        return self.details["estimated_usd"]


class RequestBudget:
    def __init__(self, directory):
        self.path = Path(directory) / "request_cost_cache.json"

    def _store(self, operation):
        try:
            return self._locked_store(operation)
        except OSError:
            # An optional prediction cache cannot break the official route.
            return operation(dict(version=1, counts={}, coverage={}))[0]

    def _locked_store(self, operation):
        with process_lock(self.path.with_name(".budget.lock"), timeout=0.2):
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or data.get("version") != 1:
                    data = {}
            except (OSError, ValueError, TypeError):
                data = {}
            data.setdefault("version", 1)
            data.setdefault("counts", {})
            data.setdefault("coverage", {})
            if not isinstance(data["counts"], dict):
                data["counts"] = {}
            if not isinstance(data["coverage"], dict):
                data["coverage"] = {}
            data["counts"] = {
                k: v
                for k, v in data["counts"].items()
                if isinstance(k, str)
                and len(k) == 64
                and isinstance(v, int)
                and not isinstance(v, bool)
                and v > 0
            }
            data["coverage"] = {
                k: v
                for k, v in data["coverage"].items()
                if isinstance(k, str)
                and len(k) == 64
                and isinstance(v, dict)
                and isinstance(v.get("tokens"), int)
                and v["tokens"] > 0
                and isinstance(v.get("expires"), (int, float))
                and math.isfinite(v["expires"])
            }
            result, changed = operation(data)
            if changed:
                for name in ("counts", "coverage"):
                    data[name] = dict(list(data[name].items())[-1000:])
                replace_text(self.path, json.dumps(data, separators=(",", ":")))
            return result

    async def estimate(self, client, payload, *, provider, model, now, timeout=3):
        body = (
            client.budget_payload(payload)
            if hasattr(client, "budget_payload")
            else deepcopy(payload)
        )
        sdk = getattr(client, "sdk", None) or getattr(client, "client", None)
        namespace = digest(str(getattr(sdk, "api_key", "injected-transport")))
        eligible, points = prefixes(body, provider, namespace)
        cached = self._store(lambda data: (deepcopy(data), False))
        stamp = now.timestamp()
        requests = [
            (digest(dict(namespace=namespace, body=body)), body),
            *[(k, p) for k, p, _ in points],
        ]
        counts, fresh = {}, {}
        counter = getattr(client, "count_budget_tokens", None)

        async def count(key, value):
            previous = cached["counts"].get(key)
            if isinstance(previous, int) and previous > 0:
                counts[key] = previous
                return
            if counter is not None and timeout > 0:
                try:
                    number = await counter(value)
                    if (
                        isinstance(number, int)
                        and not isinstance(number, bool)
                        and number > 0
                    ):
                        counts[key] = fresh[key] = number
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass  # Never persist or log a provider's error body.

        work = [asyncio.create_task(count(k, p)) for k, p in dict(requests).items()]
        try:
            await asyncio.wait_for(asyncio.gather(*work), max(0.001, timeout))
        except asyncio.TimeoutError:
            pass
        if fresh:
            self._store(lambda data: (data["counts"].update(fresh), True))
        full_key = requests[0][0]
        fallback_tokens, images, image_tokens = local_tokens(body, provider)
        total = counts.get(full_key, fallback_tokens)
        source = "official_count" if full_key in counts else "local_fallback"
        # A local fallback cannot establish new coverage or presume cache hits.
        read = max(
            (
                min(total, v["tokens"])
                for k, v in cached["coverage"].items()
                if source == "official_count" and k in eligible and stamp < v["expires"]
            ),
            default=0,
        )
        cacheable = (
            (
                total
                if provider == "openai"
                else min(total, counts.get(points[-1][0], total))
            )
            if points
            else 0
        )
        write = max(0, cacheable - read)
        regular = max(0, total - read - write)
        profile = (
            get_openai_profile(model) if provider == "openai" else get_profile(model)
        )
        multipliers = (
            profile.price_multipliers(total) if provider == "openai" else (1, 1)
        )
        output = TURN_OUTPUT_RESERVE_TOKENS
        usd = (
            (
                regular * profile.input_usd
                + write
                * (
                    profile.input_usd * 2
                    if provider != "openai" and points and points[-1][2] == 3600
                    else profile.cache_write_usd
                )
                + read * profile.cache_read_usd
            )
            * multipliers[0]
            + output * profile.output_usd * multipliers[1]
        ) / 1e6
        details = dict(
            estimated_usd=usd,
            input_tokens=total,
            cache_read_tokens=read,
            cache_write_tokens=write,
            uncached_tokens=regular,
            output_reserve_tokens=output,
            image_count=images,
            fallback_image_tokens=image_tokens,
            count_source=source,
            provider=provider,
            model=model,
            request_sha256=digest(body),
        )
        candidates = [(k, counts[k], ttl) for k, _, ttl in points if k in counts]
        return CostEstimate(details, candidates)

    def observe(self, estimate, usage, now):
        if (
            not estimate
            or not usage
            or usage.get("error_category")
            or usage.get("usage_unknown")
        ):
            return
        provider = estimate.details["provider"]
        coverage = (
            usage.get("cache_read_input_tokens", 0)
            + usage.get("cache_creation_input_tokens", 0)
            if provider == "anthropic"
            else usage.get("cached_tokens", 0) + usage.get("cache_write_tokens", 0)
        )
        if not coverage:
            return
        confirmed = {
            key: dict(tokens=tokens, expires=now.timestamp() + ttl)
            for key, tokens, ttl in estimate.confirmed_candidates
            if 0 < tokens <= coverage
        }
        self._store(lambda data: (data["coverage"].update(confirmed), True))
