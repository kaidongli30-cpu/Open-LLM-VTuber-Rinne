"""Native inline image transport. Image bytes are never treated as prose.

This validates the wire representation, not the meaning of an image. Providers
perform their own visual processing; the existing checks still cover all text.
"""

import base64
import binascii
from copy import deepcopy
import hashlib
import json


MAX_IMAGE_BYTES = 5 * 1024 * 1024
IMAGE_RESERVE_CHARS = 32768


def native_image(block):
    """Accept local inline images only, with exact known protocol fields."""
    if not isinstance(block, dict):
        raise ValueError("invalid_image")
    if block.get("type") == "image_url":
        if set(block) != {"type", "image_url"}:
            raise ValueError("invalid_image")
        source = block["image_url"]
        if not isinstance(source, dict) or set(source) - {"url", "detail"}:
            raise ValueError("invalid_image")
        if source.get("detail", "auto") not in {"auto", "low", "high"}:
            raise ValueError("invalid_image")
        url = source.get("url", "")
        if not isinstance(url, str) or not url.startswith("data:image/"):
            raise ValueError("invalid_image")
        header, separator, data = url.partition(",")
        if not separator or not header.endswith(";base64"):
            raise ValueError("invalid_image")
        block = dict(
            type="image", source=dict(type="base64", media_type=header[5:-7], data=data)
        )
    if block.get("type") != "image" or set(block) - {"type", "source", "cache_control"}:
        raise ValueError("invalid_image")
    if "cache_control" in block and block["cache_control"] != {"type": "ephemeral"}:
        raise ValueError("invalid_image")
    source = block.get("source")
    if not isinstance(source, dict) or set(source) != {"type", "media_type", "data"}:
        raise ValueError("invalid_image")
    if source["type"] != "base64" or not isinstance(source["data"], str):
        raise ValueError("invalid_image")
    data = source["data"]
    if not data or len(data) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
        raise ValueError("invalid_image")
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("invalid_image") from None
    signatures = {
        "image/png": raw.startswith(b"\x89PNG\r\n\x1a\n"),
        "image/jpeg": raw.startswith(b"\xff\xd8\xff"),
        "image/gif": raw.startswith((b"GIF87a", b"GIF89a")),
        "image/webp": raw.startswith(b"RIFF") and raw[8:12] == b"WEBP",
    }
    if len(raw) > MAX_IMAGE_BYTES or not signatures.get(source["media_type"], False):
        raise ValueError("invalid_image")
    return deepcopy(block)


def image_identity(block):
    image = native_image(block)
    source = image["source"]
    return source["media_type"], hashlib.sha256(
        base64.b64decode(source["data"])
    ).hexdigest()


def input_image(block):
    source = native_image(block)["source"]
    return dict(
        type="input_image",
        detail="auto",
        image_url=f"data:{source['media_type']};base64,{source['data']}",
    )


def request_chars(payload):
    """Reserve for image tokens rather than charging base64 as text tokens.

    The conservative fixed allowance per image avoids MIME/encoding size causing
    false daily-budget failures. Actual provider usage still settles the ledger.
    """

    def compact(value):
        if isinstance(value, list):
            return [compact(item) for item in value]
        if isinstance(value, dict):
            if value.get("type") in {"image", "image_url"}:
                native_image(value)
                return "x" * IMAGE_RESERVE_CHARS
            return {key: compact(item) for key, item in value.items()}
        return value

    return len(json.dumps(compact(payload), ensure_ascii=False))
