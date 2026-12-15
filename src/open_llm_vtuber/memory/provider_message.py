"""Read what a model service said when it refused a request, without keeping secrets.

The words are kept so a failure can be explained, so everything here is built
to drop anything that looks like a key before the text goes anywhere.
"""

from __future__ import annotations

import json
import re

MAX_BODY_BYTES = 4096
MAX_MESSAGE_CHARS = 300
HIDDEN = "[已隐去]"

_SECRET_PATTERNS = (
    # "Bearer abc..." as copied from an Authorization header.
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{4,}"), f"Bearer {HIDDEN}"),
    # Keys that carry a vendor prefix, such as sk-... .
    (re.compile(r"(?i)\b(?:sk|pk|rk|ak)-[A-Za-z0-9][A-Za-z0-9._-]{5,}"), HIDDEN),
    # "api_key=...", "key: ...", "API key provided: ..." and the like.
    (
        re.compile(
            r"(?i)\b(api[_ -]?key|apikey|access[_ -]?token|authorization|secret"
            r"|token|password|key)\b(\s*(?:is|was|provided)?\s*[:=]\s*)"
            r"[\"']?[^\s\"',;)]+"
        ),
        rf"\1\2{HIDDEN}",
    ),
    # Anything long and opaque is not worth the risk.
    (re.compile(r"\b[A-Za-z0-9_]{32,}\b"), HIDDEN),
    # user:password@ inside an address.
    (re.compile(r"(?<=//)[^/\s@]+@"), ""),
)


def scrub_provider_text(text, limit: int = MAX_MESSAGE_CHARS) -> str:
    """One short line with key-like pieces removed."""

    text = re.sub(r"[\x00-\x1f\x7f]", " ", str(text or ""))
    text = " ".join(text.split())
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text


def _text_from_html(text: str) -> str:
    return " ".join(re.sub(r"<[^>]*>", " ", text).split())


def provider_error_message(body: bytes | str | None) -> str:
    """The service's own sentence about the error, from at most 4 KB of its reply."""

    if not body:
        return ""
    if isinstance(body, bytes):
        text = body[:MAX_BODY_BYTES].decode("utf-8", errors="replace")
    else:
        text = str(body)[:MAX_BODY_BYTES]
    message = ""
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            message = error.get("message") or error.get("msg") or ""
        elif isinstance(error, str):
            message = error
        if not isinstance(message, str) or not message:
            message = data.get("message") or data.get("msg") or ""
    elif isinstance(data, str):
        message = data
    if not isinstance(message, str) or not message:
        message = ""
        # A reply cut off at 4 KB is no longer valid JSON; still take its message.
        found = re.search(r'"message"\s*:\s*"((?:[^"\\]|\\.)*)', text)
        if found:
            try:
                message = json.loads('"' + found[1] + '"')
            except ValueError:
                message = found[1]
    if not message:
        plain = _text_from_html(text) if "<" in text else text
        message = next(
            (line.strip() for line in plain.splitlines() if line.strip()), ""
        )
    return scrub_provider_text(message)


# What a refusal is about, from the service's own sentence.
_MODEL_NAME = re.compile(
    r"supported (?:api )?model|model[^.]{0,60}?(?:does not exist|doesn't exist|not exist"
    r"|not found|is not supported|not supported|unsupported|invalid|unknown"
    r"|not available)|(?:invalid|unknown|unsupported|unrecognized|nonexistent) model"
    r"|model_not_found|no such model|模型.{0,8}(?:不存在|不支持|无效|未找到|找不到)"
    r"|(?:不存在|不支持|无效|未找到|找不到).{0,8}模型",
    re.IGNORECASE,
)
_CONTENT_REJECTED = re.compile(
    r"content exists risk|exists risk|content[_ ]?filter|content (?:management )?policy"
    r"|moderation|sensitive|违规|敏感|审核|内容安全|内容.{0,4}风险",
    re.IGNORECASE,
)
_TOO_LONG = re.compile(
    r"maximum context length|context[_ ]length|context window|too long|too many tokens"
    r"|token limit|exceeds? the (?:model's )?(?:limit|maximum)|超出.{0,8}长度|上下文.{0,6}(?:超|长)",
    re.IGNORECASE,
)


def refusal_kind(status, message: str) -> str:
    """Which kind of refusal a 4xx answer is: model_name, content, too_long or request."""

    message = message or ""
    if _MODEL_NAME.search(message):
        return "model_name"
    if _CONTENT_REJECTED.search(message):
        return "content"
    if _TOO_LONG.search(message):
        return "too_long"
    return "request"
