"""Canonical MCP server names and compatibility with saved configurations."""

from loguru import logger

SEARCH_SERVER_NAME = "deepseek-search"
SEARCH_SERVER_ALIASES = ("ddg-search",)


def canonical_server_name(name: str) -> str:
    return SEARCH_SERVER_NAME if name in SEARCH_SERVER_ALIASES else name


def normalize_server_names(names):
    normalized = []
    for name in names or ():
        canonical = canonical_server_name(name)
        if canonical != name:
            logger.info("MCP 旧名已换成新名：{} -> {}", name, canonical)
        if canonical not in normalized:
            normalized.append(canonical)
    return normalized


def search_enabled(names) -> bool:
    return any(
        canonical_server_name(name) == SEARCH_SERVER_NAME for name in names or ()
    )


def set_search_enabled(names, enabled):
    names = list(names or ())
    if not enabled:
        return [
            name for name in names if canonical_server_name(name) != SEARCH_SERVER_NAME
        ]
    result = [canonical_server_name(name) for name in names]
    return result if SEARCH_SERVER_NAME in result else [*result, SEARCH_SERVER_NAME]
