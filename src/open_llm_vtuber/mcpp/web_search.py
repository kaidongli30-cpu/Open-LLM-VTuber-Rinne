"""Official DeepSeek search, without conversation or credential logging."""

from dataclasses import dataclass, field
from datetime import datetime
from time import perf_counter
from urllib.parse import urlsplit

from loguru import logger
import requests

from ..memory.memory_llm_fallback import is_usable_api_key
from .tool_locale import mcp_text


@dataclass(frozen=True)
class DeepSeekSearchSettings:
    api_key: str = field(repr=False)
    base_url: str = "https://api.deepseek.com/v1"
    proxy_url: str | None = None


class DeepSeekSearchError(RuntimeError):
    def __init__(self, reason: str, status_code: int | None = None):
        super().__init__(reason)
        self.reason = reason
        self.status_code = status_code


def deepseek_search_endpoint(base_url: str) -> str | None:
    try:
        if urlsplit(base_url).hostname == "api.deepseek.com":
            return "https://api.deepseek.com/v1/tools/search"
    except ValueError:
        pass
    return None


def deepseek_search_settings(character_config) -> DeepSeekSearchSettings | None:
    agent = getattr(character_config, "agent_config", None)
    configs = getattr(agent, "llm_configs", None)
    config = getattr(configs, "deepseek_llm", None)
    key = str(getattr(config, "llm_api_key", "") or "").strip()
    if not is_usable_api_key(key):
        return None
    return DeepSeekSearchSettings(
        key,
        str(getattr(config, "base_url", "") or ""),
        getattr(config, "proxy_url", None),
    )


def search_result_count(value) -> int:
    try:
        count = int(value)
    except (ValueError, TypeError, OverflowError):
        return 5
    return min(count, 10) if count > 0 else 5


def _status_reason(status: int) -> str:
    return {401: "密钥无效", 402: "余额不足", 429: "请求太频繁"}.get(
        status, "服务暂时出错" if status >= 500 else "请求被拒绝"
    )


def run_deepseek_search(settings: DeepSeekSearchSettings, query: str, count: int):
    """Return result records; failures contain only a fixed, safe reason."""
    started = perf_counter()
    status, items = "服务暂时出错", []
    try:
        endpoint = deepseek_search_endpoint(settings.base_url)
        if endpoint is None:
            raise DeepSeekSearchError("请求被拒绝")
        count = search_result_count(count)
        kwargs = {}
        if settings.proxy_url:
            kwargs["proxies"] = {
                "http": settings.proxy_url,
                "https": settings.proxy_url,
            }
        response = requests.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {settings.api_key}",
                "Content-Type": "application/json",
            },
            json={"query": query[:128], "count": count, "need_content": False},
            timeout=(5, 15),
            **kwargs,
        )
        if response.status_code >= 400:
            raise DeepSeekSearchError(
                _status_reason(response.status_code), response.status_code
            )
        data = response.json()
        if not isinstance(data, dict) or "error" in data:
            raise DeepSeekSearchError("服务暂时出错")
        results = data.get("results")
        if not isinstance(results, list) or any(
            not isinstance(item, dict) for item in results
        ):
            raise DeepSeekSearchError("服务暂时出错")
        items = results[:count]
        status = "ok" if items else "empty"
        return items
    except DeepSeekSearchError as exc:
        status = exc.reason
        raise
    except requests.Timeout:
        status = "超时"
        raise DeepSeekSearchError(status) from None
    except requests.ConnectionError:
        status = "连不上"
        raise DeepSeekSearchError(status) from None
    except Exception:
        raise DeepSeekSearchError(status) from None
    finally:
        logger.info(
            "[联网搜索] provider=deepseek status={} result_count={} elapsed_ms={}",
            status,
            len(items),
            round((perf_counter() - started) * 1000),
        )


_REASON_TRANSLATIONS = {
    "密钥无效": ("the API key is invalid", "API キーが無効です"),
    "余额不足": ("insufficient balance", "残高が不足しています"),
    "请求太频繁": ("too many requests", "リクエストが多すぎます"),
    "服务暂时出错": ("the service is temporarily unavailable", "サービスが一時的に利用できません"),
    "请求被拒绝": ("the request was rejected", "リクエストが拒否されました"),
    "超时": ("the request timed out", "リクエストがタイムアウトしました"),
    "连不上": ("could not connect", "接続できませんでした"),
}


def localize_search_reason(reason: str, *, language=None) -> str:
    translation = _REASON_TRANSLATIONS.get(reason)
    return mcp_text(reason, *translation, language=language) if translation else reason


def format_deepseek_results(items: list[dict], *, language=None) -> str:
    no_title = mcp_text("无标题", "Untitled", "タイトルなし", language=language)
    link = mcp_text("链接: ", "Link: ", "リンク：", language=language)
    detail_separator = mcp_text("，", ", ", "、", language=language)
    detail_template = mcp_text("（{}）", " ({})", "（{}）", language=language)
    ellipsis = mcp_text("……", "…", "……", language=language)
    blocks = []
    for index, item in enumerate(items, 1):
        details = []
        if item.get("site_name"):
            details.append(str(item["site_name"]))
        if item.get("date"):
            try:
                details.append(
                    datetime.fromisoformat(item["date"].replace("Z", "+00:00"))
                    .date()
                    .isoformat()
                )
            except (ValueError, TypeError, AttributeError):
                pass
        suffix = detail_template.format(detail_separator.join(details)) if details else ""
        summary = str(item.get("summary") or item.get("snippet") or "")
        if len(summary) > 400:
            summary = summary[:400] + ellipsis
        blocks.append(
            f"{index}. {item.get('title') or no_title}{suffix}\n"
            f"   {summary}\n   {link}{item.get('url') or ''}\n\n"
        )
    return "".join(blocks) or mcp_text(
        "没有找到相关结果。", "No relevant results found.", "関連する結果が見つかりませんでした。",
        language=language,
    )
