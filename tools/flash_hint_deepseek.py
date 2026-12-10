"""Explicit DeepSeek-only saved-card backfill, with an offline plan by default."""

from __future__ import annotations

import http.client
import json
import re
import urllib.error
import urllib.request
from collections import Counter
from datetime import date
from urllib.parse import urlsplit

from src.open_llm_vtuber.memory.daily_child_event_providers import (
    DailyChildEventGenerationResult,
    DailyChildEventProviderError,
    _NoRedirect,
    _text_from_openai_response,
)
from src.open_llm_vtuber.memory.flash_hint_generation import (
    SYSTEM_PROMPT,
    configure_hint_cache,
    process_hint_day,
    published_cards,
)
from src.open_llm_vtuber.memory.flash_hint_store import (
    HINT_FILE,
    read_day_hints,
    validated_hint,
)
from src.open_llm_vtuber.memory.memory_llm_fallback import (
    DEEPSEEK_HOST,
    _plain_key,
    deepseek_memory_settings,
    deepseek_request_fields,
)

TOKEN_FIELDS = (
    "prompt_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
    "completion_tokens",
)
AUTH_ERRORS = {
    401: "DeepSeek 未接受 API 钥匙（401），已停下。",
    402: "DeepSeek 余额不足（402），已停下。",
}


class BackfillError(Exception):
    """A diagnostic safe to show without printing a provider response."""


class BackfillStop(BackfillError):
    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


def _loopback_proxy(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, str):
        try:
            url = urlsplit(value.strip())
            port = url.port
            if (
                url.scheme in {"http", "https"}
                and url.hostname in {"127.0.0.1", "localhost", "::1"}
                and url.username is None
                and url.password is None
                and url.path in {"", "/"}
                and not (url.query or url.fragment)
                and port != 0
            ):
                host = "[::1]" if url.hostname == "::1" else url.hostname
                return f"{url.scheme}://{host}" + (f":{port}" if port else "")
        except ValueError:
            pass
    raise BackfillError(
        "DeepSeek 代理须是本机的 HTTP 或 HTTPS 地址，且不能带用户名或密码。"
    )


def _destination(config):
    settings = deepseek_memory_settings(config)
    if settings is None:
        raise BackfillError("配置里没有可用的 DeepSeek 钥匙。")
    try:
        url = urlsplit(settings.api_url or "")
        allowed = (
            url.scheme == "https"
            and url.hostname == DEEPSEEK_HOST
            and url.port in (None, 443)
            and url.username is None
            and url.password is None
            and not (url.query or url.fragment)
            and url.path in {"/v1/chat/completions", "/chat/completions"}
        )
    except (TypeError, ValueError):
        allowed = False
    if not allowed:
        raise BackfillError("只接受 api.deepseek.com 的 HTTPS 聊天接口。")
    key = _plain_key(settings.api_key)
    if not key or not key.isascii():
        raise BackfillError("配置里没有可用的 DeepSeek 钥匙。")
    model = settings.model or ""
    if key in model or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", model):
        raise BackfillError("DeepSeek 模型名不合法。")
    return (
        f"https://{DEEPSEEK_HOST}{url.path}",
        model,
        key,
        _loopback_proxy(settings.proxy_url),
    )


def _paths(args):
    history = args.history_root.resolve(strict=True)
    work, output = args.work_root.resolve(), args.output.resolve()
    events = (history / "events" / "child_events").resolve(strict=True)
    live = (
        args.activity_root or args.config.resolve().parent / "chat_history"
    ).resolve()
    paths = (history, events, work, output)
    if any(path.drive.casefold() != "g:" for path in paths):
        raise BackfillError("快照、工作目录和结果文件都须在 G 盘。")
    if any(path.is_relative_to(live) or live.is_relative_to(path) for path in paths):
        raise BackfillError("请选择与正式聊天目录分开的快照和输出位置。")
    if (
        not events.is_relative_to(history)
        or not (events / ".child_event_staging").resolve().is_relative_to(events)
        or any(path.is_relative_to(history) for path in (work, output))
        or any(
            not (work / name).resolve().is_relative_to(work)
            for name in ("locks", "flash_hints/jieba")
        )
        or output == args.config.resolve()
        or output.suffix.casefold() != ".jsonl"
    ):
        raise BackfillError("工作目录和 JSONL 须在快照之外，快照暂存须留在快照内。")
    return events, work, output


def _date_dirs(events, days, all_days):
    if not all_days:
        return [events / day.isoformat() for day in sorted(set(days), reverse=True)]
    published = []
    for path in events.iterdir():
        try:
            if path.is_dir() and path.name == date.fromisoformat(path.name).isoformat():
                published.append(path)
        except ValueError:
            continue
    return sorted(published, reverse=True)


def _plan(events, days, all_days):
    plan = []
    for day in _date_dirs(events, days, all_days):
        if (
            day.resolve().parent != events
            or day.is_symlink()
            or any((day / name).is_symlink() for name in (HINT_FILE, "发布清单.json"))
        ):
            raise BackfillError("快照的日期目录、说法或发布清单含链接。")
        cards = published_cards(day)
        if not cards and not all_days:
            raise BackfillError(f"{day.name} 没有可补的已发布卡。")
        hints = read_day_hints(day)
        missing_hints = missing_summary = 0
        for card in cards:
            entry = validated_hint(hints, card)
            if entry is None:
                missing_hints += 1
            elif entry.summary is None:
                missing_summary += 1
        if missing_hints or missing_summary:
            plan.append((day, missing_hints, missing_summary))
    return plan


class DeepSeekWriter:
    def __init__(self, url, model, key, limit, proxy_url):
        self.url, self.model, self.key, self.limit = url, model, key, limit
        proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else {}
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler(proxies), _NoRedirect()
        )
        self.calls = 0
        self.usage = {}
        self.fatal_reason = None

    def __call__(self, day, card, work, think):
        if self.calls >= self.limit:
            raise BackfillStop("已到请求上限，已保存写好的卡。", 0)
        self.usage = {}
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "下面是唯一可以用来写总括的原卡。\n\n" + card,
                },
            ],
            "temperature": 0.1,
            "max_tokens": 1024,
            "response_format": {"type": "json_object"},
            **deepseek_request_fields(self.model, self.url),
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.key}",
            },
            method="POST",
        )
        self.calls += 1
        try:
            with self.opener.open(request, timeout=120) as stream:
                response = json.load(stream)
        except urllib.error.HTTPError as exc:
            self.fatal_reason = AUTH_ERRORS.get(exc.code)
            exc.close()
            raise DailyChildEventProviderError(
                self.fatal_reason or f"DeepSeek 请求失败（HTTP {exc.code}）。"
            ) from None
        except (OSError, http.client.HTTPException) as exc:
            raise DailyChildEventProviderError(
                f"DeepSeek 连接失败（{type(exc).__name__}）。"
            ) from None
        except ValueError:
            raise DailyChildEventProviderError("DeepSeek 回包不是有效 JSON。") from None
        if not isinstance(response, dict):
            raise DailyChildEventProviderError("DeepSeek 回包格式不正确。")
        usage = response.get("usage")
        if isinstance(usage, dict):
            self.usage = {
                field: count
                for field in TOKEN_FIELDS
                if type(count := usage.get(field)) is int and count >= 0
            }
        try:
            text = _text_from_openai_response(response)
            text = json.dumps(json.loads(text), ensure_ascii=False)
        except (DailyChildEventProviderError, AttributeError, ValueError):
            raise DailyChildEventProviderError(
                "DeepSeek 没有给出有效的说法。"
            ) from None
        if self.key in text:
            raise DailyChildEventProviderError("DeepSeek 回包含有敏感值，已丢弃。")
        return DailyChildEventGenerationResult(
            text=text, metadata={"model": self.model}
        )


def _run(days, work, output, writer, *, redo_missing_summary):
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_hint_cache(work)
    total = Counter(dict.fromkeys(("requests", "written", "retry", *TOKEN_FIELDS), 0))
    last_calls = 0
    errors = 0
    try:
        with output.open("a", encoding="utf-8", newline="\n") as stream:

            def report(item):
                nonlocal last_calls, errors
                status = item["status"]
                row = {
                    "summary": None,
                    "mentions": [],
                    "dropped_summary": None,
                    "drop_reason": None,
                    **item,
                }
                usage = dict.fromkeys(TOKEN_FIELDS, 0)
                if writer.calls != last_calls:
                    last_calls = writer.calls
                    usage.update(writer.usage)
                    errors = errors + 1 if status == "retry" else 0
                if status == "card_changed":
                    status = row["status"] = "retry"
                    row["error"] = "card_changed"
                total.update(usage)
                if status in ("written", "retry"):
                    total[status] += 1
                line = json.dumps(row | usage, ensure_ascii=False)
                stream.write(line.replace(writer.key, "[redacted]") + "\n")
                stream.flush()
                if writer.fatal_reason:
                    raise BackfillStop(writer.fatal_reason, 2)
                if errors >= 3:
                    raise BackfillStop("DeepSeek 连续 3 次请求失败，已停下。", 2)
                if writer.calls >= writer.limit:
                    raise BackfillStop("已到请求上限，已保存写好的卡。", 0)

            for day in days:
                process_hint_day(
                    day,
                    work,
                    writer,
                    think=False,
                    report=report,
                    redo_missing_summary=redo_missing_summary,
                    include_dropped_summary=True,
                )
    except BackfillStop as stop:
        print(stop)
        return stop.code
    finally:
        total["requests"] = writer.calls
        print(json.dumps({"total": dict(total)}, ensure_ascii=False))
    return int(bool(total["retry"]))


def run_deepseek_backfill(args):
    try:
        url, model, key, proxy_url = _destination(args.config)
        events, work, output = _paths(args)
        plan = _plan(events, args.days, args.all)
        redo = args.redo_missing_summary
        days = [
            {
                "day": day.name,
                "missing": missing_hints + (missing_summary if redo else 0),
                "missing_hints": missing_hints,
                "missing_summary": missing_summary,
            }
            for day, missing_hints, missing_summary in plan
        ]
        print(
            json.dumps(
                {
                    "mode": "run" if args.run else "dry",
                    "host": DEEPSEEK_HOST,
                    "model": model,
                    "proxy": urlsplit(proxy_url).netloc if proxy_url else "direct",
                    "order": "newest_first",
                    "max_calls": args.max_calls,
                    "days": days,
                    "missing": sum(day["missing"] for day in days),
                    "missing_hints": sum(day["missing_hints"] for day in days),
                    "missing_summary": sum(day["missing_summary"] for day in days),
                },
                ensure_ascii=False,
            )
        )
        if not args.run:
            return 0
        return _run(
            (day for day, new, empty in plan if new or (redo and empty)),
            work,
            output,
            DeepSeekWriter(url, model, key, args.max_calls, proxy_url),
            redo_missing_summary=redo,
        )
    except BackfillError as exc:
        print(exc)
    except (OSError, ValueError, RuntimeError):
        print("读取快照或保存说法失败，请检查 G 盘路径和权限。")
    return 2
