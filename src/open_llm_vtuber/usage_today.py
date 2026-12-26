"""Shared, non-blocking usage readings and once-per-memory-day reminders.

Credentials live only in each process. The shared files contain key digests,
readings and accounting data, never keys, request headers or exception bodies.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit
import uuid

from loguru import logger
import requests

from .data_paths import character_history_root
from .listen_together.switch import music_folder, together_folder
from .memory.message_time_context import MEMORY_DAY_BOUNDARY_HOUR
from .official_route.google_route import google_settings
from .official_route.record_storage import append_row, process_lock, replace_text
from .prompt_locale import localized_text
from .reply_language import normalize_reply_language
from .watch_together.state import watch_root
from .watch_together.usage import GOOGLE_ROUTE

# new-api billing usage is displayed in cents. APINebula's yuan mapping is
# inferred from its dashboard on 2026-11-06; 推测，待核对。
RELAY_DISPLAY_UNITS_PER_CNY = 100
POLL_SECONDS = 15 * 60
MIN_REFRESH_SECONDS = 60
LEASE_SECONDS = 45
HTTP_TIMEOUT = (5, 10)
# Why a reading failed, in words the reader can use. Each ends by saying chat is fine.
# The persisted reasons also serve readers of existing Chinese state files.
ERROR_INVALID_KEY = "密钥无效"
ERROR_UNREACHABLE = "连不上"
ERROR_TIMEOUT = "查询等太久没回音，稍后会再试，不影响聊天"
ERROR_NO_QUERY = "这家服务不提供用量查询，不影响聊天"
ERROR_BUSY = "服务那边暂时忙或出错，稍后会再试，不影响聊天"
ERROR_UNREADABLE = "服务返回的内容看不懂，不影响聊天"
ERROR_NO_BALANCE = "服务返回的内容里没有余额这一项，不影响聊天"
ERROR_OTHER = "查询时出了意外，不影响聊天"
ERROR_NOT_YET = "还没查询过，不影响聊天"

_ERROR_TRANSLATIONS = {
    ERROR_INVALID_KEY: ("Invalid API key", "APIキーが無効です"),
    ERROR_UNREACHABLE: ("Could not connect", "接続できませんでした"),
    ERROR_TIMEOUT: (
        "The usage check timed out. It will retry later. Chat is unaffected.",
        "利用状況の確認がタイムアウトしました。後で再試行します。会話には影響ありません。",
    ),
    ERROR_NO_QUERY: (
        "This provider does not offer usage checks. Chat is unaffected.",
        "このサービスでは利用状況を確認できません。会話には影響ありません。",
    ),
    ERROR_BUSY: (
        "The provider is busy or unavailable. The usage check will retry later. Chat is unaffected.",
        "サービスが混み合っているか、一時的なエラーが発生しています。後で再試行します。会話には影響ありません。",
    ),
    ERROR_UNREADABLE: (
        "The provider's response could not be read. Chat is unaffected.",
        "サービスからの応答を読み取れませんでした。会話には影響ありません。",
    ),
    ERROR_NO_BALANCE: (
        "The provider did not return a balance. Chat is unaffected.",
        "サービスから残高が返されませんでした。会話には影響ありません。",
    ),
    ERROR_OTHER: (
        "The usage check failed unexpectedly. Chat is unaffected.",
        "利用状況の確認中に予期しないエラーが発生しました。会話には影響ありません。",
    ),
    ERROR_NOT_YET: (
        "Usage has not been checked yet. Chat is unaffected.",
        "利用状況はまだ確認していません。会話には影響ありません。",
    ),
}
_LABEL_TRANSLATIONS = {
    "中转站": ("Relay", "中継サービス"),
    "聊天": ("Chat", "会話"),
    "看图看视频": ("Image and video analysis", "画像・動画の分析"),
    "旧钥匙": ("Previous key", "以前のキー"),
    "Anthropic 官方": ("Anthropic (official)", "Anthropic公式"),
    "OpenAI 官方": ("OpenAI (official)", "OpenAI公式"),
    "Google 官方": ("Google (official)", "Google公式"),
    "日记删改": ("Diary editing", "日記の編集"),
    "陪看": ("Watching together", "一緒に視聴"),
    "陪听": ("Listening together", "一緒に聴く"),
    "博查搜索": ("Bocha Search", "Bocha検索"),
    "记忆整理": ("Memory upkeep", "記憶の整理"),
    "搜索": ("Search", "調べもの"),
    "凛祢以外": ("Outside Rinne", "凜祢以外の分"),
}

# Today's money by what it was for, in the order it is listed.
FUNCTION_LABELS = {
    "chat": "聊天",
    "watch": "陪看",
    "listen": "陪听",
    "memory": "记忆整理",
    "qq": "QQ",
    "search": "搜索",
    "outside": "凛祢以外",
}
# Purposes that rows written by their own callers already use.
_PURPOSE_FUNCTIONS = {"qq_proactive": "qq", "diary_edit": "memory"}
# Money that left a balance with no call of hers to explain it (tests with the
# same key, say) is in the total, but does not set off the reminder.
OUTSIDE_COUNTS_TOWARD_LINE = False
# Less than this many yuan is not worth its own line.
OUTSIDE_MIN_CNY = 0.1
# A provider can take money a few minutes after the call that spent it:
# DeepSeek has been seen to take three.
BALANCE_LAG = timedelta(minutes=5)
# Companion-ledger routes that are paid from the relay balance and are not sent
# through a client that records the call itself.
_RELAY_COMPANION_ROUTES = {"relay_gemini", "gemini"}
_UNEXPECTED_STATUS = re.compile(r"服务返回了意外的状态（([0-9]+)），不影响聊天")


def _localize_error(error: str, language: object) -> str:
    if status := _UNEXPECTED_STATUS.fullmatch(error):
        code = status[1]
        return localized_text(
            language,
            error,
            f"The provider returned an unexpected status ({code}). Chat is unaffected.",
            f"サービスから予期しないステータス（{code}）が返されました。会話には影響ありません。",
        )
    english, japanese = _ERROR_TRANSLATIONS.get(error, _ERROR_TRANSLATIONS[ERROR_OTHER])
    return localized_text(language, error, english, japanese)


def _localize_usage_item(item: dict, language: object) -> dict:
    result = dict(item)
    label = item.get("label")
    if label in _LABEL_TRANSLATIONS:
        english, japanese = _LABEL_TRANSLATIONS[label]
        result["label"] = localized_text(language, label, english, japanese)
    if isinstance(item.get("error"), str) and item["error"]:
        result["error"] = _localize_error(item["error"], language)
    if "parts" in item:
        result["parts"] = [
            _localize_usage_item(part, language) for part in item["parts"]
        ]
    return result


def _localize_usage_section(section: dict, language: object) -> dict:
    result = dict(section)
    for name in ("items", "by_function"):
        if name in section:
            result[name] = [
                _localize_usage_item(item, language) for item in section[name]
            ]
    return result


def localize_usage_snapshot(snapshot: dict, language: object) -> dict:
    """Render a raw snapshot for one recipient without changing shared readings."""
    language = normalize_reply_language(language)
    if language == "zh":
        return snapshot
    result = dict(snapshot)
    for currency in ("cny", "usd"):
        section = snapshot.get(currency)
        if section is not None:
            result[currency] = _localize_usage_section(section, language)
    if "counts" in snapshot:
        result["counts"] = [
            _localize_usage_item(item, language) for item in snapshot["counts"]
        ]
    return result


def _status_error(status):
    if status in (404, 405, 501):
        return ERROR_NO_QUERY
    if status == 429 or status >= 500:
        return ERROR_BUSY
    return f"服务返回了意外的状态（{status}），不影响聊天"


# Third-party page, 2026-11-06, 推测; USD per million tokens.
TERRA_INPUT_USD = 1
TERRA_CACHED_USD = 0.05
TERRA_OUTPUT_USD = 5
_OFFICIAL_HOSTS = {
    "api.openai.com", "api.anthropic.com", "api.deepseek.com",
    "generativelanguage.googleapis.com",
}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _get(value, key, default=None):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _now():
    return datetime.now().astimezone()


def _stamp(value):
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed.astimezone() if parsed.tzinfo is None else parsed


def _day(now):
    return (now - timedelta(hours=MEMORY_DAY_BOUNDARY_HOUR)).date().isoformat()


def _number(value):
    if isinstance(value, bool):
        raise ValueError("not_numeric")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("not_nonnegative_finite")
    return number


def _key(value):
    value = str(value or "")
    if not value or any(c.isspace() for c in value):
        return ""
    if value.casefold() in {"somethingelse", "your_api_key", "your-api-key", "none"}:
        return ""
    return value


def _endpoint(value):
    try:
        url = urlsplit(str(value or ""))
        if url.scheme not in {"http", "https"} or not url.hostname:
            return None
        if url.username or url.password:
            return None
        return url
    except ValueError:
        return None


def _money(value):
    return round(float(value), 4)


def _function_of(purpose):
    purpose = str(purpose or "")
    purpose = _PURPOSE_FUNCTIONS.get(purpose, purpose)
    return purpose if purpose in FUNCTION_LABELS and purpose != "outside" else "chat"


def _call_weight(row):
    """How large a call was, to share one drop of a balance between several."""

    try:
        return _number(row["estimated_rmb"])
    except (ValueError, TypeError, KeyError, OverflowError):
        pass
    try:
        return (_number(row.get("input_tokens", 0)) + _number(row.get("output_tokens", 0))) / 1e6
    except (ValueError, TypeError, OverflowError):
        return 0


def _cents(amounts, total):
    """Whole cents for each function that add up to the total as it is shown."""

    cent = Decimal("0.01")
    target = int(Decimal(total).quantize(cent, ROUND_HALF_UP) * 100)
    exact = {name: Decimal(value) * 100 for name, value in amounts.items() if value > 0}
    if not exact:
        return {}
    result = {name: int(value) for name, value in exact.items()}
    left = target - sum(result.values())
    order = sorted(exact, key=lambda name: exact[name] - result[name], reverse=True)
    for name in order[: max(0, left)]:
        result[name] += 1
    # Rounding can never be more than a few cents out; put any rest on the largest.
    result[max(result, key=result.get)] += target - sum(result.values())
    return result


class UsageMeter:
    def __init__(self, directory=None, *, clock=None):
        self._explicit_directory = Path(directory) if directory is not None else None
        self.directory = self._explicit_directory or character_history_root() / "usage_today"
        self.official_directory = character_history_root() / "official_route"
        self.watch_ledger = watch_root(character_history_root()) / "usage.jsonl"
        self.listen_ledger = together_folder(music_folder(Path.cwd())) / "usage.jsonl"
        self.clock = clock or _now
        self.sources = {}
        self.lines = {"cny": None, "usd": None}
        self.official_enabled = False
        self.google_ready = False
        self._task = None
        self._refresh_task = None
        self._refresh_lock = asyncio.Lock()

    @property
    def state_path(self):
        return self.directory / "state.json"

    @property
    def lock_path(self):
        return self.directory / ".usage.lock"

    def configure(self, character_config):
        config = _get(character_config, "character_config", character_config)
        uid = _get(config, "conf_uid", "rinne_01")
        root = character_history_root(uid)
        self.directory = self._explicit_directory or root / "usage_today"
        self.watch_ledger = watch_root(root) / "usage.jsonl"
        agent = _get(config, "agent_config", {})
        basic = _get(_get(agent, "agent_settings", {}), "basic_memory_agent", {})
        limits = _get(basic, "usage_today", {})
        self.lines = {currency: _get(limits, currency + "_reminder_line") for currency in ("cny", "usd")}
        official = _get(basic, "official_route", {})
        self.official_enabled = bool(_get(official, "enabled", False))
        self.official_directory = Path(_get(official, "data_dir") or root / "official_route")
        if os.environ.get("RINNE_DATA_ROOT"):
            self.official_directory = root / "official_route"
        llms = _get(agent, "llm_configs", {})
        self.google_ready = google_settings(_get(llms, "gemini_llm")) is not None
        relay = _get(llms, "openai_compatible_llm", {})
        media = _get(agent, "media_analysis", {})
        media_key = _get(media, "api_key")
        if not media_key and _get(media, "api_key_file"):
            try:
                from .data_paths import data_path
                media_key = data_path(_get(media, "api_key_file")).read_text(encoding="utf-8-sig").strip()
            except (OSError, ValueError):
                media_key = ""
        sources = {}
        for part, settings, raw_key in (
            ("relay_chat", relay, _get(relay, "llm_api_key")),
            ("relay_media", media, media_key),
        ):
            key, url = _key(raw_key), _endpoint(_get(settings, "base_url"))
            if not key or url is None or url.hostname.lower() in _OFFICIAL_HOSTS | _LOCAL_HOSTS:
                continue
            digest = hashlib.sha256(key.encode()).hexdigest()[:12]
            identity = "relay:" + digest
            if identity not in sources:
                sources[identity] = dict(kind="relay", key_id=digest, part=part, key=key,
                                         url=f"{url.scheme}://{url.netloc}/v1/dashboard/billing/usage")
        deepseek = _get(llms, "deepseek_llm", {})
        key, url = _key(_get(deepseek, "llm_api_key")), _endpoint(_get(deepseek, "base_url"))
        if key and url is not None and url.hostname.lower() == "api.deepseek.com":
            digest = hashlib.sha256(key.encode()).hexdigest()[:12]
            sources["deepseek:" + digest] = dict(kind="deepseek", key_id=digest, part="deepseek", key=key,
                                                url="https://api.deepseek.com/user/balance",
                                                proxy=_get(deepseek, "proxy_url"))
        self.sources = sources

    def _load(self):
        try:
            result = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(result, dict) or result.get("version") != 1:
                raise ValueError("unknown_state")
            return result
        except FileNotFoundError:
            return {"version": 1, "sources": {}, "days": {}}

    def _save(self, state):
        replace_text(self.state_path, json.dumps(state, ensure_ascii=False, allow_nan=False))

    def _day_state(self, state, now):
        return state["days"].setdefault(_day(now), {"sources": {}, "seen": {}, "last_channel": None})

    def note_turn(self, channel):
        if channel not in {"desktop", "qq"}:
            return
        try:
            with process_lock(self.lock_path):
                state = self._load()
                self._day_state(state, self.clock())["last_channel"] = channel
                self._save(state)
        except (OSError, ValueError, TypeError):
            logger.warning("[今日用量] 记录说话位置失败")

    def _fetch(self, source):
        kwargs = dict(headers={"Authorization": "Bearer " + source["key"]},
                      timeout=HTTP_TIMEOUT, allow_redirects=False)
        if source.get("proxy"):
            kwargs["proxies"] = {"http": source["proxy"], "https": source["proxy"]}
        try:
            response = requests.get(source["url"], **kwargs)
            try:
                if response.status_code in {401, 403}:
                    return None, None, ERROR_INVALID_KEY
                if response.status_code != 200:
                    return None, None, _status_error(response.status_code)
                data = response.json()
                if source["kind"] == "relay":
                    return _number(data["total_usage"]) / RELAY_DISPLAY_UNITS_PER_CNY, "cny", None
                infos = data["balance_infos"]
                for currency in ("CNY", "USD"):
                    for row in infos:
                        if row.get("currency") == currency:
                            return _number(row["total_balance"]), currency.lower(), None
                return None, None, ERROR_NO_BALANCE
            finally:
                response.close()
        except requests.Timeout:
            return None, None, ERROR_TIMEOUT
        except requests.ConnectionError:
            return None, None, ERROR_UNREACHABLE
        except (ValueError, KeyError, TypeError, AttributeError):
            return None, None, ERROR_UNREADABLE
        except requests.RequestException:
            return None, None, ERROR_OTHER

    def _refresh_sync(self, force):
        changed = False
        for identity, source in list(self.sources.items()):
            now = self.clock()
            with process_lock(self.lock_path):
                state = self._load()
                saved = state["sources"].setdefault(identity, dict(kind=source["kind"], key_id=source["key_id"],
                                                                  part=source["part"], currency="cny",
                                                                  status="error", error=ERROR_NOT_YET))
                attempt = saved.get("attempt_at")
                lease = saved.get("lease_until")
                last_read = saved.get("read_at")
                new_day = saved.get("attempt_day") != _day(now) and (
                    not last_read or _day(_stamp(last_read)) != _day(now)
                )
                if lease and _stamp(lease) > now:
                    continue
                if not force and not new_day and attempt and (now - _stamp(attempt)).total_seconds() < MIN_REFRESH_SECONDS:
                    continue
                token = uuid.uuid4().hex
                saved.update(attempt_at=now.isoformat(), attempt_day=_day(now), lease_token=token,
                             lease_until=(now + timedelta(seconds=LEASE_SECONDS)).isoformat())
                self._save(state)
            value, currency, error = self._fetch(source)
            now = self.clock()
            reading = None
            with process_lock(self.lock_path):
                state = self._load()
                saved = state["sources"][identity]
                if saved.get("lease_token") != token:
                    continue
                saved.pop("lease_until", None)
                saved.pop("lease_token", None)
                before = {k: v for k, v in saved.items() if k not in ("attempt_at", "attempt_day")}
                if error:
                    saved.update(status="error", error=error)
                else:
                    previous, stamp = saved.get("last_value"), saved.get("read_at")
                    same_currency = saved.get("currency") == currency
                    if previous is not None and stamp and same_currency:
                        delta = value - previous if source["kind"] == "relay" else previous - value
                        old_day = _day(_stamp(stamp))
                        old = state["days"].setdefault(old_day, {"sources": {}, "seen": {}, "last_channel": None})
                        account = old["sources"].setdefault(identity, {"spent": 0, "since": stamp})
                        if source["kind"] == "relay":
                            # Relay usage can fall when a request's reservation is refunded.
                            account["spent"] = max(0, account["spent"] + delta)
                        else:
                            # A DeepSeek balance increase is a recharge, not a refund.
                            account["spent"] += max(0, delta)
                    current = self._day_state(state, now)
                    current["sources"].setdefault(identity, {"spent": 0, "since": now.isoformat()})
                    if previous != value or not stamp or _day(_stamp(stamp)) != _day(now) or not same_currency:
                        reading = dict(time=now.isoformat(), source=identity, currency=currency, value=value)
                        if stamp:
                            # The last time the balance was still the old one.
                            reading["since"] = stamp
                    saved.update(last_value=value, currency=currency, read_at=now.isoformat(), status="ok", error=None)
                after = {k: v for k, v in saved.items() if k not in ("attempt_at", "attempt_day")}
                changed |= before != after
                self._save(state)
            if reading:
                append_row(self.directory / "readings.jsonl", reading, lock_name=".usage.lock")
            if error:
                logger.warning("[今日用量] {}={} key_id={}", source["kind"], error, source["key_id"])
        return changed

    async def refresh(self, force=False):
        if self._refresh_lock.locked():
            return False
        async with self._refresh_lock:
            try:
                return await asyncio.to_thread(self._refresh_sync, force)
            except (OSError, ValueError, TypeError):
                logger.warning("[今日用量] 更新读数失败")
                return False

    def request_refresh(self):
        """Schedule, never await, network work from the conversation path."""
        if self._refresh_task is None or self._refresh_task.done():
            self._refresh_task = asyncio.create_task(self.refresh())
        return self._refresh_task

    async def start(self):
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._poll())

    async def stop(self):
        tasks = [task for task in (self._task, self._refresh_task) if task and not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._task = self._refresh_task = None

    async def _poll(self):
        while True:
            started_day = _day(self.clock())
            await self.refresh()
            now = self.clock()
            if _day(now) != started_day:
                # Some sources may have completed just before 03:00. Read those
                # again on the next tick rather than leaving them for 15 minutes.
                await asyncio.sleep(1)
                continue
            boundary = now.replace(hour=MEMORY_DAY_BOUNDARY_HOUR, minute=0, second=1, microsecond=0)
            if boundary <= now:
                boundary += timedelta(days=1)
            await asyncio.sleep(min(POLL_SECONDS, max(1, (boundary - now).total_seconds())))

    @staticmethod
    def _rows(path, *, errors="strict"):
        try:
            with Path(path).open(encoding="utf-8-sig", errors=errors) as stream:
                for line in stream:
                    # A writer's unfinished final line must not be charged yet.
                    if not line.endswith("\n"):
                        continue
                    try:
                        row = json.loads(line)
                        if isinstance(row, dict):
                            yield row
                    except (ValueError, TypeError):
                        continue
        except (OSError, UnicodeError):
            return

    def _ledger_totals(self, now):
        day = _day(now)
        totals = {
            "anthropic": 0,
            "openai_chat": 0,
            "openai_diary_edit": 0,
            "google": 0,
            "google_watch": 0,
            "google_listen": 0,
            "bocha": 0,
            # Already inside the official totals above; kept apart to name them.
            "official_qq": 0,
            # Pictures and videos sent in chat, read with Google's own key.
            "google_media": 0,
            "google_media_qq": 0,
            "watch_brain": 0,
            "listen_brain": 0,
        }
        for provider, filename in (
            ("anthropic", "usage.jsonl"),
            ("openai_chat", "openai_usage.jsonl"),
            ("google", "google_usage.jsonl"),
        ):
            for row in self._rows(self.official_directory / filename):
                try:
                    if _day(_stamp(row.get("time", row.get("timestamp"))).astimezone(now.tzinfo)) == day:
                        totals[provider] += _number(row["estimated_usd"])
                        if row.get("function") == "qq":
                            totals["official_qq"] += _number(row["estimated_usd"])
                except (ValueError, TypeError, KeyError, OverflowError):
                    continue
        # 陪看 and 陪听 keep their own ledgers. Only what they paid Google's own
        # Gemini is added: the brain's turns are already in the official route's
        # ledgers above, and what went through the relay is in its balance.
        companions = (
            ("google_watch", "watch_brain", self.watch_ledger),
            ("google_listen", "listen_brain", self.listen_ledger),
        )
        for part, brain, path in companions:
            # One half-written character must not hide every other row.
            for row in self._rows(path, errors="replace"):
                try:
                    # Their "day" also starts at MEMORY_DAY_BOUNDARY_HOUR.
                    if row.get("route") == GOOGLE_ROUTE and row.get("day") == day:
                        totals[part] += _number(row["usd"])
                    elif row.get("route") == "official" and row.get("day") == day:
                        totals[brain] += _number(row["usd"])
                except (ValueError, TypeError, KeyError, OverflowError):
                    continue
        for row in self._rows(self.directory / "extra_usage.jsonl"):
            try:
                if _day(_stamp(row["time"]).astimezone(now.tzinfo)) != day:
                    continue
                if row.get("provider") == "openai" and row.get("purpose") == "diary_edit":
                    totals["openai_diary_edit"] += _number(row["estimated_usd"])
                elif row.get("provider") == "google":
                    totals["google_media"] += _number(row["estimated_usd"])
                    if row.get("purpose") == "qq":
                        totals["google_media_qq"] += _number(row["estimated_usd"])
                elif row.get("provider") == "bocha":
                    totals["bocha"] += int(_number(row.get("calls", 0)))
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
        return totals

    def _balance_calls(self, tzinfo):
        """Her own calls that a balance paid for: (time, function, size)."""

        calls = {"deepseek": [], "relay": []}
        for row in self._rows(self.directory / "extra_usage.jsonl", errors="replace"):
            try:
                calls[row["provider"]].append((
                    _stamp(row["time"]).astimezone(tzinfo),
                    _function_of(row.get("purpose")),
                    _call_weight(row),
                ))
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
        for function, path in (("watch", self.watch_ledger), ("listen", self.listen_ledger)):
            for row in self._rows(path, errors="replace"):
                try:
                    if row.get("route") in _RELAY_COMPANION_ROUTES and _number(row["rmb"]):
                        calls["relay"].append(
                            (_stamp(row["at"]).astimezone(tzinfo), function, _number(row["rmb"]))
                        )
                except (ValueError, TypeError, KeyError, OverflowError):
                    continue
        return calls

    def _balance_drops(self, identities, kinds, day, tzinfo):
        """What each balance went down by today, and between which readings."""

        previous = {}
        drops = {identity: [] for identity in identities}
        for row in self._rows(self.directory / "readings.jsonl", errors="replace"):
            try:
                identity = row["source"]
                if identity not in drops:
                    continue
                time, value = _stamp(row["time"]).astimezone(tzinfo), _number(row["value"])
                before = previous.get(identity)
                previous[identity] = (time, value, row.get("currency"))
                if before is None or before[2] != row.get("currency"):
                    continue
                since = _stamp(row["since"]).astimezone(tzinfo) if row.get("since") else before[0]
                # The same day rule as the running total: the earlier reading's.
                if _day(since) != day:
                    continue
                amount = value - before[1] if kinds[identity] == "relay" else before[1] - value
                if amount > 0:
                    drops[identity].append((since, time, amount))
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
        return drops

    def _balance_functions(self, state, now, currency):
        """Today's balance spend in one currency, split by what it was for."""

        day = _day(now)
        accounts = state["days"].get(day, {}).get("sources", {})
        spent = {
            identity: account.get("spent", 0)
            for identity, account in accounts.items()
            if state["sources"].get(identity, {}).get("currency", "cny") == currency
            and account.get("spent", 0) > 0
        }
        if not spent:
            return {}
        kinds = {identity: state["sources"][identity]["kind"] for identity in spent}
        calls = self._balance_calls(now.tzinfo)
        drops = self._balance_drops(spent, kinds, day, now.tzinfo)
        result = {}
        # A call that had a drop to itself is paid for. Without this, her last
        # call before someone else's spending would claim that money as well.
        settled = {provider: set() for provider in calls}
        for identity, total in spent.items():
            split = {}
            paid = settled.setdefault(kinds[identity], set())
            for since, time, amount in drops[identity]:
                made = calls.get(kinds[identity], ())
                near = [
                    number for number, call in enumerate(made)
                    if since - BALANCE_LAG < call[0] <= time
                    and (call[0] > since or number not in paid)
                ]
                if len(near) == 1:
                    paid.add(near[0])
                near = [made[number] for number in near]
                if not near:
                    split["outside"] = split.get("outside", 0) + amount
                    continue
                weight = sum(call[2] for call in near)
                for _, function, size in near:
                    share = size / weight if weight else 1 / len(near)
                    split[function] = split.get(function, 0) + amount * share
            seen = sum(split.values())
            if seen > total:
                # The relay gave some of a reservation back.
                split = {name: value * total / seen for name, value in split.items()}
            elif total - seen > 1e-9:
                split["outside"] = split.get("outside", 0) + total - seen
            for name, value in split.items():
                result[name] = result.get(name, 0) + value
        return result

    def _official_functions(self, ledger):
        brain = ledger["anthropic"] + ledger["openai_chat"] + ledger["google"]
        watch = min(ledger["watch_brain"], brain)
        listen = min(ledger["listen_brain"], brain - watch)
        qq = min(ledger["official_qq"], brain - watch - listen)
        media_qq = ledger["google_media_qq"]
        return {
            "chat": brain - watch - listen - qq + ledger["google_media"] - media_qq,
            "watch": watch + ledger["google_watch"],
            "listen": listen + ledger["google_listen"],
            "qq": qq + media_qq,
            "memory": ledger["openai_diary_edit"],
        }

    def _by_function(self, state, now, ledger, currency, total):
        """The list beside a total, and how much of it was not hers."""

        amounts = self._balance_functions(state, now, currency)
        if currency == "usd":
            for name, value in self._official_functions(ledger).items():
                amounts[name] = amounts.get(name, 0) + value
        outside = amounts.get("outside", 0)
        others = [name for name, value in amounts.items() if name != "outside" and value > 0]
        if currency == "cny" and 0 < outside < OUTSIDE_MIN_CNY and others:
            largest = max(others, key=amounts.get)
            amounts[largest] += amounts.pop("outside")
        cents = _cents(amounts, total)
        rows = [
            dict(id=name, label=label, spent=cents[name] / 100)
            for name, label in FUNCTION_LABELS.items()
            if cents.get(name, 0) > 0
        ]
        return rows, amounts.get("outside", 0)

    def _snapshot(self, state, now):
        day = self._day_state(state, now)
        cny, usd = [], []
        groups = {}
        for identity, source in state["sources"].items():
            account = day["sources"].get(identity, {})
            active = identity in self.sources
            spent = account.get("spent", 0)
            if not active and not spent:
                continue
            currency = source.get("currency", "cny")
            kind = source["kind"]
            group = groups.setdefault((kind, currency), [])
            group.append((identity, source, account, active))
        for (kind, currency), entries in groups.items():
            active = [entry for entry in entries if entry[3]]
            successful = [entry for entry in entries if entry[1].get("read_at")]
            errors = [entry[1].get("error", ERROR_NOT_YET) for entry in active if entry[1].get("status") == "error"]
            since = [entry[2]["since"] for entry in entries if entry[2].get("since")]
            reads = [entry[1]["read_at"] for entry in active if entry[1].get("read_at")]
            item = dict(id=kind, label="中转站" if kind == "relay" else "DeepSeek",
                        spent=_money(sum(entry[2].get("spent", 0) for entry in entries)),
                        status="error" if errors else "ok", error=errors[0] if errors else None,
                        since=min(since) if since else None, read_at=min(reads) if reads else None)
            if kind == "deepseek":
                balances = [entry[1].get("last_value") for entry in active if entry[1].get("last_value") is not None]
                item["balance"] = _money(balances[0]) if balances else None
            if len(entries) > 1:
                labels = {"relay_chat": "聊天", "relay_media": "看图看视频", "deepseek": "DeepSeek"}
                item["parts"] = [dict(id=source["part"] if is_active else "old_key_" + source["key_id"],
                                      label=labels[source["part"]] if is_active else "旧钥匙", spent=_money(account.get("spent", 0)))
                                 for _, source, account, is_active in entries]
            # An error still appears before the first successful reading.
            if active or successful:
                (cny if currency == "cny" else usd).append(item)
        # Configured but never polled sources must also be visible as unread.
        represented = {(item["id"], currency) for currency, items in (("cny", cny), ("usd", usd)) for item in items}
        for identity, source in self.sources.items():
            if identity not in state["sources"] and (source["kind"], "cny") not in represented:
                item = dict(id=source["kind"], label="中转站" if source["kind"] == "relay" else "DeepSeek",
                            spent=0.0, status="error", error=ERROR_NOT_YET, since=None, read_at=None)
                if source["kind"] == "deepseek":
                    item["balance"] = None
                cny.append(item)
                represented.add((source["kind"], "cny"))
        ledger = self._ledger_totals(now)
        google_chat = ledger["google"] + ledger["google_media"]
        google_spent = google_chat + ledger["google_watch"] + ledger["google_listen"]
        official_spent = (
            ledger["anthropic"]
            + ledger["openai_chat"]
            + ledger["openai_diary_edit"]
            + google_spent
        )
        if self.official_enabled or official_spent:
            usd.extend([dict(id="anthropic", label="Anthropic 官方", spent=_money(ledger["anthropic"]), status="ok"),
                        dict(id="openai", label="OpenAI 官方", spent=_money(ledger["openai_chat"] + ledger["openai_diary_edit"]), status="ok")])
            if ledger["openai_diary_edit"]:
                usd[-1]["parts"] = [dict(id="openai_chat", label="聊天", spent=_money(ledger["openai_chat"])),
                                    dict(id="openai_diary_edit", label="日记删改", spent=_money(ledger["openai_diary_edit"]))]
            if self.google_ready or google_spent:
                usd.append(
                    dict(
                        id="google",
                        label="Google 官方",
                        spent=_money(google_spent),
                        status="ok",
                    )
                )
                if ledger["google_watch"] or ledger["google_listen"]:
                    usd[-1]["parts"] = [
                        dict(id=part, label=label, spent=_money(amount))
                        for part, label, amount in (
                            ("google_chat", "聊天", google_chat),
                            ("google_watch", "陪看", ledger["google_watch"]),
                            ("google_listen", "陪听", ledger["google_listen"]),
                        )
                        if amount
                    ]
        if not self.official_enabled and not any(item["spent"] for item in usd):
            usd = []
        def section(currency, items):
            if not items:
                return None
            total = _money(sum(item["spent"] for item in items))
            limit = self.lines[currency]
            counted, listed = total, {}
            try:
                rows, outside = self._by_function(state, now, ledger, currency, total)
                listed = {"by_function": rows}
                if not OUTSIDE_COUNTS_TOWARD_LINE:
                    counted = _money(total - outside)
            except Exception as error:  # noqa: BLE001 - the totals must still show
                logger.warning("[今日用量] 按功能分没算出来：{}", type(error).__name__)
            return dict(total=total, line=limit, over_line=limit is not None and counted >= limit,
                        items=items, **listed)
        result = dict(type="usage-today", day=_day(now),
                      day_starts_at=now.replace(hour=MEMORY_DAY_BOUNDARY_HOUR, minute=0, second=0, microsecond=0).isoformat(),
                      updated_at=now.isoformat(), cny=section("cny", cny), usd=section("usd", usd),
                      counts=[dict(id="bocha", label="博查搜索", calls=ledger["bocha"])] if ledger["bocha"] else [], reminder=None)
        if now.hour < MEMORY_DAY_BOUNDARY_HOUR:
            result["day_starts_at"] = (now - timedelta(days=1)).replace(hour=MEMORY_DAY_BOUNDARY_HOUR, minute=0, second=0, microsecond=0).isoformat()
        return result

    def _pending(self, state, result):
        day = state["days"][result["day"]]
        for currency in ("cny", "usd"):
            section = result[currency]
            if section and section["over_line"] and currency not in day["seen"]:
                return dict(day=result["day"], currency=currency, total=section["total"], line=section["line"])
        return None

    def snapshot(self):
        try:
            with process_lock(self.lock_path):
                state = self._load()
                now = self.clock()
                result = self._snapshot(state, now)
                day = state["days"][result["day"]]
                if day.get("last_channel") != "qq":
                    result["reminder"] = self._pending(state, result)
                return result
        except (OSError, ValueError, TypeError):
            logger.warning("[今日用量] 读取本地记录失败")
            now = self.clock()
            return dict(type="usage-today", day=_day(now), day_starts_at=(now - timedelta(hours=3)).replace(hour=3, minute=0, second=0, microsecond=0).isoformat(),
                        updated_at=now.isoformat(), cny=None, usd=None, counts=[], reminder=None)

    def mark_reminder_seen(self, day, currency):
        if currency not in {"cny", "usd"}:
            return
        try:
            with process_lock(self.lock_path):
                now = self.clock()
                if day != _day(now):
                    return
                state = self._load()
                current = self._day_state(state, now)
                if currency not in current["seen"]:
                    current["seen"][currency] = "desktop"
                    self._save(state)
                    logger.info("[今日用量] 到提醒线 currency={} channel=desktop", currency)
        except (OSError, ValueError, TypeError):
            logger.warning("[今日用量] 保存提醒记录失败")

    def take_qq_reminder(self, *, language: object = "zh"):
        try:
            with process_lock(self.lock_path):
                state = self._load()
                result = self._snapshot(state, self.clock())
                day = state["days"][result["day"]]
                if day.get("last_channel") != "qq":
                    return None
                reminder = self._pending(state, result)
                if not reminder:
                    return None
                currency = reminder["currency"]
                day["seen"][currency] = "qq"
                self._save(state)
                logger.info("[今日用量] 到提醒线 currency={} channel=qq", currency)
                total, line = reminder["total"], reminder["line"]
                if currency == "cny":
                    return localized_text(
                        language,
                        f"⚙ 今天已用 ¥{total:.2f}，到提醒线 ¥{line:g} 了。明细发 /status 看。",
                        f"⚙ Today's spend is ¥{total:.2f}, reaching the ¥{line:g} alert threshold. Send /status for details.",
                        f"⚙ 今日の利用額は¥{total:.2f}で、通知しきい値の¥{line:g}に達しました。詳細は /status で確認できます。",
                    )
                return localized_text(
                    language,
                    f"⚙ 官方今天已用 ${total:.2f}，到美元提醒线 ${line:g} 了。明细发 /status 看。",
                    f"⚙ Today's official API spend is ${total:.2f}, reaching the ${line:g} alert threshold. Send /status for details.",
                    f"⚙ 今日の公式API利用額は${total:.2f}で、通知しきい値の${line:g}に達しました。詳細は /status で確認できます。",
                )
        except (OSError, ValueError, TypeError):
            logger.warning("[今日用量] 读取 QQ 提醒失败")
            return None

    def status_lines(self, *, language: object = "zh"):
        result = localize_usage_snapshot(self.snapshot(), language)
        lines = []
        cny = result["cny"]
        if cny:
            details = []
            errors = []
            error_separator = localized_text(language, "；", "; ", "；")
            for item in cny["items"]:
                label = item["label"]
                text = f"{label} ¥{item['spent']:.2f}"
                if (balance := item.get("balance")) is not None:
                    text += localized_text(
                        language,
                        f"（余额 ¥{balance:.2f}）",
                        f" (balance ¥{balance:.2f})",
                        f"（残高 ¥{balance:.2f}）",
                    )
                details.append(text)
                if item["status"] == "error":
                    if item.get("read_at"):
                        read_at = f"{_stamp(item['read_at']):%H:%M}"
                        errors.append(
                            localized_text(
                                language,
                                f"{label}没读到，用的是 {read_at} 的数",
                                f"{label} unavailable, using the {read_at} reading",
                                f"{label}は取得できず、{read_at}時点の値を表示",
                            )
                        )
                    else:
                        errors.append(
                            f"{label}{localized_text(language, '：', ': ', '：')}{item['error']}"
                        )
            error_text = error_separator.join(errors)
            if all(
                item["status"] == "error" and not item.get("read_at")
                for item in cny["items"]
            ):
                lines.append(
                    localized_text(
                        language,
                        f"今天花费：没查到（{error_text}）",
                        f"Today's spend unavailable ({error_text})",
                        f"今日の利用額：取得できませんでした（{error_text}）",
                    )
                )
            else:
                total = cny["total"]
                line = localized_text(
                    language,
                    f"今天花费（凌晨3点起）：¥{total:.2f}｜",
                    f"Today's spend (since 03:00): ¥{total:.2f} | ",
                    f"今日の利用額（午前3時から）：¥{total:.2f}｜",
                ) + " · ".join(details)
                if errors:
                    line += localized_text(
                        language,
                        f"（{error_text}）",
                        f" ({error_text})",
                        f"（{error_text}）",
                    )
                lines.append(line)
        usd = result["usd"]
        if usd:
            suffix = localized_text(language, " 官方", " (official)", "公式")
            details = " · ".join(
                f"{item['label'].replace(suffix, '')} ${item['spent']:.2f}"
                for item in usd["items"]
            )
            total = usd["total"]
            lines.append(
                localized_text(
                    language,
                    f"官方：${total:.2f}｜",
                    f"Official API: ${total:.2f} | ",
                    f"公式API：${total:.2f}｜",
                )
                + details
            )
        if result["counts"]:
            count = result["counts"][0]["calls"]
            call_label = "call" if count == 1 else "calls"
            lines.append(
                localized_text(
                    language,
                    f"博查搜索：{count} 次",
                    f"Bocha Search: {count} {call_label}",
                    f"Bocha検索：{count}回",
                )
            )
        try:
            with process_lock(self.lock_path):
                state = self._load()
                seen = self._day_state(state, self.clock())["seen"]
        except (OSError, ValueError, TypeError):
            seen = {}
        for currency, symbol in (("cny", "¥"), ("usd", "$")):
            if self.lines[currency] is not None:
                threshold = f"{symbol}{self.lines[currency]:g}"
                line = localized_text(
                    language,
                    f"提醒线：{threshold}",
                    f"Alert threshold: {threshold}",
                    f"通知しきい値：{threshold}",
                )
                if currency in seen:
                    line += localized_text(
                        language,
                        "（今天已提醒）",
                        " (already sent today)",
                        "（本日は通知済み）",
                    )
                lines.append(line)
        return [line[:120] for line in lines[:6]]

    def record_extra_usage(self, row):
        """Only allow the documented small ledger schema to reach disk."""
        allowed = {"time", "provider", "purpose", "model", "input_tokens", "cached_tokens", "output_tokens", "estimated_usd", "estimated_rmb", "calls"}
        try:
            clean = {key: value for key, value in row.items() if key in allowed}
            clean.setdefault("time", self.clock().isoformat())
            append_row(self.directory / "extra_usage.jsonl", clean, lock_name=".usage.lock")
        except (OSError, ValueError, TypeError):
            logger.warning("[今日用量] 附加记账失败，原任务照常完成")


_METER = None


def get_usage_meter():
    global _METER
    if _METER is None:
        _METER = UsageMeter()
    return _METER


def record_extra_usage(row):
    get_usage_meter().record_extra_usage(row)
