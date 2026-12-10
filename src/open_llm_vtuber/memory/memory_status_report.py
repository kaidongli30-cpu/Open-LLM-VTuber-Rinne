"""Translate memory task results without depending on a model or a worker."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from loguru import logger

from ..official_route.record_storage import process_lock


RECORD_HINT = "详情在 logs 文件夹的「记忆整理记录.txt」最上面一段。"
UNKNOWN = "整理时出了点问题，下次开机会自己再试"
DEFAULT_STEPS = {
    "write_diary": "写日记",
    "diary": "日记压缩",
    "events": "整理事件卡",
    "layer2": "更新个人背景",
    "weekly": "写周记",
    "monthly": "写月记",
}
V1_TRANSITION_REASONS = {
    "network": "暂时连不上 DeepSeek，请检查网络或代理",
    "balance": "DeepSeek 的余额不足",
    "settings": "第二层需要可用的 DeepSeek 配置",
    "service": "DeepSeek 暂时忙或没有返回完整结果",
    "storage": "读取或保存个人背景时出了问题",
    "unknown": "这次的整理结果没通过检查",
}


def transition_success_text():
    return "旧的个人背景已经接到新版，以后每天照新规矩整理。"


def transition_failure_category(exception):
    cause = getattr(exception, "memory_model_error", None) or exception
    raw = str(cause)
    status = _http_status(raw, cause)
    code = _error_code(raw, type(cause).__name__)
    if status == 402:
        return "balance"
    if (
        status in (401, 403)
        or code
        in {
            "api_key_missing",
            "missing_openai_api_key",
            "v1_transition_deepseek_required",
        }
        or raw == "Selected cloud provider has no usable API key"
    ):
        return "settings"
    if (
        status == 408
        or isinstance(cause, (ConnectionError, TimeoutError))
        or (
            "连不上"
            in _failure_reason("layer2", code, type(cause).__name__, status, None)
        )
    ):
        return "network"
    if (
        status == 429
        or (status is not None and status >= 500)
        or code.startswith("v2_output_truncated")
    ):
        return "service"
    if isinstance(cause, OSError):
        return "storage"
    return "unknown"


IMPACTS = {
    "write_diary": "缺少这一天的日记，依赖它的整理需要等一等，聊天不受影响",
    "diary": "暂用已验收日记全文，聊天不受影响",
    "events": "这次没有更新事件卡，已有记忆和聊天不受影响",
    "layer2": "继续使用上一份有效个人背景，聊天不受影响",
    "weekly": "已有周记和聊天不受影响",
    "monthly": "已有月记和聊天不受影响",
}
TASK_NAMES = {
    "write_diary": "写日记",
    "diary": "日记压缩",
    "events": "事件卡",
    "layer2": "个人背景",
    "weekly": "周记",
    "monthly": "月记",
}


@dataclass(frozen=True)
class MemoryFailure:
    task: str
    step: str
    reason: str
    impact: str
    code: str

    def description(self):
        return f"{self.task}没成：{self.reason}。{self.impact}。{RECORD_HINT}"


@contextmanager
def failure_stage(step):
    """Remember the innermost step while letting the original exception propagate."""
    try:
        yield
    except Exception as exc:
        try:
            if not getattr(exc, "memory_failed_step", None):
                exc.memory_failed_step = step
        except Exception:
            logger.error("[记忆整理] 记录失败步骤时出错")
        raise


def remember_model_failure(error, last_error, provider):
    try:
        error.memory_model_error = last_error
        error.memory_provider = provider
    except Exception:
        logger.error("[记忆整理] 记录模型错误时出错")


def _error_code(raw, error_type):
    # Structured codes can be shown verbatim. Free-form errors can include
    # a path, rejected model text, or the contents of a diary.
    marker = re.match(r"[A-Za-z][A-Za-z0-9_:-]{0,180}", raw.strip())
    code = marker[0].rstrip(":") if marker else ""
    if (
        code
        and "_" in code
        and not any(word in code.lower() for word in ("pass" + "word", "sk-", "bearer"))
    ):
        return code
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,70}", error_type):
        return error_type
    return "unknown_error"


def _http_status(raw, source):
    for status in (
        getattr(getattr(source, "response", None), "status_code", None),
        getattr(source, "code", None),
    ):
        if isinstance(status, int):
            return status
    match = re.match(
        r"(?:(?:provider_)?http_(?:error:)?|HTTP (?:Error )?)([45]\d\d)\b", raw
    )
    return int(match[1]) if match else None


def _failure_reason(kind, code, error_type, status, provider):
    # Older event results did not name the provider; the default was Ollama.
    local_events = kind == "events" and provider in (None, "ollama_llm")
    deepseek = provider == "deepseek_llm" or (provider is None and kind == "layer2")
    service = "DeepSeek " if deepseek else "模型服务"
    connection_target = " DeepSeek" if deepseek else "模型服务"
    local = "本机的写卡模型（Ollama）没开，或者显卡正被占着"
    if code == "online_event_writer_unavailable":
        return "在线写手配置已不可用"
    if status in (401, 403) or code in {"api_key_missing", "missing_openai_api_key"}:
        return f"{service}的钥匙不对或没有配置"
    if status == 402:
        return f"{service}的余额不够了"
    if status == 429 or (isinstance(status, int) and 500 <= status <= 599):
        return local if local_events else f"{service}那边太忙或出错了"
    if (
        status == 408
        or code.split(":", 1)[0]
        in {
            "provider_connection_error",
            "provider_connection_failed",
        }
        or {code, error_type}
        & {
            "TimeoutError",
            "Timeout",
            "ReadTimeout",
            "ConnectTimeout",
            "URLError",
            "ConnectionError",
            "ProxyError",
            "ConnectionRefusedError",
            "ConnectionResetError",
        }
    ):
        return (
            local if local_events else f"连不上{connection_target}（网络或代理的问题）"
        )
    if code in {"diary_missing", "diary_missing_or_empty"}:
        return "那天的日记没写出来"
    return UNKNOWN


def _translate(kind, result, exception):
    source = getattr(exception, "memory_model_error", None) or exception
    error_type = (
        type(source).__name__
        if source is not None
        else str(result.get("error_type") or "")
    )
    raw = (
        str(source)
        if source is not None
        else str(result.get("failure_code") or result.get("error") or "")
    )
    # Compaction can include several attempts in a single error.
    raw = re.split(r"(?:^|;)attempt_\d+:", raw)[-1]
    status = _http_status(raw, source)
    code = _error_code(raw, error_type)
    if status is not None and not re.match(r"(?:provider_)?http_", code):
        code = f"provider_http_error:{status}"
    elif raw == "Selected cloud provider has no usable API key":
        code = "api_key_missing"
    step = (
        getattr(exception, "memory_failed_step", None)
        or result.get("failed_step")
        or DEFAULT_STEPS[kind]
    )
    provider = getattr(exception, "memory_provider", None) or result.get("provider")
    reason = _failure_reason(kind, code, error_type, status, provider)
    if code in {"diary_missing", "diary_missing_or_empty"} and kind != "write_diary":
        step = "读日记"
    elif code == "v2_manual_edit_unparseable":
        step = "读手改的个人背景"
    elif code in {
        "layer2_source_changed_before_publish",
        "post_publication_verification_failed",
    }:
        step = "发布个人背景"
    impact = IMPACTS[kind]
    if kind == "layer2" and (
        result.get("bootstrap") is True or getattr(exception, "layer2_bootstrap", False)
    ):
        impact = "还没有个人背景，聊天不受影响"
    if kind == "layer2" and result.get("previous_date"):
        try:
            previous = date.fromisoformat(result["previous_date"])
        except (TypeError, ValueError):
            pass
        else:
            impact = (
                f"凛祢现在读的还是 {_short_day(previous)} 那份个人背景，聊天不受影响"
            )
    transition = result.get("v1_transition") or getattr(
        exception, "v1_transition", None
    )
    if kind == "layer2" and transition in {"retry", "stopped"}:
        from .layer2_v2 import READER_NAME

        category = result.get("v1_transition_reason") or getattr(
            exception, "v1_transition_reason", None
        )
        reason = V1_TRANSITION_REASONS.get(category, V1_TRANSITION_REASONS["unknown"])
        tail = "明天再试" if transition == "retry" else "已停止自动尝试"
        impact = f"凛祢继续读{READER_NAME}的旧个人背景，聊天不受影响，{tail}"
    return MemoryFailure(TASK_NAMES[kind], step, reason, impact, code)


def translate_failure(kind, result=None, exception=None):
    """An old result with only error/error_type works as well as a new one."""
    try:
        return _translate(
            kind,
            result if result is not None else {"error": "worker_result_missing"},
            exception,
        )
    except Exception:
        logger.error("[记忆整理] 翻译失败原因时出错")
        return MemoryFailure(
            TASK_NAMES.get(kind, "记忆整理"),
            DEFAULT_STEPS.get(kind, "记忆整理"),
            UNKNOWN,
            IMPACTS.get(kind, "聊天不受影响"),
            "unknown_error",
        )


def add_failure_details(kind, result, exception=None):
    try:
        failure = translate_failure(kind, result, exception)
        result.setdefault("error", failure.code)
        result.update(
            failed_step=failure.step,
            failure_reason=failure.reason,
            failure_code=failure.code,
        )
        provider = getattr(exception, "memory_provider", None)
        if provider:
            result["provider"] = provider
        if kind == "layer2" and getattr(exception, "layer2_bootstrap", False):
            result["bootstrap"] = True
        if kind == "layer2" and getattr(exception, "v1_transition", None):
            result["v1_transition"] = exception.v1_transition
            result["v1_transition_reason"] = exception.v1_transition_reason
    except Exception:
        logger.error("[记忆整理] 补写失败结果时出错")
    return result


RECORD_NAME = "记忆整理记录.txt"
RECORD_HEADER = (
    "凛祢的记忆整理记录\n"
    "（最新的在最上面。每次开机整理前一天的记忆；哪一步没成、为什么、要不要你动手，都写在这里。）"
)
SECTION_HEADER = re.compile(r"(?m)^━━ .+ 开机｜整理 .+ ━━$")
STEPS = (
    ("①", "写日记", ("write_diary",)),
    ("②", "日记压缩", ("diary",)),
    ("③", "事件卡", ("events",)),
    ("④", "个人背景", ("layer2",)),
    ("⑤", "周记、月记", ("weekly", "monthly")),
)
SYMBOLS = {"done": "✔", "pending": "…", "skipped": "—", "failed": "✘"}
STATUS_TEXT = {
    "done": "做好了",
    "pending": "还在整理",
    "skipped": "今天不用做",
    "failed": "没完成",
}
FAILED_TEXT = {"write_diary": "没写出来", "layer2": "没更新"}


@dataclass(frozen=True)
class StepStatus:
    state: str
    text: str = ""
    failure: MemoryFailure | None = None
    record_note: str = ""


def _short_day(day):
    return f"{day.month}月{day.day}日"


class MemoryStatusReport:
    """Status for one backend start, including old-card hint progress."""

    def __init__(self, path: Path, started_at: datetime, memory_day: date):
        self.path = path
        self.started_at = started_at
        self.day = memory_day
        self.steps: dict[tuple[date, str], StepStatus] = {}
        self._hint_backfill_progress = ""
        self._saved_section = None

    @staticmethod
    def _row(prefix, value):
        lines = [
            f"{prefix}{SYMBOLS[value.state]} {value.text or STATUS_TEXT[value.state]}"
        ]
        if value.failure is not None:
            failure = value.failure
            lines.extend(
                f"　　{label}：{text}"
                for label, text in (
                    ("原因", failure.reason),
                    ("影响", failure.impact),
                )
            )
        return lines

    def _render(self):
        start = self.started_at
        header = f"━━ {start.year}年{start.month}月{start.day}日 {start:%H:%M} 开机｜整理 {_short_day(self.day)} ━━"
        failures = [
            TASK_NAMES[kind]
            if day == self.day
            else f"{_short_day(day)}{TASK_NAMES[kind]}"
            for (day, kind), value in self.steps.items()
            if value.state == "failed"
        ]
        if failures:
            status = f"有 {len(failures)} 步没成（{'、'.join(failures)}）"
        elif any(value.state == "pending" for value in self.steps.values()):
            status = "还有步骤在整理或等待"
        else:
            status = "都整理好了"
        lines = [header, f"结果：{status}"]
        diary_failed = (
            self.steps.get((self.day, "write_diary"), StepStatus("skipped")).state
            == "failed"
        )
        for number, name, kinds in STEPS:
            values = [
                (kind, self.steps.get((self.day, kind), StepStatus("skipped")))
                for kind in kinds
            ]
            if len(values) == 1:
                kind, value = values[0]
                if diary_failed and value.state == "skipped" and kind != "write_diary":
                    value = StepStatus("skipped", "日记未完成")
                spacing = "　" * (6 - len(name))
                lines.extend(self._row(f"{number} {name}{spacing}", value))
                if kind == "events" and self._hint_backfill_progress:
                    lines.append(f"　　旧卡补提起说法：{self._hint_backfill_progress}")
            elif all(value.state == "skipped" for _, value in values):
                lines.append(f"{number} {name}　— 今天不用写")
            else:
                lines.append(f"{number} {name}")
                for kind, value in values:
                    if value.state == "skipped":
                        value = StepStatus("skipped", "今天不用写")
                    lines.extend(self._row(f"　 {TASK_NAMES[kind]}　", value))
        extra = sorted((day, kind) for day, kind in self.steps if day != self.day)
        for day, kind in extra:
            lines.extend(
                self._row(
                    f"　补整理 {_short_day(day)} {TASK_NAMES[kind]}　",
                    self.steps[day, kind],
                )
            )
        lines.extend(
            dict.fromkeys(
                value.record_note for value in self.steps.values() if value.record_note
            )
        )
        return "\n".join(lines)

    def _write(self):
        try:
            original = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            original = ""
        starts = [match.start() for match in SECTION_HEADER.finditer(original)]
        sections = [
            original[start:end].strip()
            for start, end in zip(starts, starts[1:] + [len(original)])
        ]
        section = self._render()
        if self._saved_section in sections:
            sections[sections.index(self._saved_section)] = section
        elif self._saved_section is None or not sections:
            sections.insert(0, section)
        else:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.path.parent,
                delete=False,
                prefix=".memory-status-",
                suffix=".tmp",
            ) as handle:
                temporary = Path(handle.name)
                handle.write("\n\n".join([RECORD_HEADER, *sections[:60]]) + "\n")
            os.replace(temporary, self.path)
            self._saved_section = section
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def start_report(started_at: datetime, memory_day: date):
    try:
        from ..data_paths import logs_root

        return MemoryStatusReport(logs_root() / RECORD_NAME, started_at, memory_day)
    except Exception:
        logger.error("[记忆整理] 创建记录时出错")
        return None


def record_step(
    report, kind, state, text="", *, memory_day=None, failure=None, record_note=""
):
    if report is None:
        return
    try:
        day = (
            date.fromisoformat(memory_day)
            if isinstance(memory_day, str)
            else memory_day
        )
        with process_lock(report.path.with_name(".memory-status.lock")):
            report.steps[day or report.day, kind] = StepStatus(
                state, text, failure, record_note
            )
            report._write()
    except Exception:
        logger.error("[记忆整理] 写「记忆整理记录.txt」时出错")


def record_hint_backfill_progress(report: MemoryStatusReport | None, text: str) -> None:
    text = " ".join(text.splitlines()).strip()
    if report is None or not text:
        return
    try:
        with process_lock(report.path.with_name(".memory-status.lock")):
            previous = report._hint_backfill_progress
            if text == previous:
                return
            report._hint_backfill_progress = text
            try:
                report._write()
            except Exception:
                report._hint_backfill_progress = previous
                raise
    except Exception:
        logger.error("[记忆整理] 写旧卡补提起说法进度时出错")


def report_failure(report, kind, result=None, *, exception=None, memory_day=None):
    """Report one result to the main-process log, text record and notification."""
    try:
        failure = translate_failure(kind, result, exception)
        logger.error(
            "[记忆整理] {}没成：{}（步骤 {}；代号 {}）",
            failure.task,
            failure.reason,
            failure.step,
            failure.code,
        )
        record_note = ""
        if kind == "layer2" and result and result.get("v1_transition") == "stopped":
            if path := result.get("v1_transition_attempts_path"):
                record_note = (
                    f"想再试一次：先解决上面的原因，再删掉 {path}，第二天会自动再试。"
                )
        record_step(
            report,
            kind,
            "failed",
            FAILED_TEXT.get(kind, ""),
            memory_day=memory_day,
            failure=failure,
            record_note=record_note,
        )
        return failure.description()
    except Exception:
        logger.error("[记忆整理] 汇报失败结果时出错")
        return MemoryFailure(
            TASK_NAMES.get(kind, "记忆整理"),
            DEFAULT_STEPS.get(kind, "记忆整理"),
            UNKNOWN,
            IMPACTS.get(kind, "聊天不受影响"),
            "unknown_error",
        ).description()


def record_diary_approval(report, approval):
    if report is None:
        return
    try:
        status = approval.get("status")
        text = {
            "approved": "写好了，你批准了",
            "already_approved": "已有你批准的日记",
            "changed_after_approval": "已使用你手改的日记",
        }.get(status, "日记已写好")
        if status == "approved" and approval.get("approved_at"):
            approved_at = datetime.fromisoformat(approval["approved_at"])
            text = f"写好了，{approved_at.astimezone():%H:%M} 你批准了"
        record_step(report, "write_diary", "done", text)
    except Exception:
        logger.error("[记忆整理] 记录日记验收时出错")


def record_periodic_result(report, kind, result):
    try:
        if result.status == "failed":
            report_failure(
                report,
                kind,
                {"error": result.error, "error_type": "periodic_generation_failed"},
            )
        elif result.status == "created":
            record_step(report, kind, "done", "写好了")
        elif result.status == "existing":
            record_step(report, kind, "skipped")
    except Exception:
        logger.error("[记忆整理] 记录周记或月记结果时出错")


def record_worker_result(report, kind, memory_day, outcome):
    if report is None:
        return
    try:
        status = outcome.get("worker_status")
        if outcome["status"] == "published":
            state, text = "done", "做好了"
            if kind == "layer2" and outcome.get("v1_transition") == "published":
                text = transition_success_text()
        elif status in {"existing", "already_current", "already_published"}:
            state, text = "done", "已有可用版本"
        elif status == "already_running":
            state, text = "pending", "另一个后台任务正在整理"
        elif status == "interrupted":
            state, text = "pending", "已暂停，等空闲后再整理"
        elif status == "no_publishable_content":
            state, text = "skipped", "暂无可写入个人背景的内容，下次会再检查"
        else:
            state, text = "skipped", "这次不用整理"
        record_step(report, kind, state, text, memory_day=memory_day)
    except Exception:
        logger.error("[记忆整理] 记录后台任务结果时出错")
