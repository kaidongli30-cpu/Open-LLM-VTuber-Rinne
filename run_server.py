import os
from pathlib import Path
from src.open_llm_vtuber.runtime_paths import (
    configure_model_environment,
    configured_runtime_root,
    missing_runtime_asr_files,
)

# Hugging Face reads environment variables during import, including indirect
# imports through WebSocketServer. Configure it before any third-party import.
if configured_runtime_root() is not None:
    configure_model_environment(Path(__file__).parent)

import sys
import atexit
import asyncio
import argparse
import subprocess
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from io import StringIO
import tomli
import uvicorn
from loguru import logger
from pydantic import ValidationError
from upgrade_codes.upgrade_manager import UpgradeManager

from src.open_llm_vtuber.server import WebSocketServer
from src.open_llm_vtuber.config_manager import (
    Config,
    ConfigSyntaxError,
    read_yaml,
    validate_config,
)
from src.open_llm_vtuber.rinne_renderer_profile import (
    MissingDefaultOutfit,
    RinneRuntimeOutfitController,
    apply_rinne_renderer_profile_to_config,
    prepare_rinne_renderer_startup,
)
from src.open_llm_vtuber.data_paths import (
    character_history_root,
    config_path as default_config_path,
    configured_data_root,
    logs_root,
    resolve_character_history_root,
)
from src.open_llm_vtuber.data_root import initialize_data_root
from src.open_llm_vtuber.config_merge import (
    clear_old_client_endpoints,
    fill_missing_settings_file,
    rename_default_user_file,
    replace_default_angry_reference,
    update_old_video_defaults,
)
from src.open_llm_vtuber.memory import memory_status_report as memory_report
from src.open_llm_vtuber.memory.memory_notification_locale import with_memory_notification_locales
from src.open_llm_vtuber.prompt_locale import format_memory_date, localized_text
from src.open_llm_vtuber.reply_language import normalize_reply_language, reply_language_from_conf
from src.open_llm_vtuber.memory.periodic_memory_worker import (
    launch_periodic_memory_worker,
)
from src.open_llm_vtuber.memory.startup_chat_history_archive import (
    archive_old_chat_history_on_startup,
)
from src.open_llm_vtuber.client_launch import (
    CLIENT_PROTOCOL_VERSION,
    client_stage,
    context_failure_event,
    diary_review_options,
    diary_review_positions,
    emit_client_event,
    is_client_launch,
    notify_diary_approved,
    resolve_memory_start_day,
    server_port_override,
)

if configured_runtime_root() is None:
    configure_model_environment(Path(__file__).parent)

upgrade_manager = UpgradeManager()


@dataclass
class RinneMemoryStartupOutcome:
    child_event_worker: object | None = None
    pending_child_event_days: tuple[date, ...] = ()
    layer2_worker: object | None = None
    recent_diary_worker: object | None = None
    periodic_memory_worker: object | None = None
    notifications: list[dict[str, object]] = field(default_factory=list)
    diary_ready_for_archive: bool = False
    status_report: memory_report.MemoryStatusReport | None = None


def _last_complete_memory_day(reference_time: datetime) -> datetime:
    """Return the diary day that fully ended before this backend start."""

    days_back = 2 if reference_time.hour < 3 else 1
    return reference_time - timedelta(days=days_back)


class _SkipDayBeforeFirstStart(Exception):
    """The latest complete day predates a new user's first client start."""


def _diary_missing_notification(
    memory_day, report=None, exception=None, *, reason: str | None = None
) -> dict[str, object]:
    """A sticky home-page notice: the last complete day ended without a diary."""

    result = {"error": "diary_missing"}
    notification = {
        "type": "memory-notification",
        "level": "error",
        "code": "diary_missing",
        **({"reason": reason} if reason else {}),
        "memory_day": memory_day.isoformat(),
        "sticky": True,
        "message": (
            f"昨日日记尚未产生，凛祢此时无{memory_day.month}月{memory_day.day}日的记忆"
        ),
        "description": memory_report.report_failure(
            report, "write_diary", result, exception=exception
        ),
    }
    def message(language):
        label = format_memory_date(memory_day, language)
        return localized_text(
            language, "",
            f"Yesterday's diary is still missing. Rinne does not have memories for {label} yet",
            f"昨日の日記がまだ作成されていないため、凜祢には{label}の記憶がまだありません",
        )

    return with_memory_notification_locales(
        notification, message=message,
        description=lambda language: memory_report.translate_failure(
            "write_diary", result, exception, language=language,
        ).description(language),
    )


def _startup_memory_error(report, kind, code, zh, en, ja):
    result = {"error": code}
    return with_memory_notification_locales(
        {
            "type": "memory-notification",
            "level": "error",
            "message": zh,
            "description": memory_report.report_failure(report, kind, result),
        },
        message=lambda language: localized_text(language, zh, en, ja),
        description=lambda language: memory_report.translate_failure(
            kind, result, language=language,
        ).description(language),
    )


def _memory_startup_stage(stage, language, *, memory_day=None, report=None):
    payload = {"memory_day": memory_day.isoformat()} if memory_day is not None else {}
    language = normalize_reply_language(language)
    if language != "zh":
        if memory_day is None:
            message = localized_text(language, "", "Preparing memories", "記憶を整理しています")
        else:
            day = format_memory_date(memory_day, language)
            message = localized_text(language, "", f"Checking the diary for {day}", f"{day}の日記を確認しています")
        payload["message"] = message
        if report is not None:
            payload["memory_status"] = report.ui_payload(language)
    client_stage(stage, **payload)


def prepare_rinne_memories_on_startup(
    reference_time: datetime | None = None,
    history_root: str | Path | None = None,
    generation_settings=None,
    layer2_generation_settings=None,
    config_path: str | Path | None = None,
    idle_event_minutes: int = 0,
    record_memory_status: bool = False,
    recent_diary_compaction_enabled: bool = True,
) -> RinneMemoryStartupOutcome:
    """Approve the startup diary and launch its background memory jobs."""

    config_path = default_config_path() if config_path is None else config_path
    language = reply_language_from_conf(config_path)

    import diary_generator
    from src.open_llm_vtuber.memory.long_term_archive import (
        load_today_messages,
        select_long_term_memories,
    )
    from src.open_llm_vtuber.memory.daily_child_events import (
        accept_manual_child_event_edits,
        daily_child_event_publication_status,
        launch_daily_child_event_worker,
    )
    from src.open_llm_vtuber.memory.child_event_v24 import writer_settings
    from src.open_llm_vtuber.memory.memory_llm_fallback import (
        load_memory_model_override,
    )
    from src.open_llm_vtuber.memory.diary_review import wait_for_diary_approval
    from src.open_llm_vtuber.memory.recent_diary_worker import (
        launch_recent_diary_worker,
    )
    from src.open_llm_vtuber.memory.scene_state import SceneStateStore
    from src.open_llm_vtuber.memory.layer2_runtime import (
        layer2_publication_status,
        launch_layer2_worker,
    )

    now = reference_time or datetime.now()
    event_writer = None
    if generation_settings is not None and generation_settings.enabled:
        event_writer = writer_settings(generation_settings, config_path)
    online_events = event_writer is not None and event_writer.llm_provider != "ollama_llm"
    queue_events = online_events or bool(idle_event_minutes)
    outcome = RinneMemoryStartupOutcome()
    history_root = resolve_character_history_root(history_root)
    last_complete_day = _last_complete_memory_day(now)
    report = outcome.status_report = (
        memory_report.start_report(now, last_complete_day.date())
        if record_memory_status
        else None
    )
    record = memory_report.record_step
    failed = memory_report.report_failure
    record(report, "write_diary", "pending", "在检查日记")
    # A brand-new user's first client start records its memory day; days
    # before it get no diary (no "you did not come yesterday" on day one).
    first_memory_day = resolve_memory_start_day(history_root, now)
    from src.open_llm_vtuber.memory.diary_sources import pending_chat_diary_days

    # Recover genuine older conversations before processing the latest day.
    # Empty intervening days are intentionally absent from this list.
    pending_days = pending_chat_diary_days(history_root, last_complete_day.date())
    # The client shows which diary of how many is waiting for approval.
    review_positions = diary_review_positions(
        history_root, [*pending_days, last_complete_day.date()], first_memory_day
    )
    for pending_day in pending_days:
        if first_memory_day is not None and pending_day < first_memory_day:
            logger.info(f"[记忆生成] {pending_day} 在第一次启动之前，不补写日记。")
            continue
        pending_path = history_root / "diaries" / f"diary_{pending_day}.txt"
        logger.info(f"[记忆生成] 补查旧聊天日记：{pending_day}")
        _memory_startup_stage("diary", language, memory_day=pending_day, report=report)
        try:
            diary_generator.generate_for_date(
                datetime.combine(pending_day, datetime.min.time())
            )
        except Exception as exc:
            logger.error(f"[记忆生成] {pending_day} 补写失败，保留原始聊天：{exc}")
            failed(
                report,
                "write_diary",
                {"error": "diary_missing"},
                exception=exc,
                memory_day=pending_day,
            )
            continue
        if pending_path.is_file() and pending_path.stat().st_size:
            pending_approval = wait_for_diary_approval(
                history_root,
                pending_day.isoformat(),
                pending_path,
                **diary_review_options(
                    pending_day.isoformat(),
                    pending_path,
                    kind="backfill",
                    position=review_positions.get(pending_day),
                ),
            )
            notify_diary_approved(pending_day.isoformat(), pending_approval or {})
            record(report, "write_diary", "done", "日记已写好", memory_day=pending_day)
        else:
            logger.warning(f"[记忆生成] {pending_day} 日记未生成，保留原始聊天")
            failed(
                report,
                "write_diary",
                {"error": "diary_missing"},
                memory_day=pending_day,
            )
    diary_path = (
        history_root
        / "diaries"
        / (f"diary_{last_complete_day.strftime('%Y-%m-%d')}.txt")
    )

    logger.info(f"[记忆生成] 检查上一完整记忆日：{last_complete_day:%Y-%m-%d}")
    skip_before_first_start = (
        first_memory_day is not None and last_complete_day.date() < first_memory_day
    )
    if not skip_before_first_start:
        _memory_startup_stage("diary", language, memory_day=last_complete_day.date(), report=report)
    try:
        if skip_before_first_start:
            raise _SkipDayBeforeFirstStart
        result = diary_generator.generate_for_date(last_complete_day)
        diary_reason = "missing_deepseek_key" if result == "missing_deepseek_key" else None
    except _SkipDayBeforeFirstStart:
        logger.info(
            f"[记忆生成] {last_complete_day:%Y-%m-%d} 在第一次启动之前，不写日记；"
            f"从 {first_memory_day} 开始记。"
        )
        record(report, "write_diary", "skipped", "首次开机前的日子不用写")
    except Exception as exc:
        logger.error(f"[记忆生成] 日记生成出现异常，暂停周记和月记：{exc}")
        outcome.notifications.append(
            _diary_missing_notification(last_complete_day.date(), report, exc)
        )
    else:
        if not diary_path.exists() or diary_path.stat().st_size == 0:
            logger.error(
                "[记忆生成] 上一完整记忆日的日记未成功生成，"
                "本次暂停周记和月记；后端仍会继续启动。"
            )
            outcome.notifications.append(
                _diary_missing_notification(last_complete_day.date(), report, reason=diary_reason)
            )
        else:
            record(report, "write_diary", "pending", "日记已写好，等你批准")
            approval = wait_for_diary_approval(
                history_root,
                last_complete_day.date().isoformat(),
                diary_path,
                **diary_review_options(
                    last_complete_day.date().isoformat(),
                    diary_path,
                    position=review_positions.get(last_complete_day.date()),
                ),
            )
            notify_diary_approved(last_complete_day.date().isoformat(), approval)
            logger.info(
                "[日记验收] 已确认可供后续记忆流程使用："
                f"{last_complete_day:%Y-%m-%d}，状态={approval['status']}"
            )
            outcome.diary_ready_for_archive = True
            memory_report.record_diary_approval(report, approval)
            if recent_diary_compaction_enabled and approval.get("status") in {
                "approved",
                "already_approved",
            }:
                try:
                    outcome.recent_diary_worker = launch_recent_diary_worker(
                        history_root, reference_time=now
                    )
                    if outcome.recent_diary_worker is not None:
                        record(report, "diary", "pending")
                except Exception as exc:
                    logger.warning(
                        "[近期日记压缩] 后台任务启动失败，继续使用完整日记：{}",
                        type(exc).__name__,
                    )
                    outcome.notifications.append(
                        _startup_memory_error(
                            report, "diary", "worker_launch_failed",
                            "近期日记整理启动失败", "Could not start recent diary processing",
                            "最近の日記の整理を開始できませんでした",
                        )
                    )
            if approval.get("status") == "changed_after_approval":
                logger.warning(
                    "[日记验收] 这份日记在上次 approve 后发生了手动修改；"
                    "本次按当前内容继续，不自动重建既有第二层或子事件。"
                )
            memory_day = last_complete_day.date().isoformat()
            try:
                # Scene detail is a current-day aid only.  Once the diary has
                # been accepted, discard that day's temporary change log while
                # retaining the compact current snapshot for ongoing scenes.
                SceneStateStore(history_root).discard_change_log(memory_day)
            except Exception as exc:
                logger.warning(f"[当前场景] 临时变更日志清理失败：{exc}")
            publication_status = daily_child_event_publication_status(
                memory_day, history_root
            )
            if publication_status == "current":
                record(report, "events", "done", "已有事件卡")
                logger.info(
                    f"[每日子事件] {memory_day} 事件已存在，"
                    "跳过整理；未调用事件生成模型。"
                )
            elif publication_status == "modified":
                try:
                    manifest = accept_manual_child_event_edits(memory_day, history_root)
                    record(report, "events", "done", "已接纳手改的事件卡")
                    logger.info(
                        f"[每日子事件] {memory_day} 已接纳人工修改，"
                        f"事件数={manifest['event_count']}；"
                        "已更新发布清单，未调用事件生成模型。"
                    )
                except Exception as exc:
                    logger.error(
                        f"[每日子事件] {memory_day} 的人工修改无法接纳：{exc}；"
                        "已保留现有文件，未调用事件生成模型。"
                    )
                    failed(report, "events", {"error_type": "PublicationConflict"})
            elif publication_status == "stale":
                logger.warning(
                    f"[每日子事件] {memory_day} 事件已存在，但日记已在事件"
                    "生成后修改；为避免自动覆盖，未启动事件生成模型。"
                )
                record(
                    report,
                    "events",
                    "done",
                    "已有事件卡；日记后来改过，事件卡没有跟着重写",
                )
            elif publication_status == "invalid":
                logger.error(
                    f"[每日子事件] {memory_day} 事件目录已存在，但发布清单或"
                    "事件文件不完整；为避免自动覆盖，未启动事件生成模型。"
                )
                failed(report, "events", {"error_type": "PublicationConflict"})
            elif generation_settings is not None and not generation_settings.enabled:
                record(report, "events", "skipped", "事件卡整理已关闭")
                logger.info(
                    f"[每日子事件] {memory_day} 尚未生成，但每日事件模型接口已禁用；"
                    "未启动模型。"
                )
            elif queue_events:
                if not online_events:
                    logger.info("[每日子事件] {} 等用户空闲时再整理", memory_day)
                elif load_memory_model_override("events", config_path) is not None:
                    logger.info(
                        "[每日子事件] {} 已排入后台整理：接口={}，模型={}",
                        memory_day,
                        event_writer.llm_provider,
                        event_writer.model,
                    )
            else:
                try:
                    launch_kwargs = {}
                    if generation_settings is not None:
                        launch_kwargs["config_path"] = config_path
                    child_event_worker = launch_daily_child_event_worker(
                        last_complete_day.date(), history_root, **launch_kwargs
                    )
                    outcome.child_event_worker = child_event_worker
                    record(report, "events", "pending")
                    if event_writer is None:
                        provider_label = "ollama_llm"
                        model_label = "mistral-small3.2:24b"
                    else:
                        provider_label = event_writer.llm_provider
                        model_label = event_writer.model
                    logger.info(
                        f"[每日子事件] {memory_day} 尚未生成，"
                        "已启动后台整理任务："
                        f"接口={provider_label}，模型={model_label}，"
                        f"PID={child_event_worker.process.pid}"
                    )
                except Exception as exc:
                    logger.error(
                        f"[每日子事件] 后台任务启动失败；不影响后端继续启动：{exc}"
                    )
                    outcome.notifications.append(
                        _startup_memory_error(
                            report, "events", "worker_launch_failed",
                            "昨日事件整理失败", "Could not process yesterday's events",
                            "昨日のイベントを整理できませんでした",
                        )
                    )
            if layer2_generation_settings is None:
                logger.info("[第二层记忆] 未提供运行配置，本次不启动个人背景更新。")
            elif not layer2_generation_settings.enabled:
                record(report, "layer2", "skipped", "个人背景更新已关闭")
                logger.info("[第二层记忆] 接口已禁用，本次不启动个人背景更新。")
            else:
                layer2_status = layer2_publication_status(memory_day, history_root)
                if layer2_status == "current":
                    record(report, "layer2", "done", "已是最新版本")
                    logger.info(
                        f"[第二层记忆] {memory_day} 个人背景已是当前版本，"
                        "跳过更新；未调用云端模型。"
                    )
                elif layer2_status == "stale":
                    logger.warning(
                        f"[第二层记忆] {memory_day} 的日记在个人背景发布后发生变化；"
                        "为避免覆盖，等待人工复核。"
                    )
                    record(
                        report,
                        "layer2",
                        "done",
                        "已有个人背景；日记后来改过，个人背景没有跟着重写",
                    )
                elif layer2_status == "invalid":
                    logger.error(
                        "[第二层记忆] 当前发布不完整或校验失败；"
                        "未启动更新，原始文件未被覆盖。"
                    )
                    outcome.notifications.append(
                        _startup_memory_error(
                            report, "layer2", "current_layer2_publication_invalid",
                            "个人背景状态异常", "The personal background is invalid",
                            "個人背景に問題があります",
                        )
                    )
                else:
                    try:
                        layer2_worker = launch_layer2_worker(
                            last_complete_day.date(),
                            history_root,
                            config_path=config_path,
                        )
                        outcome.layer2_worker = layer2_worker
                        record(report, "layer2", "pending")
                        from src.open_llm_vtuber.memory.memory_llm_fallback import (
                            load_memory_model_override,
                        )

                        layer2_model = load_memory_model_override("layer2", config_path)
                        if layer2_model is None:
                            layer2_provider = (
                                layer2_generation_settings.provider_config_name
                            )
                            layer2_model_name = layer2_generation_settings.model
                        else:
                            layer2_provider = f"记忆系统模型（{layer2_model.host}）"
                            layer2_model_name = layer2_model.model
                        logger.info(
                            f"[第二层记忆] 已启动 {memory_day} 后台更新："
                            f"接口配置={layer2_provider}，"
                            f"模型={layer2_model_name}，"
                            f"PID={layer2_worker.process.pid}"
                        )
                    except Exception as exc:
                        logger.error(
                            "[第二层记忆] 后台任务启动失败；"
                            f"继续使用上一份有效背景：{exc}"
                        )
                        outcome.notifications.append(
                            _startup_memory_error(
                                report, "layer2", "worker_launch_failed",
                                "个人背景更新启动失败", "Could not start the personal background update",
                                "個人背景の更新を開始できませんでした",
                            )
                        )
            try:
                outcome.periodic_memory_worker = launch_periodic_memory_worker(
                    now, history_root, report
                )
            except Exception as exc:
                logger.error("[周记、月记] 后台任务启动失败：{}", type(exc).__name__)
                for kind in ("weekly", "monthly"):
                    failed(report, kind, {"error": "worker_launch_failed"})

    if queue_events and (generation_settings is None or generation_settings.enabled):
        from src.open_llm_vtuber.memory.idle_child_events import approved_missing_days

        outcome.pending_child_event_days = approved_missing_days(
            history_root, last_complete_day.date()
        )
        if outcome.pending_child_event_days:
            if not online_events:
                logger.info(
                    "[每日子事件] 等空闲的日期：{}", outcome.pending_child_event_days
                )
            pending_text = (
                "正在整理事件卡"
                if online_events
                else f"等你离开电脑 {idle_event_minutes} 分钟后再写"
            )
            for pending_day in outcome.pending_child_event_days:
                record(
                    report,
                    "events",
                    "pending",
                    pending_text,
                    memory_day=pending_day,
                )

    selection = select_long_term_memories(history_root)
    today_messages = load_today_messages(history_root, now)
    logger.info(
        "[长期记忆可用] "
        f"{len(selection.monthly_entries)} 篇月记 + "
        f"{len(selection.weekly_entries)} 篇周记 + "
        f"{len(selection.diary_entries)} 篇日记 + "
        f"今日 {len(today_messages)} 条消息"
    )
    for warning in selection.diagnostics.warnings:
        logger.warning(f"[长期记忆] {warning}")
    return outcome


def prepare_recent_diary_context_on_startup(
    reference_time: datetime | None = None,
    history_root: str | Path | None = None,
    *,
    failure_result: dict | None = None,
    recent_diary_compaction_enabled: bool = True,
) -> object | None:
    """Publish a compact view of the last approved diary, or safely fall back."""

    if not recent_diary_compaction_enabled:
        return None

    from src.open_llm_vtuber.memory.diary_review import (
        diary_approval_status,
        load_matching_approval,
        sha256_file,
    )
    from src.open_llm_vtuber.memory.memory_llm_fallback import (
        apply_memory_model_override,
        is_deepseek_endpoint,
    )
    from src.open_llm_vtuber.memory.recent_diary_compaction import (
        ManualCompactionEditError,
        RecentDiaryCompactionError,
        load_matching_compaction,
        publication_paths,
        request_compaction,
    )
    from src.open_llm_vtuber.memory.recent_diary_worker import (
        publish_recent_diary_compaction,
    )

    now = reference_time or datetime.now()
    root = resolve_character_history_root(history_root)
    memory_day = _last_complete_memory_day(now).date().isoformat()
    diary_path = root / "diaries" / f"diary_{memory_day}.txt"

    def capture_failure(code=None, exception=None):
        if failure_result is not None:
            if code is not None:
                failure_result["error"] = code
            memory_report.add_failure_details("diary", failure_result, exception)

    if not diary_path.is_file() or not diary_path.stat().st_size:
        capture_failure("diary_missing_or_empty")
        return None
    approval_status = diary_approval_status(root, memory_day, diary_path)
    if approval_status != "approved":
        logger.warning(
            f"[近期日记压缩] {memory_day} 状态={approval_status}，"
            "不自动生成；本轮回退读取完整日记。"
        )
        capture_failure("not_approved")
        return None
    try:
        existing = load_matching_compaction(root, diary_path, memory_day)
    except ManualCompactionEditError as exc:
        logger.warning(
            f"[近期日记压缩] {memory_day} 的人工修改格式无效：{type(exc).__name__}；"
            "已保留文件，不调用模型覆盖。"
        )
        capture_failure(exception=exc)
        return None
    if existing is not None:
        logger.info(
            f"[近期日记压缩] {memory_day} 已存在且与日记匹配，"
            f"{existing.source_character_count}→{existing.summary_character_count} 字符。"
        )
        return existing
    if any(path.exists() for path in publication_paths(root, memory_day)):
        logger.warning(
            f"[近期日记压缩] {memory_day} 已有成果与源不匹配或不完整；"
            "保留文件，不调用模型覆盖。"
        )
        capture_failure("compaction_existing_conflict")
        return None
    try:
        import diary_generator

        source_sha256 = sha256_file(diary_path)
        diary_text = diary_path.read_text(encoding="utf-8").strip()
        if (
            sha256_file(diary_path) != source_sha256
            or load_matching_approval(root, memory_day, diary_path) is None
        ):
            capture_failure("approved_source_changed")
            return None
        # Its own memory model if one is set, otherwise the diary's model.
        settings = apply_memory_model_override(
            "compaction", diary_generator.effective_llm_settings()
        )
        if failure_result is not None:
            failure_result["provider"] = (
                "deepseek_llm"
                if is_deepseek_endpoint(settings.model, settings.api_url)
                else "model_service"
            )
        compaction = request_compaction(
            memory_day=memory_day,
            diary_text=diary_text,
            api_key=settings.api_key,
            api_url=settings.api_url,
            model=settings.model,
            proxy_url=settings.proxy_url,
            max_attempts=3,
        )
        publish_recent_diary_compaction(
            root, diary_path, compaction, source_sha256=source_sha256
        )
    except (OSError, UnicodeError, RecentDiaryCompactionError) as exc:
        logger.warning(
            f"[近期日记压缩] {memory_day} 生成或校验失败：{type(exc).__name__}；"
            "本轮回退读取完整日记。"
        )
        capture_failure(exception=exc)
        return None
    logger.info(
        f"[近期日记压缩] {memory_day} 已发布："
        f"{compaction.source_character_count}→"
        f"{compaction.summary_character_count} 字符，"
        f"耗时 {compaction.elapsed_seconds:.1f} 秒。"
    )
    return compaction


def get_version() -> str:
    with open("pyproject.toml", "rb") as f:
        pyproject = tomli.load(f)
    return pyproject["project"]["version"]


def init_logger(console_log_level: str = "INFO") -> None:
    logger.remove()
    # Console output
    logger.add(
        sys.stderr,
        level=console_log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | {message}",
        colorize=True,
        # Error reports must not print variable values: some of them are keys.
        diagnose=False,
    )

    # File output
    logger.add(
        (logs_root() / "debug_{time:YYYY-MM-DD}.log").as_posix(),
        rotation="10 MB",
        retention="30 days",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message} | {extra}",
        backtrace=True,
        diagnose=False,
    )


def fill_new_settings_for_client() -> None:
    """A zero-install conf.yaml outlives releases; add the keys it lacks (MON-268)."""

    factory = Path(__file__).parent / "conf.yaml"
    try:
        if rename_default_user_file(default_config_path(), factory):
            logger.info(
                "[配置] conf.yaml 里的用户名还是旧的默认值 human，已改成「用户」；"
                "改之前的文件备份在 conf_backups。"
            )
    except Exception as exc:
        logger.warning(
            "[配置] 用户名没能改成「用户」（{}），沿用原来的设置。",
            type(exc).__name__,
        )
    try:
        if clear_old_client_endpoints(default_config_path()):
            logger.info("[配置] 已更新旧出厂的接口默认设置；改之前的文件备份在 conf_backups。")
    except Exception as exc:
        logger.warning("[配置] 没能更新旧出厂的接口默认设置（{}），沿用原来的设置。", type(exc).__name__)
    try:
        if update_old_video_defaults(default_config_path()):
            logger.info("[配置] 已更新看视频和陪看的旧出厂设置；改之前的文件备份在 conf_backups。")
    except Exception as exc:
        logger.warning("[配置] 没能更新看视频和陪看的旧出厂设置（{}），沿用原来的设置。", type(exc).__name__)
    try:
        if replace_default_angry_reference(default_config_path(), factory):
            logger.info("[配置] 已更新出厂的生气参考音；改之前的文件备份在 conf_backups。")
    except Exception as exc:
        logger.warning("[配置] 没能更新出厂的生气参考音（{}），沿用原来的设置。", type(exc).__name__)
    try:
        added = fill_missing_settings_file(default_config_path(), factory)
    except Exception as exc:
        logger.warning(
            "[配置] 新版本的设置项没能补进 conf.yaml（{}），沿用原来的设置。",
            type(exc).__name__,
        )
        return
    if added:
        logger.info(
            "[配置] 已把新版本增加的 {} 项设置补进 conf.yaml；原来填的不变，"
            "改之前的文件备份在 conf_backups。",
            len(added),
        )
        logger.debug("[配置] 补入: {}", ", ".join(added))


def check_frontend_submodule(lang=None):
    """
    Check if the frontend submodule is initialized. If not, attempt to initialize it.
    If initialization fails, log an error message.
    """
    if lang is None:
        lang = upgrade_manager.lang

    frontend_path = Path(__file__).parent / "frontend" / "index.html"
    if not frontend_path.exists():
        if lang == "zh":
            logger.warning("未找到前端子模块，正在尝试初始化子模块...")
        else:
            logger.warning(
                "Frontend submodule not found, attempting to initialize submodules..."
            )

        try:
            subprocess.run(
                ["git", "submodule", "update", "--init", "--recursive"], check=True
            )
            if frontend_path.exists():
                if lang == "zh":
                    logger.info("👍 前端子模块（和其他子模块）初始化成功。")
                else:
                    logger.info(
                        "👍 Frontend submodule (and other submodules) initialized successfully."
                    )
            else:
                if lang == "zh":
                    logger.critical(
                        '子模块初始化失败。\n你之后可能会在浏览器中看到 {{"detail":"Not Found"}} 的错误提示。请检查我们的快速入门指南和常见问题页面以获取更多信息。'
                    )
                    logger.error(
                        "初始化子模块后，前端文件仍然缺失。\n"
                        + "你是否手动更改或删除了 `frontend` 文件夹？\n"
                        + "它是一个 Git 子模块 - 你不应该直接修改它。\n"
                        + "如果你这样做了，请使用 `git restore frontend` 丢弃你的更改，然后再试一次。\n"
                    )
                else:
                    logger.critical(
                        'Failed to initialize submodules. \nYou might see {{"detail":"Not Found"}} in your browser. Please check our quick start guide and common issues page from our documentation.'
                    )
                    logger.error(
                        "Frontend files are still missing after submodule initialization.\n"
                        + "Did you manually change or delete the `frontend` folder?  \n"
                        + "It's a Git submodule — you shouldn't modify it directly.  \n"
                        + "If you did, discard your changes with `git restore frontend`, then try again.\n"
                    )
        except Exception as e:
            if lang == "zh":
                logger.critical(
                    f'初始化子模块失败: {e}。\n怀疑你跟 GitHub 之间有网络问题。你之后可能会在浏览器中看到 {{"detail":"Not Found"}} 的错误提示。请检查我们的快速入门指南和常见问题页面以获取更多信息。\n'
                )
            else:
                logger.critical(
                    f'Failed to initialize submodules: {e}. \nYou might see {{"detail":"Not Found"}} in your browser. Please check our quick start guide and common issues page from our documentation.\n'
                )


def parse_args():
    parser = argparse.ArgumentParser(description="Open-LLM-VTuber Server")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument(
        "--hf_mirror", action="store_true", help="Use Hugging Face mirror"
    )
    return parser.parse_args()


def sync_startup_config() -> None:
    data_root = configured_data_root()
    if data_root is None or (data_root / "conf.yaml").exists():
        upgrade_manager.sync_user_config()
        return

    # Recreate missing installed settings from the program bundled with this version.
    program_root = Path(__file__).resolve().parent
    initialize_data_root(
        data_root, program_root / "conf.yaml", StringIO(), program_root=program_root
    )


def _exit_with_error(_: BaseException) -> None:
    """The error is already logged; a failed start must not end like a normal stop."""

    sys.exit(1)


@logger.catch(onerror=_exit_with_error)
def run(console_log_level: str):
    init_logger(console_log_level)
    logger.info(f"Open-LLM-VTuber, version v{get_version()}")
    client_launch = is_client_launch()
    emit_client_event(
        "hello",
        protocol=CLIENT_PROTOCOL_VERSION,
        pid=os.getpid(),
        version=get_version(),
    )

    # Get selected language
    lang = upgrade_manager.lang

    # Check if the frontend submodule is initialized. The desktop client ships
    # its own interface and never needs git here.
    if client_launch:
        logger.info("[客户端启动] 由桌面客户端启动，跳过前端子模块检查。")
    else:
        check_frontend_submodule(lang)

    try:
        sync_startup_config()
    except Exception as e:
        logger.error(f"Error syncing user config: {e}")

    if client_launch:
        fill_new_settings_for_client()

    atexit.register(WebSocketServer.clean_cache)

    # Load configurations from yaml file. Rinne's renderer selection is applied
    # in memory; the user's conf.yaml remains untouched.
    try:
        config_data = read_yaml(str(default_config_path()))
    except ConfigSyntaxError as exc:
        if exc.line:
            logger.error("[配置] conf.yaml 第 {} 行附近写得不对，没法启动。", exc.line)
        else:
            logger.error("[配置] conf.yaml 写得不对，没法启动。")
        # An empty piece means no line is known; the client words it without one.
        emit_client_event("fatal", reason="config_syntax", piece=str(exc.line or ""))
        sys.exit(1)
    rinne_outfit_controller = None
    if (config_data.get("character_config") or {}).get("conf_uid") == "rinne_01":
        try:
            renderer_startup = prepare_rinne_renderer_startup(
                Path(__file__).parent,
                interactive=False,
            )
        except MissingDefaultOutfit as exc:
            logger.error("[大件检查] {}", exc)
            emit_client_event(
                "fatal",
                reason="runtime_piece_missing",
                piece="outfit-mp-summer-uniform",
            )
            sys.exit(3)
        if renderer_startup.profile.renderer == "rinne":
            rinne_outfit_controller = RinneRuntimeOutfitController(
                Path(__file__).parent,
                config_data,
                renderer_startup,
            )
        if all(
            os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}
            for name in (
                "RINNE_HEADLESS_PRIVATE_BRIDGE",
                "RINNE_PRIVATE_BRIDGE_ENABLED",
            )
        ):
            from src.open_llm_vtuber.rinne_renderer_profile import (
                apply_qq_text_persona_to_config,
            )

            config_data = apply_qq_text_persona_to_config(config_data)
        else:
            config_data = apply_rinne_renderer_profile_to_config(
                config_data, renderer_startup.profile
            )
        logger.info(f"Rinne renderer selected: {renderer_startup.profile.menu_label}")
    try:
        config: Config = validate_config(config_data)
    except ValidationError as exc:
        # Names of the settings only: their values can be keys.
        section = ".".join(str(part) for part in exc.errors()[0]["loc"])
        logger.error("[配置] conf.yaml 里的 {} 写得不对，没法启动。", section or "内容")
        if section:
            emit_client_event("fatal", reason="config_invalid", piece=section)
        sys.exit(1)
    missing_asr = missing_runtime_asr_files(config.character_config.asr_config)
    if missing_asr:
        for missing_path in missing_asr:
            logger.error("[大件检查] 缺少语音识别文件：{}", missing_path)
        emit_client_event("fatal", reason="runtime_piece_missing", piece="asr")
        sys.exit(3)

    server_config = config.system_config
    headless_private_bridge = os.environ.get(
        "RINNE_HEADLESS_PRIVATE_BRIDGE", ""
    ).strip().lower() in {"1", "true", "yes", "on"}
    server_host = server_config.host
    server_port = server_config.port
    if headless_private_bridge:
        server_host = "127.0.0.1"
        raw_private_port = os.environ.get(
            "RINNE_HEADLESS_PRIVATE_BRIDGE_PORT", "12394"
        ).strip()
        try:
            server_port = int(raw_private_port)
        except ValueError:
            logger.error("RINNE_HEADLESS_PRIVATE_BRIDGE_PORT 必须是整数")
            sys.exit(1)
        if not 1 <= server_port <= 65535:
            logger.error("RINNE_HEADLESS_PRIVATE_BRIDGE_PORT 超出有效端口范围")
            sys.exit(1)
    else:
        try:
            client_port = server_port_override()
        except ValueError as exc:
            logger.error(f"[客户端启动] {exc}")
            sys.exit(1)
        if client_port is not None:
            server_port = client_port
            logger.info(f"[客户端启动] 使用客户端选定的端口：{server_port}")

    memory_startup = RinneMemoryStartupOutcome()
    if config.character_config.conf_uid == "rinne_01":
        history_root = character_history_root(config.character_config.conf_uid)
        logger.info(f"[数据目录] 聊天与记忆目录：{history_root.resolve()}")
        if headless_private_bridge:
            logger.info("[QQ桥接] 使用本实例既有记忆，跳过重复的日记与记忆生成任务")
        else:
            language = getattr(config.character_config, "reply_language", "zh")
            if language == "zh":
                client_stage("memories")
            else:
                _memory_startup_stage("memories", language)
            agent = (
                config.character_config.agent_config.agent_settings.basic_memory_agent
            )
            retrieval = agent.long_term_memory_retrieval if agent is not None else None
            memory_startup = prepare_rinne_memories_on_startup(
                history_root=history_root,
                generation_settings=config.character_config.daily_child_event_generation,
                layer2_generation_settings=config.character_config.layer2_memory_generation,
                config_path=default_config_path(),
                idle_event_minutes=getattr(
                    config.character_config.daily_child_event_generation,
                    "wait_for_idle_minutes",
                    20,
                ),
                record_memory_status=True,
                recent_diary_compaction_enabled=getattr(
                    retrieval, "recent_diary_compaction_enabled", True
                ),
            )
            if memory_startup.diary_ready_for_archive:
                try:
                    archive_old_chat_history_on_startup(history_root)
                except Exception as exc:
                    logger.error(
                        "[chat archive] startup archive failed; continuing server startup: {}",
                        exc,
                    )
            else:
                logger.warning(
                    "[chat archive] diary was not generated and approved; "
                    "keeping source JSON files for the next retry"
                )

    if server_config.enable_proxy:
        logger.info("Proxy mode enabled - /proxy-ws endpoint will be available")

    # Initialize the WebSocket server (synchronous part)
    status_report = getattr(memory_startup, "status_report", None)
    language = getattr(config.character_config, "reply_language", "zh")
    if status_report is None or language == "zh":
        client_stage("models")
    else:
        client_stage("models", memory_status=status_report.ui_payload(language))
    server = WebSocketServer(
        config=config,
        rinne_outfit_controller=rinne_outfit_controller,
    )
    server._memory_status_report = status_report
    if getattr(memory_startup, "periodic_memory_worker", None) is not None:
        server._periodic_memory_worker = memory_startup.periodic_memory_worker
    if memory_startup.child_event_worker is not None:
        server.watch_child_event_worker(memory_startup.child_event_worker)
    hint_day = None
    if config.character_config.conf_uid == "rinne_01" and not headless_private_bridge:
        character = config.character_config
        agent = character.agent_config.agent_settings.basic_memory_agent
        retrieval = agent.long_term_memory_retrieval if agent is not None else None
        if (
            character.daily_child_event_generation.enabled
            and retrieval is not None
            and retrieval.enabled
            and retrieval.flash_recall_enabled
        ):
            hint_day = _last_complete_memory_day(datetime.now()).date()
    if memory_startup.pending_child_event_days or hint_day is not None:
        server.watch_idle_child_events(
            memory_startup.pending_child_event_days,
            history_root,
            default_config_path(),
            hint_day=hint_day,
        )
    if memory_startup.layer2_worker is not None:
        server.watch_layer2_worker(memory_startup.layer2_worker)
    if memory_startup.recent_diary_worker is not None:
        server.watch_recent_diary_worker(memory_startup.recent_diary_worker)
    for notification in memory_startup.notifications:
        server.queue_system_notification(notification)

    # Perform asynchronous initialization (loading context, etc.)
    logger.info("Initializing server context...")
    client_stage("context")
    try:
        asyncio.run(server.initialize())
        logger.info("Server context initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize server context: {e}")
        # Tell the client which part did not start, so it can say what to do.
        emit_client_event("fatal", **context_failure_event(e))
        sys.exit(1)  # Exit if initialization fails

    # Run the Uvicorn server
    logger.info(f"Starting server on {server_host}:{server_port}")
    emit_client_event("listening", host=server_host, port=server_port)
    uvicorn.run(
        app=server.app,
        host=server_host,
        port=server_port,
        log_level=console_log_level.lower(),
    )


if __name__ == "__main__":
    args = parse_args()
    console_log_level = "DEBUG" if args.verbose else "INFO"
    if args.verbose:
        logger.info("Running in verbose mode")
    else:
        logger.info(
            "Running in standard mode. For detailed debug logs, use: uv run run_server.py --verbose"
        )
    if args.hf_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    run(console_log_level=console_log_level)
