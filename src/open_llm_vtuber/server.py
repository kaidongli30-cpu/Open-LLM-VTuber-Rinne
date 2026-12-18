"""
Open-LLM-VTuber Server
========================
This module contains the WebSocket server for Open-LLM-VTuber, which handles
the WebSocket connections, serves static files, and manages the web tool.
It uses FastAPI for the server and Starlette for static file serving.
"""

import asyncio
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import Future
from datetime import date, datetime, timezone
from pathlib import Path
from queue import Empty
from threading import Lock

from fastapi import FastAPI
from loguru import logger
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import Response
from starlette.staticfiles import StaticFiles as StarletteStaticFiles

from .routes import (
    init_app_info_routes,
    init_client_ws_route,
    init_webtool_routes,
    init_proxy_route,
    init_library_routes,
)
from .service_context import ServiceContext
from .config_manager.utils import Config
from .background_catalog import load_background_catalog
from .websocket_handler import WebSocketHandler
from .usage_today import get_usage_meter
from .settings_api import SettingsAPI
from .client_files_api import ClientFilesAPI
from .memory import memory_status_report as memory_report
from .memory.memory_notification_locale import (
    localize_memory_notification,
    with_memory_notification_locales,
)
from .prompt_locale import format_memory_date, localized_text
from .memory.daily_child_event_providers import load_daily_child_event_settings
from .memory.daily_child_events import ChildEventWorkerLaunch, default_work_root
from .memory.idle_child_events import IdleChildEventWorker, stop_child_event_worker
from .memory.layer2_runtime import Layer2WorkerLaunch
from .memory.periodic_memory_worker import PeriodicMemoryWorker
from .memory.recent_diary_worker import RecentDiaryWorkerLaunch
from .data_paths import character_history_root, config_path
from .watch_together.settings import WatchSettings
from .rinne_renderer_profile import RinneRuntimeOutfitController
from .memory.live_retrieval import (
    LiveMemoryRetrievalService,
    live_retrieval_settings_from_config,
)
from .agent_runtime.private_bridge import (
    PrivateBridgeConfig,
    PrivateBridgeConfigurationError,
    PrivateChannelBridge,
)
from .private_bridge_routes import init_private_bridge_routes
from .agent_runtime import (
    AgentChannel,
    ChannelIdentityPolicy,
    ConversationTurnCoordinator,
    InMemoryReminderScheduler,
    ProactiveCategory,
    ProactiveDeliveryReceipt,
    ProactiveMessageDispatcher,
    ProactiveMessageGate,
    ProactiveRuntimeConfig,
    QQChannelAdapter,
    QQChannelConfig,
    ReadOnlyRemoteApprovalBroker,
    RinneTextTurnProcessor,
    ScheduledReminder,
    task_completion_request,
)


# Create a custom StaticFiles class that adds CORS headers
class CORSStaticFiles(StarletteStaticFiles):
    """
    Static files handler that adds CORS headers to all responses.
    Needed because Starlette StaticFiles might bypass standard middleware.
    """

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "*"
        if path.endswith(".js"):
            response.headers["Content-Type"] = "application/javascript"
        # 对 index.html 禁用缓存
        if path in ("", "index.html"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
            response.headers["Pragma"] = "no-cache"
        return response


class BackgroundStaticFiles(CORSStaticFiles):
    """Keep saved background URLs working when a local catalog replaces images."""

    async def get_response(self, path: str, scope):
        catalog = load_background_catalog(self.directory)
        if catalog is not None:
            path = catalog.aliases.get(path, path)
        response = await super().get_response(path, scope)
        if catalog is not None:
            response.headers["Cache-Control"] = "no-cache"
        return response


class AvatarStaticFiles(CORSStaticFiles):
    """
    Avatar files handler with security restrictions and CORS headers
    """

    async def get_response(self, path: str, scope):
        allowed_extensions = (".jpg", ".jpeg", ".png", ".gif", ".svg")
        if not any(path.lower().endswith(ext) for ext in allowed_extensions):
            return Response("Forbidden file type", status_code=403)
        response = await super().get_response(path, scope)
        return response


class _BackgroundRetrievalService:
    """Clone immediately; wait for shared models only inside retrieval threads."""

    def __init__(self, factory, shared=None):
        self._factory = factory
        self._shared = shared or self
        self._session_service = None
        self._session_lock = Lock()
        if shared is None:
            self.future = Future()
            self._retry_lock = Lock()
            self._retry_service = None

    def clone_for_session(self):
        return type(self)(self._factory, self._shared)

    async def wait_ready(self):
        """Wait outside the retrieval budget; callers cannot cancel shared work."""
        await asyncio.shield(asyncio.wrap_future(self._shared.future))
        # Also complete any on-demand constructor retry outside that budget.
        await asyncio.to_thread(self._get_session_service)

    @property
    def is_ready(self) -> bool:
        """Allow health snapshots to distinguish a pending proxy without waiting."""
        shared = self._shared
        return shared._retry_service is not None or (
            shared.future.done()
            and not shared.future.cancelled()
            and shared.future.result() is not None
        )

    def initialize_and_warm(self):
        service = self._factory()
        if self.future.cancelled():
            return None
        service.warm_runtime()
        return service

    def _get_session_service(self):
        with self._session_lock:
            if self._session_service is None:
                shared = self._shared
                service = shared.future.result()
                if service is None:
                    # Preserve the existing on-demand retry after warmup failure,
                    # while concurrent sessions share one successful factory.
                    with shared._retry_lock:
                        if shared._retry_service is None:
                            shared._retry_service = shared._factory()
                        service = shared._retry_service
                self._session_service = service.clone_for_session()
            return self._session_service

    def retrieve_from_cloud_request(self, *args, **kwargs):
        return self._get_session_service().retrieve_from_cloud_request(*args, **kwargs)

    def retrieve_detail_from_seed(self, *args, **kwargs):
        return self._get_session_service().retrieve_detail_from_seed(*args, **kwargs)


class WebSocketServer:
    """
    API server for Open-LLM-VTuber. This contains the websocket endpoint for the client, hosts the web tool, and serves static files.

    Creates and configures a FastAPI app, registers all routes
    (WebSocket, web tools, proxy) and mounts static assets with CORS.

    Args:
        config (Config): Application configuration containing system settings.
        default_context_cache (ServiceContext, optional):
            Pre‑initialized service context for sessions' service context to reference to.
            **If omitted, `initialize()` method needs to be called to load service context.**

    Notes:
        - If default_context_cache is omitted, call `await initialize()` to load service context cache.
        - Use `clean_cache()` to clear and recreate the local cache directory.
    """

    def __init__(
        self,
        config: Config,
        default_context_cache: ServiceContext = None,
        rinne_outfit_controller: RinneRuntimeOutfitController | None = None,
    ):
        self.app = FastAPI(title="Open-LLM-VTuber Server")  # Added title for clarity
        self.config = config
        self._settings_api = SettingsAPI.at_startup(
            enable_proxy=bool(config.system_config.enable_proxy)
        )
        # Desktop and headless QQ both construct this server after loading conf.
        self._usage_meter = get_usage_meter()
        self._usage_meter.configure(config)
        self.default_context_cache = (
            default_context_cache or ServiceContext()
        )  # Use provided context or initialize a new empty one waiting to be loaded
        self._client_files_api = ClientFilesAPI(
            running_jobs=self._running_memory_jobs,
            enable_proxy=bool(config.system_config.enable_proxy),
        )
        self.ws_handler = WebSocketHandler(
            self.default_context_cache,
            rinne_outfit_controller=rinne_outfit_controller,
            settings_api=self._settings_api,
            client_files_api=self._client_files_api,
        )
        self._child_event_worker_launches: list[ChildEventWorkerLaunch] = []
        self._idle_child_events: IdleChildEventWorker | None = None
        self._idle_child_event_task: asyncio.Task | None = None
        self._stopping_child_events = False
        self._layer2_worker_launches: list[Layer2WorkerLaunch] = []
        self._recent_diary_worker_launches: list[RecentDiaryWorkerLaunch] = []
        self._background_tasks: set[asyncio.Task] = set()
        self._retrieval_warmup_task: asyncio.Task | None = None
        self._retrieval_warmup_context: ServiceContext | None = None
        self._retrieval_warmup_config = None
        self._retrieval_warmup_proxy: _BackgroundRetrievalService | None = None
        self._media_naming_task: asyncio.Task | None = None
        self._channel_turn_coordinator = ConversationTurnCoordinator()
        self._private_bridge: PrivateChannelBridge | None = None
        self._qq_adapter: QQChannelAdapter | None = None
        self._qq_context: ServiceContext | None = None
        self._qq_read_only_approval_broker: ReadOnlyRemoteApprovalBroker | None = None
        self._qq_proactive_config: ProactiveRuntimeConfig | None = None
        self._qq_proactive_gate: ProactiveMessageGate | None = None
        self._qq_proactive_dispatcher: ProactiveMessageDispatcher | None = None
        self._qq_reminder_scheduler: InMemoryReminderScheduler | None = None
        self._qq_reminder_task: asyncio.Task | None = None
        self._pending_qq_task_notifications: list[tuple[str, dict]] = []
        try:
            private_bridge_config = PrivateBridgeConfig.from_environment()
        except PrivateBridgeConfigurationError as exc:
            logger.error("[私人QQ桥接] 配置无效，桥接保持关闭：{}", type(exc).__name__)
        else:
            if private_bridge_config.enabled:
                self._private_bridge = PrivateChannelBridge(
                    config=private_bridge_config,
                    context_factory=self.ws_handler.create_text_channel_context,
                    coordinator=self._channel_turn_coordinator,
                    context_refresher=self.ws_handler.refresh_text_channel_memory,
                )
                self.app.include_router(
                    init_private_bridge_routes(self._private_bridge)
                )
        self.app.add_event_handler("startup", self._start_usage_today)
        self.app.add_event_handler("shutdown", self._stop_child_event_workers)
        self.app.add_event_handler("startup", self._start_retrieval_warmup)
        self.app.add_event_handler("shutdown", self._stop_retrieval_warmup)
        self.app.add_event_handler("startup", self._start_media_naming)
        self.app.add_event_handler("shutdown", self._stop_media_naming)
        self.app.add_event_handler("startup", self._start_private_bridge)
        self.app.add_event_handler("startup", self._start_qq_channel)
        self.app.add_event_handler("startup", self._start_child_event_worker_monitors)
        self.app.add_event_handler("shutdown", self._stop_qq_channel)
        self.app.add_event_handler("shutdown", self._stop_private_bridge)
        self.app.add_event_handler("shutdown", self._stop_usage_today)
        # It will be populated during the initialize method call

        # Add global CORS middleware
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # Include routes, passing the context instance
        # The context will be populated during the initialize step
        self.app.include_router(
            init_client_ws_route(
                default_context_cache=self.default_context_cache,
                ws_handler=self.ws_handler,
            ),
        )
        self.app.include_router(
            init_webtool_routes(default_context_cache=self.default_context_cache),
        )
        self.app.include_router(init_library_routes())
        self.app.include_router(init_app_info_routes())

        # Initialize and include proxy routes if proxy is enabled
        system_config = config.system_config
        if hasattr(system_config, "enable_proxy") and system_config.enable_proxy:
            # Construct the server URL for the proxy
            host = system_config.host
            port = system_config.port
            server_url = f"ws://{host}:{port}/client-ws"
            self.app.include_router(
                init_proxy_route(server_url=server_url),
            )

        # Mount cache directory first (to ensure audio file access)
        from .data_paths import cache_root

        cache_directory = cache_root()
        cache_directory.mkdir(parents=True, exist_ok=True)
        self.app.mount(
            "/cache",
            CORSStaticFiles(directory=str(cache_directory)),
            name="cache",
        )

        # Mount static files with CORS-enabled handlers
        self.app.mount(
            "/live2d-models",
            CORSStaticFiles(directory="live2d-models"),
            name="live2d-models",
        )
        self.app.mount(
            "/bg",
            BackgroundStaticFiles(directory="backgrounds"),
            name="backgrounds",
        )
        self.app.mount(
            "/avatars",
            AvatarStaticFiles(directory="avatars"),
            name="avatars",
        )

        # Mount web tool directory separately from frontend
        self.app.mount(
            "/web-tool",
            CORSStaticFiles(directory="web_tool", html=True),
            name="web_tool",
        )

        # Mount main frontend last (as catch-all)
        self.app.mount(
            "/",
            CORSStaticFiles(directory="frontend", html=True),
            name="frontend",
        )

    async def _start_usage_today(self) -> None:
        await self._usage_meter.start()

    async def _start_media_naming(self) -> None:
        if os.name != "nt" or not self.config.media_naming.enabled:
            return
        from .file_library import get_library_root
        from .media_naming.worker import NamingWorker, translation_settings

        worker = NamingWorker(
            get_library_root(),
            [character_history_root(self.config.character_config.conf_uid)],
            self.config.media_naming,
            translator=translation_settings(self.config),
        )
        self._media_naming_task = asyncio.create_task(worker.run())

    async def _stop_media_naming(self) -> None:
        task = self._media_naming_task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self._media_naming_task = None

    async def _stop_usage_today(self) -> None:
        await self._usage_meter.stop()

    def watch_child_event_worker(self, launch: ChildEventWorkerLaunch) -> None:
        """Arrange for one launched daily worker to notify the desktop UI."""

        self._child_event_worker_launches.append(launch)

    def watch_idle_child_events(
        self,
        days: tuple[date, ...],
        history: Path,
        config: Path,
        *,
        hint_day: date | None = None,
    ) -> None:
        agent_config = self.config.character_config.agent_config
        watch = WatchSettings.from_config(getattr(agent_config, "watch_together", None))
        self._idle_child_events = IdleChildEventWorker(
            days,
            history,
            default_work_root(),
            config,
            load_daily_child_event_settings(config),
            self._announce_child_event_start,
            self._monitor_child_event_worker,
            self._report_child_event_launch_error,
            watch_enabled=watch.enabled,
            hint_day=hint_day,
            event_writer_busy=lambda: any(
                launch.process.poll() is None
                for launch in self._child_event_worker_launches
            ),
            on_backfill_progress=(
                self._record_hint_backfill_progress if hint_day is not None else None
            ),
        )

    def _record_hint_backfill_progress(self, text: str) -> None:
        memory_report.record_hint_backfill_progress(
            getattr(self, "_memory_status_report", None), text
        )

    def _announce_child_event_start(self, launch: ChildEventWorkerLaunch) -> None:
        day = date.fromisoformat(launch.memory_day)

        def message(language):
            label = format_memory_date(day, language)
            return localized_text(
                language, f"开始整理{label}的事件",
                f"Starting event processing for {label}", f"{label}のイベントの整理を開始します",
            )

        task = asyncio.create_task(
            self.ws_handler.publish_system_notification(
                with_memory_notification_locales(
                    {
                        "type": "memory-notification",
                        "level": "info",
                        "memory_day": launch.memory_day,
                        "message": message("zh"),
                    },
                    message=message,
                )
            )
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _report_child_event_launch_error(self, day: date) -> None:
        await self._report_memory_outcome(
            day.isoformat(),
            "events",
            {"status": "failed", "result": {"error": "worker_launch_failed"}},
        )

    def watch_layer2_worker(self, launch: Layer2WorkerLaunch) -> None:
        """Arrange for one Layer-2 worker to notify the desktop UI."""

        self._layer2_worker_launches.append(launch)

    def watch_recent_diary_worker(self, launch: RecentDiaryWorkerLaunch) -> None:
        """Track compaction without refreshing an in-flight conversation."""
        self._recent_diary_worker_launches.append(launch)

    def queue_system_notification(self, notification: dict) -> None:
        self.ws_handler.queue_system_notification(notification)
        if notification.get("type") == "memory-notification":
            task_id = self._notification_task_id("startup", notification)
            self._pending_qq_task_notifications.append((task_id, dict(notification)))
            del self._pending_qq_task_notifications[:-32]

    async def _start_child_event_worker_monitors(self) -> None:
        idle_worker = getattr(self, "_idle_child_events", None)
        if idle_worker is not None:
            self._idle_child_event_task = asyncio.create_task(idle_worker.run())
        for launch in self._child_event_worker_launches:
            task = asyncio.create_task(self._monitor_child_event_worker(launch))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        for launch in self._layer2_worker_launches:
            task = asyncio.create_task(self._monitor_layer2_worker(launch))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

        for launch in getattr(self, "_recent_diary_worker_launches", []):
            task = asyncio.create_task(self._monitor_recent_diary_worker(launch))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

        periodic_worker = getattr(self, "_periodic_memory_worker", None)
        if periodic_worker is not None:
            task = asyncio.create_task(
                self._monitor_periodic_memory_worker(periodic_worker)
            )
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    async def _monitor_periodic_memory_worker(
        self, worker: PeriodicMemoryWorker
    ) -> None:
        while True:
            running = worker.is_alive()
            while True:
                try:
                    notification = worker.notifications.get_nowait()
                except Empty:
                    break
                if running or notification["level"] != "info":
                    await self.ws_handler.publish_system_notification(notification)
            if not running:
                return
            await asyncio.sleep(0.2)

    async def _stop_child_event_workers(self) -> None:
        self._stopping_child_events = True
        if self._idle_child_event_task is not None:
            self._idle_child_events.request_stop()
            try:
                await self._idle_child_event_task
            except Exception as exc:
                logger.warning("[每日子事件] 等待后台任务停止时出错：{}", type(exc).__name__)
        for launch in self._child_event_worker_launches:
            if launch.process.poll() is None:
                await stop_child_event_worker(
                    launch,
                    character_history_root(),
                    default_work_root(),
                    load_daily_child_event_settings(config_path()),
                )
            if launch.publication_gate is not None:
                launch.publication_gate.unlink(missing_ok=True)

    async def _start_qq_channel(self) -> None:
        """Start the optional official QQ channel without risking desktop boot."""

        if self._private_bridge is not None:
            logger.info("[QQ] 私人 AstrBot 桥接已配置，官方 QQ 通道保持关闭")
            return

        qq_context: ServiceContext | None = None
        qq_adapter: QQChannelAdapter | None = None
        approval_broker: ReadOnlyRemoteApprovalBroker | None = None
        try:
            qq_config = QQChannelConfig.from_environment()
            if not qq_config.enabled:
                logger.debug("[QQ] 通道保持关闭")
                return

            # Validate credentials and the exact sender allowlist before cloning
            # a conversation context. Credentials remain outside project files.
            qq_config.resolve_credentials()
            approval_broker = ReadOnlyRemoteApprovalBroker(
                identity_policy=ChannelIdentityPolicy.from_mapping(
                    {AgentChannel.QQ: qq_config.allowed_user_openids}
                )
            )

            async def discard_transport_event(_payload: str) -> None:
                return None

            qq_context = await self.ws_handler.create_text_channel_context(
                client_uid="rinne-qq",
                send_text=discard_transport_event,
            )
            turn_processor = RinneTextTurnProcessor(
                context=qq_context,
                client_uid="rinne-qq",
            )
            qq_adapter = QQChannelAdapter(
                config=qq_config,
                turn_processor=turn_processor,
                coordinator=self._channel_turn_coordinator,
                approval_broker=approval_broker,
            )
            await qq_adapter.start()
            try:
                await self._start_qq_proactive_runtime(
                    qq_config=qq_config,
                    qq_adapter=qq_adapter,
                )
            except Exception as proactive_exc:
                await self._stop_qq_proactive_runtime()
                logger.error(
                    "[QQ主动消息] 安全配置无效，主动消息保持关闭；"
                    "QQ被动私聊继续运行："
                    f"{type(proactive_exc).__name__}"
                )
        except Exception as exc:
            await self._stop_qq_proactive_runtime()
            if qq_adapter is not None:
                try:
                    await qq_adapter.stop()
                except Exception as cleanup_exc:
                    logger.warning(
                        "[QQ] 适配器启动失败后的清理也失败："
                        f"{type(cleanup_exc).__name__}"
                    )
            if qq_context is not None:
                try:
                    await qq_context.close()
                except Exception as cleanup_exc:
                    logger.warning(
                        f"[QQ] 会话启动失败后的清理也失败：{type(cleanup_exc).__name__}"
                    )
            logger.error(f"[QQ] 通道启动失败，桌面端继续运行：{type(exc).__name__}")
            return

        self._qq_context = qq_context
        self._qq_adapter = qq_adapter
        self._qq_read_only_approval_broker = approval_broker

    async def _start_private_bridge(self) -> None:
        bridge = self._private_bridge
        if bridge is None:
            logger.debug("[私人QQ桥接] 通道保持关闭")
            return
        try:
            await bridge.start()
        except Exception as exc:
            logger.error(
                "[私人QQ桥接] 隔离会话启动失败，桌面端继续运行：{}",
                type(exc).__name__,
            )
            return
        logger.info("[私人QQ桥接] 本机认证入口已就绪，电脑工具保持关闭")

    async def _stop_private_bridge(self) -> None:
        bridge = self._private_bridge
        if bridge is None:
            return
        try:
            await bridge.stop()
        except Exception as exc:
            logger.warning("[私人QQ桥接] 关闭隔离会话失败：{}", type(exc).__name__)

    async def _stop_qq_channel(self) -> None:
        """Stop QQ transport and its isolated conversation context."""

        qq_adapter = self._qq_adapter
        qq_context = self._qq_context
        self._qq_adapter = None
        self._qq_context = None
        self._qq_read_only_approval_broker = None
        try:
            await self._stop_qq_proactive_runtime()
            if qq_adapter is not None:
                await qq_adapter.stop()
        finally:
            if qq_context is not None:
                await qq_context.close()

    async def _start_qq_proactive_runtime(
        self,
        *,
        qq_config: QQChannelConfig,
        qq_adapter: QQChannelAdapter,
    ) -> None:
        proactive_config = ProactiveRuntimeConfig.from_environment()
        if not proactive_config.enabled:
            self._pending_qq_task_notifications.clear()
            logger.debug("[QQ主动消息] 总开关保持关闭")
            return

        recipient_id = proactive_config.require_qq_recipient(
            qq_config.allowed_user_openids
        )
        gate = ProactiveMessageGate(proactive_config.to_policy())

        async def deliver(request):
            if request.channel is not AgentChannel.QQ:
                return ProactiveDeliveryReceipt(accepted=False)
            if request.recipient_id != recipient_id:
                return ProactiveDeliveryReceipt(accepted=False)
            await qq_adapter.send_proactive_text(
                recipient_id=recipient_id,
                text=request.text,
            )
            return ProactiveDeliveryReceipt(
                accepted=True,
                delivery_confirmed=None,
            )

        dispatcher = ProactiveMessageDispatcher(
            gate=gate,
            deliverer=deliver,
        )
        scheduler = InMemoryReminderScheduler()
        self._qq_proactive_config = proactive_config
        self._qq_proactive_gate = gate
        self._qq_proactive_dispatcher = dispatcher
        self._qq_reminder_scheduler = scheduler
        reminder_task = asyncio.create_task(self._qq_reminder_loop())
        self._qq_reminder_task = reminder_task
        self._background_tasks.add(reminder_task)
        reminder_task.add_done_callback(self._background_tasks.discard)
        await self._flush_pending_qq_task_notifications(recipient_id)
        logger.info(
            "[QQ主动消息] 已启用确定性提醒和任务完成通知；"
            "陪伴问候="
            f"{'开启' if proactive_config.companion_enabled else '关闭'}"
        )

    async def _stop_qq_proactive_runtime(self) -> None:
        reminder_task = getattr(self, "_qq_reminder_task", None)
        self._qq_reminder_task = None
        self._qq_proactive_config = None
        self._qq_proactive_gate = None
        self._qq_proactive_dispatcher = None
        self._qq_reminder_scheduler = None
        if reminder_task is not None:
            reminder_task.cancel()
            try:
                await reminder_task
            except asyncio.CancelledError:
                pass

    async def _qq_reminder_loop(self) -> None:
        while True:
            config = self._qq_proactive_config
            scheduler = self._qq_reminder_scheduler
            dispatcher = self._qq_proactive_dispatcher
            if config is None or scheduler is None or dispatcher is None:
                return
            await scheduler.dispatch_due(
                dispatcher,
                now=datetime.now(timezone.utc),
            )
            await asyncio.sleep(config.reminder_poll_seconds)

    def schedule_qq_reminder(
        self,
        *,
        reminder_id: str,
        due_at: datetime,
        text: str,
    ) -> None:
        """Schedule an explicit in-memory reminder from trusted local code."""

        config = self._qq_proactive_config
        scheduler = self._qq_reminder_scheduler
        if config is None or scheduler is None:
            raise RuntimeError("QQ proactive reminder runtime is not enabled")
        scheduler.schedule(
            ScheduledReminder(
                reminder_id=reminder_id,
                due_at=due_at,
                channel=AgentChannel.QQ,
                recipient_id=config.qq_recipient_openid,
                text=text,
            )
        )

    def pause_qq_proactive_messages(self) -> None:
        gate = self._qq_proactive_gate
        if gate is not None:
            gate.pause()

    def resume_qq_proactive_messages(self) -> None:
        gate = self._qq_proactive_gate
        if gate is not None:
            gate.resume()

    def set_qq_companion_messages_enabled(self, enabled: bool) -> None:
        gate = self._qq_proactive_gate
        if gate is not None:
            gate.set_category_enabled(ProactiveCategory.COMPANION, enabled)

    async def _flush_pending_qq_task_notifications(
        self,
        recipient_id: str,
    ) -> None:
        pending = list(self._pending_qq_task_notifications)
        self._pending_qq_task_notifications.clear()
        for task_id, notification in pending:
            await self._dispatch_qq_task_notification(
                task_id=task_id,
                notification=notification,
                recipient_id=recipient_id,
            )

    async def _dispatch_qq_task_notification(
        self,
        *,
        task_id: str,
        notification: dict,
        recipient_id: str | None = None,
    ) -> None:
        dispatcher = getattr(self, "_qq_proactive_dispatcher", None)
        config = getattr(self, "_qq_proactive_config", None)
        if dispatcher is None or config is None:
            return
        recipient = recipient_id or config.qq_recipient_openid
        language = getattr(
            getattr(getattr(self, "config", None), "character_config", None),
            "reply_language", "zh",
        )
        display = localize_memory_notification(notification, language)
        message = str(display.get("message", "")).strip()
        description = str(display.get("description", "")).strip()
        separator = localized_text(language, "：", ": ", "：")
        text = separator.join(part for part in (message, description) if part)
        if not text:
            return
        result = await dispatcher.dispatch(
            task_completion_request(
                task_id=task_id,
                channel=AgentChannel.QQ,
                recipient_id=recipient,
                text=text,
            ),
            now=datetime.now(timezone.utc),
        )
        logger.info(
            "[QQ主动消息] 任务通知处理完成："
            f"status={result.status.value}, reason="
            f"{result.reason.value if result.reason else 'none'}"
        )

    @staticmethod
    def _notification_task_id(prefix: str, notification: dict) -> str:
        canonical = json.dumps(
            localize_memory_notification(notification, "zh"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return f"{prefix}:{digest}"

    async def _publish_task_notification(
        self,
        *,
        task_id: str,
        notification: dict,
    ) -> None:
        await self.ws_handler.publish_system_notification(notification)
        await self._dispatch_qq_task_notification(
            task_id=task_id,
            notification=notification,
        )

    def _running_memory_jobs(self) -> set[tuple[str, str]]:
        """Memory workers this server launched that are still running."""

        running: set[tuple[str, str]] = set()
        idle_worker = getattr(self, "_idle_child_events", None)
        if idle_worker is not None and idle_worker.launch is not None:
            if idle_worker.launch.process.poll() is None:
                running.add(("events", idle_worker.launch.memory_day))
        for kind, launches in (
            ("events", getattr(self, "_child_event_worker_launches", [])),
            ("layer2", getattr(self, "_layer2_worker_launches", [])),
            ("diary", getattr(self, "_recent_diary_worker_launches", [])),
        ):
            for launch in launches:
                try:
                    alive = launch.process.poll() is None
                except Exception:
                    alive = False
                if alive:
                    running.add((kind, launch.memory_day))
        return running

    def _expected_memory_kinds(self, memory_day: str) -> set[str]:
        kinds = set()
        for kind, launches in (
            ("events", getattr(self, "_child_event_worker_launches", [])),
            ("layer2", getattr(self, "_layer2_worker_launches", [])),
            ("diary", getattr(self, "_recent_diary_worker_launches", [])),
        ):
            if any(launch.memory_day == memory_day for launch in launches):
                kinds.add(kind)
        return kinds

    async def _report_memory_outcome(
        self, memory_day: str, kind: str, outcome: dict
    ) -> None:
        """Wait for every worker of one memory day, then notify exactly once."""

        report = getattr(self, "_memory_status_report", None)
        if outcome["status"] == "failed":
            outcome["description"] = memory_report.report_failure(
                report, kind, outcome.get("result"), memory_day=memory_day
            )
        else:
            memory_report.record_worker_result(report, kind, memory_day, outcome)

        outcomes = self.__dict__.setdefault("_memory_outcomes", {})
        day_outcomes = outcomes.setdefault(memory_day, {})
        day_outcomes[kind] = outcome
        expected = self._expected_memory_kinds(memory_day) | {kind}
        if not expected.issubset(day_outcomes):
            return
        outcomes.pop(memory_day, None)
        notification = self._combined_memory_notification(memory_day, day_outcomes)
        if notification is None:
            return
        status = "+".join(
            f"{name}:{day_outcomes[name]['status']}" for name in sorted(day_outcomes)
        )
        await self._publish_task_notification(
            task_id=f"memory:{memory_day}:{status}",
            notification=notification,
        )

    @staticmethod
    def _combined_memory_notification(memory_day: str, outcomes: dict) -> dict | None:
        statuses = {outcome["status"] for outcome in outcomes.values()}
        if statuses <= {"skipped"}:
            return None
        day = date.fromisoformat(memory_day)
        failures = sorted(
            (kind, outcome)
            for kind, outcome in outcomes.items()
            if outcome["status"] == "failed"
        )
        published = "published" in statuses

        def message(language):
            label = format_memory_date(day, language)
            if not failures:
                return localized_text(
                    language, f"{label}的记忆整理好了",
                    f"Memories for {label} are ready", f"{label}の記憶の整理が完了しました",
                )
            if published:
                return localized_text(
                    language, f"{label}的记忆整理好了一部分",
                    f"Some memories for {label} are ready", f"{label}の記憶の一部を整理しました",
                )
            return localized_text(
                language, f"{label}的记忆没有整理好",
                f"Could not finish processing memories for {label}", f"{label}の記憶の整理が完了しませんでした",
            )

        if not failures:
            notice = {
                "type": "memory-notification",
                "level": "success",
                "message": message("zh"),
                "action": "open-memory",
                "memory_day": memory_day,
            }
            transition = outcomes.get("layer2", {}).get("v1_transition") == "published"
            description = memory_report.transition_success_text if transition else None
            if transition:
                notice["description"] = description("zh")
            return with_memory_notification_locales(notice, message=message, description=description)

        def description(language):
            return "\n".join(
                (outcome.get("description") if language == "zh" else None)
                or memory_report.translate_failure(
                    kind, outcome.get("result"), language=language,
                ).description(language)
                for kind, outcome in failures
            )

        notification = {
            "type": "memory-notification",
            "level": "error",
            "message": message("zh"),
            "description": description("zh"),
            "memory_day": memory_day,
        }
        if published:
            notification["action"] = "open-memory"
        return with_memory_notification_locales(
            notification, message=message, description=description,
        )

    async def _monitor_recent_diary_worker(
        self, launch: RecentDiaryWorkerLaunch
    ) -> None:
        exit_code = await asyncio.to_thread(launch.process.wait)
        result = self._read_child_event_worker_result(launch.result_path)
        status = result.get("status") if result else None
        if exit_code == 0 and status == "published":
            outcome = {"status": "published"}
        elif exit_code == 0 and status in {
            "already_current",
            "already_running",
            "disabled",
            "not_approved",
            "missing",
            "existing",
            "skipped",
        }:
            outcome = {"status": "skipped", "worker_status": status}
        else:
            outcome = {
                "status": "failed",
                "result": result,
            }
        # Do not reload active agents from this callback. The next turn owns
        # its snapshot independently of the other workers' completion times.
        await self._report_memory_outcome(launch.memory_day, "diary", outcome)

    async def _monitor_layer2_worker(self, launch: Layer2WorkerLaunch) -> None:
        exit_code = await asyncio.to_thread(launch.process.wait)
        result = self._read_child_event_worker_result(launch.result_path)
        status = result.get("status") if result else None
        if exit_code == 0 and status == "published":
            if result.get("degraded_items"):
                from .memory.layer2_degradation import warning_summary

                if summary := warning_summary(result["degraded_items"]):
                    logger.warning("[第二层记忆] {} {}", launch.memory_day, summary)
            outcome = {"status": "published"}
            if result.get("v1_transition") == "published":
                outcome["v1_transition"] = "published"
        elif exit_code == 0 and status in {
            "already_current",
            "already_running",
            "disabled",
            "no_publishable_content",
        }:
            outcome = {"status": "skipped", "worker_status": status}
        else:
            outcome = {
                "status": "failed",
                "result": result,
            }
        await self._report_memory_outcome(launch.memory_day, "layer2", outcome)

    async def _monitor_child_event_worker(self, launch: ChildEventWorkerLaunch) -> None:
        exit_code = await asyncio.to_thread(launch.process.wait)
        gate = launch.publication_gate
        if gate is not None and not getattr(self, "_stopping_child_events", False):
            gate.unlink(missing_ok=True)
        result = self._read_child_event_worker_result(launch.result_path)
        status = result.get("status") if result else None
        if exit_code == 0 and status == "published":
            outcome = {"status": "published"}
        elif status == "interrupted" or getattr(self, "_stopping_child_events", False):
            outcome = {"status": "skipped", "worker_status": "interrupted"}
        elif exit_code == 0 and status in {
            "already_published",
            "already_running",
            "disabled",
        }:
            outcome = {"status": "skipped", "worker_status": status}
        else:
            outcome = {
                "status": "failed",
                "result": result,
            }
        await self._report_memory_outcome(launch.memory_day, "events", outcome)

    @staticmethod
    def _read_child_event_worker_result(path: Path) -> dict | None:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        return value if isinstance(value, dict) else None

    async def initialize(self):
        """Asynchronously load the service context from config.
        Calling this function is needed if default_context_cache was not provided to the constructor."""
        await self.default_context_cache.load_from_config(self.config)
        retrieval_config = self.default_context_cache.character_config.agent_config.agent_settings.basic_memory_agent.long_term_memory_retrieval
        llm = getattr(self.default_context_cache.agent_engine, "_llm", None)
        llm_base_url = str(getattr(llm, "base_url", ""))
        is_local_ollama = (
            "localhost:11434" in llm_base_url or "127.0.0.1:11434" in llm_base_url
        )
        if retrieval_config.enabled and not is_local_ollama:
            # initialize() may run under asyncio.run() before Uvicorn creates
            # its own loop. Only the application's startup loop owns this task.
            self._retrieval_warmup_context = self.default_context_cache
            self._retrieval_warmup_config = retrieval_config

    async def _start_retrieval_warmup(self) -> None:
        """Install the shared proxy before client/channel contexts are cloned."""
        context = self._retrieval_warmup_context
        if context is None or self._retrieval_warmup_task is not None:
            return
        character_config = context.character_config
        conf_uid = character_config.conf_uid
        retrieval_config = self._retrieval_warmup_config
        proxy = _BackgroundRetrievalService(
            lambda: LiveMemoryRetrievalService(
                character_history_root(conf_uid),
                settings=live_retrieval_settings_from_config(retrieval_config),
            )
        )
        self._retrieval_warmup_proxy = proxy
        # Existing websocket and memory-tool consumers already clone/call this
        # interface. Early connections inherit the same pending result.
        context.live_memory_retrieval_service = proxy
        task = asyncio.create_task(
            self._warm_retrieval_runtime(context, proxy, character_config, conf_uid),
            name="live-memory-retrieval-warmup",
        )
        self._retrieval_warmup_task = task

    async def _warm_retrieval_runtime(self, context, proxy, character_config, conf_uid):
        started = time.perf_counter()
        try:
            logger.info("[长期记忆] 后台初始化并预热本地检索模型；客户端可正常连接。")
            # Keep construction and warming in one worker: waiting retrievals
            # must not fill the executor between two separately queued stages.
            service = await asyncio.to_thread(proxy.initialize_and_warm)
            # A reload/replacement while the worker runs must never install an
            # old character's indexes into a new context.
            if (
                self.default_context_cache is not context
                or context.character_config is not character_config
                or context.character_config.conf_uid != conf_uid
            ):
                logger.info(
                    "[长期记忆] 后台初始化+预热完成：总墙钟耗时{:.3f}秒；"
                    "上下文已变更，未绑定旧服务。",
                    time.perf_counter() - started,
                )
                proxy.future.cancel()
                return None
            proxy.future.set_result(service)
            context.live_memory_retrieval_service = service
            logger.info(
                "[长期记忆] 本地检索后台初始化+预热完成：总墙钟耗时{:.3f}秒；"
                "等待云端按需调用。",
                time.perf_counter() - started,
            )
            return service
        except asyncio.CancelledError:
            proxy.future.cancel()
            # to_thread cannot stop native model loading already in progress.
            # Cancelling this coroutine prevents subsequent stages/publication.
            logger.info(
                "[长期记忆] 后台初始化+预热任务已取消：总墙钟耗时{:.3f}秒。",
                time.perf_counter() - started,
            )
            raise
        except Exception as exc:
            if not proxy.future.done():
                proxy.future.set_result(None)
            logger.warning(
                "[长期记忆] 后台初始化+预热失败：总墙钟耗时{:.3f}秒；"
                "将在云端实际请求记忆时重试：{}",
                time.perf_counter() - started,
                type(exc).__name__,
            )
            return None

    async def _stop_retrieval_warmup(self) -> None:
        """Cancel/consume the owned task without waiting for native model work."""
        task = self._retrieval_warmup_task
        if task is None:
            return
        self._retrieval_warmup_proxy.future.cancel()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self._retrieval_warmup_task = None
        self._retrieval_warmup_context = None
        self._retrieval_warmup_config = None
        self._retrieval_warmup_proxy = None

    @staticmethod
    def clean_cache():
        """Clean the cache directory by removing and recreating it."""
        from .data_paths import cache_root

        cache_dir = str(cache_root())
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
            os.makedirs(cache_dir)
