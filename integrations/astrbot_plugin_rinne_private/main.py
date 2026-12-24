"""AstrBot Star that turns a personal QQ account into private Rinne transport."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import File, Image, Plain, Record, Video
from astrbot.api.star import Context, Star, register

from .bridge_client import (
    BridgeClientConfig,
    BridgeClientConfigurationError,
    BridgeTurnError,
    RinneBridgeClient,
)
from .companion_store import CompanionStore
from .completion_judge import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    CompletionJudge,
    QuietlyAbsentJudge,
)
from .desktop_visibility import desktop_visible
from .qq_online import qq_online
from .qq_proactive import QQProactiveScheduler, deliver_events
from .core import (
    AtomicPendingStore,
    InputOutcomeKind,
    PendingStoreError,
    StrictOverController,
)
from .delivery import PacedDelivery, set_input_status
from .idle_session import QQIdleSessionCloser
from .media_inbox import IMAGE_SUFFIXES, MediaInbox, MediaInboxError, VIDEO_SUFFIXES
from .remote_probe import OneBotRemoteProbe
from .transport_health import TransportHealthStore
from .sticker_delivery import poll_sticker_test, send_sticker


def _current_raw_images(message_obj: Any, sender_id: str) -> tuple[Mapping, ...]:
    """Recover this event's URLs before AstrBot replaced them with local paths."""
    raw = getattr(message_obj, "raw_message", None)
    if not isinstance(raw, Mapping):
        return ()
    sender = raw.get("sender")
    if (
        str(raw.get("message_id", "")) != str(message_obj.message_id)
        or not isinstance(sender, Mapping)
        or str(sender.get("user_id", "")) != sender_id
    ):
        return ()
    segments = raw.get("message")
    if not isinstance(segments, list):
        return ()
    originals = tuple(
        segment.get("data")
        for segment in segments
        if isinstance(segment, Mapping) and segment.get("type") == "image"
    )
    image_count = sum(isinstance(item, Image) for item in message_obj.message)
    if len(originals) != image_count or not all(
        isinstance(item, Mapping) for item in originals
    ):
        return ()
    return originals


def _local_image_path(source: str) -> str | None:
    """Recognize normalized local files without sending them to a downloader."""
    try:
        parsed = urlsplit(source)
    except ValueError as exc:
        raise MediaInboxError("invalid image source", code="unsafe_url") from exc
    if parsed.scheme == "file":
        if parsed.netloc not in {"", "localhost"} or parsed.query or parsed.fragment:
            raise MediaInboxError("nonlocal image file URI", code="unsafe_url")
        source = unquote(parsed.path)
        if (
            os.name == "nt"
            and len(source) > 2
            and source[0] == "/"
            and source[2] == ":"
        ):
            source = source[1:]
    path = Path(source)
    if not path.is_absolute():
        return None
    return str(path)


@register(
    "astrbot_plugin_rinne_private",
    "local",
    "只接收指定 QQ 私聊，停顿后自动交给凛祢后端并分句回复，带表情包，也会主动发消息。",
    "0.8.0",
)
class RinnePrivatePlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self.allowed_sender_id = str(config.get("allowed_sender_id", "")).strip()
        self._controller: StrictOverController | None = None
        self._bridge_client: RinneBridgeClient | None = None
        self._media_inbox: MediaInbox | None = None
        self._transport_health: TransportHealthStore | None = None
        self._remote_probe: OneBotRemoteProbe | None = None
        self._remote_probe_task: asyncio.Task[None] | None = None
        self._idle_session: QQIdleSessionCloser | None = None
        self._idle_session_task: asyncio.Task[None] | None = None
        self._companion_store: CompanionStore | None = None
        self._sticker_test_task: asyncio.Task[None] | None = None
        self._proactive = None
        self._proactive_task = None
        self._completion_judge: QuietlyAbsentJudge | None = None
        self._judge_missing_logged = False
        self._configuration_error = ""
        try:
            raw_data_root = str(config.get("data_root", "")).strip()
            if not raw_data_root:
                raise ValueError("private QQ data_root must be configured")
            data_root = Path(raw_data_root).expanduser()
            if not data_root.is_absolute() or data_root.resolve() == Path(
                data_root.anchor
            ).resolve():
                raise ValueError("private QQ data_root must be an absolute non-root path")
            self._companion_store = CompanionStore(data_root)
            self._prepare_companion()
            store = AtomicPendingStore(data_root)
            self._media_inbox = MediaInbox(data_root)
            self._transport_health = TransportHealthStore(data_root)
            self._remote_probe = OneBotRemoteProbe(
                get_bot=self._get_onebot_client,
                sender_id=self.allowed_sender_id,
                health_store=self._transport_health,
            )
            if bool(config.get("completion_judge_enabled", True)):
                # A bad judge setting only switches the judge off; plain quiet-period submit still works.
                try:
                    self._completion_judge = QuietlyAbsentJudge(
                        CompletionJudge(
                            model=str(config.get("completion_judge_model", DEFAULT_MODEL)),
                            url=str(config.get("completion_judge_url", DEFAULT_URL)),
                            timeout_seconds=float(
                                config.get("completion_judge_timeout_seconds", 4)
                            ),
                        )
                    )
                except (TypeError, ValueError):
                    logger.error("私人 QQ 断句判断的设置无效；已关闭，静默后照旧直接提交")
            self._controller = StrictOverController(
                store=store,
                max_pending_messages=int(config.get("max_pending_messages", 64)),
                max_pending_chars=int(config.get("max_pending_chars", 45_000)),
                auto_submit_enabled=bool(config.get("auto_submit_enabled", True)),
                auto_submit_quiet_seconds=float(
                    config.get("auto_submit_quiet_seconds", 10)
                ),
                typing_hold_seconds=float(config.get("typing_hold_seconds", 20)),
                unfinished_wait_seconds=float(config.get("unfinished_wait_seconds", 120)),
                completion_judge=self._completion_judge,
                on_judge=self._log_judge,
                on_reply_complete=self._record_normal_reply,
                on_event=lambda source, typing: logger.info(
                    f"私人 QQ 提交开始：方式={source}，打字中={int(typing)}"
                ),
            )
            bridge_config = BridgeClientConfig.from_values(
                os.environ.get(
                    "RINNE_PRIVATE_BRIDGE_URL",
                    str(
                        config.get(
                            "bridge_url",
                            "http://127.0.0.1:12393/agent/private/v1/turn",
                        )
                    ),
                )
            )
            self._bridge_client = RinneBridgeClient(bridge_config)
            try:
                self._proactive = QQProactiveScheduler(
                    store=self._companion_store, controller=self._controller,
                    bridge=self._bridge_client, sender_id=self.allowed_sender_id,
                    visibility=desktop_visible, send=self._send_proactive, reminders=True,
                    online=lambda: qq_online(data_root),
                )
            except (OSError, ValueError):
                logger.error("私人 QQ 主动状态不可用；基础私聊仍可使用")
            try:
                self._idle_session = QQIdleSessionCloser(
                    data_root=data_root,
                    sender_id=self.allowed_sender_id,
                    controller=self._controller,
                    end_session=self._bridge_client.end_session,
                )
            except (OSError, ValueError):
                logger.error("私人 QQ 自动封存状态不可用；基础私聊仍可使用")
        except (OSError, ValueError, PendingStoreError) as exc:
            self._configuration_error = type(exc).__name__
            logger.error(f"私人凛祢插件配置无效：{type(exc).__name__}")

    def _get_onebot_client(self) -> Any | None:
        platform = self.context.get_platform("aiocqhttp")
        return getattr(platform, "bot", None) if platform is not None else None

    def _prepare_companion(self) -> None:
        """Share the two switches with the backend and unpack the bundled stickers once."""
        stickers = bool(self.config.get("stickers_enabled", True))
        try:
            self._companion_store.apply_switches(
                proactive=bool(self.config.get("proactive_enabled", True)),
                stickers=stickers,
            )
            if stickers:
                self._companion_store.seed_from(Path(__file__).with_name("sticker_pack"))
        except OSError as exc:
            logger.warning(f"私人 QQ 表情包或开关暂时无法写入：{type(exc).__name__}")

    def _log_judge(self, result):
        # Verdict, reason and timing only; the judged text is never logged.
        if result.reason == "backoff":
            return
        if result.reason in {"unreachable", "http_error"}:
            # No local model here is a normal setup: say it once, then stay quiet.
            if not getattr(self, "_judge_missing_logged", False):
                self._judge_missing_logged = True
                logger.info("私人 QQ 没有用上本机判断小模型（Ollama 没开或没有这个模型）；停顿后直接回复")
            return
        logger.info(
            f"私人 QQ 断句判断：结果={result.verdict}，原因={result.reason}，"
            f"用时={result.seconds:.2f}秒，冷启动={int(result.cold)}"
        )

    def _record_normal_reply(self):
        scheduler = getattr(self, "_proactive", None)
        if scheduler is not None:
            try:
                scheduler.normal_reply_complete()
            except (OSError, ValueError):
                logger.warning("私人 QQ 主动计时暂时无法保存")

    async def _send_proactive(self, events, on_first_sent):
        await deliver_events(
            events, on_first_sent, bot=self._get_onebot_client(),
            sender_id=self.allowed_sender_id, store=self._companion_store,
            settings=self.config, health_store=self._transport_health,
        )

    async def _run_sticker_tests(self) -> None:
        while True:
            try:
                await poll_sticker_test(
                    self._get_onebot_client(), self.allowed_sender_id, self._companion_store
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Only exception types reach the metadata log; never QQ or chat text.
                with suppress(Exception):
                    self._companion_store.log(
                        "sticker_test_error", {"error_type": type(exc).__name__}
                    )
            await asyncio.sleep(30)

    @filter.on_astrbot_loaded()
    async def start_remote_probe(self) -> None:
        scheduler = getattr(self, "_proactive", None)
        proactive_task = getattr(self, "_proactive_task", None)
        if scheduler is not None and (proactive_task is None or proactive_task.done()):
            self._proactive_task = asyncio.create_task(
                scheduler.run(), name="rinne-private-qq-proactive")
        if self._companion_store is not None:
            if self._sticker_test_task is None or self._sticker_test_task.done():
                self._sticker_test_task = asyncio.create_task(
                    self._run_sticker_tests(), name="rinne-private-qq-sticker-test"
                )
        if self._idle_session is not None and self.allowed_sender_id:
            if self._idle_session_task is None or self._idle_session_task.done():
                self._idle_session_task = asyncio.create_task(
                    self._idle_session.run(logger.warning),
                    name="rinne-private-qq-idle-session",
                )
                logger.info("私人 QQ 30 分钟无新消息自动封存已启动")
        if self._remote_probe is None:
            return
        if self._remote_probe_task is None or self._remote_probe_task.done():
            self._remote_probe_task = asyncio.create_task(
                self._remote_probe.run(),
                name="rinne-private-qq-remote-probe",
            )
            logger.info("私人 QQ 远端静默探针已启动")

    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE, priority=1000)
    @filter.platform_adapter_type(filter.PlatformAdapterType.AIOCQHTTP)
    async def block_all_group_messages(self, event: AstrMessageEvent):
        """This personal Rinne account never participates in group chats."""

        event.stop_event()

    @filter.event_message_type(filter.EventMessageType.PRIVATE_MESSAGE, priority=1000)
    @filter.platform_adapter_type(filter.PlatformAdapterType.AIOCQHTTP)
    async def handle_private_message(self, event: AstrMessageEvent):
        """Observe typing or buffer a message for quiet/manual submission."""

        event.stop_event()
        sender_id = str(event.get_sender_id()).strip()
        if not self.allowed_sender_id or sender_id != self.allowed_sender_id:
            logger.warning("已静默拦截非白名单 QQ 私聊")
            return

        raw = getattr(event.message_obj, "raw_message", None)
        if (
            isinstance(raw, Mapping)
            and raw.get("post_type") == "notice"
            and raw.get("sub_type") == "input_status"
        ):
            if (
                not raw.get("group_id")
                and str(raw.get("user_id", "")) == self.allowed_sender_id
                and self._controller is not None
            ):
                self._controller.record_typing(
                    sender_id, bool(str(raw.get("status_text") or "").strip())
                )
            return

        scheduler = getattr(self, "_proactive", None)
        incoming_id = str(event.message_obj.message_id).strip()
        try:
            if scheduler is not None:
                # Synchronous arrival tracking precedes downloads and every await.
                plain = "".join(str(item.text or "") for item in event.message_obj.message
                                if isinstance(item, Plain))
                has_media = any(not isinstance(item, Plain) for item in event.message_obj.message)
                try:
                    scheduler.inbound_started(
                        plain, has_media, message_id=incoming_id,
                        seen=bool(self._controller and self._controller.has_seen(sender_id, incoming_id)),
                    )
                except (OSError, ValueError):
                    logger.warning("私人 QQ 主动计时暂时无法保存")
            if self._transport_health is not None:
                self._transport_health.record_inbound()
            inbound_generation = None
            if self._idle_session is not None:
                try:
                    inbound_generation = self._idle_session.record_inbound()
                except OSError:
                    logger.warning("私人 QQ 自动封存计时暂时无法保存")

            async def send_text(text: str) -> None:
                await event.send(event.plain_result(text))
                if self._transport_health is not None:
                    self._transport_health.record_reply_submitted()

            if self._controller is None or self._bridge_client is None:
                await send_text("私人凛祢插件还没有配置完成。")
                return

            raw_parts = raw.get("message") if isinstance(raw, Mapping) else None
            has_visual_media = any(
                isinstance(item, Image) for item in event.message_obj.message
            )
            if isinstance(raw_parts, list):
                has_visual_media = has_visual_media or any(
                    isinstance(item, Mapping)
                    and item.get("type") in {"image", "face", "mface"}
                    for item in raw_parts
                )
            if has_visual_media:
                try:
                    await self._bridge_client.note_media_activity(sender_id)
                except (BridgeClientConfigurationError, BridgeTurnError):
                    logger.warning("私人 QQ 图片或表情活动未能送到后端")

            message_id = str(event.message_obj.message_id).strip()
            original_images = _current_raw_images(event.message_obj, sender_id)
            image_index = 0
            parts: list[dict[str, object]] = []
            media_kind = "attachment"
            try:
                for component in event.message_obj.message:
                    if isinstance(component, Plain):
                        text = str(component.text or "").strip()
                        if text:
                            parts.append({"type": "text", "text": text})
                    elif isinstance(component, Image):
                        media_kind = "image"
                        if self._media_inbox is None:
                            raise MediaInboxError("QQ image URL is unavailable")
                        image_url = str(component.url or "").strip()
                        image_name = Path(str(component.file or "image")).name
                        if original_images:
                            original = original_images[image_index]
                            image_url = str(original.get("url") or image_url).strip()
                            image_name = Path(str(original.get("file") or image_name)).name
                        image_index += 1
                        image_path = _local_image_path(image_url) if image_url else None
                        if image_url and image_path is None:
                            media = await self._media_inbox.stage_url(
                                kind="image",
                                name=image_name,
                                url=image_url,
                            )
                        else:
                            if image_path is None:
                                try:
                                    image_path = await component.convert_to_file_path()
                                except Exception as exc:
                                    raise MediaInboxError(
                                        "QQ image could not be resolved"
                                    ) from exc
                            media = await self._media_inbox.stage_local_media(
                                kind="image",
                                name=image_name,
                                path=image_path,
                            )
                        parts.append({"type": "image", **media})
                    elif isinstance(component, Record):
                        media_kind = "audio"
                        if self._media_inbox is None:
                            raise MediaInboxError("QQ audio inbox is unavailable")
                        audio_path = await component.convert_to_file_path()
                        raw_name = str(component.file or "voice").replace("\\", "/")
                        audio_name = f"{Path(raw_name).stem or 'voice'}.wav"
                        audio = await self._media_inbox.stage_local_audio(
                            name=audio_name,
                            path=audio_path,
                        )
                        transcript = await self._bridge_client.transcribe_audio(
                            sender_id,
                            message_id,
                            audio,
                        )
                        if not transcript:
                            await send_text("这段语音没有听清，可以再说一次。")
                            return
                        parts.append({"type": "audio_text", "text": transcript})
                    elif isinstance(component, Video):
                        media_kind = "video"
                        if self._media_inbox is None:
                            raise MediaInboxError("QQ video inbox is unavailable")
                        try:
                            video_path = await component.convert_to_file_path()
                        except Exception as exc:
                            raise MediaInboxError("QQ video could not be resolved") from exc
                        media = await self._media_inbox.stage_local_video(
                            name=Path(str(component.file or video_path)).name,
                            path=video_path,
                        )
                        parts.append({"type": "video", **media})
                    elif isinstance(component, File):
                        media_kind = "document"
                        if self._media_inbox is None:
                            raise MediaInboxError("QQ file inbox is unavailable")
                        file_name = str(component.name or "file")
                        if Path(file_name).suffix.casefold() in VIDEO_SUFFIXES:
                            media_kind = "video"
                            try:
                                video_path = await component.get_file()
                            except Exception as exc:
                                raise MediaInboxError(
                                    "QQ video file could not be resolved"
                                ) from exc
                            media = await self._media_inbox.stage_local_video(
                                name=file_name,
                                path=video_path,
                            )
                            parts.append({"type": "video", **media})
                            continue
                        if Path(file_name).suffix.casefold() in IMAGE_SUFFIXES:
                            media_kind = "image"
                        file_url = str(component.url or "").strip()
                        if file_url:
                            media = await self._media_inbox.stage_url(
                                kind=media_kind,
                                name=file_name,
                                url=file_url,
                                qq_file=True,
                            )
                        else:
                            local_path = str(getattr(component, "file_", "") or "").strip()
                            if not local_path:
                                raise MediaInboxError(
                                    "QQ file URL is unavailable", code="download_failed"
                                )
                            media = await self._media_inbox.stage_local_media(
                                kind=media_kind,
                                name=file_name,
                                path=local_path,
                            )
                        parts.append({"type": media_kind, **media})
            except MediaInboxError as exc:
                logger.warning(f"私人 QQ 附件接收失败：kind={media_kind} code={exc.code}")
                if self._media_inbox is not None:
                    try:
                        self._media_inbox.record_failure(media_kind, exc)
                    except OSError:
                        logger.warning("私人 QQ 附件失败记录暂时无法写入")
                label = {
                    "image": "图片",
                    "document": "文件",
                    "video": "视频",
                    "audio": "语音",
                }.get(media_kind, "附件")
                await send_text(f"这条{label}没有接收成功：{exc.public_reason}。")
                return
            except (BridgeClientConfigurationError, BridgeTurnError):
                await send_text("凛祢的语音识别暂时没有接通，请稍后重发这段语音。")
                return

            async def input_status():
                await set_input_status(self._get_onebot_client(), self.allowed_sender_id)

            def status_observer(success, category):
                if success:
                    logger.info("私人 QQ set_input_status 成功")
                else:
                    logger.warning(f"私人 QQ set_input_status 失败：{category}")

            delivery = PacedDelivery(
                send_text,
                input_status,
                minimum=float(self.config.get("bubble_delay_min_seconds", 1.0)),
                per_char=float(self.config.get("bubble_delay_per_char_seconds", 0.12)),
                maximum=float(self.config.get("bubble_delay_max_seconds", 4.0)),
                status_observer=status_observer,
            )

            async def observe_sticker(sticker):
                if self._companion_store is None:
                    return
                try:
                    await send_sticker(
                        self._get_onebot_client(), self.allowed_sender_id,
                        self._companion_store, sticker["name"],
                    )
                except Exception as exc:
                    # A failed image is not a reason to replay the model turn.
                    with suppress(Exception):
                        self._companion_store.log(
                            "sticker_send_error", {"error_type": type(exc).__name__}
                        )

            async def submit_turn(*args, **kwargs):
                async with delivery:
                    async for sentence in self._bridge_client.stream_turn(
                        *args, sticker_observer=observe_sticker, **kwargs
                    ):
                        yield sentence

            async def deliver_sentence(sentence: str) -> None:
                if await delivery.send(sentence):
                    tags = len(re.findall(r"\[[A-Za-z][A-Za-z0-9 _-]*\]", sentence))
                    parentheses = int("（" in sentence or "）" in sentence)
                    logger.info(
                        f"私人 QQ 气泡已发送：字数={len(sentence)}，标签={tags}，"
                        f"全角括号={parentheses}"
                    )

            async def provide_status(status_sender_id: str) -> str:
                companion_store = getattr(self, "_companion_store", None)
                proactive = getattr(self, "_proactive", None)
                try:
                    health = await self._bridge_client.health(status_sender_id)
                except (BridgeClientConfigurationError, BridgeTurnError):
                    status = (
                        "QQ 通道可以收发消息，但凛祢后端当前没有接通。\n"
                        "状态：暂时不可回复。"
                    )
                    if proactive is not None:
                        status += "\n" + proactive.status_line()
                    if companion_store is not None:
                        status += "\n" + companion_store.status_line()
                    return status

                ready = bool(health.get("ready_to_reply"))
                lines = [
                    "凛祢：可回复" if ready else "凛祢：尚未完全就绪",
                    (
                        "本次 /status 已到达凛祢后端；你看到这条回复，"
                        "即表示 NapCat、OneBot、AstrBot 与 QQ 往返正常。"
                    ),
                    "模型会话核心：已加载（本次未调用模型 API）"
                    if health.get("agent_ready")
                    else "模型会话核心：未就绪",
                    "ASR 语音识别：就绪"
                    if health.get("asr_ready")
                    else "ASR 语音识别：未就绪",
                    "三层记忆：就绪" if health.get("memory_ready") else "三层记忆：未就绪",
                    "图片、文件与视频读取：就绪"
                    if health.get("library_ready")
                    else "图片、文件与视频读取：未就绪",
                ]
                read_only_status = health.get("read_only_computer")
                if read_only_status == "ready":
                    lines.append("电脑文件：只读能力就绪")
                elif read_only_status == "not_enabled":
                    lines.append("电脑文件：只读能力未启用（安全关闭）")
                else:
                    lines.append("电脑文件：只读能力配置异常")
                unavailable = health.get("optional_mcp_unavailable")
                if isinstance(unavailable, list) and unavailable:
                    lines.append(
                        "可选 MCP 降级："
                        + "、".join(str(item) for item in unavailable)
                        + "（不影响基础私聊）"
                    )
                checked_at = health.get("checked_at")
                if isinstance(checked_at, str) and checked_at:
                    lines.append(f"后端检查时间：{checked_at}")
                if proactive is not None:
                    lines.append(proactive.status_line())
                if companion_store is not None:
                    lines.append(companion_store.status_line())
                return "\n".join(lines)

            async def drop_sticker():
                if self._companion_store is None:
                    return "⚙ 最近没发过表情包"
                return self._companion_store.drop_last()

            async def notify_auto_error(exc):
                logger.error(f"私人 QQ 自动提交失败：{type(exc).__name__}")
                await send_text(
                    "这次没有成功生成回复，内容还保留着；稍后发 over 可以重试。"
                )

            try:
                outcome = await self._controller.handle_message(
                    sender_id=sender_id,
                    message_id=message_id,
                    parts=parts,
                    submitter=submit_turn,
                    deliver_sentence=deliver_sentence,
                    end_session=self._bridge_client.end_session,
                    status_provider=provide_status,
                    auto_error=notify_auto_error,
                    drop_handler=drop_sticker,
                )
            except BridgeClientConfigurationError:
                await send_text("本机桥接令牌还没有配置，刚才的内容仍然保留着。")
                return
            except BridgeTurnError:
                await send_text(
                    "这次没有成功生成回复，刚才的内容还保留着；稍后再发一次 over 就好。"
                )
                return
            except Exception as exc:
                logger.error(f"私人凛祢消息处理失败：{type(exc).__name__}")
                await send_text("这次没有成功提交，内容仍然保留着。")
                return

            if outcome.reply_text:
                await send_text(outcome.reply_text)
            if self._idle_session is not None:
                try:
                    if outcome.kind == InputOutcomeKind.SESSION_ENDED:
                        self._idle_session.record_manual_end(inbound_generation)
                    elif outcome.kind in {
                        InputOutcomeKind.SUBMITTED,
                        InputOutcomeKind.CANCELLED,
                    }:
                        await self._idle_session.check_once()
                except Exception as exc:
                    logger.warning(
                        f"私人 QQ 待封存聊天暂未结束：{type(exc).__name__}；后台会重试"
                    )

        finally:
            if scheduler is not None:
                scheduler.inbound_finished(incoming_id)

    async def terminate(self):
        proactive_task = getattr(self, "_proactive_task", None)
        if proactive_task is not None:
            proactive_task.cancel()
            with suppress(asyncio.CancelledError):
                await proactive_task
            self._proactive_task = None
        if self._sticker_test_task is not None:
            self._sticker_test_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._sticker_test_task
            self._sticker_test_task = None
        if self._controller is not None:
            await self._controller.close()
        if self._idle_session_task is not None:
            self._idle_session_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._idle_session_task
            self._idle_session_task = None
        if self._remote_probe_task is not None:
            self._remote_probe_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._remote_probe_task
            self._remote_probe_task = None
        judge = getattr(self, "_completion_judge", None)
        if judge is not None:
            await judge.close()
        if self._bridge_client is not None:
            await self._bridge_client.close()
