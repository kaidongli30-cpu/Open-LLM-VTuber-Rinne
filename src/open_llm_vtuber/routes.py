import asyncio
import os
import json
import shutil
from pathlib import Path
from uuid import uuid4
import numpy as np
from datetime import datetime
from fastapi import APIRouter, WebSocket, UploadFile, File, Response, Form
from starlette.responses import JSONResponse, FileResponse
from starlette.websockets import WebSocketDisconnect
from loguru import logger
from .service_context import ServiceContext
from .rinne_renderer_profile import apply_active_rinne_emotion_map
from .websocket_handler import WebSocketHandler
from .privacy_logging import text_log_fields
from .proxy_handler import ProxyHandler
from .file_library import (
    MAX_VIDEO_FILE_BYTES,
    get_library_root,
    find_library_files,
    kind_for_filename,
    list_library_folders,
    list_library_files,
    save_upload,
    save_upload_path,
)
from .video_media import VideoMediaError, prepare_ordinary_video, probe_video


def _file_inside(root: str, relative_path: str) -> str | None:
    """Return the file's full path, or None when it is missing or outside root.

    The check is on the path text alone, so an address that points elsewhere
    (``..``, a drive, a network share) is refused before the disk is touched.
    """
    base = os.path.abspath(root)
    full_path = os.path.abspath(os.path.join(base, relative_path))
    if not full_path.startswith(base + os.sep):
        return None
    return full_path if os.path.isfile(full_path) else None


def _load_live2d_models_from_model_dict() -> list[dict]:
    """Load Live2D model metadata from model_dict.json when available."""
    model_dict_path = "model_dict.json"
    if not os.path.isfile(model_dict_path):
        return []

    try:
        with open(model_dict_path, "r", encoding="utf-8") as f:
            model_entries = apply_active_rinne_emotion_map(json.load(f))
    except Exception as e:
        logger.warning(f"Failed to read {model_dict_path}: {e}")
        return []

    if not isinstance(model_entries, list):
        logger.warning(f"Unexpected format in {model_dict_path}: expected a list")
        return []

    supported_extensions = [".png", ".jpg", ".jpeg"]
    valid_characters = []

    for entry in model_entries:
        if not isinstance(entry, dict):
            continue

        name = entry.get("name")
        model_url = entry.get("url")
        if not name or not model_url or not isinstance(model_url, str):
            continue

        local_model_path = model_url.lstrip("/").replace("/", os.sep)
        if not os.path.isfile(local_model_path):
            logger.warning(
                f"Skipping Live2D model '{name}' because file does not exist: {local_model_path}"
            )
            continue

        model_dir = os.path.dirname(local_model_path)
        character_dir = os.path.join("live2d-models", name)

        avatar_file = None
        avatar_candidates = []
        for ext in supported_extensions:
            avatar_candidates.extend(
                [
                    os.path.join(model_dir, f"{name}{ext}"),
                    os.path.join(model_dir, f"icon{ext}"),
                    os.path.join(character_dir, f"{name}{ext}"),
                    os.path.join(character_dir, f"icon{ext}"),
                ]
            )

        for avatar_path in avatar_candidates:
            if os.path.isfile(avatar_path):
                avatar_file = avatar_path.replace("\\", "/")
                break

        valid_characters.append(
            {
                "name": name,
                "avatar": avatar_file,
                "model_path": model_url,
            }
        )

    return valid_characters


def _scan_live2d_models_from_directory() -> list[dict]:
    """Fallback scan for legacy directory layouts when model_dict.json is unavailable."""
    live2d_dir = "live2d-models"
    if not os.path.exists(live2d_dir):
        return []

    supported_extensions = [".png", ".jpg", ".jpeg"]
    valid_characters = []

    for entry in os.scandir(live2d_dir):
        if not entry.is_dir():
            continue

        folder_name = entry.name.replace("\\", "/")
        runtime_dir = os.path.join(live2d_dir, folder_name, "runtime")
        model_candidates = [
            os.path.join(live2d_dir, folder_name, f"{folder_name}.model3.json"),
            os.path.join(runtime_dir, f"{folder_name}.model3.json"),
        ]

        model3_file = next((p for p in model_candidates if os.path.isfile(p)), None)
        if not model3_file and os.path.isdir(runtime_dir):
            runtime_models = [
                os.path.join(runtime_dir, f)
                for f in os.listdir(runtime_dir)
                if f.endswith(".model3.json")
            ]
            if runtime_models:
                model3_file = runtime_models[0]

        if not model3_file:
            continue

        avatar_file = None
        for ext in supported_extensions:
            avatar_candidates = [
                os.path.join(os.path.dirname(model3_file), f"{folder_name}{ext}"),
                os.path.join(os.path.dirname(model3_file), f"icon{ext}"),
                os.path.join(live2d_dir, folder_name, f"{folder_name}{ext}"),
                os.path.join(live2d_dir, folder_name, f"icon{ext}"),
            ]
            avatar_file = next(
                (p.replace("\\", "/") for p in avatar_candidates if os.path.isfile(p)),
                None,
            )
            if avatar_file:
                break

        valid_characters.append(
            {
                "name": folder_name,
                "avatar": avatar_file,
                "model_path": f"/{model3_file.replace(os.sep, '/')}",
            }
        )

    return valid_characters


def init_app_info_routes() -> APIRouter:
    router = APIRouter()
    try:
        from .app_version import APP_VERSION
    except ModuleNotFoundError as error:
        if error.name != f"{__package__}.app_version":
            raise
        # The release owns this file. Private installs without it keep their routes.
        return router

    @router.get("/api/rinne-app-version")
    def get_app_version() -> dict[str, str]:
        return {"product": "Open-LLM-VTuber-Rinne", "version": APP_VERSION}

    return router


def init_client_ws_route(
    default_context_cache: ServiceContext,
    ws_handler: WebSocketHandler | None = None,
) -> APIRouter:
    """
    Create and return API routes for handling the `/client-ws` WebSocket connections.

    Args:
        default_context_cache: Default service context cache for new sessions.

    Returns:
        APIRouter: Configured router with WebSocket endpoint.
    """

    router = APIRouter()
    ws_handler = ws_handler or WebSocketHandler(default_context_cache)

    @router.websocket("/client-ws")
    async def websocket_endpoint(websocket: WebSocket):
        """WebSocket endpoint for client connections"""
        await websocket.accept()
        client_uid = str(uuid4())

        try:
            await ws_handler.handle_new_connection(websocket, client_uid)
            await ws_handler.handle_websocket_communication(websocket, client_uid)
        except WebSocketDisconnect:
            await ws_handler.handle_disconnect(client_uid)
        except Exception as e:
            logger.error(f"Error in WebSocket connection: {e}")
            await ws_handler.handle_disconnect(client_uid)
            raise

    return router


def init_proxy_route(server_url: str) -> APIRouter:
    """
    Create and return API routes for handling proxy connections.

    Args:
        server_url: The WebSocket URL of the actual server

    Returns:
        APIRouter: Configured router with proxy WebSocket endpoint
    """
    router = APIRouter()
    proxy_handler = ProxyHandler(server_url)

    @router.websocket("/proxy-ws")
    async def proxy_endpoint(websocket: WebSocket):
        """WebSocket endpoint for proxy connections"""
        try:
            await proxy_handler.handle_client_connection(websocket)
        except Exception as e:
            logger.error(f"Error in proxy connection: {e}")
            raise

    return router


def init_library_routes() -> APIRouter:
    """Routes for explicit user uploads into Rinne's local file library."""

    router = APIRouter()

    @router.get("/library/files")
    async def list_library(kind: str = "all", folder: str = "", name: str = ""):
        try:
            if name:
                files = find_library_files(name, kind=kind)
            else:
                files = list_library_files(kind=kind, folder=folder)
            return JSONResponse({"files": files})
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @router.get("/library/folders")
    async def list_library_folders_route(
        kind: str = "all",
        folder: str = "",
        recursive: bool = False,
    ):
        try:
            folders = list_library_folders(
                kind=kind,
                folder=folder,
                recursive=recursive,
            )
            return JSONResponse({"folders": folders})
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @router.post("/library/upload")
    async def upload_library_file(
        file: UploadFile = File(...),
        kind: str = Form("auto"),
        subdir: str = Form("待整理"),
        video_mode: str = Form("normal"),
    ):
        incoming_dir: Path | None = None
        try:
            filename = file.filename or ""
            detected_kind = kind_for_filename(filename)
            requested_kind = detected_kind if kind == "auto" else kind
            if requested_kind == "video":
                if detected_kind != "video":
                    raise ValueError("video filename extension is unsupported")
                if video_mode not in {"normal", "original"}:
                    raise ValueError("video_mode must be normal or original")

                incoming_dir = get_library_root() / ".incoming" / uuid4().hex
                incoming_dir.mkdir(parents=True, exist_ok=False)
                staged_path = incoming_dir / Path(filename).name
                total = 0
                with staged_path.open("wb") as destination:
                    while chunk := await file.read(1024 * 1024):
                        total += len(chunk)
                        if total > MAX_VIDEO_FILE_BYTES:
                            raise ValueError(
                                "video exceeds the 2048 MB local library limit"
                            )
                        destination.write(chunk)

                if video_mode == "original":
                    await asyncio.to_thread(probe_video, staged_path)
                    prepared_path = staged_path
                    saved_name = Path(filename).name
                    saved_mime = file.content_type
                else:
                    prepared_path = incoming_dir / f"prepared-{Path(filename).stem}.mp4"
                    await asyncio.to_thread(
                        prepare_ordinary_video, staged_path, prepared_path
                    )
                    saved_name = f"{Path(filename).stem}.mp4"
                    saved_mime = "video/mp4"

                record = await asyncio.to_thread(
                    save_upload_path,
                    saved_name,
                    prepared_path,
                    mime_type=saved_mime,
                    kind="video",
                    subdir=subdir,
                )
                record["video_mode"] = video_mode
                record["source_size"] = total
                return JSONResponse({"file": record})

            contents = await file.read()
            record = save_upload(
                filename,
                contents,
                mime_type=file.content_type,
                kind=kind,
                subdir=subdir,
            )
            return JSONResponse({"file": record})
        except (ValueError, OSError, VideoMediaError) as exc:
            logger.warning(f"Library upload rejected: {exc}")
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            logger.exception(f"Library upload failed: {exc}")
            return JSONResponse({"error": "library upload failed"}, status_code=500)
        finally:
            if incoming_dir is not None:
                await asyncio.to_thread(shutil.rmtree, incoming_dir, True)

    return router


def init_webtool_routes(default_context_cache: ServiceContext) -> APIRouter:
    """
    Create and return API routes for handling web tool interactions.

    Args:
        default_context_cache: Default service context cache for new sessions.

    Returns:
        APIRouter: Configured router with WebSocket endpoint.
    """

    router = APIRouter()

    @router.get("/web-tool")
    async def web_tool_redirect():
        """Redirect /web-tool to /web_tool/index.html"""
        return Response(status_code=302, headers={"Location": "/web-tool/index.html"})

    @router.get("/web_tool")
    async def web_tool_redirect_alt():
        """Redirect /web_tool to /web_tool/index.html"""
        return Response(status_code=302, headers={"Location": "/web-tool/index.html"})

    @router.get("/undefined/{file_path:path}")
    async def mobile_live2d_fallback(file_path: str):
        """
        处理手机 Safari 的 Live2D 路径 bug。
        手机端前端 JS 会将模型路径错误构建为 /undefined/undefined.model3.json，
        此路由将所有 /undefined/* 请求重定向到凛祢模型的真实文件。
        """
        # 文件名中的 undefined.model3.json 需要映射为 rinne.model3.json
        actual_path = file_path.replace("undefined.model3.json", "rinne.model3.json")
        full_path = _file_inside(os.path.join("live2d-models", "rinne"), actual_path)
        if full_path is not None:
            logger.debug(f"[Mobile Live2D] {file_path} -> {full_path}")
            return FileResponse(full_path)

        logger.warning(f"[Mobile Live2D] 文件未找到: {file_path}")
        return Response(status_code=404)

    @router.get("/models/{file_path:path}")
    async def mobile_live2d_models_fallback(file_path: str):
        """
        处理手机端将 /live2d-models/ 错误请求为 /models/ 的情况
        """
        full_path = _file_inside("live2d-models", file_path)
        if full_path is not None:
            logger.debug(f"[Mobile Live2D /models] {file_path} -> {full_path}")
            return FileResponse(full_path)
        logger.warning(f"[Mobile Live2D /models] 文件未找到: {file_path}")
        return Response(status_code=404)

    @router.get("/live2d-models/info")
    async def get_live2d_folder_info():
        """Get information about available Live2D models"""
        if not os.path.exists("live2d-models"):
            return JSONResponse(
                {"error": "Live2D models directory not found"}, status_code=404
            )

        valid_characters = _load_live2d_models_from_model_dict()
        if not valid_characters:
            valid_characters = _scan_live2d_models_from_directory()

        return JSONResponse(
            {
                "type": "live2d-models/info",
                "count": len(valid_characters),
                "characters": valid_characters,
            }
        )

    @router.post("/asr")
    async def transcribe_audio(file: UploadFile = File(...)):
        """
        Endpoint for transcribing audio using the ASR engine
        """
        logger.info(
            "Received audio file for transcription: filename_present={}",
            bool(file.filename),
        )

        try:
            contents = await file.read()

            # Validate minimum file size
            if len(contents) < 44:  # Minimum WAV header size
                raise ValueError("Invalid WAV file: File too small")

            # Decode the WAV header and get actual audio data
            wav_header_size = 44  # Standard WAV header size
            audio_data = contents[wav_header_size:]

            # Validate audio data size
            if len(audio_data) % 2 != 0:
                raise ValueError("Invalid audio data: Buffer size must be even")

            # Convert to 16-bit PCM samples to float32
            try:
                audio_array = (
                    np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
                    / 32768.0
                )
            except ValueError as e:
                raise ValueError(
                    f"Audio format error: {str(e)}. Please ensure the file is 16-bit PCM WAV format."
                )

            # Validate audio data
            if len(audio_array) == 0:
                raise ValueError("Empty audio data")

            text = await default_context_cache.asr_engine.async_transcribe_np(
                audio_array
            )
            logger.info("Transcription completed: {}", text_log_fields(text))
            return {"text": text}

        except ValueError as e:
            logger.error(f"Audio format error: {e}")
            return Response(
                content=json.dumps({"error": str(e)}),
                status_code=400,
                media_type="application/json",
            )
        except Exception as e:
            logger.error(f"Error during transcription: {e}")
            return Response(
                content=json.dumps(
                    {"error": "Internal server error during transcription"}
                ),
                status_code=500,
                media_type="application/json",
            )

    @router.websocket("/tts-ws")
    async def tts_endpoint(websocket: WebSocket):
        """WebSocket endpoint for TTS generation"""
        await websocket.accept()
        logger.info("TTS WebSocket connection established")

        try:
            while True:
                data = await websocket.receive_json()
                text = data.get("text")
                if not text:
                    continue

                logger.info("Received text for TTS: {}", text_log_fields(text))

                # Split text into sentences
                sentences = [s.strip() for s in text.split(".") if s.strip()]

                try:
                    # Generate and send audio for each sentence
                    for sentence in sentences:
                        sentence = sentence + "."  # Add back the period
                        file_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid4())[:8]}"
                        audio_path = (
                            await default_context_cache.tts_engine.async_generate_audio(
                                text=sentence, file_name_no_ext=file_name
                            )
                        )
                        logger.info(
                            f"Generated audio for sentence: {sentence} at: {audio_path}"
                        )

                        await websocket.send_json(
                            {
                                "status": "partial",
                                "audioPath": audio_path,
                                "text": sentence,
                            }
                        )

                    # Send completion signal
                    await websocket.send_json({"status": "complete"})

                except Exception as e:
                    logger.error(f"Error generating TTS: {e}")
                    await websocket.send_json({"status": "error", "message": str(e)})

        except WebSocketDisconnect:
            logger.info("TTS WebSocket client disconnected")
        except Exception as e:
            logger.error(f"Error in TTS WebSocket connection: {e}")
            await websocket.close()

    return router
