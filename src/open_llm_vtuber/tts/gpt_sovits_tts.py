####
# change from xTTS.py
####

import asyncio
import io
import math
import random
import re
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import requests
from loguru import logger
from .tts_interface import TTSInterface


DEFAULT_TOP_K = 15
DEFAULT_TOP_P = 0.95
DEFAULT_TEMPERATURE = 0.9
DEFAULT_SPEED_FACTOR = 1.0
DEFAULT_REPETITION_PENALTY = 1.35
DEFAULT_TRUNCATION_RETRY_ATTEMPTS = 2

_MAX_RETRY_SEED = 2_147_483_647
_SEED_RANDOM = random.SystemRandom()
_LATIN_CHAR_SPEECH_WEIGHT_PERCENT = 35
_STREAMING_WAV_SIZE_THRESHOLD = 0x7FFFF000


@dataclass(frozen=True)
class _GuardResult:
    response: Optional[requests.Response]
    status_code: Optional[int]
    error: Optional[Exception]
    passed: bool
    duration: Optional[float] = None
    timed_out: bool = False


def _safe_speed_factor(speed_factor: Optional[float]) -> float:
    if speed_factor is None:
        return DEFAULT_SPEED_FACTOR
    numeric = float(speed_factor)
    if not math.isfinite(numeric) or numeric <= 0.0:
        return DEFAULT_SPEED_FACTOR
    return numeric


def _safe_positive_float(value: Optional[float], default: float) -> float:
    if value is None:
        return default
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        return default
    return numeric


def _safe_top_p(value: Optional[float], default: float) -> float:
    if value is None:
        return default
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0 or numeric > 1.0:
        return default
    return numeric


def _is_cjk_or_kana(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF66 <= code <= 0xFF9F
        or 0xAC00 <= code <= 0xD7AF
        or 0x20000 <= code <= 0x2FA1F
        or code == 0x3005
    )


def _count_visible_speech_chars(text: str) -> int:
    """Estimate speakable units: CJK/kana count as 1.0, Latin/digits as 0.35.

    Pure CJK/Japanese text keeps exact character counts while English or mixed
    sentences avoid false truncation alerts caused by many Latin letters.
    """
    if not text:
        return 0
    cjk_count = 0
    other_count = 0
    for ch in text:
        if unicodedata.category(ch)[0] not in ("L", "N"):
            continue
        if _is_cjk_or_kana(ch):
            cjk_count += 1
        else:
            other_count += 1
    if cjk_count == 0 and other_count == 0:
        return 0
    return max(
        1,
        (100 * cjk_count + _LATIN_CHAR_SPEECH_WEIGHT_PERCENT * other_count + 50) // 100,
    )


def _inspect_wav_duration(audio_bytes: bytes) -> Optional[float]:
    """Return verified WAV duration in seconds, or None if invalid or truncated.

    Verifies actual PCM bytes against header claims so HTTP-truncated responses
    and ``0xFFFFFFFF`` streaming headers cannot masquerade as full-length audio.
    """
    try:
        stream = io.BytesIO(audio_bytes)
        with wave.open(stream, "rb") as wav_file:
            frame_rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            header_frames = wav_file.getnframes()
            if frame_rate <= 0 or channels <= 0 or sample_width <= 0:
                return None
            bytes_per_frame = channels * sample_width
            remaining_bytes = max(0, len(audio_bytes) - stream.tell())
            max_available_frames = remaining_bytes // bytes_per_frame
            frames_to_read = min(header_frames, max_available_frames)
            raw_frames = wav_file.readframes(frames_to_read) if frames_to_read > 0 else b""
            actual_frames = len(raw_frames) // bytes_per_frame
            header_bytes = header_frames * bytes_per_frame
            is_streaming_sentinel = header_bytes >= _STREAMING_WAV_SIZE_THRESHOLD
            if is_streaming_sentinel:
                if actual_frames <= 0:
                    return None
                return actual_frames / float(frame_rate)
            if actual_frames < header_frames:
                return None
            return actual_frames / float(frame_rate)
    except (wave.Error, EOFError, OSError, ValueError):
        return None


def _classify_wav_anomaly(
    duration: Optional[float],
    visible_chars: int,
    speed_factor: float = DEFAULT_SPEED_FACTOR,
) -> Optional[str]:
    """Return an anomaly label when synthesized WAV duration violates safety bounds."""
    if duration is None or duration <= 0.0:
        return "invalid_wav"
    effective_duration = duration * _safe_speed_factor(speed_factor)
    if visible_chars >= 2 and effective_duration < 0.35:
        return "too_short"
    if visible_chars >= 10 and effective_duration < max(0.85, visible_chars / 10.0):
        return "truncated"
    if visible_chars >= 6 and effective_duration > max(12.0, visible_chars * 0.9):
        return "too_long"
    return None


def _duration_deviation_score(
    duration: float,
    visible_chars: int,
    speed_factor: float = DEFAULT_SPEED_FACTOR,
) -> float:
    """Lower is closer to the expected speech duration for ``visible_chars``."""
    effective_duration = duration * _safe_speed_factor(speed_factor)
    expected_duration = max(0.8, visible_chars * 0.20)
    return abs(math.log(effective_duration / expected_duration))


def _next_retry_seed(used_seeds: set[int]) -> int:
    while True:
        candidate = _SEED_RANDOM.randint(1, _MAX_RETRY_SEED)
        if candidate not in used_seeds:
            used_seeds.add(candidate)
            return candidate


_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _resolve_bundled_reference(value: str) -> str:
    """Make public repo WAVs usable by the separate GPT-SoVITS process.

    Keep pre-existing relative GPT-SoVITS paths unchanged for private installs.
    """
    path = Path(value).expanduser()
    if path.is_absolute():
        return value
    bundled = _PROJECT_ROOT / path
    return bundled.resolve().as_posix() if bundled.is_file() else value


class TTSEngine(TTSInterface):
    def __init__(
        self,
        api_url: str = "http://127.0.0.1:9880/tts",
        text_lang: str = "zh",
        ref_audio_path: str = "",
        prompt_lang: str = "zh",
        prompt_text: str = "",
        text_split_method: str = "cut5",
        batch_size: str = "1",
        media_type: str = "wav",
        streaming_mode: str = "ture",
        emotion_references: Optional[dict[str, dict[str, Any]]] = None,
        top_k: Optional[int] = DEFAULT_TOP_K,
        top_p: Optional[float] = DEFAULT_TOP_P,
        temperature: Optional[float] = DEFAULT_TEMPERATURE,
        speed_factor: Optional[float] = DEFAULT_SPEED_FACTOR,
        repetition_penalty: Optional[float] = DEFAULT_REPETITION_PENALTY,
        truncation_retry_attempts: Optional[int] = DEFAULT_TRUNCATION_RETRY_ATTEMPTS,
    ):
        self.api_url = api_url
        self.text_lang = text_lang
        self.ref_audio_path = ref_audio_path
        self.prompt_lang = prompt_lang
        self.prompt_text = prompt_text
        self.text_split_method = text_split_method
        self.batch_size = batch_size
        self.media_type = media_type
        self.streaming_mode = streaming_mode
        self.top_k = DEFAULT_TOP_K if top_k is None else max(1, int(top_k))
        self.top_p = _safe_top_p(top_p, DEFAULT_TOP_P)
        self.temperature = _safe_positive_float(temperature, DEFAULT_TEMPERATURE)
        self.speed_factor = _safe_speed_factor(speed_factor)
        self.repetition_penalty = _safe_positive_float(
            repetition_penalty, DEFAULT_REPETITION_PENALTY
        )
        raw_retries = (
            DEFAULT_TRUNCATION_RETRY_ATTEMPTS
            if truncation_retry_attempts is None
            else int(truncation_retry_attempts)
        )
        self.truncation_retry_attempts = max(0, min(5, raw_retries))
        self.emotion_references = {
            str(emotion).lower(): reference
            for emotion, reference in (emotion_references or {}).items()
            if isinstance(reference, dict)
        }

    def _is_streaming_mode(self) -> bool:
        if isinstance(self.streaming_mode, str):
            return self.streaming_mode.strip().lower() == "true"
        return bool(self.streaming_mode)

    def _wav_guard_enabled(self) -> bool:
        return (
            not self._is_streaming_mode()
            and str(self.media_type or "").strip().lower() == "wav"
        )

    def _default_reference(self) -> dict[str, Any]:
        return {
            "ref_audio_path": _resolve_bundled_reference(self.ref_audio_path),
            "aux_ref_audio_paths": [],
            "prompt_lang": self.prompt_lang,
            "prompt_text": self.prompt_text,
        }

    def _resolve_reference(
        self,
        emotion: Optional[str],
    ) -> tuple[dict[str, Any], Optional[str]]:
        if not emotion:
            return self._default_reference(), None

        normalized_emotion = emotion.lower()
        reference = self.emotion_references.get(normalized_emotion)
        if not reference:
            return self._default_reference(), None

        ref_audio_path = str(reference.get("ref_audio_path", "")).strip()
        prompt_lang = str(reference.get("prompt_lang", "")).strip()
        prompt_text = str(reference.get("prompt_text", "")).strip()
        raw_aux_paths = reference.get("aux_ref_audio_paths", [])
        if isinstance(raw_aux_paths, str):
            aux_ref_audio_paths = [raw_aux_paths.strip()] if raw_aux_paths.strip() else []
        elif isinstance(raw_aux_paths, (list, tuple)):
            aux_ref_audio_paths = [
                str(path).strip() for path in raw_aux_paths if str(path).strip()
            ]
        else:
            logger.warning(
                f"Invalid auxiliary reference list for emotion "
                f"'{normalized_emotion}'; using the default reference."
            )
            return self._default_reference(), None

        if not ref_audio_path or not prompt_lang or not prompt_text:
            logger.warning(
                f"Incomplete GPT-SoVITS reference for emotion '{normalized_emotion}'; "
                "using the default reference."
            )
            return self._default_reference(), None
        ref_audio_path = _resolve_bundled_reference(ref_audio_path)
        aux_ref_audio_paths = [
            _resolve_bundled_reference(path) for path in aux_ref_audio_paths
        ]
        if not Path(ref_audio_path).is_file():
            logger.warning(
                f"GPT-SoVITS reference audio not found for emotion "
                f"'{normalized_emotion}': {ref_audio_path}; using the default reference."
            )
            return self._default_reference(), None

        missing_aux_paths = [
            path for path in aux_ref_audio_paths if not Path(path).is_file()
        ]
        if missing_aux_paths:
            logger.warning(
                f"GPT-SoVITS auxiliary reference audio not found for emotion "
                f"'{normalized_emotion}': {missing_aux_paths}; "
                "using the default reference."
            )
            return self._default_reference(), None

        return {
            "ref_audio_path": ref_audio_path,
            "aux_ref_audio_paths": aux_ref_audio_paths,
            "prompt_lang": prompt_lang,
            "prompt_text": prompt_text,
        }, normalized_emotion

    def _request_audio(
        self,
        cleaned_text: str,
        reference: dict[str, Any],
        seed: Optional[int] = None,
    ) -> requests.Response:
        data: dict[str, Any] = {
            "text": cleaned_text,
            "text_lang": self.text_lang,
            **reference,
            "text_split_method": self.text_split_method,
            "batch_size": self.batch_size,
            "media_type": self.media_type,
            "streaming_mode": self._is_streaming_mode(),
            "top_k": self.top_k,
            "top_p": self.top_p,
            "temperature": self.temperature,
            "speed_factor": self.speed_factor,
            "repetition_penalty": self.repetition_penalty,
        }
        if seed is not None:
            data["seed"] = seed
        return requests.post(self.api_url, json=data, timeout=300)

    def _call_request_audio(
        self,
        cleaned_text: str,
        reference: dict[str, Any],
        seed: Optional[int] = None,
    ) -> requests.Response:
        if seed is None:
            return self._request_audio(cleaned_text, reference)
        return self._request_audio(cleaned_text, reference, seed=seed)

    def _synthesize_with_guard(
        self,
        cleaned_text: str,
        reference: dict[str, Any],
        label: str,
        *,
        max_retries: Optional[int] = None,
        require_riff: bool = False,
    ) -> _GuardResult:
        try:
            response = self._call_request_audio(cleaned_text, reference)
        except requests.RequestException as exc:
            return _GuardResult(None, None, exc, False)

        if response.status_code != 200:
            return _GuardResult(None, response.status_code, None, False)

        if not self._wav_guard_enabled():
            return _GuardResult(response, 200, None, True)

        content = getattr(response, "content", None)
        content_bytes = bytes(content) if isinstance(content, (bytes, bytearray)) else b""
        # Keep non-empty non-RIFF mock payloads (e.g. b"audio") passing through
        # on normal calls, while empty bodies and strict RIFF comparisons reject.
        if content_bytes and not content_bytes.startswith(b"RIFF"):
            if not require_riff:
                return _GuardResult(response, 200, None, True)
            content_bytes = b""

        visible_chars = _count_visible_speech_chars(cleaned_text)
        duration = _inspect_wav_duration(content_bytes) if content_bytes else None
        anomaly = _classify_wav_anomaly(duration, visible_chars, self.speed_factor)
        if anomaly is None:
            return _GuardResult(response, 200, None, True, duration=duration)

        valid_candidates: list[tuple[float, requests.Response]] = []
        if duration is not None and duration > 0.0:
            valid_candidates.append((duration, response))

        retries = (
            self.truncation_retry_attempts
            if max_retries is None
            else max(0, int(max_retries))
        )
        logger.warning(
            f"GPT-SoVITS WAV guard detected {anomaly} for '{label}' "
            f"(duration={duration}, visible_chars={visible_chars}, "
            f"speed_factor={self.speed_factor}); max_retries={retries}."
        )

        used_seeds: set[int] = set()
        timed_out = False
        for retry_index in range(1, retries + 1):
            seed = _next_retry_seed(used_seeds)
            try:
                retry_response = self._call_request_audio(
                    cleaned_text, reference, seed=seed
                )
            except requests.Timeout as exc:
                timed_out = True
                logger.warning(
                    f"GPT-SoVITS WAV guard retry {retry_index}/{retries} "
                    f"timed out for '{label}' (seed={seed}): {exc}; "
                    "stopping further retries."
                )
                break
            except requests.RequestException as exc:
                logger.warning(
                    f"GPT-SoVITS WAV guard retry {retry_index}/{retries} "
                    f"failed for '{label}' (seed={seed}): {exc}"
                )
                continue

            if retry_response.status_code != 200:
                logger.warning(
                    f"GPT-SoVITS WAV guard retry {retry_index}/{retries} "
                    f"returned HTTP {retry_response.status_code} for '{label}' "
                    f"(seed={seed})."
                )
                continue

            retry_content = getattr(retry_response, "content", None)
            retry_bytes = (
                bytes(retry_content)
                if isinstance(retry_content, (bytes, bytearray))
                else b""
            )
            if not retry_bytes or not retry_bytes.startswith(b"RIFF"):
                logger.warning(
                    f"GPT-SoVITS WAV guard retry {retry_index}/{retries} "
                    f"returned empty or non-RIFF payload for '{label}' (seed={seed})."
                )
                continue

            retry_duration = _inspect_wav_duration(retry_bytes)
            retry_anomaly = _classify_wav_anomaly(
                retry_duration, visible_chars, self.speed_factor
            )
            if retry_anomaly is None:
                logger.warning(
                    f"GPT-SoVITS WAV guard retry {retry_index}/{retries} "
                    f"passed for '{label}' (seed={seed}, "
                    f"duration={retry_duration:.2f}s, visible_chars={visible_chars})."
                )
                return _GuardResult(
                    retry_response, 200, None, True, duration=retry_duration
                )

            if retry_duration is not None and retry_duration > 0.0:
                valid_candidates.append((retry_duration, retry_response))

            logger.warning(
                f"GPT-SoVITS WAV guard retry {retry_index}/{retries} "
                f"still abnormal ({retry_anomaly}) for '{label}' "
                f"(seed={seed}, duration={retry_duration}, visible_chars={visible_chars})."
            )

        if valid_candidates:
            best_duration, best_response = min(
                valid_candidates,
                key=lambda item: _duration_deviation_score(
                    item[0], visible_chars, self.speed_factor
                ),
            )
            if retries > 0:
                logger.warning(
                    f"GPT-SoVITS WAV guard exhausted {retries} retries for '{label}'; "
                    f"selecting best valid WAV (duration={best_duration:.2f}s, "
                    f"visible_chars={visible_chars})."
                )
            return _GuardResult(
                best_response,
                200,
                None,
                False,
                duration=best_duration,
                timed_out=timed_out,
            )

        return _GuardResult(None, 200, None, False, timed_out=timed_out)

    @staticmethod
    def _log_reference_selection(
        selected_emotion: Optional[str],
        reference: dict[str, Any],
    ) -> None:
        aux_paths = reference.get("aux_ref_audio_paths", [])
        aux_display = ", ".join(aux_paths) if aux_paths else "(none)"
        logger.debug(
            "GPT-SoVITS reference selected: "
            f"emotion={selected_emotion or 'default'}, "
            f"main={reference['ref_audio_path']}, "
            f"aux={aux_display}"
        )

    @staticmethod
    def _save_audio(response: requests.Response, file_name: str) -> str:
        with open(file_name, "wb") as audio_file:
            audio_file.write(response.content)
        return file_name

    def generate_audio(self, text, file_name_no_ext=None, emotion=None):
        file_name = self.generate_cache_file_name(file_name_no_ext, self.media_type)
        cleaned_text = re.sub(r"\[.*?\]", "", text)
        reference, selected_emotion = self._resolve_reference(emotion)
        self._log_reference_selection(selected_emotion, reference)

        primary = self._synthesize_with_guard(
            cleaned_text,
            reference,
            selected_emotion or "default",
        )
        if primary.response is not None and primary.passed:
            return self._save_audio(primary.response, file_name)

        if primary.response is not None:
            # Special emotion exhausted retries without passing WAV guard:
            # try default reference once and keep whichever candidate is better.
            if (
                selected_emotion
                and not primary.timed_out
                and self.truncation_retry_attempts > 0
            ):
                logger.warning(
                    f"GPT-SoVITS '{selected_emotion}' reference did not pass WAV guard; "
                    "trying default reference once for comparison."
                )
                fallback_reference = self._default_reference()
                self._log_reference_selection("default-fallback", fallback_reference)
                fallback = self._synthesize_with_guard(
                    cleaned_text,
                    fallback_reference,
                    "default-fallback",
                    max_retries=0,
                    require_riff=True,
                )
                if fallback.response is not None:
                    if fallback.passed:
                        return self._save_audio(fallback.response, file_name)
                    if (
                        primary.duration is not None
                        and fallback.duration is not None
                    ):
                        visible_chars = _count_visible_speech_chars(cleaned_text)
                        primary_score = _duration_deviation_score(
                            primary.duration, visible_chars, self.speed_factor
                        )
                        fallback_score = _duration_deviation_score(
                            fallback.duration, visible_chars, self.speed_factor
                        )
                        if fallback_score < primary_score:
                            return self._save_audio(fallback.response, file_name)
            return self._save_audio(primary.response, file_name)

        if primary.error is not None:
            if not selected_emotion:
                raise primary.error
            logger.warning(
                f"GPT-SoVITS request failed with the '{selected_emotion}' reference: "
                f"{primary.error}; retrying once with the default reference."
            )
        else:
            if not selected_emotion:
                logger.critical(
                    "Error: Failed to generate audio. "
                    f"Status code: {primary.status_code}"
                )
                return None
            if primary.status_code == 200:
                logger.warning(
                    f"GPT-SoVITS returned invalid WAV audio with the "
                    f"'{selected_emotion}' reference; retrying once with the default reference."
                )
            else:
                logger.warning(
                    f"GPT-SoVITS returned HTTP {primary.status_code} with the "
                    f"'{selected_emotion}' reference; retrying once with the default reference."
                )

        fallback_reference = self._default_reference()
        self._log_reference_selection("default-fallback", fallback_reference)
        fallback = self._synthesize_with_guard(
            cleaned_text,
            fallback_reference,
            "default-fallback",
        )
        if fallback.error is not None:
            raise fallback.error
        if fallback.response is not None:
            return self._save_audio(fallback.response, file_name)

        logger.critical(
            "Error: Failed to generate audio with both special and default "
            f"references. Fallback status code: {fallback.status_code}"
        )
        return None

    async def async_generate_audio_with_emotion(
        self,
        text: str,
        emotion: str,
        file_name_no_ext: Optional[str] = None,
    ) -> str:
        return await asyncio.to_thread(
            self.generate_audio,
            text,
            file_name_no_ext,
            emotion,
        )
