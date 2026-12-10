"""Find where people talk, so her line does not cover a character's dialogue.

The Python ``silero_vad`` package is not installed (``vad_model: null`` in
conf.yaml), so this runs the Silero v5 ONNX model that the desktop pet
already ships (``frontend/libs/silero_vad_v5.onnx``) with onnxruntime, which
is a declared dependency. Audio comes from the original file through ffmpeg
as 16 kHz mono. When anything is missing the caller simply skips the gaps.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Sequence

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512
CONTEXT_SAMPLES = 64

# Release rule: speech within 1 s after the planned moment → wait for the
# first pause of at least 0.8 s that starts within 6 s.
SPEECH_PROBE_SECONDS = 1.0
GAP_SECONDS = 0.8
MAX_WAIT_SECONDS = 6.0


def default_model_path(project_root: Path) -> Path:
    return Path(project_root) / "frontend" / "libs" / "silero_vad_v5.onnx"


class SileroSpeechFinder:
    """Speech intervals (seconds) in 16 kHz mono float audio."""

    def __init__(
        self,
        model_path: Path,
        *,
        threshold: float = 0.5,
        neg_threshold: float = 0.35,
        min_speech_ms: int = 250,
        min_silence_ms: int = 100,
        speech_pad_ms: int = 30,
        session=None,
    ) -> None:
        self.threshold = threshold
        self.neg_threshold = neg_threshold
        self.min_speech = int(SAMPLE_RATE * min_speech_ms / 1000)
        self.min_silence = int(SAMPLE_RATE * min_silence_ms / 1000)
        self.pad = int(SAMPLE_RATE * speech_pad_ms / 1000)
        if session is None:
            import onnxruntime

            options = onnxruntime.SessionOptions()
            options.inter_op_num_threads = 1
            options.intra_op_num_threads = 1
            session = onnxruntime.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
                sess_options=options,
            )
        self._session = session

    def probabilities(self, audio) -> list[float]:
        import numpy as np

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
        rate = np.array(SAMPLE_RATE, dtype=np.int64)
        result = []
        for offset in range(0, len(samples), FRAME_SAMPLES):
            frame = samples[offset : offset + FRAME_SAMPLES]
            if len(frame) < FRAME_SAMPLES:
                frame = np.pad(frame, (0, FRAME_SAMPLES - len(frame)))
            window = np.concatenate([context, frame.reshape(1, -1)], axis=1)
            output, state = self._session.run(
                None, {"input": window, "state": state, "sr": rate}
            )
            context = window[:, -CONTEXT_SAMPLES:]
            result.append(float(np.asarray(output).reshape(-1)[0]))
        return result

    def speech_segments(self, audio) -> list[tuple[float, float]]:
        probabilities = self.probabilities(audio)
        total = len(audio)
        segments: list[list[int]] = []
        triggered = False
        start = 0
        silence_from = 0
        for index, probability in enumerate(probabilities):
            position = index * FRAME_SAMPLES
            if probability >= self.threshold:
                silence_from = 0
                if not triggered:
                    triggered = True
                    start = position
                continue
            if triggered and probability < self.neg_threshold:
                if not silence_from:
                    silence_from = position
                if position - silence_from >= self.min_silence:
                    if silence_from - start >= self.min_speech:
                        segments.append([start, silence_from])
                    triggered = False
                    silence_from = 0
        if triggered and total - start >= self.min_speech:
            segments.append([start, total])
        padded: list[list[int]] = []
        for begin, end in segments:
            begin = max(0, begin - self.pad)
            end = min(total, end + self.pad)
            if padded and begin <= padded[-1][1]:
                padded[-1][1] = max(padded[-1][1], end)
            else:
                padded.append([begin, end])
        return [(begin / SAMPLE_RATE, end / SAMPLE_RATE) for begin, end in padded]


async def extract_pcm(path: str, start: float, duration: float, *, ffmpeg="ffmpeg"):
    """16 kHz mono float32 audio of [start, start+duration) from the original."""

    import numpy as np

    process = await asyncio.create_subprocess_exec(
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(path),
        "-t",
        f"{duration:.3f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "s16le",
        "-",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    data, _ = await process.communicate()
    if process.returncode != 0:
        raise RuntimeError(f"ffmpeg_exit_{process.returncode}")
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def release_time(at: float, speech: Sequence[Sequence[float]] | None) -> float:
    """When to start talking so a line planned for ``at`` avoids dialogue."""

    if not speech:
        return at
    intervals = sorted((float(s), float(e)) for s, e in speech if e > s)
    if not any(s < at + SPEECH_PROBE_SECONDS and e > at for s, e in intervals):
        return at
    merged: list[list[float]] = []
    for s, e in intervals:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    for index, (_, end) in enumerate(merged):
        if end < at or end > at + MAX_WAIT_SECONDS:
            continue
        following = merged[index + 1][0] if index + 1 < len(merged) else None
        if following is None or following - end >= GAP_SECONDS:
            return end
    return at
