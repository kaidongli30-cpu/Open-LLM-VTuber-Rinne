"""v56 input preparation; no album or history writes."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..runtime_paths import configured_runtime_root, runtime_model_path


def stamp(x):
    try:
        return datetime.fromisoformat(str(x).replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return None


def build_context(data, idx):
    """Exactly prepare.py's context.txt window, clipping and serialization."""
    lo = hi = idx
    for k in range(idx - 1, max(-1, idx - 5), -1):
        a, b = stamp(data[k].get("timestamp")), stamp(data[k + 1].get("timestamp"))
        if a is not None and b is not None and abs(b - a) > 3600:
            break
        lo = k
    for k in range(idx + 1, min(len(data), idx + 7)):
        a, b = stamp(data[k - 1].get("timestamp")), stamp(data[k].get("timestamp"))
        if a is not None and b is not None and abs(b - a) > 3600:
            break
        hi = k
    lines = []
    for k in range(lo, hi + 1):
        m = data[k]
        c = m.get("content", "")
        if m.get("role") not in ("human", "ai") or not c:
            continue
        if not isinstance(c, str):
            c = json.dumps(c, ensure_ascii=False)
        c = c[:400] + ("……" if len(c) > 400 else "")
        lines.append(
            ("用户：" if m["role"] == "human" else "凛祢：")
            + c
            + ("（← 就是这条发来的）" if k == idx else "")
        )
    return "\n".join(lines)[:3000]


@dataclass(frozen=True)
class PreparedInput:
    image: Path | None = None
    contact_image: Path | None = None
    transcript: str = "（没有声音）"
    duration: float | None = None


async def run(args):
    """Cancellation kills and reaps our child before scratch can be removed."""
    process = await asyncio.create_subprocess_exec(
        *map(str, args),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        stdout, _ = await process.communicate()
        if process.returncode:
            raise ChildProcessError("media preparation child failed")
        return stdout
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def image(src, dst, size, sec=None):
    from ..video_media import _executable

    args = [_executable("ffmpeg"), "-nostdin", "-v", "error", "-y"]
    if sec is not None:
        args += ["-ss", str(sec)]
    args += [
        "-i",
        str(src),
        "-frames:v",
        "1",
        "-vf",
        f"scale=w='min({size},iw)':h='min({size},ih)':force_original_aspect_ratio=decrease",
        str(dst),
    ]
    await run(args)


SENSEVOICE_RELATIVE = "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"


def _sensevoice_model_root(model_root=None):
    if model_root is not None:
        if configured_runtime_root() is None:
            return model_root
        return Path(runtime_model_path(str(model_root)))
    if configured_runtime_root() is not None:
        return Path(runtime_model_path(SENSEVOICE_RELATIVE))
    root = Path(__file__).resolve().parents[3]
    if not (root / SENSEVOICE_RELATIVE).is_dir():
        root = Path(sys.prefix).parent
    return root / SENSEVOICE_RELATIVE


# Isolated, killable local ASR. The recognition settings and 500-character cap
# are the original prepare.py settings; stdout is only its JSON return value.
ASR_CHILD = """
import json,sys,wave
from pathlib import Path
import numpy as np
import sherpa_onnx
model=Path(sys.argv[1]);config=list(model.glob('model*.onnx'));assert config
recognizer=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(config[0]),tokens=str(model/'tokens.txt'),num_threads=2,use_itn=True,debug=False,provider='cpu')
with wave.open(sys.argv[2],'rb') as w:samples=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16).astype(np.float32)/32768
stream=recognizer.create_stream();stream.accept_waveform(16000,samples);recognizer.decode_stream(stream)
print(json.dumps(stream.result.text[:500],ensure_ascii=True))
"""


async def prepare_media(source, kind, directory, *, model_root=None):
    from ..video_media import _executable

    source, directory = Path(source), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if kind == "image":
        destination = directory / "image.jpg"
        await image(source, destination, 1280)
        return PreparedInput(image=destination)
    if kind != "video":
        raise ValueError("only image and video are supported")
    probe = json.loads(
        await run(
            [
                _executable("ffprobe"),
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                str(source),
            ]
        )
    )
    duration = float(probe["format"]["duration"])
    n = max(4, min(8, int(duration / 5 + 0.5)))
    frames, tiles = directory / "frames", directory / "tile-source"
    frames.mkdir()
    tiles.mkdir()
    paths = []
    for j in range(n):
        destination = frames / f"{j + 1:02d}.jpg"
        await image(source, destination, 768, duration * (j + 0.5) / n)
        paths.append(destination)
    for k in range(8):
        shutil.copyfile(
            paths[round(k * (len(paths) - 1) / 7)], tiles / f"{k + 1:02d}.jpg"
        )
    contact = directory / "video-contact.jpg"
    await run(
        [
            _executable("ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(tiles / "%02d.jpg"),
            "-vf",
            "scale=384:384:force_original_aspect_ratio=decrease,pad=384:384:(ow-iw)/2:(oh-ih)/2,tile=4x2",
            "-frames:v",
            "1",
            str(contact),
        ]
    )
    text = "（没有声音）"
    if any(s.get("codec_type") == "audio" for s in probe["streams"]):
        try:
            audio = directory / "audio.wav"
            await run(
                [
                    _executable("ffmpeg"),
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(source),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(audio),
                ]
            )
            model_root = _sensevoice_model_root(model_root)
            text = json.loads(
                await run(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        ASR_CHILD,
                        str(model_root),
                        str(audio),
                    ]
                )
            )[:500]
        except Exception:
            text = "（转写失败）"
    return PreparedInput(contact_image=contact, transcript=text, duration=duration)
