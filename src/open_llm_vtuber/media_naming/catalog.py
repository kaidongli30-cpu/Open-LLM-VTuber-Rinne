"""Incremental candidate and attachment scan, with no library writes."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..file_library import _iter_files, kind_for_filename


def stamp(value):
    # prepare.py v56, unchanged.
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return None


def machine_name(name: str) -> bool:
    # manifest.py lines 41-56: preserve patterns, flags and prefix semantics.
    pats = [
        r"^[0-9a-f]{16,}$",
        r"^\{?[0-9a-f]{8}(-?[0-9a-f]{4}){3}-?[0-9a-f]{12}\}?$",
        r"^[A-Za-z0-9_\-=+.]{20,}$",
        r"^image(-\d+)?$",
        r"^[\d_\-\s.]+$",
    ]
    stem = re.sub(r" \(\d+\)$", "", Path(name).stem)
    return any(re.search(rx, stem, re.I) for rx in pats) or stem.lower().startswith(
        tuple(
            x.lower()
            for x in [
                "微信图片_",
                "mmexport",
                "IMG_",
                "VID_",
                "屏幕截图",
                "Screenshot",
                "QQ图片",
                "QQ视频",
            ]
        )
    )


def file_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()[:24]


def context_text(data: list, idx: int) -> str:
    # prepare.py lines 23-40, unchanged window and truncation rules.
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
class Candidate:
    path: Path
    relative_path: str
    file_id: str
    kind: str
    sent_at: float
    history: Path | None = None
    index: int | None = None
    context: str | None = None

    @property
    def has_chat(self) -> bool:
        return self.history is not None


class Catalog:
    def __init__(self, root: Path, history_roots):
        self.root = Path(root).resolve()
        self.history_roots = [Path(p) for p in history_roots]
        self._hash_cache = {}
        self._history_cache = {}

    def cached_id(self, path):
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self._hash_cache:
            self._hash_cache[key] = file_id(path)
        return self._hash_cache[key]

    def histories(self):
        paths = set()
        for root in self.history_roots:
            paths.update(root.glob("*.json"))
            paths.update((root / "past_history").glob("*.json"))
        for path in sorted(paths):
            stat = path.stat()
            signature = (stat.st_size, stat.st_mtime_ns)
            cached = self._history_cache.get(path)
            if cached is None or cached[0] != signature:
                # Do not cache incomplete JSON; retry next scan while a chat is being saved.
                try:
                    data = json.loads(path.read_text(encoding="utf-8-sig"))
                    if not isinstance(data, list):
                        continue
                except (OSError, ValueError, UnicodeError) as exc:
                    # Incomplete chat writes cannot mean "no chat" for naming.
                    # The worker retries its scan next minute, without a failure record.
                    raise OSError("history_unavailable") from exc
                self._history_cache[path] = (signature, data)
            yield path, self._history_cache[path][1]
        for path in set(self._history_cache) - paths:
            del self._history_cache[path]

    def candidates(self, records=(), *, now=None, minimum_age=7200, max_attempts=3):
        now = time.time() if now is None else now
        terminal = {
            r.get("file_id")
            for r in records
            if r.get("status") in {"renamed", "gave_up", "undone"}
        }
        failed = {}
        for r in records:
            if r.get("status") == "failed":
                fid = r.get("file_id")
                failed[fid] = failed.get(fid, 0) + 1
        current = []
        wanted = set()
        for path in _iter_files(self.root):
            rel = path.relative_to(self.root).as_posix()
            if (
                rel.startswith("images/自动保存/")
                or kind_for_filename(path.name) not in {"image", "video"}
                or not machine_name(path.name)
            ):
                continue
            fid = self.cached_id(path)
            if fid in terminal or failed.get(fid, 0) >= max_attempts:
                continue
            current.append((path, rel, fid))
            wanted.add(fid)
        earliest = {}
        for history, messages in self.histories():
            for index, message in enumerate(messages):
                if message.get("role") != "human":
                    continue
                for attachment in message.get("attachments") or []:
                    fid = attachment.get("file_id")
                    rel = attachment.get("relative_path", "").replace("\\", "/")
                    if (
                        fid not in wanted
                        or attachment.get("kind") not in {"image", "video"}
                        or rel.startswith("images/自动保存/")
                    ):
                        continue
                    sent = stamp(message.get("timestamp"))
                    if sent is None:
                        continue
                    if fid not in earliest or sent < earliest[fid][0]:
                        earliest[fid] = (sent, history, index, messages)
        result = []
        for path, rel, fid in current:
            chat = earliest.get(fid)
            sent = chat[0] if chat else path.stat().st_mtime
            if now - sent < minimum_age:
                continue
            result.append(
                Candidate(
                    path,
                    rel,
                    fid,
                    kind_for_filename(path.name),
                    sent,
                    chat[1] if chat else None,
                    chat[2] if chat else None,
                    context_text(chat[3], chat[2]) if chat else None,
                )
            )
        return sorted(result, key=lambda x: (x.sent_at, x.relative_path))
