"""Best-effort, local audit of the weekly and monthly generation pipelines."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import stat
from uuid import uuid4

from ..official_route.record_storage import process_lock, replace_text


_LOGGER = logging.getLogger(__name__)
_RETENTION = 12
_RUN_NAME = re.compile(
    r"(?P<kind>weekly|monthly)_\d{4}-\d{2}(?:-\d{2})?_"
    r"(?P<time>\d{8}T\d{12}Z_[0-9a-f]{12})"
)
_STEP_FILE = re.compile(r"\d{3,}_[a-z_]+_\d{2,}\.txt(?:\.tmp)?")
_CREDENTIAL_MARKER = re.compile(
    r"sk-|bearer|authorization|\b(?:x[-_])?api[-_ ]?key\b|"
    r"\b(?:password|access[-_ ]?token|client[-_ ]?secret)\s*[:=]|"
    r"\b(?:gh[pousr]_|github_pat_|xox[baprs]-|AIza[0-9A-Za-z_-]{20,})",
    re.IGNORECASE | re.ASCII,
)
_CURRENT = ContextVar("periodic_memory_audit", default=None)
_RUN_LOCK = ".run.lock"


class _RunBusy(OSError):
    pass


def _plain_path(path: Path, file_type) -> bool:
    info = path.lstat()
    return file_type(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _prune(root: Path, kind: str) -> None:
    lock = root / f".{kind}.retention.lock"
    try:
        if not _plain_path(lock, stat.S_ISREG):
            raise OSError("periodic audit retention lock is not a plain file")
    except FileNotFoundError:
        pass
    with process_lock(lock, timeout=0.25):
        recognized = []
        for directory in root.iterdir():
            match = _RUN_NAME.fullmatch(directory.name)
            if not match or match["kind"] != kind:
                continue
            manifest = directory / "steps.json"
            try:
                if not (
                    _plain_path(directory, stat.S_ISDIR)
                    and _plain_path(manifest, stat.S_ISREG)
                    and _plain_path(directory / _RUN_LOCK, stat.S_ISREG)
                ):
                    continue
                data = json.loads(manifest.read_text(encoding="utf-8"))
            except FileNotFoundError:
                # A new run has not published its first checkpoint yet.
                continue
            except (ValueError, PermissionError):
                continue
            if (
                isinstance(data, dict)
                and data.get("run") == directory.name
                and data.get("kind") == kind
                and data.get("result") in ("running", "created", "existing", "failed")
            ):
                recognized.append((match["time"], directory))

        for _, directory in sorted(recognized, reverse=True)[_RETENTION:]:
            try:
                lease = directory / _RUN_LOCK
                with process_lock(lease, timeout=0, timeout_error=_RunBusy()):
                    entries = list(directory.iterdir())
                    if not all(
                        (
                            path.name in {"steps.json", "steps.json.tmp", _RUN_LOCK}
                            or _STEP_FILE.fullmatch(path.name)
                        )
                        and _plain_path(path, stat.S_ISREG)
                        for path in entries
                    ):
                        continue
                # Only the run and this kind's serialized pruner acquire this lease.
                for path in entries:
                    if path.name not in {"steps.json", _RUN_LOCK}:
                        path.unlink()
                (directory / "steps.json").unlink()
                lease.unlink()
                directory.rmdir()
            except _RunBusy:
                continue
            except OSError:
                _LOGGER.warning("周记月记审计无法清理一份旧记录")


def _normalized(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


class _Run:
    def __init__(self, directory: Path, kind: str, period: str, sources):
        self.directory = directory
        self.kind = kind
        self.period = period
        self.protected = set()
        for _, text in sources:
            diary = _normalized(text)
            self.protected.update(part for part in (diary, *diary.split("\n\n")) if part)
        self.attempts = Counter()
        self.steps = []
        self.result = "failed"
        self.saved_filename = None

    def record(self, step, text, reason, origin, group):
        key = (step, group)
        self.attempts[key] += 1
        attempt = self.attempts[key]
        row = {
            "step": step,
            "attempt": attempt,
            "origin": origin,
            "chars": len(text),
            "status": "rejected" if reason else "accepted",
            "reason": reason,
            "filename": None,
        }
        if group is not None:
            row["group"] = group
        self.steps.append(row)

        normalized = _normalized(text)
        if _CREDENTIAL_MARKER.search(text) or any(
            protected in normalized for protected in self.protected
        ):
            row["output_status"] = "withheld_sensitive_echo"
        else:
            filename = f"{len(self.steps):03d}_{step}_{attempt:02d}.txt"
            try:
                replace_text(self.directory / filename, text)
            except (OSError, UnicodeError):
                row["output_status"] = "write_failed"
                _LOGGER.warning("周记月记审计无法写入步骤正文")
            else:
                row["filename"] = filename
        self.checkpoint("running")

    def checkpoint(self, result):
        manifest = {
            "run": self.directory.name,
            "kind": self.kind,
            "period": self.period,
            "result": result,
            "saved_filename": self.saved_filename,
            "steps": self.steps,
        }
        try:
            replace_text(
                self.directory / "steps.json",
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            )
        except (OSError, UnicodeError):
            _LOGGER.warning("周记月记审计无法写入步骤清单")


@contextmanager
def generation_audit(history_root: Path, kind: str, period: str, sources):
    run = None
    lease = ExitStack()
    try:
        root = history_root
        for component in (".periodic-memory", "runs"):
            root = root / component
            root.mkdir(parents=True, exist_ok=True)
            if not _plain_path(root, stat.S_ISDIR):
                raise OSError("periodic audit directory is not a plain directory")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory = root / f"{kind}_{period}_{timestamp}_{uuid4().hex[:12]}"
        directory.mkdir()
        lease.enter_context(process_lock(directory / _RUN_LOCK, timeout=0))
        run = _Run(directory, kind, period, sources)
        run.checkpoint("running")
    except (OSError, UnicodeError):
        _LOGGER.warning("周记月记审计目录不可用")
    token = _CURRENT.set(run)
    try:
        yield
    finally:
        _CURRENT.reset(token)
        try:
            if run is not None:
                run.checkpoint(run.result)
        finally:
            try:
                lease.close()
            except OSError:
                _LOGGER.warning("周记月记审计无法释放运行锁")
        if run is not None:
            try:
                _prune(run.directory.parent, kind)
            except (OSError, UnicodeError):
                _LOGGER.warning("周记月记审计无法清理旧记录")


def remember_key(key: str | None) -> None:
    run = _CURRENT.get()
    if run is not None and key and key.strip():
        run.protected.add(_normalized(key))


def request_step(step, request, messages, *, temperature, group=None) -> str:
    run = _CURRENT.get()
    if run is not None:
        for message in messages:
            content = _normalized(message["content"])
            if not content:
                continue
            run.protected.add(content)
            # User messages append source material or prior replies after a blank line.
            # Guard the instruction above that boundary without treating replies as input.
            instructions = content.split("\n\n")
            if message["role"] == "user":
                instructions = instructions[:1]
            run.protected.update(part.strip() for part in instructions if part.strip())
    try:
        return request(messages, temperature=temperature)
    except Exception:
        record_step(step, "", "model_call_failed", group=group)
        raise


def record_step(step, text, reason=None, *, origin="model", group=None) -> None:
    run = _CURRENT.get()
    if run is not None:
        run.record(step, text, reason, origin, group)


def record_result(status: str, output_path: Path) -> None:
    run = _CURRENT.get()
    if run is not None:
        run.result = status
        if status in {"created", "existing"}:
            run.saved_filename = output_path.name
