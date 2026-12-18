"""Hidden context for approved recent diaries, preferring valid compactions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from ..prompt_locale import localized_text
from ..reply_language import current_reply_language
from .diary_review import diary_approval_status
from .message_time_context import format_recent_memory_day_context
from .recent_diary_compaction import (
    ManualCompactionEditError,
    RecentDiaryCompactionError,
    load_matching_compaction,
    publication_paths,
)
from .today_history_loader import TodayHistoryLoader


_DIARY_FILE = re.compile(r"^diary_(\d{4}-\d{2}-\d{2})\.txt$")
_MAX_NOTE_BYTES = 2 * 1024 * 1024
_RELATIVE_LABELS = {1: "昨天", 2: "前天", 3: "大前天"}


RECENT_MEMORY_USAGE_RULES = (
    "以下是昨天、前天和大前天的已验收日记，各篇标题标明全文或压缩版，"
    "标题里的相对日期以凌晨03:00分界的记忆日为准。"
    "这里没有今天的事，这三天的事也不能说成今天发生的。"
    "用户问这三天一件旧事的具体细节，当前对话、近三日日记和刚闪过的旧事都没有答案时，"
    "可以用search_recent_diary_detail核对原文。用户明确请你查这三天的旧事时也可以用。"
    "他在告诉你新事、给你看东西或随口聊天时，不用查。"
)


@dataclass(frozen=True)
class RecentMemoryEntry:
    source_kind: str
    source_file: str
    period_start: date
    period_end: date
    content: str


@dataclass
class RecentMemoryContextResult:
    memory_day: date
    window_start: date
    window_end: date
    context: str = ""
    diary_entries: list[RecentMemoryEntry] = field(default_factory=list)
    # Kept as an explicit empty field for diagnostics/API compatibility.  The
    # always-on recent context intentionally never loads weekly summaries.
    weekly_entries: list[RecentMemoryEntry] = field(default_factory=list)
    covered_diary_files: list[str] = field(default_factory=list)
    compacted_diary_files: list[str] = field(default_factory=list)
    full_diary_files: list[str] = field(default_factory=list)
    missing_diary_dates: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    source_diary_character_count: int = 0
    delivered_diary_character_count: int = 0

    @property
    def character_count(self) -> int:
        return len(self.context)


def _read_note(
    path: Path,
    allowed_root: Path,
    warnings: list[str],
) -> str | None:
    try:
        resolved = path.resolve(strict=True)
        if (
            path.is_symlink()
            or not resolved.is_relative_to(allowed_root.resolve())
            or resolved.stat().st_size > _MAX_NOTE_BYTES
        ):
            warnings.append(f"跳过不安全或过大的近期记忆文件：{path.name}")
            return None
        return resolved.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        warnings.append(f"无法读取近期记忆文件 {path.name}: {exc}")
        return None


def _scan_diaries(
    history_root: Path,
    start: date,
    end: date,
    warnings: list[str],
    compacted_diary_files: list[str],
    full_diary_files: list[str],
    *,
    recent_diary_compaction_enabled: bool,
) -> tuple[list[RecentMemoryEntry], int]:
    directory = history_root / "diaries"
    if not directory.is_dir():
        return [], 0
    entries: list[RecentMemoryEntry] = []
    source_character_count = 0
    for path in sorted(directory.glob("diary_*.txt")):
        match = _DIARY_FILE.fullmatch(path.name)
        if not match:
            continue
        try:
            memory_date = date.fromisoformat(match.group(1))
        except ValueError:
            continue
        if not start <= memory_date <= end:
            continue
        content = _read_note(path, directory, warnings)
        if not content:
            continue
        approval_status = diary_approval_status(
            history_root,
            memory_date.isoformat(),
            path,
        )
        if approval_status not in {"approved", "changed"}:
            warnings.append(f"跳过未验收日记 {path.name}（状态：{approval_status}）")
            continue
        if approval_status == "changed":
            warnings.append(
                f"日记 {path.name} 在验收后发生修改，按当前内容读取；请谨慎复核"
            )
        source_character_count += len(content)
        compaction = None
        fallback_reason = ""
        if recent_diary_compaction_enabled:
            try:
                compaction = load_matching_compaction(
                    history_root,
                    path,
                    memory_date.isoformat(),
                )
            except ManualCompactionEditError as exc:
                fallback_reason = f"人工修改的近期日记压缩版格式无效，保留文件（{exc}）"
            except (RecentDiaryCompactionError, OSError, UnicodeError) as exc:
                fallback_reason = (
                    f"近期日记压缩版读取或校验失败（{type(exc).__name__}）"
                )
        source_kind = "diary"
        if compaction is not None:
            _title, separator, compact_body = compaction.summary.partition("\n")
            content = compact_body if separator else compaction.summary
            source_kind = "recent_diary_context"
            compacted_diary_files.append(path.name)
        else:
            if recent_diary_compaction_enabled:
                if not fallback_reason:
                    summary_path, manifest_path = publication_paths(
                        history_root, memory_date.isoformat()
                    )
                    if summary_path.exists() or manifest_path.exists():
                        fallback_reason = "近期压缩版与当前日记不匹配或不可用"
                    else:
                        fallback_reason = "近期日记没有已发布压缩版"
                warnings.append(f"{fallback_reason}，回退已验收日记全文：{path.name}")
            full_diary_files.append(path.name)
        entries.append(
            RecentMemoryEntry(
                source_kind=source_kind,
                source_file=path.name,
                period_start=memory_date,
                period_end=memory_date,
                content=content,
            )
        )
    return entries, source_character_count


def _format_context(result: RecentMemoryContextResult) -> str:
    language = current_reply_language()
    if language != "zh":
        sections = [
            localized_text(language, "", "【Approved diaries from the last three days】", "【直近3日間の確認済み日記】"),
            localized_text(
                language, "",
                "These are the approved diary entries for yesterday, the day before yesterday, and three days ago. "
                "Each heading identifies the full text or a compact version. The relative dates in the headings use the memory day "
                "that begins at 03:00. There are no events from today here. Do not describe events from those three days as happening today. "
                "If the user asks for a specific detail of an earlier event from those days and the current conversation, recent diaries, "
                "and recalled memory do not answer it, use search_recent_diary_detail to check the original. "
                "You can also use it when the user explicitly asks you to check an event from those days. "
                "Do not look it up when they are telling you something new, showing you something, or chatting casually.",
                "以下は昨日、一昨日、三日前の確認済み日記です。各見出しに全文か圧縮版かを記し、相対日付は午前03:00区切りの"
                "記憶日を基準とします。今日の出来事は含まれていません。この三日間の出来事を今日起きたこととして話さないでください。"
                "相手がこの三日間の出来事の具体的な内容を尋ね、現在の会話、直近三日の日記、ふと思い出した記憶に答えがないときは、"
                "search_recent_diary_detailで原文を確かめられます。この三日間の出来事を調べてほしいと明示されたときも使えます。"
                "新しい話をしたり、何かを見せたり、気軽に話しかけたりしているときは、調べなくてかまいません。",
            ),
            format_recent_memory_day_context(result.memory_day, language),
        ]
        for entry in result.diary_entries:
            distance = (result.memory_day - entry.period_start).days
            if language == "en":
                label = {1: "Yesterday", 2: "The day before yesterday"}.get(distance, f"{distance} days ago")
                form = "compact version" if entry.source_kind == "recent_diary_context" else "full text"
                title = f"【{label}’s diary | {form}】"
            else:
                label = {1: "昨日", 2: "一昨日"}.get(distance, f"{distance}日前")
                form = "圧縮版" if entry.source_kind == "recent_diary_context" else "全文"
                title = f"【{label}の日記｜{form}】"
            sections.append(f"{title}\n{entry.content}")
        return "\n\n".join(sections)
    sections = [
        "【近三日已验收日记】",
        RECENT_MEMORY_USAGE_RULES,
        format_recent_memory_day_context(result.memory_day),
    ]
    for entry in result.diary_entries:
        relative_day = (result.memory_day - entry.period_start).days
        label = _RELATIVE_LABELS.get(relative_day, f"{relative_day}天前")
        form = "压缩版" if entry.source_kind == "recent_diary_context" else "全文"
        sections.append(f"【{label}的日记{form}】\n{entry.content}")
    return "\n\n".join(sections)


def load_recent_memory_context(
    history_root: str | Path,
    *,
    days: int = 3,
    reference_time: datetime | None = None,
    recent_diary_compaction_enabled: bool = True,
) -> RecentMemoryContextResult:
    """Load approved diaries for prior complete memory days without caching.

    The current memory day is deliberately excluded.  Weekly and monthly
    summaries remain available to the on-demand long-term retrieval service.
    When compaction is enabled, prefer a matching compaction when available.
    Each call reloads the selected sources for the next conversation refresh.
    """

    if not 1 <= days <= 31:
        raise ValueError("days must be between 1 and 31")
    root = Path(history_root).resolve()
    memory_day, _window_start, _window_end = TodayHistoryLoader(root).memory_day_window(
        reference_time
    )
    start = memory_day - timedelta(days=days)
    end = memory_day - timedelta(days=1)
    result = RecentMemoryContextResult(
        memory_day=memory_day,
        window_start=start,
        window_end=end,
    )
    (
        result.diary_entries,
        result.source_diary_character_count,
    ) = _scan_diaries(
        root,
        start,
        end,
        result.warnings,
        result.compacted_diary_files,
        result.full_diary_files,
        recent_diary_compaction_enabled=recent_diary_compaction_enabled,
    )
    result.delivered_diary_character_count = sum(
        len(entry.content) for entry in result.diary_entries
    )
    loaded_dates = {entry.period_start for entry in result.diary_entries}
    result.missing_diary_dates = [
        (start + timedelta(days=offset)).isoformat()
        for offset in range(days)
        if start + timedelta(days=offset) not in loaded_dates
    ]
    result.context = _format_context(result)
    return result


__all__ = [
    "RECENT_MEMORY_USAGE_RULES",
    "RecentMemoryContextResult",
    "RecentMemoryEntry",
    "load_recent_memory_context",
]
