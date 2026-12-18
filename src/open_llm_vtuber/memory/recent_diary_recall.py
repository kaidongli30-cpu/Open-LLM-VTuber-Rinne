"""Silent, on-demand access to the previous three approved diary originals."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable

from ..prompt_locale import (
    CJK_MEMORY_DATE_PATTERN, EN_MEMORY_DATE_PATTERN, localized_text, parse_memory_date,
)
from ..reply_language import reply_language_from_conf
from .cloud_memory_tool import CloudMemoryToolHandlerResult
from .diary_review import diary_approval_status
from .today_history_loader import TodayHistoryLoader


TOOL_NAME = "search_recent_diary_detail"
RECENT_DIARY_DAYS = 3
_MAX_NOTE_BYTES = 2 * 1024 * 1024
_DIARY_TITLE = re.compile(
    r"^(?:\ufeff)?(?:\d{4}[年./-]\d{1,2}[月./-]\d{1,2}日?|"
    r"\d{4}-\d{2}-\d{2})(?:\s*[（(][^\n）)]*[）)])?\s*$"
)
_ABSOLUTE_DATE = re.compile(r"(?<!\d)(\d{4})[年./-](\d{1,2})[月./-](\d{1,2})日?")
_LOCALIZED_DIARY_TITLE = re.compile(
    rf"^(?:\ufeff)?(?:{EN_MEMORY_DATE_PATTERN}\s+Rinne['’]s [Dd]iary|"
    rf"{CJK_MEMORY_DATE_PATTERN}\s*(?:凜祢の日記|凛祢の日記|凛祢的日记))$"
)
_LOCALIZED_QUERY_DATE = re.compile(rf"(?<!\w){EN_MEMORY_DATE_PATTERN}|{CJK_MEMORY_DATE_PATTERN}")
_LOCALIZED_RELATIVE_DAYS = (
    (3, r"\b(?:three|3) days ago\b|一昨々日|一昨昨日|三日前|3日前|さきおととい"),
    (2, r"\b(?:the day before yesterday|(?:two|2) days ago)\b|一昨日|おととい|二日前|2日前"),
    (1, r"\b(?:yesterday|last night|(?:one|1) day ago)\b|昨日|きのう|昨夜|ゆうべ|一日前|1日前"),
)
_RELATIVE_LABELS = {1: "昨天", 2: "前天", 3: "大前天"}

_TOOL_DESCRIPTION = (
    "静默核对昨天、前天或大前天的日记原文。用户问这三天旧事的具体细节，"
    "当前对话、近三日日记和刚闪过的旧事都没有答案时，可以使用。"
    "用户明确请你查找或仔细回想这三天的旧事时，也可以使用。"
    "眼前已有答案就直接回答；他在说新事、给你看东西或随口聊天时，不用查。"
    "今天的事看当前对话；需要查四天前及更早的旧事时，用search_long_term_memory。"
)
_TOOL_DESCRIPTION_EN = (
    "Silently check the original diaries from yesterday, the day before yesterday, or three days ago. "
    "Use this when the user asks about a specific detail from those days and the current chat, "
    "the last three days of diary context, and the memory that just surfaced do not answer it. "
    "You can also use it if the user explicitly asks you to look up or carefully remember an event from those days. "
    "Answer directly when the answer is already present. Do not look things up when the user is sharing news, "
    "showing you something, or chatting casually. For today use the current conversation. "
    "For events four or more days ago use search_long_term_memory."
)
_TOOL_DESCRIPTION_JA = (
    "昨日、一昨日、三日前の日記原文を黙って照合します。ユーザーがこの三日間の出来事の細部を尋ね、"
    "今の会話、直近三日の日記、先ほどふと思い出したことに答えがないときに使えます。"
    "この三日間のことを調べてほしい、よく思い出してほしいとユーザーが明示したときにも使えます。"
    "目の前に答えがあればそのまま答えます。新しい話をしているとき、何かを見せてくれたとき、雑談では調べません。"
    "今日のことは今の会話を見て、四日以上前のことにはsearch_long_term_memoryを使います。"
)
_PARAMETERS = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "要在近三日日记原文中核对的具体事实或细节。",
        }
    },
    "required": ["query"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class RecentDiaryOriginal:
    memory_day: date
    relative_day: int
    source_file: str
    content: str


@dataclass
class RecentDiaryRecallResult:
    memory_day: date
    entries: list[RecentDiaryOriginal] = field(default_factory=list)
    context: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def diagnostics(self) -> dict[str, Any]:
        return {
            "status": "completed",
            "memory_day": self.memory_day.isoformat(),
            "protected_days": RECENT_DIARY_DAYS,
            "source_files": [entry.source_file for entry in self.entries],
            "source_memory_days": [
                entry.memory_day.isoformat() for entry in self.entries
            ],
            "character_count": len(self.context),
            "warnings": list(self.warnings),
        }


def _strip_diary_title(content: str) -> str:
    lines = content.strip().splitlines()
    if lines and any(pattern.fullmatch(lines[0].strip()) for pattern in (_DIARY_TITLE, _LOCALIZED_DIARY_TITLE)):
        lines = lines[1:]
        while lines and not lines[0].strip():
            lines.pop(0)
    return "\n".join(lines).strip()


def _requested_relative_days(query: str, memory_day: date) -> set[int]:
    requested: set[int] = set()
    normalized = " ".join(str(query or "").split())
    if "大前天" in normalized:
        requested.add(3)
        normalized = normalized.replace("大前天", "")
    if "前天" in normalized:
        requested.add(2)
    if "昨天" in normalized or "昨晚" in normalized:
        requested.add(1)
    for match in _ABSOLUTE_DATE.finditer(normalized):
        try:
            mentioned = date(
                int(match.group(1)),
                int(match.group(2)),
                int(match.group(3)),
            )
        except ValueError:
            continue
        relative_day = (memory_day - mentioned).days
        if 1 <= relative_day <= RECENT_DIARY_DAYS:
            requested.add(relative_day)
    for days, pattern in _LOCALIZED_RELATIVE_DAYS:
        if re.search(pattern, normalized, re.I):
            requested.add(days)
            normalized = re.sub(pattern, "", normalized, flags=re.I)
    for match in _LOCALIZED_QUERY_DATE.finditer(normalized):
        mentioned = parse_memory_date(match.group(), default_year=memory_day.year)
        if mentioned is not None:
            if mentioned > memory_day and not re.search(r"\d{4}", match.group()):
                mentioned = parse_memory_date(match.group(), default_year=memory_day.year - 1)
            if mentioned is not None and 1 <= (memory_day - mentioned).days <= RECENT_DIARY_DAYS:
                requested.add((memory_day - mentioned).days)
    return requested or set(range(1, RECENT_DIARY_DAYS + 1))


def load_recent_diary_originals(
    history_root: str | Path,
    *,
    query: str = "",
    reference_time: datetime | None = None,
    language: str | None = None,
) -> RecentDiaryRecallResult:
    """Load only approved originals from the previous three memory days."""

    root = Path(history_root).resolve()
    memory_day, _window_start, _window_end = TodayHistoryLoader(
        root
    ).memory_day_window(reference_time)
    language = language or reply_language_from_conf()
    result = RecentDiaryRecallResult(memory_day=memory_day)
    diary_root = root / "diaries"
    if not diary_root.is_dir():
        result.warnings.append("近期日记目录不存在")
        result.context = _format_context(result, language)
        return result

    allowed_root = diary_root.resolve()
    for relative_day in sorted(_requested_relative_days(query, memory_day), reverse=True):
        day = memory_day - timedelta(days=relative_day)
        path = diary_root / f"diary_{day.isoformat()}.txt"
        if not path.is_file():
            result.warnings.append(f"缺少{_RELATIVE_LABELS[relative_day]}的日记")
            continue
        approval = diary_approval_status(root, day.isoformat(), path)
        if approval not in {"approved", "changed"}:
            result.warnings.append(
                f"跳过未验收的{_RELATIVE_LABELS[relative_day]}日记（{approval}）"
            )
            continue
        try:
            resolved = path.resolve(strict=True)
            if (
                path.is_symlink()
                or not resolved.is_relative_to(allowed_root)
                or resolved.stat().st_size > _MAX_NOTE_BYTES
            ):
                result.warnings.append(f"跳过不安全或过大的近期日记：{path.name}")
                continue
            content = _strip_diary_title(resolved.read_text(encoding="utf-8"))
        except (OSError, UnicodeError) as exc:
            result.warnings.append(f"无法读取近期日记 {path.name}: {exc}")
            continue
        if content:
            result.entries.append(
                RecentDiaryOriginal(
                    memory_day=day,
                    relative_day=relative_day,
                    source_file=path.name,
                    content=content,
                )
            )
    result.context = _format_context(result, language)
    return result


def _format_context(result: RecentDiaryRecallResult, language: str) -> str:
    if language != "zh":
        sections = [
            localized_text(language, "", "【Approved diary originals from the last three days｜Silent verification only】",
                           "【直近三日の承認済み日記の原文｜黙って照合するためだけに使用】"),
            localized_text(
                language, "",
                "Answer only from facts clearly supported by the originals. Do not infer or fill gaps. "
                "If the originals still do not answer the question, say naturally and honestly that you cannot recall it, "
                "without mentioning diaries, retrieval, tools, or backend processing.",
                "原文が明確に裏付ける内容だけを回答に使い、空白から推測したり補ったりしません。"
                "原文でも答えが出なければ、日記、検索、ツール、裏側の処理には触れず、自然に思い出せないと正直に伝えます。",
            ),
        ]
        for entry in result.entries:
            en_day = ("Yesterday", "The day before yesterday", "Three days ago")[entry.relative_day - 1]
            ja_day = ("昨日", "一昨日", "三日前")[entry.relative_day - 1]
            heading = localized_text(language, "", f"【Original diary from {en_day.lower()}】", f"【{ja_day}の日記原文】")
            sections.append(f"{heading}\n{entry.content}")
        if not result.entries:
            sections.append(localized_text(
                language, "", "The approved diaries from these three days offer no content to verify. Do not guess or invent an answer.",
                "この三日間の承認済み日記の原文には照合できる内容がありません。推測したり答えを作ったりしません。",
            ))
        return "\n\n".join(sections)


    sections = [
        "【近三日已验收日记原文｜仅供静默核对】",
        "只把原文中明确支持的内容用于回答；不能从空缺处推断或补写。"
        "如果原文仍没有答案，就像自然记不起一样坦率表达，不要提及日记、检索、工具或后台。",
    ]
    for entry in result.entries:
        sections.append(
            f"【{_RELATIVE_LABELS[entry.relative_day]}的日记原文】\n{entry.content}"
        )
    if not result.entries:
        sections.append(
            "这三天的已验收日记原文没有提供可核对的内容。不要猜测或编造答案。"
        )
    return "\n\n".join(sections)


def apply_long_term_cutoff(
    arguments: dict[str, Any],
    *,
    memory_day: date,
    language: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Hard-limit Layer 3 to D-4 and older.

    ``None`` means the requested range lies entirely in the protected recent
    window and should be served by ``search_recent_diary_detail`` instead.
    """

    cutoff = memory_day - timedelta(days=RECENT_DIARY_DAYS + 1)
    normalized = dict(arguments)
    normalized["recorded_before"] = cutoff.isoformat()
    if normalized.get("time_range_type") == "occurrence":
        # Occurrence dates are content clues, never archive-day boundaries.
        # Keep their confidence/basis; enforce the independent archive cutoff
        # in the retrieval service rather than overwriting the requested date.
        return normalized, None
    start_text = normalized.get("start_date")
    end_text = normalized.get("end_date")
    try:
        start = date.fromisoformat(start_text) if isinstance(start_text, str) else None
        end = date.fromisoformat(end_text) if isinstance(end_text, str) else None
    except ValueError:
        start = None
        end = None
    if start is not None and end is not None and start > cutoff:
        return None, "requested_range_within_recent_three_days"
    if start is None or end is None:
        start = date(1900, 1, 1)
        end = cutoff
    else:
        end = min(end, cutoff)
    normalized.update(
        {
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "time_range_confidence": "high",
            "time_range_basis": localized_text(
                language or reply_language_from_conf(),
                "后台边界：第三层只允许检索大前天之前的记忆日",
                "Layer 3 search is limited to memory days four or more days ago.",
                "Layer 3で検索できるのは四日以上前の記憶日だけです。",
            ),
        }
    )
    return normalized, None


class RecentDiaryRecallTool:
    """A one-shot internal tool whose progress is never shown or spoken."""

    name = TOOL_NAME
    _language = "zh"

    def __init__(
        self,
        handler: Callable[[dict[str, Any]], Awaitable[CloudMemoryToolHandlerResult]],
        *,
        turn_started_perf: float,
        language: str | None = None,
    ) -> None:
        self._handler = handler
        self._language = language or reply_language_from_conf()
        self._turn_started_perf = turn_started_perf
        self._called = False
        self._exhausted = False
        self._arguments: dict[str, Any] | None = None
        self._result: CloudMemoryToolHandlerResult | None = None
        self._requested_after_seconds: float | None = None
        self._elapsed_seconds = 0.0

    def _text(self, zh: str, en: str, ja: str) -> str:
        return localized_text(self._language, zh, en, ja)

    @property
    def _description(self) -> str:
        return self._text(_TOOL_DESCRIPTION, _TOOL_DESCRIPTION_EN, _TOOL_DESCRIPTION_JA)

    @property
    def _parameters(self) -> dict[str, Any]:
        if self._language == "zh":
            return _PARAMETERS
        return {**_PARAMETERS, "properties": {"query": {
            "type": "string",
            "description": self._text("", "The specific fact or detail to verify in the last three days of original diaries.",
                                      "直近三日の日記原文で確認する具体的な事実や細部。"),
        }}}

    @property
    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self._description,
                "parameters": self._parameters,
            },
        }

    @property
    def claude_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self._description,
            "input_schema": self._parameters,
        }

    @property
    def prompt_instructions(self) -> str:
        return (
            self._text(f"Internal recent diary tool: {self.name}. Input: query (string). ",
                       f"Internal recent diary tool: {self.name}. Input: query (string). ",
                       f"最近の日記を照合する内部ツール：{self.name}。入力：query（文字列）。")
            + self._description
            + self._text(" When calling it in prompt-tool mode, output only: ",
                         " When calling it in prompt-tool mode, output only: ",
                         "プロンプトツールモードで呼ぶときは、次だけを出力します。")
            +
            '[{"mcp_server":"internal_memory","tool":'
            '"search_recent_diary_detail","arguments":'
            '"{\\"query\\":\\"...\\"}"}]'
        )

    @property
    def decision_instructions(self) -> str:
        return ""

    @property
    def followup_instructions(self) -> str:
        if self._language == "en":
            return (
                "The originals for the last three days have been checked. Answer naturally using only explicit evidence. "
                "If there is no answer, say naturally that you cannot recall it and do not call the tool again."
            )
        if self._language == "ja":
            return (
                "直近三日の日記原文の照合が終わりました。明確な証拠だけに基づいて自然に答えてください。"
                "答えがなければ、思い出せないと自然に伝え、再度呼び出しません。"
            )
        return "近三日日记原文已核对完。只依据明确证据自然回答；没有答案就自然说记不起，不要再次调用。"

    @property
    def called(self) -> bool:
        return self._called

    @property
    def exhausted(self) -> bool:
        return self._exhausted

    async def execute(
        self, arguments: dict[str, Any] | None
    ) -> CloudMemoryToolHandlerResult:
        if self._exhausted and self._result is not None:
            return self._result
        self._called = True
        self._exhausted = True
        self._requested_after_seconds = round(
            time.perf_counter() - self._turn_started_perf, 3
        )
        query = str((arguments or {}).get("query") or "").strip()
        self._arguments = {"query": " ".join(query.split())}
        if not query:
            self._result = CloudMemoryToolHandlerResult(
                content=self._text("近期日记原文核对缺少明确目标。请不要猜测。",
                                   "No specific detail was given to check against the recent diary originals. Do not guess.",
                                   "最近の日記原文で照合する対象が明確ではありません。推測しないでください。"),
                diagnostics={"status": "failed", "failure": "empty_query"},
                is_error=True,
            )
            return self._result
        started = time.perf_counter()
        try:
            self._result = await self._handler(self._arguments)
        except Exception as exc:  # pragma: no cover - final runtime shield
            self._result = CloudMemoryToolHandlerResult(
                content=self._text("近期日记原文本轮无法读取。请不要猜测。",
                                   "The recent diary originals could not be read this turn. Do not guess.",
                                   "今回は最近の日記原文を読み取れませんでした。推測しないでください。"),
                diagnostics={
                    "status": "failed",
                    "failure": "handler_exception",
                    "error_type": type(exc).__name__,
                },
                is_error=True,
            )
        self._elapsed_seconds = round(time.perf_counter() - started, 3)
        return self._result

    def snapshot(self) -> dict[str, Any]:
        return {
            "status": "completed" if self._called else "not_requested",
            "called": self._called,
            "arguments": self._arguments,
            "requested_after_seconds": self._requested_after_seconds,
            "elapsed_seconds": self._elapsed_seconds,
            "is_error": self._result.is_error if self._result else False,
            "diagnostics": dict(self._result.diagnostics) if self._result else {},
        }


__all__ = [
    "RECENT_DIARY_DAYS",
    "RecentDiaryRecallTool",
    "TOOL_NAME",
    "apply_long_term_cutoff",
    "load_recent_diary_originals",
]
