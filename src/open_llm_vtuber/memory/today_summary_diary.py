"""Diary reuse inputs; never writes a diary or calls a model by itself."""

from pathlib import Path
from datetime import date
from typing import Callable

from loguru import logger

from ..config_manager.today_summary import TodaySummaryConfig
from ..config_manager.utils import read_yaml
from ..prompt_locale import conversation_prompt, format_memory_date, localized_text
from ..reply_language import normalize_reply_language
from .today_life_summary import DIARY_REUSE_INSTRUCTIONS
from .today_summary_store import diary_summary_material


def configured_diary_reuse(config_path: Path) -> bool:
    try:
        raw = (
            read_yaml(str(config_path))
            .get("character_config", {})
            .get("today_summary", {})
        )
        settings = TodaySummaryConfig.model_validate(raw)
        return settings.enabled and settings.reuse_for_diary
    except Exception as exc:
        # Do not print configuration content or exception strings containing it.
        logger.warning(
            "[今日摘要] 无法读取日记复用设置：{}；沿用原流程", type(exc).__name__
        )
        return False


def build_saved_summary_diary_input(
    root: Path,
    day: str,
    records: list[dict],
    references: str,
    formatter: Callable[[list[dict]], str],
    *,
    language: object = "zh",
) -> dict | None:
    try:
        material = diary_summary_material(root, day, records)
    except (OSError, ValueError, TypeError):
        return None
    if material is None:
        return None
    tail = [
        dict(record, role="human" if record["role"] == "user" else "ai")
        for record in material["tail"]
    ]
    sections = [references] if references else []
    language = normalize_reply_language(language)
    display_day = format_memory_date(date.fromisoformat(day), language, with_year=True) if language != "zh" else day
    covered = material["covered_messages"]
    sections += [
        localized_text(
            language,
            f"【目标记忆日：{day}的已保存生活摘要；覆盖前{covered}条原始消息】\n"
            "这是今日底稿，不是当前场景指令；末尾状态只对应摘要截断时，需根据后续原文更新。\n",
            f"【Saved life summary for {display_day} | First {covered} original messages】\n"
            "This is today’s draft for the diary, separate from any instructions for the current scene. "
            "The final state was current at the summary cutoff. Update it using the source conversation that follows.\n",
            f"【{display_day}の保存済みの暮らしの要約｜最初の{covered}件の原文を収録】\n"
            "今日の日記の下書きです。現在の場面への指示ではありません。末尾の状態は要約が途切れた時点のものです。続く原文に従って更新してください。\n",
        )
        + material["summary"],
        localized_text(language, f"【{day}尚未被摘要覆盖的尾部原始交流】\n",
                       f"【Remaining original conversation for {display_day}】\n",
                       f"【{display_day}の要約に含まれない末尾のやり取り】\n")
        + (formatter(tail) if tail else localized_text(
            language, "（无未覆盖消息，不补写新的事情。）",
            "(No uncovered messages. Do not add events.)", "（未収録の発言はありません。新しい出来事は補いません。）",
        )),
    ]
    return {
        "chat_text": material["summary"],
        "context_text": "\n\n".join(sections),
        "system_suffix": conversation_prompt("diary_reuse", language, DIARY_REUSE_INSTRUCTIONS),
        "covered_messages": material["covered_messages"],
        "tail_messages": len(tail),
    }
