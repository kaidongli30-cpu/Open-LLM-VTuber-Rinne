"""Lightweight structural checks for weekly and monthly memory summaries."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..prompt_locale import EN_MEMORY_DATE_PATTERN, localized_text
from ..reply_language import prose_character_limit, prose_validation_limit, reply_language_from_conf
from .periodic_theme_pipeline import DATED_THEME_HEADING, is_periodic_empty_body


_ANY_BRACKET_HEADING = re.compile(r"^\s*【[^】\n]+】\s*$", re.MULTILINE)
_DAILY_HEADING = re.compile(
    r"^\s*(?:(?:周|星期)[一二三四五六日天]|[月火水木金土日]曜日)\s*[（(]?\s*\d{1,2}月\d{1,2}日"
    rf"|^\s*(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)[, ]+\(?{EN_MEMORY_DATE_PATTERN}",
    re.MULTILINE,
)


_QUOTED_SPEECH = re.compile(r'“[^”]*”|"[^"\n]*"')
_EN_RINNE_NARRATION = re.compile(
    r"\bRinne(?: and the user)?\s+"
    r"(?:was|were|felt|thought|wanted|hoped|worried|remembered|realized|noticed|"
    r"said|answered|asked|told|decided|promised|agreed|thanked|helped)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PeriodicSummaryReview:
    issues: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return not self.issues

    def retry_feedback(self) -> str:
        language = reply_language_from_conf()
        return localized_text(language, "；", "\n", "。").join(self.issues)


def review_periodic_summary(
    body: str,
    *,
    memory_kind: str,
    source_count: int,
    enforce_length: bool = True,
) -> PeriodicSummaryReview:
    """Check the structure and, for model-written prose, the total length."""

    language = reply_language_from_conf()
    issues: list[str] = []
    if not body.strip():
        issues.append(localized_text(language, "没有生成正文", "No body was generated", "本文が生成されませんでした"))
        return PeriodicSummaryReview(tuple(issues))

    if is_periodic_empty_body(body):
        return PeriodicSummaryReview()

    if language == "en":
        prose = _ANY_BRACKET_HEADING.sub("", body)
        unquoted = _QUOTED_SPEECH.sub("", prose)
        if _EN_RINNE_NARRATION.search(unquoted):
            issues.append(
                "Rinne is the narrator. Rewrite third-person narration about her "
                "in the first person, using I, me, and my outside direct quotes."
            )

    base_limit = 4500 if memory_kind == "周记" else 5000
    if enforce_length and len(body) > prose_validation_limit(base_limit, language):
        character_limit = prose_character_limit(base_limit, language)
        issues.append(localized_text(
            language,
            f"正文有{len(body)}个字符，超过{memory_kind}当前{character_limit}字符的验收上限；"
            "应删除来源复述，只保留主题脉络、关键日期、转折、结果和感情意义",
            f"The body is {len(body)} characters, above the {character_limit}-character limit. "
            "Remove retellings of the source and keep only topic threads, key dates, turning points, outcomes, and emotional significance.",
            f"本文が{len(body)}文字あり、上限の{character_limit}文字を超えています。"
            "元の記録の再述を削り、テーマの流れ、主な日付、転機、結果、感情の意味だけを残してください。",
        ))

    theme_count = len(DATED_THEME_HEADING.findall(body))
    bracket_heading_count = len(_ANY_BRACKET_HEADING.findall(body))
    if theme_count == 0:
        issues.append(localized_text(language, "没有使用“【主题｜关键日期：几月几日】”主题标题", "Missing topic headings in the form 【Topic｜Key dates: May 15】", "「【テーマ｜主な日付：5月15日】」形式の題名がありません"))
    elif bracket_heading_count != theme_count:
        issues.append(localized_text(language, "存在没有日期索引的额外标题", "Extra headings have no date index", "日付索引のない余分な題名があります"))

    daily_heading_count = len(_DAILY_HEADING.findall(body))
    if memory_kind == "周记" and source_count >= 4 and daily_heading_count >= 4:
        issues.append(localized_text(language, "仍按周一到周日逐日分节，像多篇日记的拼接", "It still uses Monday-to-Sunday daily sections, like stitched-together diaries", "月曜日から日曜日まで日ごとに分かれ、日記をつないだ構成になっています"))
    elif memory_kind == "月记" and daily_heading_count >= 7:
        issues.append(localized_text(language, "仍以大量逐日章节组织，未形成月度主题脉络", "It still has many daily sections without monthly threads", "日ごとの節が多く、月単位のテーマの流れができていません"))

    return PeriodicSummaryReview(tuple(issues))
