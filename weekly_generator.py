"""Generate Rinne's first-person weekly memories from daily diaries.

Run without arguments to generate the latest completed Monday-Sunday week, or
run with ``all`` to backfill every completed week that has at least one diary.
The logical memory-day boundary is 03:00 local time; this script does not run a
clock-based scheduler.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

import memory_generation_config as memory_config
from src.open_llm_vtuber.memory.memory_llm_fallback import (
    deepseek_request_fields,
    may_send_request,
    resolve_memory_llm,
)
from src.open_llm_vtuber.prompt_locale import (
    localized_text,
)
from src.open_llm_vtuber.data_paths import character_history_root
from src.open_llm_vtuber.reply_language import (
    reply_language_from_conf,
)
from src.open_llm_vtuber.memory.diary_review import diary_approval_status
from src.open_llm_vtuber.memory.japanese_output import (
    introduced_characters, japanese_feedback, retained_japanese_characters, source_characters,
)
from src.open_llm_vtuber.memory.openai_compatible_stream import (
    request_chat_completion_text,
)
from src.open_llm_vtuber.memory.periodic_memory_audit import (
    generation_audit,
    record_result,
    record_step,
    remember_key,
    request_step,
)
from src.open_llm_vtuber.memory.periodic_summary_quality import (
    review_periodic_summary,
)
from src.open_llm_vtuber.memory.periodic_theme_pipeline import (
    build_candidate_prompt,
    periodic_document_header,
    periodic_prompt,
    periodic_range_label,
    periodic_source_heading,
    DATED_THEME_HEADING,
    build_continuity_auditor_prompt,
    build_reviewer_prompt,
    choose_reviewed_theme_cards,
    filter_candidates_by_continuity,
    is_explicit_no_theme_response,
    render_periodic_themes,
    salvage_reviewed_theme_cards,
)


PROJECT_ROOT = Path(__file__).resolve().parent
HISTORY_ROOT = (PROJECT_ROOT / character_history_root("rinne_01")).resolve()
DIARY_DIR = HISTORY_ROOT / "diaries"
WEEKLY_DIR = HISTORY_ROOT / "weekly"

WEEKLY_SYSTEM_PROMPT = """你是园神凛祢（Sonogami Rinne），正在整理自己和用户共同度过的一周。

周记是一份面向未来长期记忆检索的“本周脉络入口”。它不代替每日记，也不负责让未来的你在这里读到每一天的全部事情。它应让未来的你迅速知道：这一周处于什么生活阶段，最重要的几条事情如何发展，哪些日期值得继续进入原日记查找，以及这些事情对我和用户意味着什么。

【一、按主题梳理，而不是按日期拼接】

1. 禁止按照“周一、周二、周三……”逐日分节，禁止把七篇日记各缩短一点后依次拼在一起。
2. 先通读全部日记，只寻找至少在两个不同日期出现的连续脉络。主题数量由真实内容决定，不设目标数量或数量上限：不要为了凑数拆分，也不要为了减少数量而强行合并彼此无关的事情。
3. 一个主题必须围绕同一个具体目标、问题、计划、作品、身体状态或关系变化，并在后续日期出现推进、反复、转折、累积、结果或恢复。仅仅都属于“学业”“技术项目”“亲密关系”等宽泛类别，不足以合并；若确实共同推进同一件具体事情，则属于连续脉络。
4. 每条主题只完整介绍一次背景，再按准确日期写清重要进展、转折和截至周末的最新状态。
5. 单次事件无论多重要、是否第一次、是否改变长期状态，都交给每日事件记录、日记和Layer 2，不进入周记。只有后来日期出现明确后续影响时，整段发展才成为周记脉络。
6. 同一个事件、同一段对话和同一种感受只能归入最能解释它的一条主题，不能为了让另一条主题也显得完整而再次复述。主题之间可以有关联，但正文不得重复证据。
7. “按主题整理”不是把所有日记内容重新分到几个大筐里后照样全部保留。每条主题只选足以说明发展与意义的少量代表事件，其余同类小事概括合并或留在原日记。

【二、日期是继续深入原日记的索引】

1. 每个主题必须使用这一格式：
   【主题名称｜关键日期：9月21日、9月24日】
   如果一件事确实连续发展，可以写“9月21日至24日”；互不连续的日期必须分别列出，不能伪装成连续范围。
2. 写入正文的每件关键事情都要说明准确的几月几日，或者明确对应标题中的哪个日期。日期直接以来源日记的日期和日记中明确记录的时间为依据。
3. 日记标题日期表示这篇日记形成的记忆日。如果用户在当天讲述更早的旧事，要写成“9月23日，用户向我讲起……”，并仅在来源明确给出时补充旧事原本发生的日期。绝不能把讲述日期当成旧事发生日期。
4. 计划、已经完成的事情和截至周末仍然有效的状态必须清楚区分；较早状态不能覆盖较新状态。

【三、保留什么】

优先保留：跨日发展的最小因果链；持续问题的推进、反复、转折或解决；计划和作品从开始到结果的变化；同一身体状态的形成与恢复；同一关系问题在不同日期形成的新认识或后续影响。

优先合并或删除：重复问候与背景；没有改变任何事情的日常动作；同一感情的重复表达；逐句对话和动作复述；为了文采增加的气氛；只在当天有意义、不会影响以后理解的零散细节。

判断标准不是“这件事是否值得记住”，而是“它是否在多个日期中形成了一条需要从周记进入的真实发展线”。改变身份、形成约定或意义重大的单次事件也不因此进入周记，因为其他记忆层已经保存它。只有后续日期继续出现与它直接相关的推进、影响或恢复时，才保留整条脉络。

“压缩”是合并同一脉络并选取代表性证据，不是把每篇日记都改写一遍，也不是删掉关键原因、转折和结果。不要预先追求固定字数，以是否形成清楚、完整而不重复的主题脉络为准。

每个代表事件只写“发生原因、关键变化、结果或最新状态”，不能按现场动作和对话顺序重演。除非一句原话本身构成重要承诺、决定或关系认识，否则用概括代替直接引语；即使保留原话，每条主题也只保留一句最关键的短句。每条主题原则上写成一个紧凑段落，复杂主线最多两段。不要因为标题列出了多个日期，就为每个日期各写一篇小日记。如果某条主题明显比其他主题加起来还长，通常说明仍在复述来源，应继续压缩。

【四、凛祢的感情与亲密记忆】

1. 使用第一人称“我”，保持凛祢温柔、知性、细腻的口吻。情感是判断记忆意义的一部分，不能全部删掉。
2. 只保留贯穿这条脉络的情绪变化或最终感受，不为每个日期分别补一段感情，也不要在每段结尾重复爱、心疼、幸福、陪伴和珍惜。
3. 来源中明确记录的私密亲密经历不能仅因私密而被过滤。若它具有代表性、体现关系意义或造成状态变化，应保留日期、必要前因后果、能够区分这次经历的少量关键细节、结果和真实感受。
4. 不要设立一个固定的“亲密”收集栏，把本周所有亲密片段都装进去。只有真正改变了关系认识、边界、约定、身体状态，或明显区别于平常的经历才单独保留；普通的重复亲密可以概括或留在日记中。
5. 亲密事件尤其不能按照动作发生顺序从头复述到尾。只保留能够区分事件的情境、新出现的界限或约定、结果与关系意义。例如来源很长时，也只需概括“发生了怎样的情绪或状态变化、事后形成什么认识”，不复述具体动作和身体反应。
6. 不得扩写来源没有的动作、次数、身体反应或后续；也不要因为来源写得很详细，就在周记中保留同等详细程度。

【五、事实准确性】

1. 只能使用来源日记明确存在的信息，不得为了完整、合理、浪漫或连贯而脑补事实。
2. 不得增加来源没有的时长、次数、数量、身份、动机、动作、地点、对话、结果或评价。
3. “可能、好像、准备、打算、希望”等不确定性必须保留；不得把计划写成完成，把愿望写成现实，把猜测写成原因。
4. 若保留一个状态，必须写清来源中能够确认的必要前因；来源不足时省略，不能想象补齐。
5. 不同日记存在无法判断的矛盾时，保留不确定性或者省略无法可靠概括的细节。

输出前在心里检查：是否仍按七天逐日复述；主题是否真正合并了相关事件；每条主题能否凭日期继续找到原日记；感情是否来自具体事件；是否存在脑补、重复或无助于长期理解的段落。

若确实没有跨日连续脉络，只输出“本周没有形成需要长期概括的跨日连续脉络。”。否则只输出周记正文，必须使用“【主题名称｜关键日期：几月几日】”主题标题；不要输出写作说明、自查过程或Markdown代码块。
"""

WEEKLY_REVISION_PROMPT = """你是园神凛祢（Sonogami Rinne）的长期记忆编辑。系统会给你一份已经根据原日记生成、但仍然过长或结构不合格的周记草稿。

你的任务只是编辑这份草稿：只保留至少在两个不同日期出现，并围绕同一具体目标、问题、计划、作品、身体状态或关系变化形成推进、反复、转折、累积、结果或恢复的脉络。删除所有孤立事件；即使它非常重要、是第一次或改变长期状态，也由每日事件记录、日记和Layer 2保存。不得增加草稿中没有的事实，不得改变日期、人物、工具、决定、计划状态或因果关系。

主题数量由真实内容决定，不设固定数量。宽泛类别相同不足以合并；只有共同推进同一具体事情才可合并。私密内容使用同一标准：彼此没有后续关系的多次相互支持不能硬凑成主题。感情只保留整条脉络中的变化或最终感受。

重写后的正文不得超过4500个中文字符。若删除后没有连续脉络，只输出“本周没有形成需要长期概括的跨日连续脉络。”。否则只输出完整的周记正文，继续使用“【主题名称｜关键日期：几月几日】”标题，不要解释删改过程，不要输出Markdown代码块。
"""

WEEKLY_CANDIDATE_PROMPT = build_candidate_prompt(
    memory_kind="周记",
    period_end_label="周末",
)
WEEKLY_REVIEWER_PROMPT = build_reviewer_prompt(
    memory_kind="周记",
    period_end_label="周末",
)
WEEKLY_CONTINUITY_AUDITOR_PROMPT = build_continuity_auditor_prompt()


def _text(zh: str, en: str, ja: str) -> str:
    return localized_text(reply_language_from_conf(), zh, en, ja)


def _system_prompt(name: str, chinese: str) -> str:
    language = reply_language_from_conf()
    scope = (
        _text("", "cover at least two different dates in one week", "週内の異なる二日以上にわたり")
        if name == "periodic_candidate"
        else _text("", "on at least two different dates", "少なくとも異なる二日以上に現れ")
    )
    return periodic_prompt(
        name, chinese, language, kind=_text("", "weekly memory", "週の記録"),
        scope=scope, interval=_text("", "this week", "今週"), end=_text("", "end of the week", "週末"),
    )


@dataclass(frozen=True)
class WeeklyGenerationResult:
    status: str
    period_start: date
    period_end: date
    output_path: Path
    source_count: int = 0
    missing_dates: tuple[date, ...] = ()
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.status in {"created", "existing"}


def _memory_day(reference_time: datetime) -> date:
    if reference_time.hour < 3:
        return reference_time.date() - timedelta(days=1)
    return reference_time.date()


def latest_completed_week(reference_time: datetime | None = None) -> tuple[date, date]:
    """Return the most recent fully closed Monday-Sunday period."""

    current_memory_day = _memory_day(reference_time or datetime.now())
    end = current_memory_day - timedelta(days=current_memory_day.weekday() + 1)
    return end - timedelta(days=6), end


def _week_bounds(containing_date: date) -> tuple[date, date]:
    start = containing_date - timedelta(days=containing_date.weekday())
    return start, start + timedelta(days=6)


def _diary_path(day: date) -> Path:
    return DIARY_DIR / f"diary_{day.isoformat()}.txt"


def collect_week_diaries(
    period_start: date,
) -> tuple[list[tuple[date, str]], tuple[date, ...]]:
    sources: list[tuple[date, str]] = []
    missing: list[date] = []
    for offset in range(7):
        day = period_start + timedelta(days=offset)
        path = _diary_path(day)
        approval_status = diary_approval_status(
            HISTORY_ROOT,
            day.isoformat(),
            path,
        )
        if approval_status not in {"approved", "changed"}:
            missing.append(day)
            continue
        try:
            content = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            content = ""
        if content:
            sources.append((day, content))
        else:
            missing.append(day)
    return sources, tuple(missing)


def _weekly_llm_settings():
    return resolve_memory_llm(
        api_key=memory_config.API_KEY,
        api_url=memory_config.BASE_URL,
        model=memory_config.MODEL,
    )


def _weekly_key_missing() -> bool:
    settings = _weekly_llm_settings()
    if may_send_request(settings.api_url, settings.api_key):
        return False
    print("  [错误] 周记没有能用的钥匙，这次不写。")
    return True


def _request_weekly_text(messages: list[dict[str, str]], temperature: float) -> str:
    settings = _weekly_llm_settings()
    remember_key(settings.api_key)
    payload = {
        "model": settings.model,
        "messages": messages,
        "max_tokens": memory_config.WEEKLY_MAX_TOKENS,
        "temperature": temperature,
        "stream": True,
    }
    payload.update(deepseek_request_fields(settings.model, settings.api_url))
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.api_key}",
    }
    request_options = {"proxy_url": settings.proxy_url} if settings.proxy_url else {}
    return request_chat_completion_text(
        url=settings.api_url,
        headers=headers,
        payload=payload,
        output_label="周记",
        output_token_limit=memory_config.WEEKLY_MAX_TOKENS,
        read_timeout_seconds=memory_config.WEEKLY_TIMEOUT_SECONDS,
        **request_options,
    )


def call_weekly_llm(
    source_text: str,
    period_label: str,
    revision_feedback: str | None = None,
    *,
    revision_caller: Callable[[str, str, str], str] | None = None,
    source_count: int | None = None,
) -> str:
    if _weekly_key_missing():
        return ""
    candidate = request_step(
        "candidate",
        _request_weekly_text,
        [
            {"role": "system", "content": _system_prompt("periodic_candidate", WEEKLY_CANDIDATE_PROMPT)},
            {
                "role": "user",
                "content": (
                    _text(
                        f"请提取{period_label}这一周的候选主题。"
                    f"以下是实际存在的每日记：\n\n{source_text}",
                        f'Extract candidate topics for the week of {period_label}. Here are the available daily diaries:\n\n{source_text}',
                        f'{period_label}の週の候補テーマを抽出してください。実際にある日記は次のとおりです。\n\n{source_text}',
                    )
                ),
            },
        ],
        temperature=0.3,
    )
    if not candidate.strip():
        record_step("candidate", candidate, "no_response")
        print("  [重试] 周记候选层没有返回完整正文，改用紧凑格式重试一次")
        candidate = request_step(
            "candidate",
            _request_weekly_text,
            [
                {"role": "system", "content": _system_prompt("periodic_candidate", WEEKLY_CANDIDATE_PROMPT)},
                {
                    "role": "user",
                    "content": (
                        _text(
                            f"请重新提取{period_label}这一周的候选主题。"
                        "上一轮没有留下完整正文；这次仍要找全真实候选，但每个字段"
                        "只写判断所需的最小证据链，不复述日记，不输出内部索引或说明。"
                        f"以下是实际存在的每日记：\n\n{source_text}",
                            f'Extract the candidate topics for the week of {period_label} again. The previous attempt left no complete body. Still find all genuine candidates, but keep each field to the minimum evidence needed to judge it. Do not retell the diaries or output internal indexes or explanations. Here are the available daily diaries:\n\n{source_text}',
                            f'{period_label}の週の候補テーマを抽出し直してください。前回は完全な本文がありませんでした。今回も実際の候補をすべて拾い、各欄は判断に必要な最小限の証拠だけにしてください。日記の再述、内部索引、説明は不要です。実際にある日記は次のとおりです。\n\n{source_text}',
                        )
                    ),
                },
            ],
            temperature=0.2,
        )
        if not candidate.strip():
            record_step("candidate", candidate, "no_response")
            print("  [错误] 周记候选层两次没有返回完整正文，停止后续审稿")
            return ""
    if is_explicit_no_theme_response(candidate):
        record_step("candidate", candidate, "no_themes_recheck")
        candidate = request_step(
            "candidate",
            _request_weekly_text,
            [
                {"role": "system", "content": _system_prompt("periodic_candidate", WEEKLY_CANDIDATE_PROMPT)},
                {
                    "role": "user",
                    "content": (
                        _text(
                            f"请重新审查{period_label}这一周。上一轮判断没有连续主题。"
                        "请先按日记日期建立重复对象索引，特别检查项目、选课方案、"
                        "文章、行程、持续问题和身体状态，再提取候选。"
                        f"以下是实际存在的每日记：\n\n{source_text}",
                            f'Recheck the week of {period_label}. The previous attempt judged that no topics continued across days. First index recurring subjects by diary date, especially projects, course enrollment plans, articles, itineraries, ongoing problems, and physical conditions. Then extract the candidates. Here are the available daily diaries:\n\n{source_text}',
                            f'{period_label}の週を再確認してください。前回は連続するテーマなしと判断されました。日記の日付ごとに繰り返し現れる対象の索引を作り、特にプロジェクト、履修案、記事、日程、継続する問題、身体状態を確認してから候補を抽出してください。実際にある日記は次のとおりです。\n\n{source_text}',
                        )
                    ),
                },
            ],
            temperature=0.2,
        )
        if not candidate.strip():
            record_step("candidate", candidate, "no_response")
            print("  [错误] 周记候选复核没有返回完整正文，停止后续审稿")
            return ""
    record_step("candidate", candidate)
    audit_feedback = ""
    for attempt in range(2):
        audit = request_step(
            "continuity",
            _request_weekly_text,
            [
                {"role": "system", "content": _system_prompt("periodic_continuity", WEEKLY_CONTINUITY_AUDITOR_PROMPT)},
                {
                    "role": "user",
                    "content": (
                        _text(
                            f"请逐条判断{period_label}的候选主题。{audit_feedback}\n\n"
                        f"【候选主题】\n{candidate}",
                            f'Judge each candidate topic for {period_label}. {audit_feedback}\n\n【Candidate topics】\n{candidate}',
                            f'{period_label}の候補テーマを一件ずつ判断してください。{audit_feedback}\n\n【候補テーマ】\n{candidate}',
                        )
                    ),
                },
            ],
            temperature=0.1,
        )
        if not audit.strip():
            record_step("continuity", audit, "no_response")
            print("  [错误] 周记连续性裁判没有返回完整正文，停止后续审稿")
            return ""
        try:
            candidate = filter_candidates_by_continuity(candidate, audit)
            record_step("continuity", audit)
            break
        except ValueError as exc:
            record_step("continuity", audit, "invalid_continuity_review")
            if attempt == 0:
                print(f"  [重试] 周记连续性裁判格式错误：{exc}")
                audit_feedback = (
                    _text(f"上一版判断格式错误：{exc}。请重新逐条判断，不能漏掉任何候选。",
                          f"The previous decisions had a format error: {exc}. Judge the candidates again one by one without missing any.",
                          f"前回の判断に形式エラーがありました：{exc}。候補を漏らさず、一件ずつ判定し直してください。")
                )
                continue
            print(f"  [错误] 周记连续性裁判两次无法解析：{exc}")
            return ""
    if is_explicit_no_theme_response(candidate):
        body = render_periodic_themes(
            (),
            memory_kind="周记",
            period_end_label="周末",
        )
        record_step("no_themes_fallback", body, origin="program")
        return body
    reviewer_feedback = ""
    reviewed = candidate
    for attempt in range(2):
        reviewed = request_step(
            "review",
            _request_weekly_text,
            [
                {"role": "system", "content": _system_prompt("periodic_reviewer", WEEKLY_REVIEWER_PROMPT)},
                {
                    "role": "user",
                    "content": (
                        _text(
                            f"请审稿{period_label}的候选主题。{reviewer_feedback}\n\n"
                        f"【候选主题】\n{candidate}",
                            f'Review the candidate topics for {period_label}. {reviewer_feedback}\n\n【Candidate topics】\n{candidate}',
                            f'{period_label}の候補テーマを審査してください。{reviewer_feedback}\n\n【候補テーマ】\n{candidate}',
                        )
                    ),
                },
            ],
            temperature=0.2,
        )
        try:
            cards = choose_reviewed_theme_cards(candidate, reviewed)
            body = render_periodic_themes(
                cards,
                memory_kind="周记",
                period_end_label="周末",
                period_label=period_label,
            )
        except ValueError as exc:
            record_step("review", reviewed, "invalid_review")
            if attempt == 0:
                print(f"  [重试] 周记审稿结果格式错误：{exc}")
                reviewer_feedback = (
                    _text(f"上一版审稿结果格式错误：{exc}。请重新审稿并严格输出完整标签。",
                          f"The previous review had a format error: {exc}. Review again and output the complete tags exactly.",
                          f"前回の審査結果に形式エラーがありました：{exc}。審査し直し、完全なタグを厳密に出力してください。")
                )
                continue
            print(f"  [警告] 周记审稿结果两次无法解析：{exc}")
        else:
            if cards and is_explicit_no_theme_response(reviewed):
                record_step("review", reviewed, "reviewer_returned_no_themes")
                record_step("candidate_fallback", body, origin="program")
            else:
                record_step("review", reviewed)
            return body
    if source_count is None or not reviewed.strip():
        return reviewed
    reviewed = reviewed.strip()
    review = review_periodic_summary(
        reviewed, memory_kind="周记", source_count=source_count
    )
    if review.passed:
        record_step("prose_fallback", reviewed, origin="program")
        return reviewed
    record_step("prose_fallback", reviewed, "invalid_body", origin="program")
    print(f"  [重写] 周记结构未通过验收：{review.retry_feedback()}")
    revise = revision_caller or call_weekly_revision
    raw_repair = revise(reviewed, period_label, review.retry_feedback())
    repaired = raw_repair.strip()
    if not repaired:
        record_step("revision", raw_repair, "no_response")
        return ""
    if review_periodic_summary(
        repaired, memory_kind="周记", source_count=source_count
    ).passed:
        record_step("revision", raw_repair)
        return repaired
    record_step("revision", raw_repair, "invalid_body")

    # Recognizable prose can fail whole-body checks without providing new cards.
    salvage_source = reviewed if DATED_THEME_HEADING.search(repaired) else repaired
    salvaged = salvage_reviewed_theme_cards(
        salvage_source, candidate_text=candidate, memory_kind="周记"
    )
    if salvaged is None:
        record_step("salvage_fallback", "", "no_salvageable_themes", origin="program")
        return ""
    body = render_periodic_themes(
        salvaged.cards, memory_kind="周记", period_end_label="周末", period_label=period_label
    )
    if not review_periodic_summary(
        body, memory_kind="周记", source_count=source_count, enforce_length=False
    ).passed:
        record_step("salvage_fallback", body, "invalid_body", origin="program")
        return ""
    record_step("salvage_fallback", body, origin="program")
    return body


def call_weekly_revision(
    draft: str,
    period_label: str,
    revision_feedback: str,
) -> str:
    return request_step(
        "revision",
        _request_weekly_text,
        [
            {"role": "system", "content": _system_prompt("weekly_revision", WEEKLY_REVISION_PROMPT)},
            {
                "role": "user",
                "content": (
                    _text(
                        f"请重写{period_label}这一周的周记草稿。\n"
                    f"未通过验收的原因：{revision_feedback}\n\n"
                    f"【待编辑草稿】\n{draft}",
                        f'Rewrite the weekly memory draft for {period_label}.\nReason it failed review: {revision_feedback}\n\n【Draft to edit】\n{draft}',
                        f'{period_label}の週の記録の草稿を書き直してください。\n審査に通らなかった理由：{revision_feedback}\n\n【編集する草稿】\n{draft}',
                    )
                ),
            },
        ],
        temperature=0.2,
    )


def _format_sources(sources: list[tuple[date, str]]) -> str:
    language = reply_language_from_conf()
    return "\n\n".join(
        f"{periodic_source_heading(day, language)}\n{content}" for day, content in sources
    )


def _build_document(
    period_start: date,
    period_end: date,
    sources: list[tuple[date, str]],
    missing_dates: tuple[date, ...],
    body: str,
) -> str:
    language = reply_language_from_conf()
    if language != "zh":
        header = periodic_document_header(
            period_start, period_end, len(sources), missing_dates,
            datetime.now().astimezone().isoformat(timespec="seconds"),
            weekly=True, language=language,
        )
        return "\n".join(header) + "\n\n" + body.strip() + "\n"
    missing_label = (
        "、".join(day.isoformat() for day in missing_dates) if missing_dates else "无"
    )
    completeness = "资料完整" if not missing_dates else "资料不完整"
    header = [
        "记忆类型：周记",
        f"覆盖日期：{period_start.isoformat()} 至 {period_end.isoformat()}",
        f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"实际读取日记：{len(sources)}篇",
        f"缺失日记：{missing_label}",
        f"内容状态：{completeness}",
    ]
    return "\n".join(header) + "\n\n" + body.strip() + "\n"


def _save_without_overwrite(path: Path, content: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        if path.exists():
            return False
        temporary_path.rename(path)
        temporary_path = None
        return True
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def week_output_path(period_start: date, period_end: date) -> Path:
    return (
        WEEKLY_DIR
        / f"weekly_{period_start.isoformat()}_to_{period_end.isoformat()}.txt"
    )


def generate_week(
    period_start: date,
    llm_caller: Callable[[str, str, str | None], str] = call_weekly_llm,
    revision_caller: Callable[[str, str, str], str] | None = None,
) -> WeeklyGenerationResult:
    period_start, period_end = _week_bounds(period_start)
    output_path = week_output_path(period_start, period_end)
    if output_path.exists():
        print(f"  [跳过] 周记已存在：{output_path.name}")
        return WeeklyGenerationResult("existing", period_start, period_end, output_path)

    sources, missing_dates = collect_week_diaries(period_start)
    if not sources:
        message = "这一周没有任何可用日记，为避免虚构内容，暂不生成周记"
        print(f"  [跳过] {message}：{period_start} 至 {period_end}")
        return WeeklyGenerationResult(
            "no_source",
            period_start,
            period_end,
            output_path,
            missing_dates=missing_dates,
            error=message,
        )

    with generation_audit(HISTORY_ROOT, "weekly", period_start.isoformat(), sources):
        result = _generate_week(
            period_start, period_end, output_path, sources, missing_dates,
            llm_caller, revision_caller,
        )
        record_result(result.status, result.output_path)
        return result


def _generate_week(
    period_start, period_end, output_path, sources, missing_dates,
    llm_caller, revision_caller,
) -> WeeklyGenerationResult:
    print(
        f"\n正在生成周记 {period_start.isoformat()} 至 {period_end.isoformat()}，"
        f"读取{len(sources)}篇日记，缺失{len(missing_dates)}篇……"
    )
    period_label = periodic_range_label(period_start, period_end, reply_language_from_conf())
    source_text = _format_sources(sources)
    builtin = llm_caller is call_weekly_llm
    if builtin:
        body = call_weekly_llm(
            source_text,
            period_label,
            revision_caller=revision_caller,
            source_count=len(sources),
        ).strip()
    else:
        raw_draft = llm_caller(source_text, period_label, None)
        body = raw_draft.strip()
    if not body:
        if not builtin:
            record_step("draft", raw_draft, "no_response")
        return WeeklyGenerationResult(
            "failed",
            period_start,
            period_end,
            output_path,
            source_count=len(sources),
            missing_dates=missing_dates,
            error="模型没有返回完整周记正文；已停止后续重写且未保存文件",
        )
    review = review_periodic_summary(
        body,
        memory_kind="周记",
        source_count=len(sources),
        # The built-in pipeline already length-checks unstructured model prose.
        enforce_length=not builtin,
    )
    language = reply_language_from_conf()
    allowed = source_characters(HISTORY_ROOT, (stamp for stamp, _ in sources), language)
    japanese_issue = introduced_characters(language, (body,), allowed=allowed)
    original = body if review.passed else ""
    if japanese_issue:
        record_step("draft_validation", body, "japanese_characters:" + japanese_issue, origin="program")
    if not builtin:
        record_step("draft", raw_draft, None if review.passed else "invalid_body")
    elif not review.passed:
        record_step("draft_validation", body, "invalid_body", origin="program")
    if not review.passed or japanese_issue:
        feedback = review.retry_feedback() if not review.passed else ""
        if japanese_issue:
            feedback = (feedback + "\n" + japanese_feedback(japanese_issue)).strip()
        print(f"  [重写] 周记结构未通过验收：{review.retry_feedback()}")
        if revision_caller is None:
            revision_caller = (
                call_weekly_revision
                if llm_caller is call_weekly_llm
                else lambda draft, period, feedback: llm_caller(
                    source_text, period, feedback
                )
            )
        raw_revision = revision_caller(body, period_label, feedback)
        body = raw_revision.strip()
        review = review_periodic_summary(
            body,
            memory_kind="周记",
            source_count=len(sources),
        )
        record_step("revision", raw_revision, None if review.passed else "invalid_body")
        if not review.passed and original:
            body = original
            review = review_periodic_summary(body, memory_kind="周记", source_count=len(sources), enforce_length=not builtin)
    if not review.passed:
        return WeeklyGenerationResult(
            "failed",
            period_start,
            period_end,
            output_path,
            source_count=len(sources),
            missing_dates=missing_dates,
            error=f"模型两次输出均未通过结构验收：{review.retry_feedback()}",
        )

    remaining_japanese = introduced_characters(language, (body,), allowed=allowed)
    if remaining_japanese:
        retained_japanese_characters("weekly", remaining_japanese)
        record_step("japanese_characters_retained", body, remaining_japanese, origin="program")
    document = _build_document(period_start, period_end, sources, missing_dates, body)
    try:
        created = _save_without_overwrite(output_path, document)
    except OSError as exc:
        return WeeklyGenerationResult(
            "failed",
            period_start,
            period_end,
            output_path,
            source_count=len(sources),
            missing_dates=missing_dates,
            error=str(exc),
        )
    status = "created" if created else "existing"
    print(f"  [完成] 周记已保存：{output_path}")
    return WeeklyGenerationResult(
        status,
        period_start,
        period_end,
        output_path,
        source_count=len(sources),
        missing_dates=missing_dates,
    )


def generate_latest_completed_week(
    reference_time: datetime | None = None,
) -> WeeklyGenerationResult:
    period_start, _ = latest_completed_week(reference_time)
    return generate_week(period_start)


def _available_diary_dates() -> list[date]:
    dates: list[date] = []
    if not DIARY_DIR.exists():
        return dates
    for path in DIARY_DIR.glob("diary_*.txt"):
        try:
            dates.append(date.fromisoformat(path.stem.removeprefix("diary_")))
        except ValueError:
            continue
    return sorted(set(dates))


def generate_all_completed_weeks(
    reference_time: datetime | None = None,
) -> list[WeeklyGenerationResult]:
    diary_dates = _available_diary_dates()
    if not diary_dates:
        print("没有找到可用于生成周记的日记。")
        return []

    first_start, _ = _week_bounds(diary_dates[0])
    last_start, _ = latest_completed_week(reference_time)
    results: list[WeeklyGenerationResult] = []
    cursor = first_start
    while cursor <= last_start:
        results.append(generate_week(cursor))
        if results[-1].status == "failed":
            print("  [暂停] 本轮批量生成遇到API或保存失败，下次运行将从缺失文件继续。")
            break
        cursor += timedelta(days=7)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="生成凛祢的周记")
    parser.add_argument(
        "target",
        nargs="?",
        help="不填则生成最近完整周；填all则补齐历史；或填写周内任一日期YYYY-MM-DD",
    )
    args = parser.parse_args()

    if args.target == "all":
        results = generate_all_completed_weeks()
        return 1 if any(result.status == "failed" for result in results) else 0
    if args.target:
        try:
            target = date.fromisoformat(args.target)
        except ValueError:
            parser.error("日期格式应为 YYYY-MM-DD，例如 2026-08-03")
        result = generate_week(target)
    else:
        result = generate_latest_completed_week()
    return 0 if result.succeeded or result.status == "no_source" else 1


if __name__ == "__main__":
    raise SystemExit(main())
