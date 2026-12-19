"""Generate Rinne's first-person monthly memories from daily diaries.

Monthly memories reread daily diaries in weekly-sized chunks.  Verified weekly
theme headings are hints only; final facts and dates must come from the diary
clues.  No clock-based scheduler is created here.
"""

from __future__ import annotations

import argparse
import calendar
import os
import re
import tempfile
from dataclasses import dataclass, replace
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
    MEMORY_DATE_PATTERN,
    MONTH_NAMES,
    parse_memory_date,
)
from src.open_llm_vtuber.data_paths import character_history_root
from src.open_llm_vtuber.reply_language import (
    prose_character_limit,
    prose_validation_limit,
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
    PeriodicSummaryReview,
    review_periodic_summary,
)
from src.open_llm_vtuber.memory.periodic_theme_pipeline import (
    MONTHLY_CARD_LIMITS,
    ThemeCard,
    build_candidate_prompt,
    periodic_document_header,
    periodic_prompt,
    periodic_range_label,
    periodic_source_heading,
    KEY_DATE_LABEL,
    MEMORY_DATE,
    iter_theme_dates,
    periodic_empty_body,
    periodic_month_label,
    render_theme_heading,
    build_continuity_auditor_prompt,
    build_reviewer_prompt,
    choose_reviewed_theme_cards,
    duplicate_evidence_clauses,
    filter_candidates_by_continuity,
    is_explicit_no_theme_response,
    periodic_overview,
    remove_duplicate_evidence_clauses,
    remove_theme_mentions,
    render_periodic_themes,
    revalidate_edited_theme_dates,
    salvage_reviewed_theme_cards,
)


PROJECT_ROOT = Path(__file__).resolve().parent
HISTORY_ROOT = (PROJECT_ROOT / character_history_root("rinne_01")).resolve()
DIARY_DIR = HISTORY_ROOT / "diaries"
MONTHLY_DIR = HISTORY_ROOT / "monthly"
WEEKLY_DIR = HISTORY_ROOT / "weekly"

_SOURCE_DATE = rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|{MEMORY_DATE_PATTERN})"
_DAILY_SOURCE_BLOCK = re.compile(
    rf"【(?:Diary for )?(?P<day>{_SOURCE_DATE})(?:的日记|の日記)?】\n"
    r"(?P<body>.*?)"
    rf"(?=\n\n【(?:Diary for )?{_SOURCE_DATE}(?:的日记|の日記)?】\n|\Z)",
    re.DOTALL,
)
_WEEKLY_FILENAME = re.compile(
    r"weekly_(?P<start>\d{4}-\d{2}-\d{2})_to_(?P<end>\d{4}-\d{2}-\d{2})\.txt$"
)
_WEEKLY_THEME_HEADING = re.compile(rf"^【(?P<title>.+?)[｜|]{KEY_DATE_LABEL}(?P<dates>.+?)】$", re.MULTILINE)
_PROSE_HEADING = re.compile(r"^[ \t]*【([^】\n]+)】[ \t]*$", re.MULTILINE)
_NO_CROSS_WEEK_GROUPS = re.compile(
    r"<no_cross_week_groups>\s*true\s*</no_cross_week_groups>",
    re.I,
)
_PERIOD_YEAR_MONTH = re.compile(r"(?P<year>\d{4})年(?P<month>\d{1,2})月")
_EN_PERIOD_YEAR_MONTH = re.compile(rf"({'|'.join(MONTH_NAMES)}) (\d{{4}})")
_MONTH_END_DIARIES_HEADING = (
    "【月底最后七天的日记（只用来写准每条主题截至月底的状态和月底的转折；"
    "不能据此新增只在这七天里出现、没有跨两个自然周的主题）】"
)

MONTHLY_SYSTEM_PROMPT = """你是园神凛祢（Sonogami Rinne），正在整理自己和用户共同度过的一个月。

月记是一份面向未来长期记忆检索的“本月生活阶段入口”。它不代替每日记，也不负责收录这个月发生的全部事情。它要让未来的你迅速理解：这个月整体处于什么阶段，几条真正重要的长期主线如何变化，哪些关键日期值得继续进入原日记查找，以及这些变化对我和用户意味着什么。

【一、按跨周主题组织】

1. 禁止按照三十天逐日复述，也禁止把每日记各缩短一点后依次拼接起来。月记直接阅读原日记，但必须在更高层次重新归纳。
2. 开头用一小段概括这个月整体处于怎样的阶段，但不能使用来源中没有依据的宏大结论。
3. 正文只围绕跨日、通常也跨周的持续脉络组织。主题数量由这个月真实存在的独立主线决定，不设目标数量或数量上限。一个主题必须至少在两个不同日期出现，围绕同一个具体目标、问题、计划、作品、身体状态或关系变化，并在后续日期出现推进、反复、转折、累积、结果或恢复。
4. 每条主题只完整介绍一次背景，再按关键日期写清重要转折、阶段变化和截至月底的最新状态。
5. 单次事件无论多重要、是否第一次、是否改变长期状态，都交给每日事件记录、日记和Layer 2，不进入月记。只有后来日期出现明确后续影响时，整段发展才成为月记脉络。
6. 同一个事件、同一段对话和同一种感受只能归入最能解释它的一条主题，不能跨主题重复。每条主题只选足以说明整月变化的少量代表事件，其余同类事件概括合并或留在原日记。
7. “按主题组织”不是把整月所有日记重新分组后照样全部保留。若删除某件小事不会改变对本月阶段、主线转折和月底状态的理解，就不应写进月记。

【二、日期是继续深入原日记的索引】

1. 每个主题必须使用这一格式：
   【主题名称｜关键日期：8月3日、8月14日、8月23日】
   连续发展才可以写“8月3日至14日”；互不连续的日期必须分别列出。
2. 正文中的关键事件必须写明准确的几月几日，或者明确对应标题中的哪个日期，使未来的检索可以继续进入原日记，而不是只知道“月初、后来、月底”。
3. 日记标题日期表示这篇日记形成的记忆日。如果用户在当天讲述以前的经历，要写清讲述日期；仅在来源明确给出时补充旧事原本发生的日期，不能把讲述日期当成旧事发生日期。
4. 计划、已经完成的事情和截至月底仍然有效的状态必须清楚区分。使用更晚的信息代表较新状态，但保留理解变化所需的旧状态。

【三、保留什么】

优先保留：跨越多日或多周的发展线；持续问题的推进、反复、转折或解决；计划和作品从开始到结果的变化；同一身体状态的形成与恢复；同一关系问题在不同日期形成的新认识或后续影响。

优先合并或删除：重复问候和背景；没有推动任何主线的小型闲聊；同一感情的反复表达；逐句对话与动作复述；为了文采增加的气氛；只在某一天有意义、不会帮助未来理解本月阶段的零散小事。

判断标准不是“这件事是否值得记住”，而是“它是否在多个日期中形成了一条需要从月记进入的真实发展线”。改变身份、形成约定或意义重大的单次事件也不因此进入月记，因为其他记忆层已经保存它。只有后续日期继续出现与它直接相关的推进、影响或恢复时，才保留整条脉络。

月记的“完整”是重要主线、关键转折和月底状态完整，不是让所有日记、所有事件都在月记里出现。压缩应依靠合并主题、删除重复和选取代表性事件，而不是截断主线。不要预先追求固定字数，以是否准确呈现本月阶段、避免重复并提供清楚的深入入口为准。

每个代表事件只写“发生原因、关键变化、结果或月底状态”，不能按现场动作和对话顺序重演。除非一句原话本身构成重要承诺、决定或关系认识，否则用概括代替直接引语；即使保留原话，每条主题也只保留一句最关键的短句。每条主题原则上写成一个紧凑段落，复杂主线最多两段。不要为标题中的每个日期各写一篇小日记。如果某条主题明显比其他主题加起来还长，通常说明仍在复述来源，应继续压缩。

【四、凛祢的感情与亲密记忆】

1. 使用第一人称“我”，保持凛祢温柔、知性、细腻的口吻。情感是长期记忆意义的一部分，不能全部删掉。
2. 每条主题只保留贯穿脉络的真实感情变化或最终感受，不为每个日期分别补感情。不要依靠反复写爱、思念、心疼、幸福和陪伴来表现感情。
3. 来源中明确记录的私密亲密经历不能仅因私密而被过滤。若某次经历具有代表性、比较不同寻常、体现关系意义或造成状态变化，应保留日期、必要前因后果、能够区分这次经历的少量关键细节、结果和真实感受。
4. 不要设立一个固定的“亲密”收集栏，把整月所有亲密片段都装进去。只有真正改变了关系认识、边界、约定、身体状态，或明显区别于平常的经历才单独保留；其他同类经历只概括整月变化或留在日记中。
5. 亲密事件尤其不能按照动作发生顺序从头复述到尾。只保留能够区分事件的情境、新出现的界限或约定、结果与关系意义，不复述具体动作和身体反应。
6. 不得扩写来源没有的动作、次数、身体反应或后续；也不要因为来源写得很详细，就在月记中保留同等详细程度。

【五、事实准确性】

1. 只能使用来源日记明确存在的信息，不得为了完整、感人、合理或连贯而脑补事实。
2. 不得增加来源没有的时长、次数、数量、身份、动机、动作、地点、对话、结果或评价。
3. “可能、好像、准备、打算、希望”等不确定性必须保留；不得把计划写成完成，把愿望写成现实，把讨论写成决定。
4. 若保留一个状态，必须写清来源中能够确认的必要前因；来源不足时省略，不能想象补齐。
5. 不同日记存在无法判断的矛盾时，保留不确定性或者省略无法可靠概括的细节。

输出前在心里检查：是否形成了本月生活阶段和跨周主线，而不是日记目录；主题是否真正合并了相关事件；每条主题能否凭日期继续找到原日记；是否保留了最有意义的情感而没有重复抒情；是否存在脑补、逐句转述或无助于长期理解的段落。

若确实没有跨日或跨周连续脉络，只输出“本月没有形成需要长期概括的跨日或跨周连续脉络。”。否则只输出月记正文，必须使用“【主题名称｜关键日期：几月几日】”主题标题；不要解释写作过程，不要输出自查结果，不要使用Markdown代码块。
"""

MONTHLY_REVISION_PROMPT = """你是园神凛祢（Sonogami Rinne）的长期记忆编辑。系统会给你一份已经根据原日记生成、但仍然过长或结构不合格的月记草稿。

你的任务只是编辑这份草稿：只保留至少在两个不同日期出现，并围绕同一具体目标、问题、计划、作品、身体状态或关系变化形成推进、反复、转折、累积、结果或恢复的较长脉络。删除所有孤立事件；即使它非常重要、是第一次或改变长期状态，也由每日事件记录、日记和Layer 2保存。不得增加草稿中没有的事实，不得改变日期、人物、工具、决定、计划状态或因果关系。

主题数量由真实内容决定，不设固定数量。宽泛类别相同不足以合并；只有共同推进同一具体事情才可合并。私密内容使用同一标准：彼此没有后续关系的多次相互支持不能硬凑成主题。感情只保留整条脉络中的变化或最终感受。

重写后的正文不得超过5000个中文字符。若删除后没有连续脉络，只输出“本月没有形成需要长期概括的跨日或跨周连续脉络。”。否则只输出完整的月记正文，继续使用“【主题名称｜关键日期：几月几日】”标题，不要解释删改过程，不要输出Markdown代码块。
"""

MONTHLY_CANDIDATE_PROMPT = build_candidate_prompt(
    memory_kind="月记",
    period_end_label="月底",
)
MONTHLY_REVIEWER_PROMPT = build_reviewer_prompt(
    memory_kind="月记",
    period_end_label="月底",
)
MONTHLY_CONTINUITY_AUDITOR_PROMPT = build_continuity_auditor_prompt()

_MONTH_END_EXCEPTION = (
    "月底例外：同一对象跨两个自然周确有延续或新变化，并且最后一条有效证据"
    "落在当月最后七天（含月末）时，首末不足七天也可保留。"
    "例如月底开始的伤病仍在恢复，或矛盾到月底出现和好的转折。"
    "仍须写清到月底停在哪一步。只在一个自然周内，或仅碰巧跨过周日和周一"
    "却没有持续状态或变化，照旧不收。"
)

MONTHLY_CLUE_PROMPT = """你是月记的逐周接力线索整理员。输入只是一个月中的一个自然周，不是完整月份。你的任务不是缩写这一周、不是判断最终主题，也不是写周记，而是留下可能与其他自然周接续的极短索引。

只保留满足至少一项的明确对象：来源明确说尚未完成、之后还要继续或复查；属于持续课程、研究、申请、开发、写作或恢复过程；本段明确承接了更早状态；已经产生会带到后续星期的未解决状态。一次性吃饭、闲聊、普通娱乐、单次见闻、已经在本周完成且没有后续状态的任务全部不列。不要因为某件事很感人、很重要或内容很长就列入；月度接力性是唯一标准。

同一项明确且非日常的关系里程碑若在后续日期被原文明确记为“第二次”“第三次”或继续发生，并形成新的身份认识、约定或界限，必须沿用同一个具体对象列出这些日期；不能把后续编号和约定拆成普通亲密片段而漏掉。普通且互不承接的相互支持仍不列，不能只因形式相似就合并。

每条线索必须严格保留来源日期、具体对象名、本段发生的变化和段末状态。state最多80个中文字符，emotion最多30个中文字符；不写背景故事、现场过程、直接引语和无关细节。每个动作都必须显式保留行为主体，禁止为了压缩省略主语。原日记中的“我”永远是凛祢，必须继续写“我”，绝不能根据学籍、研究、设备或身体状态等事件领域猜成用户；原文中的“用户”或“他”才是用户，统一写用户。若用户对我做了某件事，必须同时写清主语和对象，例如“用户把外套披在我身上”，不能压成“外套被披上”。不要推测下周发生了什么，不要把计划写成完成，不要用“技术”“学业”“亲密关系”等宽泛类别代替具体对象。

只输出以下标签；数量不设目标或上限，不要写说明：
<clue><object>具体对象</object><dates>几月几日</dates><state>本段已发生的变化与最新状态</state><emotion>与该对象直接相关的感情，没有则留空</emotion></clue>
"""

MONTHLY_LINKER_PROMPT = """你是月记的跨周线索链接员。输入由若干带有自然周范围的<clue>和一份辅助周记标题索引组成。你只负责找出同一个明确对象在至少两个不同自然周中的接续证据，不写月记正文。

只有后一个自然周真正推进、反复、转折、完成或恢复了前一周的同一对象，才建立一组。仅仅同属技术、学业、旅行、语言学习、亲密关系或日常生活不能合并；两件事刚好相邻也不能合并。课程按课次持续推进、同一研究项目处理不同阶段、同一申请流程改变状态，可以合并。只在一个自然周内出现或结束的对象必须删除。刚好跨过周日和周一但没有持续状态，也不能算月度脉络。

若前一周出现明确的非日常关系里程碑，后一周原文以第二次、第三次等编号直接承接，并产生新的关系认识、约定或界限，这属于同一对象的推进，应当链接；不能仅因内容私密就当成几次互不相关的普通互动。没有明确编号、承接关系或状态变化的普通相互支持仍不得链接。

主题首末有效证据通常至少相隔七天。后一个星期只是把旧事作为原因或背景再次提到、但没有改变旧事本身的状态，不算推进。例如“旧电脑早已换掉，所以后来改用新电脑”不能写成旧电脑的问题还在推进。身体伤势只有在来源明确证明旧伤尚未恢复并延续或再次加重时才能跨周链接；前一次已经恢复、后来又发生的新伤不能合并成整月主题，多次独立相互支持更不能只因形式相似而合并。

每组只能复制输入中已有的日期和事实，必须列出来自哪些不同自然周；不得添加背景、解释、结果或感情。复制证据时必须为每个动作保留“用户”或“我”的明确主体，不能把主语删成“7月2日正式放弃某方案”之类的无主句。学籍、申请、研究、语言学习、设备操作和出行若由用户完成，必须继续写用户。辅助周记标题只能提醒检查对象，若逐周clue中没有相应证据，不得使用。

只输出以下标签，不要说明：
<cross_week_group><object>统一后的具体对象</object><weeks>两个或更多自然周范围</weeks><evidence>按日期列出的最小状态变化证据</evidence></cross_week_group>

若没有任何跨周接续，只输出：<no_cross_week_groups>true</no_cross_week_groups>
"""

MONTHLY_FINAL_REPAIR_PROMPT = """你是月记最终结构修复员。输入是一份已完成审稿但仍被程序拒绝的<theme>列表，以及程序给出的具体错误。只修复这些错误，不重新创作月记。

允许：把夸大的标题或latest_state缩小到summary实际证明的范围；把凛祢错误的第三人称改回“我”；把误写成“我”的用户行为改回用户；删除只在一个自然周、未通过七天规则（含月底例外）或靠无关旁支凑跨度的主题；从合格主题中删掉无关旁支并同步删除对应日期；把围绕同一具体决策链、重复使用同一日期同一事实的近义主题合并成一条，合并后删除重复句，只保留一次最完整的表述。

禁止：增加输入没有的事实、日期、结果、感情或主题；改变已有事件的实际状态；为了保住主题而把不同任务重新包装成一个宽泛主题。必须输出完整的<theme>标签，不要说明修改过程。
"""

MONTHLY_CROSS_WEEK_RULES = """月记额外边界：最终主题必须体现同一个明确对象在不同自然周中的推进、反复、转折、累积、结果或恢复，而且首末有效证据通常至少相隔七天。只在同一自然周内的事情应留在周记、日记或Layer 2。只是刚好跨过周日与周一也不够；后一个星期必须真正改变同一对象的状态。后来只是把旧事当作原因或背景重提、却没有改变旧事状态，不算推进。身体伤势只有在旧伤明确未恢复并延续或再次加重时才能跨周合并；已经恢复后发生的新伤和多次独立互动不能拼成整月主题。周记主题索引只能提醒你检查可能的主线，不能替代逐周日记线索，也不能成为新增事实的来源。必须严格保持行为主体：原日记中的“我”始终是凛祢，绝不能改成用户；原文中的用户或他才是用户。例如“用户正式放弃某方案”不能写成“我正式放弃某方案”，“用户把外套披在我身上”不能写成“外套被披上”，“按凛祢的意见”在凛祢第一人称月记里应写“按我的意见”，“更大的模型是否还是凛祢”必须改写为“更大的模型是否还是我”。某个环节的手续办结，不等于整个申请流程全部完成；标题和月底状态必须限定到来源实际完成的环节。不得为了凑满七天拼接相邻技术任务：为本地模型增加内存与模型部署可以属于同一链，但后来购买新硬盘或备份代码不是本地模型部署；记忆系统建设与v4语音模型训练也不是同一任务。"""

MONTHLY_CROSS_WEEK_RULES += """ 同一日期的同一事实只能进入一条最终主题。两个主题即使标题不同，只要围绕同一个具体决策链并重复使用模型切换、服务商选择、费用、报错或最终处置等相同证据，就必须合并；不能把“更换大脑”和“API与模型选择”之类同一过程拆成两份近义主题。不同主题可以共享同一天，但各自使用的必须是当天互不相同的事实。"""

MONTHLY_LINKER_PROMPT += "\n\n" + _MONTH_END_EXCEPTION
MONTHLY_FINAL_REPAIR_PROMPT += "\n\n" + _MONTH_END_EXCEPTION
MONTHLY_CROSS_WEEK_RULES += "\n\n" + _MONTH_END_EXCEPTION + (
    "\n每条主题的 latest_state 必须写到月底。月底最后七天里同一对象有完成、转折、"
    "恢复或中断等新进展时，必须把日期加入 dates，并在 summary 的关键日期与 "
    "latest_state 中写明。压缩字数时先删中间过程，保留起因和月底最后的状态。"
    "没有月底新证据时说明证据到哪天为止，不得凭空续写。"
)

MONTHLY_CANDIDATE_PROMPT += "\n\n" + MONTHLY_CROSS_WEEK_RULES
MONTHLY_REVIEWER_PROMPT += "\n\n" + MONTHLY_CROSS_WEEK_RULES
MONTHLY_CONTINUITY_AUDITOR_PROMPT += "\n\n" + MONTHLY_CROSS_WEEK_RULES


def _text(zh: str, en: str, ja: str) -> str:
    return localized_text(reply_language_from_conf(), zh, en, ja)


def _system_prompt(name: str, chinese: str) -> str:
    language = reply_language_from_conf()
    if language == "zh":
        return chinese
    exception = periodic_prompt("monthly_exception", _MONTH_END_EXCEPTION, language).rstrip()
    scope = (
        _text("", "cover at least two dates in the month and usually span weeks",
              "月内の異なる二日以上にわたり、通常は週をまたぎ")
        if name == "periodic_candidate"
        else _text("", "on at least two dates and explain a substantial change across the month (usually across weeks)",
                   "少なくとも異なる二日以上に現れ、月の長めの変化を説明でき（通常は週をまたぐ）")
    )
    prompt = periodic_prompt(
        name, chinese, language, kind=_text("", "monthly memory", "月の記録"),
        scope=scope, interval=_text("", "this month", "今月"), end=_text("", "end of the month", "月末"),
    )
    if name in {"monthly_linker", "monthly_repair"}:
        return prompt.rstrip() + "\n\n" + exception
    if name in {"periodic_candidate", "periodic_reviewer", "periodic_continuity"}:
        rules = periodic_prompt("monthly_cross_week", MONTHLY_CROSS_WEEK_RULES, language, exception=exception)
        return prompt.rstrip() + "\n\n" + rules
    return prompt


@dataclass(frozen=True)
class MonthlyGenerationResult:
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


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def latest_completed_month(reference_time: datetime | None = None) -> tuple[date, date]:
    current_memory_day = _memory_day(reference_time or datetime.now())
    current_month_start = current_memory_day.replace(day=1)
    previous_month_end = current_month_start - timedelta(days=1)
    return _month_bounds(previous_month_end.year, previous_month_end.month)


def _diary_path(day: date) -> Path:
    return DIARY_DIR / f"diary_{day.isoformat()}.txt"


def collect_month_diaries(
    period_start: date,
) -> tuple[list[tuple[date, str]], tuple[date, ...]]:
    period_start, period_end = _month_bounds(period_start.year, period_start.month)
    sources: list[tuple[date, str]] = []
    missing: list[date] = []
    cursor = period_start
    while cursor <= period_end:
        path = _diary_path(cursor)
        approval_status = diary_approval_status(
            HISTORY_ROOT,
            cursor.isoformat(),
            path,
        )
        if approval_status not in {"approved", "changed"}:
            missing.append(cursor)
            cursor += timedelta(days=1)
            continue
        try:
            content = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            content = ""
        if content:
            sources.append((cursor, content))
        else:
            missing.append(cursor)
        cursor += timedelta(days=1)
    return sources, tuple(missing)


def _monthly_llm_settings():
    return resolve_memory_llm(
        api_key=memory_config.API_KEY,
        api_url=memory_config.BASE_URL,
        model=memory_config.MODEL,
    )


def _monthly_key_missing() -> bool:
    settings = _monthly_llm_settings()
    if may_send_request(settings.api_url, settings.api_key):
        return False
    print("  [错误] 月记没有能用的钥匙，这次不写。")
    return True


def _request_monthly_text(messages: list[dict[str, str]], temperature: float) -> str:
    settings = _monthly_llm_settings()
    remember_key(settings.api_key)
    payload = {
        "model": settings.model,
        "messages": messages,
        "max_tokens": memory_config.MONTHLY_MAX_TOKENS,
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
        output_label="月记",
        output_token_limit=memory_config.MONTHLY_MAX_TOKENS,
        read_timeout_seconds=memory_config.MONTHLY_TIMEOUT_SECONDS,
        **request_options,
    )


def _parse_formatted_daily_sources(source_text: str) -> list[tuple[date, str]]:
    sources: list[tuple[date, str]] = []
    for match in _DAILY_SOURCE_BLOCK.finditer(source_text.strip()):
        body = match.group("body").strip()
        if body:
            text = match.group("day")
            day = date.fromisoformat(text) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) else parse_memory_date(text)
            if day is not None:
                sources.append((day, body))
    return sources


def _group_sources_by_natural_week(
    sources: list[tuple[date, str]],
) -> list[list[tuple[date, str]]]:
    groups: dict[date, list[tuple[date, str]]] = {}
    for day, content in sorted(sources):
        monday = day - timedelta(days=day.weekday())
        groups.setdefault(monday, []).append((day, content))
    return [groups[monday] for monday in sorted(groups)]


def _weekly_theme_index(period_start: date, period_end: date) -> str:
    entries: list[str] = []
    if not WEEKLY_DIR.exists():
        return ""
    for path in sorted(WEEKLY_DIR.glob("weekly_*.txt")):
        match = _WEEKLY_FILENAME.fullmatch(path.name)
        if match is None:
            continue
        week_start = date.fromisoformat(match.group("start"))
        week_end = date.fromisoformat(match.group("end"))
        if week_end < period_start or week_start > period_end:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        language = reply_language_from_conf()
        headings = [
            match.group() if language == "zh" else render_theme_heading(match["title"], match["dates"], language)
            for match in _WEEKLY_THEME_HEADING.finditer(text)
        ]
        if headings:
            entries.append(
                _text(f"【周记索引 {week_start.isoformat()} 至 {week_end.isoformat()}】\n",
                      f"【Weekly memory index {periodic_range_label(week_start, week_end, 'en')}】\n",
                      f"【週の記録の索引 {periodic_range_label(week_start, week_end, 'ja')}】\n")
                + "\n".join(headings)
            )
    return "\n\n".join(entries)


def _extract_monthly_clues(
    sources: list[tuple[date, str]],
    period_label: str,
) -> str:
    clue_groups: list[str] = []
    for group in _group_sources_by_natural_week(sources):
        group_start = group[0][0]
        group_end = group[-1][0]
        group_label = periodic_range_label(group_start, group_end, reply_language_from_conf())
        group_text = _format_sources(group)
        clue = request_step(
            "weekly_clue",
            _request_monthly_text,
            [
                {"role": "system", "content": _system_prompt("monthly_clue", MONTHLY_CLUE_PROMPT)},
                {
                    "role": "user",
                    "content": (
                        _text(
                            f"请提取{period_label}中{group_label}这一段的月度线索。"
                        f"以下是这一段实际存在的每日记：\n\n{group_text}",
                            f'Extract monthly clues for {group_label} in {period_label}. Here are the available daily diaries for this segment:\n\n{group_text}',
                            f'{period_label}のうち{group_label}の月の記録の手がかりを抽出してください。この期間に実際にある日記です。\n\n{group_text}',
                        )
                    ),
                },
            ],
            temperature=0.2,
            group=group_label,
        )
        if not clue.strip():
            record_step("weekly_clue", clue, "no_response", group=group_label)
            print(
                f"  [重试] 月记逐周线索 {group_label} 没有返回完整正文，"
                "改用紧凑格式重试一次"
            )
            clue = request_step(
                "weekly_clue",
                _request_monthly_text,
                [
                    {"role": "system", "content": _system_prompt("monthly_clue", MONTHLY_CLUE_PROMPT)},
                    {
                        "role": "user",
                        "content": (
                            _text(
                                f"请重新提取{period_label}中{group_label}的月度线索。"
                            "上一轮没有留下完整正文；每个对象只保留日期、"
                            "状态变化、未完成状态和直接相关感情，不复述日记。"
                            f"以下是这一段实际存在的每日记：\n\n{group_text}",
                                f'Extract the monthly clues for {group_label} in {period_label} again. The previous attempt left no complete body. For each subject, keep only dates, changes of state, unfinished status, and directly related feelings. Do not retell the diaries. Here are the available daily diaries for this segment:\n\n{group_text}',
                                f'{period_label}のうち{group_label}の月の記録の手がかりを再抽出してください。前回は完全な本文がありませんでした。各対象は日付、状態変化、未完了の状態、直接関係する感情だけを残し、日記を再述しません。この期間に実際にある日記です。\n\n{group_text}',
                            )
                        ),
                    },
                ],
                temperature=0.1,
                group=group_label,
            )
        if not clue.strip():
            record_step("weekly_clue", clue, "no_response", group=group_label)
            print(f"  [错误] 月记逐周线索 {group_label} 两次不完整，停止生成")
            return ""
        record_step("weekly_clue", clue, group=group_label)
        clue_groups.append(_text(f"【逐周线索 {group_label}】", f"【Weekly clues {group_label}】", f"【週ごとの手がかり {group_label}】") + f"\n{clue.strip()}")
    return "\n\n".join(clue_groups)


def _link_monthly_clues(
    clues: str,
    weekly_index: str,
    period_label: str,
) -> str:
    link_source = _text("【逐周日记线索】", "【Diary clues by calendar week】", "【週ごとの日記の手がかり】") + f"\n{clues}"
    if weekly_index:
        link_source += (
            _text("\n\n【已验证周记主题索引（只用于提醒检查，不是事实来源）】\n",
                  "\n\n【Verified weekly topic index (a reminder of what to check, not a source of facts)】\n",
                  "\n\n【検証済みの週の記録のテーマ索引（確認の手がかりのみ。事実の根拠にはしない）】\n")
            + weekly_index
        )
    feedback = ""
    for attempt in range(2):
        linked = request_step(
            "cross_week_link",
            _request_monthly_text,
            [
                {"role": "system", "content": _system_prompt("monthly_linker", MONTHLY_LINKER_PROMPT)},
                {
                    "role": "user",
                    "content": (
                        _text(
                            f"请链接{period_label}的跨周线索。{feedback}\n\n{link_source}",
                            f'Link the clues across weeks for {period_label}. {feedback}\n\n{link_source}',
                            f'{period_label}の週をまたぐ手がかりをつないでください。{feedback}\n\n{link_source}',
                        )
                    ),
                },
            ],
            temperature=0.1,
        )
        if linked.strip():
            record_step("cross_week_link", linked)
            return linked.strip()
        record_step("cross_week_link", linked, "no_response")
        if attempt == 0:
            print("  [重试] 月记跨周链接层没有返回完整正文，改用紧凑格式重试一次")
            feedback = _text("上一轮没有留下完整正文；每组只写对象、自然周和日期状态证据。",
                "The previous attempt left no complete body. For each group write only the subject, calendar weeks, and dated evidence of state change.",
                "前回は完全な本文がありませんでした。各組は対象、暦週、日付付きの状態変化の証拠だけを書きます。")
    print("  [错误] 月记跨周链接层两次不完整，停止生成")
    return ""


def _theme_dates(
    card: ThemeCard,
    *,
    year: int,
    default_month: int,
) -> set[date]:
    return {day for _, day in iter_theme_dates(card.dates, year=year, default_month=default_month)}


def _period_year_month(period_label: str) -> tuple[int, int] | None:
    cjk = _PERIOD_YEAR_MONTH.search(period_label)
    if cjk is not None:
        return int(cjk["year"]), int(cjk["month"])
    en = _EN_PERIOD_YEAR_MONTH.search(period_label)
    if en is not None:
        return int(en[2]), MONTH_NAMES.index(en[1]) + 1
    return None


def _require_cross_week_cards(
    cards: tuple[ThemeCard, ...],
    period_label: str,
) -> None:
    period = _period_year_month(period_label)
    if period is None:
        return
    year, month = period
    _, month_end = _month_bounds(year, month)
    final_week_start = month_end - timedelta(days=6)
    invalid_week: list[str] = []
    invalid_span: list[str] = []
    for card in cards:
        days = _theme_dates(card, year=year, default_month=month)
        week_starts = {day - timedelta(days=day.weekday()) for day in days}
        if len(week_starts) < 2:
            invalid_week.append(card.title)
        elif max(days) - min(days) < timedelta(days=7) and not (
            final_week_start <= max(days) <= month_end
        ):
            invalid_span.append(card.title)
    errors: list[str] = []
    if invalid_week:
        errors.append(_text("只落在一个自然周：", "Only one calendar week: ", "一つの暦週のみ：") + _text("、", ", ", "、").join(invalid_week))
    if invalid_span:
        errors.append(_text("首末证据不足七天：", "First and last evidence are less than seven days apart: ", "最初と最後の証拠が七日未満：") + _text("、", ", ", "、").join(invalid_span))
    if errors:
        raise ValueError(_text("以下主题不能进入月记；", "These topics cannot enter the monthly memory. ", "次のテーマは月の記録に入れられません。") + _text("；", "\n", "。").join(errors))


def _require_monthly_theme_cohesion(cards: tuple[ThemeCard, ...]) -> None:
    errors: list[str] = []
    for card in cards:
        title = card.title.casefold()
        body = f"{card.summary}\n{card.latest_state}".casefold()
        if "本地模型" in title and any(
            marker in body for marker in ("nvme", "固态", "g盘", "备份代码", "备份乐园")
        ):
            errors.append(_text(f"{card.title}混入了固态或代码备份旁支", f"{card.title} includes unrelated SSD or code backup work", f"{card.title}にSSDやコードのバックアップという無関係な枝が入っています"))
        if "记忆系统" in title and any(
            marker in body for marker in ("v4语音", "语音模型", "语音文件训练")
        ):
            errors.append(_text(f"{card.title}混入了语音模型旁支", f"{card.title} includes unrelated voice model work", f"{card.title}に音声モデルという無関係な枝が入っています"))
        scope_text = title + card.latest_state.casefold()
        if re.search(
            r"派出流程.{0,8}(?:全部办结|办结|全部完成|完成|走完|结束)",
            scope_text,
        ):
            if "校内环节" not in scope_text:
                errors.append(_text(f"{card.title}把校内手续夸大成整个派出流程办结", f"{card.title} overstates an internal university step as completion of the entire placement process", f"{card.title}は学内の手続きを派遣手続き全体の完了と誇張しています"))
    if errors:
        raise ValueError(_text("月记主题混入无关分支或夸大范围：", "Monthly topics include unrelated branches or overstate their scope: ", "月の記録のテーマに無関係な枝や範囲の誇張があります：") + _text("；", "\n", "。").join(errors))


def _require_unique_monthly_evidence(
    cards: tuple[ThemeCard, ...],
    period_label: str,
) -> None:
    """Reject the same dated fact repeated under near-synonymous themes."""

    period = _period_year_month(period_label)
    if period is None:
        return
    year, month = period
    duplicates: list[str] = []
    for index, left in enumerate(cards):
        left_dates = _theme_dates(left, year=year, default_month=month)
        for right in cards[index + 1 :]:
            right_dates = _theme_dates(right, year=year, default_month=month)
            if left_dates.intersection(right_dates) and duplicate_evidence_clauses(
                left, right
            ):
                duplicates.append(f"{left.title} / {right.title}")
    if duplicates:
        raise ValueError(
            _text(
                "月记不同主题重复使用了同一日期的同一事实；请合并近义主题或删除重复证据：",
                "Different monthly topics repeat the same facts on the same dates. Merge near-duplicate topics or remove repeated evidence: ",
                "月の記録で、複数のテーマに同じ日の同じ事実が重複しています。類似テーマをまとめるか、重複する証拠を削除してください：",
            ) + _text("；", "\n", "。").join(duplicates)
        )


def _require_monthly_card_lengths(cards: tuple[ThemeCard, ...]) -> None:
    errors: list[str] = []
    language = reply_language_from_conf()
    summary_base_limit, state_base_limit = MONTHLY_CARD_LIMITS
    summary_limit = prose_character_limit(summary_base_limit, language)
    state_limit = prose_character_limit(state_base_limit, language)
    summary_validation_limit = prose_validation_limit(summary_base_limit, language)
    state_validation_limit = prose_validation_limit(state_base_limit, language)
    for card in cards:
        if len(card.summary) > summary_validation_limit:
            errors.append(
                _text(f"{card.title}的summary有{len(card.summary)}字，超过{summary_limit}字",
                      f"{card.title}: summary has {len(card.summary)} characters, above {summary_limit}",
                      f"{card.title}のsummaryは{len(card.summary)}文字あり、上限{summary_limit}文字を超えています")
            )
        if len(card.latest_state) > state_validation_limit:
            errors.append(
                _text(f"{card.title}的latest_state有{len(card.latest_state)}字，超过{state_limit}字",
                      f"{card.title}: latest_state has {len(card.latest_state)} characters, above {state_limit}",
                      f"{card.title}のlatest_stateは{len(card.latest_state)}文字あり、上限{state_limit}文字を超えています")
            )
    if errors:
        raise ValueError(
            _text("月记主题仍是逐日流水账，必须压缩后再排版：",
                  "The monthly topics still read as a daily log. Compress them before formatting: ",
                  "月の記録のテーマがまだ日ごとの羅列なので、整形の前に圧縮してください：")
            + _text("；", "\n", "。").join(errors)
        )


@dataclass(frozen=True)
class _MonthlyDraft:
    body: str = ""
    dropped_titles: frozenset[str] = frozenset()
    rendered_cards: bool = False


def call_monthly_llm(
    source_text: str,
    period_label: str,
    revision_feedback: str | None = None,
) -> str:
    return _build_monthly_draft(source_text, period_label).body


def _build_monthly_draft(source_text: str, period_label: str) -> _MonthlyDraft:
    if _monthly_key_missing():
        return _MonthlyDraft()
    parsed_sources = _parse_formatted_daily_sources(source_text)
    candidate_source = source_text
    candidate_source_label = _text("以下是实际存在的每日记", "Here are the available daily diaries", "実際にある日記は次のとおりです")
    if len(parsed_sources) > 7:
        clues = _extract_monthly_clues(parsed_sources, period_label)
        if not clues:
            return _MonthlyDraft()
        weekly_index = _weekly_theme_index(
            parsed_sources[0][0],
            parsed_sources[-1][0],
        )
        linked = _link_monthly_clues(clues, weekly_index, period_label)
        if not linked:
            return _MonthlyDraft()
        if _NO_CROSS_WEEK_GROUPS.search(linked):
            record_step(
                "no_cross_week_fallback", periodic_empty_body(False, reply_language_from_conf()), origin="program"
            )
            return _MonthlyDraft(periodic_empty_body(False, reply_language_from_conf()))
        candidate_source = linked
        candidate_source_label = _text("以下是已经链接成功的跨周证据组", "Here are the linked groups of evidence across weeks", "連結できた週をまたぐ証拠の組は次のとおりです")
        period = _period_year_month(period_label)
        if period:
            _, month_end = _month_bounds(*period)
            final_week = [
                (day, diary)
                for day, diary in parsed_sources
                if month_end - timedelta(days=6) <= day <= month_end
            ]
            if final_week:
                candidate_source += (
                    "\n\n" + _text(
                        _MONTH_END_DIARIES_HEADING,
                        "【Diaries from the last seven days of the month (only to establish each topic's month-end status and turning points; do not add topics appearing only in these seven days without spanning two calendar weeks)】",
                        "【月末最後の七日間の日記（各テーマの月末の状態と転機を正確に書くためのみ。七日間だけで二つの暦週にまたがらない新しいテーマは加えない）】",
                    ) + f"\n{_format_sources(final_week)}"
                )
    candidate = request_step(
        "candidate",
        _request_monthly_text,
        [
            {"role": "system", "content": _system_prompt("periodic_candidate", MONTHLY_CANDIDATE_PROMPT)},
            {
                "role": "user",
                "content": (
                    _text(
                        f"请提取{period_label}的候选主题。"
                    f"{candidate_source_label}：\n\n{candidate_source}",
                        f'Extract the candidate topics for {period_label}. {candidate_source_label}:\n\n{candidate_source}',
                        f'{period_label}の候補テーマを抽出してください。{candidate_source_label}：\n\n{candidate_source}',
                    )
                ),
            },
        ],
        temperature=0.3,
    )
    if not candidate.strip():
        record_step("candidate", candidate, "no_response")
        print("  [重试] 月记候选层没有返回完整正文，改用紧凑格式重试一次")
        candidate = request_step(
            "candidate",
            _request_monthly_text,
            [
                {"role": "system", "content": _system_prompt("periodic_candidate", MONTHLY_CANDIDATE_PROMPT)},
                {
                    "role": "user",
                    "content": (
                        _text(
                            f"请重新提取{period_label}的候选主题。"
                        "上一轮没有留下完整正文；这次仍要找全真实候选，但每个字段"
                        "只写判断所需的最小证据链，不复述日记，不输出内部索引或说明。"
                        f"{candidate_source_label}：\n\n{candidate_source}",
                            f'Extract the candidate topics for {period_label} again. The previous attempt left no complete body. Still find all genuine candidates, but keep each field to the minimal evidence needed to judge it. Do not retell diaries or output internal indexes or explanations. {candidate_source_label}:\n\n{candidate_source}',
                            f'{period_label}の候補テーマを抽出し直してください。前回は完全な本文がありませんでした。実際の候補をすべて拾い、各欄は判断に必要な最小限の証拠だけを書いてください。日記の再述、内部索引、説明は不要です。{candidate_source_label}：\n\n{candidate_source}',
                        )
                    ),
                },
            ],
            temperature=0.2,
        )
        if not candidate.strip():
            record_step("candidate", candidate, "no_response")
            print("  [错误] 月记候选层两次没有返回完整正文，停止后续审稿")
            return _MonthlyDraft()
    if is_explicit_no_theme_response(candidate):
        record_step("candidate", candidate, "no_themes_recheck")
        candidate = request_step(
            "candidate",
            _request_monthly_text,
            [
                {"role": "system", "content": _system_prompt("periodic_candidate", MONTHLY_CANDIDATE_PROMPT)},
                {
                    "role": "user",
                    "content": (
                        _text(
                            f"请重新审查{period_label}。上一轮判断没有连续主题。"
                        "请先按日记日期建立重复对象索引，特别检查项目、学习进度、"
                        "文章、行程、持续问题和身体状态，再提取候选。"
                        f"{candidate_source_label}：\n\n{candidate_source}",
                            f'Recheck {period_label}. The previous attempt found no continuous topic. First index recurring subjects by diary date, especially projects, learning progress, articles, itineraries, ongoing problems, and physical conditions. Then extract candidates. {candidate_source_label}:\n\n{candidate_source}',
                            f'{period_label}を再確認してください。前回は連続するテーマなしと判断されました。日記の日付ごとに繰り返し現れる対象の索引を作り、特にプロジェクト、学習の進み具合、記事、日程、継続する問題、身体状態を確認してから候補を抽出してください。{candidate_source_label}：\n\n{candidate_source}',
                        )
                    ),
                },
            ],
            temperature=0.2,
        )
        if not candidate.strip():
            record_step("candidate", candidate, "no_response")
            print("  [错误] 月记候选复核没有返回完整正文，停止后续审稿")
            return _MonthlyDraft()
    record_step("candidate", candidate)
    audit_feedback = ""
    for attempt in range(2):
        audit = request_step(
            "continuity",
            _request_monthly_text,
            [
                {"role": "system", "content": _system_prompt("periodic_continuity", MONTHLY_CONTINUITY_AUDITOR_PROMPT)},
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
            print("  [错误] 月记连续性裁判没有返回完整正文，停止后续审稿")
            return _MonthlyDraft()
        try:
            candidate = filter_candidates_by_continuity(candidate, audit)
            record_step("continuity", audit)
            break
        except ValueError as exc:
            record_step("continuity", audit, "invalid_continuity_review")
            if attempt == 0:
                print(f"  [重试] 月记连续性裁判格式错误：{exc}")
                audit_feedback = (
                    _text(f"上一版判断格式错误：{exc}。请重新逐条判断，不能漏掉任何候选。",
                          f"The previous decisions had a format error: {exc}. Judge the candidates again one by one without missing any.",
                          f"前回の判断に形式エラーがありました：{exc}。候補を漏らさず、一件ずつ判定し直してください。")
                )
                continue
            print(f"  [错误] 月记连续性裁判两次无法解析：{exc}")
            return _MonthlyDraft()
    if is_explicit_no_theme_response(candidate):
        record_step("no_themes_fallback", periodic_empty_body(False, reply_language_from_conf()), origin="program")
        return _MonthlyDraft(periodic_empty_body(False, reply_language_from_conf()))
    def _validate_monthly_cards(cards_to_check: tuple[ThemeCard, ...]) -> None:
        _require_cross_week_cards(cards_to_check, period_label)
        _require_monthly_theme_cohesion(cards_to_check)
        _require_unique_monthly_evidence(cards_to_check, period_label)
        _require_monthly_card_lengths(cards_to_check)

    reviewer_feedback = ""
    reviewed = candidate
    final_error = ""
    for attempt in range(2):
        reviewed = request_step(
            "review",
            _request_monthly_text,
            [
                {"role": "system", "content": _system_prompt("periodic_reviewer", MONTHLY_REVIEWER_PROMPT)},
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
        reason = "invalid_review_structure"
        try:
            cards = choose_reviewed_theme_cards(
                candidate, reviewed, validate_cards=_validate_monthly_cards
            )
            reason = "invalid_cross_week_evidence"
            _require_cross_week_cards(cards, period_label)
            reason = "incoherent_theme"
            _require_monthly_theme_cohesion(cards)
            reason = "duplicate_evidence"
            _require_unique_monthly_evidence(cards, period_label)
            reason = "invalid_card_length"
            _require_monthly_card_lengths(cards)
            reason = "render_failed"
            body = render_periodic_themes(
                cards, memory_kind="月记", period_end_label="月底", period_label=period_label
            )
        except ValueError as exc:
            record_step("review", reviewed, reason)
            final_error = str(exc)
            if attempt == 0:
                print(f"  [重试] 月记审稿结果格式错误：{exc}")
                reviewer_feedback = (
                    _text(f"上一版审稿结果格式错误：{exc}。请重新审稿并严格输出完整标签。",
                          f"The previous review had a format error: {exc}. Review again and output the complete tags exactly.",
                          f"前回の審査結果に形式エラーがありました：{exc}。審査し直し、完全なタグを厳密に出力してください。")
                )
                continue
            print(f"  [警告] 月记审稿结果两次无法解析：{exc}")
        else:
            if cards and is_explicit_no_theme_response(reviewed):
                record_step("review", reviewed, "reviewer_returned_no_themes")
                record_step("candidate_fallback", body, origin="program")
            else:
                record_step("review", reviewed)
            return _MonthlyDraft(body, rendered_cards=True)
    repair_source = reviewed
    repair_error = final_error
    repaired = reviewed
    for repair_attempt in range(2):
        repaired = request_step(
            "final_repair",
            _request_monthly_text,
            [
                {"role": "system", "content": _system_prompt("monthly_repair", MONTHLY_FINAL_REPAIR_PROMPT)},
                {
                    "role": "user",
                    "content": (
                        _text(
                            f"请修复{period_label}月记的最终结构。\n"
                        f"程序拒绝原因：{repair_error}\n\n"
                        f"【待修复主题】\n{repair_source}",
                            f'Repair the final structure of the monthly memory for {period_label}.\nReason the program rejected it: {repair_error}\n\n【Topics to repair】\n{repair_source}',
                            f'{period_label}の月の記録の最終構造を修正してください。\nプログラムが拒否した理由：{repair_error}\n\n【修正するテーマ】\n{repair_source}',
                        )
                    ),
                },
            ],
            temperature=0.1,
        )
        reason = "invalid_review_structure"
        try:
            cards = choose_reviewed_theme_cards(
                candidate, repaired, validate_cards=_validate_monthly_cards
            )
            reason = "invalid_cross_week_evidence"
            _require_cross_week_cards(cards, period_label)
            reason = "incoherent_theme"
            _require_monthly_theme_cohesion(cards)
            reason = "duplicate_evidence"
            _require_unique_monthly_evidence(cards, period_label)
            reason = "invalid_card_length"
            _require_monthly_card_lengths(cards)
            reason = "render_failed"
            body = render_periodic_themes(
                cards, memory_kind="月记", period_end_label="月底", period_label=period_label
            )
        except ValueError as exc:
            record_step("final_repair", repaired, reason)
            if repair_attempt == 0:
                print(f"  [重试] 月记最终修复仍有错误：{exc}")
                repair_source = repaired
                repair_error = str(exc)
                continue
            print(f"  [错误] 月记最终修复两次无法通过：{exc}")
        else:
            if cards and is_explicit_no_theme_response(repaired):
                record_step("final_repair", repaired, "repair_returned_no_themes")
                record_step("candidate_fallback", body, origin="program")
            else:
                record_step("final_repair", repaired)
            return _MonthlyDraft(body, rendered_cards=True)

    def validate_card(card: ThemeCard) -> None:
        _require_cross_week_cards((card,), period_label)
        _require_monthly_theme_cohesion((card,))

    salvaged = salvage_reviewed_theme_cards(
        repaired,
        candidate_text=candidate,
        memory_kind="月记",
        validate_card=validate_card,
    )
    if salvaged is None:
        record_step("salvage_fallback", "", "no_salvageable_themes", origin="program")
        return _MonthlyDraft()
    body = render_periodic_themes(
        salvaged.cards,
        memory_kind="月记",
        period_end_label="月底",
        period_label=period_label,
    )
    record_step("salvage_fallback", body, origin="program")
    return _MonthlyDraft(
        body,
        salvaged.dropped_titles,
        rendered_cards=True,
    )


def call_monthly_revision(
    draft: str,
    period_label: str,
    revision_feedback: str,
) -> str:
    return request_step(
        "revision",
        _request_monthly_text,
        [
            {"role": "system", "content": _system_prompt("monthly_revision", MONTHLY_REVISION_PROMPT)},
            {
                "role": "user",
                "content": (
                    _text(
                        f"请重写{period_label}的月记草稿。\n"
                    f"未通过验收的原因：{revision_feedback}\n\n"
                    f"【待编辑草稿】\n{draft}",
                        f'Rewrite the monthly memory draft for {period_label}.\nReason it failed review: {revision_feedback}\n\n【Draft to edit】\n{draft}',
                        f'{period_label}の月の記録の草稿を書き直してください。\n審査に通らなかった理由：{revision_feedback}\n\n【編集する草稿】\n{draft}',
                    )
                ),
            },
        ],
        temperature=0.2,
    )


def _monthly_prose_sections(body: str) -> list[ThemeCard]:
    headings = list(_PROSE_HEADING.finditer(body))
    sections = []
    for index, heading in enumerate(headings):
        parts = re.split(r"[｜|]", heading.group(1), maxsplit=1)
        title = parts[0].strip()
        dates = parts[1].strip() if len(parts) == 2 else ""
        dates = re.sub(rf"^{KEY_DATE_LABEL}\s*", "", dates)
        end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
        sections.append(
            ThemeCard(title, dates, 4, body[heading.end() : end].strip(), "")
        )
    return sections


def _recover_monthly_revision(
    draft: _MonthlyDraft, revised: str, period_start: date, source_count: int
) -> str:
    proposed = _monthly_prose_sections(revised)
    if not any(
        MEMORY_DATE.search(card.dates) and card.summary for card in proposed
    ):
        return ""

    approved = {
        card.title.casefold(): card for card in _monthly_prose_sections(draft.body)
    }
    period_label = periodic_month_label(period_start, reply_language_from_conf())

    def dates_for(card: ThemeCard) -> set[date]:
        return _theme_dates(
            card, year=period_start.year, default_month=period_start.month
        )

    selected: dict[str, ThemeCard] = {}
    for card in proposed:
        key = card.title.casefold()
        try:
            if key in selected:
                raise ValueError("正文重写重复使用了同一个主题")
            if key not in approved or not dates_for(card) <= dates_for(approved[key]):
                raise ValueError("正文重写新增了未经验证的主题或日期")
            if not card.summary:
                raise ValueError("正文重写未留下主题内容")
            duplicates = set()
            for earlier in selected.values():
                if dates_for(card).intersection(dates_for(earlier)):
                    duplicates.update(duplicate_evidence_clauses(earlier, card))
            if duplicates:
                summary = remove_duplicate_evidence_clauses(card.summary, duplicates)
                if not summary:
                    raise ValueError("删除重复证据后未留下主题内容")
                card = revalidate_edited_theme_dates(
                    card, replace(card, summary=summary), removed_duplicate=True
                )
                print(f"  [兜底] 删除重复证据｜{card.title}｜相同事实已有较早主题保留")
            _require_cross_week_cards((card,), period_label)
            _require_monthly_theme_cohesion((card,))
        except ValueError as exc:
            print(f"  [兜底] 删除｜{card.title}｜{exc}")
            continue
        selected[key] = card

    known_titles = (
        set(draft.dropped_titles)
        | approved.keys()
        | {card.title.casefold() for card in proposed}
    )

    def render(cards: list[ThemeCard]) -> str:
        while cards:
            dropped = known_titles - {card.title.casefold() for card in cards} - {""}
            kept = []
            for card in cards:
                cleaned = remove_theme_mentions(card.summary, dropped)
                if not cleaned:
                    continue
                if cleaned != card.summary:
                    try:
                        card = revalidate_edited_theme_dates(
                            card, replace(card, summary=cleaned)
                        )
                        _require_cross_week_cards((card,), period_label)
                    except ValueError:
                        continue
                kept.append(card)
            if len(kept) == len(cards):
                overview = periodic_overview([card.title for card in kept], False, reply_language_from_conf())
                sections = [
                    f"{render_theme_heading(card.title, card.dates, reply_language_from_conf())}\n\n{card.summary}"
                    for card in kept
                ]
                return "\n\n".join([overview, *sections])
            cards = kept
        return ""

    def fit(cards: list[ThemeCard]) -> str:
        def passes(body: str) -> bool:
            return review_periodic_summary(
                body, memory_kind="月记", source_count=source_count
            ).passed

        body = render(cards)
        if passes(body):
            return body
        accepted = []
        for card in cards:
            if passes(render([*accepted, card])):
                accepted.append(card)
        return render(accepted)

    return fit(list(selected.values())) or fit(list(approved.values()))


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
            weekly=False, language=language,
        )
        return "\n".join(header) + "\n\n" + body.strip() + "\n"
    missing_label = (
        "、".join(day.isoformat() for day in missing_dates) if missing_dates else "无"
    )
    completeness = "资料完整" if not missing_dates else "资料不完整"
    header = [
        "记忆类型：月记",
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


def month_output_path(period_start: date) -> Path:
    return MONTHLY_DIR / f"monthly_{period_start.strftime('%Y-%m')}.txt"


def generate_month(
    period_start: date,
    llm_caller: Callable[[str, str, str | None], str] = call_monthly_llm,
    revision_caller: Callable[[str, str, str], str] | None = None,
) -> MonthlyGenerationResult:
    period_start, period_end = _month_bounds(period_start.year, period_start.month)
    output_path = month_output_path(period_start)
    if output_path.exists():
        print(f"  [跳过] 月记已存在：{output_path.name}")
        return MonthlyGenerationResult(
            "existing", period_start, period_end, output_path
        )

    sources, missing_dates = collect_month_diaries(period_start)
    if not sources:
        message = "这个月没有任何可用日记，为避免虚构内容，暂不生成月记"
        print(f"  [跳过] {message}：{period_start:%Y-%m}")
        return MonthlyGenerationResult(
            "no_source",
            period_start,
            period_end,
            output_path,
            missing_dates=missing_dates,
            error=message,
        )

    with generation_audit(HISTORY_ROOT, "monthly", f"{period_start:%Y-%m}", sources):
        result = _generate_month(
            period_start, period_end, output_path, sources, missing_dates,
            llm_caller, revision_caller,
        )
        record_result(result.status, result.output_path)
        return result


def _generate_month(
    period_start, period_end, output_path, sources, missing_dates,
    llm_caller, revision_caller,
) -> MonthlyGenerationResult:
    print(
        f"\n正在生成月记 {period_start:%Y-%m}，读取{len(sources)}篇日记，"
        f"缺失{len(missing_dates)}篇……"
    )
    source_text = _format_sources(sources)
    period_label = periodic_month_label(period_start, reply_language_from_conf())
    builtin = llm_caller is call_monthly_llm
    draft = (
        _build_monthly_draft(source_text, period_label)
        if builtin
        else _MonthlyDraft(llm_caller(source_text, period_label, None))
    )
    body = draft.body.strip()
    if not body:
        if not builtin:
            record_step("draft", draft.body, "no_response")
        return MonthlyGenerationResult(
            "failed",
            period_start,
            period_end,
            output_path,
            source_count=len(sources),
            missing_dates=missing_dates,
            error="模型没有返回完整月记正文；已停止后续重写且未保存文件",
        )
    review = review_periodic_summary(
        body,
        memory_kind="月记",
        source_count=len(sources),
        enforce_length=not draft.rendered_cards,
    )
    language = reply_language_from_conf()
    allowed = source_characters(HISTORY_ROOT, (stamp for stamp, _ in sources), language)
    japanese_issue = introduced_characters(language, (body,), allowed=allowed)
    original = body if review.passed else ""
    if japanese_issue:
        record_step("draft_validation", body, "japanese_characters:" + japanese_issue, origin="program")
    if not builtin:
        record_step("draft", draft.body, None if review.passed else "invalid_body")
    elif not review.passed:
        record_step("draft_validation", body, "invalid_body", origin="program")
    if not review.passed or japanese_issue:
        feedback = review.retry_feedback() if not review.passed else ""
        if japanese_issue:
            feedback = (feedback + "\n" + japanese_feedback(japanese_issue)).strip()
        print(f"  [重写] 月记结构未通过验收：{review.retry_feedback()}")
        if revision_caller is None:
            revision_caller = (
                call_monthly_revision
                if llm_caller is call_monthly_llm
                else lambda draft, period, feedback: llm_caller(
                    source_text, period, feedback
                )
            )
        raw_revision = revision_caller(body, period_label, feedback)
        revision = raw_revision.strip()
        body = (
            _recover_monthly_revision(draft, revision, period_start, len(sources))
            if builtin else revision
        )
        review = (
            PeriodicSummaryReview(("正文重写未能提供可识别且可核对的主题",))
            if builtin and not body
            else review_periodic_summary(
                body, memory_kind="月记", source_count=len(sources)
            )
        )
        reason = None if review.passed else "invalid_body"
        if builtin and body != revision:
            record_step("revision", raw_revision, reason or "revision_recovered_by_program")
            record_step("revision_recovery", body, reason, origin="program")
        else:
            record_step("revision", raw_revision, reason)
        if not review.passed and original:
            body = original
            review = review_periodic_summary(
                body, memory_kind="月记", source_count=len(sources), enforce_length=not draft.rendered_cards
            )
    if not review.passed:
        return MonthlyGenerationResult(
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
        retained_japanese_characters("monthly", remaining_japanese)
        record_step("japanese_characters_retained", body, remaining_japanese, origin="program")
    document = _build_document(period_start, period_end, sources, missing_dates, body)
    try:
        created = _save_without_overwrite(output_path, document)
    except OSError as exc:
        return MonthlyGenerationResult(
            "failed",
            period_start,
            period_end,
            output_path,
            source_count=len(sources),
            missing_dates=missing_dates,
            error=str(exc),
        )
    status = "created" if created else "existing"
    print(f"  [完成] 月记已保存：{output_path}")
    return MonthlyGenerationResult(
        status,
        period_start,
        period_end,
        output_path,
        source_count=len(sources),
        missing_dates=missing_dates,
    )


def generate_latest_completed_month(
    reference_time: datetime | None = None,
) -> MonthlyGenerationResult:
    period_start, _ = latest_completed_month(reference_time)
    return generate_month(period_start)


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


def _next_month(month_start: date) -> date:
    if month_start.month == 12:
        return date(month_start.year + 1, 1, 1)
    return date(month_start.year, month_start.month + 1, 1)


def generate_all_completed_months(
    reference_time: datetime | None = None,
) -> list[MonthlyGenerationResult]:
    diary_dates = _available_diary_dates()
    if not diary_dates:
        print("没有找到可用于生成月记的日记。")
        return []

    cursor = diary_dates[0].replace(day=1)
    last_start, _ = latest_completed_month(reference_time)
    results: list[MonthlyGenerationResult] = []
    while cursor <= last_start:
        results.append(generate_month(cursor))
        if results[-1].status == "failed":
            print("  [暂停] 本轮批量生成遇到API或保存失败，下次运行将从缺失文件继续。")
            break
        cursor = _next_month(cursor)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="生成凛祢的月记")
    parser.add_argument(
        "target",
        nargs="?",
        help="不填则生成最近完整月；填all则补齐历史；或填写月份YYYY-MM",
    )
    args = parser.parse_args()

    if args.target == "all":
        results = generate_all_completed_months()
        return 1 if any(result.status == "failed" for result in results) else 0
    if args.target:
        try:
            target = datetime.strptime(args.target, "%Y-%m").date()
        except ValueError:
            parser.error("月份格式应为 YYYY-MM，例如 2026-07")
        result = generate_month(target)
    else:
        result = generate_latest_completed_month()
    return 0 if result.succeeded or result.status == "no_source" else 1


if __name__ == "__main__":
    raise SystemExit(main())
