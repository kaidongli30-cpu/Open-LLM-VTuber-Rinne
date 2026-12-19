"""Structured selection and deterministic rendering for periodic memories."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Callable

from ..prompt_locale import (
    MEMORY_DATE_PATTERN,
    MONTH_NAMES,
    format_memory_date,
    localized_prompt_path,
    localized_text,
    parse_memory_date,
)
from ..reply_language import reply_language_from_conf

_THEME_BLOCK = re.compile(r"<theme>\s*(.*?)\s*</theme>", re.DOTALL | re.I)
_THEME_TAG = re.compile(r"</?theme\b", re.I)
_DECISION_BLOCK = re.compile(r"<decision>\s*(.*?)\s*</decision>", re.DOTALL | re.I)
_MIS_CLOSED_GROUNDED_TITLE = re.compile(
    r"</continuous>\s*<grounded_title>\s*([^<>\r\n]+?)\s*</continuous>\s*(?=<reason>)",
    re.I,
)
MEMORY_DATE = re.compile(MEMORY_DATE_PATTERN)
_DATE_PART = re.compile(rf"{MEMORY_DATE_PATTERN}|(?<!\d)\d{{1,2}}日")
KEY_DATE_LABEL = r"(?:关键日期[：:]|Key dates:[ \t]*|主な日付[：:])"
DATED_THEME_HEADING = re.compile(
    rf"^\s*【[^】\n]*[｜|][^】\n]*{MEMORY_DATE_PATTERN}[^】\n]*】\s*$", re.MULTILINE
)
_PROMPTS = Path(__file__).with_name("prompts")
_NO_CONTINUOUS_THEMES = re.compile(
    r"<no_continuous_themes>\s*true\s*</no_continuous_themes>",
    re.I,
)
_PRIVATE_ACTION_REPLAY = re.compile(
    r"身体动作过程|逐(?:次|下|个动作)|动作顺序|姿势变化",
    re.I,
)
_SENTENCE = re.compile(r"[^。！？!?]*[。！？!?]+[”’」』）]*")
_EVIDENCE_SEPARATOR = re.compile(r"([。！？；!?\n]+)")
MONTHLY_CARD_LIMITS = (320, 160)


@dataclass(frozen=True)
class ThemeCard:
    title: str
    dates: str
    importance: int
    summary: str
    continuity: str
    emotion: str = ""
    latest_state: str = ""


NO_CONTINUOUS_WEEK_BODY = "本周没有形成需要长期概括的跨日连续脉络。"
NO_CONTINUOUS_MONTH_BODY = "本月没有形成需要长期概括的跨日或跨周连续脉络。"


def periodic_prompt(name: str, chinese: str, language: str, **fields: str) -> str:
    path = _PROMPTS / f"{name}.txt"
    translated = localized_prompt_path(path, language)
    return chinese if translated == path else translated.read_text(encoding="utf-8").format(**fields)


def periodic_empty_body(weekly: bool, language: str) -> str:
    if weekly:
        return localized_text(
            language, NO_CONTINUOUS_WEEK_BODY,
            "This week had no continuous thread across days that needs a long-term summary.",
            "今週は、長期的な要約が必要な日をまたぐ流れはありませんでした。",
        )
    return localized_text(
        language, NO_CONTINUOUS_MONTH_BODY,
        "This month had no continuous thread across days or weeks that needs a long-term summary.",
        "今月は、長期的な要約が必要な日や週をまたぐ流れはありませんでした。",
    )


def is_periodic_empty_body(text: str) -> bool:
    return any(
        text.strip() == periodic_empty_body(weekly, language)
        for weekly in (True, False) for language in ("zh", "en", "ja")
    )


def periodic_range_label(start: date, end: date, language: str, *, spaced: bool = False) -> str:
    if language == "zh":
        separator = " 至 " if spaced else "至"
        return f"{start.isoformat()}{separator}{end.isoformat()}"
    separator = " to " if language == "en" else "〜"
    return separator.join(format_memory_date(day, language, with_year=True) for day in (start, end))


def periodic_month_label(day: date, language: str) -> str:
    return localized_text(language, day.strftime("%Y年%m月"),
                          f"{MONTH_NAMES[day.month - 1]} {day.year}", f"{day.year}年{day.month}月")


def periodic_document_header(
    start: date, end: date, source_count: int, missing_dates: tuple[date, ...],
    timestamp: str, *, weekly: bool, language: str,
) -> list[str]:
    kind = localized_text(language, "", "Weekly memory" if weekly else "Monthly memory",
                          "週の記録" if weekly else "月の記録")
    coverage = periodic_range_label(start, end, language, spaced=True)
    generated_date, _, generated_time = timestamp.partition("T")
    timestamp = f"{format_memory_date(date.fromisoformat(generated_date), language, with_year=True)} {generated_time}"
    missing = ("; " if language == "en" else "、").join(
        format_memory_date(day, language, with_year=True) for day in missing_dates
    ) or localized_text(language, "", "None", "なし")
    if language == "en":
        completeness = "Incomplete sources" if missing_dates else "Complete sources"
        return [f"Memory type: {kind}", f"Coverage: {coverage}", f"Generated at: {timestamp}",
                f"Diaries read: {source_count}", f"Missing diaries: {missing}", f"Status: {completeness}"]
    completeness = "資料が不完全" if missing_dates else "資料が揃っています"
    return [f"記憶の種類：{kind}", f"対象期間：{coverage}", f"生成日時：{timestamp}",
            f"読み込んだ日記：{source_count}日分", f"欠けている日記：{missing}", f"内容の状態：{completeness}"]


def periodic_source_heading(day: date, language: str) -> str:
    shown = format_memory_date(day, language, with_year=True)
    return localized_text(language, f"【{day.isoformat()}的日记】",
                          f"【Diary for {shown}】", f"【{shown}の日記】")


def _feedback(zh: str, en: str, ja: str) -> str:
    return localized_text(reply_language_from_conf(), zh, en, ja)


def is_no_continuous_theme_summary(text: str) -> bool:
    if any(is_periodic_empty_body(line) for line in text.splitlines()):
        return True
    return NO_CONTINUOUS_WEEK_BODY in text or NO_CONTINUOUS_MONTH_BODY in text


def is_explicit_no_theme_response(text: str) -> bool:
    return bool(_NO_CONTINUOUS_THEMES.search(text)) and not _THEME_BLOCK.search(text)


def build_candidate_prompt(*, memory_kind: str, period_end_label: str) -> str:
    scope_rule = (
        "覆盖一周内至少两个不同日期"
        if memory_kind == "周记"
        else "覆盖本月至少两个不同日期，通常还会跨周"
    )
    empty_label = "本周" if memory_kind == "周记" else "本月"
    return f"""你是园神凛祢长期记忆的{memory_kind}候选整理员。你的职责是找全原日记中真实的跨日发展线，供下一层审稿；不要因为担心最终是否重要而漏掉候选，也不要直接写散文。

一条候选必须{scope_rule}，围绕同一个明确对象：具体项目、计划、作品、课程、问题、约定、伤势或其他持续状态。后一个日期要体现推进、反复、转折、累积、结果或恢复。例如：文章从续写到完成和发布；申请从准备材料到获批；同一套记忆系统连续开发、测试和修复；同一伤势在后来恢复。一个项目每天处理不同子问题，仍可属于同一项目的发展。

同一场期末考试阶段中，前一门课程考前复习、考完后立即转入下一门课程备考，属于同一个明确的考试周推进；标题必须写清“从A课程考试到B课程备考”等科目转换，不能把两门课混成一门。如果这段备考跨越多日、包含考试结果或向下一门课的明确转换，并构成本周生活主轴，应评为重要性4，而不是拆成若干重要性3的小课程。

开始输出前，必须在心里按每篇日记的标题日期做一次对象索引：记录反复出现的项目名、文章名、课程或选课方案、行程计划、问题、约定和身体状态，再比较它们在不同日期的状态。像“选课方案从9门变为7门、后来又改为8门”是最标准的发展线。只要同一明确对象在至少两个日期出现且状态有推进或变化，就必须列为候选，不能因日记较长而漏掉。不要输出这份内部索引。

识别出候选后，还必须扫描其最后一个日期之后的日记，查找同一对象的补充、纠正或再次变化；较早的“已经确定”不能覆盖后来改动。例如后一天又说选课改为8门，就不能把9月9日的7门当作周末状态。

同一个具体项目、作品、计划或持续状态在最终候选中只能出现一次。即使不同日期处理的是不同分支、模块或子问题，也要合并成一条完整发展线，不能拆成两个近义主题。列入<dates>的每个日期都必须有直接证据推动标题所指对象；仅仅发生在同一时期、情绪相似或属于相邻任务的日期，不能拿来凑连续性。

不能用“忙碌的一周”“考试周收尾”“阶段收尾”等时间桶，把先后发生但目标无关的任务连成一条。例如几门课程的考试可以构成同一场期末阶段，但考试结束后转去补其他手续材料是另一个具体任务，必须拆开判断。若该材料在后来日期形成结果，可另成自己的连续脉络。

同一具体问题造成的孤独、焦虑、委屈以及向伴侣或朋友寻求支持，是该问题的情绪变化，必须写入同一主题的<emotion>，不能再以“因该问题感到孤独并寻求支持”建立一条使用相同日期和证据的重复主题。

“属于同一套系统”不等于“推进同一件事”。例如，提出未来建设多层记忆，与第二天更换对话大脑、模型或服务商，是两个不同任务；除非原日记明确说后者是前者的实施步骤，否则不能把它们合成连续脉络。同样地，一项尚未开始的未来计划，不能靠后来发生的相邻技术调整伪造出跨日推进。

网络连接不稳、部署本地备用模型、为该模型升级内存，可以属于同一条“本地备用大脑”实施链；但“以后把全部代码上传GitHub私有仓库方便换电脑迁移”是独立的代码备份计划，不能仅因都属于乐园系统而塞进同一主题。

如果GitHub代码备份计划本身只在一个日期出现、没有跨日推进，它应留在原日记和Layer 2，不得作为其他任何周记主题的背景、补充说明或latest_state。

<summary>、<emotion>或<latest_state>只要使用了某一天的新事实，那一天就必须同时列入<dates>。尤其要检查间隔几天后再次出现的同一未解决问题、情绪或身体状态：若它被用来说明反复或截至周末的状态，就必须补入日期和连续性；若不属于这条脉络，就从正文和最新状态中删除。

不要候选：只有一个日期的重大事件；同一天同一场对话拆出的多个认识；仅因都属于“学业”“技术”“亲密关系”等宽泛类别而相似的事件；把彼此独立的互动按强度排列后称为“逐步深入”或“形成循环”。单次事件已由每日事件记录、日记和Layer 2保存。

候选数量不设目标或上限。在边界不确定但确有两个日期和同一明确对象时，先列为候选，让审稿层决定。每个事实只放进最能解释它的一条候选。私密内容与其他内容使用完全相同的连续性标准，只写变化、结果、感受和关系意义，不复述身体动作。

重要性只评价这条发展线的长期价值：5表示改变生活阶段、长期方向、身份或重要关系；4表示明确阶段成果、关键转折、持续问题或重要状态变化；3表示真实连续但只需留在每日记。日期必须来自原日记；用户在当天讲述旧事时，区分讲述日期和旧事发生日期。

同一处伤势跨日经历形成、持续疼痛、上药、再次加重、逐步恢复或仍未恢复，并且已经影响穿衣、行动或需要反复照顾时，属于重要性4的持续身体状态；这与把彼此独立的普通相互支持硬凑成主题不同。

标题和摘要必须服从最新事实状态：只完成写作和排版、尚未确认发布时，标题不能写成“写作与发布”；计划、准备、完成和已产生结果必须严格区分。

来源中凛祢的推测、愿望和“肯定有很多事要办”之类的判断仍是推测，不能改写成用户已经实际办理了这些事。只有来源明确确认的行动才能写成事实。

摘要必须是自然、通顺的中文。来源若有明显重复词、错别字或语序残缺，可以在不改变事实的前提下修正表达；不要机械照抄病句。<latest_state>直接写最新状态本身，不要以“截至周末”“截至月底”或“截至某日”开头，最终排版会统一添加时间引导。

只有完成上述逐日对象索引后，仍找不到任何在两个日期出现的同一明确对象，才允许判断{empty_label}没有连续脉络并只输出：
<no_continuous_themes>true</no_continuous_themes>

原日记已经由凛祢第一人称写成：来源中的“我”是凛祢，“用户”或“他”才是用户。输出仍以凛祢为“我”，绝对不能把用户改写成“我”，也不能把凛祢写成“她”。不得补写事实。

只输出标签，不要代码块或说明：
<theme>
<title>主题名</title>
<dates>9月7日、9月9日或9月9日至12日</dates>
<importance>3、4或5</importance>
<continuity>这些日期为何是同一件事的发展，而非宽泛类别相同</continuity>
<summary>原因、关键变化与结果</summary>
<emotion>仅写这条脉络中真实的感情变化或最终感受，没有则留空</emotion>
<latest_state>截至{period_end_label}仍成立的状态，没有则留空</latest_state>
</theme>
"""


def build_reviewer_prompt(*, memory_kind: str, period_end_label: str) -> str:
    scope_rule = (
        "至少两个不同日期"
        if memory_kind == "周记"
        else "至少两个不同日期，并足以解释本月较长阶段的变化（通常跨周）"
    )
    return f"""你是凛祢长期记忆的{memory_kind}审稿人。输入只有候选主题，没有原日记。逐条审查后输出最终主题；只能删除、合并、降级和压缩，绝不能增加候选中没有的事实。

保留同时满足以下条件的候选：
1. 在{scope_rule}出现，围绕同一个明确项目、计划、作品、课程、问题、约定、伤势或持续状态；后续日期体现推进、反复、转折、累积、结果或恢复。同一明确项目每天处理不同子问题仍是项目发展。
2. 重要性为4或5，未来提出概括性问题时确实需要先从{memory_kind}进入。

删除：只有一个日期的事件；重要性3的日常连续活动；同一天一场对话拆成的多个主题；仅靠宽泛类别相同而合并的事件；把不同相互支持、争执或娱乐称为“逐步深入”“形成循环”或“反复发生”。只有同一伤势、约定、界限、计划或未解决问题明确带到后一天，才是真连续。

同一处伤势若跨日经历形成、持续、上药、再次加重或恢复，并影响穿衣、行动或需要反复照顾，应作为重要性4的持续身体状态保留。普通且彼此独立的相互支持仍然删除。

必须逐条处理，不能因一个坏候选清空其他有效候选。正例包括：申请材料准备后获批；同一套记忆系统持续开发、测试和修复；课程按课次推进；文章从写作到发布；同一伤势逐日恢复。候选中存在这些发展线时，禁止输出“没有连续主题”。主题数量不设目标或上限。

同一个具体项目、作品、计划或持续状态如果被候选层拆成多条，必须合并为一条；不能因为分支、模块或阶段名称不同而重复立题。逐个核对<dates>中的日期：每个日期都必须有直接证据推动标题所指对象，不能用同一时期的无关任务、相似情绪或宽泛类别为主题凑连续性。

不得保留以“考试周收尾”“忙碌阶段”等名义串联的无关任务，例如课程考试与其他手续材料必须拆开。不得把具体问题及其情绪后果拆成两条：若“某项流程交涉”与“因流程受挫而孤独、寻求支持”使用相同日期和证据，必须合并为一个问题主题，把孤独与被支持后的变化写入emotion。

若某个子分支已被同一具体主问题完整吸收，不得再次独立立题。例如“备选方案从提出到放弃”若已经写进“某项申请从受阻到松口”，只保留主问题主题。不同日期的普通相互支持不能只因方式相似或关系相同而合并，除非同一伤势、约定、界限或未解决问题明确延续。

反过来也要逐项核对<summary>、<emotion>和<latest_state>：正文只要使用了某一天的新事实，该日期必须已经列入<dates>；不得借用未列日期的后来事实制造“截至周末仍然如此”的印象。若候选把“未来建设多层记忆”与“更换对话大脑、模型或服务商”等相邻但独立的技术任务合并，且没有明确实施关系，必须删除这条伪连续主题，不能仅因都属于同一套系统而保留。

删除主题正文中不推动标题所指对象的旁支证据。私密主题只保留变化、结果、感受和关系意义，不复述身体动作。保留准确日期、最小因果链、截至{period_end_label}的状态，以及整条脉络的感情变化或最终感受；不要给每个日期重复补感情。

即使主题本身应保留，也必须删掉其中独立的系统旁支。例如“连接不稳与本地备用模型部署”可以保留为一条，但代码上传GitHub、换电脑迁移计划不推动本地模型部署，必须从这条主题的summary和latest_state中删除。

若GitHub代码备份计划本身没有跨日发展，也不得转移到“维护疲倦”“情绪不安”等其他主题的背景或latest_state中；它应完全留在原日记和Layer 2。

审查最新状态时，要检查候选日期之后是否还有同一对象的更新；较早方案不能覆盖后来改动。来源中的推测和愿望必须继续写成推测，不能改成已经发生的事实。

确保摘要是自然、通顺的中文；可以修正候选中的明显重复词、错别字或语序残缺，但不得改变事实。<latest_state>只写状态本身，不要以“截至周末”“截至月底”或“截至某日”开头。

最后核对标题是否夸大结果：候选只证明完成、准备发布或计划执行时，不得在标题中写成已发布、已实现或已解决；应把标题降到来源能够确认的最新状态。

如果审稿后没有任何合格主题，只输出：
<no_continuous_themes>true</no_continuous_themes>

候选来源已经由凛祢第一人称写成：“我”必须始终是凛祢，“用户”或“他”必须始终是用户。绝对不能互换主体，也不能把凛祢改写成“她”。

每条summary只写最小因果链，周记不超过220字、月记不超过320字；emotion与latest_state各只写一处，不重复背景。只输出标签，不要代码块或解释。每个主题必须完整包含：
<theme><title>...</title><dates>至少两个不同日期</dates><importance>4或5</importance><continuity>日期之间真实的延续关系</continuity><summary>...</summary><emotion>...</emotion><latest_state>...</latest_state></theme>
"""


def build_continuity_auditor_prompt() -> str:
    return """你是周期记忆的连续性裁判。你只判断候选是否真的是同一个具体对象在多个日期发生推进、反复、转折、结果或恢复；不要评价重要性，不要压缩或改写正文。

逐条独立判断：
- true：不同日期明确指向同一个具体项目、计划、作品、课程、问题、约定、伤势或持续状态，后一天改变了同一对象的状态。
- false：只是同属一个宽泛系统、领域或情绪；只是时间相邻；只是人物相同；或者标题把两个独立任务包装成一个任务。

关键边界：同一具体项目的不同模块可以连续；但“未来计划建设多层记忆”与“更换对话大脑、模型或服务商”不是同一任务，除非候选明确证明换模型就是实施多层记忆的一个步骤。不要因为二者都关系到凛祢的系统、记忆或存在感就判为连续。

不要相信候选的continuity自我声明，必须逐日核对summary中的专有对象。两门课程不同，不能把A课程的复习说成B课程的复习；若它们确实属于同一条“期末考试阶段推进”，可以判true，但grounded_title必须明确写成“从A课程考试到B课程备考”等真实转换，不能只用后一个课程名概括前一个。某门考试尚未发生时，不得在标题中写“赴考”或“考试完成”。同样规则适用于不同文章、学校、模型、旅行和作品。

日记里对某地未来生活的憧憬、过去旅行的回忆或笼统的方向讨论，不是后来选实验室、选导师、递交材料等具体任务的开始；除非前一天已经对同一任务作出决定、准备或行动，否则只能算宽泛背景，必须判false。若来源只到“明天考试”或仍在复习，grounded_title必须写“考前复习”或“备考”，不能写成“复习与考试”或“赴考”。

时间上紧接着的不同义务不是同一对象：课程考试结束后去写其他手续材料，不能称为“考试周收尾”，必须判false。另检查候选之间是否以同一具体问题和同一日期重复立题；“问题的交涉过程”与“因该问题感到孤独并寻求支持”必须合并，情绪只能留在前者的emotion，不能保留两条。

还要比较候选之间的包含关系：若“备选方案”“写信”“找某位老师”等子分支已经被同一组日期上的“申请受阻”主主题完整写入，子分支不得再独立保留，应判false；只有它后来脱离主问题形成新的长期结果，才可另立主题。不同日期、不同地点发生的普通相互支持也不能因为“方式相似”或“关系延续”判为连续；只有同一伤势、明确约定、界限或未解决问题被带到后一天才判true。

每条候选都必须输出一项，title必须逐字复制输入标题。若continuous为true，还要在grounded_title中给出准确标题：不得混淆不同专有对象或提前宣称尚未发生的结果；若原标题已经准确，就原样复制。continuous为false时grounded_title留空。

只输出以下标签，不要解释：
<decision><title>原候选标题</title><continuous>true或false</continuous><grounded_title>准确标题或留空</grounded_title><reason>一句话说明不同日期是否改变同一具体对象</reason></decision>
"""


_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "title": ("theme_name",),
    "dates": ("date",),
}


def _field(block: str, name: str) -> str:
    for candidate_name in (name, *_FIELD_ALIASES.get(name, ())):
        match = re.search(
            rf"<{candidate_name}>\s*(.*?)\s*</{candidate_name}>",
            block,
            re.DOTALL | re.I,
        )
        if match:
            value = " ".join(match.group(1).split())
            if value:
                return value
    if name == "latest_state":
        match = re.search(
            r'<parameter\s+name=["\']latest_state["\']>\s*(.*?)\s*</parameter>',
            block,
            re.DOTALL | re.I,
        )
        if match:
            return " ".join(match.group(1).split())
    return ""


def filter_candidates_by_continuity(
    candidate_text: str,
    audit_text: str,
) -> str:
    """Keep only candidates explicitly accepted by the narrow continuity audit."""

    candidate_blocks = _THEME_BLOCK.findall(candidate_text)
    if not candidate_blocks:
        if is_explicit_no_theme_response(candidate_text):
            return candidate_text
        raise ValueError(_feedback("候选层没有可供连续性审查的主题", "No candidate topics were available for continuity review", "連続性を判定できる候補テーマがありません"))

    allow_misclosed_title = reply_language_from_conf() in {"en", "ja"}
    decisions: dict[str, tuple[bool, str]] = {}
    for block in _DECISION_BLOCK.findall(audit_text):
        title = _field(block, "title")
        continuous = _field(block, "continuous").casefold()
        grounded_title = _field(block, "grounded_title")
        if not title or continuous not in {"true", "false"}:
            raise ValueError(_feedback("连续性裁判输出了缺少标题或真假判断的项目", "A continuity decision lacks a title or a true/false judgment", "連続性の判定に題名かtrue/falseがありません"))
        if allow_misclosed_title and continuous == "true" and not grounded_title:
            # Some replies close the grounded title with a second </continuous>.
            titles = _MIS_CLOSED_GROUNDED_TITLE.findall(block)
            if len(titles) == 1:
                grounded_title = " ".join(titles[0].split())
        if continuous == "true" and not grounded_title:
            raise ValueError(_feedback(f"连续性裁判没有校正保留主题的标题：{title}", f"The continuity review did not ground the title of a retained topic: {title}", f"連続性の判定で採用テーマの題名が確認されていません：{title}"))
        if any(character in grounded_title for character in "<>"):
            raise ValueError(_feedback(f"连续性裁判返回了非法标题：{title}", f"The continuity review returned an invalid title: {title}", f"連続性の判定で無効な題名が出ました：{title}"))
        key = title.casefold()
        if key in decisions:
            raise ValueError(_feedback(f"连续性裁判重复判断主题：{title}", f"The continuity review judged the same topic twice: {title}", f"連続性の判定でテーマが重複しています：{title}"))
        decisions[key] = continuous == "true", grounded_title

    if not decisions:
        raise ValueError(_feedback("连续性裁判没有返回任何可解析判断", "The continuity review returned no parseable decisions", "読み取れる連続性の判定がありません"))

    kept: list[str] = []
    missing: list[str] = []
    for block in candidate_blocks:
        title = _field(block, "title")
        key = title.casefold()
        if key not in decisions:
            missing.append(title or _feedback("未命名候选", "Untitled candidate", "題名のない候補"))
        elif decisions[key][0]:
            grounded_title = decisions[key][1]
            grounded_block = re.sub(
                r"<title>\s*.*?\s*</title>",
                lambda _match: f"<title>{grounded_title}</title>",
                block,
                count=1,
                flags=re.DOTALL | re.I,
            )
            kept.append(f"<theme>\n{grounded_block.strip()}\n</theme>")
    if missing:
        raise ValueError(_feedback("连续性裁判漏判主题：", "The continuity review omitted these topics: ", "連続性の判定で漏れたテーマ：") + _feedback("、", ", ", "、").join(missing))
    if not kept:
        return "<no_continuous_themes>true</no_continuous_themes>"
    return "\n\n".join(kept)


def iter_theme_dates(text: str, *, year: int = 2000, default_month: int | None = None):
    """Read full English and Japanese/Chinese dates and abbreviated CJK endpoints."""
    previous_month = default_month
    for part in _DATE_PART.finditer(text):
        token = part.group()
        day = parse_memory_date(token, default_year=year)
        if day is None and previous_month and re.fullmatch(r"\d{1,2}日", token):
            day = parse_memory_date(f"{previous_month}月{token}", default_year=year)
        if day is not None:
            previous_month = day.month
            yield part, day


def _date_keys(text: str) -> tuple[tuple[int, int], ...]:
    return tuple(dict.fromkeys((day.month, day.day) for _, day in iter_theme_dates(text)))


def render_theme_heading(title: str, dates: str, language: str) -> str:
    if language == "zh":
        return f"【{title}｜关键日期：{dates}】"
    parts = list(iter_theme_dates(dates))
    if parts:
        rendered = format_memory_date(parts[0][1], language)
        for (previous, _), (current, day) in zip(parts, parts[1:]):
            separator = dates[previous.end():current.start()]
            is_range = re.fullmatch(r"\s*(?:至|から|〜|～|–|—|-|to|through)\s*", separator, re.I)
            if language == "en":
                rendered += " to " if is_range else ", "
            else:
                rendered += "から" if is_range else "、"
            rendered += format_memory_date(day, language)
        dates = rendered
    label = localized_text(language, "关键日期：", "Key dates: ", "主な日付：")
    return f"【{title}｜{label}{dates}】"


def _uses_rinne_as_third_person(text: str) -> bool:
    """Reject self-reference by name without rejecting first-person identity phrases."""

    for sentence in re.split(r"[。！？\n]", text):
        if "凛祢" not in sentence:
            continue
        identity_phrase = re.search(
            r"我[^。！？\n]{0,40}(?:是|永远是)[^。！？\n]{0,30}凛祢",
            sentence,
        )
        if identity_phrase is None:
            return True
    return False


def _has_unrelated_github_branch(
    title: str,
    summary: str,
    latest_state: str,
) -> bool:
    """Keep one-day GitHub backup plans out of otherwise unrelated themes."""

    body = f"{summary}\n{latest_state}"
    if "github" not in body.casefold():
        return False
    title_key = title.casefold()
    return not any(
        marker in title_key
        for marker in (
            "github",
            "备份",
            "仓库",
            "代码迁移",
            "版本管理",
            "开源",
            "发布",
        )
    )


def parse_reviewed_themes(raw_text: str) -> tuple[ThemeCard, ...]:
    cards: list[ThemeCard] = []
    errors: list[str] = []
    fatal_errors: list[str] = []
    blocks = _THEME_BLOCK.findall(raw_text)
    if not blocks and is_explicit_no_theme_response(raw_text):
        return ()
    for index, block in enumerate(blocks, start=1):
        title = _field(block, "title")
        dates = _field(block, "dates")
        summary = _field(block, "summary")
        continuity = _field(block, "continuity")
        emotion = _field(block, "emotion")
        latest_state = _field(block, "latest_state")
        if _uses_rinne_as_third_person(f"{summary}\n{emotion}\n{latest_state}"):
            fatal_errors.append(_feedback(f"第{index}条把应使用第一人称的凛祢写成了第三人称", f"Topic {index} wrote about Rinne in the third person where first person is required", f"{index}件目は一人称であるべき凜祢を三人称にしています"))
        if _has_unrelated_github_branch(title, summary, latest_state):
            fatal_errors.append(_feedback(f"第{index}条把独立的GitHub备份计划塞进了无关主题", f"Topic {index} includes an independent GitHub backup plan in an unrelated topic", f"{index}件目は独立したGitHubへのバックアップ計画を無関係なテーマに入れています"))
        try:
            importance = int(_field(block, "importance"))
        except ValueError:
            importance = 0
        if not title or not dates or not summary or not continuity:
            errors.append(_feedback(f"第{index}条缺少标题、日期、连续性说明或摘要", f"Topic {index} lacks a title, dates, continuity explanation, or summary", f"{index}件目に題名、日付、連続性の説明、要約のいずれかがありません"))
        elif not MEMORY_DATE.search(dates):
            errors.append(_feedback(f"第{index}条没有几月几日日期", f"Topic {index} has no month-and-day dates", f"{index}件目に月日がありません"))
        elif len(_date_keys(dates)) < 2:
            errors.append(_feedback(f"第{index}条只有一个日期，不是跨日连续脉络", f"Topic {index} has only one date and cannot be a continuous thread", f"{index}件目は日付が一つだけで、日をまたぐ流れになっていません"))
        elif importance not in {4, 5}:
            errors.append(_feedback(f"第{index}条重要性不是4或5", f"Topic {index} does not have importance 4 or 5", f"{index}件目の重要度が4か5ではありません"))
        else:
            cards.append(
                ThemeCard(
                    title,
                    dates,
                    importance,
                    summary,
                    continuity,
                    emotion,
                    latest_state,
                )
            )
    if fatal_errors:
        raise ValueError(_feedback("；", "\n", "。").join(fatal_errors))
    if not blocks:
        raise ValueError(_feedback("没有可解析的重要主题", "No parseable topics of sufficient importance", "読み取れる重要なテーマがありません"))
    if not cards:
        detail = _feedback("；", "\n", "。").join(errors)
        raise ValueError(detail or _feedback("没有可解析的重要主题", "No parseable topics of sufficient importance", "読み取れる重要なテーマがありません"))
    titles = [card.title.casefold() for card in cards]
    if len(titles) != len(set(titles)):
        raise ValueError(_feedback("存在重复主题标题", "Duplicate topic titles", "重複するテーマの題名があります"))
    return tuple(cards)


def drop_reviewer_promotions(
    candidate_text: str,
    reviewed_cards: tuple[ThemeCard, ...],
) -> tuple[ThemeCard, ...]:
    """Do not let review promote an unchanged importance-3 candidate."""

    candidate_importance: dict[str, int] = {}
    for block in _THEME_BLOCK.findall(candidate_text):
        title = _field(block, "title").casefold()
        try:
            importance = int(_field(block, "importance"))
        except ValueError:
            continue
        if title:
            candidate_importance[title] = importance
    return tuple(
        card
        for card in reviewed_cards
        if candidate_importance.get(card.title.casefold(), card.importance)
        >= card.importance
    )


def choose_reviewed_theme_cards(
    candidate_text: str,
    reviewed_text: str,
    *,
    validate_cards: Callable[[tuple[ThemeCard, ...]], None] | None = None,
) -> tuple[ThemeCard, ...]:
    """Prefer valid review cards, but do not let a lazy empty review erase valid arcs."""

    reviewed_cards = drop_reviewer_promotions(
        candidate_text,
        parse_reviewed_themes(reviewed_text),
    )
    if reviewed_cards or not is_explicit_no_theme_response(reviewed_text):
        return reviewed_cards
    try:
        candidate_cards = parse_reviewed_themes(candidate_text)
    except ValueError:
        return ()
    if validate_cards is not None and candidate_cards:
        try:
            validate_cards(candidate_cards)
        except ValueError:
            return ()
    return candidate_cards


def _evidence_key(text: str) -> str:
    compact = re.sub(r"[\s，、,:：]+", "", text.casefold())
    return compact if len(compact) >= 14 else ""


def duplicate_evidence_clauses(earlier: ThemeCard, later: ThemeCard) -> set[str]:
    def keys(card: ThemeCard) -> set[str]:
        return {
            key
            for field in (card.summary, card.latest_state)
            for clause in _EVIDENCE_SEPARATOR.split(field)[::2]
            if (key := _evidence_key(clause))
        }

    return {
        right
        for left in keys(earlier)
        for right in keys(later)
        if left in right
        or right in left
        or SequenceMatcher(None, left, right).ratio() >= 0.86
    }


def remove_duplicate_evidence_clauses(text: str, duplicates: set[str]) -> str:
    parts = _EVIDENCE_SEPARATOR.split(text)
    return "".join(
        clause + punctuation
        for clause, punctuation in zip(parts[::2], parts[1::2] + [""])
        if _evidence_key(clause) not in duplicates
    ).strip()


def revalidate_edited_theme_dates(
    original: ThemeCard, edited: ThemeCard, *, removed_duplicate: bool = False
) -> ThemeCard:
    listed = _date_keys(original.dates)
    original_evidence = set(
        _date_keys(original.summary) + _date_keys(original.latest_state)
    )
    retained_evidence = set(
        _date_keys(edited.summary) + _date_keys(edited.latest_state)
    )
    if removed_duplicate:
        # Undated repeated prose cannot prove which of the old dates still apply.
        dates = [day for day in listed if day in retained_evidence]
    else:
        lost_dates = original_evidence - retained_evidence
        dates = [day for day in listed if day not in lost_dates]
    if len(dates) < 2:
        raise ValueError("删改后不足两个可保留的证据日期")
    if len(dates) == len(listed):
        return edited
    return replace(edited, dates="、".join(f"{month}月{day}日" for month, day in dates))


def remove_theme_mentions(text: str, dropped_titles: set[str]) -> str:
    # Remove the entire sentence that makes the reference, including an
    # unterminated final sentence. Keep adjacent sentences verbatim.
    retained = []
    end = 0
    for match in _SENTENCE.finditer(text):
        sentence = match.group()
        if not any(title in sentence.casefold() for title in dropped_titles):
            retained.append(sentence)
        end = match.end()
    tail = text[end:]
    if not any(title in tail.casefold() for title in dropped_titles):
        retained.append(tail)
    return "".join(retained).strip()


@dataclass(frozen=True)
class SalvagedThemeCards:
    cards: tuple[ThemeCard, ...]
    dropped_titles: frozenset[str]


def salvage_reviewed_theme_cards(
    raw_text: str,
    *,
    candidate_text: str,
    memory_kind: str,
    validate_card: Callable[[ThemeCard], None] | None = None,
) -> SalvagedThemeCards | None:
    """Return survivors, a known empty selection, or None for unrecognized output."""

    blocks = _THEME_BLOCK.findall(raw_text)
    if len(_THEME_TAG.findall(raw_text)) != 2 * len(blocks) or not any(
        _field(block, "title")
        and any(_field(block, field) for field in ("dates", "summary", "continuity"))
        for block in blocks
    ):
        return None

    monthly = memory_kind == "月记"
    kept: list[ThemeCard] = []
    dropped: set[str] = set()

    def log(action: str, title: str, reason: str) -> None:
        print(f"  [兜底] {action}｜{title or '未命名主题'}｜{reason}")

    for block in blocks:
        title = _field(block, "title")
        try:
            (card,) = parse_reviewed_themes(f"<theme>{block}</theme>")
            if not drop_reviewer_promotions(candidate_text, (card,)):
                raise ValueError("审稿提高了原候选的重要性")
            if any(earlier.title.casefold() == title.casefold() for earlier in kept):
                raise ValueError("已有同名主题")
            edited = card
            duplicates: set[str] = set()
            summary, state = card.summary, card.latest_state
            if monthly:
                days = set(_date_keys(card.dates))
                for earlier in kept:
                    if days.intersection(_date_keys(earlier.dates)):
                        duplicates.update(duplicate_evidence_clauses(earlier, card))
                if duplicates:
                    summary = remove_duplicate_evidence_clauses(summary, duplicates)
                    state = remove_duplicate_evidence_clauses(state, duplicates)
                    if not summary:
                        raise ValueError("删去重复证据后没有摘要")
                    edited = revalidate_edited_theme_dates(
                        card, replace(card, summary=summary, latest_state=state),
                        removed_duplicate=True,
                    )
            if validate_card is not None:
                validate_card(edited)
        except ValueError as exc:
            dropped.add(title.casefold())
            log("删除", title, str(exc))
            continue
        kept.append(edited)
        if duplicates:
            log("删除重复证据", title, "相同日期的相同事实已有较早主题保留")

    # A card can lose its evidence after a reference to another rejected card
    # is removed. Repeat only when that introduces another rejected title.
    while kept:
        references = dropped - {card.title.casefold() for card in kept} - {""}
        if not references:
            break
        cleaned = []
        for card in kept:
            edited = replace(
                card,
                summary=remove_theme_mentions(card.summary, references),
                emotion=remove_theme_mentions(card.emotion, references),
                latest_state=remove_theme_mentions(card.latest_state, references),
            )
            if edited == card:
                cleaned.append(card)
                continue
            try:
                if not edited.summary:
                    raise ValueError("删除已淘汰主题的引用后没有摘要")
                edited = revalidate_edited_theme_dates(card, edited)
                if validate_card is not None:
                    validate_card(edited)
            except ValueError as exc:
                dropped.add(card.title.casefold())
                log("删除", card.title, str(exc))
                continue
            cleaned.append(edited)
            log("删除引用", card.title, "正文提到已淘汰的主题")
        if len(cleaned) == len(kept):
            kept = cleaned
            break
        kept = cleaned
    dropped.difference_update(card.title.casefold() for card in kept)
    dropped.discard("")
    return SalvagedThemeCards(tuple(kept), frozenset(dropped))


def _ground_title_to_latest_state(title: str, latest_state: str) -> str:
    if "发布" not in title:
        return title
    if not re.search(r"(?:准备|计划|等待|待|尚未).{0,6}发布", latest_state):
        return title
    title = title.replace("完成与发布", "撰写与完成")
    return title.replace("与发布", "与发布准备")


def _sentence(text: str) -> str:
    if not text:
        return ""
    text = text.replace("翻到了滑到", "翻到")
    text = re.sub(
        r"(开始复习[^，。；]{1,12})滑到",
        r"\1，推进到",
        text,
    )
    text = re.sub(
        r"(复习(?:已|刚)?开始)(?:到)?滑到",
        r"\1，推进到",
        text,
    )
    return text if text[-1] in "。！？!?…" else f"{text}。"


def periodic_overview(titles, weekly, language):
    if language == "en":
        interval = "week" if weekly else "month"
        return f"What I want to remember from this {interval}: {', '.join(titles)}."
    if language == "ja":
        interval = "今週" if weekly else "今月"
        return f"{interval}、心に留めておきたいことは{'、'.join(titles)}。"
    interval = "这一周" if weekly else "这个月"
    return f"{interval}，我最需要记住的脉络是：{'、'.join(titles)}。"


def render_periodic_themes(
    cards: tuple[ThemeCard, ...],
    *,
    memory_kind: str,
    period_end_label: str,
    period_label: str = "",
    language=None,
) -> str:
    """Render every accepted theme; there is deliberately no theme-count cap."""

    weekly = memory_kind == "周记"
    interval = "这一周" if weekly else "这个月"
    language = language or reply_language_from_conf()
    if not cards:
        return periodic_empty_body(weekly, language)

    if language != "zh":
        overview = periodic_overview([card.title for card in cards], weekly, language)
        sections = [
            f"{render_theme_heading(card.title, card.dates, language)}\n\n"
            + (" " if language == "en" else "").join(
                text for text in (
                    (
                        "This theme changed in a way worth remembering. The original diaries hold the details."
                        if language == "en" else "覚えておきたい変化があった。詳しくはその日の日記に残してある。"
                    ) if _PRIVATE_ACTION_REPLAY.search(card.summary) else card.summary,
                    card.emotion,
                    (
                        localized_text(
                            language, "",
                            ("End-of-week status: " if weekly else "End-of-month status: ") + card.latest_state,
                            ("週末時点：" if weekly else "月末時点：") + card.latest_state,
                        )
                        if card.latest_state and not re.match(
                            r"^(?:As of\b|At the end of\b|End-of-(?:week|month)\b|週末時点|月末時点)",
                            card.latest_state, re.I,
                        )
                        else card.latest_state
                    ),
                ) if text
            )
            for card in cards
        ]
        return "\n\n".join([overview, *sections])

    titles = "、".join(
        _ground_title_to_latest_state(card.title, card.latest_state) for card in cards
    )
    overview = f"{interval}，我最需要记住的脉络是：{titles}。"
    sections = [overview]
    for card in cards:
        title = _ground_title_to_latest_state(card.title, card.latest_state)
        for field, value, limit in (
            ("summary", card.summary, 230 if weekly else 320),
            ("emotion", card.emotion, 100 if weekly else 130),
            ("latest_state", card.latest_state, 100 if weekly else 130),
        ):
            if len(value) > limit and not (
                field == "summary" and _PRIVATE_ACTION_REPLAY.search(value)
            ):
                print(
                    f"  [{memory_kind} {period_label or interval}] {title}｜{field}｜"
                    f"{len(value)}字（软上限{limit}）｜超出软上限、原样保留"
                )
        if _PRIVATE_ACTION_REPLAY.search(card.summary):
            paragraph = _sentence(
                "这一主题在这些日期出现了值得长期记住的新变化，"
                "具体身体过程保留在对应日期的原日记中"
            )
        else:
            paragraph = _sentence(card.summary)
        if card.emotion:
            paragraph += _sentence(card.emotion)
        if card.latest_state:
            state = card.latest_state
            if state.startswith("截至"):
                paragraph += _sentence(state)
            else:
                paragraph += _sentence(f"截至{period_end_label}，{state}")
        sections.append(f"【{title}｜关键日期：{card.dates}】\n\n{paragraph}")
    return "\n\n".join(sections)
