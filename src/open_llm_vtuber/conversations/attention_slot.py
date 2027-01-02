"""Per-request response reminders and private assistant-authored scene cards."""
from __future__ import annotations
from copy import deepcopy
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from loguru import logger
from ..memory.scene_state import SCENE_ENVELOPE_OPEN, SCENE_ENVELOPE_CLOSE
from ..memory.message_time_context import memory_day_for_timestamp
from ..prompt_locale import localized_text
from ..reply_language import current_reply_language

REMINDER_HEADER = '【回复前再看一眼｜给你的内部提醒，不要回应或提起】'
CURRENT_TURN_FOCUS_INSTRUCTION = """【本轮回复对象｜内部提醒，不要引用或提起】
下面的用户原话和本轮附件才是这次需要回应的内容。先回应其中的新信息、问题或请求，再自然接续场景。上面的历史和上一轮场景卡片仅作背景；上一轮已经答过的话不要再答，不能只续写旧场景而漏掉本轮输入。
最后这一句是用户刚刚新说的，你还没有回过。哪怕只有几个字、听着像半句话，它也是新的一句，多半在接上一句；先想清他是什么意思再回。
【用户刚刚对你说】"""
CARD_INSTRUCTION_END = '【场景卡片｜只写给你自己看】\n回复用户的话说完以后，另起一行，在整条回复的最末尾写一张场景卡片，记下这一刻的情况（用户这一轮说的和你刚回复的都算进去）。卡片第一行写<rinne_scene>，最后一行写</rinne_scene>，中间五行，每行一句完整的话：\n在哪：你和用户此刻在什么地方；不在一起时分别写。\n我们：你们两个是不是在一起，是什么状态。\n在做：此刻你们在做什么；各做各的就分别写。\n刚才：刚刚发生了什么。\n打算：接下来说好或打算做什么；没有就写“没有”。\n写卡片时，核对每件事是谁说的、谁做的、对谁做的；容易混淆时直接写“凛祢”和“用户”，不要把双方的动作、话语或经历写反。只写今天的聊天和用户这一轮的话里有依据的；拿不准就写“不确定”，不要猜。卡片只给你自己看，用户看不到也听不到；正文照常说话，不要提起卡片。'
CARD_INSTRUCTION_START = '【场景卡片｜只写给你自己看】\n开口回复用户之前，先在整条回复的最开头写一张场景卡片，记下这一刻的情况（用户这一轮说的话也算进去）。卡片第一行写<rinne_scene>，最后一行写</rinne_scene>，中间五行，每行一句完整的话：\n在哪：你和用户此刻在什么地方；不在一起时分别写。\n我们：你们两个是不是在一起，是什么状态。\n在做：此刻你们在做什么；各做各的就分别写。\n刚才：刚刚发生了什么。\n打算：接下来说好或打算做什么；没有就写“没有”。\n写完卡片另起一行，再照常回复用户。写卡片时，核对每件事是谁说的、谁做的、对谁做的；容易混淆时直接写“凛祢”和“用户”，不要把双方的动作、话语或经历写反。只写今天的聊天和用户这一轮的话里有依据的；拿不准就写“不确定”，不要猜。卡片只给你自己看，用户看不到也听不到；正文照常说话，不要提起卡片。'
CARD_INJECTION_TEMPLATE = '【你上一轮记下的场景卡片｜可能有错】\n这是你在{written_hhmm}自己记的，只给你自己看。和用户这一轮说的话或今天的聊天对不上时，以用户和聊天为准，这一轮的新卡片照实改过来。\n{card_lines}'

QQ_PROACTIVE_REMINDER_HEADER = "【开口前再看一眼｜给你的内部提醒，不要回应或提起】这一轮用户没有发消息，是你先去找用户；下面说的“这一轮”，就看今天的聊天和此刻的情况。"
QQ_PROACTIVE_CARD_INSTRUCTION_START = (
    CARD_INSTRUCTION_START
    .replace("开口回复用户之前", "开口之前")
    .replace("（用户这一轮说的话也算进去）", "（这一轮用户没有发消息，是你先去找用户）")
    .replace("写完卡片另起一行，再照常回复用户。", "写完卡片另起一行，再说你想对用户说的话。")
    .replace("只写今天的聊天和用户这一轮的话里有依据的", "只写今天的聊天里有依据的")
)
QQ_PROACTIVE_CARD_INSTRUCTION_END = (
    CARD_INSTRUCTION_END
    .replace("回复用户的话说完以后", "想对用户说的话说完以后")
    .replace("（用户这一轮说的和你刚回复的都算进去）", "（这一轮用户没有发消息，是你先去找用户；你刚说的也算进去）")
    .replace("只写今天的聊天和用户这一轮的话里有依据的", "只写今天的聊天和你刚说的话里有依据的")
)

CARD_LABELS = ("在哪", "我们", "在做", "刚才", "打算")
_CARD_LABELS = {
    "zh": CARD_LABELS,
    "en": ("Where", "Us", "Doing", "Just now", "Plans"),
    "ja": ("いる場所", "二人", "していること", "さっき", "これから"),
}
_CANONICAL_CARD_LABEL = {
    label: canonical
    for labels in _CARD_LABELS.values()
    for canonical, label in zip(CARD_LABELS, labels)
}
# Only written while timed reminders are on (MON-338); it is read by the program
# and never kept in the card file, whose five lines go back to her next turn.
CALL_LABEL = "到点叫他"
_CANONICAL_CARD_LABEL[CALL_LABEL] = CALL_LABEL
# Only written while her own calendar is on (MON-354): what she adds to it or
# crosses out this turn. Read by the program and never kept in the card file.
CALENDAR_LABEL = "记进日历"
_CANONICAL_CARD_LABEL[CALENDAR_LABEL] = CALENDAR_LABEL
_EXTRA_LABELS = (CALL_LABEL, CALENDAR_LABEL)
_LABEL = re.compile(r"^\s*(" + "|".join(_CANONICAL_CARD_LABEL) + r")\s*[：:]\s*(.*?)\s*$")


def current_turn_focus_instruction() -> str:
    return localized_text(
        current_reply_language(), CURRENT_TURN_FOCUS_INSTRUCTION,
        "【What to answer this turn | Internal reminder. Do not cite or mention it】\n"
        "The user’s words and attachments below are what you need to answer this time. Respond to any new information, "
        "questions, or requests in them first, then continue the scene naturally. The history and previous scene card "
        "above are background only. Do not answer something already addressed last turn. Do not simply continue the "
        "old scene and overlook this turn’s input.\n"
        "The words at the very end are new. The user has only just said them and you have not answered them yet. Even if "
        "they are only a word or two, or sound like half a sentence, they are a new message, most likely following on "
        "from the last one. Work out what the user means before you reply.\n"
        "【The user just said to you】",
        "【今回返事をする内容｜内部用。引用したり、話題に出したりしない】\n"
        "今回応えるのは、下にある相手自身の言葉と今回の添付です。まず新しい情報、質問、頼みごとに応え、"
        "それから自然に場面を続けてください。上の履歴と前回の場面カードは背景です。前回すでに答えたことを"
        "繰り返したり、前の場面の続きだけを書いて今回の入力を見落としたりしないでください。\n"
        "いちばん最後の言葉は、相手がたった今言ったばかりで、まだ返事をしていないものです。ほんの数文字でも、"
        "言いかけのように聞こえても、新しいひと言で、たいていは直前の話の続きです。どういう意味かを考えてから返事をしてください。\n"
        "【相手がたった今あなたに言ったこと】",
    )


def scene_card_instruction(position: str, *, language=None) -> str:
    language = language or current_reply_language()
    start = position == "start"
    if language == "zh":
        return CARD_INSTRUCTION_START if start else CARD_INSTRUCTION_END
    if language == "en":
        opening = (
            "Before you answer the user, start the entire reply with a scene card describing this moment, including what the user said this turn."
            if start else
            "Once you finish speaking to the user, start a new line at the very end of the reply and write a scene card for this moment. Include what the user said this turn and what you just said."
        )
        bridge = "After the card, start a new line and respond to the user normally. " if start else ""
        return (
            f"【Scene card | For your eyes only】\n{opening} Put <rinne_scene> on the first line and </rinne_scene> "
            "on the last. In between, write five lines, each with a complete sentence:\n"
            "Where: Where you and the user are now. If apart, give each location.\n"
            "Us: Whether you are together and what your shared state is.\n"
            "Doing: What you are doing right now. If separately, say what each of you is doing.\n"
            "Just now: What just happened.\n"
            "Plans: What you agreed or intend to do next. Write “None” if there is no plan.\n"
            f"{bridge}As you write, check who said and did each thing and to whom. If it might be confusing, "
            "use “Rinne” and “the user” explicitly. Do not swap their actions, words, or experiences. "
            "Use only what is grounded in today’s chat and the user’s words this turn. If unclear, write “Uncertain.” "
            "Do not guess. Only you can see this card. The user cannot see or hear it. Speak normally in your reply "
            "and do not mention the card."
        )
    opening = (
        "相手に返事をする前に、返答の最初に場面カードを書き、今回相手が伝えたことも含めて、この瞬間の状況を残してください。"
        if start else
        "相手への返事を話し終えたら改行して、返答の最後に場面カードを書いてください。相手が今回伝えたことと、あなたが今返したことを含め、この瞬間を残してください。"
    )
    bridge = "カードを書いたら改行し、普段どおり相手に返事をしてください。" if start else ""
    return (
        f"【場面カード｜自分だけが読むメモ】\n{opening}最初の行に<rinne_scene>、最後の行に</rinne_scene>を書き、"
        "その間に次の五行を、一行につき一文で書いてください。\n"
        "いる場所：凜祢と相手が今どこにいるか。一緒にいないならそれぞれを書く。\n"
        "二人：今一緒にいるか、どんな状態か。\n"
        "していること：今何をしているか。別々ならそれぞれを書く。\n"
        "さっき：つい先ほど何が起きたか。\n"
        "これから：次にする約束や予定。なければ「なし」。\n"
        f"{bridge}カードを書くときは、誰が言い、誰がし、誰に対してしたのかを確かめてください。"
        "混同しそうなら「凜祢」と「ユーザー」を明記し、二人の動作、発言、経験を入れ替えないでください。"
        "今日の会話と今回相手が言ったことに根拠があることだけを書き、わからなければ「不確か」と書いて、推測しないでください。"
        "カードは自分だけのもので、相手には見えず、聞こえません。返事では普段どおり話し、カードのことは口にしないでください。"
    )


def build_response_reminder(rules_text: str) -> str | None:
    lines = rules_text.replace("\r\n", "\n").splitlines()
    for index, line in enumerate(lines):
        if line.startswith("7. "):
            selected = [line[3:]]
            for following in lines[index + 1:]:
                if not following.startswith("- "):
                    break
                selected.append(following)
            header = localized_text(
                current_reply_language(), REMINDER_HEADER,
                "【Look once more before replying | Internal reminder. Do not respond to or mention it】",
                "【返事の前にもう一度確認｜内部用。返事や話題に出さない】",
            )
            return "\n".join([header, *selected])
    return None


def _normalize_card(block: str) -> str | None:
    values = {}
    for line in block.splitlines():
        match = _LABEL.match(line)
        if match:
            values[_CANONICAL_CARD_LABEL[match[1]]] = match[2].strip()
    if sum(label in values for label in CARD_LABELS) < 3:
        return None
    labels = (*CARD_LABELS, *_EXTRA_LABELS)
    return "\n".join(f"{label}：{values[label]}" for label in labels if label in values)


def split_call_line(card: str) -> tuple[str, str | None]:
    """The five ordinary lines, and what she wrote after 到点叫他 (None if absent)."""

    kept, call = [], None
    for line in card.splitlines():
        match = _LABEL.match(line)
        if match and match[1] == CALL_LABEL:
            call = match[2]
        elif not (match and match[1] in _EXTRA_LABELS):
            kept.append(line)
    return "\n".join(kept), call


def split_calendar_line(card: str) -> str | None:
    """What she wrote after 记进日历 (None if the line is absent)."""

    for line in card.splitlines():
        match = _LABEL.match(line)
        if match and match[1] == CALENDAR_LABEL:
            return match[2]
    return None


def extract_scene_card(text: str) -> tuple[str, str | None, str]:
    full = re.compile(re.escape(SCENE_ENVELOPE_OPEN) + r"(.*?)" + re.escape(SCENE_ENVELOPE_CLOSE), re.S)
    blocks = list(full.finditer(text))
    candidate = blocks[-1][1] if blocks else None
    visible = full.sub("", text)
    status = "multiple" if len(blocks) > 1 else "none"
    had_unclosed = SCENE_ENVELOPE_OPEN in visible
    if had_unclosed:
        # Remove only the marker and immediately following label lines. The
        # rest can be visible prose when an opening card missed its close tag.
        while SCENE_ENVELOPE_OPEN in visible:
            prefix, tail = visible.split(SCENE_ENVELOPE_OPEN, 1)
            lines = tail.lstrip("\r\n").splitlines(keepends=True)
            consumed = []
            while lines and _LABEL.match(lines[0].rstrip("\r\n")):
                consumed.append(lines.pop(0).rstrip("\r\n"))
            if not blocks:
                candidate = "\n".join(consumed)
            visible = prefix + "".join(lines)
        if not blocks:
            status = "unclosed"
    if not blocks and not had_unclosed:
        lines = visible.splitlines()
        for at_start in (True, False):
            selected = []
            while lines and not lines[0].strip():
                lines.pop(0)
            while lines and not lines[-1].strip():
                lines.pop()
            indexes = range(len(lines)) if at_start else range(len(lines) - 1, -1, -1)
            for index in indexes:
                if not _LABEL.match(lines[index]):
                    break
                selected.append(index)
            if len(selected) >= 3:
                candidate = "\n".join(lines[index] for index in sorted(selected))
                lines = [line for index, line in enumerate(lines) if index not in selected]
                status = "untagged"
        visible = "\n".join(lines)
    card = _normalize_card(candidate) if candidate is not None else None
    if blocks and len(blocks) == 1:
        lines = split_call_line(card)[0].splitlines() if card else ()
        status = "ok" if len(lines) == 5 else "partial" if card else "malformed"
    visible = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", visible).strip()
    return visible, card, status


def render_previous_card(card_lines: str, written_at: datetime | str) -> str:
    stamp = datetime.fromisoformat(written_at) if isinstance(written_at, str) else written_at
    hhmm = stamp.astimezone().strftime("%H:%M")
    language = current_reply_language()
    if language == "zh":
        return CARD_INJECTION_TEMPLATE.format(written_hhmm=hhmm, card_lines=card_lines)
    labels = dict(zip(CARD_LABELS, _CARD_LABELS[language]))
    separator = ": " if language == "en" else "："
    localized_lines = []
    for line in card_lines.splitlines():
        match = _LABEL.match(line)
        if match:
            line = f"{labels[_CANONICAL_CARD_LABEL[match[1]]]}{separator}{match[2]}"
        localized_lines.append(line)
    header = localized_text(
        language, "",
        f"【Scene card you wrote last turn | May contain mistakes】\nYou wrote this at {hhmm} for yourself only. "
        "If it disagrees with what the user says this turn or with today’s conversation, use their words and the chat "
        "as your source and correct the new card accordingly.",
        f"【前回自分で書いた場面カード｜間違いがあるかもしれません】\n{hhmm}に自分だけのために残したメモです。"
        "今回相手が言ったことや今日の会話と食い違う場合は、相手の言葉と会話を優先し、今回のカードを事実に合わせて直してください。",
    )
    return "\n".join([header, *localized_lines])


def append_previous_card_reference(messages: list[dict], card_text: str) -> bool:
    """Attach the old note to its completed assistant turn, request-only."""
    if not isinstance(card_text, str) or not card_text.strip():
        return False
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str) and content:
            blocks = [{"type": "text", "text": content}]
        elif isinstance(content, list) and content:
            blocks = deepcopy(content)
        else:
            continue
        blocks.append({"type": "text", "text": card_text})
        message["content"] = blocks
        return True
    return False


class SceneCardStore:
    def __init__(self, history_root):
        self.path = Path(history_root) / "scene_card" / "current_card.json"

    def save(self, card_lines: str, written_at: datetime, source_channel: str = "desktop") -> None:
        temporary = None
        try:
            stamp = written_at.astimezone()
            card_lines, _ = split_call_line(card_lines)
            payload = dict(version=1, card_lines=card_lines, written_at=stamp.isoformat(), memory_day=memory_day_for_timestamp(stamp).isoformat(), source_channel=source_channel)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            temporary.replace(self.path)
        except Exception as exc:
            logger.warning("[场景卡片] 保存失败：{}", type(exc).__name__)
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def load_fresh(self, now: datetime) -> dict | None:
        try:
            if not self.path.exists():
                return None
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            written = datetime.fromisoformat(payload["written_at"]).astimezone()
            current = now.astimezone()
            if payload.get("version") != 1 or not isinstance(payload.get("card_lines"), str):
                raise ValueError("Invalid scene card format")
            age = (current - written).total_seconds()
            if not 0 <= age <= 7200 or payload["memory_day"] != memory_day_for_timestamp(current).isoformat():
                return None
            return payload
        except Exception as exc:
            logger.warning("[场景卡片] 读取失败：{}", type(exc).__name__)
            return None
