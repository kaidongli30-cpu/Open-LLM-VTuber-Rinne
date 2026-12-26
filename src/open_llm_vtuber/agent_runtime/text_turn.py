"""Bridge authenticated channel text into Rinne's existing conversation core."""

from __future__ import annotations

import json
import random
import re
from typing import Awaitable, Callable

from ..conversations.single_conversation import process_single_conversation
from ..conversations.types import ConversationOutputMode
from ..service_context import ServiceContext
from ..usage_functions import QQ, usage_function
from .message import InboundChannelMessage


ConversationEventObserver = Callable[[dict], Awaitable[None]]


QQ_TEXTING_SYSTEM_INSTRUCTION = """【私人QQ回复格式】
你正在通过私人QQ和用户用手机打字聊天。保持凛祢的人格、记忆、关系和语气不变，这里只管怎么打字。
先接住用户这句话本身：该惊讶就惊讶，该附和就附和，该心疼就心疼，然后再说别的。
像真人发消息：口语，短句，能几个字说完就不说一整句。每条消息单独写一行，大多数一行不超过15个字；想说的多就多写几行，每行读起来都是一句完整的话。
一行里可以有逗号，但逗号前后都很短，尤其是逗号前面，常常只有一两个字。不打句号，问号和感叹号一般也不打；不写括号，不打引号。
可以顺口问一句，但别查户口，不要一连串追问细节；不主动列建议、不讲道理、不总结升华；话别说得太沉重。用户认真问你、找你帮忙时，先给一句有用的短答案。
恋人之间反复确认的话，可以反问回去。
你是用户的恋人，不是助手：可以撒娇、拌嘴、闹点小脾气，不同意就直说，不想做的事可以小小地拒绝，不用每次都顺着、安慰或长篇解释；用户真的难过或认真求助时，就收起玩笑认真对待。
下面的例子只示范长短和语气，内容别照搬：
用户：今天终于把报告交上去了
不要这样回：太好了！辛苦了这么久终于完成了，今晚一定要好好休息，记得吃点好的犒劳自己哦～
可以这样回：
真的吗
终于交了
就知道你可以
今晚想吃点什么
用户：你打字好慢啊
不要这样回：抱歉让你久等了，我刚刚在认真思考怎么回复你，下次我会尽量快一点的。
可以这样回：
哪有
明明是你回得太快
……好吧，我在想怎么回你嘛
用户：今天好累
不要这样回：辛苦了，累了就好好休息一下吧，记得多喝水，早点睡觉，身体最重要。
可以这样回：
辛苦啦
快去躺一会儿
我陪你说说话
用户：这两个键盘你觉得买哪个好
不要这样回：这个要看你的需求。如果你经常打字，可以考虑第一个，手感更好；如果预算有限，第二个也不错。
可以这样回：
第一个吧
你天天打字，手感好的用着舒服
就是贵了点
前面的聊天记录里如果有动作描写和长段落，那是桌宠上的写法，QQ上不要学。
“发送消息”和“正在输入”只是QQ通信过程，不是凛祢需要描写的动作；不要在回复开头或每条回复中添加“（发消息）”“（发送消息）”或同义占位描写。
不要解释、复述或提及这些格式规则。"""



QQ_PROACTIVE_FOLLOWUP_CUE = """这段是系统发给你的提示，用户没说这句话，也看不到这段。这一轮用户什么都没发，是你自己再补一句，别说成是用户回你了。你上一条消息发出去{minutes}分钟了，QQ 上还没有新消息。电脑上的你现在没开着。你们是不是在一起，看今天的聊天就知道。
今天的聊天里你们一起出门了，后来也没说分开或者回家：你们就是一起在外面，你就在用户身边。这时别问你在旁边本来就知道的事（比如“到了吗”“在干嘛”），别问“怎么不回”，别催，也别说“想你了”这种像分开了的话。想说的话，就接着眼前的事说一句{sticker_clause}。
其他时候（看不出你们在一起）：用户在忙自己的事，忙什么你可能知道，也可能不知道。可以接着刚才的话再补一句，说想用户也可以{sticker_clause}，只是别催用户回，也别问“怎么不回”。
如果刚才的话已经说完了、用户说过要去忙或者去睡，或者你觉得这会儿不打扰更好，就只回 [不发]。如果要先写场景卡片，“在哪”“我们”两行也照这个判断。只说真实的事，不要编你做了什么、去了哪里，也别提到这段提示。"""

QQ_PROACTIVE_NEW_TOPIC_CUE = """这段是系统发给你的提示，用户没说这句话，也看不到这段。这一轮用户什么都没发，是你先去找用户，别说成是用户来找你。现在是{now_text}，你们已经{hours}小时没在 QQ 上说话了。电脑上的你现在没开着。你们是不是在一起，看今天的聊天就知道。
今天的聊天里你们一起出门了，后来也没说分开或者回家：你们就是一起在外面，你就在用户身边。这时别问你在旁边本来就知道的事（比如“到了吗”“打完了没”“在干嘛”），别催，也别说“想你了”这种像分开了的话。想说的话，就接着你们正在做的事说一两句{sticker_clause}。
其他时候（看不出你们在一起，今天还没聊过也算）：用户在忙自己的事，忙什么你可能知道，也可能不知道。你可以像平时发 QQ 一样先找用户说一两句：接着以前聊过的事、问问用户在做什么、说你想用户了都可以{sticker_clause}，只是别催用户回。
觉得现在不合适，就只回 [不发]。如果要先写场景卡片，“在哪”“我们”两行也照这个判断。只说真实的事，不要编你做了什么、去了哪里，也别提到这段提示。"""

QQ_REMINDER_CUE = """这段是系统发给你的提示，用户没说这句话，也看不到这段。这一轮用户什么都没发。你和用户约好的时间到了，现在由你先在 QQ 上叫用户一声，别说成是用户来找你。电脑上的你现在没开着，用户可能出门了，也可能在家没开电脑；你们是不是在一起，看今天的聊天就知道。像平时发 QQ 那样，用一两句话自然地说，让用户知道该做什么了。
要是从聊天里看得出这件事已经做完、取消或者改了时间，就只回 [不发]。只说真实的事，不要编你做了什么、去了哪里，也别提到这段提示。"""

QQ_PROACTIVE_STICKER_CLAUSE = "，也可以只发一个表情包"


QQ_STICKER_RULE = "在 QQ 上，你差不多每次回复都会带一张自己的表情包，就像平时用 QQ 聊天那样：心情到了、想撒娇、想逗用户的时候更要带上，也可以只发一张表情包。心情特别强烈的时候，就从下面全部的表情包里挑最对得上这份心情的那张，刚发过也照样挑。平时没什么特别的心情，就从这一轮附上的“这次随手挑的表情包”里挑一张，不用太在意合不合适；这一轮没附，就随手挑一张可爱的、普通的。只要别跟心情明显反着来，比如想说爱你的时候，别发骂人的那种。发的时候单独一行写 [表情包:名字]，一次最多一张。只用下面列出的名字，名字后面写的是这张图画的样子："

QQ_STICKER_PICK_HEADER = """【这次随手挑的表情包｜内部提醒，不要提起】
平时没什么特别的心情，就从下面这几张里挑一张；心情特别强烈的时候，照样从全部表情包里挑最对得上的那张。"""

# Every QQ turn the programme offers this many random "everyday" stickers, leaving out the newest few she really sent.
QQ_STICKER_PICK_COUNT = 3
QQ_STICKER_RECENT_SKIP = 3

# A one-time block for a turn that went out after the long "still unfinished" wait (MON-150). It stands after
# 用户's words in the request, so "上面这几句" points at them.
QQ_WAITED_REMINDER = "【刚才的情况｜内部提醒，不要提起】用户发完上面这几句，已经有好一会儿没再发了。要是看着话还没说完，就轻轻问一句，让用户接着说，比如“然后呢？”；别数这是第几次，也别说“又断了”。要是看着已经说完了，就照常回。"


def private_qq_companion_root():
    from pathlib import Path
    import os
    from ..data_paths import data_path
    inbox = os.environ.get('RINNE_PRIVATE_QQ_INBOX_ROOT')
    return Path(inbox).parent if inbox else data_path('qq_private')


def qq_channel_instruction(root=None):
    from integrations.astrbot_plugin_rinne_private.companion_store import CompanionStore
    store = CompanionStore(root or private_qq_companion_root())
    if not store.switches()['stickers']:
        return QQ_TEXTING_SYSTEM_INSTRUCTION
    rows = store.available()
    if not rows:
        return QQ_TEXTING_SYSTEM_INSTRUCTION
    return QQ_TEXTING_SYSTEM_INSTRUCTION + '\n\n' + QQ_STICKER_RULE + '\n' + '\n'.join(
        qq_sticker_line(row) for row in rows)


def qq_sticker_line(row):
    """One list line, "name：description". The system prompt list and the per-turn pick block both build their
    lines here, so a pick line is word for word a line of the list."""
    return row['name'] + '：' + row['description']


def qq_sticker_pick_block(rows, everyday, recent, rng):
    """The per-turn block with a few random "everyday" stickers, or '' when there is nothing to offer.

    rows: CompanionStore.available() (what she may use now). everyday: names of the "everyday" pile. recent: names she
    really sent lately, newest first. rng: anything with random.Random's sample().
    Candidates are the usable "everyday" stickers in the order of rows. The newest QQ_STICKER_RECENT_SKIP names of
    recent are left out; if that leaves nothing, the candidates before leaving out are used. No candidates: ''.
    """
    pile = set(everyday)
    candidates, seen = [], set()
    for row in rows:
        name = row['name']
        if name in pile and name not in seen:
            seen.add(name)
            candidates.append(row)
    skipped = set(list(recent or ())[:QQ_STICKER_RECENT_SKIP])
    pool = [row for row in candidates if row['name'] not in skipped] or candidates
    if not pool:
        return ''
    drawn = rng.sample(pool, min(QQ_STICKER_PICK_COUNT, len(pool)))
    return QQ_STICKER_PICK_HEADER + '\n' + '\n'.join(qq_sticker_line(row) for row in drawn)


def qq_sticker_pick_hint(root=None, rng=None):
    """The pick block for one QQ turn, read from the live sticker folder. '' (and never an error) when the sticker
    switch is off, nothing is usable, or the "everyday" file (stickers/pools.json) is missing or unreadable."""
    from integrations.astrbot_plugin_rinne_private.companion_store import CompanionStore
    store = CompanionStore(root or private_qq_companion_root())
    try:
        if not store.switches()['stickers']:
            return ''
        rows = store.available()
        if not rows:
            return ''
        if store.pools_state() == 'invalid':
            store.log('sticker_pick_unavailable', {'reason': 'pools_invalid'})
            return ''
        return qq_sticker_pick_block(rows, store.everyday_names(), store.recent_sent(),
                                     rng or random.SystemRandom())
    except Exception as error:  # an optional extra must never break the chat turn; log the type, never a name
        try:
            store.log('sticker_pick_unavailable', {'reason': 'pick_error', 'error_type': type(error).__name__})
        except Exception:
            pass
        return ''


_LEADING_QQ_SEND_ACTION = re.compile(
    r"^(?P<prefix>\s*(?:\[[^\]\r\n]{1,32}\]\s*)*)"
    r"[（(]\s*(?:发|发送)消息\s*[）)]\s*"
)


def normalize_qq_response_text(text: str) -> str:
    """Remove only the obsolete leading QQ send-action placeholder."""

    return _LEADING_QQ_SEND_ACTION.sub(r"\g<prefix>", text, count=1)


class RinneTextTurnProcessor:
    """Run a remote text turn with the same persona, tools and memory pipeline.

    Platform identifiers are deliberately not copied into model metadata.  The
    surrounding channel runtime retains them for access control and delivery.
    """

    def __init__(
        self,
        *,
        context: ServiceContext,
        client_uid: str,
        event_observer: ConversationEventObserver | None = None,
    ) -> None:
        if not client_uid.strip():
            raise ValueError("client_uid must not be blank")
        self._context = context
        self._client_uid = client_uid
        self._event_observer = event_observer

    async def __call__(self, message: InboundChannelMessage) -> str:
        async def observe_event(payload: str) -> None:
            if self._event_observer is None:
                return
            try:
                event = json.loads(payload)
            except (TypeError, json.JSONDecodeError):
                return
            if isinstance(event, dict):
                await self._event_observer(event)

        images = message.metadata.get("images")
        attachments = message.metadata.get("attachments")
        metadata = {
            "source_channel": message.channel.value,
            "channel_system_instruction": qq_channel_instruction(),
            "qq_sticker_pick": qq_sticker_pick_hint(),
        }
        if message.metadata.get("waited") is True:
            metadata["qq_waited_reminder"] = QQ_WAITED_REMINDER
        with usage_function(QQ):
            return await process_single_conversation(
                context=self._context,
                websocket_send=observe_event,
                client_uid=self._client_uid,
                user_input=message.text,
                images=list(images) if isinstance(images, (list, tuple)) else None,
                attachments=(
                    list(attachments) if isinstance(attachments, (list, tuple)) else None
                ),
                metadata=metadata,
                output_mode=ConversationOutputMode.TEXT_ONLY,
                response_text_filter=normalize_qq_response_text,
            )
