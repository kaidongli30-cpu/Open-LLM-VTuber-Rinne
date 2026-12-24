"""What Rinne is told when an agreed time arrives."""

from __future__ import annotations

from datetime import datetime

# Registered in ``official_route.program_text``: fixed text, nobody's own words.
REMINDER_TURN_TEXT = "（你和 用户 约好的时间到了，现在由你先开口叫他。像平时在他身边那样，用一两句话自然地说，让他知道该做什么了。要是从聊天里看得出这件事已经做完、取消或者改了时间，就顺着现在的情况随口说一句，别硬催。）"
LATE_AFTER_SECONDS = 180

# The sixth line of her private scene card (``card.with_call_line``).
CARD_CALL_LINE = "到点叫他：你要主动开口叫用户的时间。用户让你到时候叫他、你答应了叫他，或者用户说了自己几点要去做什么（哪怕是取快递、发邮件这种小事，哪怕他没开口让你叫），都记下来；一件写成“月-日 时:分 做什么”，几件用“；”隔开，说的是多少分钟以后就换算成几点几分。上课、看电影、赶车这种要准备或者要走路过去的，还有几点之前要做完的，都写提前一点的时间，再把开始的时间写在后面，比如“03-08 14:20 出门看电影（15:00开场）”。只是提到的时间不写：场次、车次、营业时间、还在挑的、别人的安排、做一件事要花多久。没说几点的不写。写日期前对一下：{days}。你现在记着的是：{kept}。还没到的照抄；已经做完、不去了、不用叫了就去掉，改了时间就改掉。一件都没有就写“没有”。"
CARD_CALL_NONE = "没有"


def turn_text(items: list, now: datetime, opening: str = REMINDER_TURN_TEXT) -> str:
    lines = [opening]
    for item in items:
        day = "" if item.made_at.date() == item.due.date() else f"{item.made_at:%m月%d日}"
        what = f"，{item.what}" if item.what else ""
        lines.append(f"约的时间：{item.due:%H:%M}{what}。{day}当时你们说的：\n{item.words}")
        late = int((now - item.due).total_seconds())
        if late >= LATE_AFTER_SECONDS:
            lines.append(f"（现在已经晚了 {late // 60} 分钟。）")
    return "\n".join(lines)
