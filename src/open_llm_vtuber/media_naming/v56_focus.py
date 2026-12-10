"""v56 port: only reachable code; prompts/rules retained from MON-139 evidence."""

import json
import re

from .prepare import stamp

MEDIA = re.compile(r"\[(?:图片|视频|文件)[:：][^\]]+\]")


def content(m):
    c = m.get("content", "")
    return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)


def hasmedia(m):
    return bool(m.get("attachments")) or bool(MEDIA.search(content(m)))


def clean(c, x):
    def mark(m):
        return (
            "【当前目标文件】"
            if x["name"] in m.group()
            else "【同消息中的其他文件，不是本次目标】"
        )

    c = MEDIA.sub(mark, c)
    c = re.sub(r"\[QQ消息\s+\d+/\d+\]", "", c)
    return c.strip()


def focus(x, history):
    data = history
    idx = x["index"]
    target = data[idx]
    before = []
    after = []
    ai = []
    prior_ai = []
    for k in range(idx - 1, max(-1, idx - 5), -1):
        m = data[k]
        a, b = stamp(m.get("timestamp")), stamp(data[k + 1].get("timestamp"))
        if a is not None and b is not None and abs(b - a) > 3600:
            break
        if hasmedia(m):
            break
        if m.get("role") == "human":
            before.insert(0, clean(content(m), x)[:400])
        elif m.get("role") == "ai":
            prior_ai.insert(0, clean(content(m), x)[:400])
        # Do not carry descriptions of an earlier picture forward.
    for k in range(idx + 1, min(len(data), idx + 4)):
        m = data[k]
        a, b = stamp(data[k - 1].get("timestamp")), stamp(m.get("timestamp"))
        if a is not None and b is not None and abs(b - a) > 3600:
            break
        if hasmedia(m):
            break
        if m.get("role") == "human":
            after.append(clean(content(m), x)[:400])
        elif m.get("role") == "ai" and not ai:
            ai.append(clean(content(m), x)[:600])
    attachments = [
        a for a in target.get("attachments", []) if a.get("kind") in ("image", "video")
    ]
    position = next(
        (i + 1 for i, a in enumerate(attachments) if a.get("file_id") == x["file_id"]),
        None,
    )
    result = {
        "target_message": clean(content(target), x)[:1200],
        "target_position": position,
        "attachments_in_message": len(attachments),
        "before_user": before[-2:],
        "after_user": after[:1],
        "unverified_old_reply": ai,
        "prior_background_reply": prior_ai,
    }
    text = (
        "【当前目标】"
        + ("一张照片" if x["kind"] == "image" else "一段视频")
        + "。只命名实际附带的当前画面，不命名整段聊天。\n"
    )
    if len(attachments) > 1:
        text += f"同条消息共{len(attachments)}份媒体，当前为第{position}份；同消息其他文件未提供，不能猜其内容。\n"
    text += "【用户发送本文件时的话】\n" + result["target_message"]
    if result["before_user"]:
        text += "\n【前面的用户说明，可能只是话题背景】\n" + "\n".join(
            result["before_user"]
        )
    if prior_ai:
        text += (
            "\n【前文助手背景说明，只用于判断正在谈论的地点或项目，不是本文件的画面描述】\n"
            + "\n".join(prior_ai[-2:])
        )
    if result["after_user"]:
        text += "\n【后面的用户补充，尚未发送下一份文件】\n" + "\n".join(
            result["after_user"]
        )
    if ai:
        text += "\n【旧助手回复，未经核实；与画面冲突就忽略】\n" + ai[0]
    return result, text
