"""v56 port: only reachable code; prompts/rules retained from MON-139 evidence."""

import json

from functools import partial

from ..prompt_locale import localized_text
from .locale import MEDIA, QQ_MARKER, old_reply_heading, target_intro
from .prepare import stamp


def content(m):
    c = m.get("content", "")
    return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)


def hasmedia(m):
    return bool(m.get("attachments")) or bool(MEDIA.search(content(m)))


def clean(c, x, language="zh"):
    t = partial(localized_text, language)

    def mark(m):
        return (
            t("【当前目标文件】", "【Target file】", "【対象ファイル】")
            if x["name"] in m.group()
            else t(
                "【同消息中的其他文件，不是本次目标】",
                "【Other file in this message, outside the target】",
                "【同じメッセージの対象外ファイル】",
            )
        )

    c = MEDIA.sub(mark, c)
    c = QQ_MARKER.sub("", c)
    return c.strip()


def focus(x, history, language="zh"):
    t = partial(localized_text, language)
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
            before.insert(0, clean(content(m), x, language)[:400])
        elif m.get("role") == "ai":
            prior_ai.insert(0, clean(content(m), x, language)[:400])
        # Do not carry descriptions of an earlier picture forward.
    for k in range(idx + 1, min(len(data), idx + 4)):
        m = data[k]
        a, b = stamp(data[k - 1].get("timestamp")), stamp(m.get("timestamp"))
        if a is not None and b is not None and abs(b - a) > 3600:
            break
        if hasmedia(m):
            break
        if m.get("role") == "human":
            after.append(clean(content(m), x, language)[:400])
        elif m.get("role") == "ai" and not ai:
            ai.append(clean(content(m), x, language)[:600])
    attachments = [
        a for a in target.get("attachments", []) if a.get("kind") in ("image", "video")
    ]
    position = next(
        (i + 1 for i, a in enumerate(attachments) if a.get("file_id") == x["file_id"]),
        None,
    )
    result = {
        "target_message": clean(content(target), x, language)[:1200],
        "target_position": position,
        "attachments_in_message": len(attachments),
        "before_user": before[-2:],
        "after_user": after[:1],
        "unverified_old_reply": ai,
        "prior_background_reply": prior_ai,
    }
    text, target_heading = target_intro(x["kind"], language).rsplit("\n", 2)[:2]
    text += "\n"
    if len(attachments) > 1:
        text += t(
            f"同条消息共{len(attachments)}份媒体，当前为第{position}份；同消息其他文件未提供，不能猜其内容。\n",
            f"This message has {len(attachments)} media files. The target is attachment {position}. The others are not attached here and their contents must not be guessed.\n",
            f"同じメッセージのメディアは全{len(attachments)}件で、対象は{position}件目です。ほかのファイルはここに添付されていないため、中身を推測しません。\n",
        )
    text += target_heading + "\n" + result["target_message"]
    if result["before_user"]:
        text += t(
            "\n【前面的用户说明，可能只是话题背景】\n",
            "\n【Earlier user remarks, possibly only topic background】\n",
            "\n【先のユーザー説明。話題の背景だけの場合あり】\n",
        ) + "\n".join(result["before_user"])
    if prior_ai:
        text += t(
            "\n【前文助手背景说明，只用于判断正在谈论的地点或项目，不是本文件的画面描述】\n",
            "\n【Earlier assistant background, only for identifying the place or project under discussion, not a description of this file】\n",
            "\n【先のアシスタントの背景説明。話題の場所や企画の確認だけに使い、このファイルの画像描写としては扱わない】\n",
        ) + "\n".join(prior_ai[-2:])
    if result["after_user"]:
        text += t(
            "\n【后面的用户补充，尚未发送下一份文件】\n",
            "\n【User's follow-up before sending the next file】\n",
            "\n【次のファイルを送る前のユーザーの補足】\n",
        ) + "\n".join(result["after_user"])
    if ai:
        text += "\n" + old_reply_heading(language) + "\n" + ai[0]
    return result, text
