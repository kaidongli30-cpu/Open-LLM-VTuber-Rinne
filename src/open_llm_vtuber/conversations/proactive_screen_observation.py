"""One-turn grounding rules for proactive desktop screen observations."""

from __future__ import annotations

from typing import Any, Iterable

from ..prompt_locale import localized_text


PROACTIVE_SCREEN_OBSERVATION_INSTRUCTION = """【主动观察｜仅本轮】
直接查看本轮屏幕图像，结合最近对话理解用户此刻正在做什么，再像平常陪伴用户那样自然说一两句；不要说明观察或分析过程，也不要复述整段屏幕内容。只提与当前情境直接相关且确实看清的内容，不得主动逐字朗读，看不清就不猜。如果最近对话的话题与屏幕完全无关，忽略屏幕并自然接续原话题，不要借屏幕另起话题。"""

PROACTIVE_SCREEN_OBSERVATION_INSTRUCTION_EN = """[Proactive observation | This turn only]
Look at the screen image for this turn and use the recent conversation to understand what the user is doing. Say one or two natural sentences in the way you usually keep them company. Don't describe the observation or analysis or repeat everything on the screen. Mention only what you can clearly see and what is directly relevant to this moment. Don't start reading text aloud verbatim, and don't guess at anything unclear. If the recent conversation has nothing to do with the screen, ignore the screen and naturally continue the same conversation. Don't use the screen as a reason to start a new topic."""

PROACTIVE_SCREEN_OBSERVATION_INSTRUCTION_JA = """【自発的な観察｜今回のみ】
今回の画面画像を直接見て、最近の会話と合わせてユーザーが今何をしているかをつかみ、普段そばで話すときのように自然に一、二文だけ声をかけてください。観察や分析の過程を説明したり、画面全体の内容を言い直したりしないでください。今の状況に直接関わり、はっきり読み取れたものだけに触れてください。自分から一字ずつ読み上げたり、見えないところを推測したりしないでください。最近の話題が画面とまったく関係なければ、画面は気にせず、元の話題を自然に続けてください。画面をきっかけに別の話題を持ち出さないでください。"""


def get_proactive_screen_observation_instruction(
    images: Iterable[dict[str, Any]] | None,
    *,
    proactive_speak: bool,
    language: object = "zh",
) -> str:
    """Return the final system reminder only for proactive screen captures."""

    if not proactive_speak:
        return ""
    for image in images or ():
        if isinstance(image, dict) and image.get("source") == "screen":
            return localized_text(
                language,
                PROACTIVE_SCREEN_OBSERVATION_INSTRUCTION,
                PROACTIVE_SCREEN_OBSERVATION_INSTRUCTION_EN,
                PROACTIVE_SCREEN_OBSERVATION_INSTRUCTION_JA,
            )
    return ""


__all__ = [
    "PROACTIVE_SCREEN_OBSERVATION_INSTRUCTION",
    "get_proactive_screen_observation_instruction",
]
