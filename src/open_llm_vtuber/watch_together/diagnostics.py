"""One small, explicit Gemini check and safe statuses for desktop notices."""

import asyncio
import re

from ..prompt_locale import localized_text

from .perception import GeminiError

CHECK_TIMEOUT_SECONDS = 8
CHECK_MAX_OUTPUT_TOKENS = 16

_FAILURE_STATUS = {
    "missing_api_key": "missing_key",
    "invalid_api_key": "invalid_key",
    "invalid_base_url": "invalid_url",
    "invalid_model": "model_missing",
    "connection_error": "unreachable",
    "timeout": "timeout",
    "http_401": "invalid_key",
    "http_402": "quota",
    "http_403": "invalid_key",
    "http_404": "model_missing",
    "http_429": "rate_limit",
    "proxy_failed": "proxy_failed",
}


def gemini_failure_status(code: str) -> str:
    if code in _FAILURE_STATUS:
        return _FAILURE_STATUS[code]
    return code if re.fullmatch(r"http_[1-5][0-9]{2}", code) else "error"


async def check_gemini(gemini, model: str) -> str:
    """Make at most one text request. A token-limit reply also proves access."""

    try:
        await asyncio.wait_for(
            gemini.generate(
                model, [{"text": "Reply with OK."}], max_output_tokens=CHECK_MAX_OUTPUT_TOKENS
            ),
            timeout=CHECK_TIMEOUT_SECONDS,
        )
    except GeminiError as exc:
        if exc.code != "finish_MAX_TOKENS":
            return gemini_failure_status(exc.code)
    except asyncio.TimeoutError:
        return "timeout"
    return "ok"


_LEGACY_REASONS = {
    "missing_key": (
        "钥匙没填，请在设置里填写这个服务地址对应的钥匙。",
        "No key is set. Enter the key for this service address in Settings.",
        "キーが未入力です。設定でこのサービスのアドレスに対応するキーを入力してください。",
    ),
    "invalid_key": ("请检查钥匙和使用权限。", "Check the key and access permissions.", "キーと利用権限を確認してください。"),
    "invalid_url": ("请检查设置里的服务地址。", "Check the service address in Settings.", "設定でサービスのアドレスを確認してください。"),
    "model_missing": ("请检查地址和型号。", "Check the address and model.", "アドレスとモデル名を確認してください。"),
    "quota": ("请检查账户余额。", "Check the account balance.", "アカウントの残高を確認してください。"),
    "rate_limit": ("请求被限流了，请等一会儿再试。", "Rate limited. Try again shortly.", "リクエストが制限されています。しばらくしてからお試しください。"),
    "unreachable": ("连不上，请检查地址和网络。", "Could not connect. Check the address and network.", "接続できません。アドレスとネット接続を確認してください。"),
    "timeout": ("连接超时，请稍后再试。", "The connection timed out. Try again shortly.", "接続がタイムアウトしました。しばらくしてからお試しください。"),
    "proxy_failed": ("视频片段读取失败，请检查文件和播放器。", "Could not read the clip. Check the file and player.", "映像を読み込めません。ファイルとプレーヤーを確認してください。"),
    "error": ("服务没有返回可用结果，请稍后再试。", "No usable response. Try again shortly.", "使える応答がありませんでした。しばらくしてからお試しください。"),
}


def watch_notice(phase: str, status: str, *, modern: bool, language: object) -> dict:
    if modern:
        return {"type": "watch-together-notice", "phase": phase, "status": status}
    title = (
        ("陪看还没开始。", "Watch together did not start. ", "一緒に視聴を開始できませんでした。")
        if phase == "start"
        else ("陪看暂时看不到画面。", "Watch together cannot see the video. ", "視聴中の映像を確認できません。")
    )
    reason = _LEGACY_REASONS.get(status, _LEGACY_REASONS["error"])
    if re.fullmatch(r"http_[1-5][0-9]{2}", status):
        code = status[5:]
        reason = (f"服务返回 HTTP {code}。", f"The service returned HTTP {code}.", f"サービスが HTTP {code} を返しました。")
    # This existing desktop message renders a toast even in clients without a watch notice handler.
    return {
        "type": "group-operation-result", "success": False,
        "message": localized_text(language, *title) + localized_text(language, *reason),
    }
