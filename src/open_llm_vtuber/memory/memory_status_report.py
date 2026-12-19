"""Translate memory task results without depending on a model or a worker."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from functools import partial
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from loguru import logger

from ..official_route.record_storage import process_lock
from ..prompt_locale import format_memory_date, localized_text
from ..reply_language import normalize_reply_language
from .provider_message import refusal_kind, scrub_provider_text


RECORD_HINT = "详情在 logs 文件夹的「记忆整理记录.txt」最上面一段。"
UNKNOWN = "整理时程序出了意外，没能完成，下次开机会自己再试（出错的细节记在 logs 文件夹的日志里）"
# Where the client keeps the model of each memory job (settings > models and keys).
MODEL_SETTINGS = "「设置 › 模型与密钥 › 高级 › 记忆系统模型」"
KEY_SETTINGS = "「设置 › 模型与密钥」"
DEFAULT_STEPS = {
    "write_diary": "写日记",
    "diary": "日记压缩",
    "events": "整理事件卡",
    "layer2": "更新个人背景",
    "weekly": "写周记",
    "monthly": "写月记",
}
# Failures that never use up one of the three tries: nothing was wrong with the
# old background itself, and the request was refused before anything was written.
NON_COUNTING_CATEGORIES = frozenset(
    {
        "model_name",
        "key",
        "settings",
        "balance",
        "network",
        "service",
        "storage",
        "request",
        "too_long",
        "diary_missing",
    }
)
# Failures that usually go away without the reader changing any setting (money added,
# connection back, service calmer): every start asks again, not only the first of a day.
RETRY_AT_EVERY_START = frozenset({"balance", "network", "service"})
# Codes of a model that stopped at its output limit with only part of an answer: the
# second layer's v2 pipeline, its older tool-call path and the diary compaction. The
# local Ollama event writer's own code is not among them; that path keeps its wording.
TRUNCATED_CODES = ("v2_output_truncated", "provider_output_truncated")


def transition_success_text(language="zh"):
    return localized_text(
        language,
        "旧的个人背景已经接到新版，以后每天照新规矩整理。",
        "The previous personal background was migrated and will now be updated daily using the new format.",
        "以前の個人背景を新しい形式に移行しました。これからは新しい方式で毎日更新します。",
    )


def _is_connection_failure(code, error_type, status):
    return (
        status == 408
        or code.split(":", 1)[0]
        in {"provider_connection_error", "provider_connection_failed"}
        or bool(
            {code, error_type}
            & {
                "TimeoutError",
                "Timeout",
                "ReadTimeout",
                "ConnectTimeout",
                "URLError",
                "ConnectionError",
                "ProxyError",
                "ConnectionRefusedError",
                "ConnectionResetError",
            }
        )
    )


# 4xx answers that refuse the request itself (the model name, the address, the content).
_REFUSED = (400, 404, 405, 410, 422)


def provider_words(exception):
    """The service's own sentence about the error, key-free, or an empty string."""

    cause = getattr(exception, "memory_model_error", None) or exception
    return scrub_provider_text(getattr(cause, "provider_message", "") or "")


def transition_failure_category(exception):
    cause = getattr(exception, "memory_model_error", None) or exception
    raw = str(cause)
    status = _http_status(raw, cause)
    error_type = type(cause).__name__
    code = _error_code(raw, error_type)
    if status == 402:
        return "balance"
    if (
        status in (401, 403)
        or code in {"api_key_missing", "missing_openai_api_key"}
        or raw == "Selected cloud provider has no usable API key"
    ):
        return "key"
    if code == "v1_transition_deepseek_required":
        return "settings"
    if status == 413:
        return "too_long"
    if status in _REFUSED:
        return refusal_kind(status, provider_words(exception))
    if isinstance(cause, (ConnectionError, TimeoutError)) or _is_connection_failure(
        code, error_type, status
    ):
        return "network"
    if status == 429 or (status is not None and status >= 500):
        return "service"
    # The model already wrote (and was paid for) an answer that did not fit.
    if code.startswith("v2_output_truncated"):
        return "truncated"
    if code in {"diary_missing", "diary_missing_or_empty"}:
        return "diary_missing"
    if code.startswith("v1_transition_archive_") or isinstance(cause, OSError):
        return "storage"
    if code == "v1_transition_source_changed":
        return "changed"
    # The model answered, but what it wrote did not pass the checks.
    if code.startswith(("v1_transition_", "v2_")):
        return "rejected"
    return "unknown"


def _their_words(message, lead=None, *, language="zh"):
    words = scrub_provider_text(message, 80)
    if not words:
        return ""
    lead = lead or localized_text(language, "它的原话", "provider's exact words", "サービスの原文")
    return localized_text(language, f"（{lead}：{words}）", f" ({lead}: {words})", f"（{lead}：{words}）")


def _change_model(source, change):
    """Where the reader changes the personal background's model name, and how.

    The settings page only has a row for it when the reader filled the job's own
    model in (``source`` "custom"); otherwise the name sits in the settings file.
    """

    if source == "custom":
        return f"到{MODEL_SETTINGS}里，把「个人背景」的「模型名称」{change}"
    return f"把设置文件 conf.yaml 里 layer2_memory_generation 下面的 model 一行{change}"


def transition_texts(category, transition="retry", model="", message="", source="", *, language="zh"):
    """What happened and what to do, for the old-to-new personal background step.

    Returns ``(reason, action)``. Whether the failure used up a try is part of the
    action, because that is what the reader wants to know next.
    """

    language = normalize_reply_language(language)
    if language != "zh":
        return _localized_transition_texts(category, transition, model, message, source, language)
    if transition == "stopped":
        return "个人背景连着 3 次没接上新版，先停下了", "更新到新版后会自动再试"
    saved = "保存后重新打开凛祢就会再试，不算次数"
    words = _their_words(message)
    model = " ".join(str(model or "").split())[:60]
    if category == "model_name":
        return (
            f"DeepSeek 说没有“{model}”这个模型"
            if model
            else "DeepSeek 说设置里写的模型名不对",
            f"{_change_model(source, '改成 deepseek-flash')}，{saved}",
        )
    if category == "key":
        return (
            "DeepSeek 不认设置里的密钥，或者还没填密钥",
            f"到{KEY_SETTINGS}里检查 DeepSeek 密钥（在「记忆系统模型」里给个人背景单独填过密钥的，也看一下那里），{saved}",
        )
    if category == "settings":
        return (
            "个人背景现在只能用 DeepSeek 整理，设置里用的是别的服务",
            (
                f"到{MODEL_SETTINGS}里把「个人背景」改成 DeepSeek 的地址，或者清空那一行，{saved}"
                if source == "custom"
                else f"把设置文件 conf.yaml 里 layer2_memory_generation 下面的 provider_config_name 一行改成 deepseek_llm，{saved}"
            ),
        )
    if category == "balance":
        return "DeepSeek 说账户余额不够了", "充值后重新打开凛祢就会再试，不算次数"
    if category == "network":
        return (
            "连不上 DeepSeek（网络或代理的问题）",
            "检查一下网络和代理，重新打开凛祢就会再试，不算次数",
        )
    if category == "service":
        return (
            "DeepSeek 那边暂时太忙",
            "过一会儿重新打开凛祢就会再试，不算次数",
        )
    if category == "truncated":
        return "DeepSeek 这次没把结果写完整", "这次算一次机会，明天会再试"
    if category == "storage":
        return (
            "读取或保存个人背景文件时出了问题",
            "看看磁盘有没有写满、文件有没有被别的程序占着，明天会自动再试，不算次数",
        )
    if category == "diary_missing":
        return "那天的日记没写出来", "日记写好后明天会自动再试，不算次数"
    if category == "content":
        return f"DeepSeek 拒收了这次要整理的内容{words}", "这次算一次机会，明天会再试"
    if category == "too_long":
        return (
            f"要整理的内容超过了这个模型一次能读的长度{words}",
            f"{_change_model(source, '换成一个能读更长内容的模型')}，{saved}",
        )
    if category == "request":
        return (
            f"DeepSeek 拒绝了这次请求{words}",
            "如果是设置写错了，改好后重新打开凛祢就会再试，不算次数；没改的话明天也会再试",
        )
    if category == "changed":
        return (
            "整理的时候个人背景或日记被改动了，这次的结果没用上",
            "这次算一次机会，明天会再试",
        )
    if category == "rejected":
        return "模型这次写出来的结果不合格，没用上", "明天会再试"
    words = _their_words(message, "错误提示")
    return (
        f"整理时程序出了意外{words}",
        "这次算一次机会，明天会再试；出错的细节记在 logs 文件夹的日志里",
    )


def _localized_transition_texts(category, transition, model, message, source, language):
    text = partial(localized_text, language, "")
    if transition == "stopped":
        return (
            text("The personal background could not migrate after three attempts, so migration is paused",
                 "個人背景の移行は3回続けて完了できなかったため、一時停止しました"),
            text("Rinne will automatically try again after an app update", "アプリを更新すると自動で再試行します"),
        )
    saved = text("Save and reopen Rinne to retry without using an attempt",
                 "保存して凜祢を開き直すと、試行回数を消費せず再試行します")
    retry = text("This uses one attempt. Rinne will try again tomorrow",
                 "今回で1回分を消費しました。明日再試行します")
    words = _their_words(message, language=language)
    model = " ".join(str(model or "").split())[:60]
    models = text("Settings › Models and keys › Advanced › Memory system models",
                  "設定 › モデルとキー › 詳細 › 記憶システムのモデル")
    keys = text("Settings › Models and keys", "設定 › モデルとキー")

    def change_model(en_value, ja_value):
        if source == "custom":
            return text(f"In {models}, set the personal background model to {en_value}",
                        f"{models}で、個人背景のモデル名を{ja_value}に変えてください")
        return text(f"In conf.yaml, set layer2_memory_generation.model to {en_value}",
                    f"conf.yaml の layer2_memory_generation.model を{ja_value}に変えてください")

    if category == "model_name":
        reason = (
            text(f"DeepSeek says it does not have a model called \"{model}\"",
                 f"DeepSeek によると「{model}」というモデルはありません")
            if model else text("DeepSeek says the configured model name is invalid", "DeepSeek が設定されたモデル名を認識できません")
        )
        return reason, f"{change_model('deepseek-flash', 'deepseek-flash')}。{saved}" if language == "ja" else f"{change_model('deepseek-flash', 'deepseek-flash')}. {saved}"
    if category == "key":
        return (
            text("DeepSeek does not recognize the configured API key, or no key was set",
                 "DeepSeek が設定されたAPIキーを認識できないか、キーが未設定です"),
            text(f"Check the DeepSeek key in {keys}. Also check any key set just for personal background under Memory system models. {saved}",
                 f"{keys}で DeepSeek のキーを確認してください。記憶システムのモデルで個人背景専用のキーを設定した場合は、そちらも確認してください。{saved}"),
        )
    if category == "settings":
        action = (
            text(f"In {models}, set the personal background endpoint to DeepSeek or clear that row. {saved}",
                 f"{models}で、個人背景の接続先を DeepSeek に変更するか、その欄を空にしてください。{saved}")
            if source == "custom" else
            text(f"In conf.yaml, set layer2_memory_generation.provider_config_name to deepseek_llm. {saved}",
                 f"conf.yaml の layer2_memory_generation.provider_config_name を deepseek_llm に変更してください。{saved}")
        )
        return text("Personal background currently requires DeepSeek, but another service is configured",
                    "現在、個人背景には DeepSeek が必要ですが、別のサービスが設定されています"), action
    if category == "balance":
        return text("DeepSeek reports an insufficient balance", "DeepSeek の残高が不足しています"), text(
            "Add credit and reopen Rinne to retry without using an attempt", "残高を追加して凜祢を開き直すと、試行回数を消費せず再試行します")
    if category == "network":
        return text("Could not connect to DeepSeek (network or proxy issue)", "DeepSeek に接続できません（ネットワークまたはプロキシの問題）"), text(
            "Check the network and proxy, then reopen Rinne to retry without using an attempt",
            "ネットワークとプロキシを確認して凜祢を開き直すと、試行回数を消費せず再試行します")
    if category == "service":
        return text("DeepSeek is temporarily busy", "DeepSeek が一時的に混雑しています"), text(
            "Wait a little and reopen Rinne to retry without using an attempt", "少し待って凜祢を開き直すと、試行回数を消費せず再試行します")
    if category == "truncated":
        return text("DeepSeek did not finish writing the result", "DeepSeek が結果を書き切れませんでした"), retry
    if category == "storage":
        return text("The personal background file could not be read or saved", "個人背景ファイルの読み込み、または保存に失敗しました"), text(
            "Check for a full disk or a file in use. Rinne will retry tomorrow without using an attempt",
            "ディスク容量と、別のプログラムがファイルを使用していないか確認してください。試行回数を消費せず明日再試行します")
    if category == "diary_missing":
        return text("No diary was written for that day", "その日の日記が作成されていません"), text(
            "Once the diary is ready, Rinne will retry tomorrow without using an attempt", "日記ができれば、試行回数を消費せず明日再試行します")
    if category == "content":
        return text(f"DeepSeek refused the content to process{words}", f"DeepSeek が整理対象の内容を受け付けませんでした{words}"), retry
    if category == "too_long":
        change = change_model("a model that can process longer inputs", "もっと長い内容を読めるモデル")
        return text(f"The content exceeds this model's input limit{words}", f"整理対象がモデルの入力上限を超えています{words}"), text(
            f"{change}. {saved}", f"{change}。{saved}")
    if category == "request":
        return text(f"DeepSeek refused the request{words}", f"DeepSeek がリクエストを拒否しました{words}"), text(
            "If the settings are wrong, correct them and reopen Rinne to retry without using an attempt. Otherwise Rinne will retry tomorrow",
            "設定に誤りがあれば修正して凜祢を開き直してください。試行回数を消費せず再試行します。変更しなくても明日再試行します")
    if category == "changed":
        return text("The personal background or diary changed during processing, so the result was discarded",
                    "整理中に個人背景または日記が変更されたため、今回の結果は採用しませんでした"), retry
    if category == "rejected":
        return text("The model's result did not pass validation and was discarded", "モデルの出力が検証を通らなかったため、採用しませんでした"), text(
            "Rinne will try again tomorrow", "明日再試行します")
    words = _their_words(message, text("error detail", "エラーの詳細"), language=language)
    return text(f"An unexpected error interrupted processing{words}", f"整理中に予期しないエラーが発生しました{words}"), text(
        "This uses one attempt. Rinne will retry tomorrow. See the logs folder for details",
        "今回で1回分を消費しました。明日再試行します。詳細は logs フォルダーにあります")


IMPACTS = {
    "write_diary": "缺少这一天的日记，依赖它的整理需要等一等，聊天不受影响",
    "diary": "暂用已验收日记全文，聊天不受影响",
    "events": "这次没有更新事件卡，已有记忆和聊天不受影响",
    "layer2": "继续使用上一份有效个人背景，聊天不受影响",
    "weekly": "已有周记和聊天不受影响",
    "monthly": "已有月记和聊天不受影响",
}
TASK_NAMES = {
    "write_diary": "写日记",
    "diary": "日记压缩",
    "events": "事件卡",
    "layer2": "个人背景",
    "weekly": "周记",
    "monthly": "月记",
}
_TASK_LOCALES = {
    "write_diary": ("Diary writing", "日記の作成"),
    "diary": ("Recent diary compaction", "最近の日記の圧縮"),
    "events": ("Event cards", "イベントカード"),
    "layer2": ("Personal background", "個人背景"),
    "weekly": ("Weekly memory", "週の記録"),
    "monthly": ("Monthly memory", "月の記録"),
}
_IMPACT_LOCALES = {
    "write_diary": (
        "Memory tasks that need this diary will wait. Chat is unaffected.",
        "この日記が必要な記憶整理は保留します。チャットには影響しません。",
    ),
    "diary": ("The approved diary remains in use. Chat is unaffected.", "承認済みの日記全文を引き続き使います。チャットには影響しません。"),
    "events": ("Existing memories and chat are unaffected.", "既存の記憶とチャットには影響しません。"),
    "layer2": ("The last valid personal background remains in use. Chat is unaffected.", "直近の有効な個人背景を使い続けます。チャットには影響しません。"),
    "weekly": ("Existing weekly memories and chat are unaffected.", "既存の週の記録とチャットには影響しません。"),
    "monthly": ("Existing monthly memories and chat are unaffected.", "既存の月の記録とチャットには影響しません。"),
}


def task_name(kind, language="zh"):
    return localized_text(
        language, TASK_NAMES.get(kind, "记忆整理"),
        *_TASK_LOCALES.get(kind, ("Memory processing", "記憶の整理")),
    )


@dataclass(frozen=True)
class MemoryFailure:
    task: str
    step: str
    reason: str
    impact: str
    code: str
    # What the reader can do about it, and whether it comes back by itself.
    action: str = ""

    def description(self, language="zh"):
        language = normalize_reply_language(language)
        if language != "zh":
            if language == "en":
                hint = f"See the latest entry in 「{RECORD_NAME}」 in the logs folder."
                return " ".join(filter(None, (
                    f"{self.task} could not finish. {self.reason}.",
                    self.impact, f"{self.action}." if self.action else "", hint,
                )))
            hint = f"詳細は logs フォルダーの「{RECORD_NAME}」の先頭にあります。"
            action = f"{self.action}。" if self.action else ""
            return f"{self.task}が完了しませんでした。{self.reason}。{self.impact}{action}{hint}"
        action = f"{self.action}。" if self.action else ""
        return f"{self.task}没成：{self.reason}。{self.impact}。{action}{RECORD_HINT}"


@contextmanager
def failure_stage(step):
    """Remember the innermost step while letting the original exception propagate."""
    try:
        yield
    except Exception as exc:
        try:
            if not getattr(exc, "memory_failed_step", None):
                exc.memory_failed_step = step
        except Exception:
            logger.error("[记忆整理] 记录失败步骤时出错")
        raise


def remember_model_failure(error, last_error, provider):
    try:
        error.memory_model_error = last_error
        error.memory_provider = provider
    except Exception:
        logger.error("[记忆整理] 记录模型错误时出错")


def _error_code(raw, error_type):
    # Structured codes can be shown verbatim. Free-form errors can include
    # a path, rejected model text, or the contents of a diary.
    marker = re.match(r"[A-Za-z][A-Za-z0-9_:-]{0,180}", raw.strip())
    code = marker[0].rstrip(":") if marker else ""
    if (
        code
        and "_" in code
        and not any(word in code.lower() for word in ("pass" + "word", "sk-", "bearer"))
    ):
        return code
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,70}", error_type):
        return error_type
    return "unknown_error"


def _http_status(raw, source):
    for status in (
        getattr(getattr(source, "response", None), "status_code", None),
        getattr(source, "code", None),
    ):
        if isinstance(status, int):
            return status
    match = re.match(
        r"(?:(?:provider_)?http_(?:error:)?|HTTP (?:Error )?)([45]\d\d)\b", raw
    )
    return int(match[1]) if match else None


def _failure_reason(kind, code, error_type, status, provider, message="", *, language="zh"):
    # Older event results did not name the provider; the default was Ollama.
    local_events = kind == "events" and provider in (None, "ollama_llm")
    deepseek = provider == "deepseek_llm" or (provider is None and kind == "layer2")
    service = "DeepSeek " if deepseek else "模型服务"
    connection_target = " DeepSeek" if deepseek else "模型服务"
    text = partial(localized_text, language)
    en_service = "DeepSeek" if deepseek else "The model service"
    ja_service = "DeepSeek" if deepseek else "モデルサービス"
    local = text(
        "本机的写卡模型（Ollama）没开，或者显卡正被占着",
        "Local Ollama is not running, or the GPU is busy",
        "ローカルの Ollama が起動していないか、GPU が使用中です",
    )
    if code == "online_event_writer_unavailable":
        return text("在线写手配置已不可用", "The online event writer configuration is unavailable",
                    "オンラインのイベントカード作成モデルの設定が利用できません")
    if status in (401, 403) or code in {"api_key_missing", "missing_openai_api_key"}:
        return text(f"{service}的钥匙不对或没有配置", f"{en_service} API key is missing or invalid",
                    f"{ja_service} のAPIキーが未設定か無効です")
    if status == 402:
        return text(f"{service}的余额不够了", f"{en_service} account has insufficient credit",
                    f"{ja_service} の残高が不足しています")
    if status == 429 or (isinstance(status, int) and 500 <= status <= 599):
        return local if local_events else text(f"{service}那边太忙或出错了", f"{en_service} is busy or returned an error",
                                                f"{ja_service} が混雑しているか、エラーが発生しました")
    if _is_connection_failure(code, error_type, status):
        return local if local_events else text(
            f"连不上{connection_target}（网络或代理的问题）",
            f"Could not connect to {en_service if deepseek else 'the model service'} (network or proxy issue)",
            f"{ja_service} に接続できません（ネットワークまたはプロキシの問題）",
        )
    if code in {"diary_missing", "diary_missing_or_empty"}:
        return text("那天的日记没写出来", "No diary was written for that day", "その日の日記が作成されていません")
    # The model wrote part of an answer and stopped at its output limit.
    if not local_events and code.startswith(TRUNCATED_CODES):
        return text(f"{service}这次没把结果写完整，下次开机会自己再试",
                    f"{en_service} did not finish writing the result. Rinne will retry on the next start",
                    f"{ja_service} が結果を書き切れませんでした。次回起動時に再試行します")
    if not local_events and (status in _REFUSED or status == 413):
        words = _their_words(message, language=language)
        kind_of_refusal = "too_long" if status == 413 else refusal_kind(status, message)
        if kind_of_refusal == "model_name":
            return text(
                f"{service}说设置里写的模型名不对{words}，"
                f"到{MODEL_SETTINGS}里检查这一项用的模型名称，改成它支持的，下次开机会自己再试",
                f"{en_service} did not recognize the configured model name{words}. "
                "Choose a supported model in Settings › Models and keys › Advanced › Memory system models. Rinne will retry on the next start",
                f"{ja_service} が設定されたモデル名を認識できませんでした{words}。"
                "設定 › モデルとキー › 詳細 › 記憶システムのモデルで対応モデルを指定してください。次回起動時に再試行します",
            )
        if kind_of_refusal == "content":
            return text(f"{service}拒收了要整理的内容{words}，下次开机会再试",
                        f"{en_service} refused the content{words}. Rinne will retry on the next start",
                        f"{ja_service} が整理対象の内容を受け付けませんでした{words}。次回起動時に再試行します")
        if kind_of_refusal == "too_long":
            return text(
                f"要整理的内容超过了模型一次能读的长度{words}，"
                f"换一个能读更长内容的模型后，下次开机会自己再试",
                f"The content exceeds the model's input limit{words}. Choose a model that can process longer inputs. Rinne will retry on the next start",
                f"整理対象がモデルの入力上限を超えています{words}。もっと長い内容を読めるモデルに変更してください。次回起動時に再試行します",
            )
        return text(f"{service}拒绝了这次请求{words}，如果是设置写错了，改好后下次开机会自己再试",
                    f"{en_service} refused the request{words}. Correct any settings errors and Rinne will retry on the next start",
                    f"{ja_service} がリクエストを拒否しました{words}。設定に誤りがあれば修正してください。次回起動時に再試行します")
    words = _their_words(message, text("错误提示", "error detail", "エラーの詳細"), language=language)
    if words and not local_events:
        return text(f"{service}回了没处理过的话{words}，这次没能完成，下次开机会自己再试",
                    f"{en_service} returned an unexpected response{words}. Rinne will retry on the next start",
                    f"{ja_service} から想定外の応答がありました{words}。次回起動時に再試行します")
    return _unknown_reason(language)


def _unknown_reason(language):
    return localized_text(
        language, UNKNOWN,
        "An unexpected error interrupted processing. Rinne will retry on the next start (details are in the logs folder)",
        "整理中に予期しないエラーが発生しました。次回起動時に再試行します（詳細は logs フォルダーにあります）",
    )


def _translate(kind, result, exception, language="zh"):
    source = getattr(exception, "memory_model_error", None) or exception
    error_type = (
        type(source).__name__
        if source is not None
        else str(result.get("error_type") or "")
    )
    raw = (
        str(source)
        if source is not None
        else str(result.get("failure_code") or result.get("error") or "")
    )
    # Compaction can include several attempts in a single error.
    raw = re.split(r"(?:^|;)attempt_\d+:", raw)[-1]
    status = _http_status(raw, source)
    code = _error_code(raw, error_type)
    if status is not None and not re.match(r"(?:provider_)?http_", code):
        code = f"provider_http_error:{status}"
    elif raw == "Selected cloud provider has no usable API key":
        code = "api_key_missing"
    step = (
        getattr(exception, "memory_failed_step", None)
        or result.get("failed_step")
        or DEFAULT_STEPS[kind]
    )
    provider = getattr(exception, "memory_provider", None) or result.get("provider")
    # The service's own sentence travels in the worker's result file as well.
    message = provider_words(exception) or scrub_provider_text(
        result.get("provider_message") or ""
    )
    reason = _failure_reason(kind, code, error_type, status, provider, message, language=language)
    action = ""
    if code in {"diary_missing", "diary_missing_or_empty"} and kind != "write_diary":
        step = "读日记"
    elif code == "v2_manual_edit_unparseable":
        step = "读手改的个人背景"
    elif code in {
        "layer2_source_changed_before_publish",
        "post_publication_verification_failed",
    }:
        step = "发布个人背景"
    text = partial(localized_text, language)
    impact = text(IMPACTS[kind], *_IMPACT_LOCALES[kind])
    if kind == "layer2" and (
        result.get("bootstrap") is True or getattr(exception, "layer2_bootstrap", False)
    ):
        impact = text("还没有个人背景，聊天不受影响", "No personal background is available yet. Chat is unaffected.",
                      "個人背景はまだありません。チャットには影響しません。")
    if kind == "layer2" and result.get("previous_date"):
        try:
            previous = date.fromisoformat(result["previous_date"])
        except (TypeError, ValueError):
            pass
        else:
            display_day = format_memory_date(previous, language)
            impact = text(
                f"凛祢现在读的还是 {_short_day(previous)} 那份个人背景，聊天不受影响",
                f"Rinne is still using the personal background from {display_day}. Chat is unaffected.",
                f"凜祢は引き続き{display_day}の個人背景を使います。チャットには影響しません。",
            )
    transition = result.get("v1_transition") or getattr(
        exception, "v1_transition", None
    )
    if kind == "layer2" and transition in {"retry", "stopped"}:
        from .layer2_v2 import READER_NAME

        def detail(name):
            return result.get(f"v1_transition_{name}") or getattr(
                exception, f"v1_transition_{name}", None
            )

        reason, action = transition_texts(
            detail("reason") or "unknown",
            transition,
            detail("model") or "",
            detail("message") or message,
            detail("source") or "",
            language=language,
        )
        impact = text(f"凛祢继续读{READER_NAME}的旧个人背景，聊天不受影响",
                      f"Rinne is still using the previous personal background ({READER_NAME}). Chat is unaffected.",
                      f"凜祢は引き続き以前の個人背景（{READER_NAME}）を使います。チャットには影響しません。")
    return MemoryFailure(task_name(kind, language), step, reason, impact, code, action)


def translate_failure(kind, result=None, exception=None, *, language="zh"):
    """An old result with only error/error_type works as well as a new one."""
    try:
        return _translate(
            kind,
            result if result is not None else {"error": "worker_result_missing"},
            exception,
            language,
        )
    except Exception:
        logger.error("[记忆整理] 翻译失败原因时出错")
        return MemoryFailure(
            task_name(kind, language),
            DEFAULT_STEPS.get(kind, "记忆整理"),
            _unknown_reason(language),
            localized_text(
                language, IMPACTS.get(kind, "聊天不受影响"),
                *_IMPACT_LOCALES.get(kind, ("Chat is unaffected.", "チャットには影響しません。")),
            ),
            "unknown_error",
        )


def add_failure_details(kind, result, exception=None):
    try:
        failure = translate_failure(kind, result, exception)
        result.setdefault("error", failure.code)
        result.update(
            failed_step=failure.step,
            failure_reason=failure.reason,
            failure_code=failure.code,
        )
        provider = getattr(exception, "memory_provider", None)
        if provider:
            result["provider"] = provider
        message = provider_words(exception)
        if message:
            result["provider_message"] = message
        if kind == "layer2" and getattr(exception, "layer2_bootstrap", False):
            result["bootstrap"] = True
        if kind == "layer2" and getattr(exception, "v1_transition", None):
            result["v1_transition"] = exception.v1_transition
            result["v1_transition_reason"] = exception.v1_transition_reason
            for name in ("model", "message", "source"):
                value = getattr(exception, f"v1_transition_{name}", "")
                if value:
                    result[f"v1_transition_{name}"] = value
    except Exception:
        logger.error("[记忆整理] 补写失败结果时出错")
    return result


RECORD_NAME = "记忆整理记录.txt"
RECORD_HEADER = (
    "凛祢的记忆整理记录\n"
    "（最新的在最上面。每次开机整理前一天的记忆；哪一步没成、为什么、要不要你动手，都写在这里。）"
)
SECTION_HEADER = re.compile(r"(?m)^━━ .+ 开机｜整理 .+ ━━$")
STEPS = (
    ("①", "写日记", ("write_diary",)),
    ("②", "日记压缩", ("diary",)),
    ("③", "事件卡", ("events",)),
    ("④", "个人背景", ("layer2",)),
    ("⑤", "周记、月记", ("weekly", "monthly")),
)
SYMBOLS = {"done": "✔", "pending": "…", "skipped": "—", "failed": "✘"}
STATUS_TEXT = {
    "done": "做好了",
    "pending": "还在整理",
    "skipped": "今天不用做",
    "failed": "没完成",
}
FAILED_TEXT = {"write_diary": "没写出来", "layer2": "没更新"}
_STATUS_LOCALES = {
    "done": ("Ready", "完了"),
    "pending": ("In progress", "整理中"),
    "skipped": ("Nothing to do today", "今日は作業不要です"),
    "failed": ("Incomplete", "未完了"),
}
_STEP_TEXT_LOCALES = {
    "在检查日记": ("Checking the diary", "日記を確認しています"),
    "日记已写好": ("Diary ready", "日記ができました"),
    "首次开机前的日子不用写": ("Days before the first start do not need a diary", "初回起動より前の日の日記は作成不要です"),
    "日记已写好，等你批准": ("The diary is ready for approval", "日記ができました。承認を待っています"),
    "写好了，你批准了": ("Diary written and approved", "日記の作成と承認が完了しました"),
    "已有你批准的日记": ("An approved diary is already available", "承認済みの日記があります"),
    "已使用你手改的日记": ("Using your edited diary", "編集済みの日記を使います"),
    "已有事件卡": ("Event cards are already available", "イベントカードは作成済みです"),
    "已接纳手改的事件卡": ("Accepted your edited event cards", "編集済みのイベントカードを受け付けました"),
    "事件卡整理已关闭": ("Event card processing is disabled", "イベントカードの整理は無効です"),
    "个人背景更新已关闭": ("Personal background updates are disabled", "個人背景の更新は無効です"),
    "已是最新版本": ("Already up to date", "最新の状態です"),
    "已有个人背景；日记后来改过，个人背景没有跟着重写": (
        "The personal background is available. A later diary edit did not trigger an update",
        "個人背景は作成済みです。その後の日記の編集による更新は行っていません",
    ),
    "没写出来": ("Diary could not be written", "日記を作成できませんでした"),
    "没更新": ("Update did not finish", "更新できませんでした"),
    "写好了": ("Ready", "作成できました"),
    "等周记写完再写": ("Waiting for the weekly memory to finish", "週の記録の作成完了を待っています"),
    "正在后台写，不耽误聊天": ("Writing in the background. You can keep chatting.", "バックグラウンドで作成中です。そのまま会話できます。"),
    "这次没写成，明天开机再试；已有的周记、日记照常能用": (
        "This attempt failed. We'll retry on the next startup tomorrow. Existing weekly memories and diaries stay available.",
        "今回は作成できませんでした。明日の起動時に再試行します。既存の週の記録や日記は引き続き使えます。",
    ),
    "做好了": ("Ready", "完了"),
    "已有可用版本": ("A usable version is already available", "利用できる版があります"),
    "另一个后台任务正在整理": ("Another background task is processing this", "別のバックグラウンドタスクが整理中です"),
    "已暂停，等空闲后再整理": ("Paused until idle", "一時停止中です。空き時間に再開します"),
    "暂无可写入个人背景的内容，下次会再检查": (
        "There is nothing to add to the personal background yet. Rinne will check again next time",
        "個人背景に追加する内容はまだありません。次回また確認します",
    ),
    "这次不用整理": ("Nothing to process this time", "今回は整理不要です"),
}


@dataclass(frozen=True)
class StepStatus:
    state: str
    text: str = ""
    failure: MemoryFailure | None = None
    record_note: str = ""
    display_failures: dict[str, MemoryFailure] | None = None


def _short_day(day):
    return f"{day.month}月{day.day}日"


def _ui_step_text(text, status, language):
    if not text:
        return status
    if language == "zh":
        return text
    if text in _STEP_TEXT_LOCALES:
        return localized_text(language, text, *_STEP_TEXT_LOCALES[text])
    if text == transition_success_text():
        return transition_success_text(language)
    match = re.fullmatch(r"写好了，(\d{2}:\d{2}) 你批准了", text)
    if match:
        clock = match[1]
        return localized_text(language, text, f"Diary written and approved at {clock}", f"日記ができ、{clock}に承認されました")
    return status


class MemoryStatusReport:
    """Status for one backend start, including old-card hint progress."""

    def __init__(self, path: Path, started_at: datetime, memory_day: date):
        self.path = path
        self.started_at = started_at
        self.day = memory_day
        self.steps: dict[tuple[date, str], StepStatus] = {}
        self._hint_backfill_progress = ""
        self._saved_section = None

    def ui_payload(self, language="zh"):
        """Render startup status separately from the durable Chinese log."""
        language = normalize_reply_language(language)
        entries = tuple(self.steps.items())
        failed = sum(value.state == "failed" for _, value in entries)
        if failed:
            summary = localized_text(
                language, f"有 {failed} 步没成",
                f"Steps that did not finish: {failed}", f"完了しなかった手順：{failed}件",
            )
        elif any(value.state == "pending" for _, value in entries):
            summary = localized_text(language, "还有步骤在整理或等待",
                                     "Some steps are in progress or waiting", "整理中または待機中の手順があります")
        else:
            summary = localized_text(language, "都整理好了", "Memory processing is complete", "記憶の整理が完了しました")
        steps = []
        for (day, kind), value in entries:
            status = localized_text(language, STATUS_TEXT[value.state], *_STATUS_LOCALES[value.state])
            message = _ui_step_text(value.text, status, language)
            row = {
                "kind": kind,
                "memory_day": day.isoformat(),
                "label": task_name(kind, language),
                "status": value.state,
                "message": message,
            }
            failure = value.failure if language == "zh" else (value.display_failures or {}).get(language)
            if failure is not None:
                row["description"] = failure.description(language)
            steps.append(row)
        return {
            "memory_day": self.day.isoformat(),
            "date_label": format_memory_date(self.day, language),
            "message": summary,
            "steps": steps,
        }

    @staticmethod
    def _row(prefix, value):
        lines = [
            f"{prefix}{SYMBOLS[value.state]} {value.text or STATUS_TEXT[value.state]}"
        ]
        if value.failure is not None:
            failure = value.failure
            lines.extend(
                f"　　{label}：{text}"
                for label, text in (
                    ("原因", failure.reason),
                    ("影响", failure.impact),
                    ("怎么办", failure.action),
                )
                if text
            )
        return lines

    def _render(self):
        start = self.started_at
        header = f"━━ {start.year}年{start.month}月{start.day}日 {start:%H:%M} 开机｜整理 {_short_day(self.day)} ━━"
        failures = [
            TASK_NAMES[kind]
            if day == self.day
            else f"{_short_day(day)}{TASK_NAMES[kind]}"
            for (day, kind), value in self.steps.items()
            if value.state == "failed"
        ]
        if failures:
            status = f"有 {len(failures)} 步没成（{'、'.join(failures)}）"
        elif any(value.state == "pending" for value in self.steps.values()):
            status = "还有步骤在整理或等待"
        else:
            status = "都整理好了"
        lines = [header, f"结果：{status}"]
        diary_failed = (
            self.steps.get((self.day, "write_diary"), StepStatus("skipped")).state
            == "failed"
        )
        for number, name, kinds in STEPS:
            values = [
                (kind, self.steps.get((self.day, kind), StepStatus("skipped")))
                for kind in kinds
            ]
            if len(values) == 1:
                kind, value = values[0]
                if diary_failed and value.state == "skipped" and kind != "write_diary":
                    value = StepStatus("skipped", "日记未完成")
                spacing = "　" * (6 - len(name))
                lines.extend(self._row(f"{number} {name}{spacing}", value))
                if kind == "events" and self._hint_backfill_progress:
                    lines.append(f"　　旧卡补提起说法：{self._hint_backfill_progress}")
            elif all(value.state == "skipped" for _, value in values):
                lines.append(f"{number} {name}　— 今天不用写")
            else:
                lines.append(f"{number} {name}")
                for kind, value in values:
                    if value.state == "skipped":
                        value = StepStatus("skipped", "今天不用写")
                    lines.extend(self._row(f"　 {TASK_NAMES[kind]}　", value))
        extra = sorted((day, kind) for day, kind in self.steps if day != self.day)
        for day, kind in extra:
            lines.extend(
                self._row(
                    f"　补整理 {_short_day(day)} {TASK_NAMES[kind]}　",
                    self.steps[day, kind],
                )
            )
        lines.extend(
            dict.fromkeys(
                value.record_note for value in self.steps.values() if value.record_note
            )
        )
        return "\n".join(lines)

    def _write(self):
        try:
            original = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            original = ""
        starts = [match.start() for match in SECTION_HEADER.finditer(original)]
        sections = [
            original[start:end].strip()
            for start, end in zip(starts, starts[1:] + [len(original)])
        ]
        section = self._render()
        if self._saved_section in sections:
            sections[sections.index(self._saved_section)] = section
        elif self._saved_section is None or not sections:
            sections.insert(0, section)
        else:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.path.parent,
                delete=False,
                prefix=".memory-status-",
                suffix=".tmp",
            ) as handle:
                temporary = Path(handle.name)
                handle.write("\n\n".join([RECORD_HEADER, *sections[:60]]) + "\n")
            os.replace(temporary, self.path)
            self._saved_section = section
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def start_report(started_at: datetime, memory_day: date):
    try:
        from ..data_paths import logs_root

        return MemoryStatusReport(logs_root() / RECORD_NAME, started_at, memory_day)
    except Exception:
        logger.error("[记忆整理] 创建记录时出错")
        return None


def record_step(
    report, kind, state, text="", *, memory_day=None, failure=None, record_note="",
    display_failures=None,
):
    if report is None:
        return
    try:
        day = (
            date.fromisoformat(memory_day)
            if isinstance(memory_day, str)
            else memory_day
        )
        with process_lock(report.path.with_name(".memory-status.lock")):
            report.steps[day or report.day, kind] = StepStatus(
                state, text, failure, record_note, display_failures
            )
            report._write()
    except Exception:
        logger.error("[记忆整理] 写「记忆整理记录.txt」时出错")


def record_hint_backfill_progress(report: MemoryStatusReport | None, text: str) -> None:
    text = " ".join(text.splitlines()).strip()
    if report is None or not text:
        return
    try:
        with process_lock(report.path.with_name(".memory-status.lock")):
            previous = report._hint_backfill_progress
            if text == previous:
                return
            report._hint_backfill_progress = text
            try:
                report._write()
            except Exception:
                report._hint_backfill_progress = previous
                raise
    except Exception:
        logger.error("[记忆整理] 写旧卡补提起说法进度时出错")


def report_failure(report, kind, result=None, *, exception=None, memory_day=None):
    """Report one result to the main-process log, text record and notification."""
    try:
        failure = translate_failure(kind, result, exception)
        logger.error(
            "[记忆整理] {}没成：{}（步骤 {}；代号 {}）",
            failure.task,
            failure.reason,
            failure.step,
            failure.code,
        )
        record_step(
            report,
            kind,
            "failed",
            FAILED_TEXT.get(kind, ""),
            memory_day=memory_day,
            failure=failure,
            display_failures={
                language: translate_failure(kind, result, exception, language=language)
                for language in ("en", "ja")
            } if report is not None else None,
        )
        return failure.description()
    except Exception:
        logger.error("[记忆整理] 汇报失败结果时出错")
        return MemoryFailure(
            TASK_NAMES.get(kind, "记忆整理"),
            DEFAULT_STEPS.get(kind, "记忆整理"),
            UNKNOWN,
            IMPACTS.get(kind, "聊天不受影响"),
            "unknown_error",
        ).description()


def record_diary_approval(report, approval):
    if report is None:
        return
    try:
        status = approval.get("status")
        text = {
            "approved": "写好了，你批准了",
            "already_approved": "已有你批准的日记",
            "changed_after_approval": "已使用你手改的日记",
        }.get(status, "日记已写好")
        if status == "approved" and approval.get("approved_at"):
            approved_at = datetime.fromisoformat(approval["approved_at"])
            text = f"写好了，{approved_at.astimezone():%H:%M} 你批准了"
        record_step(report, "write_diary", "done", text)
    except Exception:
        logger.error("[记忆整理] 记录日记验收时出错")


def record_periodic_result(report, kind, result):
    try:
        if result.status == "failed":
            report_failure(
                report,
                kind,
                {"error": result.error, "error_type": "periodic_generation_failed"},
            )
        elif result.status == "created":
            record_step(report, kind, "done", "写好了")
        elif result.status == "existing":
            record_step(report, kind, "skipped")
    except Exception:
        logger.error("[记忆整理] 记录周记或月记结果时出错")


def record_worker_result(report, kind, memory_day, outcome):
    if report is None:
        return
    try:
        status = outcome.get("worker_status")
        if outcome["status"] == "published":
            state, text = "done", "做好了"
            if kind == "layer2" and outcome.get("v1_transition") == "published":
                text = transition_success_text()
        elif status in {"existing", "already_current", "already_published"}:
            state, text = "done", "已有可用版本"
        elif status == "already_running":
            state, text = "pending", "另一个后台任务正在整理"
        elif status == "interrupted":
            state, text = "pending", "已暂停，等空闲后再整理"
        elif status == "no_publishable_content":
            state, text = "skipped", "暂无可写入个人背景的内容，下次会再检查"
        else:
            state, text = "skipped", "这次不用整理"
        record_step(report, kind, state, text, memory_day=memory_day)
    except Exception:
        logger.error("[记忆整理] 记录后台任务结果时出错")
