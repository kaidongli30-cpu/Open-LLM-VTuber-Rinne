"""Shared opt-in v24 generation and publication preparation."""

from datetime import date, timedelta
from functools import partial
import json
import time
from pathlib import Path

from ..prompt_locale import localized_prompt_path
from ..reply_language import prose_character_limit
from .child_event_card import card_field_value
from . import daily_child_events as daily
from . import child_event_hooks as hooks
from .child_event_trial import generate_day
from .daily_child_event_providers import (
    DailyChildEventGenerationResult,
    DailyChildEventProviderError,
    allows_ollama_fallback,
    apply_events_memory_model,
    default_daily_child_event_settings,
    generate_with_provider,
)
from .memory_llm_fallback import deepseek_memory_settings


def writer_settings(local, config_path=None):
    custom = apply_events_memory_model(local, config_path)
    if custom is not local:
        return custom
    if local.writer_order != "deepseek_first":
        return local
    remote = deepseek_memory_settings(config_path)
    if remote is None:
        return local
    return local.model_copy(
        update={
            "llm_provider": "deepseek_llm",
            "base_url": remote.api_url.removesuffix("/chat/completions"),
            "llm_api_key": remote.api_key,
            "model": remote.model,
            "proxy_url": remote.proxy_url,
        }
    )


def configure_segmentation(history):
    if hooks._posseg is None:
        return False
    cache = Path(history) / ".memory_runtime_cache/jieba"
    cache.mkdir(parents=True, exist_ok=True)
    hooks._posseg.dt.tokenizer.tmp_dir = str(cache.resolve())
    return True


def recent_titles(day, root):
    titles = []
    for offset in range(14, 0, -1):
        previous = date.fromisoformat(day) - timedelta(days=offset)
        for p in sorted(
            (root / str(previous) / daily.EVENT_DIRECTORY_NAME).glob("*.txt")
        ):
            titles.extend(
                title for line in p.read_text(encoding="utf8").splitlines()
                if (title := card_field_value(line, "title")) is not None
            )
    return titles


def call_writer(day, system, task, run_dir, settings, caller=generate_with_provider, *, language='zh'):
    run_dir.mkdir(parents=True, exist_ok=True)
    fallback = False
    try:
        result = caller(
            day, system, task, run_dir, settings, daily.event_json_schema(day, language=language)
        )
    except DailyChildEventProviderError:
        if settings.llm_provider != "deepseek_llm" or not allows_ollama_fallback():
            raise
        fallback = True
        result = caller(
            day,
            system,
            task,
            run_dir / "fallback",
            default_daily_child_event_settings(),
            daily.event_json_schema(day, language=language),
        )
    return DailyChildEventGenerationResult(
        result.text, result.metadata | {"fallback_used": fallback}
    )


def stage_v24(day, history, staging, run_dir, settings, generator=None, caller=None, *, language="zh"):
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / "run.log"
    segmented = configure_segmentation(history)
    daily._append_log(log, "jieba" if segmented else "没用分词")
    diary_path = history / "diaries" / f"diary_{day}.txt"
    diary = diary_path.read_text(encoding="utf8")
    frequencies, count = hooks.build_document_frequency(
        [
            p.read_text(encoding="utf8")
            for p in sorted((history / "diaries").glob("diary_*.txt"))
        ]
    )
    used = []

    def call(system, task, attempt):
        call_dir = run_dir / str(attempt)
        call_dir.mkdir(parents=True, exist_ok=True)
        if generator:
            result = daily._coerce_generation_result(
                generator(day, system, task, call_dir)
            )
        else:
            result = call_writer(
                day,
                system,
                task,
                call_dir,
                settings,
                caller
                or partial(
                    generate_with_provider,
                    think=settings.think and settings.llm_provider != "ollama_llm",
                ),
                language=language,
            )
        used.append(result.metadata)
        daily._append_log(
            log,
            f"CALL attempt={attempt} provider={result.metadata.get('llm_provider')} model={result.metadata.get('model')}",
        )
        return result

    started = time.monotonic()
    from .japanese_output import background_source, source_characters

    with background_source(source_characters(history, (day,), language)):
        normalized, validation, metadata = generate_day(
            day,
            diary,
            recent_titles(day, history / "events/child_events"),
            frequencies,
            count,
            call,
            **({"language": language} if language != "zh" else {}),
        )
    daily._write_json(run_dir / "normalized.json", normalized)
    daily._write_json(run_dir / "validation.json", validation)
    if any(
        "quote_" in reason or "malformed_quotes" in reason
        for reasons in validation["issues"]
        for reason in reasons
    ):
        raise daily.ValidationError("v24_quote_validation_failed")
    manifest = daily._stage_publication(
        staging, day, diary_path, normalized, time.monotonic() - started, metadata, language=language
    )
    review = staging / f"审阅_{day}.md"
    daily._write_text(
        review,
        review.read_text(encoding="utf8")
        + "\n## v24 程序检查\n已改成转述，说话人请核对："
        + str(validation["quotes_removed"])
        + "\n"
        + json.dumps(validation, ensure_ascii=False, indent=2),
    )
    manifest.update(
        prompt_version="v24",
        system_prompt_sha256=daily.sha256_file(
            localized_prompt_path(daily.PROMPT_ROOT / "child_event_system_v24.txt", language)
        ),
        task_prompt_sha256=daily.sha256_file(
            localized_prompt_path(daily.PROMPT_ROOT / "child_event_task_v24.txt", language)
        ),
        fallback_used=any(m.get("fallback_used", False) for m in used),
        writer_calls=used,
        rejected_count=sum(bool(x) for x in validation["attempts"][0]["issues"]),
        flagged_count=sum(bool(x) for x in validation["issues"]),
        quotes_removed=validation["quotes_removed"],
        long_title_count=sum(len(x["title"]) > prose_character_limit(30, language) for x in normalized["memories"]),
        anchor_count=sum("title_missing_anchor" not in x for x in validation["issues"]),
    )
    manifest["review_file"]["sha256"] = daily.sha256_file(review)
    daily._write_json(staging / daily.MANIFEST_FILENAME, manifest)
    daily._validate_manual_event_files(staging, day, diary_path)
    return manifest
