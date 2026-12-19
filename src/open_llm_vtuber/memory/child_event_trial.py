"""Explicit opt-in v24 rehearsal; never called by the live daily worker."""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

from ..config_manager.daily_child_event import DailyChildEventGenerationConfig
from ..prompt_locale import localized_prompt_path, localized_text
from ..reply_language import reply_language_from_conf
from .child_event_card import card_field_value
from ..config_manager.utils import read_yaml
from .daily_child_event_providers import (
    DailyChildEventGenerationResult,
    DailyChildEventProviderError,
    default_daily_child_event_settings,
    generate_with_provider,
)
from .daily_child_events import (
    PROMPT_ROOT, _render_event, _render_review, _safe_title,
    event_json_schema, sha256_file, validate_model_response,
)
from .memory_llm_fallback import resolve_memory_llm

TRIAL = Path('trial')
FIRST = date(2026, 10, 12)
LAST = date(2026, 11, 15)
RATES = {'hit': 0.04, 'miss': 2.0, 'output': 8.0}


class TrialStop(RuntimeError):
    """Requires review before any further paid call."""


class DayFormatSkip(ValueError):
    """Both allowed attempts failed the strict trial schema."""


def validate_trial_response(text, day, language="zh"):
    raw = json.loads(text)
    removed = isinstance(raw, dict) and raw.get('type') == 'json_object'
    if removed:
        del raw['type']
    return validate_model_response(json.dumps(raw, ensure_ascii=False), day, language=language), int(removed)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(path)


def trial_settings(config_path):
    raw = read_yaml(str(config_path))['character_config']['layer2_memory_generation']
    resolved = resolve_memory_llm(
        api_key=raw.get('api_key'), api_url=raw.get('api_url'),
        model=raw.get('model'), proxy_url=raw.get('proxy_url'), conf_path=config_path,
    )
    base = (resolved.api_url or '').removesuffix('/chat/completions')
    return DailyChildEventGenerationConfig(
        llm_provider='deepseek_llm', base_url=base,
        llm_api_key=resolved.api_key or '', model=raw.get('model') or resolved.model,
        proxy_url=resolved.proxy_url, max_output_tokens=8192,
    )


def call_with_fallback(day, system, task, run_dir, settings, caller=generate_with_provider):
    """One primary and one local fallback; uncertain network outcomes never retry."""
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        return caller(day, system, task, run_dir, settings, event_json_schema(day))
    except DailyChildEventProviderError as exc:
        if 'connection' in str(exc):
            raise TrialStop('deepseek_connection_failed_check_proxy') from exc
        return caller(day, system, task, run_dir / 'fallback',
                      default_daily_child_event_settings(), event_json_schema(day))


class Ledger:
    def __init__(self, path):
        self.path = path
        self.data = json.loads(path.read_text(encoding='utf8')) if path.exists() else {
            'rates_per_million': RATES, 'pricing_url':
            'https://api-docs.deepseek.com/zh-cn/quick_start/pricing/',
            'pricing_basis': '2026-11-16 peak rates; conservative upper bound',
            'calls': [], 'total_cny': 0.0,
        }
        if any(c['status'] == 'pending' for c in self.data['calls']):
            raise TrialStop('pending_request_requires_review')

    def call(self, day, system, task, run_dir, settings, caller=generate_with_provider):
        previous = [row for row in self.data['calls'] if row['run'] == str(run_dir)]
        if previous:
            metadata = json.loads((run_dir / 'request_metadata.json').read_text(encoding='utf8'))
            messages = metadata['request_payload'].get('messages')
            legacy_retry = (
                run_dir == TRIAL / 'calls' / str(FIRST) / '1'
                and messages and messages[0] == {'role': 'system', 'content': system}
                and 'root_fields_mismatch:missing=[]:extra=' in messages[-1]['content']
            )
            if not legacy_retry and messages != [{'role': 'system', 'content': system}, {'role': 'user', 'content': task}]:
                raise TrialStop('saved_request_differs_requires_review')
            return DailyChildEventGenerationResult(
                text=(run_dir / 'response.txt').read_text(encoding='utf8'), metadata=metadata,
            )
        # UTF-8 bytes bound token count conservatively; include protocol overhead.
        reserve = ((len((system + task).encode('utf8')) + 4096) * RATES['miss']
                   + settings.max_output_tokens * RATES['output']) / 1e6
        if self.data['total_cny'] + reserve > 1.5 or self.data.get('round1_cny', 0) + self.data.get('round2_cny', 0) + self.data['total_cny'] + reserve > 4:
            raise TrialStop('budget_reservation_would_exceed_4')
        row = {'day': day, 'run': str(run_dir), 'status': 'pending', 'reserved_cny': reserve}
        self.data['calls'].append(row)
        write_json(self.path, self.data)
        result = call_with_fallback(day, system, task, run_dir, settings, caller)
        response_path = run_dir / 'response.json'
        if response_path.exists():
            usage = json.loads(response_path.read_text(encoding='utf8')).get('usage')
            if not usage or 'completion_tokens' not in usage or 'prompt_tokens' not in usage:
                raise TrialStop('usage_missing_requires_review')
            hit = usage.get('prompt_cache_hit_tokens', 0)
            miss = usage.get('prompt_cache_miss_tokens', usage['prompt_tokens'] - hit)
            cost = (hit * RATES['hit'] + miss * RATES['miss']
                    + usage['completion_tokens'] * RATES['output']) / 1e6
            row.update(usage=usage, cost_cny=cost, status='complete')
        else:
            # Fallback has no remote usage receipt; retain full reservation.
            row.update(usage=None, cost_cny=reserve, status='conservative_reserved')
        self.data['total_cny'] += row['cost_cny']
        self.data['round3_cny'] = self.data['total_cny']
        self.data['combined_cny'] = self.data.get('round1_cny', 0) + self.data.get('round2_cny', 0) + self.data['total_cny']
        write_json(self.path, self.data)
        if self.data['total_cny'] >= 4:
            raise TrialStop('budget_reached_4')
        return result


def recent_titles(day, new_root, formal_root):
    titles = []
    for offset in range(14, 0, -1):
        previous = date.fromisoformat(day) - timedelta(days=offset)
        root = new_root if previous >= FIRST else formal_root
        directory = root / str(previous) / '事件TXT'
        if previous >= FIRST and not directory.exists() and not (root / str(previous) / 'skip.json').exists():
            raise TrialStop('previous_trial_date_missing')
        for path in sorted(directory.glob('*.txt')):
            for line in path.read_text(encoding='utf8').splitlines():
                if (title := card_field_value(line, 'title')) is not None:
                    titles.append(title)
    return titles


def generate_day(day, diary, recent, frequencies, count, call, *, language="zh"):
    from .child_event_hooks import _quotes, check_event, quote_feedback, remove_unmatched_quotes
    from .japanese_output import event_characters, japanese_feedback, retained_japanese_characters

    def issues_for(item):
        issues = check_event(item, diary, recent, frequencies, count)
        if chars := event_characters(language, item):
            issues.append(japanese_feedback(chars))
        return issues

    system = localized_prompt_path(PROMPT_ROOT / 'child_event_system_v24.txt', language).read_text(encoding='utf8')
    task = localized_prompt_path(PROMPT_ROOT / 'child_event_task_v24.txt', language).read_text(encoding='utf8')
    task = task.replace('{MEMORY_DAY}', day).replace('{DIARY_TEXT}', diary)
    task = task.replace('{RECENT_TITLES}', json.dumps(recent, ensure_ascii=False))
    sources = _quotes(diary)[0]
    task = task.replace(
        '{ALLOWED_QUOTES}',
        json.dumps(sources, ensure_ascii=False) if sources else localized_text(
            language, '今天不要用引号', 'Do not use quotation marks today.', '今日はかぎ括弧を使わない。'
        ),
    )
    result = call(system, task, 0)
    try:
        normalized, removed = validate_trial_response(result.text, day, language)
    except (ValueError, RuntimeError) as exc:
        result = call(
            system,
            task + localized_text(
                language, '\n上次输出未通过严格 JSON 检查：',
                '\nThe previous output failed strict JSON validation: ',
                '\n前の出力は厳密なJSONチェックを通らなかった：',
            ) + str(exc) + localized_text(
                language, '\n按原要求重写一次，只输出规定的根字段。',
                '\nRewrite once following the original requirements. Output only the specified root fields.',
                '\n元の要件に従って一度書き直し、指定のルートフィールドだけを出力する。',
            ),
            1,
        )
        try:
            normalized, removed = validate_trial_response(result.text, day, language)
        except (ValueError, RuntimeError) as final:
            raise DayFormatSkip(str(final)) from final
        stripped = 0
        conversions = []
        for i, item in enumerate(normalized['memories']):
            normalized['memories'][i], n = remove_unmatched_quotes(item, diary, language)
            if n:
                conversions.append({'before': item, 'after': normalized['memories'][i], 'count': n})
            stripped += n
        issues = [check_event(item, diary, recent, frequencies, count)
                  for item in normalized['memories']]
        return normalized, {'conversions': conversions, 'quotes_removed': stripped, 'format_echo_removed': removed, 'attempts': [{'issues': ['schema_invalid']}, {'issues': issues}],
                            'issues': issues}, result.metadata
    issues = [issues_for(item) for item in normalized['memories']]
    attempts = [{'issues': issues, 'format_echo_removed': removed}]
    failed = [i for i, reasons in enumerate(issues) if reasons]
    if failed:
        retry_task = task + localized_text(
            language, '\n只重写以下不合格条目，保持条目顺序和件数；不新增其他事件。\n',
            '\nRewrite only the entries below that failed checks. Keep their order and number. Do not add any other events.\n',
            '\n以下の確認を通らなかった項目だけを書き直す。順番と件数を保ち、ほかの出来事は加えない。\n',
        ) + json.dumps([
            {
                'item': normalized['memories'][i],
                'reasons': issues[i],
                'quote_feedback': quote_feedback(normalized['memories'][i], diary, language),
            } for i in failed
        ], ensure_ascii=False)
        retry = call(system, retry_task, 1)
        try:
            repaired_day, retry_removed = validate_trial_response(retry.text, day, language)
            removed += retry_removed
            repaired = repaired_day['memories']
            if len(repaired) != len(failed):
                raise ValueError('retry_count_mismatch')
            for index, item in zip(failed, repaired):
                normalized['memories'][index] = item
            result = retry
        except (ValueError, RuntimeError):
            # Preserve first valid event objects if rewriting breaks the schema.
            attempts.append({'issues': ['retry_schema_invalid']})
        issues = [check_event(item, diary, recent, frequencies, count)
                  for item in normalized['memories']]
        attempts.append({'issues': issues})
    stripped = 0
    conversions = []
    for i, item in enumerate(normalized['memories']):
        normalized['memories'][i], n = remove_unmatched_quotes(item, diary, language)
        if n:
            conversions.append({'before': item, 'after': normalized['memories'][i], 'count': n})
        stripped += n
    issues = [check_event(item, diary, recent, frequencies, count) for item in normalized['memories']]
    issues = [issues_for(item) for item in normalized['memories']]
    for item in normalized['memories']:
        retained_japanese_characters("events/v24", event_characters(language, item))
    return normalized, {'conversions': conversions, 'quotes_removed': stripped, 'format_echo_removed': removed, 'attempts': attempts, 'issues': issues}, result.metadata


def run(trial=TRIAL, config_path=Path('conf.yaml')):
    from .child_event_hooks import build_document_frequency
    if trial.resolve() != TRIAL.resolve():
        raise TrialStop('only_designated_trial_root_allowed')
    history = Path('chat_history/rinne_01').resolve()
    diaries = history / 'diaries'
    formal = history / 'events/child_events'
    frequencies, count = build_document_frequency([
        p.read_text(encoding='utf8') for p in sorted(diaries.glob('diary_*.txt'))
    ])
    language = reply_language_from_conf(config_path)
    settings = trial_settings(config_path)
    ledger = Ledger(trial / 'cost.json')
    for offset in range((LAST - FIRST).days + 1):
        day = str(FIRST + timedelta(days=offset))
        target = trial / 'new' / day
        if (target / '发布清单.json').exists() or (target / 'skip.json').exists():
            continue
        diary_path = diaries / f'diary_{day}.txt'
        recent = recent_titles(day, trial / 'new', formal)
        def call(system, task, attempt):
            return ledger.call(day, system, task, trial / 'calls-round3' / day / str(attempt), settings)
        try:
            normalized, validation, metadata = generate_day(
                day, diary_path.read_text(encoding='utf8'), recent, frequencies, count, call, language=language,
            )
        except DayFormatSkip as exc:
            write_json(target / 'skip.json', {'day': day, 'reason': str(exc)})
            print(day, 'SKIPPED', str(exc), flush=True)
            if len(list((trial / 'new').glob('*/skip.json'))) > 3:
                raise TrialStop('more_than_3_skipped_days') from exc
            continue
        event_dir = target / '事件TXT'
        event_dir.mkdir(parents=True, exist_ok=False)
        for index, item in enumerate(normalized['memories'], 1):
            filename = f"{day}_{index:02d}_{_safe_title(item['title'], sequence=True)}.txt"
            (event_dir / filename).write_text(_render_event(day, item, diary_path, language), encoding='utf8')
        review = _render_review(day, normalized, 0, diary_path, metadata).replace('+ v2.3', '+ v2.4 试跑')
        review += '\n已改成转述，说话人请核对：' + str(validation.get('quotes_removed', 0)) + '\n## v24 程序检查\n' + json.dumps(validation, ensure_ascii=False, indent=2)
        (target / f'审阅_{day}.md').write_text(review, encoding='utf8')
        write_json(target / 'validation.json', validation)
        write_json(target / 'normalized.json', normalized)
        write_json(target / '发布清单.json', {
            'status': 'trial_only', 'prompt_version': 'v24', 'memory_day': day,
            'diary_sha256': sha256_file(diary_path), 'event_count': len(normalized['memories']),
            'event_files': [{'name': p.name, 'sha256': sha256_file(p)} for p in event_dir.glob('*.txt')],
        })
        print(day, len(normalized['memories']), round(ledger.data['total_cny'], 6), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute:
        run()
    else:
        settings = trial_settings(Path('conf.yaml'))
        print(json.dumps({'dry_run': True, 'provider': settings.llm_provider,
                          'model': settings.model, 'proxy_present': bool(settings.proxy_url)}))
