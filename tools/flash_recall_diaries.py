"""Resolve the recent diary context that was visible at a replayed turn."""

from datetime import timedelta
import hashlib
import json
from pathlib import Path

from open_llm_vtuber.memory.diary_review import APPROVAL_SCHEMA_VERSION, approval_path
from open_llm_vtuber.memory.message_time_context import (
    memory_day_for_timestamp,
    parse_message_timestamp,
)
from open_llm_vtuber.memory.recent_diary_compaction import (
    SCHEMA_VERSION,
    publication_paths,
)
from open_llm_vtuber.memory.recent_memory_context import (
    RECENT_MEMORY_USAGE_RULES,
    load_recent_memory_context,
)


def _json_object(raw):
    try:
        value = json.loads(raw)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _read_bytes(path):
    try:
        if path.is_symlink() or path.stat().st_size > 2 * 1024 * 1024:
            return None
        return path.read_bytes()
    except OSError:
        return None


def _decode(raw):
    if raw:
        try:
            return raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeError:
            return None
    return None


def _read(path):
    return _decode(_read_bytes(path))


def _manifest(path):
    return _json_object(_read(path) or "")


def _text_digest(text):
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _logged_diaries(root, when, day, text, wanted):
    matches = []
    for log_day in {when.astimezone().date(), when.date(), day}:
        relative = Path("memory_trial_logs") / f"memory_trial_{log_day}.jsonl"
        path = root / relative
        if path.is_symlink() or not path.is_file():
            continue
        with path.open(encoding="utf-8-sig") as log:
            for number, line in enumerate(log, 1):
                row = _json_object(line)
                if row.get("user_input") != text:
                    continue
                stamp = parse_message_timestamp(row.get("request_received_at"))
                if stamp is None or stamp.replace(microsecond=0) != when.replace(
                    microsecond=0
                ):
                    continue
                diagnostics = row.get("recent_memory_diagnostics") or {}
                context = row.get("recent_memory_context_sent_to_cloud")
                if (
                    not isinstance(diagnostics, dict)
                    or diagnostics.get("memory_day") != day.isoformat()
                    or not isinstance(context, str)
                ):
                    continue
                parts = context.split("\n\n", 2)
                if len(parts) != 3 or parts[0] != "【近三日已验收日记】":
                    continue
                available = {f"diary_{date}.txt": date for date in wanted}
                entries = [
                    {"date": available[name], "form": form, "file": name}
                    for field, form in (
                        ("compacted_diary_files", "compressed"),
                        ("full_diary_files", "full"),
                    )
                    for name in diagnostics.get(field, [])
                    if name in available
                ]
                present = {entry["date"] for entry in entries}
                matches.append(
                    (
                        stamp == when,
                        "\n\n".join([parts[0], RECENT_MEMORY_USAGE_RULES, parts[2]]),
                        {
                            "source": "recorded_turn",
                            "log": relative.as_posix(),
                            "line": number,
                            "turn_id": row.get("turn_id"),
                            "recorded_time": stamp.isoformat(),
                            "entries": entries,
                            "missing_dates": [
                                date for date in wanted if date not in present
                            ],
                        },
                    )
                )
    exact = [item for item in matches if item[0]]
    candidates = exact or matches
    if len(candidates) == 1:
        _, context, info = candidates[0]
        return context, info
    return None


def _approved_diary(roots, date, when):
    name = f"diary_{date}.txt"
    reviews = []
    for root in roots:
        path = approval_path(root, date)
        review = _manifest(path)
        stamp = parse_message_timestamp(review.get("approved_at"))
        if (
            stamp is not None
            and stamp <= when
            and review.get("status") == "approved"
            and review.get("schema_version") == APPROVAL_SCHEMA_VERSION
            and review.get("memory_day") == date
            and review.get("diary_file") == name
            and review.get("diary_sha256")
        ):
            reviews.append((stamp, path, review))
    if not reviews:
        return None
    _, review_path, review = max(reviews, key=lambda entry: entry[0])
    for root in roots:
        path = root / "diaries" / name
        raw = _read_bytes(path)
        text = _decode(raw)
        if text and hashlib.sha256(raw).hexdigest() == review["diary_sha256"]:
            return path, review_path, review, raw, text
    return None


def _published_summary(roots, date, when, diary_path, diary_text):
    versions = []
    visible_publication = False
    for root in roots:
        summary_path, manifest_path = publication_paths(root, date)
        manifest = _manifest(manifest_path)
        created = parse_message_timestamp(manifest.get("created_at"))
        if not (
            created is not None
            and created <= when
            and manifest.get("status") == "published"
            and manifest.get("schema_version") == SCHEMA_VERSION
            and manifest.get("memory_day") == date
            and manifest.get("diary_file") == diary_path.name
            and manifest.get("summary_file") == summary_path.name
            and manifest.get("diary_sha256") == _text_digest(diary_text)
        ):
            continue
        visible_publication = True
        edited = parse_message_timestamp(manifest.get("human_edited_at"))
        if manifest.get("content_origin") == "human_edited" and edited is None:
            continue
        effective = max(created, edited) if edited else created
        summary = _read(summary_path)
        if (
            effective <= when
            and summary
            and manifest.get("summary_sha256") == _text_digest(summary)
        ):
            versions.append((effective, summary_path, manifest_path, manifest, summary))
    return max(versions, key=lambda entry: entry[0], default=None), visible_publication


def load_replay_diaries(root, scratch, *, when, text, days):
    day = memory_day_for_timestamp(when)
    dates = [
        (day - timedelta(days=offset)).isoformat() for offset in range(days, 0, -1)
    ]
    recorded = _logged_diaries(root, when, day, text, dates)
    if recorded is not None:
        return recorded

    backups = root / ".client_edit_backups"
    roots = [
        root,
        *sorted(p for p in backups.glob("*") if p.is_dir() and not p.is_symlink()),
    ]
    staged = {}
    omitted = {}
    for date in dates:
        original = _approved_diary(roots, date, when)
        if original is None:
            omitted[date] = "no_verified_approved_original_at_turn"
            continue
        diary, review_path, review, raw, diary_text = original
        summary, existed = _published_summary(roots, date, when, diary, diary_text)
        if existed and summary is None:
            omitted[date] = "no_verified_copy_of_published_compression_at_turn"
            continue

        diary_copy = scratch / "diaries" / diary.name
        diary_copy.parent.mkdir(parents=True, exist_ok=True)
        diary_copy.write_bytes(raw)
        review_copy = approval_path(scratch, date)
        review_copy.parent.mkdir(parents=True, exist_ok=True)
        review_copy.write_text(json.dumps(review), encoding="utf-8")
        source = {
            "date": date,
            "original": diary.relative_to(root).as_posix(),
            "approval": review_path.relative_to(root).as_posix(),
            "approved_at": review["approved_at"],
            "original_sha256": review["diary_sha256"],
        }
        if summary:
            effective, summary_path, manifest_path, manifest, body = summary
            summary_copy, manifest_copy = publication_paths(scratch, date)
            summary_copy.parent.mkdir(parents=True, exist_ok=True)
            summary_copy.write_text(body, encoding="utf-8")
            manifest_copy.write_text(json.dumps(manifest), encoding="utf-8")
            source.update(
                summary=summary_path.relative_to(root).as_posix(),
                publication=manifest_path.relative_to(root).as_posix(),
                version_at=effective.isoformat(),
                summary_sha256=manifest["summary_sha256"],
            )
        staged[date] = source

    result = load_recent_memory_context(scratch, days=days, reference_time=when)
    return result.context, {
        "source": "verified_publications",
        "entries": [
            {
                **staged[entry.period_start.isoformat()],
                "form": "compressed"
                if entry.source_kind == "recent_diary_context"
                else "full",
            }
            for entry in result.diary_entries
        ],
        "missing_dates": result.missing_diary_dates,
        "missing_reasons": omitted,
        "warnings": result.warnings,
    }
