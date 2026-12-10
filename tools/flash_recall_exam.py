"""Replay independent flash-recall turns against a checkout and read-only snapshot."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns, sleep
from types import SimpleNamespace


def read_items(path, time_context):
    groups = defaultdict(list)
    ids = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                stamp = time_context.parse_message_timestamp(item["time"])
                item_id = item["id"]
                channel = item.get("channel", "desktop")
                if (
                    stamp is None
                    or not isinstance(item_id, str)
                    or not item_id
                    or item_id in ids
                    or not isinstance(item["text"], str)
                    or ("prev" in item and not isinstance(item["prev"], str))
                    or ("prev2" in item and not isinstance(item["prev2"], str))
                    or channel not in ("desktop", "qq")
                ):
                    raise ValueError
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"Invalid exam item on line {line_no}") from exc
            ids.add(item_id)
            day = time_context.memory_day_for_timestamp(stamp)
            groups[day].append((line_no, item, stamp))
    if not ids:
        raise ValueError("The exam contains no items")
    return groups


def character_profile(snapshot, model_cache_dir=None, semantic_cache=None):
    profile_path = snapshot / "flash_exam_profile.json"
    profile = (
        json.loads(profile_path.read_text(encoding="utf-8-sig"))
        if profile_path.is_file()
        else {}
    )
    retrieval = SimpleNamespace(
        enabled=profile.get("retrieval_enabled", True),
        flash_recall_enabled=profile.get("flash_recall_enabled", True),
        model_cache_dir=model_cache_dir,
        flash_semantic_cache=semantic_cache,
    )
    character = SimpleNamespace(
        conf_uid="exam",
        character_name=profile.get("character_name", ""),
        human_name=profile.get("human_name", ""),
        agent_config=SimpleNamespace(
            agent_settings=SimpleNamespace(
                basic_memory_agent=SimpleNamespace(long_term_memory_retrieval=retrieval)
            )
        ),
    )
    return character, retrieval


def copy_published_cards(snapshot, history, day):
    relative = Path("events") / "child_events"
    events = history / relative
    events.mkdir(parents=True)
    count = 0
    for cards in sorted((snapshot / relative).glob("*/事件TXT")):
        try:
            card_day = date.fromisoformat(cards.parent.name)
        except ValueError:
            continue
        if card_day.isoformat() != cards.parent.name or card_day >= day:
            continue
        destination = events / cards.parent.name / cards.name
        destination.mkdir(parents=True)
        for card in cards.glob("*.txt"):
            shutil.copyfile(card, destination / card.name)
            count += 1
        sidecar = cards.parent / "提起说法.json"
        if sidecar.is_file():
            shutil.copyfile(sidecar, destination.parent / sidecar.name)
    return count


def copy_prior_chat(snapshot, history, day, time_context):
    # Recall's archive frequencies are counted over completed memory days.
    archives = sorted(snapshot.glob("past_history/*.json")) + sorted(snapshot.glob("*.json"))
    for archive in archives:
        try:
            data = json.loads(archive.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, list):
            continue
        prior = []
        for item in data:
            if not isinstance(item, dict):
                continue
            stamp = time_context.parse_message_timestamp(item.get("timestamp"))
            if stamp is not None and time_context.memory_day_for_timestamp(stamp) < day:
                prior.append(item)
        if prior:
            target = history / archive.relative_to(snapshot)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(prior, ensure_ascii=False), encoding="utf-8")


def wait_for_index(recall, time_context, history, character):
    start = monotonic()
    recall.warm_up(character)
    service = recall._service(history)
    names = (character.character_name, character.human_name)
    deadline = start + 900
    lexical_ms = None
    while monotonic() < deadline:
        index = service.refresh(time_context.memory_day_for_timestamp(datetime.now()), names)
        if index is not None:
            if lexical_ms is None:
                lexical_ms = (monotonic() - start) * 1000
            semantic = getattr(index, "semantic_state", "unavailable")
            body_status = getattr(index, "body_state", "unavailable")
            if semantic != "pending" and body_status != "pending":
                return {
                    "lexical_ms": round(lexical_ms, 3),
                    "semantic": semantic,
                    "semantic_build_ms": getattr(index, "semantic_build_ms", None),
                    "encoded_cards": index.semantic.built_cards if semantic == "ready" else None,
                    "body": body_status,
                    "body_build_ms": getattr(index, "body_build_ms", None),
                    "body_encoded_cards": index.body_semantic.built_cards if body_status == "ready" else None,
                }
        sleep(0.025)
    raise RuntimeError("Flash-recall index did not warm up")


async def replay_day(
    recall, time_context, snapshot, run, day, items, character, retrieval, state_bytes=None, *,
    continuous=False, index_states=None, diagnose=False,
):
    history = run / "chat_history" / character.conf_uid
    count = copy_published_cards(snapshot, history, day)
    copy_prior_chat(snapshot, history, day, time_context)
    os.environ["RINNE_DATA_ROOT"] = str(run)
    enabled = retrieval.enabled and getattr(retrieval, "flash_recall_enabled", False)
    start = perf_counter_ns()
    index_state = wait_for_index(recall, time_context, history, character) if enabled else None
    if index_states is not None:
        index_states[day.isoformat()] = index_state
    warmup_ms = round((perf_counter_ns() - start) / 1_000_000, 3) if enabled else None

    state = history / "flash_recall" / getattr(recall, "STATE_FILE", "state.json")
    if state_bytes is not None:
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_bytes(state_bytes)
    rows = {}
    try:
        for line_no, item, stamp in items:
            if not continuous:
                state.unlink(missing_ok=True)
            channel = item.get("channel", "desktop")
            metadata = {"source_channel": channel}
            if "prev" in item:
                metadata["previous_user_text"] = item["prev"]
            if "prev2" in item:
                metadata["previous_previous_user_text"] = item["prev2"]

            start = perf_counter_ns()
            decision = recall.RecallDecision("skipped", "disabled")
            diagnostic = None
            if enabled and diagnose:
                from flash_recall_diagnose import diagnose_turn

                decision, elapsed_ms, diagnostic = await asyncio.to_thread(
                    diagnose_turn, recall, history, character, metadata, item["text"], item["time"]
                )
            else:
                if enabled:
                    decision = await asyncio.to_thread(
                        recall.recall_for_turn, history, character, metadata, item["text"], item["time"]
                    )
                elapsed_ms = (perf_counter_ns() - start) / 1_000_000

            fields = decision.trial_fields()
            cards = []
            ranked = [match.card for match in getattr(decision, "candidates", ())]
            if not ranked and decision.card is not None:
                ranked = [decision.card]
            for card in ranked:
                if card.day >= day:
                    raise RuntimeError("Recall handed an unpublished card")
                cards.append({
                    "file": card.filename,
                    "day": card.day.isoformat(),
                    "title": card.title,
                })
            gate = getattr(decision, "gate", None)
            if gate is None and cards:
                gate = "rare_key_and_cooldown"
            rows[line_no] = {
                "id": item["id"],
                "time": stamp.isoformat(),
                "channel": channel,
                "cards": cards,
                "candidate_ids": [card.identifier for card in ranked],
                "candidate_evidence": fields.get("candidates", []),
                "prompt": decision.prompt,
                "status": decision.status,
                "reason": decision.reason or ("no_eligible_match" if not cards else None),
                "opened_keys": fields["opened_keys"],
                "gate": gate,
                "evidence": fields.get("evidence"),
                "elapsed_ms": round(elapsed_ms, 3),
                "card_availability": {
                    "rule": "Card day becomes available at 03:00 local time the next day (inclusive)",
                    "last_available_day": (day - timedelta(days=1)).isoformat(),
                    "visible_cards": count,
                },
                "layer2": {"status": "not_used"},
            }
            if diagnose:
                rows[line_no]["diagnosis"] = diagnostic if diagnostic is not None else {
                    "early_return": "disabled",
                }
    finally:
        recall._services.pop(history, None)
    return rows, warmup_ms, state.read_bytes() if continuous and state.exists() else None


def isolate_credentials():
    for name in tuple(os.environ):
        if any(part in name.upper() for part in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            del os.environ[name]
    os.environ["RINNE_OPENAI_API_KEY"] = " "
    os.environ["RINNE_OFFICIAL_ANTHROPIC_KEY"] = " "


async def run_exam(args):
    sys.path.insert(0, str(args.repo / "src"))
    isolate_credentials()
    sys.dont_write_bytecode = True
    import jieba
    from open_llm_vtuber.memory import flash_recall, message_time_context

    groups = read_items(args.items, message_time_context)
    rows = {}
    index_warmup = {}
    semantic_warmup = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="flash-exam-", dir=args.out.parent) as temp:
        temp = Path(temp)
        jieba.dt.tmp_dir = str(temp)
        cache = args.semantic_cache or temp / "semantic_vectors.npz"
        character, retrieval = character_profile(args.snapshot, args.model_cache, cache)
        state_bytes = None
        for day, items in sorted(groups.items()):
            if args.continuous:
                items = sorted(items, key=lambda entry: (entry[2], entry[0]))
            run = temp / day.isoformat()
            day_rows, warmup_ms, state_bytes = await replay_day(
                flash_recall, message_time_context, args.snapshot, run, day, items, character, retrieval,
                state_bytes, continuous=args.continuous, index_states=semantic_warmup,
                diagnose=args.diagnose,
            )
            rows.update(day_rows)
            index_warmup[day.isoformat()] = warmup_ms
            shutil.rmtree(run)
        durations = sorted(row["elapsed_ms"] for row in rows.values())
        summary = {
            "summary": {
                "items": len(rows),
                "median_ms": round(median(durations), 3),
                "p95_ms": durations[math.ceil(len(durations) * 0.95) - 1],
                "p95_method": "nearest_rank",
                "index_warmup_included": False,
                "index_warmup_ms_by_day": index_warmup,
                "semantic_warmup_by_day": semantic_warmup,
                "continuous_cooldown": args.continuous,
            }
        }
        result = temp / "result.jsonl"
        with result.open("w", encoding="utf-8", newline="\n") as stream:
            for number in sorted(rows):
                stream.write(json.dumps(rows[number], ensure_ascii=False) + "\n")
            stream.write(json.dumps(summary, ensure_ascii=False) + "\n")
        result.replace(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("repo", "snapshot", "items", "out"):
        parser.add_argument(f"--{flag}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--continuous", action="store_true", help="Keep the cooldown ledger between turns")
    parser.add_argument("--diagnose", action="store_true", help="Record retrieval stages and probe bypassed semantic searches")
    parser.add_argument("--model-cache", type=Path, help="Local Hugging Face model cache (CPU only)")
    parser.add_argument("--semantic-cache", type=Path, help="Optional reusable vector cache outside the snapshot")
    args = parser.parse_args()
    if not (args.repo / "src" / "open_llm_vtuber" / "memory" / "flash_recall.py").is_file():
        parser.error("--repo must contain the flash-recall implementation")
    if not (args.snapshot / "events" / "child_events").is_dir():
        parser.error("--snapshot must point to the character history root")
    if args.out == args.items or any(args.out.is_relative_to(p) for p in (args.repo, args.snapshot)):
        parser.error("--out must be separate from the input, code checkout and snapshot")
    if args.semantic_cache is not None:
        args.semantic_cache = args.semantic_cache.resolve()
        if args.semantic_cache in (args.items, args.out) or any(
            args.semantic_cache.is_relative_to(root) for root in (args.repo, args.snapshot)
        ):
            parser.error("--semantic-cache must be separate from the inputs, code and snapshot")
    if args.model_cache is None:
        candidates = [args.repo / "models" / "huggingface", Path.home() / ".cache/huggingface/hub"]
        if runtime := os.environ.get("RINNE_RUNTIME_ROOT"):
            candidates.insert(0, Path(runtime) / "models" / "huggingface")
        if hub := os.environ.get("HF_HUB_CACHE"):
            candidates.insert(0, Path(hub))
        args.model_cache = next((p for p in candidates if (p / "models--BAAI--bge-base-zh-v1.5").is_dir()), None)
    if args.diagnose:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        if not (args.repo / "src/open_llm_vtuber/memory/flash_semantic.py").is_file():
            parser.error("--diagnose needs a checkout with the round-six semantic retrieval")
    asyncio.run(run_exam(args))


if __name__ == "__main__":
    main()
