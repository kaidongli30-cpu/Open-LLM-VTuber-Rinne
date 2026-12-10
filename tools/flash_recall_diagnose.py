"""Observe the actual flash-recall decision and probe bypassed semantic searches."""

from __future__ import annotations

from statistics import mean, pstdev
from time import perf_counter_ns
from unittest.mock import patch


def _lexical(matches):
    return [
        {"id": m.card.identifier, "score": m.score, "gate": m.gate, "keys": list(m.keys)}
        for m in matches
    ]


def _semantic(scores):
    raw = [similarity for _, similarity, _ in scores]
    return {
        "count": len(scores),
        "raw_mean": mean(raw) if raw else None,
        "raw_sd": pstdev(raw) if raw else None,
        "top_10": [
            {"id": card.identifier, "raw": similarity, "weighted": adjusted}
            for card, similarity, adjusted in scores[:10]
        ],
        # Lets a scorer check a card's exact position without supplying an answer to this tool.
        "ranked_ids": [card.identifier for card, _, _ in scores],
    }


def diagnose_turn(recall, history, character, metadata, text, timestamp):
    # Exam replays one turn at a time in their own process.
    from open_llm_vtuber.memory.flash_semantic import semantic_intent

    original_rank = recall._rank
    original_merge = recall._merge_semantic
    trace = {"intent": None, "early_return": None, "lexical": [], "before_cap": []}
    rank_input = None
    scores = None
    merge_used = False

    def merge(ranked, semantic_scores, cue, intent):
        nonlocal scores, merge_used
        scores = semantic_scores
        merge_used = True
        trace["lexical"] = _lexical(ranked)
        lexical_ids = {m.card for m in ranked}
        trace["lexical_semantic_raw"] = {
            card.identifier: raw for card, raw, _ in scores if card in lexical_ids
        }
        return original_merge(ranked, semantic_scores, cue, intent)

    def rank(index, query, previous, day):
        nonlocal rank_input
        rank_input = (index, query, previous, day)
        result = original_rank(index, query, previous, day)
        trace["before_cap"] = _lexical(result)
        if not merge_used:
            trace["lexical"] = _lexical(result)
        return result

    with patch.object(recall, "_rank", rank), patch.object(recall, "_merge_semantic", merge):
        started = perf_counter_ns()
        decision = recall.recall_for_turn(history, character, metadata, text, timestamp)
        elapsed_ms = (perf_counter_ns() - started) / 1_000_000

    trace["semantic_ran"] = merge_used
    trace["semantic_probe_ms"] = None
    if rank_input is None:
        trace["early_return"] = decision.reason or decision.status
    else:
        index, query, previous, day = rank_input
        cue = recall.time_cue(query, day)
        intent = semantic_intent(query, cue)
        trace["intent"] = intent
        if recall.clearly_new(query) and not cue.reference:
            trace["early_return"] = "clearly_new"
        elif (cue.fresh_report or recall._FRESH_REPORT.search(query)) and not (
            cue.reference or recall.points_to_previous(query) or recall._CONTINUATION.search(query)
        ):
            trace["early_return"] = "fresh_report"
        if scores is None and index.semantic is not None:
            prior = previous() if previous is not None else ()
            if isinstance(prior, str):
                prior = (prior,)
            preceding = recall._PLACEHOLDER.sub(" ", prior[0]) if prior else ""
            earlier = recall._PLACEHOLDER.sub(" ", prior[1]) if len(prior) > 1 else ""
            context = "。".join(
                part.rstrip("。") for part in (earlier[-100:], preceding[-170:]) if part
            )
            started = perf_counter_ns()
            scores = index.semantic.rank(query, context, day, cue, intent)
            scores = getattr(scores, "best", scores)
            trace["semantic_probe_ms"] = (perf_counter_ns() - started) / 1_000_000
    trace["semantic"] = _semantic(scores or [])
    trace["final"] = _lexical(decision.candidates)
    trace["decision"] = {"status": decision.status, "reason": decision.reason, "gate": decision.gate}
    return decision, elapsed_ms, trace
