"""Build one isolated text-turn prompt and optionally try it on the configured relay."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit


CHECKOUT = Path(__file__).resolve().parents[1]
RELAY_HOST = "apinebula.ai"
RELAY_MODEL = "claude-opus-4-6"
MEMORY_TOOLS = frozenset({"search_long_term_memory", "search_recent_diary_detail"})
PERSONA_SECTION = re.compile(r"(?m)^【([^】\n]+)】[ \t]*(?:\n|$)")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, type=Path, help="Read-only character conf.yaml"
    )
    parser.add_argument(
        "--snapshot", required=True, type=Path, help="Character history snapshot"
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", help="The current user's sentence")
    inputs.add_argument(
        "--cases",
        type=Path,
        help="JSONL cases with id and text, and optional time, channel and prev",
    )
    parser.add_argument("--prev", help="Override the preceding user sentence")
    parser.add_argument("--time", help="Turn time in ISO 8601, defaults to now")
    parser.add_argument("--channel", choices=("desktop", "qq"), default="desktop")
    parser.add_argument(
        "--layer2", type=Path, help="Exact Layer 2 text for a historical turn"
    )
    parser.add_argument(
        "--persona", type=Path, help="Exact already-assembled persona, if available"
    )
    parser.add_argument(
        "--recall-persona",
        type=Path,
        help="Replacement body of the persona's 【回忆】 section",
    )
    parser.add_argument(
        "--diary-source",
        type=Path,
        help="Read-only source of diary approvals, publications and turn logs; defaults to --snapshot",
    )
    parser.add_argument(
        "--model-cache",
        type=Path,
        help="Use an existing local BGE cache for flash recall",
    )
    parser.add_argument(
        "--call-relay", action="store_true", help="Send one paid first request"
    )
    parser.add_argument(
        "--max-calls", type=int, help="Explicit cap for paid HTTP attempts"
    )
    args = parser.parse_args(argv)
    if args.call_relay and (args.max_calls is None or args.max_calls < 1):
        parser.error("--call-relay requires an explicit positive --max-calls")
    if not args.call_relay and args.max_calls is not None:
        parser.error("--max-calls applies only with --call-relay")
    if args.text is not None and not args.text.strip():
        parser.error("--text must contain the current turn")
    return args


def configured_relay(character):
    agent = character["agent_config"]
    return agent["llm_configs"].get("openai_compatible_llm", {})


def paid_destination(relay):
    url = urlsplit(relay.get("base_url") or "")
    key = (relay.get("llm_api_key") or "").strip()
    if (
        relay.get("model") != RELAY_MODEL
        or url.scheme != "https"
        or url.netloc.casefold() != RELAY_HOST
        or url.path.rstrip("/") != "/v1"
        or url.query
        or url.fragment
        or not key
    ):
        raise ValueError(
            "Paid preview requires the configured Opus 4.6 APINebula HTTPS relay and its key"
        )
    return f"https://{RELAY_HOST}/v1/chat/completions", key


def send_one(relay, payload, max_calls):
    if max_calls is None or max_calls < 1:
        raise ValueError("A positive HTTP attempt cap is required")
    destination, key = paid_destination(relay)
    if payload.get("model") != RELAY_MODEL:
        raise ValueError("Only the configured Opus 4.6 relay model may be called")

    import httpx

    # This is the only outbound request. No app routing, proxies, redirects or retry.
    try:
        with httpx.Client(
            trust_env=False, follow_redirects=False, timeout=120
        ) as client:
            response = client.post(
                destination,
                headers={"Authorization": f"Bearer {key}"},
                json=payload,
            )
            response.raise_for_status()
            body = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RuntimeError(
            f"Relay request failed after one HTTP attempt ({type(exc).__name__})"
        ) from None
    choice = body["choices"][0]
    reply = choice["message"]
    return {
        "http_attempts": 1,
        "finish_reason": choice.get("finish_reason"),
        "answer": reply.get("content"),
        "tool_calls": reply.get("tool_calls") or [],
        "usage": body.get("usage"),
    }


def replace_recall_persona(persona, fragment_path):
    if fragment_path is None:
        return persona
    replacement = fragment_path.read_text(encoding="utf-8-sig").strip()
    if not replacement or PERSONA_SECTION.search(replacement):
        raise ValueError(
            "--recall-persona requires a nonempty section body without a heading"
        )
    sections = list(PERSONA_SECTION.finditer(persona))
    indices = [index for index, section in enumerate(sections) if section[1] == "回忆"]
    if len(indices) != 1:
        raise ValueError("The persona must contain exactly one 【回忆】 heading")
    index = indices[0]
    start = sections[index].end()
    end = sections[index + 1].start() if index + 1 < len(sections) else len(persona)
    separator = "\n\n" if end < len(persona) else ""
    after_heading = "" if persona[:start].endswith("\n") else "\n"
    return persona[:start] + after_heading + replacement + separator + persona[end:]


def persona_prompt(config, config_path, override, recall_override=None):
    if override is not None:
        return replace_recall_persona(
            override.read_text(encoding="utf-8-sig"), recall_override
        )
    from open_llm_vtuber.live2d_model import Live2dModel
    from open_llm_vtuber.rinne_renderer_profile import active_rinne_emotion_map
    from prompts import prompt_loader

    character = config["character_config"]
    persona = replace_recall_persona(character["persona_prompt"], recall_override)
    # Same static tool-prompt rules as ServiceContext.construct_system_prompt.
    for name, filename in (
        config.get("system_config", {}).get("tool_prompts", {}).items()
    ):
        if name in {
            "group_conversation_prompt",
            "proactive_speak_prompt",
            "mcp_prompt",
        }:
            continue
        prompt = prompt_loader.load_util(filename)
        if name == "live2d_expression_prompt":
            model_name = character["live2d_model_name"]
            model_dict = config_path.parent / "model_dict.json"
            if not model_dict.is_file():
                model_dict = CHECKOUT / "model_dict.json"
            model = Live2dModel(
                model_name,
                model_dict_path=str(model_dict),
                emotion_map_override=active_rinne_emotion_map(model_name),
            )
            prompt = prompt.replace("[<insert_emomap_keys>]", model.emo_str)
        persona += prompt
    return persona


def prior_messages(snapshot, when, previous):
    from open_llm_vtuber.memory.today_history_loader import TodayHistoryLoader
    from open_llm_vtuber.official_route.reasoning_tag_filter import (
        strip_reasoning_tags_from_history,
    )

    history = [
        {
            "role": turn.role,
            "content": turn.content,
            "timestamp": turn.timestamp.isoformat(),
        }
        for turn in TodayHistoryLoader(snapshot).load(reference_time=when).turns
        if turn.timestamp < when
    ]
    if previous is not None:
        # A supplied line models a new user utterance immediately before the test turn.
        if previous and (
            not history
            or history[-1].get("content") != previous
            or history[-1]["role"] != "user"
        ):
            history.append({"role": "user", "content": previous})
    else:
        previous = next(
            (row["content"] for row in reversed(history) if row["role"] == "user"), ""
        )
    return strip_reasoning_tags_from_history(history), previous


def unavailable_tool(*_args, **_kwargs):
    raise RuntimeError("Tool execution is disabled in the first-request preview")


def compose_relay_request(
    *,
    text,
    when,
    history,
    persona,
    recent_memory,
    human_name,
    metadata,
    settings,
    relay,
    retrieval,
    probe=None,
):
    from open_llm_vtuber.agent.agents import basic_memory_agent as basic
    from open_llm_vtuber.conversations.conversation_utils import create_batch_input
    from open_llm_vtuber.memory.cloud_memory_tool import (
        CloudLongTermMemoryTool,
        LongTermRecallPolicy,
        classify_long_term_recall_policy,
    )
    from open_llm_vtuber.memory.recent_diary_recall import RecentDiaryRecallTool

    agent = object.__new__(basic.BasicMemoryAgent)
    agent._system = persona
    agent._recent_memory_context = recent_memory
    agent._memory = history
    agent._llm = object()
    agent._use_mcpp = settings.get("use_mcpp", False)
    agent._relay_companion_tone_enabled = settings.get(
        "relay_companion_tone_enabled", False
    )
    policy = classify_long_term_recall_policy(text, history=history)
    tools, instructions = [], []
    if agent._use_mcpp:
        tools.append(basic._capability_request_schema("OpenAI"))
    memory = None
    if retrieval.enabled and policy is not LongTermRecallPolicy.OFF:
        memory = CloudLongTermMemoryTool(
            unavailable_tool, turn_started_perf=0, recall_policy=policy
        )
        diary = RecentDiaryRecallTool(unavailable_tool, turn_started_perf=0)
        metadata = {
            **metadata,
            "long_term_memory_tool": memory,
            "recent_diary_recall_tool": diary,
        }
        tools.extend([memory.openai_schema, diary.openai_schema])
        instructions.extend([diary.decision_instructions, memory.decision_instructions])

    batch = create_batch_input(
        input_text=text, images=None, from_name=human_name, metadata=metadata
    )

    class PreviewClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return when.astimezone(tz)

    with patch.object(basic, "datetime", PreviewClock):
        messages = agent._prepare_relay_history(agent._to_messages(batch), batch)
    system = agent._finalize_request_system_prompt(
        "\n\n".join(
            part
            for part in [agent._relay_request_system_prompt(), *instructions]
            if part
        )
    )
    payload = {
        "model": relay.get("model"),
        "messages": [{"role": "system", "content": system}, *messages],
        "temperature": relay.get("temperature", 0.7),
        "stream": False,
    }
    if relay.get("thinking") is not None:
        payload["thinking"] = {"type": "enabled" if relay["thinking"] else "disabled"}
    if tools:
        payload["tools"] = tools
    if memory is not None and memory.force_first_call:
        payload["tool_choice"] = {"type": "function", "function": {"name": memory.name}}
    if probe is not None:
        probe.update(
            policy=policy.value,
            forced_tool=memory.name
            if memory is not None and memory.force_first_call
            else None,
            decision_instructions=[
                instruction for instruction in instructions if instruction
            ],
            tool_description_paths={
                tool["function"]["name"]: f"$.tools[{index}].function.description"
                for index, tool in enumerate(tools)
                if tool.get("function", {}).get("name") in MEMORY_TOOLS
            },
            status="not_sent",
            memory_called=None,
            memory_tool_names=None,
        )
    return payload


async def preview(args, config, exam, *, semantic_cache=None):
    import jieba
    from open_llm_vtuber.agent_runtime.text_turn import QQ_TEXTING_SYSTEM_INSTRUCTION
    from open_llm_vtuber.config_manager.agent import LongTermMemoryRetrievalConfig
    from open_llm_vtuber.conversations.attention_slot import (
        CARD_INSTRUCTION_END,
        CARD_INSTRUCTION_START,
        SceneCardStore,
        build_response_reminder,
        render_previous_card,
    )
    from open_llm_vtuber.conversations.scene_continuity import (
        decide_scene_continuity_instruction,
    )
    from open_llm_vtuber.memory import flash_recall, message_time_context
    from open_llm_vtuber.memory.layer2_context import (
        load_current_layer2_context,
        load_layer2_publication_as_of,
    )
    from open_llm_vtuber.memory.mandatory_response_rules import (
        load_mandatory_response_rules,
    )
    from tools.flash_recall_diaries import load_replay_diaries

    snapshot = args.snapshot.resolve()
    if not (snapshot / "events" / "child_events").is_dir():
        raise ValueError("--snapshot must be the character history root")
    when = (
        message_time_context.parse_message_timestamp(args.time)
        if args.time
        else datetime.now().astimezone()
    )
    if when is None:
        raise ValueError("--time must be a valid ISO 8601 timestamp")
    diary_source = args.diary_source.resolve() if args.diary_source else snapshot
    if not diary_source.is_dir():
        raise ValueError("--diary-source must be a character history directory")
    day = message_time_context.memory_day_for_timestamp(when)
    today = message_time_context.memory_day_for_timestamp(datetime.now().astimezone())
    history, previous = prior_messages(snapshot, when, args.prev)
    character = config["character_config"]
    settings = character["agent_config"]["agent_settings"]["basic_memory_agent"]
    retrieval = LongTermMemoryRetrievalConfig.model_validate(
        settings.get("long_term_memory_retrieval", {})
    )
    embedding_settings = {"model_cache_dir": None}
    if args.model_cache is not None:
        _, exam_retrieval = exam.character_profile(
            snapshot, model_cache_dir=args.model_cache.resolve()
        )
        embedding_settings = {
            "model_cache_dir": exam_retrieval.model_cache_dir,
            "flash_semantic_cache": semantic_cache,
            "embedding_device": "cpu",
        }
    retrieval = SimpleNamespace(**{**retrieval.model_dump(), **embedding_settings})
    remind = decide_scene_continuity_instruction(
        snapshot, source_channel=args.channel, reference_time=when
    )
    layer2_settings = character.get("layer2_memory_generation", {})
    layer2 = ""
    layer2_info = {"status": "disabled"}
    if args.layer2:
        layer2 = args.layer2.read_text(encoding="utf-8-sig")
        layer2_info = {"status": "supplied"}
    elif layer2_settings.get("enabled") and layer2_settings.get(
        "inject_into_conversation", True
    ):
        layer2_result = (
            load_layer2_publication_as_of(snapshot, day - timedelta(days=1))
            if day < today
            else load_current_layer2_context(snapshot)
        )
        layer2 = layer2_result.context
        layer2_info = {
            "status": layer2_result.diagnostics.get("status"),
            "as_of_date": layer2_result.diagnostics.get("as_of_date"),
            "source": layer2_result.diagnostics.get("context_source"),
        }
    rules = load_mandatory_response_rules(snapshot).context
    metadata = {
        "source_channel": args.channel,
        "layer2_user_background": layer2,
        "mandatory_response_rules": rules,
        "scene_continuity_system_instruction": remind.instruction,
    }
    if args.channel == "qq":
        metadata["channel_system_instruction"] = QQ_TEXTING_SYSTEM_INSTRUCTION
    if settings.get("response_reminder_enabled") and rules:
        metadata["response_reminder"] = build_response_reminder(rules)
    if settings.get("scene_card_enabled"):
        metadata["scene_card_instruction"] = (
            CARD_INSTRUCTION_START
            if settings.get("scene_card_position") == "start"
            else CARD_INSTRUCTION_END
        )
        if card := SceneCardStore(snapshot).load_fresh(when):
            metadata["scene_card_previous_text"] = render_previous_card(
                card["card_lines"], card["written_at"]
            )
    profile = SimpleNamespace(
        conf_uid="preview",
        character_name=character.get("character_name", ""),
        human_name=character.get("human_name", "Human"),
        agent_config=SimpleNamespace(
            agent_settings=SimpleNamespace(
                basic_memory_agent=SimpleNamespace(long_term_memory_retrieval=retrieval)
            )
        ),
    )
    item = {
        "id": getattr(args, "case_id", "preview"),
        "text": args.text,
        "prev": previous,
        "time": when.isoformat(),
        "channel": args.channel,
    }
    with TemporaryDirectory(prefix="flash-preview-", dir=CHECKOUT.parent) as scratch:
        if args.model_cache is None:
            retrieval.model_cache_dir = Path(scratch) / "disabled-model-cache"
        # Chat and cooldown writes, window lookups and the jieba cache stay in scratch.
        with (
            patch.dict(os.environ, {"RINNE_DATA_ROOT": scratch}),
            patch.object(jieba.dt, "tmp_dir", scratch),
        ):
            recent_memory, diary_info = (
                load_replay_diaries(
                    diary_source,
                    Path(scratch) / "diary_replay",
                    when=when,
                    text=args.text,
                    days=retrieval.recent_memory_days,
                )
                if retrieval.enabled
                else ("", {"source": "disabled", "entries": [], "missing_dates": []})
            )
            index_states = {}
            rows, _, _ = await exam.replay_day(
                flash_recall,
                message_time_context,
                snapshot,
                Path(scratch),
                day,
                [(1, item, when)],
                profile,
                retrieval,
                index_states=index_states,
            )
            row = rows[1]
            if row["prompt"]:
                metadata["flash_recall_card"] = row["prompt"]
            probe = {}
            payload = compose_relay_request(
                text=args.text,
                when=when,
                history=history,
                persona=persona_prompt(
                    config, args.config.resolve(), args.persona, args.recall_persona
                ),
                recent_memory=recent_memory,
                human_name=profile.human_name,
                metadata=metadata,
                settings=settings,
                relay=configured_relay(character),
                retrieval=retrieval,
                probe=probe,
            )
    return {
        "id": item["id"],
        "time": when.isoformat(),
        "channel": args.channel,
        "scope": "first text request; local tool continuations, live screen and dynamic MCP context excluded",
        "layer2": layer2_info,
        "recent_diaries": diary_info,
        "flash_recall": row,
        "flash_index": index_states.get(day.isoformat()),
        "tool_probe": probe,
        "request": payload,
    }


def case_arguments(args):
    if args.cases is None:
        return [args]
    cases = []
    ids = set()
    with args.cases.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                case_id, text = row["id"], row["text"]
                overrides = {
                    name: row[name]
                    for name in ("prev", "time", "channel")
                    if name in row
                }
                if (
                    not isinstance(case_id, str)
                    or not case_id.strip()
                    or case_id in ids
                    or not isinstance(text, str)
                    or not text.strip()
                    or any(not isinstance(value, str) for value in overrides.values())
                    or overrides.get("channel", args.channel) not in {"desktop", "qq"}
                ):
                    raise ValueError
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid preview case on line {number}") from exc
            ids.add(case_id)
            cases.append(
                SimpleNamespace(
                    **{**vars(args), **overrides, "text": text, "case_id": case_id}
                )
            )
    if not cases:
        raise ValueError("--cases contains no turns")
    return cases


def record_reply(output, reply):
    output["reply"] = reply
    names = [
        call.get("function", {}).get("name")
        for call in reply["tool_calls"]
        if isinstance(call, dict) and isinstance(call.get("function"), dict)
    ]
    memory_names = [name for name in names if name in MEMORY_TOOLS]
    output["tool_probe"].update(
        status="received_first_reply",
        memory_called=bool(memory_names),
        memory_tool_names=memory_names,
    )


async def run_cases(args, config, exam, relay, cases, semantic_cache):
    for case in cases:
        output = await preview(case, config, exam, semantic_cache=semantic_cache)
        output["mode"] = "relay" if args.call_relay else "dry"
        if args.call_relay:
            try:
                record_reply(output, send_one(relay, output["request"], args.max_calls))
            except RuntimeError as error:
                output["tool_probe"].update(
                    status="relay_request_failed", error=str(error)
                )
                print(
                    json.dumps(
                        output, ensure_ascii=False, indent=None if args.cases else 2
                    ),
                    flush=True,
                )
                raise
        print(
            json.dumps(output, ensure_ascii=False, indent=None if args.cases else 2),
            flush=True,
        )


def main(argv=None):
    args = parse_args(argv)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(CHECKOUT / "src"), str(CHECKOUT), str(CHECKOUT / "tools")]
    import flash_recall_exam as exam
    import yaml

    exam.isolate_credentials()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    relay = configured_relay(config["character_config"])
    cases = case_arguments(args)
    if args.call_relay:
        if len(cases) > args.max_calls:
            raise ValueError("The number of turns exceeds the explicit --max-calls")
        paid_destination(relay)
    if args.model_cache is None:
        asyncio.run(run_cases(args, config, exam, relay, cases, None))
    else:
        with TemporaryDirectory(
            prefix="flash-preview-vectors-", dir=CHECKOUT.parent
        ) as scratch:
            asyncio.run(
                run_cases(
                    args, config, exam, relay, cases, Path(scratch) / "semantic.npz"
                )
            )


if __name__ == "__main__":
    main()
