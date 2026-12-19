import re
import os
from typing import AsyncIterator, Tuple, Callable, List, Union, Dict, Any
from functools import wraps
from .output_types import Actions, SentenceOutput, DisplayText
from ..utils.tts_preprocessor import tts_filter as filter_text
from ..live2d_model import (
    Live2dModel,
    normalize_known_emotion_tags,
    sanitize_preserving_qq_stickers,
)
from ..config_manager import TTSPreprocessorConfig
from ..utils.sentence_divider import SentenceDivider
from ..utils.sentence_divider import SentenceWithTags, TagState
from loguru import logger
from ..privacy_logging import mapping_log_fields, text_log_fields
from ..reply_language import current_reply_language


def sentence_divider(
    faster_first_response: bool = True,
    segment_method: str = "pysbd",
    valid_tags: List[str] = None,
):
    """
    Decorator that transforms token stream into sentences with tags

    Args:
        faster_first_response: bool - Whether to enable faster first response
        segment_method: str - Method for sentence segmentation
        valid_tags: List[str] - List of valid tags to process
    """

    def decorator(
        func: Callable[
            ..., AsyncIterator[Union[str, Dict[str, Any]]]
        ],  # Expects str or dict
    ) -> Callable[
        ..., AsyncIterator[Union[SentenceWithTags, Dict[str, Any]]]
    ]:  # Yields SentenceWithTags or dict
        @wraps(func)
        async def wrapper(
                *args, **kwargs
        ) -> AsyncIterator[Union[SentenceWithTags, Dict[str, Any]]]:
            private_lines = all(
                os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}
                for name in ("RINNE_HEADLESS_PRIVATE_BRIDGE", "RINNE_PRIVATE_BRIDGE_ENABLED")
            )
            divider = SentenceDivider(
                faster_first_response=False if private_lines else faster_first_response,
                segment_method="lines" if private_lines else segment_method,
                valid_tags=valid_tags or [],
                preserve_fragment_whitespace=not private_lines and current_reply_language() == "en",
            )
            stream_from_func = func(*args, **kwargs)
            stats = {"source_chars": 0, "source_line_breaks": 0, "segments": 0}

            async def observed_stream():
                async for item in stream_from_func:
                    if private_lines and isinstance(item, str):
                        stats["source_chars"] += len(item)
                        stats["source_line_breaks"] += item.count("\n")
                    yield item

            complete = False
            try:
                source = observed_stream() if private_lines else stream_from_func
                async for item in divider.process_stream(source):
                    if isinstance(item, SentenceWithTags):
                        if private_lines and any(tag.name == "think" for tag in item.tags):
                            continue
                        stats["segments"] += 1
                        logger.debug(
                            "sentence_divider yielding sentence: text={}, tag_count={}",
                            text_log_fields(item.text),
                            len(item.tags),
                        )
                    elif isinstance(item, dict):
                        logger.debug(
                            "sentence_divider yielding dict: {}", mapping_log_fields(item)
                        )
                    yield item
                complete = True
            finally:
                if private_lines:
                    batch = args[0] if args else kwargs.get("input_data")
                    metadata = getattr(batch, "metadata", None)
                    if isinstance(metadata, dict):
                        metadata["qq_reply_format"] = dict(stats, complete=complete)
                    logger.info("私人 QQ 分行统计：{}", dict(stats, complete=complete))

        return wrapper

    return decorator


def actions_extractor(live2d_model: Live2dModel):
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            stream = func(*args, **kwargs)
            pending_display = ""
            pending_expression = None
            pending_tags = []

            async for item in stream:
                if isinstance(item, SentenceWithTags):
                    normalizer = getattr(
                        live2d_model, "normalize_known_emotion_tags", None
                    )
                    normalized_text = (
                        normalizer(item.text)
                        if callable(normalizer)
                        else normalize_known_emotion_tags(
                            item.text, getattr(live2d_model, "emo_map", None)
                        )
                    )
                    sentence = SentenceWithTags(text=normalized_text, tags=item.tags)
                    # Bracketed emotion labels are a renderer contract.  Keep
                    # registered labels for action extraction, but remove any
                    # provider-invented labels before display, TTS, channel
                    # delivery, and the final response assembled downstream.
                    sanitize = getattr(
                        live2d_model, "remove_unknown_emotion_tags", None
                    )
                    if callable(sanitize):
                        sentence = SentenceWithTags(
                            text=(sanitize_preserving_qq_stickers(sentence.text, sanitize)
                                  if (getattr(args[0] if args else kwargs.get("input_data"), "metadata", None) or {}).get("source_channel") == "qq"
                                  else sanitize(sentence.text)),
                            tags=sentence.tags,
                        )
                    actions = Actions()
                    if not any(
                        tag.state in [TagState.START, TagState.END]
                        for tag in sentence.tags
                    ):
                        expressions = live2d_model.extract_emotion(sentence.text)

                        # Emotion-only and parenthesized action fragments have no
                        # useful playback duration.  Keep their complete display
                        # text and attach it to the next audible semantic unit.
                        cleaned = sentence.text
                        for key in live2d_model.emo_map.keys():
                            cleaned = re.sub(
                                re.escape(f"[{key}]"),
                                "",
                                cleaned,
                                flags=re.IGNORECASE,
                            )
                        cleaned = re.sub(r"[（(][^）)]*[）)]", "", cleaned).strip()
                        has_spoken_content = any(char.isalnum() for char in cleaned)

                        if not has_spoken_content:
                            pending_display += sentence.text
                            pending_tags = sentence.tags
                            if expressions:
                                # With no speech between two labels, the label
                                # nearest to the eventual spoken text wins.
                                pending_expression = expressions[-1]
                            continue

                        if pending_display:
                            joiner = (
                                " "
                                if re.search(r"\([A-Za-z0-9][^()]*\)$", pending_display)
                                and sentence.text[:1].isascii()
                                and (
                                    sentence.text[:1].isalnum()
                                    or sentence.text[:1] in "\"'["
                                )
                                else ""
                            )
                            sentence = SentenceWithTags(
                                text=pending_display + joiner + sentence.text,
                                tags=sentence.tags,
                            )
                            pending_display = ""

                        if expressions:
                            # One playback unit has one effective emotion.  This
                            # keeps frontend visuals and TTS reference routing in
                            # agreement for sequences such as
                            # [surprise](action)[shy]spoken text.
                            actions.expressions = [expressions[-1]]
                            pending_expression = None
                        elif pending_expression is not None:
                            actions.expressions = [pending_expression]
                            pending_expression = None

                    yield sentence, actions
                elif isinstance(item, dict):
                    yield item
                else:
                    logger.warning(
                        f"actions_extractor received unexpected type: {type(item)}"
                    )

            if pending_display:
                actions = Actions()
                if pending_expression is not None:
                    actions.expressions = [pending_expression]
                yield SentenceWithTags(
                    text=pending_display,
                    tags=pending_tags,
                ), actions

        return wrapper
    return decorator


def display_processor():
    """
    Decorator that processes text for display, passing through dicts.
    """

    def decorator(
        func: Callable[
            ..., AsyncIterator[Union[Tuple[SentenceWithTags, Actions], Dict[str, Any]]]
        ],  # Input type hint
    ) -> Callable[
        ...,
        AsyncIterator[
            Union[Tuple[SentenceWithTags, DisplayText, Actions], Dict[str, Any]]
        ],
    ]:  # Output type hint
        @wraps(func)
        async def wrapper(
            *args, **kwargs
        ) -> AsyncIterator[
            Union[Tuple[SentenceWithTags, DisplayText, Actions], Dict[str, Any]]
        ]:  # Yield type hint
            stream = func(*args, **kwargs)

            async for item in stream:
                if (
                    isinstance(item, tuple)
                    and len(item) == 2
                    and isinstance(item[0], SentenceWithTags)
                ):
                    sentence, actions = item
                    text = sentence.text
                    # Handle think tag states
                    for tag in sentence.tags:
                        if tag.name == "think":
                            if tag.state == TagState.START:
                                text = "("
                            elif tag.state == TagState.END:
                                text = ")"

                    text = re.sub(re.escape("[focused]"), "", text, flags=re.IGNORECASE)
                    display = DisplayText(text=text)  # Simplified DisplayText creation
                    yield sentence, display, actions  # Yield the tuple
                elif isinstance(item, dict):
                    # Pass through dictionaries
                    yield item
                else:
                    logger.warning(
                        f"display_processor received unexpected type: {type(item)}"
                    )

        return wrapper

    return decorator


def tts_filter(
    tts_preprocessor_config: TTSPreprocessorConfig = None,
):
    """
    Decorator that filters text for TTS, passing through dicts.
    Skips TTS for think tag content.
    """

    def decorator(
        func: Callable[
            ...,
            AsyncIterator[
                Union[Tuple[SentenceWithTags, DisplayText, Actions], Dict[str, Any]]
            ],
        ],
    ) -> Callable[
        ..., AsyncIterator[Union[SentenceOutput, Dict[str, Any]]]
    ]:
        config = tts_preprocessor_config or TTSPreprocessorConfig()

        @wraps(func)
        async def wrapper(
            *args, **kwargs
        ) -> AsyncIterator[Union[SentenceOutput, Dict[str, Any]]]:
            stream = func(*args, **kwargs)

            # 跨句追踪括号状态
            in_parenthesis = False

            async for item in stream:
                if (
                    isinstance(item, tuple)
                    and len(item) == 3
                    and isinstance(item[1], DisplayText)
                ):
                    sentence, display, actions = item
                    if any(tag.name == "think" for tag in sentence.tags):
                        tts = ""
                    else:
                        text = display.text

                        # 跨句括号过滤
                        result = []
                        for char in text:
                            if char in ('（', '('):
                                in_parenthesis = True
                            elif char in ('）', ')'):
                                in_parenthesis = False
                            elif not in_parenthesis:
                                result.append(char)
                        text = ''.join(result).strip()

                        tts = filter_text(
                            text=text,
                            remove_special_char=config.remove_special_char,
                            ignore_brackets=config.ignore_brackets,
                            ignore_parentheses=config.ignore_parentheses,
                            ignore_asterisks=config.ignore_asterisks,
                            ignore_angle_brackets=config.ignore_angle_brackets,
                        )

                    logger.debug(
                        "Prepared display and TTS: display={}, tts={}",
                        text_log_fields(display.text),
                        text_log_fields(tts),
                    )

                    yield SentenceOutput(
                        display_text=display,
                        tts_text=tts,
                        actions=actions,
                    )
                elif isinstance(item, dict):
                    yield item
                else:
                    logger.warning(f"tts_filter received unexpected type: {type(item)}")

        return wrapper

    return decorator

