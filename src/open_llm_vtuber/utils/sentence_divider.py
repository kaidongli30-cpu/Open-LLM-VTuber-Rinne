import re
import unicodedata
from typing import List, Tuple, AsyncIterator, Optional, Union, Dict, Any
import pysbd
from loguru import logger
from langdetect import detect
from enum import Enum
from dataclasses import dataclass
from ..privacy_logging import text_log_fields

# Constants for additional checks
COMMAS = [
    ",",
    "،",
    "，",
    "、",
    "፣",
    "၊",
    ";",
    "΄",
    "‛",
    "।",
    "﹐",
    "꓾",
    "⹁",
    "︐",
    "﹑",
    "､",
    "،",
]

END_PUNCTUATIONS = [
    ".",
    "!",
    "?",
    "。",
    "！",
    "？",
    "...",
    "。。。",
    "……",
    ";",
    "；",
]
ABBREVIATIONS = [
    "Mr.",
    "Mrs.",
    "Dr.",
    "Prof.",
    "Inc.",
    "Ltd.",
    "Jr.",
    "Sr.",
    "e.g.",
    "i.e.",
    "vs.",
    "St.",
    "Rd.",
    "Dr.",
]

# Set of languages directly supported by pysbd
SUPPORTED_LANGUAGES = {
    "am",
    "ar",
    "bg",
    "da",
    "de",
    "el",
    "en",
    "es",
    "fa",
    "fr",
    "hi",
    "hy",
    "it",
    "ja",
    "kk",
    "mr",
    "my",
    "nl",
    "pl",
    "ru",
    "sk",
    "ur",
    "zh",
}


def detect_language(text: str) -> str:
    """
    Detect text language and check if it's supported by pysbd.
    Returns None for unsupported languages.
    """
    try:
        detected = detect(text)
        return detected if detected in SUPPORTED_LANGUAGES else None
    except Exception as e:
        logger.debug(f"Language detection failed, language not supported by pysdb: {e}")
        return None


def is_complete_sentence(text: str) -> bool:
    """
    Check if text ends with sentence-ending punctuation and not abbreviation.

    Args:
        text: Text to check

    Returns:
        bool: Whether the text is a complete sentence
    """
    text = text.strip()
    if not text:
        return False

    if any(text.endswith(abbrev) for abbrev in ABBREVIATIONS):
        return False

    return any(text.endswith(punct) for punct in END_PUNCTUATIONS)


def contains_comma(text: str) -> bool:
    """
    Check if text contains any comma.

    Args:
        text: Text to check

    Returns:
        bool: Whether the text contains a comma
    """
    return any(comma in text for comma in COMMAS)


def comma_splitter(text: str) -> Tuple[str, str]:
    """
    Process text and split it at the first comma.
    Returns the split text (including the comma) and the remaining text.

    Args:
        text: Text to split

    Returns:
        Tuple[str, str]: (split text with comma, remaining text)
    """
    if not text:
        return [], ""

    for comma in COMMAS:
        if comma in text:
            split_text = text.split(comma, 1)
            # Return first part with the comma
            return split_text[0].strip() + comma, split_text[1].strip()
    return text, ""


def has_punctuation(text: str) -> bool:
    """
    Check if the text is a punctuation mark.

    Args:
        text: Text to check

    Returns:
        bool: Whether the text is a punctuation mark
    """
    for punct in COMMAS + END_PUNCTUATIONS:
        if punct in text:
            return True
    return False


def contains_end_punctuation(text: str) -> bool:
    """
    Check if text contains any sentence-ending punctuation.

    Args:
        text: Text to check

    Returns:
        bool: Whether the text contains ending punctuation
    """
    return any(punct in text for punct in END_PUNCTUATIONS)


_SINGLE_END_PUNCTUATIONS = [
    p for p in END_PUNCTUATIONS if p not in ("...", "。。。", "……")
]
_REGEX_SENTENCE_PATTERN = re.compile(
    r"(.*?(?:…+|\.{3,}|。{3,}|"
    + "|".join(re.escape(p) for p in _SINGLE_END_PUNCTUATIONS)
    + r"))",
    re.DOTALL,
)
_ELLIPSIS_OR_DOT_RUN_RE = re.compile(r"…+|\.{2,}|。{3,}")
_PROTECT_TOKENS_RE = re.compile(r"…+|\.{2,}|。{3,}|(?<=\d)\.(?=\d|$)|\.$")
_BOUNDARY_EMOTION_TAG_RE = re.compile(r"^(?:\[[A-Za-z]|【[A-Za-z]|［[A-Za-z])")
_STRIP_TAG_OR_ACTION_RE = re.compile(
    r"\[[^\]]*\]|【[^】]*】|［[^］]*］|（[^）]*）|\([^)]*\)"
)
_REGULAR_SENTENCE_END_RE = re.compile(
    r"[！？!?;；\n]|(?<!。)。(?!。)|(?<!\.)\.(?!\d|\.)"
)


def _make_pua_token(sentinel: str, index: int) -> str:
    encoded = "".join(chr(0xE010 + int(ch, 16)) for ch in f"{index:x}")
    return f"{sentinel}{encoded}{sentinel}"


def _paren_depth_at(text: str, pos: int) -> int:
    depth = 0
    for ch in text[:pos]:
        if ch in ("（", "("):
            depth += 1
        elif ch in ("）", ")") and depth > 0:
            depth -= 1
    return depth


def _count_spoken_chars(fragment: str) -> int:
    cleaned = _STRIP_TAG_OR_ACTION_RE.sub("", fragment)
    return sum(1 for ch in cleaned if unicodedata.category(ch)[0] in ("L", "N"))


def _find_ellipsis_boundary_splits(text: str) -> list[int]:
    """Return end offsets of ellipsis runs that terminate a complete sentence.

    Mid-sentence ellipses (such as hesitation pauses before continuing speech),
    ellipses inside unclosed parenthesized actions, partial ``..`` runs, and
    trailing ellipses still waiting for subsequent stream chunks stay intact.
    """
    splits: list[int] = []
    last_split = 0
    for match in _ELLIPSIS_OR_DOT_RUN_RE.finditer(text):
        token = match.group(0)
        start, end = match.start(), match.end()
        if token == "..":
            continue
        after = text[end:].lstrip(" \t")
        if not after:
            continue
        if _paren_depth_at(text, start) > 0:
            continue

        boundary_kind: Optional[str] = None
        if after[0] in ("\n", "\r") or _BOUNDARY_EMOTION_TAG_RE.match(after):
            boundary_kind = "strong"
        elif after[0] in ("（", "("):
            boundary_kind = "action"

        if boundary_kind is None:
            continue

        prefix = text[last_split:start]
        sentence_start = 0
        for end_match in _REGULAR_SENTENCE_END_RE.finditer(prefix):
            sentence_start = end_match.end()
        current_clause = prefix[sentence_start:]
        min_chars = 2 if boundary_kind == "strong" else 4
        if _count_spoken_chars(current_clause) >= min_chars:
            splits.append(end)
            last_split = end
    return splits


def _protect_non_boundary_tokens(
    text: str,
) -> tuple[str, list[tuple[str, str]]]:
    """Replace decimals, non-boundary ellipses, and trailing periods with PUA tokens."""
    sentinel = "\ue000"
    while sentinel in text:
        sentinel += "\ue000"

    replacements: list[tuple[str, str]] = []

    def _replace(match: re.Match[str]) -> str:
        token = _make_pua_token(sentinel, len(replacements))
        replacements.append((token, match.group(0)))
        return token

    protected = _PROTECT_TOKENS_RE.sub(_replace, text)
    return protected, replacements


def _restore_protected_tokens(
    text: str,
    replacements: list[tuple[str, str]],
) -> str:
    if not replacements:
        return text
    restored = text
    for token, original in replacements:
        restored = restored.replace(token, original)
    return restored


def segment_text_by_regex(text: str) -> Tuple[List[str], str]:
    """
    Segment text into complete sentences using regex pattern matching.
    More efficient but less accurate than pysbd.

    Args:
        text: Text to segment into sentences

    Returns:
        Tuple[List[str], str]: (list of complete sentences, remaining incomplete text)
    """
    if not text:
        return [], ""

    complete_sentences = []
    remaining_text = text.strip()

    while remaining_text:
        match = _REGEX_SENTENCE_PATTERN.search(remaining_text)
        if not match:
            break

        end_pos = match.end(1)
        potential_sentence = remaining_text[:end_pos].strip()

        # Skip if sentence ends with abbreviation
        if any(potential_sentence.endswith(abbrev) for abbrev in ABBREVIATIONS):
            remaining_text = remaining_text[end_pos:].lstrip()
            continue

        complete_sentences.append(potential_sentence)
        remaining_text = remaining_text[end_pos:].lstrip()

    return complete_sentences, remaining_text


def segment_text_by_pysbd(text: str) -> Tuple[List[str], str]:
    """
    Segment text into complete sentences and remaining text.
    Uses pysbd for supported languages, falls back to regex for others.

    Args:
        text: Text to segment into sentences

    Returns:
        Tuple[List[str], str]: (list of complete sentences, remaining incomplete text)
    """
    if not text:
        return [], ""

    try:
        # Detect language
        lang = detect_language(text)

        if lang is not None:
            # Use pysbd for supported languages
            segmenter = pysbd.Segmenter(language=lang, clean=False)
            sentences = segmenter.segment(text)

            if not sentences:
                return [], text

            # Process all but the last sentence
            complete_sentences = []
            for sent in sentences[:-1]:
                sent = sent.strip()
                if sent:
                    complete_sentences.append(sent)

            # Handle the last sentence
            last_sent = sentences[-1].strip()
            if is_complete_sentence(last_sent):
                complete_sentences.append(last_sent)
                remaining = ""
            else:
                remaining = last_sent

        else:
            # Use regex for unsupported languages
            return segment_text_by_regex(text)

        logger.debug(
            f"Processed sentences: {complete_sentences}, Remaining: {remaining}"
        )
        return complete_sentences, remaining

    except Exception as e:
        logger.error(f"Error in sentence segmentation: {e}")
        # Fallback to regex on any error
        return segment_text_by_regex(text)


class TagState(Enum):
    """State of a tag in text"""

    START = "start"  # <tag>
    INSIDE = "inside"  # text between tags
    END = "end"  # </tag>
    SELF_CLOSING = "self"  # <tag/>
    NONE = "none"  # no tag


@dataclass
class TagInfo:
    """Information about a tag"""

    name: str
    state: TagState

    def __str__(self) -> str:
        """String representation of tag info"""
        if self.state == TagState.NONE:
            return "none"
        return f"{self.name}:{self.state.value}"


@dataclass
class SentenceWithTags:
    """A sentence with its tag information, supporting nested tags"""

    text: str
    tags: List[TagInfo]  # List of tags from outermost to innermost


class SentenceDivider:
    def __init__(
        self,
        faster_first_response: bool = True,
        segment_method: str = "pysbd",
        valid_tags: List[str] = None,
        *,
        preserve_fragment_whitespace: bool = False,
    ):
        """
        Initialize the SentenceDivider.

        Args:
            faster_first_response: Whether to split first sentence at commas
            segment_method: Method for segmenting sentences
            valid_tags: List of valid tag names to detect
        """
        self.faster_first_response = faster_first_response
        self.segment_method = segment_method
        self.preserve_fragment_whitespace = preserve_fragment_whitespace
        self.valid_tags = valid_tags or ["think"]
        self._is_first_sentence = True
        self._buffer = ""
        # Replace active_tags dict with a stack to handle nesting
        self._tag_stack = []

    def _get_current_tags(self) -> List[TagInfo]:
        """
        Get all current active tags from outermost to innermost.

        Returns:
            List[TagInfo]: List of active tags
        """
        return [TagInfo(tag.name, TagState.INSIDE) for tag in self._tag_stack]

    def _get_current_tag(self) -> Optional[TagInfo]:
        """
        Get the current innermost active tag.

        Returns:
            TagInfo if there's an active tag, None otherwise
        """
        return self._tag_stack[-1] if self._tag_stack else None

    def _extract_tag(self, text: str) -> Tuple[Optional[TagInfo], str]:
        """
        Extract the first tag from text if present.
        Handles nested tags by maintaining a tag stack.

        Args:
            text: Text to check for tags

        Returns:
            Tuple of (TagInfo if tag found else None, remaining text)
        """
        # Find the first occurrence of any tag
        first_tag = None
        first_pos = len(text)
        tag_type = None
        matched_tag = None

        # Check for self-closing tags
        for tag in self.valid_tags:
            pattern = f"<{tag}/>"
            match = re.search(pattern, text)
            if match and match.start() < first_pos:
                first_pos = match.start()
                first_tag = match
                tag_type = TagState.SELF_CLOSING
                matched_tag = tag

        # Check for opening tags
        for tag in self.valid_tags:
            pattern = f"<{tag}>"
            match = re.search(pattern, text)
            if match and match.start() < first_pos:
                first_pos = match.start()
                first_tag = match
                tag_type = TagState.START
                matched_tag = tag

        # Check for closing tags
        for tag in self.valid_tags:
            pattern = f"</{tag}>"
            match = re.search(pattern, text)
            if match and match.start() < first_pos:
                first_pos = match.start()
                first_tag = match
                tag_type = TagState.END
                matched_tag = tag

        if not first_tag:
            return None, text

        # Handle the found tag
        if tag_type == TagState.START:
            # Push new tag onto stack
            self._tag_stack.append(TagInfo(matched_tag, TagState.START))
        elif tag_type == TagState.END:
            # Verify matching tags
            if not self._tag_stack or self._tag_stack[-1].name != matched_tag:
                logger.warning(f"Mismatched closing tag: {matched_tag}")
            else:
                self._tag_stack.pop()

        return (TagInfo(matched_tag, tag_type), text[first_tag.end() :].lstrip())

    async def _process_buffer(self) -> AsyncIterator[SentenceWithTags]:
        """
        Process the current buffer, yielding complete sentences with tags.
        This is now an async generator.
        It consumes processed parts from self._buffer.
        """
        processed_something = True  # Flag to loop until no more processing can be done
        while processed_something:
            processed_something = False
            original_buffer_len = len(self._buffer)

            if not self._buffer.strip():
                break

            # Find the next tag position
            next_tag_pos = len(self._buffer)
            tag_pattern_found = None
            for tag in self.valid_tags:
                patterns = [f"<{tag}>", f"</{tag}>", f"<{tag}/>"]
                for pattern in patterns:
                    pos = self._buffer.find(pattern)
                    if pos != -1 and pos < next_tag_pos:
                        next_tag_pos = pos
                        tag_pattern_found = pattern  # Store the found pattern

            if next_tag_pos == 0:
                # Tag is at the start of buffer
                tag_info, remaining = self._extract_tag(self._buffer)
                if tag_info:
                    processed_text = self._buffer[
                        : len(self._buffer) - len(remaining)
                    ].strip()
                    # Yield the tag itself, represented as a SentenceWithTags
                    yield SentenceWithTags(text=processed_text, tags=[tag_info])
                    self._buffer = remaining
                    processed_something = True
                    continue  # Restart processing loop for the remaining buffer

            elif next_tag_pos < len(self._buffer):
                # Tag is in the middle - process text before tag first
                text_before_tag = self._buffer[:next_tag_pos]
                current_tags = self._get_current_tags()
                processed_segment = ""

                # Process complete sentences in text before tag
                if (
                    contains_end_punctuation(text_before_tag)
                    or "…" in text_before_tag
                    or (self.segment_method == "lines" and "\n" in text_before_tag)
                ):
                    sentences, remaining_before = self._segment_text(text_before_tag)
                    if remaining_before.strip():
                        sentences.append(remaining_before)
                    for sentence in sentences:
                        if sentence.strip():
                            yield SentenceWithTags(
                                text=sentence.strip(),
                                tags=current_tags or [TagInfo("", TagState.NONE)],
                            )
                    # The part consumed includes sentences + what's left before the tag
                    processed_segment = text_before_tag
                    self._buffer = self._buffer[len(processed_segment) :]
                    processed_something = True
                    continue  # Restart processing loop

                elif text_before_tag.strip() and tag_pattern_found:
                    # No sentence end, but content exists AND we found a tag pattern after it.
                    # We can yield this segment because the tag provides a boundary.
                    yield SentenceWithTags(
                        text=text_before_tag.strip(),
                        tags=current_tags or [TagInfo("", TagState.NONE)],
                    )
                    self._buffer = self._buffer[len(text_before_tag) :]
                    processed_something = True
                    continue  # Restart processing loop
                # --- If no tag found after text_before_tag, we wait for more input or end punctuation ---

                # Process the tag itself if we haven't continued
                tag_info, remaining_after_tag = self._extract_tag(self._buffer)
                if tag_info:
                    processed_tag_text = self._buffer[
                        : len(self._buffer) - len(remaining_after_tag)
                    ].strip()
                    yield SentenceWithTags(text=processed_tag_text, tags=[tag_info])
                    self._buffer = remaining_after_tag
                    processed_something = True
                    continue  # Restart processing loop

            # No tags found or tag is not at the beginning/middle of processable segment
            # Process normal text if buffer has changed or punctuation exists
            if original_buffer_len > 0:
                current_tags = self._get_current_tags()

                # Handle first sentence with comma if enabled
                if (
                    self._is_first_sentence
                    and self.faster_first_response
                    and contains_comma(self._buffer)
                ):
                    sentence, remaining = comma_splitter(self._buffer)
                    if sentence.strip():
                        yield SentenceWithTags(
                            text=sentence.strip(),
                            tags=current_tags or [TagInfo("", TagState.NONE)],
                        )
                        self._buffer = self._pending_fragment(remaining)
                        self._is_first_sentence = False
                        processed_something = True
                        continue  # Restart processing loop

                # Process normal sentences based on end punctuation
                if (
                    contains_end_punctuation(self._buffer)
                    or "…" in self._buffer
                    or (self.segment_method == "lines" and "\n" in self._buffer)
                ):
                    sentences, remaining = self._segment_text(self._buffer)
                    if sentences:  # Only process if segmentation yielded sentences
                        self._buffer = self._pending_fragment(remaining)
                        self._is_first_sentence = False
                        processed_something = True
                        for sentence in sentences:
                            if sentence.strip():
                                yield SentenceWithTags(
                                    text=sentence.strip(),
                                    tags=current_tags or [TagInfo("", TagState.NONE)],
                                )
                        continue  # Restart processing loop

            # If we reached here without processing anything, break the loop
            if not processed_something:
                break

    def _pending_fragment(self, remainder: str) -> str:
        if self.preserve_fragment_whitespace and remainder:
            # Segmenters trim the unfinished fragment too. A trailing space can
            # be the only separator between its last word and the next chunk.
            trailing = self._buffer[len(self._buffer.rstrip()):]
            if trailing:
                return remainder.rstrip() + trailing
        return remainder

    async def _flush_buffer(self) -> AsyncIterator[SentenceWithTags]:
        """
        Process and yield all remaining content in the buffer at the end of the stream.
        """
        logger.debug("Flushing remaining buffer: {}", text_log_fields(self._buffer))
        # First, run _process_buffer to yield any standard sentences/tags
        async for sentence in self._process_buffer():
            yield sentence

        # After processing standard structures, if anything is left, yield it as a final fragment
        if self._buffer.strip():
            logger.debug(
                f"Yielding final fragment from buffer: '{self._buffer.strip()}'"
            )
            current_tags = self._get_current_tags()
            yield SentenceWithTags(
                text=self._buffer.strip(),
                tags=current_tags or [TagInfo("", TagState.NONE)],
            )
            self._buffer = ""  # Clear buffer after flushing

    async def process_stream(
        self, segment_stream: AsyncIterator[Union[str, Dict[str, Any]]]
    ) -> AsyncIterator[Union[SentenceWithTags, Dict[str, Any]]]:
        """
        Process a stream of tokens (strings) and dictionaries.
        Yields complete sentences with tags (SentenceWithTags) or dictionaries directly.

        Args:
            segment_stream: An async iterator yielding strings or dictionaries.

        Yields:
            Union[SentenceWithTags, Dict[str, Any]]: Complete sentences/tags or original dictionaries.
        """
        self._full_response = []
        self.reset()  # Ensure state is clean

        async for item in segment_stream:
            if isinstance(item, dict):
                # Before yielding the dict, process and yield any complete sentences formed so far
                async for sentence in self._process_buffer():
                    self._full_response.append(
                        sentence.text
                    )  # Track for complete response
                    yield sentence
                # Now yield the dictionary
                yield item
            elif isinstance(item, str):
                self._buffer += item
                # Process the buffer incrementally as string chunks arrive
                async for sentence in self._process_buffer():
                    self._full_response.append(
                        sentence.text
                    )  # Track for complete response
                    yield sentence
            else:
                logger.warning(
                    f"SentenceDivider received unexpected type: {type(item)}"
                )

        # After the stream finishes, flush any remaining text in the buffer
        async for sentence in self._flush_buffer():
            self._full_response.append(sentence.text)
            yield sentence

    @property
    def complete_response(self) -> str:
        """Get the complete response accumulated so far"""
        return "".join(self._full_response)

    def _segment_protected_chunk(self, chunk: str) -> Tuple[List[str], str]:
        """Segment a chunk while keeping decimals, mid-sentence ellipses, and trailing dots intact."""
        protected, replacements = _protect_non_boundary_tokens(chunk)
        if (
            replacements
            and "\n" not in protected
            and not contains_end_punctuation(protected)
        ):
            return [], chunk
        if self.segment_method == "regex":
            sentences, remaining = segment_text_by_regex(protected)
        else:
            sentences, remaining = segment_text_by_pysbd(protected)
        return (
            [_restore_protected_tokens(sentence, replacements) for sentence in sentences],
            _restore_protected_tokens(remaining, replacements),
        )

    def _segment_text(self, text: str) -> Tuple[List[str], str]:
        """Segment text using the configured method"""
        if self.segment_method == "lines":
            parts = text.split("\n")
            return parts[:-1], parts[-1]

        boundary_splits = _find_ellipsis_boundary_splits(text)
        if not boundary_splits:
            return self._segment_protected_chunk(text)

        complete_sentences: List[str] = []
        cursor = 0
        for split_end in boundary_splits:
            segment = text[cursor:split_end].lstrip(" \t\r\n")
            cursor = split_end
            if not segment:
                continue
            chunk_sentences, chunk_remaining = self._segment_protected_chunk(segment)
            complete_sentences.extend(chunk_sentences)
            if chunk_remaining.strip():
                complete_sentences.append(chunk_remaining.strip())

        tail = text[cursor:].lstrip(" \t\r\n")
        if not tail:
            return complete_sentences, ""

        tail_sentences, tail_remaining = self._segment_protected_chunk(tail)
        complete_sentences.extend(tail_sentences)
        return complete_sentences, tail_remaining

    def reset(self):
        """Reset the divider state for a new conversation"""
        self._is_first_sentence = True
        self._buffer = ""
        self._tag_stack = []
