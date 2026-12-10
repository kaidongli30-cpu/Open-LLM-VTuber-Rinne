"""Remove the leaked ``</reasoning_effort>`` marker from streamed official text.

Opus 5.5 sometimes writes the closing marker of the effort hint at the very start
of a reply (usually followed by a blank line). This filter removes that one marker,
and a whole ``<reasoning_effort>...</reasoning_effort>`` block if it ever shows up,
while the text is still streaming in. Every other angle-bracket text is released
unchanged: only a trailing piece that could still grow into one of the two markers
is held back, and it is released as soon as it turns out to be something else.

Old chat records may already carry the marker. ``strip_reasoning_tags`` and
``strip_reasoning_tags_from_history`` apply the same rules to stored text while it is
loaded into memory for the model; the history files on disk are never rewritten.
"""

OPEN_TAG = "<reasoning_effort>"
CLOSE_TAG = "</reasoning_effort>"
# A whole block is dropped only when its body is this short, so a stray opening tag
# can never swallow the rest of a reply.
MAX_BLOCK_BODY = 80


class ReasoningTagFilter:
    """Stateful filter for one streamed reply. ``feed`` per chunk, ``flush`` at block end."""

    def __init__(self):
        self._held = ""  # tail that could still become a marker
        self._emitted = False  # has any character been released yet?
        # a marker was just removed at the very start: drop the whitespace after it
        self._strip_ws = False

    def feed(self, text):
        """Return the part of ``text`` that is safe to show (may be empty)."""
        return self._drain(self._held + text, final=False)

    def flush(self):
        """Release whatever is still held, unchanged. Call at block and message ends."""
        return self._drain(self._held, final=True)

    def _drain(self, buf, final):
        out = []
        while buf:
            if self._strip_ws:
                stripped = buf.lstrip()
                if not stripped:
                    buf = ""
                    break
                buf = stripped
                self._strip_ws = False
            lt = buf.find("<")
            if lt < 0:
                out.append(buf)
                buf = ""
                break
            if lt:
                out.append(buf[:lt])
                buf = buf[lt:]
            # buf starts with "<" here
            if buf.startswith(CLOSE_TAG):
                buf = buf[len(CLOSE_TAG) :]
                self._marker_removed(out)
                continue
            if buf.startswith(OPEN_TAG):
                end = buf.find(CLOSE_TAG, len(OPEN_TAG))
                if end >= 0:
                    if end - len(OPEN_TAG) <= MAX_BLOCK_BODY:
                        buf = buf[end + len(CLOSE_TAG) :]
                        self._marker_removed(out)
                        continue
                elif not final and len(buf) < (
                    len(OPEN_TAG) + MAX_BLOCK_BODY + len(CLOSE_TAG)
                ):
                    break  # the closing marker may still arrive
            elif not final and (OPEN_TAG.startswith(buf) or CLOSE_TAG.startswith(buf)):
                break  # a proper prefix of a marker: wait for the next chunk
            out.append("<")
            buf = buf[1:]
        self._held = buf
        text = "".join(out)
        if text:
            self._emitted = True
        return text

    def _marker_removed(self, out):
        if not self._emitted and not out:
            self._strip_ws = True


def strip_reasoning_tags(text):
    """Remove the marker from one finished text, by the same rules as the live filter.

    Text without the marker (and anything that is not a string) comes back as the very
    same object, so unmarked history stays exactly as it was.
    """
    if not isinstance(text, str) or "reasoning_effort" not in text:
        return text
    tag_filter = ReasoningTagFilter()
    return tag_filter.feed(text) + tag_filter.flush()


def strip_reasoning_tags_from_history(messages):
    """Memory-only clean-up of loaded chat history: assistant text loses the marker.

    ``messages`` are dicts with ``role`` and ``content``. Only the assistant side is
    touched (the user may type anything). A message without the marker is passed on as
    the same object; a marked one becomes a copy with the cleaned text; an assistant
    message that was nothing but the marker is dropped, because the model API rejects
    an empty assistant turn. The input list and its dicts are never changed.
    """
    cleaned = []
    for message in messages:
        if message.get("role") == "assistant":
            content = message.get("content")
            stripped = strip_reasoning_tags(content)
            if stripped != content:
                if not stripped.strip():
                    continue
                message = {**message, "content": stripped}
        cleaned.append(message)
    return cleaned
