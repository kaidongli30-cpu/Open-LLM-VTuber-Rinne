"""Local routing policy. A means keyword-policy pass, never model approval."""

from dataclasses import asdict
from datetime import datetime, timezone
import json

from .content_check import ContentChecker, CheckRecord, fingerprint, normalized_lines
from .program_text import schema_texts
from .record_storage import JsonlTail, append_row


class KeywordOnlyChecker(ContentChecker):
    POLICY_VERSION = "official-local-keyword-policy-v2"
    keyword_only = True
    # Enable the gate's complete wire/schema validation, not model review.
    # No memory_checks is provided, so clients cannot enter model projection.
    runtime_two_pass = True
    single_safety_pass = False
    schema_texts = staticmethod(schema_texts)

    def __init__(self, keyword_path, record_path, *, match_policy=None):
        # _refresh_records is deliberately disabled: even a shared legacy path
        # cannot supply a model decision to this policy.
        super().__init__(keyword_path, record_path, model=None, retries=0)
        self.match_policy = match_policy
        self.record_source = "keyword_combination" if match_policy else "keyword_only"
        signature = (
            match_policy.signature
            if match_policy
            else fingerprint("\n".join(self.keywords))[:16]
        )
        self.version = self.POLICY_VERSION + ":" + signature
        self._persisted = set()
        self.route_marks_path = self.record_path.with_name("route_marks.jsonl")
        self._route_marks_reader = JsonlTail(self.route_marks_path)
        self._route_marks = {}

    def _refresh_records(self):
        """Never load model decisions, rulings, aliases or memory projections."""

    def _match_rule(self, text):
        if self.match_policy is not None:
            return self.match_policy.match(text)
        return "keyword" if super().keyword_hit(text) else None

    def keyword_hit(self, text):
        return self._match_rule(text) is not None

    def cached(self, text, kind="segment", *, context=(), **kwargs):
        context = tuple(context)[-3:]
        key, sha, context_sha = self._identity(text, kind, context)
        rule = self._match_rule(text)
        label = "B" if rule else "A"
        old = self.records.get(key)
        if (
            old is not None
            and old.label == label
            and old.source == self.record_source
            and old.version == self.version
            and not old.model
        ):
            self.stats["cache_hits"] += 1
            return old
        record = CheckRecord(
            key,
            sha,
            kind,
            self.version,
            context_sha,
            label,
            100,
            self.record_source,
            datetime.now(timezone.utc).isoformat(),
            ("本地规则命中：" + rule) if rule else "本地规则通过",
        )
        self.records[key] = record
        return record

    def _record_local(self, text, kind="segment", *, context=()):
        record = self.cached(text, kind, context=context)
        if record.key not in self._persisted:
            append_row(self.record_path, asdict(record))
            self._persisted.add(record.key)
        if record.label == "B":
            self.stats["keyword_hits"] += 1
        return record

    async def check_many(self, texts, kind="segment", *, contexts=None, **kwargs):
        contexts = [()] * len(texts) if contexts is None else list(contexts)
        if len(contexts) != len(texts):
            raise ValueError("context_count_mismatch")
        return [
            self._record_local(text, kind, context=context)
            for text, context in zip(texts, contexts)
        ]

    async def check_text(self, text, kind="segment", *, context=(), **kwargs):
        return self._record_local(text, kind, context=context)

    async def check_segments(self, entries, **kwargs):
        return [
            self._record_local(text, kind, context=context)
            for text, kind, context in entries
        ]

    def record_fixed_line(self, line):
        # Fixed text also follows the keyword policy; no implicit keyword exemption.
        return self._record_local(line, "line")

    def record_lines(self, text, record):
        # Re-scan each line, rather than inheriting a whole-turn/model label.
        for line in normalized_lines(text):
            self._record_local(line, "line")

    def schema_ready(self, tools):
        return (
            self.cached(
                json.dumps(tools, ensure_ascii=False, sort_keys=True), "tool_schema"
            ).label
            == "A"
        )

    def ready(self, text, kind="segment", *, context=()):
        return self.cached(text, kind, context=context).label == "A"

    def retry_allowed(self, text, kind="segment", context=()):
        return False  # Every local decision is complete; there is nothing to retry.

    def _refresh_route_marks(self):
        rows, reset = self._route_marks_reader.read()
        marks = {} if reset else dict(self._route_marks)
        for row in rows:
            if (
                set(row) != {"kind", "sha256", "route", "marked_at"}
                or row["kind"] != "turn"
                or row["route"] not in {"manual_relay", "official"}
                or not isinstance(row["sha256"], str)
                or len(row["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in row["sha256"])
            ):
                raise ValueError("invalid_route_mark")
            datetime.fromisoformat(row["marked_at"])
            if marks.get(row["sha256"]) != "manual_relay":
                marks[row["sha256"]] = row["route"]
        self._route_marks = marks

    def route_mark(self, text):
        self._refresh_route_marks()
        return self._route_marks.get(fingerprint(text))

    def mark_route(self, text, route, marked_at):
        if route not in {"manual_relay", "official"}:
            raise ValueError("invalid_route_mark")
        append_row(
            self.route_marks_path,
            dict(
                kind="turn",
                sha256=fingerprint(text),
                route=route,
                marked_at=marked_at.isoformat(),
            ),
        )
        self._refresh_route_marks()

    @staticmethod
    def official_reply_context(user_text, context):
        return (*tuple(context), json.dumps(dict(user=user_text), ensure_ascii=False))[
            -3:
        ]

    def official_input_record(self, text, context):
        return self.cached(json.loads(text)["user"], "input", context=context)

    def record_official_turn(self, text, context):
        if self.route_mark(text) != "official":
            return None
        # The official receipt is provenance only. Content is still scanned locally.
        return self._record_local(text, "turn", context=context)
