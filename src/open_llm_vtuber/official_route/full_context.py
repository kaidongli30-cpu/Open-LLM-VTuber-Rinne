"""Deliver the user's full context; retain protocol validation and route receipts.

An A record here means local text filtering is disabled. It is not a prediction
of the provider's response. Old keyword/model rulings and projected memories are
not loaded, and no classification model is constructed.
"""

from pathlib import Path

from .keyword_only import KeywordOnlyChecker


class FullContextChecker(KeywordOnlyChecker):
    POLICY_VERSION = "official-full-context-v1"
    preserve_full_context = True

    def __init__(self, record_path):
        super().__init__(Path(record_path).with_name("关键词.txt"), record_path)
        self.record_source = "full_context"

    def _load_keywords(self):
        return ()

    def _match_rule(self, text):
        return None
