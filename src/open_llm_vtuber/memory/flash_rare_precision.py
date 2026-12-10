"""Check what a rare word actually refers to in the current utterance."""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass

# A speaker explicitly correcting an attribution has already identified the
# incident. Reintroducing it as an association can repeat the disputed claim.
_CORRECTION = re.compile(
    r"(?<![^，,。！？；!?\n])[^，,。！？；!?\n]*是[^，,。！？；!?\n]{1,36}[，,]\s*(?:而|又|并|可)不是[^，,。！？；!?\n]*"
)
_CLAUSES = re.compile(r"[^，,。！？；;!?\n]+")
# Questions about the meaning or membership of a category leave its
# concrete referent open. A proper name remains a reference in its own right.
_CATEGORY = re.compile(
    r"(?:什么(?:样的)?|哪(?:一)?[种类]|(?:算(?:不算|是)?|属于|叫作|叫做)(?:[\w]{1,8}的)?)$"
)
_COPULA = re.compile(r"(?:就像|就是|好像|像是|是个?|像个?)$")


@dataclass(frozen=True)
class RareCue:
    # Each tuple is one mention of the key with its explicit qualifiers.
    descriptions: tuple[tuple[str, ...], ...]

    @classmethod
    def read(cls, text: str, key: str) -> RareCue:
        from jieba import posseg

        mentions = []
        for clause in _CLAUSES.findall(_CORRECTION.sub(" ", text)):
            if key not in clause:
                continue
            tokens = list(posseg.cut(clause))
            starts = []
            offset = 0
            for token in tokens:
                starts.append(offset)
                offset += len(token.word)
            for match in re.finditer(re.escape(key), clause):
                # The full token matters when a key is only part of a
                # compound, e.g. a room type versus an activity for two.
                left = bisect_right(starts, match.start()) - 1
                right = bisect_right(starts, match.end() - 1) - 1
                phrase = clause[starts[left] : starts[right] + len(tokens[right].word)]
                details = []
                # The tagger can absorb the start of a name into the preceding
                # verb. A key spanning several tokens and ending at a word
                # boundary is different from a prefix inside one longer noun.
                split_after_verb = (
                    left < right
                    and tokens[left].flag.startswith("v")
                    and match.end() == starts[right] + len(tokens[right].word)
                )
                if phrase != key and not split_after_verb:
                    details.append(phrase)
                elif not tokens[left].flag.startswith(("nr", "ns", "nt")):
                    if _CATEGORY.search(clause[: match.start()]):
                        continue
                    before = tokens[left - 1] if left else None
                    after = tokens[right + 1] if right + 1 < len(tokens) else None
                    if (
                        before
                        and len(before.word) >= 2
                        and (
                            before.flag.startswith(("n", "a"))
                            or (
                                before.flag.startswith("v")
                                and _COPULA.search(clause[: starts[left - 1]])
                            )
                        )
                    ):
                        details.append(before.word)
                    if after and len(after.word) >= 2 and after.flag.startswith("n"):
                        details.append(after.word)
                # In "A 比 B ...", a card about A alone does not describe the
                # comparison. Use the other named object when one was given.
                for i, token in enumerate(tokens):
                    if token.word != "比":
                        continue
                    candidates = (
                        reversed(tokens[:i]) if i < left else iter(tokens[i + 1 :])
                    )
                    for other in candidates:
                        if other.flag == "x":
                            break
                        if other.flag.startswith("n"):
                            if other.word != key:
                                details.append(other.word)
                            break
                mentions.append(tuple(details))
        # A repeated bare mention is not independent support for a different,
        # qualified mention of the same key.
        qualified = tuple(m for m in mentions if m)
        return cls(qualified or tuple(mentions))

    def accepts(self, key: str, card_text: str) -> bool:
        if not self.descriptions:
            return False
        if not any(self.descriptions):
            return True
        for occurrence in re.finditer(re.escape(key), card_text):
            local = card_text[max(0, occurrence.start() - 36) : occurrence.end() + 36]
            if any(
                all(detail in local for detail in group) for group in self.descriptions
            ):
                return True
        return False
