"""Apply the user's literal pronoun rules inside action parentheses."""

from functools import wraps


class ActionPronounNormalizer:
    def __init__(self):
        self.depth = 0

    def feed(self, text: str) -> str:
        result = []
        for character in text:
            if character in "（(":
                self.depth += 1
            elif character in "）)":
                self.depth = max(0, self.depth - 1)
            elif character == "他" and self.depth:
                character = "你"
            elif character == "她" and self.depth:
                character = "我"
            result.append(character)
        return "".join(result)


def normalize_action_pronouns(text: str) -> str:
    return ActionPronounNormalizer().feed(text)


def normalize_action_pronoun_stream(func):
    """Keep parentheses state across text chunks; pass status events through."""

    @wraps(func)
    async def wrapper(*args, **kwargs):
        normalizer = ActionPronounNormalizer()
        async for item in func(*args, **kwargs):
            yield normalizer.feed(item) if isinstance(item, str) else item

    return wrapper
