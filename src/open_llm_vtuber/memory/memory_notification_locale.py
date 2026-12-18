"""Select the display strings for each recipient of a memory notification."""

from ..reply_language import normalize_reply_language

_LOCALE_FIELD = "_memory_locale"
_DISPLAY_FIELDS = ("message", "description")


def with_memory_notification_locales(notification: dict, *, message, description=None) -> dict:
    """Attach the two alternate renderings, keeping the historical Chinese fields."""
    alternatives = {}
    for language in ("en", "ja"):
        fields = {"message": message(language)}
        if description is not None:
            fields["description"] = description(language)
        alternatives[language] = fields
    return {**notification, _LOCALE_FIELD: alternatives}


def localize_memory_notification(notification: dict, language: object) -> dict:
    """Render a copy for delivery. Queue metadata and source fields stay internal."""
    payload = dict(notification)
    alternatives = payload.pop(_LOCALE_FIELD, None)
    if not isinstance(alternatives, dict):
        return payload
    fields = alternatives.get(normalize_reply_language(language))
    if isinstance(fields, dict):
        for key in _DISPLAY_FIELDS:
            value = fields.get(key)
            if isinstance(value, str):
                payload[key] = value
    return payload
