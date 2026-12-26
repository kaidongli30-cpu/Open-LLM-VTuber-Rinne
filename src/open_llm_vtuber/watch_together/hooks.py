"""What the conversation code asks the watch-together service (MON-98).

Every function is a no-op until a service registers for a client, so the
normal chat path is unchanged when the mode is off.
"""

from __future__ import annotations

from typing import Any, Protocol


class WatchHooks(Protocol):
    def watching(self) -> bool: ...

    def chat_blocks(self) -> list[str] | None: ...

    def user_spoke(self) -> None: ...

    def manual_audio_start(self) -> None: ...

    def manual_audio_end(self) -> None: ...

    def interrupted(self, task: Any, heard_response: str) -> bool: ...


_services: dict[str, Any] = {}
# Listening together (MON-337) answers the same questions; it stays quiet
# while a film plays, so the two never speak at once.
_listening: dict[str, Any] = {}


def register_listening(client_uid: str, service: Any) -> None:
    _listening[client_uid] = service


def unregister_listening(client_uid: str, service: Any) -> None:
    if _listening.get(client_uid) is service:
        _listening.pop(client_uid, None)


def listening(client_uid: str) -> bool:
    service = _listening.get(client_uid)
    return bool(service is not None and service.listening())


def listening_blocks(client_uid: str) -> list[str] | None:
    service = _listening.get(client_uid)
    return service.chat_blocks() if service is not None else None


def listening_service(client_uid: str) -> Any | None:
    return _listening.get(client_uid)


def _both(client_uid: str) -> list[Any]:
    found = (_services.get(client_uid), _listening.get(client_uid))
    return [service for service in found if service is not None]


def register(client_uid: str, service: WatchHooks) -> None:
    _services[client_uid] = service


def unregister(client_uid: str, service: WatchHooks | None = None) -> None:
    if service is None or _services.get(client_uid) is service:
        _services.pop(client_uid, None)


def get(client_uid: str) -> WatchHooks | None:
    return _services.get(client_uid)


def watching(client_uid: str) -> bool:
    service = _services.get(client_uid)
    return bool(service is not None and service.watching())


def chat_blocks(client_uid: str) -> list[str] | None:
    service = _services.get(client_uid)
    return service.chat_blocks() if service is not None else None


def user_spoke(client_uid: str) -> None:
    for service in _both(client_uid):
        service.user_spoke()


def manual_audio_start(client_uid: str) -> None:
    for service in _both(client_uid):
        service.manual_audio_start()


def manual_audio_end(client_uid: str) -> None:
    for service in _both(client_uid):
        service.manual_audio_end()


def interrupted(client_uid: str, task: Any, heard_response: str) -> bool:
    """True when the interrupted task was saying a watch line (handled there)."""

    return any(s.interrupted(task, heard_response) for s in _both(client_uid))
