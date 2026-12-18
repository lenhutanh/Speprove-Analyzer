from collections.abc import Callable

from starlette.types import Message, Scope, Send

PROBE_PATHS = frozenset({"/health", "/ready"})


def get_header(scope: Scope, target_name: bytes) -> str | None:
    for name, value in scope.get("headers", []):
        if name.lower() == target_name:
            return bytes(value).decode("latin-1")
    return None


def track_response_start(send: Send) -> tuple[Send, Callable[[], bool]]:
    started = False

    async def tracked_send(message: Message) -> None:
        nonlocal started
        if message["type"] == "http.response.start":
            started = True
        await send(message)

    return tracked_send, lambda: started
