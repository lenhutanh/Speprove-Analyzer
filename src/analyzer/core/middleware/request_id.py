import re
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from analyzer.core.context.request_context import reset_request_id, set_request_id
from analyzer.core.middleware._asgi import get_header

_REQUEST_ID_PATTERN = re.compile(r"^[\w.-]{8,64}$", re.ASCII)


def _resolve_request_id(scope: Scope) -> str:
    candidate = get_header(scope, b"x-request-id")
    if candidate is not None and _REQUEST_ID_PATTERN.match(candidate):
        return candidate
    return uuid.uuid4().hex


class RequestIdMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _resolve_request_id(scope)
        token = set_request_id(request_id)

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (k, v) for k, v in message.get("headers", []) if k.lower() != b"x-request-id"
                ]
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            reset_request_id(token)
