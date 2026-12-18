from starlette.types import ASGIApp, Message, Receive, Scope, Send

from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from analyzer.core.errors.error_response import send_asgi_error_response
from analyzer.core.logging.logger import get_logger
from analyzer.core.middleware._asgi import get_header, track_response_start

_logger = get_logger("analyzer.body_limit")


def _parse_content_length(scope: Scope) -> int | None:
    raw = get_header(scope, b"content-length")
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


class BodyLimitMiddleware:
    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        content_length = _parse_content_length(scope)
        if content_length is not None and content_length > self.max_body_bytes:
            await send_asgi_error_response(send, ERROR_CODES.REQ_003)
            return

        received_bytes = 0
        limit_exceeded = False
        tracked_send, has_started = track_response_start(send)

        async def limited_receive() -> Message:
            nonlocal received_bytes, limit_exceeded
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > self.max_body_bytes:
                    limit_exceeded = True
                    raise AppError(ERROR_CODES.REQ_003)
            return message

        try:
            await self.app(scope, limited_receive, tracked_send)
        except AppError as exc:
            if not limit_exceeded:
                raise
            if not has_started():
                await send_asgi_error_response(send, exc.error_code, message=exc.message)
            else:
                _logger.warning("body exceeded limit after response started")
