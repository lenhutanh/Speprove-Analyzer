import asyncio

from starlette.types import ASGIApp, Receive, Scope, Send

from analyzer.core.errors.error_codes import ERROR_CODES
from analyzer.core.errors.error_response import send_asgi_error_response
from analyzer.core.logging.logger import get_logger
from analyzer.core.middleware._asgi import track_response_start

_logger = get_logger("analyzer.timeout")


class RequestTimeoutMiddleware:
    def __init__(self, app: ASGIApp, timeout_seconds: int) -> None:
        self.app = app
        self.timeout_seconds = timeout_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        tracked_send, has_started = track_response_start(send)
        try:
            async with asyncio.timeout(self.timeout_seconds):
                await self.app(scope, receive, tracked_send)
        except TimeoutError:
            if not has_started():
                await send_asgi_error_response(
                    send,
                    ERROR_CODES.SYS_004,
                    message="Request timed out",
                )
            else:
                _logger.warning("request timed out after response started")
