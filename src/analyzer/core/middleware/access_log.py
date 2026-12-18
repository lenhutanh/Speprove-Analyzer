import time

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from analyzer.core.context.request_context import get_request_id
from analyzer.core.logging.logger import get_logger
from analyzer.core.middleware._asgi import PROBE_PATHS

_logger = get_logger("analyzer.access")


class AccessLogMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") in PROBE_PATHS:
            await self.app(scope, receive, send)
            return

        start = time.perf_counter()
        status_code = 500

        async def send_capture(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_capture)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            _logger.info(
                "request completed",
                extra={
                    "method": scope.get("method", ""),
                    "path": scope.get("path", ""),
                    "status": status_code,
                    "durationMs": duration_ms,
                    "requestId": get_request_id(),
                },
            )
