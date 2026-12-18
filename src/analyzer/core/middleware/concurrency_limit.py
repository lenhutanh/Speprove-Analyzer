from starlette.types import ASGIApp, Receive, Scope, Send

from analyzer.core.errors.error_codes import ERROR_CODES
from analyzer.core.errors.error_response import send_asgi_error_response
from analyzer.core.middleware._asgi import PROBE_PATHS


class ConcurrencyLimitMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        max_concurrent_requests: int,
        retry_after_seconds: int = 1,
    ) -> None:
        self.app = app
        self.max_concurrent_requests = max_concurrent_requests
        self._retry_after = str(retry_after_seconds)
        self._in_flight = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") in PROBE_PATHS:
            await self.app(scope, receive, send)
            return

        if self._in_flight >= self.max_concurrent_requests:
            await send_asgi_error_response(
                send,
                ERROR_CODES.SYS_004,
                message="Too many concurrent requests",
                headers={"Retry-After": self._retry_after},
            )
            return

        self._in_flight += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self._in_flight -= 1
