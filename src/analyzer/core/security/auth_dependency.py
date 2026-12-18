from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import Request

from analyzer.core.security.token_verifier import TokenVerifier


def require_scope(scope: str) -> Callable[[Request], Awaitable[dict[str, Any]]]:
    async def dependency(request: Request) -> dict[str, Any]:
        verifier: TokenVerifier = request.app.state.token_verifier
        authorization = request.headers.get("authorization")
        return verifier.verify(authorization, scope)

    return dependency
