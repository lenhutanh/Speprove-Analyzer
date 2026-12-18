from fastapi import Depends, FastAPI, Request
from starlette.types import ASGIApp

from analyzer.config.settings import Settings
from analyzer.core.security.auth_dependency import require_scope
from analyzer.main import create_app


def create_scoped_test_app(settings: Settings, required_scope: str = "vad") -> ASGIApp:
    def register(app: FastAPI) -> None:
        @app.post("/v1/test-vad", dependencies=[Depends(require_scope(required_scope))])
        async def test_vad(request: Request) -> dict[str, int]:
            body = await request.body()
            return {"bytes": len(body)}

    return create_app(settings, register_extra_routes=register)
