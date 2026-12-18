import json

import httpx
import pytest
from fastapi import FastAPI
from pydantic import BaseModel

from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from analyzer.core.errors.handlers import register_exception_handlers
from analyzer.core.middleware.request_id import RequestIdMiddleware
from tests.support.runtime_env import capture_analyzer_logs


class _SamplePayload(BaseModel):
    count: int


def _build_error_test_app() -> FastAPI:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/app-error")
    async def app_error_route() -> None:
        raise AppError(ERROR_CODES.PERM_001, headers={"X-Custom": "1"})

    @app.post("/validate")
    async def validate_route(payload: _SamplePayload) -> dict[str, int]:
        return {"count": payload.count}

    @app.get("/boom")
    async def boom_route() -> None:
        raise RuntimeError("/secret/internal/path/db_password")

    return app


@pytest.mark.ac(10)
@pytest.mark.anyio
async def test_error_responses_share_shape_and_hide_internal_details() -> None:
    stream = capture_analyzer_logs()
    app = RequestIdMiddleware(_build_error_test_app())

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        r_app = await client.get("/app-error", headers={"X-Request-Id": "req-err-001"})
        r_val = await client.post(
            "/validate",
            headers={"X-Request-Id": "req-err-002"},
            json={"count": "bad"},
        )
        r_404 = await client.get("/missing", headers={"X-Request-Id": "req-err-003"})
        r_500 = await client.get("/boom", headers={"X-Request-Id": "req-err-004"})

    assert r_app.status_code == 403
    assert r_app.headers["x-custom"] == "1"
    assert r_app.json() == {
        "success": False,
        "message": "Insufficient scope",
        "errorCode": "PERM_001",
        "requestId": "req-err-001",
    }

    assert r_val.status_code == 422
    assert r_val.json()["errorCode"] == "REQ_001"
    assert r_val.json()["requestId"] == "req-err-002"

    assert r_404.status_code == 404
    assert r_404.json()["errorCode"] == "RES_001"
    assert r_404.json()["requestId"] == "req-err-003"

    assert r_500.status_code == 500
    assert r_500.json() == {
        "success": False,
        "message": "Unexpected error",
        "errorCode": "SYS_001",
        "requestId": "req-err-004",
    }
    assert "/secret/internal/path" not in r_500.text

    log_lines = [json.loads(line) for line in stream.getvalue().strip().splitlines()]
    assert any(
        line.get("requestId") == "req-err-004" and "/secret/internal/path" in str(line)
        for line in log_lines
    )
