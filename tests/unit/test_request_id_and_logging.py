import json

import httpx
import pytest
from fastapi import FastAPI, Request

from analyzer.core.middleware.access_log import AccessLogMiddleware
from analyzer.core.middleware.request_id import RequestIdMiddleware
from tests.support.runtime_env import capture_analyzer_logs


def _build_logging_test_app() -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> dict[str, str]:
        return {"status": "ready"}

    @app.post("/echo")
    async def echo(request: Request) -> dict[str, int]:
        body = await request.body()
        return {"size": len(body)}

    return app


@pytest.mark.ac(11)
@pytest.mark.anyio
async def test_request_id_preserved_and_logged_as_json() -> None:
    stream = capture_analyzer_logs()
    app = RequestIdMiddleware(AccessLogMiddleware(_build_logging_test_app()))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/echo?secret=1",
            headers={
                "X-Request-Id": "req-abc_123.45",
                "Authorization": "Bearer secret-jwt-token-value",
            },
            content=b"SENSITIVE_AUDIO_MARKER",
        )

    assert response.status_code == 200
    assert response.headers["x-request-id"] == "req-abc_123.45"

    logs = stream.getvalue()
    assert "secret-jwt-token-value" not in logs
    assert "SENSITIVE_AUDIO_MARKER" not in logs
    assert "secret=1" not in logs

    lines = [json.loads(line) for line in logs.strip().splitlines()]
    assert len(lines) == 1
    assert lines[0]["requestId"] == "req-abc_123.45"
    assert lines[0]["method"] == "POST"
    assert lines[0]["path"] == "/echo"
    assert lines[0]["status"] == 200


@pytest.mark.ac(11)
@pytest.mark.anyio
async def test_invalid_request_id_replaced_and_probes_not_logged() -> None:
    stream = capture_analyzer_logs()
    app = RequestIdMiddleware(AccessLogMiddleware(_build_logging_test_app()))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        r_health = await client.get("/health", headers={"X-Request-Id": "bad"})
        r_ready = await client.get("/ready", headers={"X-Request-Id": "bad id with spaces"})

    assert r_health.status_code == 200
    assert r_ready.status_code == 200
    assert r_health.headers["x-request-id"] != "bad"
    assert len(r_health.headers["x-request-id"]) >= 8
    assert stream.getvalue() == ""
