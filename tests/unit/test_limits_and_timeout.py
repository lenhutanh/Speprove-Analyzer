import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI, Request
from starlette.types import Message, Receive, Scope, Send

from analyzer.core.errors.handlers import register_exception_handlers
from analyzer.core.middleware.body_limit import BodyLimitMiddleware
from analyzer.core.middleware.concurrency_limit import ConcurrencyLimitMiddleware
from analyzer.core.middleware.request_id import RequestIdMiddleware
from analyzer.core.middleware.request_timeout import RequestTimeoutMiddleware


def _build_pipeline(
    max_body_bytes: int = 100,
    max_concurrent: int = 1,
    timeout_seconds: int = 5,
    slow_event: asyncio.Event | None = None,
) -> RequestIdMiddleware:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/upload")
    async def upload(request: Request) -> dict[str, int]:
        body = await request.body()
        return {"bytes": len(body)}

    @app.get("/slow")
    async def slow() -> dict[str, str]:
        if slow_event is not None:
            await slow_event.wait()
        else:
            await asyncio.sleep(2)
        return {"status": "done"}

    inner = RequestTimeoutMiddleware(app, timeout_seconds=timeout_seconds)
    inner_c = ConcurrencyLimitMiddleware(inner, max_concurrent_requests=max_concurrent)
    inner_b = BodyLimitMiddleware(inner_c, max_body_bytes=max_body_bytes)
    return RequestIdMiddleware(inner_b)


@pytest.mark.ac(12)
@pytest.mark.anyio
async def test_oversized_content_length_rejected_without_reading_stream() -> None:
    app = _build_pipeline(max_body_bytes=10)
    receive_called = False
    sent_messages: list[Message] = []

    async def fake_receive() -> Message:
        nonlocal receive_called
        receive_called = True
        return {"type": "http.request", "body": b"x" * 20, "more_body": False}

    async def fake_send(message: Message) -> None:
        sent_messages.append(message)

    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/upload",
        "headers": [(b"content-length", b"20")],
        "query_string": b"",
    }
    await app(scope, fake_receive, fake_send)

    assert not receive_called
    assert sent_messages[0]["status"] == 413
    assert b"REQ_003" in sent_messages[1]["body"]


@pytest.mark.ac(12)
@pytest.mark.anyio
async def test_chunked_body_cut_when_passing_limit() -> None:
    app = _build_pipeline(max_body_bytes=10)
    chunks_read = 0

    async def chunked_stream() -> AsyncIterator[bytes]:
        nonlocal chunks_read
        for _ in range(10):
            chunks_read += 1
            yield b"123456"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post("/upload", content=chunked_stream())

    assert response.status_code == 413
    assert response.json()["errorCode"] == "REQ_003"
    assert chunks_read == 2


@pytest.mark.ac(18)
@pytest.mark.anyio
async def test_concurrency_limit_returns_503_with_retry_after_and_exempts_probes() -> None:
    gate = asyncio.Event()
    entered = asyncio.Event()
    app = FastAPI()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/slow")
    async def slow() -> dict[str, str]:
        entered.set()
        await gate.wait()
        return {"status": "done"}

    pipeline = RequestIdMiddleware(ConcurrencyLimitMiddleware(app, max_concurrent_requests=1))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=pipeline),
        base_url="http://test",
    ) as client:
        first_task = asyncio.create_task(client.get("/slow"))
        await entered.wait()

        second = await client.get("/slow")
        probe = await client.get("/health")

        gate.set()
        first = await first_task

    assert first.status_code == 200
    assert second.status_code == 503
    assert second.json()["errorCode"] == "SYS_004"
    assert "retry-after" in second.headers
    assert probe.status_code == 200


@pytest.mark.ac(12)
@pytest.mark.anyio
async def test_request_timeout_returns_503() -> None:
    app = _build_pipeline(timeout_seconds=0)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/slow")

    assert response.status_code == 503
    assert response.json()["errorCode"] == "SYS_004"


@pytest.mark.ac(12)
@pytest.mark.anyio
async def test_non_http_scope_passes_through() -> None:
    called = False

    async def inner(scope: Scope, receive: Receive, send: Send) -> None:
        nonlocal called
        called = True

    wrapped = RequestIdMiddleware(
        BodyLimitMiddleware(
            ConcurrencyLimitMiddleware(
                RequestTimeoutMiddleware(inner, timeout_seconds=5),
                max_concurrent_requests=1,
            ),
            max_body_bytes=10,
        )
    )

    async def noop_receive() -> Message:
        return {"type": "lifespan.startup"}

    async def noop_send(message: Message) -> None:
        return None

    await wrapped({"type": "lifespan"}, noop_receive, noop_send)
    assert called
