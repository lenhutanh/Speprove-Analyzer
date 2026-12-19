import httpx
import pytest

from analyzer.core.lifecycle.readiness import ReadinessRegistry
from analyzer.main import create_app
from tests.support.runtime_env import make_settings


async def _always_up() -> bool:
    return True


@pytest.mark.ac(2)
@pytest.mark.anyio
async def test_health_endpoint_returns_liveness_and_nosniff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(make_settings(monkeypatch))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "server" not in response.headers


@pytest.mark.ac(3)
@pytest.mark.anyio
async def test_ready_endpoint_reflects_startup_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = ReadinessRegistry()
    app = create_app(make_settings(monkeypatch), readiness=registry)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        before = await client.get("/ready")
        assert before.status_code == 503
        assert before.json() == {
            "status": "unavailable",
            "checks": {"startup": "down", "model": "down"},
        }

        registry.mark_started()
        without_model = await client.get("/ready")
        assert without_model.status_code == 503
        assert without_model.json() == {
            "status": "unavailable",
            "checks": {"startup": "up", "model": "down"},
        }

        registry.register("model", _always_up)
        during = await client.get("/ready")
        assert during.status_code == 200
        assert during.json() == {
            "status": "ready",
            "checks": {"startup": "up", "model": "up"},
        }
        assert during.headers["x-content-type-options"] == "nosniff"

        registry.mark_shutting_down()
        closing = await client.get("/ready")
        assert closing.status_code == 503
        assert closing.json() == {
            "status": "unavailable",
            "checks": {"startup": "down", "model": "up"},
        }


@pytest.mark.ac(2)
@pytest.mark.anyio
async def test_openapi_docs_disabled_in_production_and_enabled_in_development(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prod_app = create_app(make_settings(monkeypatch))
    monkeypatch.setenv("APP_ENV", "development")
    dev_app = create_app(make_settings(monkeypatch))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=prod_app),
        base_url="http://test",
    ) as prod_client:
        assert (await prod_client.get("/docs")).status_code == 404

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=dev_app),
        base_url="http://test",
    ) as dev_client:
        assert (await dev_client.get("/docs")).status_code == 200
