from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from analyzer.core.lifecycle.readiness import ReadinessRegistry

router = APIRouter()

_SECURITY_HEADERS = {"x-content-type-options": "nosniff"}


@router.get("/health")
async def health() -> JSONResponse:
    return JSONResponse(
        status_code=200,
        content={"status": "ok"},
        headers=_SECURITY_HEADERS,
    )


@router.get("/ready")
async def ready(request: Request) -> JSONResponse:
    registry: ReadinessRegistry = request.app.state.readiness
    is_ready, checks = await registry.evaluate()
    return JSONResponse(
        status_code=200 if is_ready else 503,
        content={
            "status": "ready" if is_ready else "unavailable",
            "checks": checks,
        },
        headers=_SECURITY_HEADERS,
    )
