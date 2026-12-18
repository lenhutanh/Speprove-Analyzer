from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.types import ASGIApp

from analyzer.config.settings import AppEnv, Settings
from analyzer.core.errors.handlers import register_exception_handlers
from analyzer.core.lifecycle.readiness import ReadinessRegistry
from analyzer.core.logging.logger import configure_logging
from analyzer.core.middleware.access_log import AccessLogMiddleware
from analyzer.core.middleware.body_limit import BodyLimitMiddleware
from analyzer.core.middleware.concurrency_limit import ConcurrencyLimitMiddleware
from analyzer.core.middleware.request_id import RequestIdMiddleware
from analyzer.core.middleware.request_timeout import RequestTimeoutMiddleware
from analyzer.core.security.token_verifier import TokenVerifier
from analyzer.routes.health import router as health_router


def create_app(
    settings: Settings,
    readiness: ReadinessRegistry | None = None,
    register_extra_routes: Callable[[FastAPI], None] | None = None,
) -> ASGIApp:
    configure_logging(settings.log_level, app_env=settings.app_env)
    registry = readiness if readiness is not None else ReadinessRegistry()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        registry.mark_started()
        try:
            yield
        finally:
            registry.mark_shutting_down()

    is_dev = settings.app_env == AppEnv.DEVELOPMENT
    fastapi_app = FastAPI(
        lifespan=lifespan,
        openapi_url="/openapi.json" if is_dev else None,
        docs_url="/docs" if is_dev else None,
        redoc_url=None,
    )
    fastapi_app.state.settings = settings
    fastapi_app.state.readiness = registry
    fastapi_app.state.token_verifier = TokenVerifier(settings)

    register_exception_handlers(fastapi_app)
    fastapi_app.include_router(health_router)
    if register_extra_routes is not None:
        register_extra_routes(fastapi_app)

    pipeline: ASGIApp = RequestTimeoutMiddleware(
        fastapi_app, timeout_seconds=settings.request_timeout_seconds
    )
    pipeline = ConcurrencyLimitMiddleware(
        pipeline,
        max_concurrent_requests=settings.max_concurrent_requests,
        retry_after_seconds=settings.retry_after_seconds,
    )
    pipeline = BodyLimitMiddleware(pipeline, max_body_bytes=settings.max_body_bytes)
    pipeline = AccessLogMiddleware(pipeline)
    pipeline = RequestIdMiddleware(pipeline)
    return pipeline
