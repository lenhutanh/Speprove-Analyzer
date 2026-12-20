from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.types import ASGIApp

from analyzer.config.settings import AppEnv, Settings
from analyzer.core.errors.handlers import register_exception_handlers
from analyzer.core.lifecycle.readiness import ReadinessRegistry
from analyzer.core.logging.logger import configure_logging, get_logger
from analyzer.core.middleware.access_log import AccessLogMiddleware
from analyzer.core.middleware.body_limit import BodyLimitMiddleware
from analyzer.core.middleware.concurrency_limit import ConcurrencyLimitMiddleware
from analyzer.core.middleware.request_id import RequestIdMiddleware
from analyzer.core.middleware.request_timeout import RequestTimeoutMiddleware
from analyzer.core.security.token_verifier import TokenVerifier
from analyzer.features.service import SpeechFeaturesService
from analyzer.pronunciation.model import PronunciationModel
from analyzer.pronunciation.service import PronunciationService
from analyzer.routes.health import router as health_router
from analyzer.routes.v1 import router as v1_router
from analyzer.vad.model import VadModel
from analyzer.vad.service import VadService

_logger = get_logger("analyzer.main")


def create_app(
    settings: Settings,
    readiness: ReadinessRegistry | None = None,
    register_extra_routes: Callable[[FastAPI], None] | None = None,
    vad_model: VadModel | None = None,
    vad_service: VadService | None = None,
    speech_features_service: SpeechFeaturesService | None = None,
    pronunciation_model: PronunciationModel | None = None,
    pronunciation_service: PronunciationService | None = None,
) -> ASGIApp:
    configure_logging(settings.log_level, app_env=settings.app_env)
    registry = readiness if readiness is not None else ReadinessRegistry()
    model = (
        vad_model
        if vad_model is not None
        else VadModel(
            settings.vad_model_path,
            intra_op_threads=settings.onnx_intra_op_threads,
        )
    )
    pron_model = (
        pronunciation_model
        if pronunciation_model is not None
        else PronunciationModel(
            model_path=settings.pronunciation_model_path,
            vocab_path=settings.pronunciation_vocab_path,
            sha256_path=settings.pronunciation_model_sha256_path,
            intra_op_threads=settings.onnx_intra_op_threads,
        )
    )
    service = vad_service if vad_service is not None else VadService(settings, model)
    features_service = (
        speech_features_service
        if speech_features_service is not None
        else SpeechFeaturesService(settings, model)
    )
    pron_service = (
        pronunciation_service
        if pronunciation_service is not None
        else PronunciationService(settings, model, pron_model)
    )
    registry.register("model", model.check_ready)
    if pron_model.is_configured:
        registry.register("pronunciation_model", pron_model.check_ready)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if not model.is_ready:
            try:
                model.load()
            except Exception as exc:
                _logger.error("failed to load vad model", extra={"reason": type(exc).__name__})
        if pron_model.is_configured and not pron_model.is_ready:
            try:
                pron_model.load()
            except Exception as exc:
                _logger.error(
                    "failed to load pronunciation model",
                    extra={"reason": type(exc).__name__},
                )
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
    fastapi_app.state.vad_model = model
    fastapi_app.state.vad_service = service
    fastapi_app.state.speech_features_service = features_service
    fastapi_app.state.pronunciation_model = pron_model
    fastapi_app.state.pronunciation_service = pron_service

    register_exception_handlers(fastapi_app)
    fastapi_app.include_router(health_router)
    fastapi_app.include_router(v1_router)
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
