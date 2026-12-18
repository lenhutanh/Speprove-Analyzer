from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from analyzer.core.errors.error_response import build_error_json_response, build_error_payload
from analyzer.core.logging.logger import get_logger

_logger = get_logger("analyzer.errors")


async def _handle_app_error(_request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, AppError):
        return build_error_json_response(ERROR_CODES.SYS_001)
    return build_error_json_response(
        exc.error_code,
        message=exc.message,
        headers=exc.headers,
    )


async def _handle_validation_error(_request: Request, _exc: Exception) -> JSONResponse:
    return build_error_json_response(ERROR_CODES.REQ_001)


async def _handle_http_exception(_request: Request, exc: Exception) -> JSONResponse:
    if isinstance(exc, StarletteHTTPException):
        if exc.status_code == 404:
            return build_error_json_response(ERROR_CODES.RES_001)
        if exc.status_code == 405:
            return JSONResponse(
                status_code=405,
                content=build_error_payload(ERROR_CODES.REQ_001, message="Method not allowed"),
            )
    return build_error_json_response(ERROR_CODES.SYS_001)


async def _handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
    _logger.error("unexpected error", exc_info=exc)
    return build_error_json_response(ERROR_CODES.SYS_001)


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, _handle_app_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_exception)
    app.add_exception_handler(Exception, _handle_unexpected_error)
