import json

from fastapi.responses import JSONResponse
from starlette.types import Send

from analyzer.core.context.request_context import get_request_id
from analyzer.core.errors.error_codes import ErrorCode


def build_error_payload(error_code: ErrorCode, message: str | None = None) -> dict[str, object]:
    return {
        "success": False,
        "message": message if message is not None else error_code.message,
        "errorCode": error_code.code,
        "requestId": get_request_id() or "",
    }


def build_error_json_response(
    error_code: ErrorCode,
    message: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=error_code.status,
        content=build_error_payload(error_code, message),
        headers=headers,
    )


async def send_asgi_error_response(
    send: Send,
    error_code: ErrorCode,
    message: str | None = None,
    headers: dict[str, str] | None = None,
) -> None:
    body = json.dumps(build_error_payload(error_code, message)).encode("utf-8")
    raw_headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if headers:
        for key, value in headers.items():
            raw_headers.append((key.lower().encode("latin-1"), value.encode("latin-1")))
    await send(
        {
            "type": "http.response.start",
            "status": error_code.status,
            "headers": raw_headers,
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})
