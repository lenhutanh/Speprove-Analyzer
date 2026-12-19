from dataclasses import dataclass


@dataclass(frozen=True)
class ErrorCode:
    code: str
    status: int
    message: str


class ERROR_CODES:
    REQ_001 = ErrorCode(code="REQ_001", status=422, message="Request validation failed")
    REQ_003 = ErrorCode(code="REQ_003", status=413, message="Request body too large")
    AUTH_007 = ErrorCode(code="AUTH_007", status=401, message="Invalid token")
    AUTH_003 = ErrorCode(code="AUTH_003", status=401, message="Invalid token")
    PERM_001 = ErrorCode(code="PERM_001", status=403, message="Insufficient scope")
    RES_001 = ErrorCode(code="RES_001", status=404, message="Not found")
    AUD_001 = ErrorCode(code="AUD_001", status=422, message="Audio cannot be read")
    AUD_002 = ErrorCode(code="AUD_002", status=422, message="Audio exceeds maximum duration")
    SYS_001 = ErrorCode(code="SYS_001", status=500, message="Unexpected error")
    SYS_004 = ErrorCode(code="SYS_004", status=503, message="Service unavailable")


class AppError(Exception):
    def __init__(
        self,
        error_code: ErrorCode,
        message: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.error_code = error_code
        self.message = message if message is not None else error_code.message
        self.headers = headers
        super().__init__(self.message)
