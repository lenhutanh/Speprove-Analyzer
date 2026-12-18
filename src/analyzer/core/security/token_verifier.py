import time
from typing import Any, TypeGuard

import jwt
from jwt.exceptions import PyJWTError

from analyzer.config.settings import Settings
from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from analyzer.core.logging.logger import get_logger

_ALLOWED_ALGORITHMS = ("ES256",)
_REQUIRED_CLAIMS = ["exp", "iat", "iss", "aud", "jti"]
_REQUIRED_TYP = "at+jwt"
_BEARER_HEADER = {"WWW-Authenticate": "Bearer"}
_logger = get_logger("analyzer.security")


def _extract_bearer_token(authorization_header: str | None) -> str:
    if not authorization_header:
        _logger.warning("token rejected", extra={"reason": "missing_header"})
        raise AppError(ERROR_CODES.AUTH_007, headers=_BEARER_HEADER)
    parts = authorization_header.split(" ")
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        _logger.warning("token rejected", extra={"reason": "malformed_header"})
        raise AppError(ERROR_CODES.AUTH_007, headers=_BEARER_HEADER)
    return parts[1]


def _is_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class TokenVerifier:
    def __init__(self, settings: Settings) -> None:
        self._public_keys: dict[str, str] = dict(settings.jwt_public_keys)
        self._issuer = settings.jwt_issuer
        self._audience = settings.jwt_audience
        self._max_age = settings.jwt_max_age_seconds
        self._leeway = settings.jwt_leeway_seconds

    def verify(self, authorization_header: str | None, required_scope: str) -> dict[str, Any]:
        token = _extract_bearer_token(authorization_header)

        try:
            header = jwt.get_unverified_header(token)
        except PyJWTError:
            _logger.warning("token rejected", extra={"reason": "invalid_header"})
            raise AppError(ERROR_CODES.AUTH_003, headers=_BEARER_HEADER) from None

        typ = header.get("typ")
        if typ != _REQUIRED_TYP:
            _logger.warning("token rejected", extra={"reason": "invalid_typ"})
            raise AppError(ERROR_CODES.AUTH_003, headers=_BEARER_HEADER)

        kid = header.get("kid")
        if not isinstance(kid, str) or kid not in self._public_keys:
            _logger.warning("token rejected", extra={"reason": "unknown_kid"})
            raise AppError(ERROR_CODES.AUTH_003, headers=_BEARER_HEADER)

        key_pem = self._public_keys[kid]
        try:
            claims: dict[str, Any] = jwt.decode(
                token,
                key_pem,
                algorithms=list(_ALLOWED_ALGORITHMS),
                audience=self._audience,
                issuer=self._issuer,
                leeway=self._leeway,
                options={"require": _REQUIRED_CLAIMS},
            )
        except PyJWTError:
            _logger.warning("token rejected", extra={"reason": "decode_failed"})
            raise AppError(ERROR_CODES.AUTH_003, headers=_BEARER_HEADER) from None

        iat = claims.get("iat")
        exp = claims.get("exp")
        if not _is_number(iat) or not _is_number(exp):
            _logger.warning("token rejected", extra={"reason": "invalid_timestamps"})
            raise AppError(ERROR_CODES.AUTH_003, headers=_BEARER_HEADER)

        now = time.time()
        if iat > now + self._leeway or (now - iat) > (self._max_age + self._leeway):
            _logger.warning("token rejected", extra={"reason": "iat_out_of_window"})
            raise AppError(ERROR_CODES.AUTH_003, headers=_BEARER_HEADER)

        if (exp - iat) > self._max_age:
            _logger.warning("token rejected", extra={"reason": "ttl_exceeds_max_age"})
            raise AppError(ERROR_CODES.AUTH_003, headers=_BEARER_HEADER)

        _logger.info("token verified", extra={"jti": str(claims["jti"]), "kid": kid})

        scope_claim = claims.get("scope")
        if not isinstance(scope_claim, str) or required_scope not in scope_claim.split():
            _logger.warning("token rejected", extra={"reason": "insufficient_scope"})
            raise AppError(ERROR_CODES.PERM_001)

        return claims
