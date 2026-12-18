import base64
import json
import time
import uuid
from typing import Any

import jwt

from tests.support.keys import KeyPair


def build_token(
    key_pair: KeyPair,
    *,
    issuer: str = "speprove-be",
    audience: str = "speprove-analyzer",
    scope: object = "vad",
    typ: str | None = "at+jwt",
    algorithm: str = "ES256",
    include_kid: bool = True,
    iat_offset: int = 0,
    ttl: int = 60,
    omit_claims: set[str] | None = None,
    secret_override: str | None = None,
) -> str:
    now = int(time.time())
    payload: dict[str, Any] = {
        "iss": issuer,
        "aud": audience,
        "iat": now + iat_offset,
        "exp": now + iat_offset + ttl,
        "jti": str(uuid.uuid4()),
    }
    if scope is not None:
        payload["scope"] = scope
    for claim in omit_claims or set():
        payload.pop(claim, None)

    headers: dict[str, Any] = {}
    if typ is not None:
        headers["typ"] = typ
    if include_kid:
        headers["kid"] = key_pair.kid

    if algorithm == "none":
        header_obj = {"alg": "none", **headers}
        h_b64 = (
            base64.urlsafe_b64encode(json.dumps(header_obj).encode("utf-8"))
            .rstrip(b"=")
            .decode("ascii")
        )
        p_b64 = (
            base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8"))
            .rstrip(b"=")
            .decode("ascii")
        )
        return f"{h_b64}.{p_b64}."

    signing_key = secret_override if secret_override is not None else key_pair.private_pem
    return jwt.encode(payload, signing_key, algorithm=algorithm, headers=headers)
