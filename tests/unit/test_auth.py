import httpx
import pytest
from starlette.types import ASGIApp, Message, Scope

from tests.support.keys import generate_ec_p256_pair
from tests.support.runtime_env import make_settings
from tests.support.scoped_app import create_scoped_test_app
from tests.support.tokens import build_token


async def _post_token(app: ASGIApp, token: str, content: bytes = b"") -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        return await client.post(
            "/v1/test-vad",
            headers={"Authorization": f"Bearer {token}"},
            content=content,
        )


@pytest.mark.ac(4)
@pytest.mark.anyio
@pytest.mark.parametrize("header", [None, "Basic abc", "Bearer", "Bearer a b"])
async def test_missing_or_malformed_bearer_returns_401_without_reading_body(
    monkeypatch: pytest.MonkeyPatch,
    header: str | None,
) -> None:
    pair = generate_ec_p256_pair("key-1")
    app = create_scoped_test_app(make_settings(monkeypatch, pair))

    receive_calls = 0
    sent: list[Message] = []

    async def counting_receive() -> Message:
        nonlocal receive_calls
        receive_calls += 1
        return {"type": "http.request", "body": b"audio-bytes", "more_body": False}

    async def capture_send(message: Message) -> None:
        sent.append(message)

    headers = [(b"content-length", b"11")]
    if header is not None:
        headers.append((b"authorization", header.encode("ascii")))

    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/test-vad",
        "headers": headers,
        "query_string": b"",
    }
    await app(scope, counting_receive, capture_send)

    assert receive_calls == 0
    assert sent[0]["status"] == 401
    raw_headers = {k.lower(): v for k, v in sent[0]["headers"]}
    assert raw_headers[b"www-authenticate"] == b"Bearer"


@pytest.mark.ac(5)
@pytest.mark.anyio
async def test_wrong_algorithm_unknown_kid_or_bad_signature_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pair = generate_ec_p256_pair("key-1")
    other_pair = generate_ec_p256_pair("key-1")
    unknown_kid_pair = generate_ec_p256_pair("key-unknown")
    app = create_scoped_test_app(make_settings(monkeypatch, pair))

    bad_tokens = [
        build_token(pair, algorithm="HS256", secret_override="hmac-secret-32-bytes-minimum-len"),
        build_token(pair, algorithm="none"),
        build_token(unknown_kid_pair),
        build_token(pair, include_kid=False),
        build_token(other_pair),
    ]

    for token in bad_tokens:
        response = await _post_token(app, token, content=b"abc")
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.json()["errorCode"] == "AUTH_003"


@pytest.mark.ac(6)
@pytest.mark.anyio
@pytest.mark.parametrize("missing_claim", ["iss", "aud", "exp", "iat", "jti"])
async def test_missing_required_claim_rejected(
    monkeypatch: pytest.MonkeyPatch, missing_claim: str
) -> None:
    pair = generate_ec_p256_pair("key-1")
    app = create_scoped_test_app(make_settings(monkeypatch, pair))
    response = await _post_token(app, build_token(pair, omit_claims={missing_claim}))
    assert response.status_code == 401


@pytest.mark.ac(6)
@pytest.mark.anyio
async def test_wrong_issuer_audience_expired_or_age_exceeded_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pair = generate_ec_p256_pair("key-1")
    app = create_scoped_test_app(make_settings(monkeypatch, pair))

    bad_tokens = [
        build_token(pair, issuer="wrong-issuer"),
        build_token(pair, audience="wrong-audience"),
        build_token(pair, iat_offset=-100, ttl=10),
        build_token(pair, iat_offset=-70, ttl=120),
        build_token(pair, iat_offset=30, ttl=30),
        build_token(pair, iat_offset=0, ttl=61),
    ]

    for token in bad_tokens:
        assert (await _post_token(app, token)).status_code == 401


@pytest.mark.ac(7)
@pytest.mark.anyio
async def test_wrong_or_missing_typ_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    pair = generate_ec_p256_pair("key-1")
    app = create_scoped_test_app(make_settings(monkeypatch, pair))

    for bad_typ in ["JWT", None]:
        assert (await _post_token(app, build_token(pair, typ=bad_typ))).status_code == 401


@pytest.mark.ac(8)
@pytest.mark.anyio
async def test_scope_enforced_with_403_when_missing_or_insufficient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pair = generate_ec_p256_pair("key-1")
    app = create_scoped_test_app(make_settings(monkeypatch, pair), required_scope="vad")

    for bad_scope in [None, ["vad"], "features"]:
        response = await _post_token(app, build_token(pair, scope=bad_scope))
        assert response.status_code == 403
        assert response.json()["errorCode"] == "PERM_001"

    ok = await _post_token(app, build_token(pair, scope="features vad"), content=b"hello")
    assert ok.status_code == 200
    assert ok.json() == {"bytes": 5}


@pytest.mark.ac(9)
@pytest.mark.anyio
async def test_key_rotation_accepts_both_keys_then_rejects_removed_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key_1 = generate_ec_p256_pair("key-1")
    key_2 = generate_ec_p256_pair("key-2")

    app_both = create_scoped_test_app(make_settings(monkeypatch, key_1, key_2))
    token_1 = build_token(key_1)
    token_2 = build_token(key_2)

    assert (await _post_token(app_both, token_1)).status_code == 200
    assert (await _post_token(app_both, token_2)).status_code == 200

    app_rotated = create_scoped_test_app(make_settings(monkeypatch, key_2))
    assert (await _post_token(app_rotated, token_1)).status_code == 401
    assert (await _post_token(app_rotated, token_2)).status_code == 200
