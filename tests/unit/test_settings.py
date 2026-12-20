import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from analyzer.config.settings import AppEnv, LogLevel, Settings
from analyzer.config.settings_limits import SETTINGS_LIMITS
from tests.support.keys import generate_ec_p256_pair, generate_rsa_public_pem


def _set_valid_env(monkeypatch: pytest.MonkeyPatch) -> str:
    pair = generate_ec_p256_pair("key-1")
    monkeypatch.setenv("JWT_ISSUER", "speprove-be")
    monkeypatch.setenv("JWT_AUDIENCE", "speprove-analyzer")
    monkeypatch.setenv("JWT_PUBLIC_KEYS", json.dumps({pair.kid: pair.public_pem}))
    return pair.public_pem


@pytest.mark.ac(1)
def test_settings_loads_defaults_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    public_pem = _set_valid_env(monkeypatch)
    settings = Settings()

    assert settings.app_env == AppEnv.PRODUCTION
    assert settings.port == 8000
    assert settings.log_level == LogLevel.INFO
    assert settings.jwt_issuer == "speprove-be"
    assert settings.jwt_audience == "speprove-analyzer"
    assert settings.jwt_public_keys == {"key-1": public_pem}
    assert settings.jwt_max_age_seconds == 60
    assert settings.jwt_leeway_seconds == 5
    assert settings.max_body_bytes == 15728640
    assert settings.request_timeout_seconds == 30
    assert settings.max_concurrent_requests == 4
    assert settings.shutdown_grace_seconds == 25


@pytest.mark.ac(1)
def test_settings_ignores_dotenv_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("JWT_ISSUER", raising=False)
    monkeypatch.delenv("JWT_AUDIENCE", raising=False)
    monkeypatch.delenv("JWT_PUBLIC_KEYS", raising=False)
    pair = generate_ec_p256_pair("key-1")
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        f"JWT_ISSUER=from-file\nJWT_AUDIENCE=from-file\n"
        f"JWT_PUBLIC_KEYS={json.dumps({pair.kid: pair.public_pem})}\n"
    )
    monkeypatch.chdir(dotenv.parent)

    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.ac(1)
def test_settings_rejects_missing_required_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    monkeypatch.delenv("JWT_ISSUER")

    with pytest.raises(ValidationError) as exc_info:
        Settings()

    locs = {str(err["loc"][0]) for err in exc_info.value.errors()}
    assert "JWT_ISSUER" in locs


@pytest.mark.ac(1)
def test_settings_rejects_out_of_range_port(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    monkeypatch.setenv("PORT", str(SETTINGS_LIMITS["PORT"].max + 1))

    with pytest.raises(ValidationError) as exc_info:
        Settings()

    locs = {str(err["loc"][0]) for err in exc_info.value.errors()}
    assert "PORT" in locs


@pytest.mark.ac(1)
def test_settings_rejects_wrong_type(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    monkeypatch.setenv("MAX_CONCURRENT_REQUESTS", "not-an-int")

    with pytest.raises(ValidationError) as exc_info:
        Settings()

    locs = {str(err["loc"][0]) for err in exc_info.value.errors()}
    assert "MAX_CONCURRENT_REQUESTS" in locs


@pytest.mark.ac(1)
def test_settings_rejects_private_key_and_non_p256_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    pair = generate_ec_p256_pair("key-1")
    monkeypatch.setenv("JWT_PUBLIC_KEYS", json.dumps({"key-1": pair.private_pem}))
    with pytest.raises(ValidationError):
        Settings()

    monkeypatch.setenv("JWT_PUBLIC_KEYS", json.dumps({"key-1": generate_rsa_public_pem()}))
    with pytest.raises(ValidationError):
        Settings()


def test_settings_pronunciation_defaults_and_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    monkeypatch.setenv("PRONUNCIATION_MODEL_PATH", "   ")
    settings = Settings()
    assert settings.pronunciation_model_path is None
    assert settings.pronunciation_model_sha256_path is None
    assert settings.pronunciation_vocab_path == "models/wav2vec2_vocab.json"
    assert settings.pronunciation_max_concurrent == 1

    monkeypatch.setenv("PRONUNCIATION_MAX_CONCURRENT", "9")
    with pytest.raises(ValidationError):
        Settings()
