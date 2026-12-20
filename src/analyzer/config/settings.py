from enum import StrEnum
from typing import Annotated

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from analyzer.config.settings_limits import SETTINGS_LIMITS


class AppEnv(StrEnum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class LogLevel(StrEnum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


def _validate_ec_p256_public_pem(pem_text: str) -> str:
    try:
        key = load_pem_public_key(pem_text.encode("utf-8"))
    except Exception as exc:
        raise ValueError("must be a valid PEM public key") from exc
    if not isinstance(key, ec.EllipticCurvePublicKey) or not isinstance(key.curve, ec.SECP256R1):
        raise ValueError("must be an EC P-256 public key")
    return pem_text


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore", case_sensitive=True)

    app_env: Annotated[AppEnv, Field(default=AppEnv.PRODUCTION, alias="APP_ENV")]
    host: Annotated[str, Field(default="0.0.0.0", alias="HOST", min_length=1, max_length=255)]
    port: Annotated[
        int,
        Field(
            default=8000,
            alias="PORT",
            ge=SETTINGS_LIMITS["PORT"].min,
            le=SETTINGS_LIMITS["PORT"].max,
        ),
    ]
    log_level: Annotated[LogLevel, Field(default=LogLevel.INFO, alias="LOG_LEVEL")]
    jwt_issuer: Annotated[
        str,
        Field(
            alias="JWT_ISSUER",
            min_length=SETTINGS_LIMITS["JWT_ISSUER_LEN"].min,
            max_length=SETTINGS_LIMITS["JWT_ISSUER_LEN"].max,
        ),
    ]
    jwt_audience: Annotated[
        str,
        Field(
            alias="JWT_AUDIENCE",
            min_length=SETTINGS_LIMITS["JWT_AUDIENCE_LEN"].min,
            max_length=SETTINGS_LIMITS["JWT_AUDIENCE_LEN"].max,
        ),
    ]
    jwt_public_keys: Annotated[
        dict[str, str],
        Field(
            alias="JWT_PUBLIC_KEYS",
            min_length=SETTINGS_LIMITS["JWT_PUBLIC_KEYS_COUNT"].min,
            max_length=SETTINGS_LIMITS["JWT_PUBLIC_KEYS_COUNT"].max,
        ),
    ]
    jwt_max_age_seconds: Annotated[
        int,
        Field(
            default=60,
            alias="JWT_MAX_AGE_SECONDS",
            ge=SETTINGS_LIMITS["JWT_MAX_AGE_SECONDS"].min,
            le=SETTINGS_LIMITS["JWT_MAX_AGE_SECONDS"].max,
        ),
    ]
    jwt_leeway_seconds: Annotated[
        int,
        Field(
            default=5,
            alias="JWT_LEEWAY_SECONDS",
            ge=SETTINGS_LIMITS["JWT_LEEWAY_SECONDS"].min,
            le=SETTINGS_LIMITS["JWT_LEEWAY_SECONDS"].max,
        ),
    ]
    max_body_bytes: Annotated[
        int,
        Field(
            default=15728640,
            alias="MAX_BODY_BYTES",
            ge=SETTINGS_LIMITS["MAX_BODY_BYTES"].min,
            le=SETTINGS_LIMITS["MAX_BODY_BYTES"].max,
        ),
    ]
    request_timeout_seconds: Annotated[
        int,
        Field(
            default=30,
            alias="REQUEST_TIMEOUT_SECONDS",
            ge=SETTINGS_LIMITS["REQUEST_TIMEOUT_SECONDS"].min,
            le=SETTINGS_LIMITS["REQUEST_TIMEOUT_SECONDS"].max,
        ),
    ]
    max_concurrent_requests: Annotated[
        int,
        Field(
            default=4,
            alias="MAX_CONCURRENT_REQUESTS",
            ge=SETTINGS_LIMITS["MAX_CONCURRENT_REQUESTS"].min,
            le=SETTINGS_LIMITS["MAX_CONCURRENT_REQUESTS"].max,
        ),
    ]
    retry_after_seconds: Annotated[
        int,
        Field(
            default=1,
            alias="RETRY_AFTER_SECONDS",
            ge=SETTINGS_LIMITS["RETRY_AFTER_SECONDS"].min,
            le=SETTINGS_LIMITS["RETRY_AFTER_SECONDS"].max,
        ),
    ]
    shutdown_grace_seconds: Annotated[
        int,
        Field(
            default=25,
            alias="SHUTDOWN_GRACE_SECONDS",
            ge=SETTINGS_LIMITS["SHUTDOWN_GRACE_SECONDS"].min,
            le=SETTINGS_LIMITS["SHUTDOWN_GRACE_SECONDS"].max,
        ),
    ]
    max_audio_duration_seconds: Annotated[
        int,
        Field(
            default=180,
            alias="MAX_AUDIO_DURATION_SECONDS",
            ge=SETTINGS_LIMITS["MAX_AUDIO_DURATION_SECONDS"].min,
            le=SETTINGS_LIMITS["MAX_AUDIO_DURATION_SECONDS"].max,
        ),
    ]
    decoder_timeout_seconds: Annotated[
        int,
        Field(
            default=10,
            alias="DECODER_TIMEOUT_SECONDS",
            ge=SETTINGS_LIMITS["DECODER_TIMEOUT_SECONDS"].min,
            le=SETTINGS_LIMITS["DECODER_TIMEOUT_SECONDS"].max,
        ),
    ]
    onnx_intra_op_threads: Annotated[
        int,
        Field(
            default=1,
            alias="ONNX_INTRA_OP_THREADS",
            ge=SETTINGS_LIMITS["ONNX_INTRA_OP_THREADS"].min,
            le=SETTINGS_LIMITS["ONNX_INTRA_OP_THREADS"].max,
        ),
    ]
    vad_model_path: Annotated[
        str,
        Field(
            default="models/silero_vad.onnx",
            alias="VAD_MODEL_PATH",
            min_length=SETTINGS_LIMITS["VAD_MODEL_PATH_LEN"].min,
            max_length=SETTINGS_LIMITS["VAD_MODEL_PATH_LEN"].max,
        ),
    ]
    pronunciation_model_path: Annotated[
        str | None,
        Field(
            default=None,
            alias="PRONUNCIATION_MODEL_PATH",
            min_length=SETTINGS_LIMITS["PRONUNCIATION_MODEL_PATH_LEN"].min,
            max_length=SETTINGS_LIMITS["PRONUNCIATION_MODEL_PATH_LEN"].max,
        ),
    ]
    pronunciation_model_sha256_path: Annotated[
        str | None,
        Field(
            default=None,
            alias="PRONUNCIATION_MODEL_SHA256_PATH",
            min_length=SETTINGS_LIMITS["PRONUNCIATION_MODEL_PATH_LEN"].min,
            max_length=SETTINGS_LIMITS["PRONUNCIATION_MODEL_PATH_LEN"].max,
        ),
    ]
    pronunciation_vocab_path: Annotated[
        str,
        Field(
            default="models/wav2vec2_vocab.json",
            alias="PRONUNCIATION_VOCAB_PATH",
            min_length=SETTINGS_LIMITS["PRONUNCIATION_VOCAB_PATH_LEN"].min,
            max_length=SETTINGS_LIMITS["PRONUNCIATION_VOCAB_PATH_LEN"].max,
        ),
    ]
    pronunciation_espeak_timeout_seconds: Annotated[
        int,
        Field(
            default=5,
            alias="PRONUNCIATION_ESPEAK_TIMEOUT_SECONDS",
            ge=SETTINGS_LIMITS["PRONUNCIATION_ESPEAK_TIMEOUT_SECONDS"].min,
            le=SETTINGS_LIMITS["PRONUNCIATION_ESPEAK_TIMEOUT_SECONDS"].max,
        ),
    ]
    pronunciation_max_concurrent: Annotated[
        int,
        Field(
            default=1,
            alias="PRONUNCIATION_MAX_CONCURRENT",
            ge=SETTINGS_LIMITS["PRONUNCIATION_MAX_CONCURRENT"].min,
            le=SETTINGS_LIMITS["PRONUNCIATION_MAX_CONCURRENT"].max,
        ),
    ]

    @field_validator("pronunciation_model_path", "pronunciation_model_sha256_path", mode="before")
    @classmethod
    def empty_optional_path_to_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("jwt_public_keys")
    @classmethod
    def validate_public_keys(cls, value: dict[str, str]) -> dict[str, str]:
        validated: dict[str, str] = {}
        for kid, pem in value.items():
            if not kid:
                raise ValueError("key id must not be empty")
            validated[kid] = _validate_ec_p256_public_pem(pem)
        return validated
