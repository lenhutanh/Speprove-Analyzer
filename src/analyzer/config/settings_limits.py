from dataclasses import dataclass


@dataclass(frozen=True)
class IntBounds:
    min: int
    max: int


SETTINGS_LIMITS: dict[str, IntBounds] = {
    "PORT": IntBounds(min=1, max=65535),
    "JWT_ISSUER_LEN": IntBounds(min=1, max=255),
    "JWT_AUDIENCE_LEN": IntBounds(min=1, max=255),
    "JWT_PUBLIC_KEYS_COUNT": IntBounds(min=1, max=4),
    "JWT_MAX_AGE_SECONDS": IntBounds(min=1, max=300),
    "JWT_LEEWAY_SECONDS": IntBounds(min=0, max=30),
    "MAX_BODY_BYTES": IntBounds(min=1024, max=52428800),
    "REQUEST_TIMEOUT_SECONDS": IntBounds(min=1, max=300),
    "MAX_CONCURRENT_REQUESTS": IntBounds(min=1, max=64),
    "RETRY_AFTER_SECONDS": IntBounds(min=1, max=60),
    "SHUTDOWN_GRACE_SECONDS": IntBounds(min=1, max=120),
    "MAX_AUDIO_DURATION_SECONDS": IntBounds(min=1, max=600),
    "DECODER_TIMEOUT_SECONDS": IntBounds(min=1, max=60),
    "ONNX_INTRA_OP_THREADS": IntBounds(min=1, max=8),
    "VAD_MODEL_PATH_LEN": IntBounds(min=1, max=512),
    "PRONUNCIATION_MODEL_PATH_LEN": IntBounds(min=1, max=512),
    "PRONUNCIATION_VOCAB_PATH_LEN": IntBounds(min=1, max=512),
    "PRONUNCIATION_ESPEAK_TIMEOUT_SECONDS": IntBounds(min=1, max=30),
    "PRONUNCIATION_MAX_CONCURRENT": IntBounds(min=1, max=4),
}
