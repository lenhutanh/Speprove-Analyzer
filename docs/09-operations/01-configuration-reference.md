# Configuration Reference

Settings are read from environment variables only (`env_file=None`). Bounds are enforced by `SETTINGS_LIMITS` in `src/analyzer/config/settings_limits.py`.

| Variable | Type | Default | Bounds | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `APP_ENV` | enum | `production` | `development`, `staging`, `production` | Enables `/docs` in `development` only; tagged on JSON logs |
| `HOST` | str | `0.0.0.0` | `1..255` chars | HTTP bind address |
| `PORT` | int | `8000` | `1..65535` | HTTP listen port |
| `LOG_LEVEL` | enum | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | Structured JSON log level |
| `JWT_ISSUER` | str | required | `1..255` chars | Must match token `iss` |
| `JWT_AUDIENCE` | str | required | `1..255` chars | Must match token `aud` |
| `JWT_PUBLIC_KEYS` | JSON `kid -> PEM` | required | `1..4` keys | EC P-256 public keys |
| `JWT_MAX_AGE_SECONDS` | int | `60` | `1..300` | Maximum token age and TTL |
| `JWT_LEEWAY_SECONDS` | int | `5` | `0..30` | Clock skew tolerance |
| `MAX_BODY_BYTES` | int | `15728640` | `1024..52428800` | 15 MB default |
| `REQUEST_TIMEOUT_SECONDS` | int | `30` | `1..300` | Per-request timeout |
| `MAX_CONCURRENT_REQUESTS` | int | `4` | `1..64` | Concurrency cap |
| `RETRY_AFTER_SECONDS` | int | `1` | `1..60` | `Retry-After` header on `503` overload |
| `SHUTDOWN_GRACE_SECONDS` | int | `25` | `1..120` | Must stay under compose `stop_grace_period` |
| `MAX_AUDIO_DURATION_SECONDS` | int | `180` | `1..600` | Decoded PCM length cap (`AUD_002`) |
| `DECODER_TIMEOUT_SECONDS` | int | `10` | `1..60` | Hard timeout for `ffmpeg` child process |
| `ONNX_INTRA_OP_THREADS` | int | `1` | `1..8` | ONNX Runtime intra-op CPU thread cap |
| `VAD_MODEL_PATH` | str | `models/silero_vad.onnx` | `1..512` chars | Path to verified Silero VAD ONNX file |
| `PRONUNCIATION_MODEL_PATH` | str (optional) | `None` | `1..512` chars | Optional local path to quantized wav2vec2 ONNX int8 model (mounted read-only from R2 `speprove-models`); when unset `/ready` stays `200` and `/v1/pronunciation` returns `503` |
| `PRONUNCIATION_MODEL_SHA256_PATH` | str (optional) | `None` | `1..512` chars | Optional path to SHA-256 lock file verified before loading the pronunciation model |
| `PRONUNCIATION_VOCAB_PATH` | str | `models/wav2vec2_vocab.json` | `1..512` chars | Path to phoneme vocabulary JSON committed in repo |
| `PRONUNCIATION_ESPEAK_TIMEOUT_SECONDS` | int | `5` | `1..30` | Hard timeout per batched `espeak-ng` subprocess |
| `PRONUNCIATION_MAX_CONCURRENT` | int | `1` | `1..4` | Dedicated concurrency cap for CPU-heavy wav2vec2 inference so S1 `/v1/vad` is not starved |
