# Security

## 1. Threat Model

`speprove-analyzer` is an internal compute service. Only `speprove-be` may call protected routes.

## 2. Controls

| Control | AC | Implementation |
| :--- | :--- | :--- |
| Asymmetric JWT verification | AC5, AC9 | `ES256` fixed allowlist (`TokenVerifier`), public EC P-256 keys keyed by `kid`, PEM passed directly (no `PyJWK`). |
| Required claims & type | AC6, AC7 | Enforces `typ: at+jwt`, `iss`, `aud`, `exp`, `iat`, `jti`, and `JWT_MAX_AGE_SECONDS` window. |
| Scope enforcement | AC8 | Route dependency `require_scope` checks space-separated `scope` claim before reading body (AC4). |
| Resource limits | AC12, AC18 | Pure ASGI `BodyLimitMiddleware` (`413`), `ConcurrencyLimitMiddleware` (`503`), `RequestTimeoutMiddleware` (`503`). |
| Safe error & log output | AC10, AC11 | Fixed error envelope without stack/path; JSON logs exclude `Authorization` and audio payloads. |
| Container hardening | AC14, AC17 | Multi-stage `python:3.14.11-slim`, non-root `analyzer` user, `init: true`, `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, `tmpfs: [/tmp:size=64m,noexec,nosuid,nodev]`, `internal: true` network, no published ports. |
| Bounded audio decoder | AC14 | Magic-byte sniffing (ignores `Content-Type`), `ffmpeg` child process with no shell, `-protocol_whitelist pipe`, empty env, no disk writes, hard `DECODER_TIMEOUT_SECONDS`, PCM byte cap (`AUD_002`), SHA-256 verified ONNX model. |

## 3. Known Gaps and Planned Extensions

- **No TLS/mTLS between `speprove-be` and `speprove-analyzer`:** relies on private internal network isolation in deployment.
- **No `jti` replay cache:** accepted 60 s replay window (`JWT_MAX_AGE_SECONDS`) to keep the service stateless.
- **No external monitoring/alerts yet:** deferred to `ci-cd-staging`.
- **Audio parser attack surface:** mitigated by bounded `ffmpeg` subprocess controls, read-only container, and Debian base image patching; monitor `ffmpeg` advisories on rebuild.
