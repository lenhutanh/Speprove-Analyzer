# Analyzer scaffold: design

Implements [requirements.md](./requirements.md) (AC1 to AC18). Scope: this repo only. Front end: none. BE side: none in this ticket (the token signer and the adapter belong to the audio gate ticket).

## 1. Overview

A Python FastAPI service, one process per container, with no analysis route. It ships the parts every later route needs: typed settings, ES256 token verification with scopes, a request pipeline (request id, logs, body limit, concurrency limit, timeout), one error shape shared with the BE, probes, a hardened image and the quality gates.

Decisions taken in the requirements (2026-12-18): ES256 with a key pair used only for this call, 60 s tokens and no `jti` cache, one process per container, `pip-audit` as a failing gate.

Alternatives considered:

| Choice | Taken | Rejected, and why |
| :--- | :--- | :--- |
| Middleware kind | Pure ASGI middleware | `BaseHTTPMiddleware`: it buffers the body and cannot wrap `receive`, so AC12 (413 before the body is read in full) cannot be met. |
| Where auth runs | A route dependency that runs before the handler reads the stream | A global middleware: it does not know the scope of the matched route. A `BaseModel` body parameter: FastAPI reads the whole body before it resolves dependencies, which breaks AC4. |
| Audio body | Routes take `Request` and read a limited stream | Pydantic or `UploadFile` body: the same problem, and a second copy of the audio in memory. |
| Logging | `logging` of the standard library with a JSON formatter and `contextvars` | `structlog`: one more dependency for what 40 lines do. |
| Packaging | An application, not a package (`package = false`); `src` on `PYTHONPATH` | A build backend: nothing to publish, one more thing to verify. |
| One command | `Makefile` (`make check`, `make image`) | A task runner dependency (`poethepoet`, `just`). |

## 2. Layout

```text
speprove-analyzer/
├── pyproject.toml            # dependencies, ruff, mypy, pytest, markers
├── uv.lock
├── .python-version
├── Makefile
├── Dockerfile
├── docker-compose.yaml       # limits, read-only root, tmpfs, no ports (AC14, AC17)
├── docker-compose.dev.yaml   # adds 127.0.0.1:8000 for local calls
├── .dockerignore
├── .env.example
├── .github/
│   ├── dependabot.yml
│   └── workflows/ci.yml
├── src/analyzer/
│   ├── __main__.py           # loads settings, exits non-zero on error (AC1), runs the server
│   ├── server.py             # run(app, settings): uvicorn config, graceful shutdown (AC13)
│   ├── main.py               # create_app(settings): middleware, handlers, routers, lifespan
│   ├── config/
│   │   ├── settings.py       # pydantic-settings class, env only
│   │   └── settings_limits.py# SETTINGS_LIMITS: min and max of every numeric setting
│   ├── core/
│   │   ├── context/request_context.py   # contextvar of the request id
│   │   ├── errors/           # error_codes.py (incl. AppError), handlers.py, error_response.py
│   │   ├── logging/logger.py # JSON formatter, logger setup, no token and no audio
│   │   ├── middleware/       # _asgi.py, request_id.py, access_log.py, body_limit.py, concurrency_limit.py, request_timeout.py
│   │   ├── security/         # token_verifier.py, auth_dependency.py
│   │   └── lifecycle/readiness.py       # named readiness checks, shutdown flag
│   └── routes/health.py      # GET /health, GET /ready
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── container/            # asserts on the compose file and the built image
│   └── support/              # key pairs, token builder, slow test app
└── docs/
    ├── layout-and-index.md
    ├── 03-architecture/01-security.md
    ├── 08-integration-contracts/01-api-conventions.md
    ├── 09-operations/01-configuration-reference.md
    ├── 09-operations/02-ci-cd-and-quality-gates.md
    └── specs/scaffold/
```

Rules that follow the BE: no comments and no docstrings in `src` and `tests` (the reason goes in the spec or the docs); a module is lowercase with underscores; a numeric limit comes from one constant, not from a literal in the code; every numeric setting has both a minimum and a maximum (the model and the checks read the same `SETTINGS_LIMITS`).

## 3. Settings (AC1)

`Settings` is a `pydantic-settings` `BaseSettings`: read from the environment only (no `.env` file read in the image), unknown variables ignored, every field typed and bounded. `__main__` builds it inside a `try`; on a validation error it prints, for each failing field, the **environment variable name and the rule that failed, never the value**, exits with code `1` and does not start the server. The value is left out because a bad value can still be a secret pasted in the wrong variable.

| Variable | Type | Default | Bounds (`SETTINGS_LIMITS`) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `APP_ENV` | enum | `production` | `development`, `staging`, `production` | enables `/docs` in `development` only; tagged on JSON logs |
| `HOST` | str | `0.0.0.0` | 1 to 255 chars | |
| `PORT` | int | `8000` | 1 to 65535 | |
| `LOG_LEVEL` | enum | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | |
| `JWT_ISSUER` | str | none, required | 1 to 255 chars | must equal `iss` |
| `JWT_AUDIENCE` | str | none, required | 1 to 255 chars | must equal `aud` |
| `JWT_PUBLIC_KEYS` | JSON object `kid → PEM` | none, required | 1 to 4 keys | two keys during a rotation (AC9); a key that is not a public EC P-256 key fails the start |
| `JWT_MAX_AGE_SECONDS` | int | `60` | 1 to 300 | the longest life of a token and the oldest `iat` accepted |
| `JWT_LEEWAY_SECONDS` | int | `5` | 0 to 30 | clock skew between the two hosts |
| `MAX_BODY_BYTES` | int | `15728640` | 1024 to 52428800 | 15 MB, the `SPEAKING_AUDIO` limit of the BE |
| `REQUEST_TIMEOUT_SECONDS` | int | `30` | 1 to 300 | provisional, to be set with the first measurement of the gate |
| `MAX_CONCURRENT_REQUESTS` | int | `4` | 1 to 64 | provisional, same measurement |
| `RETRY_AFTER_SECONDS` | int | `1` | 1 to 60 | `Retry-After` header on `503` overload |
| `SHUTDOWN_GRACE_SECONDS` | int | `25` | 1 to 120 | must stay under `stop_grace_period` of the container |

The algorithm is not a setting: the allowlist is the constant `("ES256",)` in `token_verifier.py`. AC5 says "the one configured"; a constant is the strictest form of that, and a second algorithm is a code change with a test, not a variable. The service holds **no secret** (only public keys), so nothing in its configuration can leak a signing capability.

## 4. Request pipeline

Order, outermost first (pure ASGI, each one a small class with `__call__(scope, receive, send)`):

1. **Request id** (AC11): reads `X-Request-Id`; keeps it when it matches `^[\w.-]{8,64}$` (the BE rule), else makes a UUID. Sets the contextvar and adds the header to every response, including the ones made by the layers below.
2. **Access log** (AC11): one JSON line when the response finishes: `method`, `path` (no query string), `status`, `durationMs`, `requestId`. `/health` and `/ready` are not logged. It never reads headers other than the request id, so the token cannot reach a log, and it never reads the body.
3. **Body limit** (AC12): if `Content-Length` is above `MAX_BODY_BYTES`, answers `413` at once without touching the stream (intentionally before auth to drop oversized payloads early). It also wraps `receive` and counts the bytes, so a chunked body without `Content-Length` is cut with `413` when the count passes the limit. A request without a body is not affected.
4. **Concurrency limit** (AC18): an integer counter of the requests in progress. Over `MAX_CONCURRENT_REQUESTS` it answers `503` with `Retry-After` and does not queue. The check and the increment have no `await` between them, so one event loop makes it atomic. `/health` and `/ready` are exempt, so a probe still answers when the service is busy.
5. **Request timeout**: `asyncio.timeout(REQUEST_TIMEOUT_SECONDS)` around the rest of the stack. Returns `503` (`SYS_004`) if `response_started` is false; if response headers were already sent, logs the timeout with `requestId` without sending a second response start.
6. **Router**, with the auth dependency on every protected route, then the handler.

A layer that refuses a request builds the answer with `error_response(code)`, the same function the exception handlers use, so the body shape does not depend on who refused.

### 4.1. Auth (AC4 to AC9)

`TokenVerifier` is built once at startup from `JWT_PUBLIC_KEYS` and the claims settings. `auth_dependency(scope)` returns a FastAPI dependency; a route declares `dependencies=[Depends(require_scope("vad"))]` and takes `request: Request`, never a body model. The handler reads the stream itself through the limited `receive` of layer 3. Because FastAPI reads a body only when a route declares a body parameter, **the dependency runs before any byte is read** (AC4). This is a rule of the design and a test (section 8).

Verification steps, in order, each failure being a `401` with `WWW-Authenticate: Bearer` and the same message (`Invalid token`) so the answer does not say which step failed; the reason goes to the log at `warning` with the request id:

1. The header `Authorization` is `Bearer <token>` with one token. Else `AUTH_007` (missing or malformed).
2. `jwt.get_unverified_header` is read only for `kid` and `typ`. A missing or unknown `kid` fails. `typ` must be exactly `at+jwt` (AC7).
3. `jwt.decode(token, key_pem, algorithms=["ES256"], audience=..., issuer=..., leeway=..., options={"require": ["exp", "iat", "iss", "aud", "jti"]})`. The algorithm comes from the constant, never from the token, and `none` or `HS256` fail here (AC5). `require` makes a missing claim an error (AC6). The key is passed as PEM text, not as a `PyJWK` object (see 10, risk 1).
4. Age: `iat <= now + leeway`, `now - iat <= JWT_MAX_AGE_SECONDS + leeway`, and `exp - iat <= JWT_MAX_AGE_SECONDS`, so clock skew is tolerated in both directions and a token that BE signed with a long life is refused too (AC6).
5. Scope: the claim `scope` must be a space-separated `str` (RFC 9068); if missing, not a `str`, or lacking the route's scope, fail with `403` `PERM_001` (AC8).

The public key is chosen by `kid` (AC9): removing a key from `JWT_PUBLIC_KEYS` and restarting rejects its tokens. The `jti` is required and logged, not checked for reuse (decision on replay).

### 4.2. Errors (AC10)

`AppError(error_code, message=None, headers=None)` carries a registry entry `{code, status, message}`; the handlers turn `AppError`, `RequestValidationError` (`422`), `HTTPException` (`404`, `405`) and any other `Exception` (`500`) into one body:

```json
{ "success": false, "message": "Invalid token", "errorCode": "AUTH_003", "requestId": "..." }
```

The same four fields as the BE error body ([BE api-conventions 2.3](../../../../speprove-be/docs/08-integration-contracts/01-api-conventions.md)), so the adapter in the BE reads it without a translation. The `500` body is the fixed message `Unexpected error`, in every environment: no stack, no path, no exception text. The detail goes to the log with the request id.

Registry (aligned with [BE error-codes](../../../../speprove-be/docs/08-integration-contracts/02-error-codes.md)):

| Code | Status | Meaning |
| :--- | :--- | :--- |
| `REQ_001` | 422 | request validation failed |
| `REQ_003` | 413 | body above the limit |
| `AUTH_007` | 401 | token missing or malformed |
| `AUTH_003` | 401 | token invalid (signature, claims, type, age, key) |
| `PERM_001` | 403 | scope missing |
| `RES_001` | 404 | route not found |
| `SYS_001` | 500 | unexpected error |
| `SYS_004` | 503 | not ready, request timed out, or too many requests at once (with `Retry-After` when overloaded) |

### 4.3. Probes and shutdown (AC2, AC3, AC13)

- `GET /health`: `{"status": "ok"}`, `200`, no dependency touched. `GET /ready`: a `ReadinessRegistry` holds named async checks; the scaffold registers `startup` (the lifespan finished and the service is not shutting down). The answer is `{"status": "ready" | "unavailable", "checks": {"startup": "up" | "down"}}` with `200` or `503`. Later tickets register `model` the same way.
- Both routes add `x-content-type-options: nosniff`; uvicorn runs with `server_header=False`, so no header names the software.
- `server.run` builds `uvicorn.Config(app, host="0.0.0.0", port=settings.port, timeout_graceful_shutdown=settings.shutdown_grace_seconds, server_header=False, access_log=False, log_config=None)`. On `SIGTERM` uvicorn stops accepting and waits for the running requests up to the grace period, then exits with `0`. Because ASGI `lifespan` teardown runs after in-flight requests finish, `server.run` sets the shutdown flag on `SIGTERM` (before draining) so `/ready` answers `503` while the running requests finish and the proxy stops sending new ones. The container starts the process in exec form (`CMD ["python", "-m", "analyzer"]`) so the signal reaches it.

## 5. Image and compose (AC14, AC17)

**Dockerfile**, two stages on the same `python:<version>-slim` base:

1. `builder`: copies `uv` from the official image, `uv sync --frozen --no-dev --no-install-project` from `pyproject.toml` and `uv.lock` (a cached layer), copies `src`, bytecode compiled (`UV_COMPILE_BYTECODE=1`) so the read-only root needs no write.
2. `runtime`: copies `.venv` and `src` only. No `uv`, no compiler, no tests, no docs. A user `analyzer` with a fixed non-root uid; `PYTHONPATH=/app/src`, `PYTHONUNBUFFERED=1`, `PYTHONDONTWRITEBYTECODE=1`. `HEALTHCHECK` runs a one-line `python -c` that opens `http://127.0.0.1:${PORT}/health`, because the slim image has no `curl`. No `EXPOSE`-only trust: the port is published by no file in this repo except the dev override.
3. `.dockerignore` leaves out `.git`, `.env*`, `tests`, `docs`, caches. `.env.example` holds names and no value of a real key.

**docker-compose.yaml**: one service `analyzer` with `read_only: true`, `tmpfs: [/tmp]`, `mem_limit`, `cpus`, `pids_limit`, `stop_grace_period` above `SHUTDOWN_GRACE_SECONDS`, `env_file`, a network that is `internal: true`, and **no `ports`**. `docker-compose.dev.yaml` adds `127.0.0.1:8000:8000` for a local call. The deploy compose of the VPS (ticket `ci-cd-staging`) copies these limits; the numbers here are starting values (open question 3).

## 6. CI (AC15)

`.github/workflows/ci.yml` has the shape of the BE workflow: runs on every pull request and on every push to `main`, concurrent runs of one branch cancel the older, read-only repository permission, 20 minutes at most.

| Job | Steps |
| :--- | :--- |
| `check` | checkout with full history; `astral-sh/setup-uv`; `uv sync --frozen`; `ruff check`; `ruff format --check`; `mypy --strict`; `pytest` with coverage (summary and artifact, as the BE); `pip-audit` on the exported lockfile; `gitleaks` |
| `image` (after `check`) | `docker build`; `tests/container` (user is not root, a `HEALTHCHECK` exists, no secret file in the image, `docker compose config` has the limits, the read-only root, the `tmpfs` and no `ports`) |

`make check` runs the `check` steps locally; `make image` runs the `image` steps. No image scan until `ci-cd-staging` picks a tool (the BE dropped Trivy after the March 2026 supply chain incident). `dependabot.yml` covers Python dependencies, GitHub Actions and Docker, weekly, minor and patch grouped as in the BE.

### 6.1. Dependency and base image policy

Only patched versions go in. This is the rule for every dependency, not only PyJWT:

1. **Lock at the latest release that has no known advisory.** The first `uv lock` resolves to the newest versions; before it is committed, `pip-audit` runs on the result and the lockfile is accepted only when it reports nothing. A `>=` floor in `pyproject.toml` names the first fixed version of any package that had an advisory (today `pyjwt[crypto] >= 2.13.0`).
2. **Direct dependencies only where needed**, each with a reason in the configuration or architecture doc. Extras and optional packages are not installed by default.
3. **The lockfile is the only source in CI and in the image** (`uv sync --frozen`); `pip-audit` runs in `check` on every pull request and on a weekly schedule, so an advisory published after a merge turns the build red without a code change.
4. **Dependabot** opens the update pull requests (weekly, minor and patch grouped; a security update is not grouped and is not delayed).
5. **Base images:** `python:<version>-slim` on the latest patch release of the chosen series (3.14.11 at this date), and the `uv` image, both pinned by tag and updated by Dependabot's Docker ecosystem. A fix in the OS layer of the base image is taken by rebuilding on the new patch tag.
6. **Exceptions** (an advisory with no fix, or a finding that does not apply) go in a list in the repo with the advisory id, the reason, the owner and a review date. An entry with no reason fails review.

## 7. Documentation (AC16)

Listed only when it exists, as in the BE. `README.md`: commands (`uv sync`, `make check`, `make image`, run, call with a token). `docs/layout-and-index.md`: the index. `03-architecture/01-security.md`: the threat model (who can call, what each layer stops), the controls with their AC, and the **known gaps**: no TLS or mTLS between BE and analyzer, no `jti` reuse cache (replay window of 60 s), no monitoring, parser attack surface when the audio ticket lands. `08-integration-contracts/01-api-conventions.md`: headers, the error body, the status codes, the token claims the BE must send. `09-operations/01-configuration-reference.md`: section 3 as the reference. `09-operations/02-ci-cd-and-quality-gates.md`: section 6.

## 8. Tests and traceability

`pytest` with `httpx.AsyncClient` over `ASGITransport` for the app; a subprocess for the cases that need a process (AC1, AC13). A registered marker `@pytest.mark.ac(n)` tags each test (`--strict-markers`). `tests/test_traceability.py` reads the AC table of `requirements.md` and fails when an AC number has no test, so the coverage of the criteria is checked by the build.

| AC | How it is tested |
| :--- | :--- |
| 1 | Subprocess with a missing or out-of-range variable: exit code is not `0`, stderr names the variable and not the value, nothing listens on the port |
| 2, 3 | Client call without a token; `/ready` before and after the lifespan and during shutdown; headers checked |
| 4 | A protected route with no header and with a malformed one: `401` and `WWW-Authenticate`; a counting `receive` proves no byte of the body was read |
| 5 | Tokens signed with `HS256`, with `alg: none`, by an unknown `kid` and with a wrong signature |
| 6 | One test per missing claim; wrong `iss` and `aud`; expired; `iat` older than the age; `exp - iat` above the age |
| 7 | A token with another `typ` and one without `typ` |
| 8 | A route registered by the test (`tests/support`) with a scope; token with and without it. No test route in `src` |
| 9 | Two keys: both accepted; one removed: its tokens fail |
| 10 | Each error path returns the four fields; a forced exception returns the fixed `500` with no stack |
| 11 | Valid and invalid incoming ids; the id is in the header and in every captured log line; the token and a byte pattern of the body are absent from the logs |
| 12 | Oversized `Content-Length`; a chunked body that passes the limit; the bytes read stay near the limit |
| 13 | Subprocess started through `server.run` with a slow test app; `SIGTERM` during a request: the request finishes, exit code `0` |
| 14, 17 | `tests/container` on the built image and on `docker compose config` |
| 15 | The CI itself; `make check` is the same command |
| 16 | A test that the files named in the index exist and that `src` and `tests` have no `#` comment lines and no docstrings (a small AST check) |
| 18 | Limit `1` and two overlapping slow requests: the second gets `503` and `Retry-After` |

## 9. Data flow

```mermaid
sequenceDiagram
    participant BE as speprove-be
    participant MW as ASGI layers
    participant AU as auth dependency
    participant H as handler
    BE->>MW: POST /v1/... with Bearer token
    MW->>MW: request id, access log start
    MW->>MW: Content-Length above limit? 413
    MW->>MW: over the concurrency limit? 503
    MW->>AU: route matched
    AU->>AU: header, kid, typ, signature, claims, age, scope
    AU-->>BE: 401 or 403 (body never read)
    AU->>H: allowed
    H->>MW: read the limited stream
    H-->>BE: 200 with measures
    MW->>MW: access log end
```

## 10. Risks

1. **PyJWT advisory CVE-2026-48523** (CWE-347, CVSS 5.4 medium per one tracker): `decode` checks the `alg` of the header against the allowlist but verifies with the algorithm bound to a `PyJWK` key, in versions 2.9.0 up to 2.12.1; fixed in 2.13.0 per NVD-linked trackers (Debian, Mend, Alpine). The design never builds a `PyJWK` or a `PyJWKClient`, and `pyproject.toml` requires `pyjwt[crypto] >= 2.13.0`. The 2.13.0 changelog was not found; read the advisory and the changelog before the first lock.
2. **A synchronous analysis blocks the event loop.** Later routes run their work in a thread or a subprocess; a timeout cancels the wait, not a running thread. The gate ticket must bound the decoder with its own timeout.
3. **Replay in the 60 s window**, accepted and written in the security page.
4. **Clock skew** between the BE and the analyzer makes a good token fail; `JWT_LEEWAY_SECONDS` covers a few seconds, the hosts need NTP.
5. **Provisional limits** (timeout, concurrency, container memory and CPU) are guesses until the gate gives a measurement.
6. **Python version.** 3.14 is the maintained series (3.14.11 on 2026-12-08) and 3.15.0 came out on 2026-10-09. The scaffold uses 3.14; the gate ticket checks that the model runtime has wheels for it before it adds that dependency.

## 11. Facts checked for this design (2026-12-18)

- FastAPI 0.165.1 on 2026-12-03, from `pepy.tech` and an OX Security page; the PyPI page itself was not read. The lockfile fixes the exact version.
- PyJWT: `cryptography` is needed for ES256; the advisory above; fixed in 2.13.0 per the Debian tracker and Mend.
- Python: python.org release pages for 3.14.11 and 3.15.0.
- Docker pattern for `uv` (a cached dependency layer with `--frozen --no-install-project`, a final stage without `uv`): community guides (Depot, Hynek Schlawack, a Microsoft engineering blog), **not** the official `uv` documentation; the flag semantics of `--frozen` and `--locked` are to be confirmed there while writing the Dockerfile.
- Not checked: the current versions of `pydantic-settings`, `ruff`, `mypy`, `pytest`, `httpx`, `pip-audit`, and whether Dependabot has a `uv` ecosystem. The first `uv lock` fixes the versions; the task for it records them.
- Not checked: whether `pip-audit` can filter by severity. If it cannot, the gate fails on any known vulnerability, with an ignore list that names the advisory and the reason (open question 4).

## 12. Open questions

Approved with the recommendations on 2026-12-18 (items 1, 2, 5 and 6 as written; items 3 and 4 are tasks that resolve them: the VPS size comes with the deploy ticket, and the severity filter of `pip-audit` is checked in task 1).

1. **Status of a timed out request.** `503` with `SYS_004` (the BE already uses `SYS_004` for a timeout) or `504`. Recommendation: `503`, because `504` means a gateway got no answer from an upstream, which is not this case.
2. **Provisional values** of `REQUEST_TIMEOUT_SECONDS` (30), `MAX_CONCURRENT_REQUESTS` (4), `JWT_LEEWAY_SECONDS` (5), `SHUTDOWN_GRACE_SECONDS` (25) and the bounds of `SETTINGS_LIMITS`. They are settings, so a wrong guess costs a variable, not a release.
3. **Container limits** in `docker-compose.yaml` (memory, CPU, processes). Starting values to be set when the VPS size is chosen.
4. **Vulnerability gate.** "Fail on high severity" was decided; if `pip-audit` has no severity filter, is "fail on any known vulnerability, with a written ignore list" acceptable?
5. **`Makefile`** as the one command, or another tool.
6. **Python 3.14** for now, as in risk 6.
