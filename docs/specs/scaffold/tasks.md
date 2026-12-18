# Analyzer scaffold: tasks

Implements [design.md](./design.md) for [requirements.md](./requirements.md). Each task includes its own tests, written with the code (test first where the behaviour is clear). Tick a task only when its checks pass. No commit is made by these tasks; the commits are made by the owner, grouped by meaning.

Scope: `speprove-analyzer` only. No BE change and no FE change.

- [ ] 1. **Project base and first lock** (AC15, AC16)
  Files: `pyproject.toml`, `.python-version`, `Makefile`, `.gitignore`, `.env.example`, `uv.lock`.
  - `pyproject.toml`: `package = false`; runtime dependencies `fastapi`, `uvicorn`, `pydantic-settings`, `pyjwt[crypto] >= 2.13.0`; dev group `pytest`, `pytest-cov`, `anyio`, `httpx`, `ruff`, `mypy`, `pip-audit`; ruff, `mypy --strict`, pytest (`pythonpath = ["src"]`, `--strict-markers`, marker `ac`) configured. Python 3.14 in `.python-version`.
  - Read the PyJWT 2.13.0 changelog and the advisory CVE-2026-48523 before the lock; record the exact versions of every dependency in the commit message or the CI doc.
  - `uv lock`, then `pip-audit` on the exported lockfile: it must report nothing. Check whether `pip-audit` can filter by severity and record the answer in `design.md` section 11 and in the open questions.
  - Confirm `--frozen` and `--locked` in the official `uv` documentation.
  - `Makefile`: `check` (ruff check, ruff format --check, mypy, pytest with coverage, pip-audit) and `image`.
  - Check: `make check` runs on the empty project and passes.

- [ ] 2. **Settings and start failure** (AC1)
  Files: `src/analyzer/config/settings.py`, `config/settings_limits.py`, `src/analyzer/__main__.py`, `tests/unit/test_settings.py`, `tests/integration/test_start_failure.py`.
  - Every variable of design section 3, typed, bounded by `SETTINGS_LIMITS`, no value read from a file. `JWT_PUBLIC_KEYS` parsed as JSON `kid → PEM` and each PEM loaded as an EC P-256 public key at the start.
  - `__main__` prints variable names and rules, never values, exits `1`.
  - Tests: missing variable, out-of-range, wrong type, a private key in `JWT_PUBLIC_KEYS`; subprocess run: exit code is not `0`, stderr names the variable and not its value, nothing listens on the port.

- [ ] 3. **Request context, logging, request id and access log** (AC11)
  Files: `core/context/request_context.py`, `core/logging/logger.py`, `core/middleware/request_id.py`, `core/middleware/access_log.py`, tests.
  - Id rule `^[\w.-]{8,64}$`, response header on every response, JSON log lines with the id, `/health` and `/ready` not logged, no header other than the id read, no body read.
  - Tests: valid and invalid incoming ids; the id in the header and in every captured line; the token and a marker in the body never appear in the logs.

- [ ] 4. **Error registry, handlers, error body** (AC10)
  Files: `core/errors/error_codes.py`, `app_error.py`, `error_response.py`, `handlers.py`, tests.
  - Registry of design 4.2; body `{success, message, errorCode, requestId}`; handlers for `AppError`, `RequestValidationError`, `HTTPException`, `Exception`; the `500` body is the fixed text; `AppError` can carry headers.
  - Tests: each code path returns the four fields and the right status; a forced exception returns the fixed `500` with no stack, no path and no exception text; the detail is in the log with the request id.

- [ ] 5. **Body limit, concurrency limit, request timeout** (AC12, AC18)
  Files: `core/middleware/body_limit.py`, `concurrency_limit.py`, `request_timeout.py`, tests.
  - Pure ASGI; `Content-Length` check, byte counting on `receive`, `413` `REQ_003`; counter with `503` `SYS_004` and `Retry-After`, probes exempt; `asyncio.timeout` with `503` `SYS_004`; track `response_started` so a late limit/timeout after headers were sent logs and does not send a second response start.
  - Tests: oversized `Content-Length` refused with the stream untouched; chunked body cut near the limit; limit `1` and two overlapping slow requests; a probe answers while the limit is full; a slow handler hits the timeout.

- [ ] 6. **Probes, readiness and the app factory** (AC2, AC3)
  Files: `core/lifecycle/readiness.py`, `routes/health.py`, `src/analyzer/main.py`, tests.
  - `create_app(settings)` mounts the middleware in the order of design 4, the handlers, the routes and the lifespan; `/health`, `/ready` with the registry and the shutdown flag; `nosniff` header.
  - Tests: no token needed; `503` before the lifespan finished and while shutting down, `200` after; the body shows nothing but liveness and the status of each check; no header names the server software.

- [ ] 7. **Token verification and scopes** (AC4 to AC9)
  Files: `core/security/token_verifier.py`, `auth_dependency.py`, `scopes.py`, `tests/support/keys.py`, `tests/support/tokens.py`, `tests/support/scoped_app.py`, tests.
  - The steps of design 4.1; `ES256` constant; `require` claims; `typ` `at+jwt`; age (`iat <= now + leeway`, `now - iat <= JWT_MAX_AGE_SECONDS + leeway`, `exp - iat <= JWT_MAX_AGE_SECONDS`); `kid` choice among up to four keys; `scope` as a space separated `str` (missing or non-`str` fails `403`); `401` (`AUTH_007` / `AUTH_003`) with `WWW-Authenticate: Bearer` and one message; `403` `PERM_001`. No `PyJWK`, no `PyJWKClient`.
  - Tests: no header, malformed header, two tokens; `HS256`, `none`, unknown and missing `kid`, wrong signature; one test per missing claim, wrong `iss` and `aud`, expired, old `iat`, future `iat` beyond leeway, long `exp - iat`; wrong `typ`; missing, non-string, and insufficient `scope`; two keys then one removed. A counting `receive` proves no body byte was read on any `401`. The scoped route lives in `tests/support`, not in `src`.

- [ ] 8. **Server runner and clean shutdown** (AC13)
  Files: `src/analyzer/server.py`, `tests/support/slow_server.py`, `tests/integration/test_shutdown.py`.
  - `run(app, settings)` with the uvicorn config of design 4.3; `__main__` calls it; the shutdown flag is set on `SIGTERM` before draining in-flight requests.
  - Test: a subprocess serves a slow test app through `server.run`; `SIGTERM` during a request: the request finishes, `/ready` answered `503` meanwhile, exit code `0` inside the grace period.

- [ ] 9. **Traceability and hygiene tests** (AC15, AC16)
  Files: `tests/test_traceability.py`, `tests/test_repo_hygiene.py`.
  - Traceability: reads the AC table of `requirements.md`, fails when an AC has no `@pytest.mark.ac(n)` test.
  - Hygiene: AST check that `src` and `tests` have no comment lines and no docstrings; the files listed in `docs/layout-and-index.md` exist.

- [ ] 10. **Image and compose** (AC14, AC17)
  Files: `Dockerfile`, `.dockerignore`, `docker-compose.yaml`, `docker-compose.dev.yaml`, `tests/container/`.
  - The two stages of design 5 on the latest patch of the chosen `python:3.14-slim`; non-root fixed uid; `HEALTHCHECK` with `python -c`; no `EXPOSE`-only publication; no secret.
  - Compose: `read_only`, `tmpfs`, `mem_limit`, `cpus`, `pids_limit`, `stop_grace_period` above the grace period, `internal` network, no `ports`; the dev override binds `127.0.0.1:8000`.
  - Tests: user is not root; a healthcheck exists; no `.env`, key or `.git` in the image; `docker compose config` shows the limits, the read-only root, the `tmpfs` and no `ports`.
  - The disk of the development machine is small (the BE image job could not be run locally): if the build cannot run here, say so in the result and rely on the CI `image` job.

- [ ] 11. **CI and Dependabot** (AC15)
  Files: `.github/workflows/ci.yml`, `.github/dependabot.yml`.
  - Jobs `check` and `image` of design 6, the same shape and action versions as the BE `ci.yml`; `pip-audit` also on a weekly schedule; gitleaks with full history; coverage summary and artifact.
  - Dependabot for Python, GitHub Actions and Docker, weekly, minor and patch grouped; confirm in the Dependabot documentation which ecosystem name covers a `uv` project, and use `pip` only if that is what the documentation says.
  - The workflow has not run on GitHub yet when the task ends; say so, as the BE docs do. The first run may need fixes. The owner creates the GitHub repository and sets branch protection.

- [ ] 12. **Documentation** (AC16)
  Files: `README.md`, `docs/layout-and-index.md`, `docs/03-architecture/01-security.md`, `docs/08-integration-contracts/01-api-conventions.md`, `docs/09-operations/01-configuration-reference.md`, `docs/09-operations/02-ci-cd-and-quality-gates.md`.
  - README: commands. Index lists only the files that exist. Security page: threat model, controls per AC, the known gaps (no TLS or mTLS, replay window, no monitoring, parser surface) and the extensions. Contract page: headers, error body, status codes and the token claims the BE must send. Configuration reference: the table of design 3. CI page: design 6 and 6.1, with the exception list.
  - Written in English, as the spec; no claim that is not backed by a test or a command.

- [ ] 13. **Verification** (all AC)
  - `make check` passes: ruff, format, `mypy --strict`, tests with coverage, `pip-audit` (nothing reported, or only entries of the exception list).
  - `make image` passes, or the reason it cannot run here is written down.
  - Run the service with the dev compose and a token made by the test helper: `/health`, `/ready`, a call without a token (`401`), with a token without the scope (`403`).
  - Walk the AC table of `requirements.md` and point each AC to its test or command.
  - Report: what was done per AC, what was not run (the GitHub workflow, possibly the image), and what is left for the audio gate ticket and for `ci-cd-staging`.

## Not in these tasks

The branch `chore/scaffold` and the first commit: the repository has no commit yet, and the commits are grouped by meaning by the owner before any push. The GitHub repository, branch protection and secrets: owner actions.
