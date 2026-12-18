# Analyzer scaffold: requirements

Ticket `chore/scaffold`, the base of `speprove-analyzer`. It comes before the first feature, the audio quality gate (`speprove-be/docs/specs/audio-quality-gate/`). Scope: this repo only. The BE side (signing the token, calling the service) belongs to the audio gate ticket.

## 1. Goal

A Python FastAPI service that is ready to run as a real product and has no feature yet: validated configuration, authentication of the caller, limits on its input, logs and health endpoints, a container image and the quality gates. Every later endpoint (VAD, speech features, pronunciation measures) only adds a route.

## 2. User stories

- As the owner, I want the service to be internal and to accept only calls signed by `speprove-be`, so that nobody else can use the compute or read its results.
- As a developer, I want the same discipline as `speprove-be` (spec, tests tagged with AC, quality gates, numbered docs), so that a new endpoint is a small change.
- As an operator, I want health and readiness endpoints, structured logs with a request id and a clean shutdown, so that I can run, watch and restart it safely.

## 3. Acceptance criteria

| # | WHEN | THEN |
| :--- | :--- | :--- |
| AC1 | The service starts with a missing or invalid setting | It exits with a non-zero code and a message that names the setting, and does not listen. Settings are typed and read from the environment only; secrets are never logged. |
| AC2 | `GET /health` is called | `200` without a token, without touching a dependency, with nothing but the liveness (no version, host or settings), and with `x-content-type-options: nosniff` and no header that names the server software (as `app-foundation` AC3 and AC9 of the BE). |
| AC3 | `GET /ready` is called | `200` without a token once the service can serve, `503` before that, with the status of each thing it waits for (as `GET /ready` of the BE). |
| AC4 | A protected route is called without a bearer token, or with a malformed one | `401` with `WWW-Authenticate: Bearer`. The body is not read and nothing is downloaded. |
| AC5 | The token is signed with an algorithm other than the one configured (including `none`), or by an unknown `kid`, or the signature is wrong | `401`. The accepted algorithm is a fixed allowlist, never read from the token (RFC 8725, algorithm verification). |
| AC6 | The token has no `iss`, `aud`, `exp`, `iat` or `jti`, or `iss`/`aud` differ from the configured values, or it is expired or older than the allowed age | `401`. Required claims are enforced, not only checked when present. |
| AC7 | The token is not of the access-token type (`typ` is not `at+jwt`) | `401`, so another JWT of the system cannot be replayed here (cross-JWT confusion, RFC 8725; type, RFC 9068). |
| AC8 | The token is valid but lacks the scope the route needs | `403`. Each route declares its scope; the test that checks it registers its own route, and no test route ships in `src`. |
| AC9 | Two public keys are configured (rotation) | A token signed by either is accepted, chosen by `kid`; removing the old one rejects its tokens. |
| AC10 | Any error leaves the service | One JSON shape with the fields of the BE error body (`success: false`, `message`, `errorCode`, `requestId`; `docs/08-integration-contracts/01-api-conventions.md`, 2.3 of the BE), so that the BE adapter maps it without a translation. A stable `errorCode` per case from a registry of the service, status codes as in the BE (`401`, `403`, `413`, `422`, `503`), and no stack trace, path or internal detail, in any environment. |
| AC11 | A request comes in | It gets a request id: the `X-Request-Id` of the caller when it matches `^[\w.-]{8,64}$` (the rule of the BE), a new one otherwise. `/health` and `/ready` are not logged. The id is in every log line of the request and in the response header. Logs are structured JSON; the token and the audio are never logged. |
| AC12 | A body is larger than the configured limit | `413` before the body is read in full. The limits (body size, request time) are settings with defaults, not literals. |
| AC13 | The process gets `SIGTERM` | It stops accepting, finishes the running requests within a grace period, then exits `0`. |
| AC14 | The image is built | Multi-stage, Debian slim base, dependencies from the lockfile only (frozen), no dev tools, runs as a non-root user, has a `HEALTHCHECK`, contains no secret. The container does not publish a port by default: the service is reachable only from the private network of the deployment, which is the first layer of isolation (the network setup belongs to the deploy ticket). |
| AC15 | The checks run | Lint and format, strict type check, tests and the image build all pass in CI and locally with one command. Dependencies are scanned for known vulnerabilities. |
| AC16 | A developer reads the repo | `README.md` has the commands; `docs/` is numbered like the BE with `layout-and-index.md`, a configuration reference and a security page; the code has no comments. |
| AC17 | The container runs | Its memory, CPU and process count are limited, its root filesystem is read-only, and temporary files go to a `tmpfs`. The limits are in the compose file, not in the image. |
| AC18 | More requests run at once than the configured limit | The extra request is refused at once with `503` and `Retry-After`, not queued without bound. The limit is a setting with a default. |

## 4. Out of scope

- Any analysis (VAD, features, GOP) and its model: the audio gate ticket.
- Checks of the audio itself (real file type by content and not by the `Content-Type` header, duration limit, timeout and no network for the decoder): the audio gate ticket.
- The BE side: signing the token, the adapter, the resilience settings (`core/resilience`), the error mapping.
- Rate limiting per user (the BE does it); only the limits that protect the service itself.
- Deployment to a host, the gateway in front of the FE and BE, TLS at the edge, the private network, the registry and the CD pipeline (backlog row 10, `ci-cd-staging`). A service mesh is on the roadmap, later.
- Extensions recorded on the security page and not built: TLS or mTLS between the BE and the analyzer, a `jti` reuse cache, monitoring and alerts, a key management service.

## 5. Facts the decisions rest on (checked 2026-12-18)

- RFC 8725 (JWT best current practices): verify the algorithm, and tokens issued for another purpose must not be accepted (cross-JWT confusion). RFC 9068 gives the access-token profile: header type `at+jwt`, signed, with the issuer, audience, expiry and id claims. A newer draft (`rfc8725bis`) is still in progress.
- PyJWT `decode` takes an `algorithms` allowlist, `audience`, `issuer` and `leeway`. How it treats a missing claim depends on its options, so the design must set the required claims explicitly and test it.
- General FastAPI guidance in blogs: run with the production command, one worker per container on a cluster, multi-stage image, non-root user. These are community sources, not the official docs.
- `speprove-be` already depends on `jsonwebtoken` ^9 (`src/core/security/token.service.ts`) and the roadmap already uses a shared token between gateway and services. This mechanism is a self-signed JWT that a resource server can verify; it is not an OAuth2 flow because there is no authorization server.
- OWASP Docker Security Cheat Sheet: limit memory, CPU and processes (rule 7), read-only root filesystem with `tmpfs` for temporary data (rule 8), run as a non-root user (rule 2). Read through excerpts and mirrors; the design must quote the rule numbers from the official page.
- OWASP API Security Top 10 2023, API4 (unrestricted resource consumption): limits on payload size, execution time and concurrency, at the application and the infrastructure.
- OWASP File Upload Cheat Sheet: limit the size, do not trust the `Content-Type` of the client, validate the content.
- PyJWT needs the `cryptography` package for ES256 and takes the `algorithms` allowlist in `decode`; its docs warn against building that list from the token. A search result lists an advisory (CVE-2026-48523) about an allowlist bypass when `decode` is called with a `PyJWK` key, in versions 2.9.0 to 2.12.1: seen only in a search snippet, so the design reads the advisory, pins a fixed version and passes PEM keys, not `PyJWK` objects.
- FastAPI docs (deployment, server workers and containers): one process per container when the cluster replicates; several workers are allowed on a single server with Compose.
- Not found in any source: a recommended token lifetime, and a rule for `jti` reuse. The 60 s and the "no reuse cache" in the open questions stay a project decision.

Not checked yet, so the design must check it before using it: the current versions of Python, FastAPI, `uv`, `ruff`, `mypy`, PyJWT and `pydantic-settings`; what the official FastAPI docs say about workers; vulnerability scanning tools; readiness practice.

## 6. Open questions (a recommendation for each)

1. **Signing algorithm and keys.** Asymmetric, so that a stolen analyzer cannot forge a token: BE holds the private key and the analyzer the public key. ES256 (small, fast) or RS256 (widest support). **Decided 2026-12-18: ES256**, with a key pair used only for this call (not the `ACCESS_TOKEN_SECRET_SIGNATURE` of the user tokens). Support in `jsonwebtoken` 9 and in PyJWT with the `cryptography` extra is confirmed by the design before use.
2. **Token lifetime and replay.** 60 seconds, plus a `jti` check against reuse inside the lifetime? A reuse cache needs memory (a set with expiry), fine for one instance, not for several. **Decided 2026-12-18: 60 s and no reuse cache**, so that the service stays stateless and scales by adding containers. The security page records the replay window as an accepted risk.
3. **Workers.** One process per container (the guidance of the sources found) or Gunicorn with Uvicorn workers. **Decided 2026-12-18: one process per container**, scaled by containers. The official FastAPI docs recommend this on a cluster and allow several workers on a single server with Compose; the choice stays one process because each worker would load its own model and the container memory limit (AC17) is easier to size. Revisit with the first measurement of the gate.
4. **Limits.** Defaults for body size, request time and concurrent requests (AC12, AC18), and for the container memory, CPU and processes (AC17). I propose body 15 MB (the `SPEAKING_AUDIO` limit of the BE); request time, concurrency and the container limits to be set with the first measurement of the gate.
5. **CI.** The BE has quality gates in `docs/09-operations/02-ci-cd-and-quality-gates.md`. I recommend the same host and shape for this repo (a `check` job and an `image` job, gitleaks, dependency audit, Dependabot, no image scan until the deploy ticket picks a tool). Open: who creates the GitHub repository `speprove-analyzer` (I do not push or create remotes).
6. **`/ready` and `/health` without a token** (as in AC2 and AC3). I recommend no token, because the service has no published port and the two routes show nothing but liveness and readiness. To be confirmed.
7. **Vulnerability scan** of dependencies in CI (a tool such as `pip-audit`): **Decided 2026-12-18: yes, a failing gate for high severity**, the same rule as `pnpm audit --audit-level=high` in the BE.

## 7. Front end

None. The service is internal; the FE never calls it.
