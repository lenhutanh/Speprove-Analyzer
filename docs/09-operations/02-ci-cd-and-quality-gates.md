# CI/CD and Quality Gates

## 1. Local and CI Checks

`make check` and the `check` job in `.github/workflows/ci.yml` run:

1. `uv run ruff check src tests`
2. `uv run ruff format --check src tests`
3. `uv run mypy src tests` (`--strict`)
4. `uv run pytest --cov=analyzer --cov-report=term-missing`
5. `uv export --frozen --no-dev` + `uv run pip-audit --disable-pip`
6. `gitleaks/gitleaks-action@v3` (CI only)

`make image` and the `image` CI job build the `Dockerfile` and run `tests/container`.

## 2. Delivery (CD)

On a `push` to `main`, after `check` and `image` pass, the `publish` job in `.github/workflows/ci.yml`:

1. Logs in to `ghcr.io` with `GITHUB_TOKEN` (`packages: write` scoped to this job only).
2. Builds and pushes `ghcr.io/<owner>/speprove-analyzer:<sha>` and `:latest`.
3. When the optional `INFRA_DISPATCH_TOKEN` secret is configured, sends a `repository_dispatch` event (`deploy-analyzer`, `image_tag: <sha>`) to `speprove-infra`, which handles SSH deployment to the VPS, `/ready` verification, and automatic rollback.

## 3. Dependency and Vulnerability Policy

- `uv.lock` is the sole dependency source (`uv sync --frozen`).
- `pyjwt[crypto] >= 2.13.0` is pinned above CVE-2026-48523 (locked in `uv.lock`).
- `pip-audit` does not provide a severity filter flag, so the gate fails on any known vulnerability in runtime dependencies unless explicitly documented in the exception list below.

## 4. Vulnerability Exceptions

None.
