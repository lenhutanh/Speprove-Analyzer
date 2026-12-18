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

## 2. Dependency and Vulnerability Policy

- `uv.lock` is the sole dependency source (`uv sync --frozen`).
- `pyjwt[crypto] >= 2.13.0` is pinned above CVE-2026-48523 (locked at `2.15.1`).
- `pip-audit` 2.10.1 does not provide a severity filter flag, so the gate fails on any known vulnerability in runtime dependencies unless explicitly documented in the exception list below.
- **Status:** `.github/workflows/ci.yml` has not run on GitHub yet (repository remote/branch protection are owner actions).

## 3. Vulnerability Exceptions

None.
