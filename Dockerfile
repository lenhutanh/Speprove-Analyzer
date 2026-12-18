FROM python:3.14.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src

FROM python:3.14.11-slim AS runtime

RUN groupadd --gid 10001 analyzer \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin analyzer

WORKDIR /app
COPY --from=builder --chown=analyzer:analyzer /app/.venv /app/.venv
COPY --from=builder --chown=analyzer:analyzer /app/src /app/src

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

USER analyzer

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=2)"]

CMD ["python", "-m", "analyzer"]
