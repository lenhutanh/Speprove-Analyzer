# speprove-analyzer

Internal Python FastAPI service that measures the audio of a learner's answer for Speprove (VAD, speech features, pronunciation measures). It returns numbers and decides no score; scoring stays in `speprove-be`.

## Commands

```bash
uv sync --frozen
make check
make image
```

## Run locally

```bash
cp .env.example .env
# Generate or paste an EC P-256 public key in JWT_PUBLIC_KEYS, then export variables:
set -a && source .env && set +a
uv run python -m analyzer
```

## Documentation

See [docs/layout-and-index.md](./docs/layout-and-index.md).
