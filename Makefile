UV := $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)

.PHONY: check image

check:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests
	$(UV) run mypy src tests
	$(UV) run pytest --cov=analyzer --cov-report=term-missing
	$(UV) export --frozen --no-dev -o /tmp/requirements-audit.txt >/dev/null && $(UV) run pip-audit -r /tmp/requirements-audit.txt --disable-pip

image:
	docker build -t speprove-analyzer:local .
	$(UV) run pytest tests/container
