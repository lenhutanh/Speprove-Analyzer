from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.mark.ac(14)
def test_dockerfile_is_hardened_multistage_non_root_with_healthcheck() -> None:
    dockerfile = (_ROOT / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (_ROOT / ".dockerignore").read_text(encoding="utf-8")

    assert "FROM python:3.14.11-slim AS builder" in dockerfile
    assert "FROM python:3.14.11-slim AS runtime" in dockerfile
    assert "uv sync --frozen --no-dev --no-install-project" in dockerfile
    assert "USER analyzer" in dockerfile
    assert "OMP_NUM_THREADS=1" in dockerfile
    assert "ffmpeg" in dockerfile
    assert "espeak-ng" in dockerfile
    assert "wav2vec2_vocab.json" in dockerfile
    assert "sha256sum -c models/silero_vad.onnx.sha256" in dockerfile
    assert "HEALTHCHECK " in dockerfile
    assert "EXPOSE " not in dockerfile
    assert ".env" in dockerignore
    assert ".git" in dockerignore
    assert "tests" in dockerignore


@pytest.mark.ac(17)
def test_compose_enforces_limits_readonly_tmpfs_internal_network_and_no_ports() -> None:
    compose = (_ROOT / "docker-compose.yaml").read_text(encoding="utf-8")

    assert "init: true" in compose
    assert "read_only: true" in compose
    assert "cap_drop:" in compose
    assert "- ALL" in compose
    assert "no-new-privileges:true" in compose
    assert "tmpfs:" in compose
    assert "/tmp:size=64m,noexec,nosuid,nodev" in compose
    assert "mem_limit:" in compose
    assert "cpus:" in compose
    assert "pids_limit:" in compose
    assert "stop_grace_period:" in compose
    assert "internal: true" in compose
    assert "ports:" not in compose
