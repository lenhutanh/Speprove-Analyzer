import io
import json
import logging
import os
import socket

import pytest

from analyzer.config.settings import LogLevel, Settings
from analyzer.core.logging.logger import configure_logging
from tests.support.keys import KeyPair, generate_ec_p256_pair


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def build_base_env(port: int, *pairs: KeyPair, **extra: str) -> dict[str, str]:
    key_pairs = pairs if pairs else (generate_ec_p256_pair("key-1"),)
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": "src:.",
        "PORT": str(port),
        "JWT_ISSUER": "speprove-be",
        "JWT_AUDIENCE": "speprove-analyzer",
        "JWT_PUBLIC_KEYS": json.dumps({p.kid: p.public_pem for p in key_pairs}),
    }
    env.update(extra)
    return env


def make_settings(monkeypatch: pytest.MonkeyPatch, *pairs: KeyPair) -> Settings:
    key_pairs = pairs if pairs else (generate_ec_p256_pair("key-1"),)
    monkeypatch.setenv("JWT_ISSUER", "speprove-be")
    monkeypatch.setenv("JWT_AUDIENCE", "speprove-analyzer")
    monkeypatch.setenv(
        "JWT_PUBLIC_KEYS",
        json.dumps({p.kid: p.public_pem for p in key_pairs}),
    )
    return Settings()


def capture_analyzer_logs() -> io.StringIO:
    configure_logging(LogLevel.INFO)
    stream = io.StringIO()
    for handler in logging.getLogger("analyzer").handlers:
        if isinstance(handler, logging.StreamHandler):
            handler.setStream(stream)
    return stream
