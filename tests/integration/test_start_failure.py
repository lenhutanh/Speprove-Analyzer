import socket
import subprocess
import sys

import pytest

from tests.support.runtime_env import build_base_env, find_free_port


@pytest.mark.ac(1)
def test_start_fails_on_missing_variable_without_listening() -> None:
    port = find_free_port()
    env = build_base_env(port)
    del env["JWT_ISSUER"]

    result = subprocess.run(
        [sys.executable, "-m", "analyzer"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode != 0
    assert "JWT_ISSUER" in result.stderr
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        assert sock.connect_ex(("127.0.0.1", port)) != 0


@pytest.mark.ac(1)
def test_start_fails_on_invalid_value_without_leaking_value() -> None:
    port = find_free_port()
    secret_marker = "SUPER_SECRET_SHOULD_NOT_LEAK"
    env = build_base_env(port, LOG_LEVEL=secret_marker)

    result = subprocess.run(
        [sys.executable, "-m", "analyzer"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode != 0
    assert "LOG_LEVEL" in result.stderr
    assert secret_marker not in result.stderr
    assert secret_marker not in result.stdout
