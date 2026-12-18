import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from tests.support.runtime_env import build_base_env, find_free_port


def _wait_for_ready(base_url: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{base_url}/ready", timeout=0.5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    raise TimeoutError("server did not become ready")


@pytest.mark.ac(13)
def test_sigterm_stops_accepting_finishes_in_flight_and_exits_zero() -> None:
    port = find_free_port()
    env = build_base_env(port, SHUTDOWN_GRACE_SECONDS="5")
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "tests.support.slow_server"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        _wait_for_ready(base_url)

        with ThreadPoolExecutor(max_workers=1) as pool:
            slow_future = pool.submit(httpx.get, f"{base_url}/slow", timeout=5.0)
            time.sleep(0.2)
            proc.send_signal(signal.SIGTERM)
            time.sleep(0.1)

            try:
                ready_during_shutdown = httpx.get(f"{base_url}/ready", timeout=1.0)
                assert ready_during_shutdown.status_code == 503
            except httpx.ConnectError:
                pass

            slow_response = slow_future.result(timeout=5.0)

        exit_code = proc.wait(timeout=5.0)
        assert slow_response.status_code == 200
        assert slow_response.json() == {"status": "finished"}
        assert exit_code == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
