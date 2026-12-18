import signal
from types import FrameType

import uvicorn
from starlette.types import ASGIApp

from analyzer.config.settings import Settings
from analyzer.core.lifecycle.readiness import ReadinessRegistry


class _GracefulServer(uvicorn.Server):
    def __init__(
        self,
        config: uvicorn.Config,
        readiness: ReadinessRegistry | None = None,
    ) -> None:
        super().__init__(config)
        self._readiness = readiness

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        if self._readiness is not None:
            self._readiness.mark_shutting_down()
        super().handle_exit(sig, frame)
        if sig == signal.SIGTERM and sig in self._captured_signals:
            self._captured_signals.remove(sig)


def run(
    app: ASGIApp,
    settings: Settings,
    readiness: ReadinessRegistry | None = None,
) -> None:
    config = uvicorn.Config(
        app,
        host=settings.host,
        port=settings.port,
        timeout_graceful_shutdown=settings.shutdown_grace_seconds,
        server_header=False,
        access_log=False,
        log_config=None,
    )
    server = _GracefulServer(config, readiness=readiness)
    server.run()
