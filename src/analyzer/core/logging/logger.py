import json
import logging
import sys
from datetime import UTC, datetime

from analyzer.config.settings import AppEnv, LogLevel
from analyzer.core.context.request_context import get_request_id

_STANDARD_RECORD_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys())


class JsonFormatter(logging.Formatter):
    def __init__(self, app_env: AppEnv = AppEnv.PRODUCTION) -> None:
        super().__init__()
        self._app_env = app_env.value

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "env": self._app_env,
            "logger": record.name,
            "message": record.getMessage(),
            "requestId": get_request_id(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_RECORD_ATTRS and key not in payload:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(log_level: LogLevel, app_env: AppEnv = AppEnv.PRODUCTION) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(app_env=app_env))
    root = logging.getLogger("analyzer")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(log_level.value)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
