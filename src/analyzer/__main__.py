import sys

from pydantic import ValidationError

from analyzer.config.settings import Settings
from analyzer.core.lifecycle.readiness import ReadinessRegistry
from analyzer.main import create_app
from analyzer.server import run


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ())) or "SETTINGS"
            msg = err.get("msg", "invalid value")
            print(f"Configuration error for {loc}: {msg}", file=sys.stderr)
        sys.exit(1)
    except Exception:
        print("Configuration error: invalid environment settings", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    settings = load_settings()
    readiness = ReadinessRegistry()
    app = create_app(settings, readiness=readiness)
    run(app, settings, readiness=readiness)


if __name__ == "__main__":
    main()
