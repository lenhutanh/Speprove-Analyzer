import asyncio

from fastapi import FastAPI

from analyzer.config.settings import Settings
from analyzer.core.lifecycle.readiness import ReadinessRegistry
from analyzer.main import create_app
from analyzer.server import run


def main() -> None:
    settings = Settings()
    readiness = ReadinessRegistry()

    def register(app: FastAPI) -> None:
        @app.get("/slow")
        async def slow() -> dict[str, str]:
            await asyncio.sleep(1.0)
            return {"status": "finished"}

    app = create_app(settings, readiness=readiness, register_extra_routes=register)
    run(app, settings, readiness=readiness)


if __name__ == "__main__":
    main()
