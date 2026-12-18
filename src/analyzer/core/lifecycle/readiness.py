from collections.abc import Awaitable, Callable


class ReadinessRegistry:
    def __init__(self) -> None:
        self._checks: dict[str, Callable[[], Awaitable[bool]]] = {}
        self._started = False
        self._shutting_down = False
        self.register("startup", self._check_startup)

    async def _check_startup(self) -> bool:
        return self._started and not self._shutting_down

    def mark_started(self) -> None:
        self._started = True

    def mark_shutting_down(self) -> None:
        self._shutting_down = True

    def register(self, name: str, check: Callable[[], Awaitable[bool]]) -> None:
        self._checks[name] = check

    async def evaluate(self) -> tuple[bool, dict[str, str]]:
        results: dict[str, str] = {}
        all_ok = True
        for name, check in self._checks.items():
            try:
                ok = await check()
            except Exception:
                ok = False
            results[name] = "up" if ok else "down"
            if not ok:
                all_ok = False
        return all_ok, results
