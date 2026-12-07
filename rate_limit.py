"""
Per-user rate limiting for the endpoints that call the LLM.

A sliding window kept in memory: enough for one server process. With several
processes or instances, each keeps its own counts — use a shared store (e.g. Redis)
for a global limit.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


class RateLimiter:
    """Allow at most `limit` calls per `window` seconds for each key. `limit=0` disables it."""

    def __init__(
        self,
        limit: int,
        window: float = 60.0,
        clock: Callable[[], float] = time.monotonic,  # tests pass a fake clock
    ) -> None:
        self.limit = limit
        self.window = window
        self._clock = clock
        self._calls: dict[str, deque[float]] = defaultdict(deque)

    def hit(self, key: str) -> float | None:
        """Record a call for `key`.

        Returns None if it's allowed, otherwise the seconds until the next call will be.
        """
        if self.limit <= 0:
            return None
        now = self._clock()
        calls = self._calls[key]
        while calls and calls[0] <= now - self.window:
            calls.popleft()
        if len(calls) >= self.limit:
            return calls[0] + self.window - now
        calls.append(now)
        return None
