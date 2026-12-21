"""In-memory sliding-window rate limiter (per process).

Good enough for a single-instance deployment. Behind several workers/instances, enforce limits at the
reverse proxy or swap this for a shared store such as Redis.
"""

import threading
import time
from collections import defaultdict, deque

from app.core.exceptions import RateLimitError


class RateLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_seconds: float = 60.0) -> None:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > window_seconds:
                hits.popleft()
            if len(hits) >= limit:
                retry = max(1, int(window_seconds - (now - hits[0])))
                raise RateLimitError(f"Too many requests. Try again in {retry} seconds.")
            hits.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
