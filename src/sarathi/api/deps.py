"""Shared API dependencies."""

from __future__ import annotations

import time
from collections import defaultdict

from fastapi import Request

from sarathi.container import Container


def get_container(request: Request) -> Container:
    return request.app.state.container


class RateLimiter:
    """Per-key token bucket - protects the bot & LLM budget from spam/flooding."""

    def __init__(self, rate_per_minute: int = 20, burst: int = 10):
        self.rate = rate_per_minute / 60.0
        self.burst = burst
        self._buckets: dict[str, tuple[float, float]] = defaultdict(lambda: (float(burst), time.monotonic()))

    def allow(self, key: str) -> bool:
        tokens, last = self._buckets[key]
        now = time.monotonic()
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        if tokens < 1:
            self._buckets[key] = (tokens, now)
            return False
        self._buckets[key] = (tokens - 1, now)
        return True
