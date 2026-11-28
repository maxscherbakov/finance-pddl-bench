"""Async rate limiting helpers.

The evaluation runner uses a single process-wide limiter so that the total
number of API calls never exceeds ``max_calls_per_minute``.  Calls are spaced
evenly instead of being sent in bursts: with 15 calls/minute the next call is
allowed only after four seconds.  This is conservative and keeps us below
sliding-window rate limits.
"""

from __future__ import annotations

import asyncio

__all__ = ["AsyncRateLimiter"]


class AsyncRateLimiter:
    """Allow at most ``max_calls`` acquisitions per ``period_sec`` seconds."""

    def __init__(self, max_calls: int, period_sec: float = 60.0) -> None:
        if max_calls <= 0:
            raise ValueError("max_calls must be positive")
        if period_sec <= 0:
            raise ValueError("period_sec must be positive")
        self.max_calls = int(max_calls)
        self.period_sec = float(period_sec)
        self._interval = self.period_sec / self.max_calls
        self._next_at = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until the next call is allowed and reserve its slot."""
        async with self._lock:
            loop = asyncio.get_running_loop()
            now = loop.time()
            wait_for = self._next_at - now
            self._next_at = max(now, self._next_at) + self._interval
        if wait_for > 0:
            await asyncio.sleep(wait_for)
