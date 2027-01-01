"""Circuit breaker, one per provider and per gateway pod."""

import time
from collections import deque

from .config import BreakerConfig


class CircuitBreaker:
    """closed -> open after too many recent failures -> half_open (one trial) -> closed or open.

    Each pod keeps its own state: it learns about an outage from its own traffic within a few
    requests, and checking it costs no network call."""

    def __init__(self, config: BreakerConfig, clock=time.monotonic):
        self.config, self.clock = config, clock
        self.failures: deque[float] = deque()
        self.opened_at: float | None = None
        self.trial_at: float | None = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.clock() - self.opened_at >= self.config.cooldown_s else "open"

    def allow(self) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open":
            return False
        # Half open: one trial at a time. A trial that never reports back expires.
        if self.trial_at is not None and self.clock() - self.trial_at < self.config.cooldown_s:
            return False
        self.trial_at = self.clock()
        return True

    def success(self) -> None:
        self.failures.clear()
        self.opened_at = self.trial_at = None

    def release(self) -> None:
        """The call ended without saying anything about provider health (e.g. cancelled)."""
        self.trial_at = None

    def failure(self) -> None:
        now = self.clock()
        self.failures.append(now)
        while self.failures and now - self.failures[0] > self.config.window_s:
            self.failures.popleft()
        if self.opened_at is not None or len(self.failures) >= self.config.failures:
            self.opened_at, self.trial_at = now, None
