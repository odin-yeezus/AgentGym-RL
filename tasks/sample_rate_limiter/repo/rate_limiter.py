"""Sample brownfield module with a subtle token-bucket refill/burst bug."""

from __future__ import annotations


class TokenBucketLimiter:
    def __init__(self, capacity: float, refill_per_sec: float) -> None:
        if capacity <= 0 or refill_per_sec <= 0:
            raise ValueError("capacity and refill_per_sec must be positive")
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.tokens = float(capacity)
        self.last_ts: float = 0.0

    def allow(self, now: float, cost: float = 1.0) -> bool:
        if cost < 0:
            raise ValueError("cost must be non-negative")
        elapsed = now - self.last_ts
        # BUG: does not clamp negative clock skew and fails to cap refill at capacity
        self.tokens = self.tokens + elapsed * self.refill_per_sec
        self.last_ts = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
