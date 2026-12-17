"""PASS_TO_PASS regression tests: must continue passing before and after patch."""

import pytest
from rate_limiter import TokenBucketLimiter


def test_basic_burst_and_refill():
    lim = TokenBucketLimiter(capacity=3.0, refill_per_sec=1.0)
    assert lim.allow(now=0.0, cost=2.0) is True
    assert lim.allow(now=0.0, cost=2.0) is False
    assert lim.allow(now=1.0, cost=2.0) is True


def test_invalid_init_raises():
    with pytest.raises(ValueError):
        TokenBucketLimiter(capacity=0, refill_per_sec=1.0)
