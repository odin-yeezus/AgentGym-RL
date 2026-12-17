"""FAIL_TO_PASS tests: fail on buggy repo, pass only after proper fix."""

from rate_limiter import TokenBucketLimiter


def test_refill_never_exceeds_capacity():
    lim = TokenBucketLimiter(capacity=5.0, refill_per_sec=2.0)
    assert lim.allow(now=100.0, cost=5.0) is True
    # Must NOT have accumulated > capacity tokens during idle period
    assert lim.allow(now=100.0, cost=1.0) is False


def test_negative_clock_skew_does_not_drain_tokens():
    lim = TokenBucketLimiter(capacity=5.0, refill_per_sec=1.0)
    assert lim.allow(now=10.0, cost=2.0) is True
    # Backwards clock jump must be clamped to 0 elapsed, not subtract tokens
    assert lim.allow(now=5.0, cost=3.0) is True
