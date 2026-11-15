from __future__ import annotations

from data.external.base import RetryPolicy
from config.settings import get_settings


def test_circuit_breaker_opens_after_three_403():
    policy = RetryPolicy(get_settings(), "test", rng=_NoRandom())
    now = 100.0
    assert not policy.is_open(now)
    assert policy.record_403(now) is False
    assert policy.record_403(now) is False
    assert policy.record_403(now) is True  # third consecutive 403 opens it
    assert policy.is_open(now)
    remaining = policy.seconds_remaining(now)
    assert 299.0 <= remaining <= 301.0  # 5 min pause (settings default 300s)
    # after the pause it is closed again
    assert not policy.is_open(now + 301.0)


def test_success_resets_counter():
    policy = RetryPolicy(get_settings(), "test", rng=_NoRandom())
    now = 0.0
    policy.record_403(now)
    policy.record_403(now)
    policy.record_success()
    assert policy.record_403(now) is False  # counter was reset


def test_backoff_with_jitter_bounds():
    policy = RetryPolicy(get_settings(), "test", rng=_NoRandom())
    for attempt in range(8):
        delay = policy.next_delay(attempt, now=0.0)
        expected = 2.0 * (2 ** attempt)
        # _NoRandom returns 0.0 -> jitter factor 1.0 - 0.25 => lower bound
        assert expected * 0.75 <= delay <= expected * 1.25
    assert policy.next_delay(20, now=0.0) <= 300.0 * 1.25  # capped at max


class _NoRandom:
    """Deterministic rng returning 0.0 (lower-jitter edge)."""

    def random(self) -> float:
        return 0.0
