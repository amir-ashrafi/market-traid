from __future__ import annotations

from data.external.divergence import DivergenceTracker


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


def test_no_flag_when_within_threshold():
    tracker = DivergenceTracker(0.01, 60.0, clock=FakeClock())
    assert tracker.observe("BTCUSDT", "bybit", 64750.0, 64751.0) is None


def test_flag_requires_sustained_window():
    clock = FakeClock()
    tracker = DivergenceTracker(0.01, 60.0, clock=clock)
    # 2% divergence
    assert tracker.observe("XUSDT", "bybit", 102.0, 100.0) is None
    clock.advance(30)
    assert tracker.observe("XUSDT", "bybit", 102.0, 100.0) is None  # only 30s
    clock.advance(31)
    event = tracker.observe("XUSDT", "bybit", 102.0, 100.0)
    assert event is not None
    assert abs(event.pct - 0.02) < 1e-9
    assert event.sustained_s >= 60.0


def test_window_resets_on_recovery():
    clock = FakeClock()
    tracker = DivergenceTracker(0.01, 60.0, clock=clock)
    tracker.observe("XUSDT", "bybit", 102.0, 100.0)
    clock.advance(30)
    tracker.observe("XUSDT", "bybit", 100.0, 100.0)  # back in line -> reset
    clock.advance(70)
    assert tracker.observe("XUSDT", "bybit", 100.5, 100.0) is None  # fresh window


def test_none_prices_ignored():
    tracker = DivergenceTracker(0.01, 60.0, clock=FakeClock())
    assert tracker.observe("XUSDT", "bybit", None, 100.0) is None
    assert tracker.observe("XUSDT", "bybit", 100.0, 0.0) is None
