"""micro-v1 snapshot-approx features: hand-computed, offline."""
import pytest

from data.models import OrderBookLevel, OrderBookSnapshot
from strategy.microstructure import (
    FEATURE_NAMES, extract_microstructure, microprice_dev_bps, ofi_best,
    ofi_depth_weighted, wall_persistence)


def snap(ts, bids, asks, symbol="BTCUSDT"):
    return OrderBookSnapshot(
        symbol=symbol, ts_ms=ts, depth=max(len(bids), len(asks)),
        bids=tuple(OrderBookLevel(p, v) for p, v in bids),
        asks=tuple(OrderBookLevel(p, v) for p, v in asks),
        recv_ts_ms=ts, ts_quality="recv")


def test_ofi_same_price_hand_computed():
    prev = snap(0, [(100, 10)], [(101, 10)])
    cur = snap(10_000, [(100, 15)], [(101, 6)])
    # bid +5, ask shrinks 4 -> +4 buy pressure
    assert ofi_best(prev, cur) == 9.0


def test_ofi_price_moves_hand_computed():
    prev = snap(0, [(100, 10)], [(102, 8)])
    cur = snap(10_000, [(101, 7)], [(103, 5)])
    # bid improves: +7 full new size; ask retreats: -8 old size
    assert ofi_best(prev, cur) == -1.0


def test_ofi_depth_weighted_hand_computed():
    prev = snap(0, [(100, 10), (99, 10)], [(101, 10), (102, 10)])
    cur = snap(10_000, [(100, 20), (99, 10)], [(101, 10), (102, 10)])
    # only rank-0 bid +10, weight 1; per-side weight mass 1.5
    assert ofi_depth_weighted(prev, cur) == pytest.approx(10 / 1.5)


def test_microprice_dev_bps_hand_computed():
    s = snap(0, [(100, 30)], [(102, 10)])
    # micro=(102*30+100*10)/40=101.5, mid=101
    assert microprice_dev_bps(s) == pytest.approx(0.5 / 101 * 10_000)


def test_wall_persistence_and_erosion():
    first = snap(0, [(100, 5), (99, 50)], [(101, 5)])
    last = snap(10_000, [(100, 5), (99, 20)], [(101, 5)])
    assert wall_persistence(first, last) == pytest.approx(0.4)
    f = extract_microstructure([first, last], 10_000)
    assert f.values["micro_v1_wall_persistence"] == pytest.approx(0.4)
    assert f.values["micro_v1_wall_erosion"] == pytest.approx(0.6)
    assert f.feature_version == "micro-v1"
    assert set(f.values) == set(FEATURE_NAMES)


def test_gap_invalidates_change_features_not_static():
    a = snap(0, [(100, 10)], [(101, 10)])
    b = snap(200_000, [(100, 30)], [(101, 10)])
    f = extract_microstructure([a, b], 200_000)
    assert f.quality["gap"] is True
    assert f.values["micro_v1_ofi_best"] is None
    assert f.values["micro_v1_imbalance_top1"] == pytest.approx(0.5)


def test_stale_all_none():
    a = snap(0, [(100, 10)], [(101, 10)])
    f = extract_microstructure([a], 200_000)
    assert f.quality["stale"] is True
    assert all(v is None for v in f.values.values())


def test_zero_depth_and_crossed_book_none():
    zero = snap(0, [(100, 0)], [(101, 10)])
    crossed = snap(0, [(102, 10)], [(101, 10)])
    assert microprice_dev_bps(zero) is None
    assert ofi_best(zero, crossed) is None
    f = extract_microstructure([crossed], 0)
    assert f.quality["invalid_book"] is True
    assert all(v is None for v in f.values.values())


def test_lookahead_guard_post_decision_mutation_irrelevant():
    a = snap(0, [(100, 10)], [(101, 10)])
    b = snap(10_000, [(100, 15)], [(101, 6)])
    future1 = snap(20_000, [(100, 999)], [(101, 1)])
    future2 = snap(20_000, [(50, 1)], [(200, 999)])
    f1 = extract_microstructure([a, b, future1], 10_000)
    f2 = extract_microstructure([a, b, future2], 10_000)
    assert f1.values == f2.values
    assert f1.values["micro_v1_ofi_best"] == 9.0


def test_mixed_symbols_and_empty():
    a = snap(0, [(100, 10)], [(101, 10)])
    b = snap(10_000, [(100, 10)], [(101, 10)], symbol="ETHUSDT")
    f = extract_microstructure([a, b], 10_000)
    assert f.quality["mixed_symbols"] is True
    assert all(v is None for v in f.values.values())
    empty = extract_microstructure([], 0)
    assert empty.quality["insufficient_snapshots"] is True
