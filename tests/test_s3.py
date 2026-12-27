"""S3 shadow signal engine tests: offline synthetic data only."""
from __future__ import annotations

import pytest

from config.settings import Settings
from data.models import (ExtOIPoint, MarketSnapshot, OrderBookLevel,
                         OrderBookSnapshot)
from dashboard.queries import shadow_status
from strategy.engine import ShadowSignalEngine
from strategy.features import interpret_oi, robust_z
from strategy.models import ShadowPosition, SignalCandidate
from strategy.replay import load_events, replay_events
from strategy.risk import RiskManager
from strategy.store import SignalsStore

T0 = 1_700_000_000_000


def settings(**kw) -> Settings:
    base = dict(
        min_request_interval_s=0.0,
        shadow_warmup_samples=10, shadow_window_samples=60,
        shadow_min_turnover_usd=0.0, shadow_price_z_threshold=2.5,
        shadow_volume_z_threshold=1.5, shadow_min_abs_return=0.002,
        shadow_cooldown_s=0.0, shadow_timeout_s=600.0,
        shadow_equity_usd=10_000.0, shadow_risk_pct=0.005,
    )
    base.update(kw)
    return Settings(**base)


def snap(symbol="BTCUSDT", ts_s=0, price=100.0, turnover=1_000_000.0,
         funding=0.0, quality="recv") -> MarketSnapshot:
    ts = T0 + int(ts_s * 1000)
    return MarketSnapshot(
        symbol=symbol, ts_ms=ts, last_price=price, marked_price=price,
        underlying_price=price, funding_rate=funding,
        next_fee_time_ms=ts + 28_800_000, fee_interval_s=28_800,
        volume_24h=turnover / price, turnover_24h=turnover,
        open_24h=price, high_24h=price, low_24h=price,
        last_time_s=ts // 1000, instrument_status="1",
        request_ts_ms=ts - 50,
        recv_ts_ms=ts if quality == "recv" else None,
        ts_quality=quality)


def book(symbol="BTCUSDT", ts_s=0, bid=99.9, ask=100.1) -> OrderBookSnapshot:
    ts = T0 + int(ts_s * 1000)
    return OrderBookSnapshot(
        symbol=symbol, ts_ms=ts, depth=2,
        bids=(OrderBookLevel(bid, 10.0), OrderBookLevel(bid - 0.1, 5.0)),
        asks=(OrderBookLevel(ask, 8.0), OrderBookLevel(ask + 0.1, 4.0)),
        request_ts_ms=ts - 50, recv_ts_ms=ts, ts_quality="recv")


def feed_baseline(engine, symbol="BTCUSDT", n=15, start_s=0,
                  price=100.0, turnover=1_000_000.0):
    events = []
    for i in range(n):
        p = price * (1.0005 if i % 2 else 1.0)
        ev = snap(symbol, start_s + i * 10, p, turnover + i * 1000.0)
        events.append(ev)
        engine.on_market(ev)
    return events


def pump(engine, symbol="BTCUSDT", ts_s=150, price=102.0,
         turnover=2_000_000.0):
    return engine.on_market(snap(symbol, ts_s, price, turnover))


# ---------------------------------------------------------------- features

def test_robust_z_and_oi_interpretation_never_oi_alone():
    assert robust_z([1, 2, 3], 10) is None
    assert robust_z([0.0] * 10, 0.0) == 0.0
    assert robust_z([0.0] * 10, 1.0) == 10.0
    assert interpret_oi(0.01, 0.05, 1000) == "new_longs"
    assert interpret_oi(0.01, -0.05, 1000) == "short_covering"
    assert interpret_oi(-0.01, 0.05, 1000) == "new_shorts"
    assert interpret_oi(-0.01, -0.05, 1000) == "long_unwinding"
    assert interpret_oi(0.01, None, 1000) == "unknown"


def test_detector_logs_both_hypotheses_probability_null():
    store = SignalsStore(":memory:")
    engine = ShadowSignalEngine(settings(), store=store, run_id="t")
    feed_baseline(engine)
    candidates = pump(engine)
    assert [(c.hypothesis, c.direction) for c in candidates] == [
        ("momentum", "long"), ("fade", "short")]
    assert all(c.probability is None for c in candidates)
    assert all(0 <= c.rule_score <= 100 for c in candidates)
    assert store.summary()["signals"] == 2
    assert store.summary()["orders"] == 0
    assert store.summary()["fills"] == 0


def test_dump_directions():
    engine = ShadowSignalEngine(settings(), run_id="t")
    feed_baseline(engine)
    candidates = pump(engine, price=98.0)
    assert [(c.hypothesis, c.direction) for c in candidates] == [
        ("momentum", "short"), ("fade", "long")]


def test_warmup_gap_and_legacy_rows_suppress_signals():
    engine = ShadowSignalEngine(settings(), run_id="t")
    feed_baseline(engine, n=5)
    assert pump(engine, ts_s=60) == []          # warm-up incomplete
    engine2 = ShadowSignalEngine(settings(), run_id="t")
    feed_baseline(engine2)
    assert pump(engine2, ts_s=1000) == []       # gap > max_gap resets
    legacy = snap(ts_s=200, price=110.0, turnover=9_000_000.0,
                  quality="request_start")
    assert engine2.on_market(legacy) == []      # never decide on legacy ts


def test_category_fallback_z_source():
    engine = ShadowSignalEngine(settings(), run_id="t")
    for j in range(12):                          # category history
        sym = f"ALT{j}USDT"
        engine.on_market(snap(sym, 0, 10.0, 500_000.0))
        engine.on_market(snap(sym, 10, 10.005, 501_000.0))
    feed_baseline(engine, n=6, start_s=20)
    candidates = pump(engine, ts_s=90)
    assert candidates
    assert candidates[0].features.z_source == "category"


def test_fresh_external_oi_only_and_labeled():
    engine = ShadowSignalEngine(settings(), run_id="t")
    feed_baseline(engine)
    stale = ExtOIPoint("bybit", "BTCUSDT", "BTCUSDT", T0, 100.0, None,
                       "5min", recv_ts_ms=T0 + 140_000, quality="stale")
    engine.on_external_oi([stale])
    candidates = pump(engine)
    assert candidates[0].mode == "core"
    assert candidates[0].features.ext_oi_change_pct is None

    engine2 = ShadowSignalEngine(settings(), run_id="t")
    feed_baseline(engine2)
    for ts_s, oi in ((130, 100.0), (140, 110.0)):
        engine2.on_external_oi([ExtOIPoint(
            "bybit", "BTCUSDT", "BTCUSDT", T0 + ts_s * 1000, oi, None,
            "5min", recv_ts_ms=T0 + ts_s * 1000, quality="fresh")])
    candidates = pump(engine2)
    assert candidates[0].mode == "core+external_OI"
    assert candidates[0].features.oi_interpretation == "new_longs"


# ------------------------------------------------------------- entry/exits

def test_entry_next_snapshot_ask_bid_and_tp_sl_outcomes():
    store = SignalsStore(":memory:")
    engine = ShadowSignalEngine(settings(), store=store, run_id="t")
    feed_baseline(engine)
    pump(engine)
    assert engine.open_positions == []           # not entered at trigger
    engine.on_book(book(ts_s=155, bid=101.9, ask=102.1))
    engine.on_market(snap(ts_s=160, price=102.0, turnover=2_001_000.0))
    by_hyp = {p.hypothesis: p for p in engine.open_positions}
    assert by_hyp["momentum"].entry_price > 102.1   # ask + slippage
    assert by_hyp["fade"].entry_price < 101.9       # bid - slippage
    engine.on_market(snap(ts_s=170, price=104.0, turnover=2_002_000.0))
    closed = {p.hypothesis: p for p in engine.positions
              if p.status == "closed"}
    assert closed["momentum"].exit_reason == "take_profit"
    assert closed["fade"].exit_reason == "stop_loss"
    assert closed["momentum"].net_pnl > 0
    assert closed["fade"].net_pnl < 0
    summary = store.summary()
    assert summary["closed_positions"] == 2
    ledger = store.conn.execute(
        "SELECT COALESCE(SUM(amount_usd),0) FROM pnl_ledger").fetchone()[0]
    assert ledger == pytest.approx(summary["net_pnl_usd"])


def test_stale_book_pessimistic_entry_and_timeout():
    engine = ShadowSignalEngine(settings(shadow_timeout_s=30.0), run_id="t")
    feed_baseline(engine)
    engine.on_book(book(ts_s=0))                 # stale by decision time
    candidates = pump(engine)
    assert candidates[0].features.book_stale is True
    engine.on_market(snap(ts_s=160, price=102.0, turnover=2_001_000.0))
    momentum = [p for p in engine.open_positions
                if p.hypothesis == "momentum"][0]
    assert momentum.entry_price > 102.0          # pessimistic spread+slip
    engine.on_market(snap(ts_s=200, price=102.0, turnover=2_002_000.0))
    assert all(p.exit_reason == "timeout" for p in engine.positions)


def test_sl_first_when_range_touches_both():
    engine = ShadowSignalEngine(settings(), run_id="t")
    feed_baseline(engine)
    pump(engine)
    engine.on_market(snap(ts_s=160, price=102.0, turnover=2_001_000.0))
    momentum = [p for p in engine.open_positions
                if p.hypothesis == "momentum"][0]
    closed = engine.update_outcomes(
        "BTCUSDT", T0 + 170_000, 102.0,
        low=momentum.stop_loss - 1, high=momentum.take_profit + 1)
    assert closed[0].exit_reason == "stop_loss"


def test_cost_gate_rejects_both_and_logs():
    store = SignalsStore(":memory:")
    engine = ShadowSignalEngine(
        settings(shadow_taker_fee_rate=0.01), store=store, run_id="t")
    feed_baseline(engine)
    candidates = pump(engine)
    assert [c.status for c in candidates] == ["rejected_cost"] * 2
    assert engine.pending == []
    assert store.summary()["signal_status"] == {"rejected_cost": 2}


# -------------------------------------------------------------------- risk

def _candidate(**kw) -> SignalCandidate:
    base = dict(signal_id="s1", run_id="t", symbol="BTCUSDT",
                category="crypto", hypothesis="momentum", direction="long",
                decision_ts_ms=T0, reference_price=100.0,
                stop_distance_pct=0.01, target_distance_pct=0.015,
                rule_score=50.0)
    base.update(kw)
    return SignalCandidate(**base)


def _position(**kw) -> ShadowPosition:
    base = dict(position_id="p1", signal_id="x", run_id="t",
                symbol="ETHUSDT", category="crypto", hypothesis="fade",
                direction="short", entry_ts_ms=T0, entry_price=100.0,
                stop_loss=101.0, take_profit=98.5, qty=1.0,
                notional_usd=100.0, leverage=0.01)
    base.update(kw)
    return ShadowPosition(**base)


def test_risk_sizing_and_leverage_reduce():
    risk = RiskManager(settings())
    d = risk.evaluate(_candidate(), 100.0, [], [], 0.0, T0)
    assert d.verdict == "APPROVE"
    assert d.risk_usd == pytest.approx(50.0)     # 0.5% of 10k
    assert d.qty == pytest.approx(50.0)          # 50 / (100*1%)
    tight = RiskManager(settings(shadow_risk_pct=0.05))
    d2 = tight.evaluate(_candidate(stop_distance_pct=0.001), 100.0,
                        [], [], 0.0, T0)
    assert d2.verdict == "REDUCE"
    assert d2.leverage == pytest.approx(3.0)
    assert "leverage_cap_3x" in d2.reason_codes


def test_risk_vetoes():
    risk = RiskManager(settings())
    cand = _candidate()
    assert risk.evaluate(cand, 100.0, [], [], -500.0, T0).verdict == "VETO"
    assert risk.evaluate(cand, 100.0, [], [], 500.0, T0).verdict == "VETO"
    opens = [_position(position_id=f"p{i}", symbol=f"S{i}USDT",
                       category="stock") for i in range(3)]
    d = risk.evaluate(cand, 100.0, opens, [], 0.0, T0)
    assert d.reason_codes == ("max_concurrent_positions",)
    cat = [_position(position_id=f"p{i}", symbol=f"S{i}USDT")
           for i in range(2)]
    d = risk.evaluate(cand, 100.0, cat, [], 0.0, T0)
    assert d.reason_codes == ("category_concentration",)
    dup = [_position(symbol="BTCUSDT", hypothesis="momentum")]
    d = risk.evaluate(cand, 100.0, dup, [], 0.0, T0)
    assert d.reason_codes == ("duplicate_open_position",)
    killed = RiskManager(settings(shadow_kill_switch=True))
    d = killed.evaluate(cand, 100.0, [], [], 0.0, T0)
    assert d.reason_codes == ("kill_switch",)


def test_settings_hard_caps():
    with pytest.raises(ValueError):
        settings(shadow_max_leverage=3.1)
    with pytest.raises(ValueError):
        settings(shadow_max_positions=4)


def test_kill_switch_veto_persisted():
    store = SignalsStore(":memory:")
    engine = ShadowSignalEngine(settings(shadow_kill_switch=True),
                                store=store, run_id="t")
    feed_baseline(engine)
    pump(engine)
    engine.on_market(snap(ts_s=160, price=102.0, turnover=2_001_000.0))
    assert engine.open_positions == []
    assert store.summary()["risk_verdicts"] == {"VETO": 2}
    assert store.summary()["signal_status"] == {"vetoed": 2}


# ------------------------------------------------------------ replay / IO

def _events():
    engine = ShadowSignalEngine(settings(), run_id="live")
    events = feed_baseline(engine)
    events.append(snap(ts_s=150, price=102.0, turnover=2_000_000.0))
    engine.on_market(events[-1])
    events.append(book(ts_s=155, bid=101.9, ask=102.1))
    engine.on_book(events[-1])
    for ts_s, price in ((160, 102.0), (170, 104.0)):
        ev = snap(ts_s=ts_s, price=price, turnover=2_001_000.0)
        events.append(ev)
        engine.on_market(ev)
    return engine, events


def test_replay_parity_with_live_path():
    live, events = _events()
    replayed = replay_events(list(reversed(events)), settings(),
                             run_id="live")
    def pos_tuples(e):
        return [(p.symbol, p.hypothesis, p.direction, p.entry_ts_ms,
                 round(p.entry_price, 8), p.exit_reason,
                 round(p.net_pnl, 8)) for p in e.positions]
    assert pos_tuples(replayed) == pos_tuples(live)
    assert len(replayed.positions) == 2


def test_load_events_recv_only(tmp_path):
    from data.storage import Storage
    db = tmp_path / "bot.db"
    storage = Storage(db)
    storage.save_market([snap(ts_s=0), snap(ts_s=10, quality="request_start")])
    storage.save_orderbook(book(ts_s=5))
    storage.close()
    events = load_events(db)
    kinds = [type(e).__name__ for e in events]
    assert kinds.count("MarketSnapshot") == 1     # legacy row excluded
    assert kinds.count("OrderBookSnapshot") == 1


def test_dashboard_shadow_status(tmp_path):
    path = tmp_path / "signals.db"
    store = SignalsStore(path)
    engine = ShadowSignalEngine(settings(), store=store, run_id="t")
    feed_baseline(engine)
    pump(engine)
    store.close()
    status = shadow_status(path)
    assert status["available"] is True
    assert status["signals"] == 2
    assert set(status["by_hypothesis"]) == {"momentum", "fade"}
    assert shadow_status(tmp_path / "missing.db")["available"] is False


def test_collector_wires_shadow_engine(tmp_path):
    from data.collector import Collector
    from data.storage import Storage
    storage = Storage(tmp_path / "bot.db")
    collector = Collector(settings(), storage, lbank=object())
    try:
        assert collector.shadow is not None
        assert (tmp_path / "signals.db").exists()
    finally:
        collector.close()
        storage.close()
