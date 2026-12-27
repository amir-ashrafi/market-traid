"""S4.1 continuous-data retention + aggregation tests (offline)."""
from __future__ import annotations

import json
import sqlite3

import pytest

from config.settings import Settings
from data.models import MarketSnapshot, OrderBookLevel, OrderBookSnapshot
from data.retention import (DAY_MS, MINUTE_MS, RetentionPolicy,
                            apply_retention, build_aggregates,
                            continuity_report, plan_retention,
                            protect_event_window, sync_signal_event_windows)
from data.storage import Storage
from strategy.backtest import BacktestConfig, data_quality_report
from strategy.store import SignalsStore

T0 = 1_700_000_100_000  # minute- and 5-minute-aligned


def snap(symbol, ts, last=100.0, mark=99.0, vol=1000.0, turn=100_000.0,
         funding=0.0001):
    return MarketSnapshot(
        symbol=symbol, ts_ms=ts, last_price=last, marked_price=mark,
        underlying_price=None, funding_rate=funding, next_fee_time_ms=None,
        fee_interval_s=14400, volume_24h=vol, turnover_24h=turn,
        open_24h=None, high_24h=None, low_24h=None, last_time_s=None,
        instrument_status=None, request_ts_ms=ts - 100, recv_ts_ms=ts,
        ts_quality="recv")


def book(symbol, ts, bid=99.0, ask=101.0, bid_vol=10.0, ask_vol=5.0):
    return OrderBookSnapshot(
        symbol=symbol, ts_ms=ts, depth=1,
        bids=(OrderBookLevel(bid, bid_vol),),
        asks=(OrderBookLevel(ask, ask_vol),),
        request_ts_ms=ts - 100, recv_ts_ms=ts, ts_quality="recv")


def test_market_bars_hand_computed_and_volume_reset():
    storage = Storage(":memory:")
    # previous sample before the minute (for first delta)
    storage.save_market([snap("X", T0 - 10_000, last=90, vol=900, turn=90_000)])
    storage.save_market([
        snap("X", T0, last=100, mark=99, vol=1000, turn=100_000,
             funding=0.0001),
        snap("X", T0 + 10_000, last=110, mark=109, vol=1300,
             turn=131_000, funding=0.0003),
        # 24h window reset: volume drops -> delta 0, reset counted
        snap("X", T0 + 20_000, last=105, mark=104, vol=200, turn=20_000,
             funding=0.0002),
        snap("X", T0 + 30_000, last=108, mark=107, vol=350, turn=36_000,
             funding=0.0002),
    ])
    result = build_aggregates(storage.conn, T0, T0 + MINUTE_MS,
                              RetentionPolicy())
    assert result["layers"]["market_1m"]["source_rows"] == 4
    row = storage.conn.execute(
        "SELECT last_open, last_high, last_low, last_close, mark_open, "
        "mark_close, volume_delta, turnover_delta, funding_last, "
        "funding_mean, sample_count, gap_flag, reset_count, "
        "first_recv_ts, last_recv_ts FROM market_bars_1m "
        "WHERE symbol='X'").fetchone()
    # volume delta: (1000-900)+(1300-1000)+0(reset)+(350-200) = 550
    assert row == (100, 110, 100, 108, 99, 107, 550.0, 57_000.0,
                   0.0002, pytest.approx(0.0002), 4, 0, 1,
                   T0, T0 + 30_000)
    # gap_flag=0: 4 of 6 expected samples, no gap over threshold.
    storage.close()


def test_aggregate_idempotent_and_5m():
    storage = Storage(":memory:")
    rows = [snap("X", T0 + i * 10_000, last=100 + i, vol=1000 + i * 10,
                 turn=100_000 + i * 1000) for i in range(30)]
    storage.save_market(rows)
    build_aggregates(storage.conn, T0, T0 + 5 * MINUTE_MS,
                     RetentionPolicy())
    first = storage.conn.execute(
        "SELECT symbol, bar_start_ts, last_close, volume_delta, "
        "sample_count FROM market_bars_5m").fetchall()
    build_aggregates(storage.conn, T0, T0 + 5 * MINUTE_MS,
                     RetentionPolicy())
    second = storage.conn.execute(
        "SELECT symbol, bar_start_ts, last_close, volume_delta, "
        "sample_count FROM market_bars_5m").fetchall()
    assert first == second == [("X", T0, 129, 290.0, 30)]
    assert storage.conn.execute(
        "SELECT COUNT(*) FROM market_bars_1m").fetchone()[0] == 5
    cov = storage.conn.execute(
        "SELECT layer, verified FROM aggregation_coverage "
        "ORDER BY layer").fetchall()
    assert ("market_5m", 1) in cov
    storage.close()


def test_aggregate_chunks_with_begin_immediate():
    """Regression: against the live collector, a deferred
    read-then-write transaction failed with 'database is locked'
    (WAL snapshot cannot upgrade once the collector commits).
    build_aggregates must read/compute outside the write lock and
    write each chunk in short BEGIN IMMEDIATE transactions (bars,
    then coverage), committing between them."""
    storage = Storage(":memory:")
    rows = [snap("X", T0 + i * 10_000, last=100 + i, vol=1000 + i * 10,
                 turn=100_000 + i * 1000) for i in range(66)]  # 11 min
    storage.save_market(rows)
    storage.conn.commit()
    statements: list[str] = []
    storage.conn.set_trace_callback(statements.append)
    try:
        result = build_aggregates(storage.conn, T0, T0 + 11 * MINUTE_MS,
                                  RetentionPolicy())
    finally:
        storage.conn.set_trace_callback(None)
    begins = [s for s in statements
              if s.strip().upper().startswith("BEGIN IMMEDIATE")]
    # 3 chunks (5m + 5m + 1m) x 2 short write txns (bars + coverage);
    # the scans themselves run under deferred read snapshots.
    assert len(begins) == 6
    assert result["layers"]["market_1m"]["bars"] == 11
    assert result["layers"]["market_1m"]["source_rows"] == 66
    assert result["layers"]["market_1m"]["verified_buckets"] == 11
    assert result["layers"]["market_5m"]["bars"] == 3
    assert storage.conn.execute(
        "SELECT COUNT(*) FROM market_bars_1m").fetchone()[0] == 11
    assert storage.conn.execute(
        "SELECT sample_count FROM market_bars_5m "
        "WHERE bar_start_ts=?", (T0 + 10 * MINUTE_MS,)).fetchone()[0] == 6
    storage.close()


def test_book_and_ext_oi_aggregates():
    storage = Storage(":memory:")
    storage.save_orderbook(book("X", T0, bid=99, ask=101, bid_vol=10,
                                ask_vol=5))
    storage.save_orderbook(book("X", T0 + 30_000, bid=100, ask=101,
                                bid_vol=20, ask_vol=20))
    storage.conn.executemany(
        "INSERT INTO ext_oi (ts, exchange, symbol_ext, symbol_lbank, oi, "
        "oi_value, interval, label, recv_ts, quality) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(T0, "bybit", "XUSDT", "X", 1000.0, 100_000.0, "5min",
          "external reference — NOT LBank data", T0, "fresh"),
         (T0 + 30_000, "bybit", "XUSDT", "X", 1200.0, 120_000.0, "5min",
          "external reference — NOT LBank data", T0 + 30_000, "fresh"),
         (T0 + 40_000, "bybit", "XUSDT", "X", 9999.0, None, "5min",
          "external reference — NOT LBank data", T0 + 40_000, "stale")])
    storage.conn.commit()
    build_aggregates(storage.conn, T0, T0 + MINUTE_MS, RetentionPolicy())
    brow = storage.conn.execute(
        "SELECT spread_mean, spread_last, bid_depth_mean, "
        "imbalance_last, sample_count, stale_count FROM book_agg_1m"
    ).fetchone()
    assert brow[0] == pytest.approx(1.5) and brow[1] == 1.0
    assert brow[2] == pytest.approx(15.0)
    assert brow[3] == pytest.approx(0.0)
    assert brow[4] == 2
    erow = storage.conn.execute(
        "SELECT oi_mean, oi_last, sample_count, fresh_count, stale_count "
        "FROM ext_oi_agg_1m").fetchone()
    # stale row counted but excluded from stats
    assert erow == (1100.0, 1200.0, 3, 2, 1)
    storage.close()


def _old_db(tmp_path):
    """DB with raw rows 40 days before a fixed 'now'."""
    db = tmp_path / "bot.db"
    storage = Storage(db)
    now = T0 + 40 * DAY_MS
    old = T0
    storage.save_market([snap("X", old + i * 10_000, last=100 + i,
                              vol=1000 + i * 10, turn=100_000 + i * 1000)
                         for i in range(12)])  # two minutes
    storage.save_orderbook(book("X", old))
    storage.save_orderbook(book("X", old + MINUTE_MS))
    return storage, now, old


def test_retention_dry_run_deletes_nothing(tmp_path):
    storage, now, _old = _old_db(tmp_path)
    before = storage.row_counts()
    plan = plan_retention(storage.conn, RetentionPolicy(), now_ms=now)
    assert plan["mode"] == "dry-run"
    # aggregates not built yet -> everything unverified, nothing prunable
    assert plan["market"]["candidate_rows"] == 12
    assert plan["market"]["prunable_rows"] == 0
    assert plan["market"]["unverified_rows"] == 12
    assert storage.row_counts() == before
    storage.close()


def test_apply_prunes_only_verified_and_keeps_protected(tmp_path):
    storage, now, old = _old_db(tmp_path)
    policy = RetentionPolicy(raw_keep_days=30, event_pre_minutes=0,
                             event_post_minutes=1)
    # protect the first minute: window [old, old+60s)
    assert protect_event_window(storage.conn, "X", old, policy,
                                source="test", source_id="e1")
    storage.conn.commit()
    result = apply_retention(storage.conn, policy, now_ms=now)
    # second minute (6 market rows + 1 book) pruned; protected kept
    assert result["deleted"]["lbank_market"] == 6
    assert result["deleted"]["lbank_orderbook"] == 1
    remaining = [r[0] for r in storage.conn.execute(
        "SELECT recv_ts FROM lbank_market ORDER BY recv_ts")]
    assert remaining == [old + i * 10_000 for i in range(6)]
    # aggregates survive pruning (continuity)
    assert storage.conn.execute(
        "SELECT COUNT(*) FROM market_bars_1m").fetchone()[0] == 2
    assert result["vacuum"] is False
    assert storage.conn.execute(
        "SELECT COUNT(*) FROM retention_runs").fetchone()[0] == 1
    storage.close()


def test_apply_refuses_unverified_legacy_bucket(tmp_path):
    storage, now, old = _old_db(tmp_path)
    # legacy request-start row in the same bucket blocks pruning it
    storage.conn.execute(
        "INSERT INTO lbank_market (ts, symbol, last_price, ts_quality) "
        "VALUES (?, 'X', 1.0, 'request_start')", (old + 5_000,))
    storage.conn.commit()
    result = apply_retention(storage.conn, RetentionPolicy(), now_ms=now)
    # first minute kept (legacy present), second minute pruned
    assert result["deleted"]["lbank_market"] == 6
    assert storage.conn.execute(
        "SELECT COUNT(*) FROM lbank_market WHERE ts_quality='request_start'"
    ).fetchone()[0] == 1
    plan = plan_retention(storage.conn, RetentionPolicy(), now_ms=now)
    assert plan["market"]["legacy_rows_kept"] == 1
    storage.close()


def test_signal_event_windows_sync(tmp_path):
    storage, now, old = _old_db(tmp_path)
    signals_db = tmp_path / "signals.db"
    store = SignalsStore(signals_db)
    store.conn.execute(
        "INSERT INTO signals (signal_id, symbol, hypothesis, status, "
        "decision_ts) VALUES ('s1', 'X', 'momentum', 'approved', ?)",
        (old + 30_000,))
    store.conn.commit()
    store.close()
    out = sync_signal_event_windows(
        storage.conn, signals_db,
        RetentionPolicy(event_pre_minutes=30, event_post_minutes=60))
    assert out == {"signals": 1, "windows_added": 1}
    # idempotent
    out2 = sync_signal_event_windows(
        storage.conn, signals_db,
        RetentionPolicy(event_pre_minutes=30, event_post_minutes=60))
    assert out2["windows_added"] == 0
    row = storage.conn.execute(
        "SELECT start_ts, end_ts FROM protected_event_windows").fetchone()
    assert row == (old + 30_000 - 30 * MINUTE_MS,
                   old + 30_000 + 60 * MINUTE_MS)
    storage.close()


def test_continuity_report_and_coverage(tmp_path):
    storage, now, old = _old_db(tmp_path)
    build_aggregates(storage.conn, old, old + 2 * MINUTE_MS,
                     RetentionPolicy())
    rep = continuity_report(storage.conn, days=60, now_ms=now)
    assert rep["layers"]["market_1m"]["rows"] == 2
    assert rep["layers"]["raw_market"]["rows"] == 12
    assert rep["layers"]["market_1m"]["per_day"]
    assert rep["bytes"]["db_bytes"] > 0
    storage.close()


def test_backtest_aggregate_only_warning(tmp_path):
    storage, now, old = _old_db(tmp_path)
    policy = RetentionPolicy(raw_keep_days=30)
    apply_retention(storage.conn, policy, now_ms=now)
    db_path = tmp_path / "bot.db"
    storage.close()
    config = BacktestConfig(start_ms=old, end_ms=old + 2 * MINUTE_MS)
    quality = data_quality_report(db_path, config, Settings())
    assert quality["market_bars_1m_in_range"] == 2
    assert any("does NOT treat" in w for w in quality["warnings"])
    json.dumps(quality, default=str)  # JSON-safe


def test_settings_validation():
    with pytest.raises(ValueError):
        Settings(retention_raw_keep_days=0)
    with pytest.raises(ValueError):
        Settings(retention_event_pre_minutes=-1)
    with pytest.raises(ValueError):
        RetentionPolicy(raw_keep_days=0)
    s = Settings()
    assert s.retention_raw_keep_days == 30.0
    assert s.retention_event_pre_minutes == 30.0
    assert s.retention_event_post_minutes == 60.0


def test_cli_dry_run_default(tmp_path, capsys):
    import retention as retention_cli

    storage, now, old = _old_db(tmp_path)
    db_path = tmp_path / "bot.db"
    storage.close()
    assert retention_cli.main(
        ["retention", "--db", str(db_path)]) == 0
    out = capsys.readouterr()
    assert '"mode": "dry-run"' in out.out
    conn = sqlite3.connect(str(db_path))
    assert conn.execute(
        "SELECT COUNT(*) FROM lbank_market").fetchone()[0] == 12
    conn.close()
    assert retention_cli.main(
        ["aggregate", "--db", str(db_path),
         "--start", str(old), "--end", str(old + 2 * MINUTE_MS)]) == 0
    assert retention_cli.main(
        ["coverage", "--db", str(db_path), "--days", "60"]) == 0


def test_rebuild_after_prune_preserves_complete_bars(tmp_path):
    storage, now, old = _old_db(tmp_path)
    apply_retention(storage.conn, RetentionPolicy(), now_ms=now)
    assert storage.conn.execute(
        "SELECT COUNT(*) FROM lbank_market").fetchone()[0] == 0
    # Re-running aggregation over the pruned range must not shrink bars.
    build_aggregates(storage.conn, old, old + 2 * MINUTE_MS,
                     RetentionPolicy())
    rows = storage.conn.execute(
        "SELECT sample_count FROM market_bars_1m ORDER BY bar_start_ts"
    ).fetchall()
    assert rows == [(6,), (6,)]
    storage.close()


def test_gap_flag_on_sparse_minute():
    storage = Storage(":memory:")
    storage.save_market([snap("X", T0), snap("X", T0 + 50_000)])
    build_aggregates(storage.conn, T0, T0 + MINUTE_MS, RetentionPolicy())
    gap, max_gap = storage.conn.execute(
        "SELECT gap_flag, max_gap_ms FROM market_bars_1m").fetchone()
    assert gap == 1 and max_gap == 50_000
    storage.close()
