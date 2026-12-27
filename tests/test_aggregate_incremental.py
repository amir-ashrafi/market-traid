"""Incremental aggregation tests (offline).

Regression context: full-history `retention.py aggregate` on ~500k
rows ran 45+ minutes at ~93% CPU and starved the collector. Root
causes: per-chunk previous-row queries rescanning all history with a
correlated subquery, missing (symbol, recv_ts) / bar_start indexes,
and no watermark (every run rebuilt everything)."""
from __future__ import annotations

from data.models import MarketSnapshot
from data.retention import (MINUTE_MS, RetentionPolicy, build_aggregates,
                            read_watermarks)
from data.storage import Storage

T0 = 1_700_000_100_000  # minute- and 5-minute-aligned
POLICY = RetentionPolicy(aggregate_yield_s=0.0)


def snap(symbol, ts, last=100.0, vol=1000.0, turn=100_000.0):
    return MarketSnapshot(
        symbol=symbol, ts_ms=ts, last_price=last, marked_price=99.0,
        underlying_price=None, funding_rate=0.0001, next_fee_time_ms=None,
        fee_interval_s=14400, volume_24h=vol, turnover_24h=turn,
        open_24h=None, high_24h=None, low_24h=None, last_time_s=None,
        instrument_status=None, request_ts_ms=ts - 100, recv_ts_ms=ts,
        ts_quality="recv")


def fill(storage, start_minute, minutes, symbols=("X", "Y")):
    rows = []
    for m in range(start_minute, start_minute + minutes):
        for i in range(6):
            step = m * 6 + i
            for sym in symbols:
                rows.append(snap(sym, T0 + step * 10_000,
                                 last=100 + step,
                                 vol=1000 + step * 10,
                                 turn=100_000 + step * 1000))
    storage.save_market(rows)
    storage.conn.commit()


def bars(conn, table):
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")
            if r[1] != "built_ts"]
    return conn.execute(
        f"SELECT {', '.join(cols)} FROM {table} "
        "ORDER BY symbol, bar_start_ts").fetchall()


def test_incremental_equals_full_rebuild():
    inc, full = Storage(":memory:"), Storage(":memory:")
    for st in (inc, full):
        fill(st, 0, 20)
    # Incremental in two runs vs one full rebuild.
    r1 = build_aggregates(inc.conn, None, T0 + 12 * MINUTE_MS, POLICY)
    assert r1["mode"] == "incremental-bootstrap"
    r2 = build_aggregates(inc.conn, None, T0 + 20 * MINUTE_MS, POLICY)
    assert r2["mode"] == "incremental"
    # Second run only touched overlap (2x5m buckets) + new data.
    assert r2["start_ms"] == T0 + 2 * MINUTE_MS
    build_aggregates(full.conn, None, T0 + 20 * MINUTE_MS, POLICY,
                     full=True)
    for table in ("market_bars_1m", "market_bars_5m"):
        assert bars(inc.conn, table) == bars(full.conn, table)
    assert read_watermarks(inc.conn)["market_1m"] == T0 + 20 * MINUTE_MS
    inc.close(); full.close()


def test_noop_incremental_is_empty_range():
    st = Storage(":memory:")
    fill(st, 0, 10)
    build_aggregates(st.conn, None, T0 + 10 * MINUTE_MS, POLICY)
    # Watermark at end; overlap rebuild still runs but is idempotent,
    # and a run ending before the overlap window is a no-op.
    r = build_aggregates(st.conn, None, T0 + 10 * MINUTE_MS, POLICY)
    assert r["layers"]["market_1m"]["verified_buckets"] > 0
    assert st.conn.execute(
        "SELECT COUNT(*) FROM market_bars_1m").fetchone()[0] == 20
    st.close()


def test_killed_run_resumes_from_watermark():
    st = Storage(":memory:")
    fill(st, 0, 30)
    # Simulate a run killed after 10 minutes: watermark persisted.
    build_aggregates(st.conn, None, T0 + 10 * MINUTE_MS, POLICY)
    assert read_watermarks(st.conn)["market_5m"] == T0 + 10 * MINUTE_MS
    # Resume incrementally to 30m; result equals full rebuild.
    build_aggregates(st.conn, None, T0 + 30 * MINUTE_MS, POLICY)
    full = Storage(":memory:")
    fill(full, 0, 30)
    build_aggregates(full.conn, None, T0 + 30 * MINUTE_MS, POLICY,
                     full=True)
    assert bars(st.conn, "market_bars_1m") == bars(full.conn,
                                                   "market_bars_1m")
    assert bars(st.conn, "market_bars_5m") == bars(full.conn,
                                                   "market_bars_5m")
    st.close(); full.close()


def test_late_row_in_overlap_window_rebuilt():
    st = Storage(":memory:")
    fill(st, 0, 10)
    build_aggregates(st.conn, None, T0 + 10 * MINUTE_MS, POLICY)
    # Late row lands 1 minute behind the watermark (inside overlap).
    st.save_market([snap("X", T0 + 9 * MINUTE_MS + 5_000, last=999.0,
                         vol=5000.0, turn=500_000.0)])
    st.conn.commit()
    build_aggregates(st.conn, None, T0 + 10 * MINUTE_MS, POLICY)
    row = st.conn.execute(
        "SELECT last_high, sample_count FROM market_bars_1m "
        "WHERE symbol='X' AND bar_start_ts=?",
        (T0 + 9 * MINUTE_MS,)).fetchone()
    assert row == (999.0, 7)
    st.close()


def test_watermark_derived_from_verified_coverage():
    """Pre-watermark DB (partial live build): derive from coverage."""
    st = Storage(":memory:")
    fill(st, 0, 10)
    build_aggregates(st.conn, T0, T0 + 10 * MINUTE_MS, POLICY)
    st.conn.execute("DELETE FROM aggregation_watermarks")
    st.conn.commit()
    wm = read_watermarks(st.conn)
    assert wm["market_1m"] == T0 + 10 * MINUTE_MS
    r = build_aggregates(st.conn, None, T0 + 10 * MINUTE_MS, POLICY)
    assert r["mode"] == "incremental"
    st.close()
