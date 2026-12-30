"""Fast-restart tests — fully offline.

Restart gaps were dominated by startup work that scaled with stored
history: gap-tracker seeding scanned the whole (symbol, ts) index,
the orderbook is_valid migration UPDATE scanned the whole book table
on every startup, _latest_symbol_history scanned all history rows,
and run_forever waited for the initial instrument refresh before the
first market poll. These tests pin the bounded equivalents and the
exact same observable results.
"""
from __future__ import annotations

import asyncio
import sqlite3

import pytest

from config.settings import Settings
from data.models import SymbolInfo
from data.quality import IncrementalGapTracker
from data.storage import Storage
from tests.test_collector import build_collector


def _seeded(conn, table, valid_only=False):
    tracker = IncrementalGapTracker()
    tracker.seed(conn, table, valid_only=valid_only)
    return tracker


def test_gap_seed_matches_group_by_and_detects_restart_gap(tmp_path):
    storage = Storage(tmp_path / "seed.db")
    rows = []
    for batch in range(5):
        for sym in ("AAAUSDT", "BBBUSDT", "CCCUSDT"):
            ts = batch * 10_000
            rows.append((ts, sym, 1.0, 1.0, 1.0, 0.0, 0, 0, 0, 0, 0, 0,
                         0, 0, "2", ts, ts, "recv"))
    # CCCUSDT stops early: its last ts is older than the last batch.
    rows = [r for r in rows if not (r[1] == "CCCUSDT" and r[0] > 20_000)]
    with storage.transaction():
        storage.conn.executemany(
            "INSERT INTO lbank_market VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    expected = dict(storage.conn.execute(
        "SELECT symbol, MAX(ts) FROM lbank_market GROUP BY symbol"))
    tracker = _seeded(storage.conn, "lbank_market")
    assert tracker.tracked_symbols == 3
    for sym, max_ts in expected.items():
        # Seeded last-seen is exact: a row 10s later is no gap, a row
        # far later reports the gap measured from the seeded ts.
        assert tracker.observe("lbank_market", sym, max_ts + 10_000,
                               10.0, 3) is None
    gap = tracker.observe("lbank_market", "AAAUSDT", 50_000 + 600_000,
                          10.0, 3)
    assert gap is not None and gap.from_ts_ms == 50_000
    assert gap.gap_s == 600.0
    storage.close()


def test_gap_seed_valid_only_and_empty(tmp_path):
    storage = Storage(tmp_path / "seed2.db")
    tracker = _seeded(storage.conn, "lbank_orderbook", valid_only=True)
    assert tracker.tracked_symbols == 0  # empty table: no symbols, no error
    book = ("INSERT INTO lbank_orderbook (ts, symbol, depth, best_bid, "
            "best_ask, mid, imbalance, payload, is_valid, request_ts, "
            "recv_ts, ts_quality) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)")
    with storage.transaction():
        storage.conn.executemany(book, [
            (10_000, "AAAUSDT", 10, 100.0, 101.0, 100.5, 0.0, "{}", 1,
             10_000, 10_000, "recv"),
            # newer but invalid: must not become the seeded last-seen
            (99_000, "AAAUSDT", 10, None, None, None, None, "{}", 0,
             99_000, 99_000, "request_start"),
            # symbol with only invalid books: not seeded at all
            (50_000, "BBBUSDT", 10, None, None, None, None, "{}", 0,
             50_000, 50_000, "request_start"),
        ])
    tracker = _seeded(storage.conn, "lbank_orderbook", valid_only=True)
    assert tracker.tracked_symbols == 1
    gap = tracker.observe("lbank_orderbook", "AAAUSDT", 10_000 + 300_000,
                          45.0, 3)
    assert gap is not None and gap.from_ts_ms == 10_000
    storage.close()


def test_orderbook_migration_marks_invalid_once(tmp_path):
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(path))
    conn.executescript(
        "CREATE TABLE lbank_orderbook (ts INTEGER, symbol TEXT, "
        "depth INTEGER, best_bid REAL, best_ask REAL, mid REAL, "
        "imbalance REAL, payload TEXT);")
    conn.executemany(
        "INSERT INTO lbank_orderbook VALUES (?,?,?,?,?,?,?,?)", [
            (1, "AAAUSDT", 10, None, None, None, None, "{}"),   # legacy bad
            (2, "AAAUSDT", 10, 101.0, 100.0, None, None, "{}"),  # crossed
            (3, "AAAUSDT", 10, 100.0, 101.0, 100.5, 0.0, "{}"),  # valid
        ])
    conn.commit()
    conn.close()

    storage = Storage(path)
    assert storage.conn.execute(
        "SELECT ts, is_valid FROM lbank_orderbook ORDER BY ts"
    ).fetchall() == [(1, 0), (2, 0), (3, 1)]
    storage.close()

    # Second startup: the partial-index UPDATE matches zero rows and
    # rewrites nothing (no full-table scan, no row churn).
    storage = Storage(path)
    assert storage.conn.total_changes == 0
    assert storage.conn.execute(
        "SELECT COUNT(*) FROM lbank_orderbook WHERE is_valid=0"
    ).fetchone()[0] == 2
    storage.close()


def _sym(name: str, limit: float) -> SymbolInfo:
    return SymbolInfo(
        symbol=name, base=name.replace("USDT", ""), price_tick=0.01,
        volume_tick=0.001, min_order_volume=0.001, max_order_volume=100.0,
        min_order_cost=1.0, max_leverage=200.0,
        price_limit_upper=limit, price_limit_lower=limit,
        category="crypto", instrument_status="2")


def test_latest_symbol_history_ties_and_absent(tmp_path):
    storage = Storage(tmp_path / "hist.db")
    storage.save_symbols([_sym("AAAUSDT", 0.05), _sym("BBBUSDT", 0.05)],
                         ts=1_000)
    storage.save_symbols([_sym("AAAUSDT", 0.06)], ts=2_000)  # BBB absent
    # Same valid_from_ts tie for AAA: higher id must win.
    storage.save_symbols([_sym("AAAUSDT", 0.07)], ts=2_000)
    latest = storage._latest_symbol_history()
    assert latest["AAAUSDT"][9] == 0.07   # price_limit_upper, tie -> max id
    assert latest["AAAUSDT"][-1] == 1     # present
    assert latest["BBBUSDT"][-1] == 0     # absent preserved
    storage.close()


def test_wal_bounds_and_checkpoint(tmp_path):
    storage = Storage(tmp_path / "wal.db")
    assert storage.conn.execute(
        "PRAGMA wal_autocheckpoint").fetchone()[0] == 256
    assert storage.conn.execute(
        "PRAGMA journal_size_limit").fetchone()[0] == 16777216
    storage.checkpoint_passive()  # never raises
    storage.close()


def test_run_forever_polls_market_before_symbol_refresh(tmp_path):
    """A hanging/failing initial instrument refresh must not delay or
    kill market collection (the first poll needs no universe)."""
    s = Settings(min_request_interval_s=0.0, market_interval_s=0.05,
                 external_enable=False, symbol_refresh_interval_s=3600.0)
    collector = build_collector(tmp_path, settings=s)
    refresh_started = asyncio.Event()

    async def hanging_refresh():
        refresh_started.set()
        await asyncio.sleep(3600)  # never completes during the test

    collector.refresh_symbols = hanging_refresh  # type: ignore[method-assign]

    async def scenario():
        task = asyncio.create_task(collector.run_forever())
        try:
            await asyncio.wait_for(refresh_started.wait(), timeout=2)
            for _ in range(100):
                if collector.storage.row_counts()["lbank_market"] > 0:
                    break
                await asyncio.sleep(0.02)
            assert collector.storage.row_counts()["lbank_market"] > 0
            assert collector.symbols == []  # refresh still hanging
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            pending = [t for t in asyncio.all_tasks()
                       if t is not asyncio.current_task() and not t.done()]
            assert pending == []

    asyncio.run(scenario())
    collector.storage.close()


def test_run_forever_survives_initial_refresh_failure(tmp_path):
    s = Settings(min_request_interval_s=0.0, market_interval_s=0.05,
                 external_enable=False, symbol_refresh_interval_s=3600.0)
    collector = build_collector(tmp_path, settings=s)

    async def failing_refresh():
        raise RuntimeError("instrument endpoint down")

    collector.refresh_symbols = failing_refresh  # type: ignore[method-assign]

    async def scenario():
        task = asyncio.create_task(collector.run_forever())
        try:
            await asyncio.sleep(0.3)
            assert not task.done()  # collector kept running
            assert collector.storage.row_counts()["lbank_market"] > 0
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(scenario())
    collector.storage.close()
