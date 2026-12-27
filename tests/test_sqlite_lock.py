"""Concurrency regression tests: collector writer vs retention aggregate.

Production evidence: while the collector wrote bot.db every 10s,
`retention.py aggregate` died with "database is locked" in
_upsert_market_bars, collector restarts hit the same, and two
~12-13 minute data gaps followed. These tests simulate a concurrent
writer holding the WAL write lock and assert both sides retry /
interleave instead of dying. Fully offline, tmp files only.
"""
from __future__ import annotations

import sqlite3
import threading
import time

import pytest

from data.models import MarketSnapshot
from data.retention import MINUTE_MS, RetentionPolicy, build_aggregates
from data.sqlite_lock import is_lock_error, retry_locked
from data.storage import Storage

T0 = 1_700_000_100_000  # minute- and 5-minute-aligned


def snap(symbol, ts, last=100.0):
    return MarketSnapshot(
        symbol=symbol, ts_ms=ts, last_price=last, marked_price=99.0,
        underlying_price=None, funding_rate=0.0001, next_fee_time_ms=None,
        fee_interval_s=14400, volume_24h=1000.0, turnover_24h=100_000.0,
        open_24h=None, high_24h=None, low_24h=None, last_time_s=None,
        instrument_status=None, request_ts_ms=ts - 100, recv_ts_ms=ts,
        ts_quality="recv")


def _holder(path) -> sqlite3.Connection:
    """A second connection holding the WAL write lock."""
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA busy_timeout=100")
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO data_quality VALUES (?,?,?,?,?)",
                 (T0, "holder", "lock", 1, "test"))
    return conn


def test_retry_locked_backoff_and_budget():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise sqlite3.OperationalError("database is locked")
        return "ok"

    assert retry_locked(flaky, what="test", max_wait_s=5,
                        initial_delay_s=0.01) == "ok"
    assert calls["n"] == 3

    def always_locked():
        raise sqlite3.OperationalError("database table is locked")

    with pytest.raises(sqlite3.OperationalError):
        retry_locked(always_locked, what="test", max_wait_s=0.05,
                     initial_delay_s=0.01)

    def real_error():
        raise sqlite3.OperationalError("no such table: x")

    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        retry_locked(real_error, what="test", max_wait_s=5)
    assert is_lock_error(sqlite3.OperationalError("database is locked"))
    assert not is_lock_error(sqlite3.OperationalError("disk full"))


def test_aggregate_retries_while_collector_holds_lock(tmp_path):
    path = tmp_path / "bot.db"
    storage = Storage(path)
    storage.save_market([snap("X", T0 + i * 10_000) for i in range(66)])
    storage.close()

    holder = _holder(path)  # collector mid-write
    result: dict = {}
    errors: list = []

    def aggregate():
        conn = sqlite3.connect(str(path))
        conn.execute("PRAGMA busy_timeout=100")  # force retry path
        try:
            result.update(build_aggregates(
                conn, T0, T0 + 11 * MINUTE_MS, RetentionPolicy(),
                lock_max_wait_s=10))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            conn.close()

    thread = threading.Thread(target=aggregate)
    thread.start()
    time.sleep(0.4)  # aggregate is waiting on the lock, not dead
    assert thread.is_alive()
    holder.commit()  # collector cycle finishes
    holder.close()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert errors == []
    assert result["layers"]["market_1m"]["bars"] == 11
    assert result["layers"]["market_1m"]["verified_buckets"] == 11


def test_collector_insert_retries_while_aggregate_holds_lock(tmp_path):
    path = tmp_path / "bot.db"
    Storage(path).close()
    holder = _holder(path)  # aggregate mid-chunk

    outcome: dict = {}

    def insert():
        # Storage is created in the writer thread, as in the collector
        # process (sqlite connections are thread-owned by default).
        storage = Storage(path, lock_max_wait_s=10)
        storage.conn.execute("PRAGMA busy_timeout=100")
        try:
            outcome["result"] = storage.save_market([snap("X", T0)])
            outcome["rows"] = storage.conn.execute(
                "SELECT COUNT(*) FROM lbank_market").fetchone()[0]
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc
        finally:
            storage.close()

    thread = threading.Thread(target=insert)
    thread.start()
    time.sleep(0.4)
    assert thread.is_alive()  # retrying, not dead
    holder.commit()
    holder.close()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert outcome["result"] == (1, 0)
    assert outcome["rows"] == 1


def test_storage_init_retries_while_locked(tmp_path):
    """Collector restart colliding with aggregation must not die in
    schema setup."""
    path = tmp_path / "bot.db"
    Storage(path).close()
    holder = _holder(path)

    outcome: dict = {}

    def reopen():
        try:
            Storage(path, lock_max_wait_s=10).close()
            outcome["ok"] = True
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc

    thread = threading.Thread(target=reopen)
    thread.start()
    time.sleep(0.4)
    holder.commit()
    holder.close()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert outcome.get("ok") is True


def test_collector_writes_interleave_during_long_aggregate(tmp_path):
    """During a multi-chunk aggregate, collector-style inserts keep
    landing quickly (write lock held only for short upsert bursts)."""
    path = tmp_path / "bot.db"
    storage = Storage(path, lock_max_wait_s=10)
    storage.save_market([
        snap(f"S{j}", T0 + i * 10_000)
        for j in range(5) for i in range(360)])  # 60 minutes, 12 chunks
    storage.close()

    errors: list = []
    done = threading.Event()

    def aggregate():
        conn = sqlite3.connect(str(path))
        conn.execute("PRAGMA busy_timeout=5000")
        try:
            build_aggregates(conn, T0, T0 + 60 * MINUTE_MS,
                             RetentionPolicy(), lock_max_wait_s=10)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            conn.close()
            done.set()

    thread = threading.Thread(target=aggregate)
    thread.start()
    collector = Storage(path, lock_max_wait_s=10)
    latencies = []
    ts = T0 + 60 * MINUTE_MS
    while not done.is_set():
        started = time.monotonic()
        collector.save_market([snap("LIVE", ts)])
        latencies.append(time.monotonic() - started)
        ts += 10_000
        time.sleep(0.05)
    thread.join(timeout=15)
    assert not thread.is_alive()
    assert errors == []
    assert latencies, "collector never wrote during aggregate"
    # No insert may stall anywhere near the old failure mode
    # (busy_timeout 5s then death); chunks yield between writes.
    assert max(latencies) < 2.0
    assert collector.conn.execute(
        "SELECT COUNT(*) FROM market_bars_1m").fetchone()[0] == 300
    collector.close()
