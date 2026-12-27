"""Continuous-data retention + aggregation (S4.1).

Raw 10s market data for ~845 symbols is ~7.3M rows/day — too large to
keep raw for 6 months. This module preserves CONTINUITY without gaps by
tiering:

- raw recv-stamped market/book rows: kept ``raw_keep_days`` (default 30),
  except protected event windows (kept raw indefinitely);
- 1-minute and 5-minute market bars, 1-minute order-book aggregates and
  1-minute external-OI aggregates: kept indefinitely;
- pruning is explicit and verified: a raw bucket is deleted only after
  its aggregates exist AND their sample counts match the raw source
  counts exactly. Dry-run is the default everywhere; nothing is ever
  deleted silently.

Aggregates are for analysis / ML features. They are NOT ticks: the S4
backtest still replays raw recv-stamped rows and warns when a requested
range only has aggregates (see strategy/backtest.py).

All aggregation uses recv_ts only (ts_quality='recv'); legacy
request-start rows are never aggregated and block pruning of their
bucket (they stay raw until manually reviewed).
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

from data.sqlite_lock import (DEFAULT_LOCK_MAX_WAIT_S, begin_immediate,
                              commit_with_retry, retry_locked,
                              rollback_quietly)


MINUTE_MS = 60_000
DAY_MS = 86_400_000

MARKET_BAR_COLUMNS = (
    "symbol, bar_start_ts, bar_end_ts, last_open, last_high, last_low, "
    "last_close, mark_open, mark_high, mark_low, mark_close, "
    "volume_delta, turnover_delta, volume_24h_last, turnover_24h_last, "
    "funding_last, funding_mean, sample_count, expected_sample_count, "
    "gap_flag, max_gap_ms, reset_count, first_recv_ts, last_recv_ts, "
    "built_ts")

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS market_bars_1m (
    symbol TEXT NOT NULL, bar_start_ts INTEGER NOT NULL,
    bar_end_ts INTEGER NOT NULL,
    last_open REAL, last_high REAL, last_low REAL, last_close REAL,
    mark_open REAL, mark_high REAL, mark_low REAL, mark_close REAL,
    volume_delta REAL, turnover_delta REAL,
    volume_24h_last REAL, turnover_24h_last REAL,
    funding_last REAL, funding_mean REAL,
    sample_count INTEGER NOT NULL, expected_sample_count INTEGER,
    gap_flag INTEGER NOT NULL DEFAULT 0, max_gap_ms INTEGER,
    reset_count INTEGER NOT NULL DEFAULT 0,
    first_recv_ts INTEGER, last_recv_ts INTEGER, built_ts INTEGER,
    PRIMARY KEY (symbol, bar_start_ts)
);
CREATE TABLE IF NOT EXISTS market_bars_5m (
    symbol TEXT NOT NULL, bar_start_ts INTEGER NOT NULL,
    bar_end_ts INTEGER NOT NULL,
    last_open REAL, last_high REAL, last_low REAL, last_close REAL,
    mark_open REAL, mark_high REAL, mark_low REAL, mark_close REAL,
    volume_delta REAL, turnover_delta REAL,
    volume_24h_last REAL, turnover_24h_last REAL,
    funding_last REAL, funding_mean REAL,
    sample_count INTEGER NOT NULL, expected_sample_count INTEGER,
    gap_flag INTEGER NOT NULL DEFAULT 0, max_gap_ms INTEGER,
    reset_count INTEGER NOT NULL DEFAULT 0,
    first_recv_ts INTEGER, last_recv_ts INTEGER, built_ts INTEGER,
    PRIMARY KEY (symbol, bar_start_ts)
);
CREATE TABLE IF NOT EXISTS book_agg_1m (
    symbol TEXT NOT NULL, bar_start_ts INTEGER NOT NULL,
    bar_end_ts INTEGER NOT NULL,
    spread_mean REAL, spread_min REAL, spread_max REAL, spread_last REAL,
    spread_bps_mean REAL, spread_bps_last REAL,
    bid_depth_mean REAL, bid_depth_last REAL,
    ask_depth_mean REAL, ask_depth_last REAL,
    total_depth_mean REAL, total_depth_last REAL,
    imbalance_mean REAL, imbalance_min REAL, imbalance_max REAL,
    imbalance_last REAL,
    sample_count INTEGER NOT NULL, stale_count INTEGER NOT NULL DEFAULT 0,
    stale_fraction REAL, gap_flag INTEGER NOT NULL DEFAULT 0,
    max_gap_ms INTEGER, first_recv_ts INTEGER, last_recv_ts INTEGER,
    built_ts INTEGER,
    PRIMARY KEY (symbol, bar_start_ts)
);
CREATE TABLE IF NOT EXISTS ext_oi_agg_1m (
    exchange TEXT NOT NULL, symbol_ext TEXT NOT NULL, symbol_lbank TEXT,
    bar_start_ts INTEGER NOT NULL, bar_end_ts INTEGER NOT NULL,
    oi_mean REAL, oi_min REAL, oi_max REAL, oi_last REAL,
    oi_value_mean REAL, oi_value_last REAL,
    sample_count INTEGER NOT NULL,
    fresh_count INTEGER NOT NULL DEFAULT 0,
    stale_count INTEGER NOT NULL DEFAULT 0,
    first_recv_ts INTEGER, last_recv_ts INTEGER,
    label TEXT, built_ts INTEGER,
    PRIMARY KEY (exchange, symbol_ext, bar_start_ts)
);
CREATE TABLE IF NOT EXISTS protected_event_windows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL, event_ts INTEGER NOT NULL,
    start_ts INTEGER NOT NULL, end_ts INTEGER NOT NULL,
    source TEXT NOT NULL, source_id TEXT NOT NULL, reason TEXT,
    created_ts INTEGER NOT NULL,
    UNIQUE (source, source_id, symbol, start_ts, end_ts)
);
CREATE INDEX IF NOT EXISTS idx_protected_symbol_range
    ON protected_event_windows(symbol, start_ts, end_ts);
CREATE TABLE IF NOT EXISTS aggregation_coverage (
    layer TEXT NOT NULL, bucket_start_ts INTEGER NOT NULL,
    bucket_end_ts INTEGER NOT NULL,
    source_rows INTEGER NOT NULL, aggregate_rows INTEGER NOT NULL,
    aggregate_samples INTEGER NOT NULL, ineligible_rows INTEGER NOT NULL,
    symbols INTEGER NOT NULL, verified INTEGER NOT NULL,
    built_ts INTEGER NOT NULL, detail TEXT,
    PRIMARY KEY (layer, bucket_start_ts)
);
CREATE TABLE IF NOT EXISTS retention_runs (
    run_id TEXT PRIMARY KEY, created_ts INTEGER NOT NULL, mode TEXT NOT NULL,
    cutoff_ts INTEGER, config_json TEXT, result_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_lbank_market_recv_symbol
    ON lbank_market(recv_ts, symbol);
CREATE INDEX IF NOT EXISTS idx_lbank_orderbook_recv_symbol
    ON lbank_orderbook(recv_ts, symbol);
CREATE INDEX IF NOT EXISTS idx_ext_oi_recv_symbol
    ON ext_oi(recv_ts, exchange, symbol_ext);
-- (symbol, recv_ts) seeks: previous-row lookups per symbol and the
-- ORDER BY symbol, recv_ts aggregation scans. Without these, the
-- per-chunk previous-row query rescanned all history with a
-- correlated subquery (the 45-minute full-history aggregate).
CREATE INDEX IF NOT EXISTS idx_lbank_market_symbol_recv
    ON lbank_market(symbol, recv_ts);
CREATE INDEX IF NOT EXISTS idx_lbank_orderbook_symbol_recv
    ON lbank_orderbook(symbol, recv_ts);
-- bar_start_ts range scans (preserve-complete + coverage) cannot use
-- the (symbol, bar_start_ts) primary keys.
CREATE INDEX IF NOT EXISTS idx_market_bars_1m_start
    ON market_bars_1m(bar_start_ts);
CREATE INDEX IF NOT EXISTS idx_market_bars_5m_start
    ON market_bars_5m(bar_start_ts);
CREATE INDEX IF NOT EXISTS idx_book_agg_1m_start
    ON book_agg_1m(bar_start_ts);
CREATE INDEX IF NOT EXISTS idx_ext_oi_agg_1m_start
    ON ext_oi_agg_1m(bar_start_ts);
-- Incremental aggregation watermark per layer: buckets ending at or
-- before watermark_ts are complete. Advanced transactionally with
-- each chunk's coverage write, so a killed run resumes safely.
CREATE TABLE IF NOT EXISTS aggregation_watermarks (
    layer TEXT PRIMARY KEY, watermark_ts INTEGER NOT NULL,
    updated_ts INTEGER NOT NULL
);
"""

AGGREGATE_TABLES = ("market_bars_1m", "market_bars_5m", "book_agg_1m",
                    "ext_oi_agg_1m")


@dataclass(frozen=True)
class RetentionPolicy:
    """Explicit, configurable retention. Defaults keep 30 days raw and
    protect 30 min before / 60 min after each shadow-signal event."""
    raw_keep_days: float = 30.0
    event_pre_minutes: float = 30.0
    event_post_minutes: float = 60.0
    market_interval_s: float = 10.0
    gap_threshold_s: float = 30.0
    book_stale_after_s: float = 90.0
    # CPU-friendliness on the shared 1.5-CPU box: sleep this long
    # between 5-minute chunks so aggregation never starves the
    # collector (steady-state incremental runs are a few chunks).
    aggregate_yield_s: float = 0.2
    # Incremental runs rebuild this many buckets behind the watermark
    # to absorb late/out-of-order raw rows.
    aggregate_overlap_buckets: int = 2

    def __post_init__(self) -> None:
        if self.raw_keep_days <= 0:
            raise ValueError("raw_keep_days must be > 0")
        if self.event_pre_minutes < 0 or self.event_post_minutes < 0:
            raise ValueError("event window minutes must be >= 0")
        if self.market_interval_s <= 0 or self.gap_threshold_s <= 0:
            raise ValueError("interval/gap threshold must be > 0")
        if self.book_stale_after_s <= 0:
            raise ValueError("book_stale_after_s must be > 0")
        if self.aggregate_yield_s < 0:
            raise ValueError("aggregate_yield_s must be >= 0")
        if self.aggregate_overlap_buckets < 0:
            raise ValueError("aggregate_overlap_buckets must be >= 0")


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table,)).fetchone() is not None


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    if not _table_exists(conn, table):
        return set()
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def ensure_schema(conn: sqlite3.Connection,
                  lock_max_wait_s: float = DEFAULT_LOCK_MAX_WAIT_S) -> None:
    """Create S4.1 tables/indexes if missing. Never call on a read-only
    connection (report/dashboard paths must not migrate). Retries on
    lock contention: on a live DB the collector may hold the write
    lock when aggregation starts."""
    def _create() -> None:
        try:
            conn.executescript(SCHEMA)
        except BaseException:
            rollback_quietly(conn)
            raise
    retry_locked(_create, what="retention schema",
                 max_wait_s=lock_max_wait_s)


def _floor(ts: int, width: int) -> int:
    return (int(ts) // width) * width


# ------------------------------------------------------------ aggregation --

@dataclass
class _MarketBar:
    symbol: str
    start: int
    width: int
    last_open: Optional[float] = None
    last_high: Optional[float] = None
    last_low: Optional[float] = None
    last_close: Optional[float] = None
    mark_open: Optional[float] = None
    mark_high: Optional[float] = None
    mark_low: Optional[float] = None
    mark_close: Optional[float] = None
    volume_delta: float = 0.0
    turnover_delta: float = 0.0
    volume_24h_last: Optional[float] = None
    turnover_24h_last: Optional[float] = None
    funding_sum: float = 0.0
    funding_n: int = 0
    funding_last: Optional[float] = None
    sample_count: int = 0
    max_gap_ms: int = 0
    reset_count: int = 0
    first_recv_ts: Optional[int] = None
    last_recv_ts: Optional[int] = None

    def add(self, ts: int, last, mark, vol24, turn24, funding,
            prev: Optional[tuple]) -> None:
        if self.first_recv_ts is None:
            self.first_recv_ts = ts
            self.last_open = last
            self.mark_open = mark
        elif self.last_recv_ts is not None:
            self.max_gap_ms = max(self.max_gap_ms, ts - self.last_recv_ts)
        self.last_recv_ts = ts
        self.sample_count += 1
        if last is not None:
            self.last_close = last
            self.last_high = last if self.last_high is None else max(
                self.last_high, last)
            self.last_low = last if self.last_low is None else min(
                self.last_low, last)
            if self.last_open is None:
                self.last_open = last
        if mark is not None:
            self.mark_close = mark
            self.mark_high = mark if self.mark_high is None else max(
                self.mark_high, mark)
            self.mark_low = mark if self.mark_low is None else min(
                self.mark_low, mark)
            if self.mark_open is None:
                self.mark_open = mark
        # 24h-window deltas: sum positive increments only. A decrease is
        # old trades leaving the rolling window (or a reset) — the true
        # traded amount in that interval is unknowable from 24h fields,
        # so it contributes 0 (conservative lower bound) and is counted.
        if prev is not None:
            _pts, pvol, pturn = prev
            if vol24 is not None and pvol is not None:
                if vol24 >= pvol:
                    self.volume_delta += vol24 - pvol
                else:
                    self.reset_count += 1
            if turn24 is not None and pturn is not None:
                if turn24 >= pturn:
                    self.turnover_delta += turn24 - pturn
        self.volume_24h_last = vol24
        self.turnover_24h_last = turn24
        if funding is not None:
            self.funding_sum += funding
            self.funding_n += 1
            self.funding_last = funding

    def row(self, policy: RetentionPolicy, built_ts: int) -> tuple:
        expected = max(1, round(self.width / 1000 / policy.market_interval_s))
        gap = int(
            self.max_gap_ms > policy.gap_threshold_s * 1000
            or self.sample_count < expected * 0.5
            or (self.first_recv_ts is not None
                and self.first_recv_ts - self.start
                > policy.gap_threshold_s * 1000)
            or (self.last_recv_ts is not None
                and self.start + self.width - self.last_recv_ts
                > policy.gap_threshold_s * 1000 + policy.market_interval_s * 1000))
        return (
            self.symbol, self.start, self.start + self.width,
            self.last_open, self.last_high, self.last_low, self.last_close,
            self.mark_open, self.mark_high, self.mark_low, self.mark_close,
            self.volume_delta, self.turnover_delta,
            self.volume_24h_last, self.turnover_24h_last,
            self.funding_last,
            (self.funding_sum / self.funding_n) if self.funding_n else None,
            self.sample_count, expected, gap, self.max_gap_ms,
            self.reset_count, self.first_recv_ts, self.last_recv_ts,
            built_ts)


def _prev_market_rows(conn: sqlite3.Connection, start_ms: int,
                      symbols: Optional[Iterable[str]] = None) -> dict:
    """Last recv row per symbol before start_ms (for volume deltas).

    One indexed seek per symbol on (symbol, recv_ts). The previous
    correlated-subquery version rescanned all history for every
    5-minute chunk — quadratic in history length and the root cause
    of the 45-minute aggregate that starved the collector."""
    out: dict[str, tuple] = {}
    if not _table_exists(conn, "lbank_market"):
        return out
    if symbols is None:
        symbols = [r[0] for r in conn.execute(
            "SELECT DISTINCT symbol FROM lbank_market "
            "WHERE ts_quality='recv' AND recv_ts IS NOT NULL "
            "AND recv_ts<?", (start_ms,))]
    for symbol in symbols:
        row = conn.execute(
            "SELECT recv_ts, volume_24h, turnover_24h FROM lbank_market "
            "WHERE symbol=? AND ts_quality='recv' AND recv_ts IS NOT NULL "
            "AND recv_ts<? ORDER BY recv_ts DESC, rowid DESC LIMIT 1",
            (symbol, start_ms)).fetchone()
        if row is not None:
            out[symbol] = (int(row[0]), row[1], row[2])
    return out


def _build_market_bars(conn: sqlite3.Connection, width: int, table: str,
                       start_ms: int, end_ms: int,
                       policy: RetentionPolicy,
                       built_ts: int,
                       prev_state: Optional[dict] = None
                       ) -> tuple[dict, list[tuple], dict]:
    """Stream recv rows ordered by (symbol, recv_ts) and return
    (stats, bar rows). READ-ONLY: rows are written by the caller in a
    separate short write transaction, so the scan never holds the WAL
    write lock against the live collector."""
    if not _table_exists(conn, "lbank_market") or \
            "recv_ts" not in _columns(conn, "lbank_market"):
        return {"bars": 0, "source_rows": 0}, [], prev_state or {}
    # prev_state is carried across chunks by the caller so history is
    # never rescanned; only the first chunk pays the indexed seeks.
    prev = prev_state if prev_state is not None else _prev_market_rows(
        conn, start_ms)
    open_bars: dict[str, _MarketBar] = {}
    pending: list[tuple] = []
    bars = source = 0

    def flush(bar: _MarketBar) -> None:
        nonlocal bars
        pending.append(bar.row(policy, built_ts))
        bars += 1

    cur = conn.execute(
        "SELECT symbol, recv_ts, last_price, marked_price, volume_24h, "
        "turnover_24h, funding_rate FROM lbank_market "
        "WHERE ts_quality='recv' AND recv_ts IS NOT NULL "
        "AND recv_ts>=? AND recv_ts<? ORDER BY symbol, recv_ts, rowid",
        (start_ms, end_ms))
    for symbol, ts, last, mark, vol, turn, funding in cur:
        ts = int(ts)
        source += 1
        bucket = _floor(ts, width)
        bar = open_bars.get(symbol)
        if bar is None or bar.start != bucket:
            if bar is not None:
                flush(bar)
            bar = _MarketBar(symbol=symbol, start=bucket, width=width)
            open_bars[symbol] = bar
        bar.add(ts, last, mark, vol, turn, funding, prev.get(symbol))
        prev[symbol] = (ts, vol, turn)
    for bar in open_bars.values():
        flush(bar)
    return {"bars": bars, "source_rows": source}, pending, prev


def _preserve_complete(conn: sqlite3.Connection, table: str,
                       rows: Sequence[tuple], key_idx: Sequence[int],
                       sample_idx: int) -> list[tuple]:
    """Drop rebuild rows that would shrink an existing bar.

    After pruning, re-running aggregation over the range sees only
    protected raw rows; replacing the complete bar with that partial
    subset would destroy continuity. Existing bars with more samples
    always win."""
    if not rows or not _table_exists(conn, table):
        return list(rows)
    key_cols = {0: "symbol", 1: "bar_start_ts"}
    if table == "ext_oi_agg_1m":
        key_cols = {0: "exchange", 1: "symbol_ext", 3: "bar_start_ts"}
    cols = ", ".join(key_cols[i] for i in key_idx)
    existing = {}
    starts = [r[key_idx[-1]] for r in rows]
    for row in conn.execute(
            f"SELECT {cols}, sample_count FROM {table} "
            "WHERE bar_start_ts>=? AND bar_start_ts<=?",
            (min(starts), max(starts))):
        existing[tuple(row[:-1])] = int(row[-1])
    return [r for r in rows
            if existing.get(tuple(r[i] for i in key_idx), 0)
            <= int(r[sample_idx])]


def _upsert_market_bars(conn: sqlite3.Connection, table: str,
                        rows: Sequence[tuple]) -> None:
    rows = _preserve_complete(conn, table, rows, (0, 1), 17)
    if not rows:
        return
    placeholders = ",".join("?" * len(MARKET_BAR_COLUMNS.split(",")))
    conn.executemany(
        f"INSERT OR REPLACE INTO {table} ({MARKET_BAR_COLUMNS}) "
        f"VALUES ({placeholders})", rows)


@dataclass
class _BookAgg:
    symbol: str
    start: int
    spreads: list = field(default_factory=list)
    spread_bps: list = field(default_factory=list)
    bid_depths: list = field(default_factory=list)
    ask_depths: list = field(default_factory=list)
    imbalances: list = field(default_factory=list)
    sample_count: int = 0
    stale_count: int = 0
    max_gap_ms: int = 0
    first_recv_ts: Optional[int] = None
    last_recv_ts: Optional[int] = None
    last: dict = field(default_factory=dict)


def _book_depths(payload: Optional[str]) -> tuple[float, float]:
    try:
        data = json.loads(payload or "{}")
    except (TypeError, ValueError):
        return 0.0, 0.0

    def total(side: object) -> float:
        out = 0.0
        for lv in side if isinstance(side, list) else []:
            if isinstance(lv, (list, tuple)) and len(lv) >= 2:
                try:
                    vol = float(lv[1])
                except (TypeError, ValueError):
                    continue
                if vol > 0:
                    out += vol
        return out

    return total(data.get("bids")), total(data.get("asks"))


def _build_book_agg(conn: sqlite3.Connection, start_ms: int, end_ms: int,
                    policy: RetentionPolicy,
                    built_ts: int,
                    prev_state: Optional[dict] = None
                    ) -> tuple[dict, list[tuple], dict]:
    """Read-only like _build_market_bars: returns (stats, agg rows,
    carried prev-ts state)."""
    if not _table_exists(conn, "lbank_orderbook") or \
            "recv_ts" not in _columns(conn, "lbank_orderbook"):
        return {"bars": 0, "source_rows": 0}, [], prev_state or {}
    if prev_state is not None:
        prev_ts = prev_state
    else:
        # Indexed per-symbol seeks (the GROUP BY MAX version scanned
        # all book history on every chunk).
        prev_ts = {}
        for (symbol,) in conn.execute(
                "SELECT DISTINCT symbol FROM lbank_orderbook "
                "WHERE is_valid=1 AND ts_quality='recv' "
                "AND recv_ts IS NOT NULL AND recv_ts<?", (start_ms,)):
            row = conn.execute(
                "SELECT MAX(recv_ts) FROM lbank_orderbook WHERE symbol=? "
                "AND is_valid=1 AND ts_quality='recv' "
                "AND recv_ts IS NOT NULL AND recv_ts<?",
                (symbol, start_ms)).fetchone()
            if row and row[0] is not None:
                prev_ts[symbol] = int(row[0])
    open_aggs: dict[str, _BookAgg] = {}
    pending: list[tuple] = []
    bars = source = 0

    def flush(agg: _BookAgg) -> None:
        nonlocal bars
        def mean(xs):
            return sum(xs) / len(xs) if xs else None
        gap = int(agg.max_gap_ms > policy.book_stale_after_s * 1000)
        pending.append((
            agg.symbol, agg.start, agg.start + MINUTE_MS,
            mean(agg.spreads),
            min(agg.spreads) if agg.spreads else None,
            max(agg.spreads) if agg.spreads else None,
            agg.last.get("spread"), mean(agg.spread_bps),
            agg.last.get("spread_bps"),
            mean(agg.bid_depths), agg.last.get("bid_depth"),
            mean(agg.ask_depths), agg.last.get("ask_depth"),
            mean([b + a for b, a in zip(agg.bid_depths, agg.ask_depths)]),
            agg.last.get("total_depth"),
            mean(agg.imbalances),
            min(agg.imbalances) if agg.imbalances else None,
            max(agg.imbalances) if agg.imbalances else None,
            agg.last.get("imbalance"),
            agg.sample_count, agg.stale_count,
            (agg.stale_count / agg.sample_count) if agg.sample_count else None,
            gap, agg.max_gap_ms, agg.first_recv_ts, agg.last_recv_ts,
            built_ts))
        bars += 1

    cur = conn.execute(
        "SELECT symbol, recv_ts, best_bid, best_ask, mid, imbalance, "
        "payload FROM lbank_orderbook WHERE is_valid=1 "
        "AND ts_quality='recv' AND recv_ts IS NOT NULL "
        "AND recv_ts>=? AND recv_ts<? ORDER BY symbol, recv_ts, rowid",
        (start_ms, end_ms))
    for symbol, ts, bid, ask, mid, imbalance, payload in cur:
        ts = int(ts)
        source += 1
        bucket = _floor(ts, MINUTE_MS)
        agg = open_aggs.get(symbol)
        if agg is None or agg.start != bucket:
            if agg is not None:
                flush(agg)
            agg = _BookAgg(symbol=symbol, start=bucket)
            open_aggs[symbol] = agg
        if agg.first_recv_ts is None:
            agg.first_recv_ts = ts
        agg.last_recv_ts = ts
        agg.sample_count += 1
        prev = prev_ts.get(symbol)
        if prev is None or ts - prev > policy.book_stale_after_s * 1000:
            agg.stale_count += 1
        if prev is not None:
            agg.max_gap_ms = max(agg.max_gap_ms, ts - prev)
        prev_ts[symbol] = ts
        spread = (ask - bid) if (bid is not None and ask is not None) else None
        spread_bps = (spread / mid * 10_000.0
                      if spread is not None and mid else None)
        bid_depth, ask_depth = _book_depths(payload)
        if spread is not None:
            agg.spreads.append(spread)
        if spread_bps is not None:
            agg.spread_bps.append(spread_bps)
        agg.bid_depths.append(bid_depth)
        agg.ask_depths.append(ask_depth)
        if imbalance is not None:
            agg.imbalances.append(imbalance)
        agg.last = {"spread": spread, "spread_bps": spread_bps,
                    "bid_depth": bid_depth, "ask_depth": ask_depth,
                    "total_depth": bid_depth + ask_depth,
                    "imbalance": imbalance}
    for agg in open_aggs.values():
        flush(agg)
    return {"bars": bars, "source_rows": source}, pending, prev_ts


def _upsert_book_agg(conn: sqlite3.Connection,
                     rows: Sequence[tuple]) -> None:
    rows = _preserve_complete(conn, "book_agg_1m", rows, (0, 1), 19)
    if not rows:
        return
    conn.executemany(
        "INSERT OR REPLACE INTO book_agg_1m VALUES "
        "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)


def _build_ext_oi_agg(conn: sqlite3.Connection, start_ms: int, end_ms: int,
                      built_ts: int) -> tuple[dict, list[tuple]]:
    """Read-only like _build_market_bars: returns (stats, agg rows)."""
    if not _table_exists(conn, "ext_oi") or \
            "recv_ts" not in _columns(conn, "ext_oi"):
        return {"bars": 0, "source_rows": 0}, []
    rows = conn.execute(
        "SELECT exchange, symbol_ext, MAX(symbol_lbank), "
        "(recv_ts/60000)*60000 AS bucket, "
        "AVG(CASE WHEN quality='fresh' THEN oi END), "
        "MIN(CASE WHEN quality='fresh' THEN oi END), "
        "MAX(CASE WHEN quality='fresh' THEN oi END), "
        "AVG(CASE WHEN quality='fresh' THEN oi_value END), "
        "COUNT(*), SUM(quality='fresh'), SUM(quality!='fresh'), "
        "MIN(recv_ts), MAX(recv_ts), MAX(label) "
        "FROM ext_oi WHERE recv_ts IS NOT NULL AND recv_ts>=? AND recv_ts<? "
        "GROUP BY exchange, symbol_ext, bucket", (start_ms, end_ms)).fetchall()
    # oi_last / oi_value_last from the last fresh row in each bucket.
    lasts: dict[tuple, tuple] = {}
    for exchange, symbol_ext, bucket, oi, oi_value in conn.execute(
            "SELECT exchange, symbol_ext, (recv_ts/60000)*60000, oi, "
            "oi_value FROM ext_oi WHERE quality='fresh' "
            "AND recv_ts IS NOT NULL AND recv_ts>=? AND recv_ts<? "
            "ORDER BY exchange, symbol_ext, recv_ts, rowid",
            (start_ms, end_ms)):
        lasts[(exchange, symbol_ext, int(bucket))] = (oi, oi_value)
    out = []
    source = 0
    for (exchange, symbol_ext, symbol_lbank, bucket, oi_mean, oi_min,
         oi_max, oi_value_mean, n, fresh, stale, first_ts, last_ts,
         label) in rows:
        source += int(n)
        oi_last, oi_value_last = lasts.get(
            (exchange, symbol_ext, int(bucket)), (None, None))
        out.append((exchange, symbol_ext, symbol_lbank, int(bucket),
                    int(bucket) + MINUTE_MS, oi_mean, oi_min, oi_max,
                    oi_last, oi_value_mean, oi_value_last, int(n),
                    int(fresh or 0), int(stale or 0), first_ts, last_ts,
                    label, built_ts))
    return {"bars": len(out), "source_rows": source}, out


def _upsert_ext_oi_agg(conn: sqlite3.Connection,
                       rows: Sequence[tuple]) -> None:
    rows = _preserve_complete(conn, "ext_oi_agg_1m", rows, (0, 1, 3), 11)
    if not rows:
        return
    conn.executemany(
        "INSERT OR REPLACE INTO ext_oi_agg_1m VALUES "
        "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)


def _coverage_records(conn: sqlite3.Connection, layer: str, width: int,
                      start_ms: int, end_ms: int,
                      built_ts: int) -> tuple[dict, list[tuple]]:
    """Verify per-bucket aggregate sample counts against raw sources
    (read-only; returns stats + records for the caller's short write
    transaction).

    A bucket is verified only when aggregate samples == eligible raw
    rows AND there are no ineligible (legacy/invalid) raw rows in it.
    Only verified buckets may be pruned."""
    specs = {
        "market_1m": ("lbank_market", "market_bars_1m",
                      "ts_quality='recv' AND recv_ts IS NOT NULL"),
        "market_5m": ("lbank_market", "market_bars_5m",
                      "ts_quality='recv' AND recv_ts IS NOT NULL"),
        "book_1m": ("lbank_orderbook", "book_agg_1m",
                    "is_valid=1 AND ts_quality='recv' "
                    "AND recv_ts IS NOT NULL"),
        "ext_oi_1m": ("ext_oi", "ext_oi_agg_1m", "recv_ts IS NOT NULL"),
    }
    raw_table, agg_table, eligible = specs[layer]
    if not _table_exists(conn, raw_table):
        return {"buckets": 0, "verified_buckets": 0}, []
    ts_col = "recv_ts" if "recv_ts" in _columns(conn, raw_table) else "ts"
    raw: dict[int, list[int]] = {}
    for bucket, n, ineligible, symbols in conn.execute(
            f"SELECT (COALESCE({ts_col}, ts)/{width})*{width} AS bucket, "
            f"SUM(CASE WHEN {eligible} THEN 1 ELSE 0 END), "
            f"SUM(CASE WHEN {eligible} THEN 0 ELSE 1 END), "
            f"COUNT(DISTINCT symbol) FROM {raw_table} "
            f"WHERE COALESCE({ts_col}, ts)>=? "
            f"AND COALESCE({ts_col}, ts)<? GROUP BY bucket",
            (start_ms, end_ms)) if raw_table != "ext_oi" else conn.execute(
            f"SELECT (recv_ts/{width})*{width} AS bucket, COUNT(*), 0, "
            f"COUNT(DISTINCT symbol_ext) FROM ext_oi "
            "WHERE recv_ts>=? AND recv_ts<? GROUP BY bucket",
            (start_ms, end_ms)):
        raw[int(bucket)] = [int(n or 0), int(ineligible or 0),
                            int(symbols or 0)]
    agg: dict[int, tuple[int, int]] = {}
    if _table_exists(conn, agg_table):
        for bucket, rows_n, samples in conn.execute(
                f"SELECT bar_start_ts, COUNT(*), "
                f"COALESCE(SUM(sample_count),0) FROM {agg_table} "
                "WHERE bar_start_ts>=? AND bar_start_ts<? "
                "GROUP BY bar_start_ts", (start_ms, end_ms)):
            agg[int(bucket)] = (int(rows_n), int(samples))
    verified = 0
    records = []
    for bucket in sorted(set(raw) | set(agg)):
        source_rows, ineligible, symbols = raw.get(bucket, [0, 0, 0])
        agg_rows, agg_samples = agg.get(bucket, (0, 0))
        # market_5m may verify with legacy rows present in the 5m span:
        # the bar covers every eligible recv row, legacy rows are kept
        # raw, and their own 1m bucket stays unverified/unprunable.
        ok = int(source_rows == agg_samples and source_rows > 0
                 and (ineligible == 0 or layer == "market_5m"))
        verified += ok
        records.append((
            layer, bucket, bucket + width, source_rows, agg_rows,
            agg_samples, ineligible, symbols, ok, built_ts,
            "" if ok else
            f"source={source_rows} agg_samples={agg_samples} "
            f"ineligible={ineligible}"))
    return ({"buckets": len(records), "verified_buckets": verified},
            records)


def _write_coverage_records(conn: sqlite3.Connection,
                            records: Sequence[tuple]) -> None:
    if records:
        conn.executemany(
            "INSERT OR REPLACE INTO aggregation_coverage VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?)", records)



LAYER_WIDTHS = {"market_1m": MINUTE_MS, "market_5m": 5 * MINUTE_MS,
                "book_1m": MINUTE_MS, "ext_oi_1m": MINUTE_MS}


def read_watermarks(conn: sqlite3.Connection) -> dict[str, int]:
    """Per-layer aggregation watermark (buckets ending at/before it
    are complete). Falls back to deriving from verified coverage for
    DBs aggregated before watermarks existed (e.g. the partially
    built live DB): the highest verified bucket end per layer. The
    overlap rebuild window makes that derivation safe."""
    out: dict[str, int] = {}
    if _table_exists(conn, "aggregation_watermarks"):
        for layer, ts in conn.execute(
                "SELECT layer, watermark_ts FROM aggregation_watermarks"):
            if layer in LAYER_WIDTHS and ts is not None:
                out[layer] = int(ts)
    if len(out) < len(LAYER_WIDTHS) and \
            _table_exists(conn, "aggregation_coverage"):
        for layer, ts in conn.execute(
                "SELECT layer, MAX(bucket_end_ts) "
                "FROM aggregation_coverage WHERE verified=1 "
                "GROUP BY layer"):
            if layer in LAYER_WIDTHS and ts is not None:
                out[layer] = max(out.get(layer, 0), int(ts))
    if out and len(out) < len(LAYER_WIDTHS):
        # Layers with no raw data yet (e.g. ext OI disabled) have no
        # verified coverage; they must not force a full bootstrap.
        # Their watermark starts at the furthest derived point —
        # overlap rebuild covers anything that appears behind it.
        furthest = max(out.values())
        for layer in LAYER_WIDTHS:
            out.setdefault(layer, furthest)
    return out


def _write_watermarks(conn: sqlite3.Connection, watermark_ts: int,
                      built_ts: int) -> None:
    """Advance every layer's watermark (never backwards). Caller owns
    the transaction."""
    conn.executemany(
        "INSERT INTO aggregation_watermarks VALUES (?,?,?) "
        "ON CONFLICT(layer) DO UPDATE SET "
        "watermark_ts=MAX(watermark_ts, excluded.watermark_ts), "
        "updated_ts=excluded.updated_ts",
        [(layer, int(watermark_ts), int(built_ts))
         for layer in LAYER_WIDTHS])


def build_aggregates(conn: sqlite3.Connection,
                     start_ms: Optional[int] = None,
                     end_ms: Optional[int] = None,
                     policy: Optional[RetentionPolicy] = None,
                     lock_max_wait_s: float = DEFAULT_LOCK_MAX_WAIT_S,
                     full: bool = False
                     ) -> dict:
    """Build/refresh aggregate layers for complete buckets.

    Modes:
    - incremental (default, start_ms=None, full=False): start from
      the per-layer watermark minus an overlap of
      ``aggregate_overlap_buckets`` buckets (absorbs late rows), so
      steady-state runs touch only new data — seconds, not the
      45-minute full-history scan that starved the collector. With
      no watermark yet (first run) it bootstraps from the earliest
      raw row.
    - full=True: rebuild from the earliest raw row (explicit only).
    - explicit start_ms: rebuild exactly [start_ms, end_ms).

    The watermark advances transactionally with each 5-minute
    chunk's coverage write, so a killed run resumes from the last
    completed chunk (plus overlap) and never shrinks complete bars
    (_preserve_complete). Chunks sleep ``aggregate_yield_s`` between
    each other so the collector keeps CPU on the shared box.

    Live-collector safety: each chunk is (1) read/computed under a
    deferred WAL read snapshot (never blocks the writer), (2) a
    SHORT BEGIN IMMEDIATE write of the bars, (3) coverage computed
    read-only, (4) a short write of coverage + watermark. Previous-
    row state is carried across chunks in memory (indexed seeks
    only on the first chunk) instead of rescanning history."""
    policy = policy or RetentionPolicy()
    ensure_schema(conn, lock_max_wait_s=lock_max_wait_s)
    now_ms = int(time.time() * 1000)
    if end_ms is None:
        end_ms = _floor(now_ms, MINUTE_MS)
    end_ms = _floor(int(end_ms), MINUTE_MS)
    watermarks_before = read_watermarks(conn)
    if start_ms is not None:
        mode = "range"
    elif full:
        mode = "full"
    elif len(watermarks_before) == len(LAYER_WIDTHS):
        mode = "incremental"
        start_ms = min(
            watermarks_before[layer]
            - policy.aggregate_overlap_buckets * width
            for layer, width in LAYER_WIDTHS.items())
    else:
        mode = "incremental-bootstrap"
    if start_ms is None:
        starts = []
        for table in ("lbank_market", "lbank_orderbook", "ext_oi"):
            if _table_exists(conn, table) and \
                    "recv_ts" in _columns(conn, table):
                row = conn.execute(
                    f"SELECT MIN(recv_ts) FROM {table} "
                    "WHERE recv_ts IS NOT NULL").fetchone()
                if row and row[0] is not None:
                    starts.append(int(row[0]))
        start_ms = _floor(min(starts), 5 * MINUTE_MS) if starts else end_ms
    start_ms = _floor(int(start_ms), MINUTE_MS)
    result_base = {"start_ms": start_ms, "end_ms": end_ms, "mode": mode,
                   "watermarks_before": watermarks_before}
    if end_ms <= start_ms:
        return {**result_base, "layers": {},
                "watermarks_after": watermarks_before}
    built_ts = now_ms
    # Carried previous-row state (None = pay indexed seeks once).
    state: dict[str, Optional[dict]] = {"market": None, "book": None}

    def compute_range(range_start: int, range_end: int):
        """Read-only phase: stats + rows to upsert per layer."""
        layers: dict[str, dict] = {}
        writes: list[tuple[str, list[tuple]]] = []
        # 1m and 5m share the same source rows; each needs prev-state
        # as of range_start, so hand each a copy and keep the 1m
        # pass's end state as the carried state.
        prev_1m = dict(state["market"]) if state["market"] else None
        layers["market_1m"], rows, end_prev = _build_market_bars(
            conn, MINUTE_MS, "market_bars_1m", range_start, range_end,
            policy, built_ts, prev_state=prev_1m)
        writes.append(("market_bars_1m", rows))
        prev_5m = dict(state["market"]) if state["market"] else None
        layers["market_5m"], rows, _ = _build_market_bars(
            conn, 5 * MINUTE_MS, "market_bars_5m",
            _floor(range_start, 5 * MINUTE_MS), range_end, policy,
            built_ts, prev_state=prev_5m)
        writes.append(("market_bars_5m", rows))
        state["market"] = end_prev
        layers["book_1m"], rows, state["book"] = _build_book_agg(
            conn, range_start, range_end, policy, built_ts,
            prev_state=state["book"])
        writes.append(("book_agg_1m", rows))
        layers["ext_oi_1m"], rows = _build_ext_oi_agg(
            conn, range_start, range_end, built_ts)
        writes.append(("ext_oi_agg_1m", rows))
        return layers, writes

    def write_bars(writes) -> None:
        for table, rows in writes:
            if table in ("market_bars_1m", "market_bars_5m"):
                _upsert_market_bars(conn, table, rows)
            elif table == "book_agg_1m":
                _upsert_book_agg(conn, rows)
            else:
                _upsert_ext_oi_agg(conn, rows)

    def coverage_for(range_start: int, range_end: int,
                     layers: dict[str, dict]) -> list[tuple]:
        """Read-only phase: coverage records for all layers."""
        records: list[tuple] = []
        for layer, width in LAYER_WIDTHS.items():
            cov_start = (_floor(range_start, 5 * MINUTE_MS)
                         if layer == "market_5m" else range_start)
            stats, layer_records = _coverage_records(
                conn, layer, width, cov_start, range_end, built_ts)
            layers[layer].update(stats)
            records.extend(layer_records)
        return records

    def short_write(what: str, fn) -> None:
        """One short BEGIN IMMEDIATE transaction with lock retry. The
        body must be idempotent upserts only (no scans)."""
        def _run() -> None:
            begin_immediate(conn, what=what, max_wait_s=lock_max_wait_s)
            try:
                fn()
            except BaseException:
                rollback_quietly(conn)
                raise
            try:
                commit_with_retry(conn, what=what,
                                  max_wait_s=lock_max_wait_s)
            except BaseException:
                rollback_quietly(conn)
                raise
        retry_locked(_run, what=what, max_wait_s=lock_max_wait_s)

    if conn.in_transaction:
        # Caller owns the transaction: single pass, caller commits.
        layers, writes = compute_range(start_ms, end_ms)
        write_bars(writes)
        _write_coverage_records(
            conn, coverage_for(start_ms, end_ms, layers))
        _write_watermarks(conn, end_ms, built_ts)
        return {**result_base, "layers": layers,
                "watermarks_after": read_watermarks(conn)}

    # Only 5-minute buckets that actually hold raw rows need a chunk;
    # empty spans produce no bars/coverage. Legacy rows count too.
    buckets: set[int] = set()
    scan_start = _floor(start_ms, 5 * MINUTE_MS)
    conn.execute("BEGIN")
    try:
        for table in ("lbank_market", "lbank_orderbook", "ext_oi"):
            if not _table_exists(conn, table) or \
                    "recv_ts" not in _columns(conn, table):
                continue
            for (bucket,) in conn.execute(
                    f"SELECT DISTINCT (recv_ts/{5 * MINUTE_MS})"
                    f"*{5 * MINUTE_MS} FROM {table} "
                    "WHERE recv_ts>=? AND recv_ts<?",
                    (scan_start, end_ms)):
                buckets.add(int(bucket))
            if "ts" in _columns(conn, table):
                for (bucket,) in conn.execute(
                        f"SELECT DISTINCT (ts/{5 * MINUTE_MS})"
                        f"*{5 * MINUTE_MS} FROM {table} "
                        "WHERE recv_ts IS NULL AND ts>=? AND ts<?",
                        (scan_start, end_ms)):
                    buckets.add(int(bucket))
    finally:
        rollback_quietly(conn)  # end read snapshot; nothing written

    layers: dict[str, dict] = {}
    ordered = sorted(buckets)
    watermark = max(watermarks_before.values(), default=0)
    for index, bucket in enumerate(ordered):
        chunk_start = max(bucket, start_ms)
        chunk_end = min(bucket + 5 * MINUTE_MS, end_ms)
        if chunk_end <= chunk_start:
            continue
        conn.execute("BEGIN")
        try:
            chunk_layers, writes = compute_range(chunk_start, chunk_end)
        finally:
            rollback_quietly(conn)
        if any(rows for _table, rows in writes):
            short_write(f"aggregate bars @{chunk_start}",
                        lambda writes=writes: write_bars(writes))
        conn.execute("BEGIN")
        try:
            records = coverage_for(chunk_start, chunk_end, chunk_layers)
        finally:
            rollback_quietly(conn)
        # Coverage + watermark advance atomically: a kill between
        # chunks resumes exactly here (plus overlap rebuild).
        def _coverage_and_watermark(records=records,
                                    chunk_end=chunk_end) -> None:
            _write_coverage_records(conn, records)
            _write_watermarks(conn, chunk_end, built_ts)
        short_write(f"aggregate coverage @{chunk_start}",
                    _coverage_and_watermark)
        watermark = max(watermark, chunk_end)
        for layer, stats in chunk_layers.items():
            total = layers.setdefault(layer, {})
            for key, value in stats.items():
                total[key] = total.get(key, 0) + value
        if index + 1 < len(ordered) and policy.aggregate_yield_s:
            time.sleep(policy.aggregate_yield_s)
    if watermark < end_ms:
        # Trailing empty span: nothing to build, safe to advance.
        short_write("aggregate watermark",
                    lambda: _write_watermarks(conn, end_ms, built_ts))
    if not layers:
        layers = {layer: {"bars": 0, "source_rows": 0, "buckets": 0,
                          "verified_buckets": 0}
                  for layer in LAYER_WIDTHS}
    return {**result_base, "layers": layers,
            "watermarks_after": read_watermarks(conn)}


# ------------------------------------------------------- event protection --

def protect_event_window(conn: sqlite3.Connection, symbol: str,
                         event_ts_ms: int, policy: RetentionPolicy,
                         source: str, source_id: str,
                         reason: str = "") -> bool:
    """Mark raw rows around one event as protected from pruning.
    Returns True when a new window was inserted."""
    ensure_schema(conn)
    start = int(event_ts_ms - policy.event_pre_minutes * MINUTE_MS)
    end = int(event_ts_ms + policy.event_post_minutes * MINUTE_MS)
    row = (symbol, int(event_ts_ms), start, end, source, str(source_id),
           reason, int(time.time() * 1000))
    sql = ("INSERT OR IGNORE INTO protected_event_windows "
           "(symbol, event_ts, start_ts, end_ts, source, source_id, "
           "reason, created_ts) VALUES (?,?,?,?,?,?,?,?)")
    if conn.in_transaction:
        return conn.execute(sql, row).rowcount > 0
    def _insert() -> bool:
        begin_immediate(conn, what="protect event window")
        try:
            inserted = conn.execute(sql, row).rowcount > 0
        except BaseException:
            rollback_quietly(conn)
            raise
        commit_with_retry(conn, what="protect event window")
        return inserted
    return retry_locked(_insert, what="protect event window")


def sync_signal_event_windows(conn: sqlite3.Connection,
                              signals_db_path: Path | str,
                              policy: Optional[RetentionPolicy] = None
                              ) -> dict:
    """Protect raw windows around every shadow signal (which includes
    every pump/dump detector event, logged as momentum+fade pairs).
    Missing signals DB is a no-op, never an error."""
    policy = policy or RetentionPolicy()
    ensure_schema(conn)
    path = Path(signals_db_path)
    if not path.exists():
        return {"signals": 0, "windows_added": 0,
                "note": "signals db not found; nothing protected"}
    sig = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    try:
        if not _table_exists(sig, "signals"):
            return {"signals": 0, "windows_added": 0,
                    "note": "no signals table"}
        rows = sig.execute(
            "SELECT signal_id, symbol, decision_ts, hypothesis, status "
            "FROM signals WHERE decision_ts IS NOT NULL").fetchall()
    finally:
        sig.close()
    # Chunked short BEGIN IMMEDIATE transactions with lock retry: this
    # runs against the live collector DB and must neither hold the
    # write lock across the whole signal history nor die on contention.
    now_ms = int(time.time() * 1000)
    window_rows = [
        (symbol, int(decision_ts),
         int(decision_ts - policy.event_pre_minutes * MINUTE_MS),
         int(decision_ts + policy.event_post_minutes * MINUTE_MS),
         "shadow_signal", str(signal_id), f"{hypothesis}/{status}",
         now_ms)
        for signal_id, symbol, decision_ts, hypothesis, status in rows]
    added = 0
    for offset in range(0, len(window_rows), 500):
        chunk = window_rows[offset:offset + 500]
        def _insert_chunk(chunk=chunk) -> int:
            begin_immediate(conn, what="sync event windows")
            try:
                before = conn.total_changes
                conn.executemany(
                    "INSERT OR IGNORE INTO protected_event_windows "
                    "(symbol, event_ts, start_ts, end_ts, source, "
                    "source_id, reason, created_ts) "
                    "VALUES (?,?,?,?,?,?,?,?)", chunk)
                inserted = conn.total_changes - before
            except BaseException:
                rollback_quietly(conn)
                raise
            commit_with_retry(conn, what="sync event windows")
            return inserted
        added += retry_locked(_insert_chunk, what="sync event windows")
    return {"signals": len(rows), "windows_added": added}


# --------------------------------------------------------------- retention --

def _db_bytes(conn: sqlite3.Connection) -> dict:
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    page_count = conn.execute("PRAGMA page_count").fetchone()[0]
    freelist = conn.execute("PRAGMA freelist_count").fetchone()[0]
    tables: dict[str, int] = {}
    try:
        for name, size in conn.execute(
                "SELECT name, SUM(pgsize) FROM dbstat GROUP BY name"):
            tables[name] = tables.get(name, 0) + int(size)
    except sqlite3.Error:
        pass
    return {"db_bytes": int(page_size) * int(page_count),
            "freelist_bytes": int(page_size) * int(freelist),
            "table_bytes": tables}


def _verified_buckets(conn: sqlite3.Connection, layer: str,
                      cutoff_ms: int) -> set[int]:
    if not _table_exists(conn, "aggregation_coverage"):
        return set()
    return {int(r[0]) for r in conn.execute(
        "SELECT bucket_start_ts FROM aggregation_coverage "
        "WHERE layer=? AND verified=1 AND bucket_end_ts<=?",
        (layer, cutoff_ms))}


def _plan_table(conn: sqlite3.Connection, table: str, width: int,
                required_layers: Sequence[str], cutoff_ms: int) -> dict:
    """Candidate/protected/prunable/unverified counts for one raw table.
    Read-only: safe on a mode=ro connection."""
    out = {"table": table, "candidate_rows": 0, "protected_rows": 0,
           "prunable_rows": 0, "unverified_rows": 0,
           "unverified_buckets": 0, "legacy_rows_kept": 0}
    if not _table_exists(conn, table) or \
            "recv_ts" not in _columns(conn, table):
        return out
    verified: Optional[set[int]] = None
    for layer in required_layers:
        buckets = _verified_buckets(conn, layer, cutoff_ms)
        # market raw needs its 1m bucket AND the containing 5m bucket.
        if layer == "market_5m":
            buckets = {b + off for b in buckets
                       for off in range(0, 5 * MINUTE_MS, MINUTE_MS)}
        verified = buckets if verified is None else verified & buckets
    verified = verified or set()
    has_protection = _table_exists(conn, "protected_event_windows")
    protection = (
        "EXISTS (SELECT 1 FROM protected_event_windows w "
        f"WHERE w.symbol={table}.symbol AND {table}.recv_ts>=w.start_ts "
        f"AND {table}.recv_ts<w.end_ts)" if has_protection else "0")
    unverified_buckets: set[int] = set()
    for bucket, n, protected in conn.execute(
            f"SELECT (recv_ts/{width})*{width} AS bucket, COUNT(*), "
            f"SUM(CASE WHEN {protection} THEN 1 ELSE 0 END) "
            f"FROM {table} WHERE ts_quality='recv' AND recv_ts IS NOT NULL "
            "AND recv_ts<? GROUP BY bucket", (cutoff_ms,)):
        bucket, n, protected = int(bucket), int(n), int(protected or 0)
        out["candidate_rows"] += n
        out["protected_rows"] += protected
        if bucket in verified:
            out["prunable_rows"] += n - protected
        else:
            out["unverified_rows"] += n - protected
            if n - protected:
                unverified_buckets.add(bucket)
    out["unverified_buckets"] = len(unverified_buckets)
    out["legacy_rows_kept"] = int(conn.execute(
        f"SELECT COUNT(*) FROM {table} WHERE "
        "(ts_quality!='recv' OR recv_ts IS NULL) AND ts<?",
        (cutoff_ms,)).fetchone()[0])
    out["_verified_buckets"] = verified
    return out


def plan_retention(conn: sqlite3.Connection,
                   policy: Optional[RetentionPolicy] = None,
                   now_ms: Optional[int] = None) -> dict:
    """Dry-run retention plan. Read-only; deletes nothing."""
    policy = policy or RetentionPolicy()
    now_ms = int(now_ms or int(time.time() * 1000))
    cutoff = _floor(now_ms - int(policy.raw_keep_days * DAY_MS), MINUTE_MS)
    market = _plan_table(conn, "lbank_market", MINUTE_MS,
                         ("market_1m", "market_5m"), cutoff)
    book = _plan_table(conn, "lbank_orderbook", MINUTE_MS,
                       ("book_1m",), cutoff)
    for plan in (market, book):
        plan.pop("_verified_buckets", None)
    return {
        "mode": "dry-run", "now_ms": now_ms, "cutoff_ts": cutoff,
        "raw_keep_days": policy.raw_keep_days,
        "market": market, "orderbook": book,
        "bytes": _db_bytes(conn),
        "note": ("dry-run: nothing deleted. Prunable rows are only in "
                 "buckets with verified complete aggregates; protected "
                 "event windows and legacy rows are always kept."),
    }


def apply_retention(conn: sqlite3.Connection,
                    policy: Optional[RetentionPolicy] = None,
                    now_ms: Optional[int] = None,
                    vacuum: bool = False) -> dict:
    """Aggregate-then-prune. Builds aggregates for the candidate range,
    then deletes ONLY verified, unprotected raw rows older than the
    cutoff, in batches. Refuses (deletes nothing for a bucket) whenever
    aggregate coverage is missing/incomplete. No VACUUM unless
    explicitly requested."""
    policy = policy or RetentionPolicy()
    now_ms = int(now_ms or int(time.time() * 1000))
    ensure_schema(conn)
    cutoff = _floor(now_ms - int(policy.raw_keep_days * DAY_MS), MINUTE_MS)
    bytes_before = _db_bytes(conn)
    # Aggregate everything up to the cutoff first (idempotent).
    starts = []
    for table in ("lbank_market", "lbank_orderbook", "ext_oi"):
        if _table_exists(conn, table) and \
                "recv_ts" in _columns(conn, table):
            row = conn.execute(
                f"SELECT MIN(recv_ts) FROM {table} "
                "WHERE recv_ts IS NOT NULL").fetchone()
            if row and row[0] is not None:
                starts.append(int(row[0]))
    aggregate = (build_aggregates(conn, None, cutoff, policy)
        if starts and min(starts) < cutoff else
        {"start_ms": cutoff, "end_ms": cutoff, "layers": {}})
    deleted: dict[str, int] = {}
    plans: dict[str, dict] = {}
    for table, layers in (("lbank_market", ("market_1m", "market_5m")),
                          ("lbank_orderbook", ("book_1m",))):
        plan = _plan_table(conn, table, MINUTE_MS, layers, cutoff)
        verified = plan.pop("_verified_buckets")
        plans[table] = plan
        total = 0
        if verified:
            # Batch by bucket: short BEGIN IMMEDIATE transactions with
            # lock retry, so pruning coexists with the live collector.
            for bucket in sorted(verified):
                def _delete_bucket(bucket=bucket, table=table) -> int:
                    begin_immediate(conn, what=f"prune {table}")
                    try:
                        cur = conn.execute(
                            f"DELETE FROM {table} WHERE ts_quality='recv' "
                            "AND recv_ts>=? AND recv_ts<? AND NOT EXISTS ("
                            "  SELECT 1 FROM protected_event_windows w "
                            f"  WHERE w.symbol={table}.symbol "
                            f"  AND {table}.recv_ts>=w.start_ts "
                            f"  AND {table}.recv_ts<w.end_ts)",
                            (bucket, bucket + MINUTE_MS))
                        deleted_rows = cur.rowcount
                    except BaseException:
                        rollback_quietly(conn)
                        raise
                    commit_with_retry(conn, what=f"prune {table}")
                    return deleted_rows
                total += retry_locked(_delete_bucket,
                                      what=f"prune {table}")
        deleted[table] = total
    if vacuum:
        retry_locked(lambda: conn.execute("VACUUM"),
                     what="retention vacuum")
    result = {
        "mode": "apply", "now_ms": now_ms, "cutoff_ts": cutoff,
        "raw_keep_days": policy.raw_keep_days,
        "aggregate": aggregate, "plans": plans, "deleted": deleted,
        "bytes_before": bytes_before, "bytes_after": _db_bytes(conn),
        "vacuum": vacuum,
        "note": ("deleted only verified, unprotected raw rows; "
                 "unverified buckets, protected event windows and "
                 "legacy rows kept. "
                 + ("VACUUM ran." if vacuum else
                    "No VACUUM: freed pages stay in the file for reuse; "
                    "run VACUUM manually during downtime to shrink.")),
    }
    run_id = uuid.uuid4().hex
    def _record_run() -> None:
        begin_immediate(conn, what="retention run record")
        try:
            conn.execute(
                "INSERT INTO retention_runs VALUES (?,?,?,?,?,?)",
            (run_id, now_ms, "apply", cutoff,
             json.dumps({"raw_keep_days": policy.raw_keep_days,
                         "event_pre_minutes": policy.event_pre_minutes,
                         "event_post_minutes": policy.event_post_minutes,
                         "vacuum": vacuum}, sort_keys=True),
                 json.dumps({"deleted": deleted,
                             "plans": plans}, sort_keys=True,
                            default=str)))
        except BaseException:
            rollback_quietly(conn)
            raise
        commit_with_retry(conn, what="retention run record")
    retry_locked(_record_run, what="retention run record")
    result["run_id"] = run_id
    return result


# -------------------------------------------------------------- continuity --

_LAYER_SPECS = (
    # layer, table, ts column, bucket width ms, extra where
    ("raw_market", "lbank_market", "recv_ts", MINUTE_MS,
     "ts_quality='recv' AND recv_ts IS NOT NULL"),
    ("market_1m", "market_bars_1m", "bar_start_ts", MINUTE_MS, "1=1"),
    ("market_5m", "market_bars_5m", "bar_start_ts", 5 * MINUTE_MS, "1=1"),
    ("raw_book", "lbank_orderbook", "recv_ts", MINUTE_MS,
     "is_valid=1 AND ts_quality='recv' AND recv_ts IS NOT NULL"),
    ("book_1m", "book_agg_1m", "bar_start_ts", MINUTE_MS, "1=1"),
    ("ext_oi_1m", "ext_oi_agg_1m", "bar_start_ts", MINUTE_MS, "1=1"),
)


def continuity_report(conn: sqlite3.Connection, days: int = 7,
                      now_ms: Optional[int] = None,
                      worst_symbols: int = 20) -> dict:
    """Per-layer/per-day coverage + per-symbol missing-bar summary.
    Read-only and missing-table tolerant (legacy DBs report zeros)."""
    now_ms = int(now_ms or int(time.time() * 1000))
    since = _floor(now_ms - days * DAY_MS, DAY_MS)
    layers: dict[str, dict] = {}
    for layer, table, ts_col, width, where in _LAYER_SPECS:
        info: dict = {"rows": 0, "symbols": 0, "first_ts": None,
                      "last_ts": None, "gap_bars": 0, "per_day": []}
        if _table_exists(conn, table) and ts_col in _columns(conn, table):
            sym_col = "symbol_ext" if table == "ext_oi_agg_1m" else "symbol"
            row = conn.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT {sym_col}), "
                f"MIN({ts_col}), MAX({ts_col}) FROM {table} "
                f"WHERE {where}").fetchone()
            info.update(rows=int(row[0] or 0), symbols=int(row[1] or 0),
                        first_ts=row[2], last_ts=row[3])
            if "gap_flag" in _columns(conn, table):
                info["gap_bars"] = int(conn.execute(
                    f"SELECT COALESCE(SUM(gap_flag),0) FROM {table}"
                ).fetchone()[0])
            for day, n, symbols, buckets in conn.execute(
                    f"SELECT ({ts_col}/{DAY_MS})*{DAY_MS} AS day, "
                    f"COUNT(*), COUNT(DISTINCT {sym_col}), "
                    f"COUNT(DISTINCT ({ts_col}/{width})*{width}) "
                    f"FROM {table} WHERE {where} AND {ts_col}>=? "
                    "GROUP BY day ORDER BY day", (since,)):
                expected_buckets = DAY_MS // width
                info["per_day"].append({
                    "day_start_ts": int(day), "rows": int(n),
                    "symbols": int(symbols),
                    "buckets_covered": int(buckets),
                    "expected_buckets": expected_buckets,
                    "bucket_coverage": int(buckets) / expected_buckets,
                })
        layers[layer] = info
    # Per-symbol missing 1m bars between first/last bar (continuity).
    symbol_gaps: list[dict] = []
    if _table_exists(conn, "market_bars_1m"):
        for symbol, first, last, bars, gap_bars in conn.execute(
                "SELECT symbol, MIN(bar_start_ts), MAX(bar_start_ts), "
                "COUNT(*), COALESCE(SUM(gap_flag),0) FROM market_bars_1m "
                "GROUP BY symbol"):
            expected = (int(last) - int(first)) // MINUTE_MS + 1
            missing = expected - int(bars)
            if missing > 0 or gap_bars:
                symbol_gaps.append({
                    "symbol": symbol, "first_ts": int(first),
                    "last_ts": int(last), "bars": int(bars),
                    "expected_bars": expected, "missing_bars": missing,
                    "gap_flag_bars": int(gap_bars),
                    "coverage": int(bars) / expected if expected else None,
                })
        symbol_gaps.sort(key=lambda d: -d["missing_bars"])
    protected = 0
    if _table_exists(conn, "protected_event_windows"):
        protected = int(conn.execute(
            "SELECT COUNT(*) FROM protected_event_windows").fetchone()[0])
    return {
        "generated_ts": now_ms, "days": days, "layers": layers,
        "worst_symbol_gaps": symbol_gaps[:worst_symbols],
        "protected_event_windows": protected,
        "bytes": _db_bytes(conn),
        "note": ("continuity = raw (recent) + 1m/5m aggregates "
                 "(indefinite) + protected raw event windows; "
                 "aggregates are analysis/ML features, not ticks"),
    }
