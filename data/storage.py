"""SQLite (WAL) persistence. Raw data stored from Stage 1 onward.

External-source tables are prefixed ext_* and ALWAYS carry `source` +
`label='external reference — NOT LBank data'` so they can never be mistaken
for LBank data in code, logs, reports, or dashboards.
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

from data.models import (
    ExtFundingPoint, ExtOIPoint, MappingRecord, MarketSnapshot,
    OrderBookSnapshot, SymbolInfo,
)

EXTERNAL_LABEL = "external reference — NOT LBank data"

SCHEMA = """
CREATE TABLE IF NOT EXISTS lbank_symbols (
    ts INTEGER, symbol TEXT PRIMARY KEY, base TEXT, price_tick REAL,
    volume_tick REAL, min_order_volume REAL, max_order_volume REAL,
    min_order_cost REAL, max_leverage REAL,
    price_limit_upper REAL, price_limit_lower REAL,
    need_suspend INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS lbank_market (
    ts INTEGER, symbol TEXT, last_price REAL, marked_price REAL,
    underlying_price REAL, funding_rate REAL, next_fee_time_ms REAL,
    fee_interval_s REAL, volume_24h REAL, turnover_24h REAL,
    open_24h REAL, high_24h REAL, low_24h REAL,
    last_time_s REAL, instrument_status TEXT
);
CREATE INDEX IF NOT EXISTS idx_lbank_market_symbol_ts ON lbank_market(symbol, ts);
CREATE UNIQUE INDEX IF NOT EXISTS ux_lbank_market_symbol_ts ON lbank_market(symbol, ts);
CREATE TABLE IF NOT EXISTS lbank_orderbook (
    ts INTEGER, symbol TEXT, depth INTEGER, best_bid REAL, best_ask REAL,
    mid REAL, imbalance REAL, payload TEXT, is_valid INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_lbank_orderbook_symbol_ts ON lbank_orderbook(symbol, ts);
CREATE UNIQUE INDEX IF NOT EXISTS ux_lbank_orderbook_symbol_ts ON lbank_orderbook(symbol, ts);
CREATE TABLE IF NOT EXISTS lbank_funding (
    ts INTEGER, symbol TEXT, funding_rate REAL, next_fee_time_ms REAL,
    fee_interval_s REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_lbank_funding_symbol_ts ON lbank_funding(symbol, ts);
CREATE TABLE IF NOT EXISTS ext_oi (
    ts INTEGER, exchange TEXT, symbol_ext TEXT, symbol_lbank TEXT,
    oi REAL, oi_value REAL, interval TEXT, label TEXT
);
CREATE INDEX IF NOT EXISTS idx_ext_oi_symbol_ts ON ext_oi(exchange, symbol_ext, ts);
CREATE TABLE IF NOT EXISTS ext_funding (
    ts INTEGER, exchange TEXT, symbol_ext TEXT, symbol_lbank TEXT,
    rate REAL, label TEXT
);
CREATE TABLE IF NOT EXISTS symbol_mapping (
    created_ts INTEGER, lbank_symbol TEXT, exchange TEXT, status TEXT,
    ext_symbol TEXT, base TEXT, multiplier REAL, price_check_pct REAL, reason TEXT
);
CREATE TABLE IF NOT EXISTS divergence_events (
    ts INTEGER, symbol_lbank TEXT, exchange TEXT, pct REAL,
    sustained_s REAL, label TEXT
);
CREATE TABLE IF NOT EXISTS data_quality (
    ts INTEGER, component TEXT, metric TEXT, value REAL, detail TEXT
);
CREATE TABLE IF NOT EXISTS collector_health (
    ts INTEGER, source TEXT, status TEXT, detail TEXT
);
"""


class Storage:
    def __init__(self, path: Path | str, read_only: bool = False) -> None:
        """read_only=True (report.py, S2.1): opens the DB via a mode=ro URI
        + PRAGMA query_only, creates nothing, runs NO schema/migrations,
        and every write path raises. The file must already exist."""
        self.path = Path(path)
        self.read_only = read_only
        self._txn_depth = 0
        self._funding_cache: dict[str, Optional[tuple[int, Optional[float],
                                                     Optional[float]]]] = {}
        if read_only:
            if not self.path.exists():
                raise FileNotFoundError(f"database not found: {self.path}")
            self.conn = sqlite3.connect(
                f"file:{self.path.resolve()}?mode=ro", uri=True)
            self.conn.execute("PRAGMA query_only=ON")
            self.conn.execute("PRAGMA busy_timeout=5000")
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        # WAL + NORMAL sync: fast batch writes, safe against process crash
        # (only an OS/power failure can lose the last committed cycle).
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.executescript(SCHEMA)
        self._migrate_orderbook_is_valid()
        self._migrate_symbols_need_suspend()
        self._migrate_timestamp_columns()
        self._migrate_external_metadata()
        self._create_s2_indexes_and_views()
        self.conn.commit()
        # Latest stored funding row per symbol: change-only inserts + 1/h
        # heartbeat. Loaded lazily from the DB (works after a restart);
        # the cache dict itself is initialized at the top of __init__.

    def _migrate_symbols_need_suspend(self) -> None:
        """One-time migration: persist the raw needSuspend flag so
        suspended/delisted instruments are traceable."""
        cols = [r[1] for r in self.conn.execute(
            "PRAGMA table_info(lbank_symbols)").fetchall()]
        if "need_suspend" not in cols:
            self.conn.execute(
                "ALTER TABLE lbank_symbols ADD COLUMN need_suspend INTEGER DEFAULT 0")

    def _migrate_orderbook_is_valid(self) -> None:
        """One-time migration for DBs created before the order-book parsing
        bug was found: add is_valid and mark legacy rows with NULL/sane-check
        violations as invalid (is_valid=0). Rows are NEVER deleted."""
        cols = [r[1] for r in self.conn.execute(
            "PRAGMA table_info(lbank_orderbook)").fetchall()]
        if "is_valid" not in cols:
            self.conn.execute(
                "ALTER TABLE lbank_orderbook "
                "ADD COLUMN is_valid INTEGER NOT NULL DEFAULT 1")
        self.conn.execute(
            "UPDATE lbank_orderbook SET is_valid=0 "
            "WHERE best_bid IS NULL OR best_ask IS NULL OR best_bid<=0 "
            "OR best_ask<=0 OR best_bid>=best_ask")

    def _migrate_timestamp_columns(self) -> None:
        """S2.0: split request/recv timestamps. Legacy rows keep their
        request-start ts, get recv_ts=NULL and ts_quality='request_start'
        (conservative: backtests must lag them); rows are never deleted."""
        for table in ("lbank_market", "lbank_orderbook"):
            cols = [r[1] for r in self.conn.execute(
                f"PRAGMA table_info({table})").fetchall()]
            if "request_ts" not in cols:
                self.conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN request_ts INTEGER")
            if "recv_ts" not in cols:
                self.conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN recv_ts INTEGER")
            if "ts_quality" not in cols:
                self.conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN ts_quality TEXT "
                    "NOT NULL DEFAULT 'request_start'")

    def _migrate_external_metadata(self) -> None:
        """S2.1: external rows keep source/staleness/quality metadata and
        mapping rows keep both multipliers + the external price type.
        Legacy external rows are marked quality='legacy_unknown' with
        recv_ts=NULL; nothing is deleted."""
        def cols(table: str) -> list[str]:
            return [r[1] for r in self.conn.execute(
                f"PRAGMA table_info({table})").fetchall()]

        for table in ("ext_oi", "ext_funding"):
            existing = cols(table)
            if "recv_ts" not in existing:
                self.conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN recv_ts INTEGER")
            if "quality" not in existing:
                self.conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN quality TEXT "
                    "NOT NULL DEFAULT 'legacy_unknown'")
        existing = cols("symbol_mapping")
        if "lbank_multiplier" not in existing:
            self.conn.execute(
                "ALTER TABLE symbol_mapping "
                "ADD COLUMN lbank_multiplier REAL NOT NULL DEFAULT 1.0")
        if "ext_price_type" not in existing:
            self.conn.execute(
                "ALTER TABLE symbol_mapping ADD COLUMN ext_price_type TEXT")

    def _create_s2_indexes_and_views(self) -> None:
        """Indexes for latest-batch / per-symbol / valid-only queries, and
        safe VIEWs so legacy invalid rows cannot contaminate default reads:
        analysis should read lbank_orderbook_valid, and recv-stamped market
        rows are available as lbank_market_recv."""
        self.conn.executescript("""
        CREATE INDEX IF NOT EXISTS idx_lbank_market_ts
            ON lbank_market(ts);
        CREATE INDEX IF NOT EXISTS idx_lbank_orderbook_ts
            ON lbank_orderbook(ts);
        CREATE INDEX IF NOT EXISTS idx_lbank_orderbook_valid_symbol_ts
            ON lbank_orderbook(symbol, ts) WHERE is_valid=1;
        CREATE INDEX IF NOT EXISTS idx_data_quality_component_metric_ts
            ON data_quality(component, metric, ts);
        CREATE INDEX IF NOT EXISTS idx_collector_health_source_ts
            ON collector_health(source, ts);
        CREATE INDEX IF NOT EXISTS idx_ext_funding_symbol_ts
            ON ext_funding(exchange, symbol_ext, ts);
        CREATE INDEX IF NOT EXISTS idx_symbol_mapping_exchange_ts
            ON symbol_mapping(exchange, created_ts);
        CREATE INDEX IF NOT EXISTS idx_divergence_ts
            ON divergence_events(ts);
        CREATE VIEW IF NOT EXISTS lbank_orderbook_valid AS
            SELECT * FROM lbank_orderbook WHERE is_valid=1;
        CREATE VIEW IF NOT EXISTS lbank_market_recv AS
            SELECT * FROM lbank_market WHERE ts_quality='recv';
        """)

    @contextlib.contextmanager
    def _write_txn(self) -> Iterator[None]:
        """Re-entrant write transaction: nested save_* calls join the outer
        transaction, so one collector cycle commits exactly once."""
        if self.read_only:
            raise RuntimeError("storage opened read-only; writes forbidden")
        if self._txn_depth > 0:
            self._txn_depth += 1
            try:
                yield
            finally:
                self._txn_depth -= 1
            return
        if not self.conn.in_transaction:
            self.conn.execute("BEGIN")
        # else: a raw conn.execute() already opened a transaction; join it
        # and commit everything together at the outermost exit
        self._txn_depth = 1
        try:
            yield
        except BaseException:
            self.conn.rollback()
            raise
        else:
            self.conn.commit()
        finally:
            self._txn_depth = 0

    def transaction(self) -> contextlib.AbstractContextManager[None]:
        """Public handle so the collector can wrap a whole cycle's writes
        (market rows + quality metrics) in a single transaction."""
        return self._write_txn()

    def close(self) -> None:
        self.conn.close()

    # --- LBank data ---
    def save_symbols(self, symbols: Iterable[SymbolInfo], ts: Optional[int] = None) -> None:
        ts = ts or int(time.time() * 1000)
        rows = [(ts, s.symbol, s.base, s.price_tick, s.volume_tick, s.min_order_volume,
                 s.max_order_volume, s.min_order_cost, s.max_leverage,
                 s.price_limit_upper, s.price_limit_lower, s.need_suspend)
                for s in symbols]
        with self._write_txn():
            self.conn.executemany(
                "INSERT OR REPLACE INTO lbank_symbols "
                "(ts, symbol, base, price_tick, volume_tick, min_order_volume, "
                " max_order_volume, min_order_cost, max_leverage, "
                " price_limit_upper, price_limit_lower, need_suspend) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    def _last_funding(self, symbol: str):
        """Latest stored (ts, funding_rate, next_fee_time_ms) for a symbol,
        cached in memory; loaded from the DB on first use (restart-safe)."""
        if symbol not in self._funding_cache:
            row = self.conn.execute(
                "SELECT ts, funding_rate, next_fee_time_ms FROM lbank_funding "
                "WHERE symbol=? ORDER BY ts DESC LIMIT 1", (symbol,)).fetchone()
            self._funding_cache[symbol] = tuple(row) if row else None
        return self._funding_cache[symbol]

    def save_market(self, snaps: Iterable[MarketSnapshot]) -> tuple[int, int]:
        """Returns (inserted, duplicates). Duplicates are rejected by the
        UNIQUE(symbol, ts) constraint and counted, never silently dropped.

        lbank_funding rows are written ONLY when funding_rate or the funding
        time changes, plus one heartbeat row per symbol per hour. The schema
        is unchanged (still ts, symbol, funding_rate, next_fee_time_ms,
        fee_interval_s)."""
        snaps = list(snaps)
        rows = [(s.ts_ms, s.symbol, s.last_price, s.marked_price, s.underlying_price,
                 s.funding_rate, s.next_fee_time_ms, s.fee_interval_s, s.volume_24h,
                 s.turnover_24h, s.open_24h, s.high_24h, s.low_24h,
                 s.last_time_s, s.instrument_status,
                 s.request_ts_ms, s.recv_ts_ms, s.ts_quality) for s in snaps]
        fund_rows = []
        for s in snaps:
            if s.funding_rate is None:
                continue
            last = self._last_funding(s.symbol)
            changed = (last is None or last[1] != s.funding_rate
                       or last[2] != s.next_fee_time_ms)
            heartbeat = last is not None and s.ts_ms - last[0] >= 3_600_000
            if changed or heartbeat:
                fund_rows.append((s.ts_ms, s.symbol, s.funding_rate,
                                  s.next_fee_time_ms, s.fee_interval_s))
                self._funding_cache[s.symbol] = (
                    s.ts_ms, s.funding_rate, s.next_fee_time_ms)
        with self._write_txn():
            before = self.conn.total_changes
            self.conn.executemany(
                "INSERT OR IGNORE INTO lbank_market "
                "(ts, symbol, last_price, marked_price, underlying_price, "
                " funding_rate, next_fee_time_ms, fee_interval_s, volume_24h, "
                " turnover_24h, open_24h, high_24h, low_24h, last_time_s, "
                " instrument_status, request_ts, recv_ts, ts_quality) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rows)
            market_end = self.conn.total_changes
            self.conn.executemany(
                "INSERT OR IGNORE INTO lbank_funding VALUES (?,?,?,?,?)", fund_rows)
            funding_end = self.conn.total_changes
        inserted = market_end - before
        duplicates = len(rows) - inserted
        return inserted, duplicates

    def save_orderbook(self, snap: OrderBookSnapshot) -> int:
        """Returns 1 stored, 0 duplicate (UNIQUE(symbol, ts)), -1 sanity
        rejected (best_bid/best_ask missing, <=0, or bid >= ask — never
        stored, counted by the caller as data_quality)."""
        bid, ask = snap.best_bid, snap.best_ask
        if (bid is None or ask is None or bid <= 0 or ask <= 0 or bid >= ask):
            return -1
        payload = json.dumps({
            "bids": [[lv.price, lv.volume, lv.orders] for lv in snap.bids],
            "asks": [[lv.price, lv.volume, lv.orders] for lv in snap.asks],
        })
        with self._write_txn():
            before = self.conn.total_changes
            self.conn.execute(
                "INSERT OR IGNORE INTO lbank_orderbook "
                "(ts, symbol, depth, best_bid, best_ask, mid, imbalance, "
                " payload, is_valid, request_ts, recv_ts, ts_quality) "
                "VALUES (?,?,?,?,?,?,?,?,1,?,?,?)",
                (snap.ts_ms, snap.symbol, snap.depth, snap.best_bid, snap.best_ask,
                 snap.mid, snap.imbalance(snap.depth), payload,
                 snap.request_ts_ms, snap.recv_ts_ms, snap.ts_quality))
        return self.conn.total_changes - before

    def orderbook_validity(self) -> dict[str, int]:
        """Row split for the legacy invalid-book migration: rows are kept,
        never deleted; analysis must use is_valid=1 only."""
        if not self._table_exists("lbank_orderbook"):
            return {"total": 0, "valid": 0, "invalid": 0}
        cols = [r[1] for r in self.conn.execute(
            "PRAGMA table_info(lbank_orderbook)").fetchall()]
        if "is_valid" not in cols:
            total = self.conn.execute(
                "SELECT COUNT(*) FROM lbank_orderbook").fetchone()[0]
            return {"total": total, "valid": total, "invalid": 0}
        total, valid = self.conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(is_valid),0) "
            "FROM lbank_orderbook").fetchone()
        return {"total": total, "valid": valid, "invalid": total - valid}

    def compact_orderbook(self, before_ts_ms: int) -> int:
        """Retention/compaction: delete order-book snapshots older than
        before_ts_ms. Disabled by default (settings.orderbook_retention_s=0)."""
        with self._write_txn():
            before = self.conn.total_changes
            self.conn.execute(
                "DELETE FROM lbank_orderbook WHERE ts < ?", (before_ts_ms,))
        return self.conn.total_changes - before

    def downsample_table(self, table: str, before_ts_ms: int) -> int:
        """Downsample retention (owner proposal, default off): keep only the
        LAST row per (symbol, minute) for rows older than before_ts_ms."""
        assert table in ("lbank_market", "lbank_orderbook", "lbank_funding")
        with self._write_txn():
            before = self.conn.total_changes
            self.conn.execute(
                f"DELETE FROM {table} WHERE ts < ? AND EXISTS ("
                f"  SELECT 1 FROM {table} t2"
                f"  WHERE t2.symbol = {table}.symbol"
                f"    AND t2.ts / 60000 = {table}.ts / 60000"
                f"    AND t2.ts > {table}.ts)", (before_ts_ms,))
        return self.conn.total_changes - before

    def table_bytes(self) -> dict[str, int]:
        """Measured per-table+index bytes via SQLite dbstat; falls back to an
        empty dict when dbstat is unavailable."""
        try:
            rows = self.conn.execute(
                "SELECT name, SUM(pgsize) FROM dbstat GROUP BY name").fetchall()
        except sqlite3.Error:
            return {}
        sizes: dict[str, int] = {}
        for name, size in rows:
            base = name
            for tbl in ("lbank_market", "lbank_funding", "lbank_orderbook",
                        "lbank_symbols", "ext_oi", "ext_funding"):
                if name.startswith(tbl) or name == tbl:
                    base = tbl
                    break
            sizes[base] = sizes.get(base, 0) + int(size)
        return sizes

    # --- external reference data (always labeled) ---
    def save_ext_oi(self, points: Iterable[ExtOIPoint]) -> None:
        rows = [(p.ts_ms, p.exchange, p.symbol_ext, p.symbol_lbank, p.oi,
                 p.oi_value, p.interval, EXTERNAL_LABEL, p.recv_ts_ms,
                 p.quality) for p in points]
        with self._write_txn():
            self.conn.executemany(
                "INSERT INTO ext_oi (ts, exchange, symbol_ext, symbol_lbank, "
                "oi, oi_value, interval, label, recv_ts, quality) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)", rows)

    def save_ext_funding(self, points: Iterable[ExtFundingPoint]) -> None:
        rows = [(p.ts_ms, p.exchange, p.symbol_ext, p.symbol_lbank, p.rate,
                 EXTERNAL_LABEL, p.recv_ts_ms, p.quality) for p in points]
        with self._write_txn():
            self.conn.executemany(
                "INSERT INTO ext_funding (ts, exchange, symbol_ext, "
                "symbol_lbank, rate, label, recv_ts, quality) "
                "VALUES (?,?,?,?,?,?,?,?)", rows)

    # --- mapping / divergence / health / quality ---
    def save_mapping(self, records: Iterable[MappingRecord], ts: Optional[int] = None) -> None:
        ts = ts or int(time.time() * 1000)
        rows = [(ts, r.lbank_symbol, r.exchange, r.status, r.ext_symbol, r.base,
                 r.multiplier, r.price_check_pct, r.reason,
                 r.lbank_multiplier, r.ext_price_type) for r in records]
        with self._write_txn():
            self.conn.executemany(
                "INSERT INTO symbol_mapping (created_ts, lbank_symbol, "
                "exchange, status, ext_symbol, base, multiplier, "
                "price_check_pct, reason, lbank_multiplier, ext_price_type) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)

    def save_divergence(self, ts: int, symbol_lbank: str, exchange: str,
                        pct: float, sustained_s: float) -> None:
        with self._write_txn():
            self.conn.execute(
                "INSERT INTO divergence_events VALUES (?,?,?,?,?,?)",
                (ts, symbol_lbank, exchange, pct, sustained_s, EXTERNAL_LABEL))

    def save_quality(self, component: str, metric: str, value: float,
                     detail: str = "", ts: Optional[int] = None) -> None:
        ts = ts or int(time.time() * 1000)
        with self._write_txn():
            self.conn.execute(
                "INSERT INTO data_quality VALUES (?,?,?,?,?)",
                (ts, component, metric, value, detail))

    def save_quality_many(
            self, rows: Sequence[tuple[str, str, float, str]],
            ts: Optional[int] = None) -> None:
        """Batch-insert (component, metric, value, detail) quality rows in
        ONE transaction (the per-cycle bookkeeping path)."""
        if not rows:
            return
        ts = ts or int(time.time() * 1000)
        with self._write_txn():
            self.conn.executemany(
                "INSERT INTO data_quality VALUES (?,?,?,?,?)",
                [(ts, c, m, v, d) for c, m, v, d in rows])

    def save_health(self, source: str, status: str, detail: str = "",
                    ts: Optional[int] = None) -> None:
        ts = ts or int(time.time() * 1000)
        with self._write_txn():
            self.conn.execute(
                "INSERT INTO collector_health VALUES (?,?,?,?)", (ts, source, status, detail))

    # --- reporting queries ---
    def _table_exists(self, table: str) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table,)).fetchone() is not None

    def mapping_coverage(self, exchange: Optional[str] = None) -> dict[str, float]:
        """Coverage of the LATEST mapping run per exchange (S2.1: older
        runs no longer dilute the average)."""
        if not self._table_exists("symbol_mapping"):
            return {}
        sql = (
            "SELECT m.exchange, "
            "AVG(CASE WHEN m.status='mapped' THEN 1.0 ELSE 0.0 END) "
            "FROM symbol_mapping m "
            "JOIN (SELECT exchange, MAX(created_ts) AS latest "
            "      FROM symbol_mapping GROUP BY exchange) t "
            "  ON t.exchange = m.exchange AND m.created_ts = t.latest ")
        if exchange:
            rows = self.conn.execute(
                sql + "WHERE m.exchange=? GROUP BY m.exchange",
                (exchange,)).fetchall()
        else:
            rows = self.conn.execute(
                sql + "GROUP BY m.exchange").fetchall()
        return {ex: float(cov) for ex, cov in rows}

    def unmapped_symbols(self, exchange: Optional[str] = None) -> list[tuple]:
        """Unmapped symbols from the latest mapping run per exchange."""
        if not self._table_exists("symbol_mapping"):
            return []
        base = (
            "FROM symbol_mapping m "
            "JOIN (SELECT exchange, MAX(created_ts) AS latest "
            "      FROM symbol_mapping GROUP BY exchange) t "
            "  ON t.exchange = m.exchange AND m.created_ts = t.latest "
            "WHERE m.status='unmapped' ")
        if exchange:
            return self.conn.execute(
                "SELECT m.lbank_symbol, m.reason " + base
                + "AND m.exchange=? ORDER BY m.lbank_symbol",
                (exchange,)).fetchall()
        return self.conn.execute(
            "SELECT m.exchange, m.lbank_symbol, m.reason " + base
            + "ORDER BY m.exchange, m.lbank_symbol").fetchall()

    def data_quality_summary(self) -> list[tuple]:
        if not self._table_exists("data_quality"):
            return []
        return self.conn.execute(
            "SELECT component, metric, COUNT(*), AVG(value), MIN(value), MAX(value) "
            "FROM data_quality GROUP BY component, metric ORDER BY component, metric"
        ).fetchall()

    def snapshots_per_symbol(self, table: str) -> list[tuple[str, int]]:
        assert table in ("lbank_market", "lbank_orderbook")
        if not self._table_exists(table):
            return []
        cols = [r[1] for r in self.conn.execute(
            f"PRAGMA table_info({table})").fetchall()]
        where = ("WHERE is_valid=1"
                 if table == "lbank_orderbook" and "is_valid" in cols else "")
        return self.conn.execute(
            f"SELECT symbol, COUNT(*) FROM {table} {where} "
            "GROUP BY symbol ORDER BY symbol"
        ).fetchall()

    def time_span_ms(self, table: str = "lbank_market") -> tuple[int, int] | None:
        assert table in ("lbank_market", "lbank_orderbook", "lbank_funding")
        if not self._table_exists(table):
            return None
        row = self.conn.execute(
            f"SELECT MIN(ts), MAX(ts) FROM {table}").fetchone()
        if row and row[0] is not None and row[1] is not None:
            return int(row[0]), int(row[1])
        return None

    def row_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for table in ("lbank_symbols", "lbank_market", "lbank_orderbook",
                      "lbank_funding", "ext_oi", "ext_funding", "symbol_mapping",
                      "divergence_events", "data_quality", "collector_health"):
            out[table] = (self.conn.execute(
                f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                if self._table_exists(table) else 0)
        return out
