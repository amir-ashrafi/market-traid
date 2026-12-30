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

from data.categories import classify
from data.sqlite_lock import (DEFAULT_LOCK_MAX_WAIT_S, begin_immediate,
                              commit_with_retry,
                              retry_locked, rollback_quietly)
from data.external.mapping import normalize_symbol
from data.models import (
    ExtFundingPoint, ExtOIPoint, MappingRecord, MarketSnapshot,
    OrderBookLevel, OrderBookSnapshot, SymbolHistoryRecord, SymbolInfo,
)

EXTERNAL_LABEL = "external reference — NOT LBank data"


SCHEMA = """
CREATE TABLE IF NOT EXISTS lbank_symbols (
    ts INTEGER, symbol TEXT PRIMARY KEY, base TEXT, price_tick REAL,
    volume_tick REAL, min_order_volume REAL, max_order_volume REAL,
    min_order_cost REAL, max_leverage REAL,
    price_limit_upper REAL, price_limit_lower REAL,
    need_suspend INTEGER DEFAULT 0, is_present INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS symbol_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL, valid_from_ts INTEGER NOT NULL,
    observed_ts INTEGER NOT NULL, base TEXT, category TEXT,
    multiplier REAL NOT NULL DEFAULT 1.0, price_tick REAL,
    volume_tick REAL, min_order_volume REAL, max_order_volume REAL,
    min_order_cost REAL, max_leverage REAL,
    price_limit_upper REAL, price_limit_lower REAL,
    need_suspend INTEGER DEFAULT 0, instrument_status TEXT,
    present INTEGER NOT NULL DEFAULT 1,
    quality TEXT NOT NULL DEFAULT 'observed',
    source TEXT NOT NULL DEFAULT 'instrument'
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
    def __init__(self, path: Path | str, read_only: bool = False,
                 lock_max_wait_s: float = DEFAULT_LOCK_MAX_WAIT_S) -> None:
        """read_only=True (report.py, S2.1): opens the DB via a mode=ro URI
        + PRAGMA query_only, creates nothing, runs NO schema/migrations,
        and every write path raises. The file must already exist."""
        self.path = Path(path)
        self.read_only = read_only
        # Bounded wait/retry budget when another process (retention
        # aggregation) holds the WAL write lock. Writes must survive
        # transient contention instead of killing the collector loop.
        self.lock_max_wait_s = lock_max_wait_s
        self._txn_depth = 0
        self._pending_funding_cache: list[tuple] = []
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
        # Keep the WAL small so crash/restart recovery (which scans the
        # WAL to rebuild its index before the first query can run) stays
        # fast on a multi-GB DB; the collector also checkpoints PASSIVE
        # periodically. cache_size is KiB when negative (32 MiB here).
        self.conn.execute("PRAGMA wal_autocheckpoint=256")
        self.conn.execute("PRAGMA journal_size_limit=16777216")
        self.conn.execute("PRAGMA cache_size=-32768")
        # Schema setup/migrations write; on a collector restart they can
        # collide with a running aggregation. All steps are idempotent,
        # so retry the whole setup on lock contention (rollback first)
        # instead of dying before the loops even start.
        def _setup_schema() -> None:
            try:
                self.conn.executescript(SCHEMA)
                self._migrate_orderbook_is_valid()
                self._migrate_symbols_need_suspend()
                self._migrate_symbol_history()
                self._migrate_timestamp_columns()
                self._migrate_external_metadata()
                self._create_s2_indexes_and_views()
                # S4.1 aggregate/retention tables (created empty; building
                # aggregates and pruning stay explicit via retention.py).
                from data.retention import ensure_schema as _ensure_retention
                _ensure_retention(self.conn)
                self.conn.commit()
            except BaseException:
                rollback_quietly(self.conn)
                raise
        retry_locked(_setup_schema, what="storage schema setup",
                     max_wait_s=self.lock_max_wait_s)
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

    def _migrate_symbol_history(self) -> None:
        """S2.2: append-only symbol_history + current-universe presence.

        Existing lbank_symbols rows are seeded into history once per symbol
        with quality='legacy_seed_unknown_start' and valid_from taken from
        the stored symbol ts (conservative: metadata is real, its true
        start is unknown). Nothing is deleted or rewritten."""
        cols = [r[1] for r in self.conn.execute(
            "PRAGMA table_info(lbank_symbols)").fetchall()]
        if "is_present" not in cols:
            self.conn.execute(
                "ALTER TABLE lbank_symbols "
                "ADD COLUMN is_present INTEGER NOT NULL DEFAULT 1")
        # SCHEMA creates symbol_history for new DBs; this also covers a
        # pre-S2.2 DB where executescript has just created it empty.
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS symbol_history ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, "
            "valid_from_ts INTEGER NOT NULL, observed_ts INTEGER NOT NULL, "
            "base TEXT, category TEXT, multiplier REAL NOT NULL DEFAULT 1.0, "
            "price_tick REAL, volume_tick REAL, min_order_volume REAL, "
            "max_order_volume REAL, min_order_cost REAL, max_leverage REAL, "
            "price_limit_upper REAL, price_limit_lower REAL, "
            "need_suspend INTEGER DEFAULT 0, instrument_status TEXT, "
            "present INTEGER NOT NULL DEFAULT 1, "
            "quality TEXT NOT NULL DEFAULT 'observed', "
            "source TEXT NOT NULL DEFAULT 'instrument')")
        # Loose index scan, not SELECT DISTINCT: history can hold
        # millions of rows after months of refreshes (see
        # _latest_symbol_history), and this runs on every startup.
        known = {r[0] for r in self.conn.execute(
            "WITH RECURSIVE syms(symbol) AS ("
            "  SELECT MIN(symbol) FROM symbol_history"
            "  UNION ALL"
            "  SELECT (SELECT MIN(symbol) FROM symbol_history"
            "          WHERE symbol > syms.symbol)"
            "  FROM syms WHERE symbol IS NOT NULL"
            ") SELECT symbol FROM syms WHERE symbol IS NOT NULL")}
        now_ms = int(time.time() * 1000)
        seed_rows = []
        for row in self.conn.execute(
                "SELECT ts, symbol, base, price_tick, volume_tick, "
                "min_order_volume, max_order_volume, min_order_cost, "
                "max_leverage, price_limit_upper, price_limit_lower, "
                "COALESCE(need_suspend, 0), COALESCE(is_present, 1) "
                "FROM lbank_symbols"):
            (ts, symbol, base, price_tick, volume_tick, min_vol, max_vol,
             min_cost, max_lev, limit_up, limit_down, need_suspend,
             is_present) = row
            if symbol in known:
                continue
            valid_from = int(ts) if ts else now_ms
            _base, multiplier = normalize_symbol(symbol)
            seed_rows.append((
                symbol, valid_from, valid_from, base,
                classify(symbol), multiplier, price_tick, volume_tick,
                min_vol, max_vol, min_cost, max_lev, limit_up, limit_down,
                need_suspend, None, int(is_present),
                "legacy_seed_unknown_start", "legacy_seed"))
        if seed_rows:
            self.conn.executemany(
                "INSERT INTO symbol_history (symbol, valid_from_ts, "
                "observed_ts, base, category, multiplier, price_tick, "
                "volume_tick, min_order_volume, max_order_volume, "
                "min_order_cost, max_leverage, price_limit_upper, "
                "price_limit_lower, need_suspend, instrument_status, "
                "present, quality, source) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", seed_rows)

    # Predicate identifying a sanity-invalid book row. The partial index
    # below uses the identical predicate so the migration UPDATE touches
    # only invalid rows instead of scanning the whole (payload-carrying)
    # orderbook table on every startup.
    _INVALID_BOOK_PREDICATE = (
        "is_valid=1 AND (best_bid IS NULL OR best_ask IS NULL "
        "OR best_bid<=0 OR best_ask<=0 OR best_bid>=best_ask)")

    def _migrate_orderbook_is_valid(self) -> None:
        """One-time migration for DBs created before the order-book parsing
        bug was found: add is_valid and mark legacy rows with NULL/sane-check
        violations as invalid (is_valid=0). Rows are NEVER deleted.

        The UPDATE runs on every startup (a crash between ADD COLUMN and
        UPDATE must still converge), but through a partial index over
        exactly the invalid rows: on a healthy DB it matches zero rows
        and costs an index probe, not a full table scan. Building that
        index scans the table once, on the first startup after upgrade —
        the same scan the old unconditional UPDATE did every startup.
        Already-invalid rows (is_valid=0) are never rewritten."""
        cols = [r[1] for r in self.conn.execute(
            "PRAGMA table_info(lbank_orderbook)").fetchall()]
        if "is_valid" not in cols:
            self.conn.execute(
                "ALTER TABLE lbank_orderbook "
                "ADD COLUMN is_valid INTEGER NOT NULL DEFAULT 1")
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_lbank_orderbook_invalid "
            f"ON lbank_orderbook(is_valid) WHERE {self._INVALID_BOOK_PREDICATE}")
        self.conn.execute(
            "UPDATE lbank_orderbook SET is_valid=0 "
            f"WHERE {self._INVALID_BOOK_PREDICATE}")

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
        CREATE INDEX IF NOT EXISTS idx_lbank_orderbook_valid_symbol_recv
            ON lbank_orderbook(symbol, recv_ts DESC)
            WHERE is_valid=1 AND ts_quality='recv' AND recv_ts IS NOT NULL;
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
        CREATE INDEX IF NOT EXISTS idx_symbol_history_symbol_valid
            ON symbol_history(symbol, valid_from_ts DESC, id DESC);
        CREATE INDEX IF NOT EXISTS idx_symbol_history_valid
            ON symbol_history(valid_from_ts);
        CREATE TRIGGER IF NOT EXISTS symbol_history_no_update
        BEFORE UPDATE ON symbol_history
        BEGIN
            SELECT RAISE(ABORT, 'symbol_history is append-only');
        END;
        CREATE TRIGGER IF NOT EXISTS symbol_history_no_delete
        BEFORE DELETE ON symbol_history
        BEGIN
            SELECT RAISE(ABORT, 'symbol_history is append-only');
        END;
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
            # BEGIN IMMEDIATE: take the write lock BEFORE any read in
            # the body. A deferred transaction that reads first cannot
            # upgrade its WAL snapshot once aggregation commits, and
            # fails with "database is locked" despite busy_timeout.
            # Bounded retry rides out the other writer's short chunk.
            begin_immediate(self.conn, what="storage write",
                            max_wait_s=self.lock_max_wait_s)
        # else: a raw conn.execute() already opened a transaction; join it
        # and commit everything together at the outermost exit
        self._txn_depth = 1
        try:
            yield
        except BaseException:
            rollback_quietly(self.conn)
            self._pending_funding_cache.clear()
            raise
        else:
            try:
                commit_with_retry(self.conn, what="storage write",
                                  max_wait_s=self.lock_max_wait_s)
            except BaseException:
                rollback_quietly(self.conn)
                self._pending_funding_cache.clear()
                raise
            for symbol, ts_ms, rate, next_fee in \
                    self._pending_funding_cache:
                self._funding_cache[symbol] = (ts_ms, rate, next_fee)
            self._pending_funding_cache.clear()
        finally:
            self._txn_depth = 0

    def transaction(self) -> contextlib.AbstractContextManager[None]:
        """Public handle so the collector can wrap a whole cycle's writes
        (market rows + quality metrics) in a single transaction."""
        return self._write_txn()

    def checkpoint_passive(self) -> None:
        """Best-effort WAL checkpoint: copies committed frames into the
        main DB file without blocking readers/writers, keeping the WAL
        (and therefore restart recovery time) bounded. Never raises."""
        if self.read_only:
            return
        try:
            self.conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        except Exception:  # noqa: BLE001 - checkpoint is housekeeping
            pass

    def close(self) -> None:
        self.conn.close()

    # --- LBank data ---
    @staticmethod
    def _history_values(
            s: SymbolInfo, category_overrides: str = "") -> tuple:
        """Comparable metadata tuple for change detection/history rows."""
        _base, multiplier = normalize_symbol(s.symbol)
        return (
            s.base,
            s.category or classify(s.symbol, category_overrides),
            s.multiplier if s.multiplier and s.multiplier != 1.0 else multiplier,
            s.price_tick, s.volume_tick, s.min_order_volume,
            s.max_order_volume, s.min_order_cost, s.max_leverage,
            s.price_limit_upper, s.price_limit_lower, int(s.need_suspend),
            s.instrument_status, 1,
        )

    def _latest_symbol_history(self) -> dict[str, tuple]:
        """Latest history metadata tuple per symbol (bounded by symbols).

        Loose index scan (skip-scan) over
        idx_symbol_history_symbol_valid (symbol, valid_from_ts DESC,
        id DESC): jump symbol to symbol and read each symbol's newest
        row from the index endpoint. A GROUP BY over symbol_history
        scans every history row, and history grows by one row per
        symbol per refresh whenever price limits move — after months
        that scan would dominate every symbol refresh. Latest means
        max valid_from_ts, ties broken by max id, exactly as before."""
        if not self._table_exists("symbol_history"):
            return {}
        rows = self.conn.execute(
            "WITH RECURSIVE syms(symbol) AS ("
            "  SELECT MIN(symbol) FROM symbol_history"
            "  UNION ALL"
            "  SELECT (SELECT MIN(symbol) FROM symbol_history"
            "          WHERE symbol > syms.symbol)"
            "  FROM syms WHERE symbol IS NOT NULL"
            ") "
            "SELECT h.symbol, h.base, h.category, h.multiplier, "
            "h.price_tick, h.volume_tick, h.min_order_volume, "
            "h.max_order_volume, h.min_order_cost, h.max_leverage, "
            "h.price_limit_upper, h.price_limit_lower, h.need_suspend, "
            "h.instrument_status, h.present FROM syms "
            "JOIN symbol_history h ON h.id = ("
            "  SELECT id FROM symbol_history"
            "  WHERE symbol = syms.symbol"
            "  ORDER BY valid_from_ts DESC, id DESC LIMIT 1) "
            "WHERE syms.symbol IS NOT NULL").fetchall()
        return {r[0]: tuple(r[1:]) for r in rows}

    def save_symbols(
            self, symbols: Iterable[SymbolInfo],
            ts: Optional[int] = None,
            category_overrides: str = "",
            complete_universe: bool = True) -> dict[str, int]:
        """Persist the current instrument universe + append history.

        ``lbank_symbols`` remains the latest-known snapshot for existing
        readers (with is_present marking disappearances), while every
        metadata change, first appearance, disappearance, and reappearance
        appends one immutable ``symbol_history`` row. Unchanged refreshes
        append nothing. Returns history/current/absent counts."""
        ts = int(ts or int(time.time() * 1000))
        symbol_list = list(symbols)
        # Last duplicate wins, deterministically, if an upstream payload
        # ever repeats a symbol.
        by_symbol = {s.symbol: s for s in symbol_list}
        symbol_list = list(by_symbol.values())
        latest = self._latest_symbol_history()
        history_rows: list[tuple] = []
        current_rows: list[tuple] = []
        for s in symbol_list:
            values = self._history_values(s, category_overrides)
            current_rows.append((
                ts, s.symbol, s.base, s.price_tick, s.volume_tick,
                s.min_order_volume, s.max_order_volume, s.min_order_cost,
                s.max_leverage, s.price_limit_upper, s.price_limit_lower,
                int(s.need_suspend), 1))
            if latest.get(s.symbol) != values:
                history_rows.append((
                    s.symbol, ts, ts, *values, "observed", "instrument"))
        absent = 0
        if complete_universe:
            present = set(by_symbol)
            for symbol, values in latest.items():
                if symbol in present or not values[-1]:
                    continue
                absent_values = (*values[:-1], 0)
                history_rows.append((
                    symbol, ts, ts, *absent_values,
                    "observed", "instrument"))
                absent += 1
        with self._write_txn():
            self.conn.executemany(
                "INSERT INTO lbank_symbols "
                "(ts, symbol, base, price_tick, volume_tick, min_order_volume, "
                " max_order_volume, min_order_cost, max_leverage, "
                " price_limit_upper, price_limit_lower, need_suspend, "
                " is_present) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(symbol) DO UPDATE SET "
                "ts=excluded.ts, base=excluded.base, "
                "price_tick=excluded.price_tick, "
                "volume_tick=excluded.volume_tick, "
                "min_order_volume=excluded.min_order_volume, "
                "max_order_volume=excluded.max_order_volume, "
                "min_order_cost=excluded.min_order_cost, "
                "max_leverage=excluded.max_leverage, "
                "price_limit_upper=excluded.price_limit_upper, "
                "price_limit_lower=excluded.price_limit_lower, "
                "need_suspend=excluded.need_suspend, is_present=1",
                current_rows)
            if absent:
                self.conn.executemany(
                    "UPDATE lbank_symbols SET is_present=0 WHERE symbol=?",
                    [(r[0],) for r in history_rows if r[-3] == 0])
            if history_rows:
                self.conn.executemany(
                    "INSERT INTO symbol_history (symbol, valid_from_ts, "
                    "observed_ts, base, category, multiplier, price_tick, "
                    "volume_tick, min_order_volume, max_order_volume, "
                    "min_order_cost, max_leverage, price_limit_upper, "
                    "price_limit_lower, need_suspend, instrument_status, "
                    "present, quality, source) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    history_rows)
        return {"history_rows": len(history_rows),
                "current_symbols": len(symbol_list),
                "absent_symbols": absent}

    @staticmethod
    def _row_to_history(row: Sequence) -> SymbolHistoryRecord:
        return SymbolHistoryRecord(
            symbol=row[0], valid_from_ts_ms=int(row[1]),
            observed_ts_ms=int(row[2]), base=row[3] or "",
            category=row[4], multiplier=float(row[5] or 1.0),
            price_tick=float(row[6] or 0.0),
            volume_tick=float(row[7] or 0.0),
            min_order_volume=float(row[8] or 0.0),
            max_order_volume=float(row[9] or 0.0),
            min_order_cost=float(row[10] or 0.0),
            max_leverage=float(row[11] or 0.0),
            price_limit_upper=float(row[12] or 0.0),
            price_limit_lower=float(row[13] or 0.0),
            need_suspend=int(row[14] or 0),
            instrument_status=row[15], present=bool(row[16]),
            quality=row[17] or "observed", source=row[18] or "instrument")

    _HISTORY_COLS = (
        "symbol, valid_from_ts, observed_ts, base, category, multiplier, "
        "price_tick, volume_tick, min_order_volume, max_order_volume, "
        "min_order_cost, max_leverage, price_limit_upper, "
        "price_limit_lower, need_suspend, instrument_status, present, "
        "quality, source")

    def symbol_history_as_of(
            self, symbol: str, as_of_ts_ms: int
    ) -> Optional[SymbolHistoryRecord]:
        """Point-in-time metadata: latest version observed at/before
        ``as_of_ts_ms``. Future versions are never returned."""
        if not self._table_exists("symbol_history"):
            return None
        row = self.conn.execute(
            f"SELECT {self._HISTORY_COLS} FROM symbol_history "
            "WHERE symbol=? AND valid_from_ts<=? "
            "ORDER BY valid_from_ts DESC, id DESC LIMIT 1",
            (symbol, int(as_of_ts_ms))).fetchone()
        return self._row_to_history(row) if row else None

    def symbols_as_of(
            self, as_of_ts_ms: int, present_only: bool = True
    ) -> list[SymbolHistoryRecord]:
        """Point-in-time universe at ``as_of_ts_ms`` (no look-ahead)."""
        if not self._table_exists("symbol_history"):
            return []
        rows = self.conn.execute(
            f"SELECT {self._HISTORY_COLS} FROM symbol_history h "
            "WHERE h.valid_from_ts<=? AND h.id = ("
            "  SELECT id FROM symbol_history "
            "  WHERE symbol=h.symbol AND valid_from_ts<=? "
            "  ORDER BY valid_from_ts DESC, id DESC LIMIT 1) "
            "ORDER BY h.symbol",
            (int(as_of_ts_ms), int(as_of_ts_ms))).fetchall()
        records = [self._row_to_history(r) for r in rows]
        return [r for r in records if r.present] if present_only else records

    def symbol_history_coverage(self) -> dict[str, object]:
        """Coverage summary for report/dashboard (read-only safe)."""
        out: dict[str, object] = {
            "rows": 0, "symbols": 0, "present": 0, "absent": 0,
            "first_valid_from_ts": None, "last_valid_from_ts": None,
            "quality": {},
        }
        if not self._table_exists("symbol_history"):
            return out
        rows, symbols, first, last = self.conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT symbol), "
            "MIN(valid_from_ts), MAX(valid_from_ts) "
            "FROM symbol_history").fetchone()
        latest = self._latest_symbol_history()
        out.update(
            rows=int(rows or 0), symbols=int(symbols or 0),
            present=sum(1 for v in latest.values() if v[-1]),
            absent=sum(1 for v in latest.values() if not v[-1]),
            first_valid_from_ts=first, last_valid_from_ts=last,
            quality={q: int(n) for q, n in self.conn.execute(
                "SELECT quality, COUNT(*) FROM symbol_history "
                "GROUP BY quality ORDER BY quality")},
        )
        return out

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
        funding_cache_updates: list[tuple] = []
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
                # Cache is updated only after the write commits: if the
                # insert ultimately fails (lock budget exhausted), the
                # funding row must be retried next cycle, not forgotten.
                funding_cache_updates.append(
                    (s.symbol, s.ts_ms, s.funding_rate,
                     s.next_fee_time_ms))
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
        # Applied by _write_txn only after the outermost commit.
        self._pending_funding_cache.extend(funding_cache_updates)
        if self._txn_depth == 0:
            for symbol, ts_ms, rate, next_fee in \
                    self._pending_funding_cache:
                self._funding_cache[symbol] = (ts_ms, rate, next_fee)
            self._pending_funding_cache.clear()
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

    def latest_book_analytics(
            self, now_ms: Optional[int] = None,
            stale_after_s: float = 90.0, limit: int = 1000) -> list:
        """Latest valid recv-stamped book analytics per symbol.

        Legacy request-start books are excluded; stale books are returned
        with ``stale=True`` rather than hidden or treated as fresh."""
        from data.book_analytics import analyze_orderbook

        if not self._table_exists("lbank_orderbook"):
            return []
        cols = [r[1] for r in self.conn.execute(
            "PRAGMA table_info(lbank_orderbook)").fetchall()]
        if "recv_ts" not in cols or "ts_quality" not in cols:
            return []
        now_ms = int(now_ms or int(time.time() * 1000))
        rows = self.conn.execute(
            "SELECT symbol, ts, depth, payload, request_ts, recv_ts, "
            "ts_quality FROM lbank_orderbook o "
            "WHERE is_valid=1 AND ts_quality='recv' AND recv_ts IS NOT NULL "
            "AND o.rowid = (SELECT rowid FROM lbank_orderbook "
            "               WHERE symbol=o.symbol AND is_valid=1 "
            "                 AND ts_quality='recv' "
            "                 AND recv_ts IS NOT NULL "
            "               ORDER BY recv_ts DESC, rowid DESC LIMIT 1) "
            "ORDER BY symbol LIMIT ?", (int(limit),)).fetchall()
        out = []
        for symbol, ts, depth, payload, request_ts, recv_ts, quality in rows:
            try:
                data = json.loads(payload or "{}")
            except (TypeError, ValueError):
                continue

            def levels(side: object) -> tuple[OrderBookLevel, ...]:
                parsed = []
                for lv in side if isinstance(side, list) else []:
                    if isinstance(lv, (list, tuple)) and len(lv) >= 2:
                        parsed.append(OrderBookLevel(
                            price=float(lv[0]), volume=float(lv[1]),
                            orders=lv[2] if len(lv) > 2 else None))
                return tuple(parsed)

            snap = OrderBookSnapshot(
                symbol=symbol, ts_ms=int(ts), depth=int(depth or 0),
                bids=levels(data.get("bids")), asks=levels(data.get("asks")),
                request_ts_ms=request_ts, recv_ts_ms=int(recv_ts),
                ts_quality=quality)
            analytics = analyze_orderbook(snap, now_ms, stale_after_s)
            if analytics is not None:
                out.append(analytics)
        return out

    def book_age_distribution(
            self, now_ms: Optional[int] = None,
            stale_after_s: float = 90.0) -> dict[str, object]:
        """Latest-book age/cadence distribution across symbols.

        Cadence is the interval between the two latest valid recv-stamped
        books per symbol. Symbols whose latest book is legacy-only are
        counted as unknown/stale, never fresh."""
        now_ms = int(now_ms or int(time.time() * 1000))
        out: dict[str, object] = {
            "symbols": 0, "fresh": 0, "stale": 0, "unknown": 0,
            "age_median_s": None, "age_p90_s": None, "age_max_s": None,
            "cadence_median_s": None, "cadence_p90_s": None,
            "cadence_max_s": None, "stale_after_s": stale_after_s,
        }
        if not self._table_exists("lbank_orderbook"):
            return out
        cols = [r[1] for r in self.conn.execute(
            "PRAGMA table_info(lbank_orderbook)").fetchall()]
        valid_cond = "is_valid=1" if "is_valid" in cols else "1=1"
        symbols = [r[0] for r in self.conn.execute(
            f"SELECT DISTINCT symbol FROM lbank_orderbook WHERE {valid_cond}")]
        ages: list[float] = []
        cadences: list[float] = []
        unknown = 0
        if "recv_ts" in cols and "ts_quality" in cols:
            latest: dict[str, list[int]] = {}
            for symbol, recv_ts in self.conn.execute(
                    "SELECT symbol, recv_ts FROM ("
                    "  SELECT symbol, recv_ts, ROW_NUMBER() OVER ("
                    "    PARTITION BY symbol ORDER BY recv_ts DESC, rowid DESC"
                    "  ) AS rn FROM lbank_orderbook "
                    f"  WHERE {valid_cond} AND ts_quality='recv' "
                    "    AND recv_ts IS NOT NULL"
                    ") WHERE rn<=2"):
                latest.setdefault(symbol, []).append(int(recv_ts))
            for symbol in symbols:
                stamps = sorted(latest.get(symbol, []), reverse=True)
                if not stamps:
                    unknown += 1
                    continue
                ages.append(max(0.0, (now_ms - stamps[0]) / 1000.0))
                if len(stamps) > 1 and stamps[0] > stamps[1]:
                    cadences.append((stamps[0] - stamps[1]) / 1000.0)
        else:
            unknown = len(symbols)

        def pct(values: list[float], q: float) -> Optional[float]:
            if not values:
                return None
            ordered = sorted(values)
            idx = min(len(ordered) - 1,
                      max(0, int(round(q * (len(ordered) - 1)))))
            return ordered[idx]

        fresh = sum(1 for age in ages if age <= stale_after_s)
        out.update(
            symbols=len(symbols), fresh=fresh,
            stale=(len(ages) - fresh) + unknown, unknown=unknown,
            age_median_s=pct(ages, 0.5), age_p90_s=pct(ages, 0.9),
            age_max_s=max(ages) if ages else None,
            cadence_median_s=pct(cadences, 0.5),
            cadence_p90_s=pct(cadences, 0.9),
            cadence_max_s=max(cadences) if cadences else None,
        )
        return out

    def compact_orderbook(self, before_ts_ms: int) -> int:
        """DEPRECATED low-level delete (pre-S4.1). The collector no
        longer calls this: pruning must go through data.retention
        (verified aggregates, protected windows, dry-run default)."""
        with self._write_txn():
            before = self.conn.total_changes
            self.conn.execute(
                "DELETE FROM lbank_orderbook WHERE ts < ?", (before_ts_ms,))
        return self.conn.total_changes - before

    def downsample_table(self, table: str, before_ts_ms: int) -> int:
        """DEPRECATED low-level downsample (pre-S4.1). The collector no
        longer calls this; see compact_orderbook note."""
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
                        "lbank_symbols", "symbol_history", "ext_oi",
                        "ext_funding", "market_bars_1m", "market_bars_5m",
                        "book_agg_1m", "ext_oi_agg_1m",
                        "protected_event_windows", "aggregation_coverage",
                        "retention_runs"):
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
        for table in ("lbank_symbols", "symbol_history", "lbank_market",
                      "lbank_orderbook",
                      "lbank_funding", "ext_oi", "ext_funding", "symbol_mapping",
                      "divergence_events", "data_quality", "collector_health",
                      "market_bars_1m", "market_bars_5m", "book_agg_1m",
                      "ext_oi_agg_1m", "protected_event_windows",
                      "aggregation_coverage", "retention_runs"):
            out[table] = (self.conn.execute(
                f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                if self._table_exists(table) else 0)
        return out
