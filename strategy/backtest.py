"""S4 backtest + calibration runner (offline replay; nothing executes).

Replays stored recv-stamped events through the IDENTICAL S3 engine
path (strategy.replay.replay_ordered_events), streaming from SQLite
so memory stays O(batch + open positions), never O(history) rescans.

Honesty invariants:
- Decisions use recv_ts only. Legacy request-start rows are EXCLUDED
  by default; they enter only with an explicit conservative lag flag
  (``include_legacy_lag_ms``) that is recorded in the assumptions.
- Symbol metadata/categories come from append-only ``symbol_history``
  as-of each event time (no look-ahead, no survivorship erasure:
  symbols that later disappear still trade while present).
- Every signal is kept: approved, vetoed, cost-rejected, losing.
  Metrics are net of modeled fees/slippage/funding. Fee/slippage/
  funding multipliers are labeled ASSUMPTIONS, with sensitivity runs.
- Calibration fits on the train split only and is evaluated on
  validation/test. Calibrated probabilities are stored separately;
  raw rule_score is never overwritten.
- Tiny samples are flagged; this module refuses to dress them up as
  evidence of edge. Until real collected data exists, results are
  synthetic-validation only.
"""
from __future__ import annotations

import bisect
import csv
import heapq
import json
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Sequence

from config.settings import Settings
from data.categories import classify
from data.models import (ExtOIPoint, MarketSnapshot, OrderBookLevel,
                         OrderBookSnapshot)
from strategy.calibration import (CalibrationSample, evaluate_calibration,
                                  fit_isotonic, fit_platt)
from strategy.metrics import TradeRecord, compute_metrics, equity_curve, \
    trade_record
from strategy.replay import Event, event_symbol, event_ts_ms, \
    replay_ordered_events
from strategy.store import SignalsStore

DAY_MS = 86_400_000


def parse_ts_ms(value: str) -> int:
    """Parse epoch ms, epoch s, or ISO-8601 (UTC assumed if naive)."""
    text = value.strip()
    try:
        num = float(text)
    except ValueError:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    # Heuristic: < 1e11 is epoch seconds, otherwise epoch ms.
    return int(num * 1000) if abs(num) < 1e11 else int(num)


@dataclass(frozen=True)
class BacktestConfig:
    run_id: str = "backtest"
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None
    symbols: tuple[str, ...] = ()          # empty = all
    categories: tuple[str, ...] = ()       # empty = all
    equity_usd: Optional[float] = None     # default: settings shadow equity
    risk_pct: Optional[float] = None       # default: settings shadow risk
    fee_mult: float = 1.0                  # ASSUMPTION multiplier
    slippage_mult: float = 1.0             # ASSUMPTION multiplier
    funding_mult: float = 1.0              # ASSUMPTION multiplier
    include_legacy_lag_ms: Optional[int] = None  # None = exclude legacy
    min_trades: Optional[int] = None
    embargo_s: Optional[float] = None
    calibration_methods: tuple[str, ...] = ("platt", "isotonic")
    walk_forward_folds: int = 0            # 0 = only train/val/test split
    signals_db_path: Optional[str] = None  # persist signals+results here
    settings_overrides: dict = field(default_factory=dict)

    def assumptions(self, settings: Settings) -> dict:
        return {
            "run_id": self.run_id,
            "start_ms": self.start_ms, "end_ms": self.end_ms,
            "symbols": list(self.symbols),
            "categories": list(self.categories),
            "equity_usd": self.equity_usd or settings.shadow_equity_usd,
            "risk_pct": self.risk_pct or settings.shadow_risk_pct,
            "fee_mult_ASSUMPTION": self.fee_mult,
            "slippage_mult_ASSUMPTION": self.slippage_mult,
            "funding_mult_ASSUMPTION": self.funding_mult,
            "taker_fee_rate_ASSUMPTION_unconfirmed_tier":
                settings.shadow_taker_fee_rate * self.fee_mult,
            "slippage_bps_ASSUMPTION":
                settings.shadow_slippage_bps * self.slippage_mult,
            "legacy_rows": (
                "excluded (recv_ts only)" if
                self.include_legacy_lag_ms is None else
                f"included with conservative lag "
                f"{self.include_legacy_lag_ms}ms after request start"),
            "settings_overrides": dict(self.settings_overrides),
            "execution": "none — shadow replay only, nothing executes",
        }


@dataclass(frozen=True)
class Split:
    name: str
    start_ms: int
    end_ms: int

    def contains(self, ts_ms: Optional[int]) -> bool:
        return ts_ms is not None and self.start_ms <= ts_ms < self.end_ms

    def as_dict(self) -> dict:
        return {"name": self.name, "start_ms": self.start_ms,
                "end_ms": self.end_ms}


def make_splits(start_ms: int, end_ms: int, embargo_ms: int,
                fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
                ) -> list[Split]:
    """Train/validation/test by time with an embargo gap between
    splits so labels (timeout-bounded) cannot leak across."""
    if end_ms <= start_ms:
        return []
    embargo_ms = max(0, embargo_ms)
    usable = (end_ms - start_ms) - 2 * embargo_ms
    if usable <= 0:
        return [Split("train", start_ms, end_ms)]
    total = sum(fractions)
    train_len = int(usable * fractions[0] / total)
    val_len = int(usable * fractions[1] / total)
    train_end = start_ms + train_len
    val_start = train_end + embargo_ms
    val_end = val_start + val_len
    test_start = val_end + embargo_ms
    return [Split("train", start_ms, train_end),
            Split("validation", val_start, val_end),
            Split("test", test_start, end_ms)]


def walk_forward_folds(start_ms: int, end_ms: int, folds: int,
                       embargo_ms: int) -> list[dict]:
    """Expanding-window folds: train grows, validation/test roll
    forward, embargo separates every boundary."""
    if folds < 1 or end_ms <= start_ms:
        return []
    # Initial train = 2 chunks, then each fold adds val+test chunks.
    chunks = folds + 3
    chunk = (end_ms - start_ms) // chunks
    if chunk <= embargo_ms:
        return []
    out = []
    for i in range(folds):
        train_end = start_ms + chunk * (2 + i)
        val_start = train_end + embargo_ms
        val_end = start_ms + chunk * (3 + i)
        test_start = val_end + embargo_ms
        test_end = min(end_ms, start_ms + chunk * (4 + i))
        if test_start >= test_end:
            break
        out.append({
            "fold": i,
            "train": Split("train", start_ms, train_end),
            "validation": Split("validation", val_start, val_end),
            "test": Split("test", test_start, test_end),
        })
    return out


# ------------------------------------------------------- symbol history
@dataclass(frozen=True)
class HistoryVersion:
    symbol: str
    valid_from_ms: int
    category: Optional[str]
    present: bool
    quality: str


class HistoryTimeline:
    """Point-in-time symbol metadata from append-only symbol_history.

    Versions are consumed in valid_from order as replay time advances;
    a version is never applied before its valid_from (no look-ahead).
    """

    def __init__(self, versions: Sequence[HistoryVersion]) -> None:
        self.versions = sorted(
            versions, key=lambda v: (v.valid_from_ms, v.symbol))
        self._idx = 0
        self.current: dict[str, HistoryVersion] = {}
        self._by_symbol: dict[str, tuple[list[int], list[HistoryVersion]]] = {}
        grouped: dict[str, list[HistoryVersion]] = {}
        for v in self.versions:
            grouped.setdefault(v.symbol, []).append(v)
        for symbol, rows in grouped.items():
            rows.sort(key=lambda v: v.valid_from_ms)
            self._by_symbol[symbol] = (
                [v.valid_from_ms for v in rows], rows)

    def _as_of(self, symbol: str,
               ts_ms: int) -> Optional[HistoryVersion]:
        entry = self._by_symbol.get(symbol)
        if entry is None:
            return None
        starts, rows = entry
        idx = bisect.bisect_right(starts, ts_ms) - 1
        return rows[idx] if idx >= 0 else None

    def advance(self, ts_ms: int) -> dict[str, str]:
        """Apply versions valid at/before ts; return category updates."""
        updates: dict[str, str] = {}
        while self._idx < len(self.versions) and \
                self.versions[self._idx].valid_from_ms <= ts_ms:
            v = self.versions[self._idx]
            self.current[v.symbol] = v
            if v.category:
                updates[v.symbol] = v.category
            self._idx += 1
        return updates

    def category_at(self, symbol: str, ts_ms: int,
                    overrides: str = "") -> str:
        best = self._as_of(symbol, ts_ms)
        if best is not None and best.category:
            return best.category
        return classify(symbol, overrides)

    def present_at(self, symbol: str, ts_ms: int) -> Optional[bool]:
        best = self._as_of(symbol, ts_ms)
        return best.present if best is not None else None


def load_history(db_path: Path | str) -> list[HistoryVersion]:
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"database not found: {path}")
    conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if "symbol_history" not in tables:
            return []
        return [HistoryVersion(symbol=r[0], valid_from_ms=int(r[1]),
                                category=r[2], present=bool(r[3]),
                                quality=r[4] or "observed")
                for r in conn.execute(
                    "SELECT symbol, valid_from_ts, category, present, "
                    "quality FROM symbol_history "
                    "ORDER BY valid_from_ts, id")]
    finally:
        conn.close()


# ---------------------------------------------------------- DB streaming
def _connect_ro(db_path: Path | str) -> sqlite3.Connection:
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"database not found: {path}")
    conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def iter_db_events(
    db_path: Path | str,
    config: BacktestConfig,
    settings: Settings,
    history: Optional[Sequence[HistoryVersion]] = None,
) -> Iterator[Event]:
    """Stream recv-stamped events from bot.db merged by receive time.

    Three indexed cursors (market/book/external-OI) are heap-merged;
    at equal timestamps books and external OI land before market
    snapshots, matching strategy.replay ordering. Legacy rows are
    excluded unless ``include_legacy_lag_ms`` is set, in which case
    their availability time is request-start + lag (conservative) and
    the assumption is recorded by the caller.
    """
    conn = _connect_ro(db_path)
    timeline = HistoryTimeline(history or [])
    symbol_filter = set(config.symbols)
    category_filter = set(config.categories)
    lag = config.include_legacy_lag_ms

    def keep(symbol: str, ts_ms: int) -> bool:
        if symbol_filter and symbol not in symbol_filter:
            return False
        if timeline.versions:
            present = timeline.present_at(symbol, ts_ms)
            if present is False:
                return False  # absent at that time (point-in-time)
            if category_filter and timeline.category_at(
                    symbol, ts_ms, settings.category_overrides) \
                    not in category_filter:
                return False
        elif category_filter and classify(
                symbol, settings.category_overrides) not in category_filter:
            return False
        return True

    def window(eff_expr: str) -> tuple[str, list]:
        clauses, params = [], []
        if config.start_ms is not None:
            clauses.append(f"{eff_expr}>=?")
            params.append(config.start_ms)
        if config.end_ms is not None:
            clauses.append(f"{eff_expr}<?")
            params.append(config.end_ms)
        return ((" AND " + " AND ".join(clauses)) if clauses else "",
                params)

    streams: list[tuple[int, Iterator[Event]]] = []
    try:
        tables = _tables(conn)

        def market_stream() -> Iterator[Event]:
            if "lbank_market" not in tables:
                return
            cols = _columns(conn, "lbank_market")
            if "recv_ts" not in cols:
                return
            if lag is None:
                eff = "recv_ts"
                base = "ts_quality='recv' AND recv_ts IS NOT NULL"
            else:
                eff = f"COALESCE(recv_ts, ts + {int(lag)})"
                base = "(recv_ts IS NOT NULL OR ts IS NOT NULL)"
            where, params = window(eff)
            sql = (f"SELECT *, {eff} AS eff_ts FROM lbank_market "
                   f"WHERE {base}{where} ORDER BY eff_ts, symbol")
            for r in conn.execute(sql, params):
                ts = int(r["eff_ts"])
                if not keep(r["symbol"], ts):
                    continue
                yield MarketSnapshot(
                    symbol=r["symbol"], ts_ms=ts,
                    last_price=r["last_price"],
                    marked_price=r["marked_price"],
                    underlying_price=r["underlying_price"],
                    funding_rate=r["funding_rate"],
                    next_fee_time_ms=r["next_fee_time_ms"],
                    fee_interval_s=r["fee_interval_s"],
                    volume_24h=r["volume_24h"],
                    turnover_24h=r["turnover_24h"],
                    open_24h=r["open_24h"], high_24h=r["high_24h"],
                    low_24h=r["low_24h"], last_time_s=r["last_time_s"],
                    instrument_status=r["instrument_status"],
                    request_ts_ms=r["request_ts"], recv_ts_ms=ts,
                    ts_quality="recv")

        def book_stream() -> Iterator[Event]:
            if "lbank_orderbook" not in tables:
                return
            cols = _columns(conn, "lbank_orderbook")
            if "recv_ts" not in cols:
                return
            if lag is None:
                eff = "recv_ts"
                base = ("is_valid=1 AND ts_quality='recv' "
                        "AND recv_ts IS NOT NULL")
            else:
                eff = f"COALESCE(recv_ts, ts + {int(lag)})"
                base = "is_valid=1 AND (recv_ts IS NOT NULL OR ts IS NOT NULL)"
            where, params = window(eff)
            sql = (f"SELECT *, {eff} AS eff_ts FROM lbank_orderbook "
                   f"WHERE {base}{where} ORDER BY eff_ts, symbol")
            for r in conn.execute(sql, params):
                ts = int(r["eff_ts"])
                if not keep(r["symbol"], ts):
                    continue
                payload = json.loads(r["payload"] or "{}")

                def levels(side: str) -> tuple[OrderBookLevel, ...]:
                    return tuple(OrderBookLevel(
                        price=float(x[0]), volume=float(x[1]),
                        orders=x[2] if len(x) > 2 else None)
                        for x in payload.get(side, []))

                yield OrderBookSnapshot(
                    symbol=r["symbol"], ts_ms=ts, depth=r["depth"],
                    bids=levels("bids"), asks=levels("asks"),
                    request_ts_ms=r["request_ts"], recv_ts_ms=ts,
                    ts_quality="recv")

        def oi_stream() -> Iterator[Event]:
            if "ext_oi" not in tables:
                return
            cols = _columns(conn, "ext_oi")
            if "recv_ts" not in cols or "quality" not in cols:
                return
            where, params = window("recv_ts")
            sql = ("SELECT * FROM ext_oi WHERE quality='fresh' "
                   "AND recv_ts IS NOT NULL AND symbol_lbank IS NOT NULL"
                   f"{where} ORDER BY recv_ts, symbol_lbank")
            for r in conn.execute(sql, params):
                ts = int(r["recv_ts"])
                if not keep(r["symbol_lbank"], ts):
                    continue
                yield ExtOIPoint(
                    exchange=r["exchange"], symbol_ext=r["symbol_ext"],
                    symbol_lbank=r["symbol_lbank"], ts_ms=r["ts"],
                    oi=r["oi"], oi_value=r["oi_value"],
                    interval=r["interval"], recv_ts_ms=ts,
                    quality="fresh")

        streams = [(0, book_stream()), (1, oi_stream()),
                   (2, market_stream())]
        heap: list[tuple[int, int, str, int, Event, Iterator[Event]]] = []
        seq = 0
        for order, stream in streams:
            ev = next(stream, None)
            if ev is not None:
                heapq.heappush(heap, (event_ts_ms(ev), order,
                                      event_symbol(ev), seq, ev, stream))
                seq += 1
        while heap:
            _ts, order, _sym, _seq, ev, stream = heapq.heappop(heap)
            yield ev
            nxt = next(stream, None)
            if nxt is not None:
                heapq.heappush(heap, (event_ts_ms(nxt), order,
                                      event_symbol(nxt), seq, nxt, stream))
                seq += 1
    finally:
        conn.close()


def data_quality_report(db_path: Path | str, config: BacktestConfig,
                        settings: Settings,
                        history: Sequence[HistoryVersion] = ()) -> dict:
    """Coverage/gap/stale-book gate for the backtest range (read-only).

    Warns loudly when data is insufficient; never silently upgrades
    legacy or stale rows to fresh."""
    conn = _connect_ro(db_path)
    warnings: list[str] = []
    out: dict = {"warnings": warnings}
    try:
        tables = _tables(conn)

        def range_where(col: str) -> tuple[str, list]:
            clauses, params = [], []
            if config.start_ms is not None:
                clauses.append(f"{col}>=?")
                params.append(config.start_ms)
            if config.end_ms is not None:
                clauses.append(f"{col}<?")
                params.append(config.end_ms)
            return ((" AND " + " AND ".join(clauses)) if clauses else "",
                    params)

        def count(sql: str, params: Sequence = ()) -> int:
            return int(conn.execute(sql, params).fetchone()[0] or 0)

        # market coverage + legacy share
        market_recv = market_legacy = 0
        symbols: set[str] = set()
        first_ts = last_ts = None
        if "lbank_market" in tables and \
                "recv_ts" in _columns(conn, "lbank_market"):
            where, params = range_where("recv_ts")
            market_recv = count(
                "SELECT COUNT(*) FROM lbank_market WHERE "
                f"ts_quality='recv' AND recv_ts IS NOT NULL{where}", params)
            where_ts, params_ts = range_where("ts")
            market_legacy = count(
                "SELECT COUNT(*) FROM lbank_market WHERE "
                f"(ts_quality!='recv' OR recv_ts IS NULL){where_ts}",
                params_ts)
            symbols = {r[0] for r in conn.execute(
                "SELECT DISTINCT symbol FROM lbank_market WHERE "
                f"ts_quality='recv' AND recv_ts IS NOT NULL{where}",
                params)}
            row = conn.execute(
                "SELECT MIN(recv_ts), MAX(recv_ts) FROM lbank_market "
                f"WHERE ts_quality='recv' AND recv_ts IS NOT NULL{where}",
                params).fetchone()
            first_ts, last_ts = row[0], row[1]
        out["market_recv_rows"] = market_recv
        out["market_legacy_rows_in_range"] = market_legacy
        out["market_symbols"] = len(symbols)
        out["first_recv_ts"] = first_ts
        out["last_recv_ts"] = last_ts
        if market_recv == 0:
            warnings.append(
                "no recv-stamped market rows in range; backtest has no "
                "real data (synthetic validation only)")
        if market_legacy:
            warnings.append(
                f"{market_legacy} legacy request-start market rows in "
                "range; excluded unless include_legacy_lag_ms is set")

        # S4.1 aggregate-only guard: 1m/5m bars are analysis/ML
        # features, NOT ticks. If the range has bars whose raw rows
        # were pruned (or never collected), say so loudly instead of
        # silently backtesting on bars as if they were snapshots.
        agg_bars = agg_minutes = raw_minutes = 0
        if "market_bars_1m" in tables:
            where, params = range_where("bar_start_ts")
            agg_bars = count(
                f"SELECT COUNT(*) FROM market_bars_1m WHERE 1=1{where}",
                params)
            agg_minutes = count(
                "SELECT COUNT(DISTINCT bar_start_ts) FROM market_bars_1m "
                f"WHERE 1=1{where}", params)
        if agg_bars and "lbank_market" in tables and \
                "recv_ts" in _columns(conn, "lbank_market"):
            where, params = range_where("recv_ts")
            raw_minutes = count(
                "SELECT COUNT(DISTINCT (recv_ts/60000)*60000) "
                "FROM lbank_market WHERE ts_quality='recv' "
                f"AND recv_ts IS NOT NULL{where}", params)
        out["market_bars_1m_in_range"] = agg_bars
        out["aggregate_minutes_in_range"] = agg_minutes
        out["raw_minutes_in_range"] = raw_minutes
        if agg_bars and (market_recv == 0 or agg_minutes > raw_minutes):
            warnings.append(
                "range contains 1m aggregates without matching raw "
                "recv rows (pruned by retention or never collected); "
                "backtest replays raw rows only and does NOT treat "
                "bars as ticks — results cover the raw sub-range only")

        # gaps + book staleness at market snapshots, one streaming pass
        gap_threshold_ms = int(settings.shadow_max_gap_s * 1000)
        gaps = 0
        max_gap_ms = 0
        market_snaps = 0
        snaps_no_book = 0
        snaps_stale_book = 0
        book_recv = book_invalid = 0
        if "lbank_orderbook" in tables and \
                "recv_ts" in _columns(conn, "lbank_orderbook"):
            where, params = range_where("recv_ts")
            book_recv = count(
                "SELECT COUNT(*) FROM lbank_orderbook WHERE is_valid=1 "
                f"AND ts_quality='recv' AND recv_ts IS NOT NULL{where}",
                params)
            where_ts, params_ts = range_where("ts")
            book_invalid = count(
                "SELECT COUNT(*) FROM lbank_orderbook WHERE "
                f"(is_valid!=1 OR ts_quality!='recv' OR recv_ts IS NULL)"
                f"{where_ts}", params_ts)
        out["book_valid_recv_rows"] = book_recv
        out["book_invalid_or_legacy_rows_in_range"] = book_invalid
        if market_recv and book_recv == 0:
            warnings.append(
                "no valid recv-stamped order books in range; entries "
                "will use pessimistic spread")
        if "lbank_market" in tables and "lbank_orderbook" in tables and \
                "recv_ts" in _columns(conn, "lbank_market"):
            where_m, params_m = range_where("recv_ts")
            # Book lookback may precede the range; include it so age at
            # the first in-range snapshot is judged honestly.
            book_where = ""
            book_params: list = []
            if config.end_ms is not None:
                book_where = " AND recv_ts<?"
                book_params = [config.end_ms]
            sql = (
                "SELECT symbol, recv_ts, 1 AS kind FROM lbank_market "
                "WHERE ts_quality='recv' AND recv_ts IS NOT NULL"
                f"{where_m} "
                "UNION ALL "
                "SELECT symbol, recv_ts, 0 AS kind FROM lbank_orderbook "
                "WHERE is_valid=1 AND ts_quality='recv' "
                f"AND recv_ts IS NOT NULL{book_where} "
                "ORDER BY symbol, recv_ts, kind")
            stale_ms = settings.book_stale_after_s * 1000
            cur_symbol: Optional[str] = None
            last_market: Optional[int] = None
            last_book: Optional[int] = None
            for symbol, ts, kind in conn.execute(
                    sql, params_m + book_params):
                if symbol != cur_symbol:
                    cur_symbol, last_market, last_book = symbol, None, None
                if kind == 0:
                    last_book = int(ts)
                    continue
                market_snaps += 1
                if last_market is not None:
                    gap = int(ts) - last_market
                    max_gap_ms = max(max_gap_ms, gap)
                    if gap > gap_threshold_ms:
                        gaps += 1
                last_market = int(ts)
                if last_book is None:
                    snaps_no_book += 1
                elif int(ts) - last_book > stale_ms:
                    snaps_stale_book += 1
        out["market_snapshots_checked"] = market_snaps
        out["market_gaps_over_threshold"] = gaps
        out["market_max_gap_ms"] = max_gap_ms
        out["gap_threshold_ms"] = gap_threshold_ms
        out["snapshots_without_book"] = snaps_no_book
        out["snapshots_with_stale_book"] = snaps_stale_book
        if market_snaps:
            stale_frac = (snaps_no_book + snaps_stale_book) / market_snaps
            out["stale_or_missing_book_frac"] = stale_frac
            if stale_frac > 0.5:
                warnings.append(
                    f"{stale_frac:.0%} of market snapshots had no fresh "
                    "book; book confirmations are weak in this range")
        if gaps:
            warnings.append(
                f"{gaps} per-symbol market gaps over "
                f"{settings.shadow_max_gap_s:.0f}s; detector resets "
                "history after gaps")

        # external OI quality (reference only — NOT LBank data)
        ext: dict[str, int] = {}
        if "ext_oi" in tables and "quality" in _columns(conn, "ext_oi"):
            where, params = range_where("recv_ts")
            for quality, n in conn.execute(
                    "SELECT quality, COUNT(*) FROM ext_oi WHERE "
                    f"recv_ts IS NOT NULL{where} GROUP BY quality", params):
                ext[str(quality)] = int(n)
        out["external_oi_rows_by_quality"] = ext
        if not ext.get("fresh"):
            warnings.append(
                "no fresh external OI in range; signals run core-mode "
                "(external OI is reference only, not live-verified)")

        # symbol history / survivorship
        timeline = HistoryTimeline(history)
        start = config.start_ms if config.start_ms is not None else first_ts
        end = config.end_ms if config.end_ms is not None else last_ts
        present_start: set[str] = set()
        present_end: set[str] = set()
        disappeared: set[str] = set()
        legacy_seed = 0
        if history and start is not None and end is not None:
            for v in history:
                if v.quality == "legacy_seed_unknown_start":
                    legacy_seed += 1
                if start <= v.valid_from_ms < end and not v.present:
                    disappeared.add(v.symbol)
            all_symbols = {v.symbol for v in history}
            present_start = {s for s in all_symbols
                             if timeline.present_at(s, start)}
            present_end = {s for s in all_symbols
                           if timeline.present_at(s, max(start, end - 1))}
        out["symbol_history_versions"] = len(history)
        out["symbol_history_legacy_seed_versions"] = legacy_seed
        out["symbols_present_at_start"] = len(present_start)
        out["symbols_present_at_end"] = len(present_end)
        out["symbols_disappeared_in_range"] = sorted(disappeared)
        if not history:
            warnings.append(
                "no symbol_history; categories fall back to built-in "
                "lists and survivorship cannot be audited")
        elif legacy_seed:
            warnings.append(
                f"{legacy_seed} symbol_history versions are legacy "
                "seeds with unknown true start; early metadata is "
                "approximate")
        span_days = ((last_ts - first_ts) / DAY_MS
                     if first_ts is not None and last_ts is not None
                     and last_ts > first_ts else 0.0)
        out["recv_span_days"] = span_days
        if 0 < span_days < 7:
            warnings.append(
                f"only {span_days:.1f} days of recv-stamped data; far "
                "too little to validate edge")
        out["sufficient_for_edge_conclusions"] = bool(
            market_recv and span_days >= 7)
        return out
    finally:
        conn.close()


# ---------------------------------------------------------------- runner
@dataclass
class BacktestResult:
    config: BacktestConfig
    assumptions: dict
    quality: dict
    metrics: dict
    equity_curve: list[dict]
    trades: list[TradeRecord]
    signals: dict
    splits: list[dict]
    walk_forward: list[dict]
    calibration: dict
    warnings: list[str]
    event_counts: dict

    def as_dict(self, include_trades: bool = True) -> dict:
        out = {
            "assumptions": self.assumptions,
            "data_quality": self.quality,
            "metrics": self.metrics,
            "equity_curve": self.equity_curve,
            "signals": self.signals,
            "splits": self.splits,
            "walk_forward": self.walk_forward,
            "calibration": self.calibration,
            "warnings": self.warnings,
            "event_counts": self.event_counts,
        }
        if include_trades:
            out["trades"] = [t.as_dict() for t in self.trades]
        return out


def _derived_settings(settings: Settings,
                      config: BacktestConfig) -> Settings:
    overrides = dict(config.settings_overrides)
    if config.equity_usd is not None:
        overrides["shadow_equity_usd"] = config.equity_usd
    if config.risk_pct is not None:
        overrides["shadow_risk_pct"] = config.risk_pct
    derived = replace(settings, **overrides) if overrides else settings
    return replace(
        derived,
        shadow_taker_fee_rate=derived.shadow_taker_fee_rate
        * config.fee_mult,
        shadow_maker_fee_rate=derived.shadow_maker_fee_rate
        * config.fee_mult,
        shadow_slippage_bps=derived.shadow_slippage_bps
        * config.slippage_mult,
        shadow_funding_mult=derived.shadow_funding_mult
        * config.funding_mult,
    )


def _calibration_samples(trades: Sequence[TradeRecord],
                         ) -> list[CalibrationSample]:
    return [CalibrationSample(
        signal_id=t.signal_id, rule_score=t.rule_score or 0.0,
        win=t.win, decision_ts_ms=t.decision_ts_ms or t.entry_ts_ms,
        closed_ts_ms=t.exit_ts_ms)
        for t in trades if t.rule_score is not None]


def _fit_and_evaluate(
    trades: Sequence[TradeRecord],
    train: Split, validation: Split, test: Split,
    methods: Sequence[str], bins: int, min_trades: int,
) -> tuple[dict, dict[str, dict[str, float]]]:
    """Fit on train ONLY (labels must be known by train end), evaluate
    on validation/test. Returns (report, {method: {signal_id: prob}})."""
    samples = _calibration_samples(trades)
    train_samples = [s for s in samples
                     if train.contains(s.decision_ts_ms)
                     and s.closed_ts_ms <= train.end_ms]
    report: dict = {
        "train_n": len(train_samples),
        "label": "net win after modeled fees/slippage/funding",
        "methods": {},
    }
    probabilities: dict[str, dict[str, float]] = {}
    for method in methods:
        if method == "platt":
            model = fit_platt(train_samples)
        elif method == "isotonic":
            model = fit_isotonic(train_samples)
        else:
            raise ValueError(f"unknown calibration method {method!r}")
        entry = {"model": model.as_dict()}
        for split in (validation, test):
            split_samples = [s for s in samples
                             if split.contains(s.decision_ts_ms)]
            entry[split.name] = evaluate_calibration(
                model, split_samples, bins=bins, min_samples=min_trades)
        report["methods"][method] = entry
        probabilities[method] = {
            s.signal_id: model.predict(s.rule_score) for s in samples}
    return report, probabilities


def run_backtest_events(
    events_factory: Callable[[], Iterable[Event]],
    settings: Settings,
    config: BacktestConfig,
    quality: Optional[dict] = None,
    history: Sequence[HistoryVersion] = (),
    include_splits: bool = True,
) -> BacktestResult:
    """Replay events through the S3 engine and compute S4 metrics.

    ``events_factory`` must yield recv-time-ordered events (DB stream
    or pre-sorted synthetic list) and be callable again for
    sensitivity runs."""
    derived = _derived_settings(settings, config)
    equity = derived.shadow_equity_usd
    min_trades = config.min_trades or settings.backtest_min_trades
    embargo_ms = int((config.embargo_s
                      if config.embargo_s is not None
                      else settings.backtest_embargo_s) * 1000)
    store = SignalsStore(config.signals_db_path or ":memory:")
    timeline = HistoryTimeline(history)
    counts = {"market": 0, "book": 0, "external_oi": 0}
    last_prices: dict[str, float] = {}
    first_ts: Optional[int] = None
    last_ts: Optional[int] = None

    def tracked() -> Iterator[Event]:
        nonlocal first_ts, last_ts
        for ev in events_factory():
            ts = event_ts_ms(ev)
            first_ts = ts if first_ts is None else min(first_ts, ts)
            last_ts = ts if last_ts is None else max(last_ts, ts)
            if isinstance(ev, MarketSnapshot):
                counts["market"] += 1
                if ev.last_price:
                    last_prices[ev.symbol] = ev.last_price
            elif isinstance(ev, OrderBookSnapshot):
                counts["book"] += 1
            else:
                counts["external_oi"] += 1
            yield ev

    def before_event(ev: Event, engine) -> None:
        updates = timeline.advance(event_ts_ms(ev))
        if updates:
            engine.set_categories(updates)

    try:
        engine = replay_ordered_events(
            tracked(), derived, store=store, run_id=config.run_id,
            before_event=before_event if history else None)
        start_ms = config.start_ms if config.start_ms is not None \
            else (first_ts or 0)
        end_ms = config.end_ms if config.end_ms is not None \
            else ((last_ts or start_ms) + 1)
        signal_rows = {r["signal_id"]: dict(r) for r in store.conn.execute(
            "SELECT * FROM signals WHERE run_id=?", (config.run_id,))}
        risk_verdicts = {r[0]: int(r[1]) for r in store.conn.execute(
            "SELECT verdict, COUNT(*) FROM risk_decisions "
            "WHERE signal_id IN (SELECT signal_id FROM signals "
            "WHERE run_id=?) GROUP BY verdict", (config.run_id,))}
        status_counts: dict[str, int] = {}
        for row in signal_rows.values():
            status_counts[row["status"]] = \
                status_counts.get(row["status"], 0) + 1
        trades = []
        for p in engine.positions:
            if p.status != "closed":
                continue
            sig = signal_rows.get(p.signal_id, {})
            trades.append(trade_record(
                p, mode=sig.get("mode", "core"),
                rule_score=sig.get("rule_score"),
                decision_ts_ms=sig.get("decision_ts"),
                slippage_bps=derived.shadow_slippage_bps))
        trades.sort(key=lambda t: (t.exit_ts_ms, t.position_id))
        open_positions = engine.open_positions
        metrics = compute_metrics(
            trades, equity_usd=equity, start_ms=start_ms, end_ms=end_ms,
            open_positions=open_positions, last_prices=last_prices,
            min_trades=min_trades)
        curve = equity_curve(trades, equity, start_ms=start_ms)
        warnings: list[str] = list((quality or {}).get("warnings", []))
        if metrics["tiny_sample"]:
            warnings.append(metrics["sample_note"])
        if open_positions:
            warnings.append(
                f"{len(open_positions)} shadow positions still open at "
                "range end; excluded from win/loss, mark-to-market "
                "reported separately")
        signals_summary = {
            "signals": len(signal_rows),
            "status": status_counts,
            "risk_verdicts": risk_verdicts,
            "vetoed": status_counts.get("vetoed", 0),
            "cost_rejected": status_counts.get("rejected_cost", 0),
            "pending_entry_at_end": status_counts.get("pending_entry", 0),
            "open_positions": len(open_positions),
            "closed_positions": len(trades),
            "by_mode": {},
        }
        for row in signal_rows.values():
            mode = row["mode"]
            signals_summary["by_mode"][mode] = \
                signals_summary["by_mode"].get(mode, 0) + 1

        splits_report: list[dict] = []
        calibration_report: dict = {}
        probabilities: dict[str, dict[str, float]] = {}
        walk_report: list[dict] = []
        if include_splits and end_ms > start_ms:
            splits = make_splits(start_ms, end_ms, embargo_ms)
            for split in splits:
                split_trades = [t for t in trades if split.contains(
                    t.decision_ts_ms if t.decision_ts_ms is not None
                    else t.entry_ts_ms)]
                splits_report.append({
                    **split.as_dict(),
                    "signals": sum(1 for r in signal_rows.values()
                                   if split.contains(r["decision_ts"])),
                    "metrics": compute_metrics(
                        split_trades, equity_usd=equity,
                        start_ms=split.start_ms, end_ms=split.end_ms,
                        min_trades=min_trades),
                })
            if len(splits) == 3:
                calibration_report, probabilities = _fit_and_evaluate(
                    trades, splits[0], splits[1], splits[2],
                    config.calibration_methods,
                    settings.backtest_calibration_bins, min_trades)
                calibration_report["splits"] = [
                    s.as_dict() for s in splits]
                calibration_report["embargo_ms"] = embargo_ms
            for fold in walk_forward_folds(
                    start_ms, end_ms, config.walk_forward_folds,
                    embargo_ms):
                fold_entry: dict = {"fold": fold["fold"]}
                for name in ("train", "validation", "test"):
                    split = fold[name]
                    fold_trades = [t for t in trades if split.contains(
                        t.decision_ts_ms if t.decision_ts_ms is not None
                        else t.entry_ts_ms)]
                    fold_entry[name] = {
                        **split.as_dict(),
                        "metrics": compute_metrics(
                            fold_trades, equity_usd=equity,
                            start_ms=split.start_ms, end_ms=split.end_ms,
                            min_trades=min_trades),
                    }
                fold_cal, _ = _fit_and_evaluate(
                    trades, fold["train"], fold["validation"],
                    fold["test"], config.calibration_methods,
                    settings.backtest_calibration_bins, min_trades)
                fold_entry["calibration"] = fold_cal
                walk_report.append(fold_entry)

        result = BacktestResult(
            config=config,
            assumptions=config.assumptions(settings),
            quality=quality or {},
            metrics=metrics, equity_curve=curve, trades=trades,
            signals=signals_summary, splits=splits_report,
            walk_forward=walk_report, calibration=calibration_report,
            warnings=warnings, event_counts=counts)
        if config.signals_db_path:
            store.save_backtest_result(
                config.run_id, result.assumptions, metrics,
                result.quality,
                note="S4 offline replay; synthetic validation only "
                     "until real data collected; nothing executes")
            splits = make_splits(start_ms, end_ms, embargo_ms)
            for method, probs in probabilities.items():
                entry = calibration_report.get("methods", {}).get(
                    method, {})
                store.save_calibration(
                    model_id=f"{config.run_id}-cal-{method}",
                    run_id=config.run_id, method=method,
                    train_start_ts=splits[0].start_ms if splits else None,
                    train_end_ts=splits[0].end_ms if splits else None,
                    params=entry.get("model", {}),
                    metrics={k: v for k, v in entry.items()
                             if k != "model"},
                    probabilities=probs)
        return result
    finally:
        store.close()


def run_backtest_db(db_path: Path | str, settings: Settings,
                    config: BacktestConfig) -> BacktestResult:
    """Backtest stored bot.db data (read-only; no live requests)."""
    history = load_history(db_path)
    quality = data_quality_report(db_path, config, settings, history)
    return run_backtest_events(
        lambda: iter_db_events(db_path, config, settings, history),
        settings, config, quality=quality, history=history)


def run_sensitivity(
    events_factory: Callable[[], Iterable[Event]],
    settings: Settings,
    base: BacktestConfig,
    variations: Sequence[dict],
    quality: Optional[dict] = None,
    history: Sequence[HistoryVersion] = (),
) -> list[dict]:
    """One-at-a-time ASSUMPTION sensitivity (fee/slippage/funding
    multipliers and/or settings overrides). Picking the best-looking
    variation on the test split is overfitting — the report says so."""
    out = []
    for i, variation in enumerate(variations):
        cfg = replace(
            base, run_id=f"{base.run_id}-sens{i}",
            signals_db_path=None,
            fee_mult=variation.get("fee_mult", base.fee_mult),
            slippage_mult=variation.get(
                "slippage_mult", base.slippage_mult),
            funding_mult=variation.get(
                "funding_mult", base.funding_mult),
            settings_overrides={
                **base.settings_overrides,
                **variation.get("settings_overrides", {})})
        result = run_backtest_events(
            events_factory, settings, cfg, quality=quality,
            history=history, include_splits=False)
        out.append({
            "variation": variation,
            "assumptions": result.assumptions,
            "metrics": result.metrics,
            "signals": result.signals,
            "note": "assumption sensitivity only; do not select "
                    "parameters on the test split (overfitting)",
        })
    return out


# ---------------------------------------------------------------- export
def write_json(result: BacktestResult, path: Path | str,
               include_trades: bool = True) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(include_trades),
                              indent=2, sort_keys=True, default=str),
                   encoding="utf-8")
    return out


def write_equity_csv(result: BacktestResult, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["ts_ms", "equity_usd", "net_pnl_usd",
                            "position_id"])
        writer.writeheader()
        writer.writerows(result.equity_curve)
    return out


def write_trades_csv(result: BacktestResult, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [t.as_dict() for t in result.trades]
    fieldnames = list(rows[0].keys()) if rows else [
        "position_id", "signal_id", "symbol", "hypothesis", "net_pnl"]
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out
