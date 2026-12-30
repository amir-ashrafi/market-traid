"""Data-quality checks: gap detection across stored snapshots.

A gap is any consecutive (per symbol) timestamp jump larger than
`gap_multiplier x expected polling interval` (both configurable in
config/settings.py). Gaps are surfaced by report.py per symbol and
summarized into data_quality by the collector each cycle.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# Tables with (symbol, ts) rows eligible for gap analysis.
GAP_TABLES = ("lbank_market", "lbank_orderbook")


@dataclass(frozen=True)
class Gap:
    table: str
    symbol: str
    gap_s: float
    from_ts_ms: int
    to_ts_ms: int


@dataclass(frozen=True)
class Session:
    """A continuous collection run: consecutive snapshots with no gap larger
    than the session split threshold (default 10 min)."""
    table: str
    start_ms: int
    end_ms: int
    batches: int
    rows: int
    symbols: int

    @property
    def duration_s(self) -> float:
        return (self.end_ms - self.start_ms) / 1000.0

    @property
    def avg_cycle_s(self) -> float:
        if self.batches <= 1:
            return 0.0
        return self.duration_s / (self.batches - 1)


def detect_sessions(conn, table: str = "lbank_market", gap_s: float = 600.0,
                    valid_only: bool = False,
                    since_ms: Optional[int] = None) -> list[Session]:
    """Split the stored snapshots into continuous sessions at gaps > gap_s.

    Batches are distinct `ts` values (one bulk poll = one batch). A new
    session starts whenever the spacing between consecutive batches exceeds
    gap_s. Sessions are returned oldest-first; a single-batch session is
    valid (duration 0)."""
    if table not in GAP_TABLES:
        raise ValueError(f"table must be one of {GAP_TABLES}")
    where = "WHERE is_valid=1" if valid_only else ""
    if since_ms is not None:
        where = (where + " AND" if where else "WHERE") + " ts >= ?"
    params = (since_ms,) if since_ms is not None else ()
    batches = conn.execute(
        f"SELECT ts, COUNT(*) FROM {table} {where} GROUP BY ts ORDER BY ts",
        params).fetchall()
    if not batches:
        return []
    out: list[Session] = []
    start = prev = batches[0][0]
    rows = 0
    n = 0
    for ts, count in batches:
        if ts - prev > gap_s * 1000 and n > 0:
            out.append(_make_session(conn, table, valid_only, start, prev, n, rows))
            start, rows, n = ts, 0, 0
        rows += count
        n += 1
        prev = ts
    out.append(_make_session(conn, table, valid_only, start, prev, n, rows))
    return out


def _make_session(conn, table: str, valid_only: bool, start: int, end: int,
                  batches: int, rows: int) -> Session:
    cond = "ts BETWEEN ? AND ?" + (" AND is_valid=1" if valid_only else "")
    symbols = conn.execute(
        f"SELECT COUNT(DISTINCT symbol) FROM {table} WHERE {cond}",
        (start, end)).fetchone()[0]
    return Session(table=table, start_ms=start, end_ms=end, batches=batches,
                   rows=rows, symbols=int(symbols))


def expected_interval_s(table: str, settings) -> float:
    """Per-table expected polling interval:
    - lbank_market: one bulk request every settings.market_interval_s
    - lbank_orderbook: S2.2 baseline-tier cadence (the slowest scheduled
      tier, so gap detection does not false-alarm on baseline symbols):
      deep_book_symbols / baseline_rate, where baseline_rate is the
      non-hot share of BOOK_REQUEST_BUDGET_RPS, capped by the rate left
      after the market bulk call inside the global limiter."""
    from config.settings import Settings  # noqa: F401  (typing only)

    if table == "lbank_market":
        return settings.market_interval_s
    if table == "lbank_orderbook":
        budget = settings.book_request_budget_rps
        if settings.min_request_interval_s > 0:
            rate = 1.0 / settings.min_request_interval_s
            market_share = 1.0 / max(settings.market_interval_s, 1e-9)
            budget = min(budget, rate - market_share)
        if budget <= 0:
            return float("inf")  # market bulk call consumes the whole budget
        baseline_share = (1.0 - settings.hot_book_budget_share
                          if settings.hot_book_symbols > 0 else 1.0)
        baseline_rate = budget * baseline_share
        return settings.deep_book_symbols / baseline_rate
    raise ValueError(f"table must be one of {GAP_TABLES}")


def detect_gaps(conn, table: str, expected_interval_s: float,
                multiplier: int = 3, valid_only: bool = False,
                since_ms: Optional[int] = None,
                until_ms: Optional[int] = None) -> list[Gap]:
    """Returns detected gaps, oldest first. Uses SQL window functions.
    valid_only=True restricts analysis to is_valid=1 rows (used for
    lbank_orderbook since legacy invalid rows are kept, not deleted).
    since_ms/until_ms bound the window (session-scoped gap analysis)."""
    if table not in GAP_TABLES:
        raise ValueError(f"table must be one of {GAP_TABLES}")
    cutoff_ms = int(expected_interval_s * multiplier * 1000)
    conds = []
    params: list = []
    if since_ms is not None:
        conds.append("ts >= ?")
        params.append(since_ms)
    if until_ms is not None:
        conds.append("ts <= ?")
        params.append(until_ms)
    if valid_only:
        conds.append("is_valid=1")
    where = ("WHERE " + " AND ".join(conds)) if conds else ""
    params.append(cutoff_ms)
    rows = conn.execute(
        f"""
        SELECT symbol, (ts - prev_ts) AS gap_ms, prev_ts, ts FROM (
            SELECT symbol, ts,
                   LAG(ts) OVER (PARTITION BY symbol ORDER BY ts) AS prev_ts
            FROM {table} {where}
        )
        WHERE prev_ts IS NOT NULL AND (ts - prev_ts) > ?
        ORDER BY symbol, ts
        """,
        tuple(params),
    ).fetchall()
    return [
        Gap(table=table, symbol=symbol, gap_s=gap_ms / 1000.0,
            from_ts_ms=prev_ts, to_ts_ms=ts)
        for symbol, gap_ms, prev_ts, ts in rows
    ]


def summarize_gaps(conn, table: str, expected_interval_s: float,
                   multiplier: int = 3, valid_only: bool = False) -> dict[str, float]:
    """Compact per-cycle summary: gap count and worst gap (seconds)."""
    gaps = detect_gaps(conn, table, expected_interval_s, multiplier, valid_only)
    worst = max((g.gap_s for g in gaps), default=0.0)
    return {"count": float(len(gaps)), "worst_gap_s": worst}


def duplicates_in_table(conn, table: str) -> int:
    """Defensive duplicate count (should be 0 given the UNIQUE constraints)."""
    if table not in GAP_TABLES:
        raise ValueError(f"table must be one of {GAP_TABLES}")
    row = conn.execute(
        f"SELECT COUNT(*) - COUNT(DISTINCT symbol || '|' || ts) FROM {table}"
    ).fetchone()
    return int(row[0]) if row else 0


class IncrementalGapTracker:
    """Per-cycle gap detection with O(new rows) cost, independent of how
    much history the DB holds (S2.0).

    State is one last-seen timestamp per (table, symbol), seeded once via
    a loose index scan (skip-scan, O(symbols x log rows); see seed()).
    Each observed row is compared with the previous row for its symbol; gaps larger than
    ``multiplier x expected_interval`` are counted. Full-history gap
    analysis remains in detect_gaps()/report.py; the tracker only reports
    gaps observed since it was seeded.
    """

    def __init__(self) -> None:
        self._last_ts: dict[tuple[str, str], int] = {}
        self._gap_count: dict[str, int] = {}
        self._worst_gap_s: dict[str, float] = {}

    def seed(self, conn, table: str, valid_only: bool = False) -> None:
        """Load last-seen ts per symbol. Bounded by symbol count, not rows.

        A plain ``GROUP BY symbol`` makes SQLite scan the whole
        (symbol, ts) covering index — every stored row — which on a
        multi-GB DB with a cold page cache delayed the first market
        poll by minutes after each restart. The recursive CTE below is
        a loose index scan (skip-scan): it jumps from symbol to symbol
        through the same index and reads each symbol's MAX(ts) from the
        index endpoint, so cost is O(symbols x log rows) and the result
        is identical. For valid_only the partial
        idx_lbank_orderbook_valid_symbol_ts index serves both steps."""
        if table not in GAP_TABLES:
            raise ValueError(f"table must be one of {GAP_TABLES}")
        cond = "is_valid=1" if valid_only else "1=1"
        rows = conn.execute(
            f"""
            WITH RECURSIVE syms(symbol) AS (
                SELECT MIN(symbol) FROM {table} WHERE {cond}
                UNION ALL
                SELECT (SELECT MIN(symbol) FROM {table}
                        WHERE symbol > syms.symbol AND {cond})
                FROM syms WHERE symbol IS NOT NULL
            )
            SELECT symbol,
                   (SELECT MAX(ts) FROM {table}
                    WHERE symbol = syms.symbol AND {cond})
            FROM syms WHERE symbol IS NOT NULL
            """)
        for symbol, max_ts in rows:
            if max_ts is not None:
                self._last_ts[(table, symbol)] = int(max_ts)

    def observe(self, table: str, symbol: str, ts_ms: int,
                expected_interval: float, multiplier: int = 3) -> Optional[Gap]:
        """Record one newly stored row; returns the Gap if this row reveals
        one. Out-of-order/duplicate timestamps never create gaps and never
        move last-seen backwards."""
        key = (table, symbol)
        prev = self._last_ts.get(key)
        if prev is None or ts_ms > prev:
            self._last_ts[key] = ts_ms
        if prev is None or ts_ms <= prev:
            return None
        gap_ms = ts_ms - prev
        if gap_ms <= expected_interval * multiplier * 1000:
            return None
        gap = Gap(table=table, symbol=symbol, gap_s=gap_ms / 1000.0,
                  from_ts_ms=prev, to_ts_ms=ts_ms)
        self._gap_count[table] = self._gap_count.get(table, 0) + 1
        self._worst_gap_s[table] = max(
            self._worst_gap_s.get(table, 0.0), gap.gap_s)
        return gap

    def summary(self, table: str) -> dict[str, float]:
        """Gaps observed since seeding: count + worst gap (seconds)."""
        return {"count": float(self._gap_count.get(table, 0)),
                "worst_gap_s": self._worst_gap_s.get(table, 0.0)}

    @property
    def tracked_symbols(self) -> int:
        return len(self._last_ts)
