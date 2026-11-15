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


def expected_interval_s(table: str, settings) -> float:
    """Per-table expected polling interval (owner-specified formulas):
    - lbank_market:    one bulk request every settings.market_interval_s
    - lbank_orderbook: round-robin over N symbols at the global request rate
                       -> N / rate  where rate = 1/min_request_interval_s"""
    from config.settings import Settings  # noqa: F401  (typing only)

    if table == "lbank_market":
        return settings.market_interval_s
    if table == "lbank_orderbook":
        rate = 1.0 / max(settings.min_request_interval_s, 1e-9)
        return settings.deep_book_symbols / rate
    raise ValueError(f"table must be one of {GAP_TABLES}")


def detect_gaps(conn, table: str, expected_interval_s: float,
                multiplier: int = 3, valid_only: bool = False) -> list[Gap]:
    """Returns detected gaps, oldest first. Uses SQL window functions.
    valid_only=True restricts analysis to is_valid=1 rows (used for
    lbank_orderbook since legacy invalid rows are kept, not deleted)."""
    if table not in GAP_TABLES:
        raise ValueError(f"table must be one of {GAP_TABLES}")
    cutoff_ms = int(expected_interval_s * multiplier * 1000)
    where = "WHERE is_valid=1" if valid_only else ""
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
        (cutoff_ms,),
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
