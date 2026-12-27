"""READ-ONLY SQLite access for the dashboard. No network, no writes.

The DB is opened with a `file:...?mode=ro` URI plus `PRAGMA query_only=ON`
so the dashboard can never lock, modify, or interfere with the running
collector. All queries are bounded (LIMIT / time windows) to stay light on a
large DB. This module has NO Streamlit dependency so it can be unit-tested
offline against fixtures.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from data.categories import classify
from data.quality import expected_interval_s
from data.book_analytics import analyze_orderbook, is_book_stale
from data.models import OrderBookLevel, OrderBookSnapshot
from data.storage import EXTERNAL_LABEL, Storage

# Tables surfaced on the data-quality page (same set the collector maintains).
ROW_COUNT_TABLES = (
    "lbank_symbols", "symbol_history", "lbank_market", "lbank_orderbook",
    "lbank_funding",
    "ext_oi", "ext_funding", "symbol_mapping", "divergence_events",
    "data_quality", "collector_health",
    "market_bars_1m", "market_bars_5m", "book_agg_1m", "ext_oi_agg_1m",
    "protected_event_windows", "aggregation_coverage", "retention_runs",
)
GROWTH_TABLES = ("lbank_market", "lbank_orderbook", "lbank_funding")


def connect_ro(db_path: str | Path) -> sqlite3.Connection:
    """Open the DB READ-ONLY. Never creates the file, never takes a write lock.
    WAL readers do not block the collector's writer."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"database not found: {path}")
    conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table,)).fetchone()
    return row is not None


def _count(conn: sqlite3.Connection, table: str) -> int:
    if not _table_exists(conn, table):
        return 0
    return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


# ---------------------------------------------------------------- health ----

def collector_health(conn: sqlite3.Connection,
                     now_ms: Optional[int] = None) -> dict[str, Any]:
    """Uptime %, last cycle, failed cycles grouped by error type, cycles/hour."""
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    out: dict[str, Any] = {
        "total_cycles": 0, "ok_cycles": 0, "uptime_pct": None,
        "last_cycle": None, "last_ok_ts": None, "last_error_ts": None,
        "failed": [], "cycles_per_hour": None, "cycles_last_hour": 0,
        "span_hours": 0.0,
    }
    if not _table_exists(conn, "collector_health"):
        return out
    rows = conn.execute(
        "SELECT ts, status, detail FROM collector_health "
        "WHERE source='lbank.cycle' ORDER BY ts").fetchall()
    if not rows:
        return out
    total = len(rows)
    ok = sum(1 for r in rows if r["status"] == "ok")
    span_h = (rows[-1]["ts"] - rows[0]["ts"]) / 3_600_000
    out.update(
        total_cycles=total, ok_cycles=ok,
        uptime_pct=(ok / total * 100) if total else None,
        last_cycle={"ts": rows[-1]["ts"], "status": rows[-1]["status"],
                    "detail": rows[-1]["detail"] or ""},
        last_ok_ts=max((r["ts"] for r in rows if r["status"] == "ok"), default=None),
        last_error_ts=max((r["ts"] for r in rows if r["status"] == "error"), default=None),
        span_hours=span_h,
        cycles_per_hour=(ok / span_h) if span_h > 0 else None,
        cycles_last_hour=sum(
            1 for r in rows
            if r["status"] == "ok" and r["ts"] >= now_ms - 3_600_000),
    )
    failed = []
    for grp in conn.execute(
            "SELECT detail, COUNT(*) AS n, MIN(ts) AS first_ts, MAX(ts) AS last_ts "
            "FROM collector_health WHERE source='lbank.cycle' AND status='error' "
            "GROUP BY detail ORDER BY n DESC").fetchall():
        samples = [r["ts"] for r in conn.execute(
            "SELECT ts FROM collector_health WHERE source='lbank.cycle' "
            "AND status='error' AND detail IS ? ORDER BY ts LIMIT 5",
            (grp["detail"],)).fetchall()]
        failed.append({"error": grp["detail"] or "(empty detail)",
                       "count": grp["n"], "first_ts": grp["first_ts"],
                       "last_ts": grp["last_ts"], "sample_ts": samples})
    out["failed"] = failed
    return out


# ------------------------------------------------------------ data quality ----

def _db_size_bytes(db_path: str | Path) -> int:
    path = Path(db_path)
    total = 0
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(path) + suffix)
        if p.exists():
            total += p.stat().st_size
    return total


def _table_bytes(conn: sqlite3.Connection) -> dict[str, int]:
    """dbstat per-table+index bytes (read-only); {} when unavailable."""
    try:
        rows = conn.execute(
            "SELECT name, SUM(pgsize) FROM dbstat GROUP BY name").fetchall()
    except sqlite3.Error:
        return {}
    sizes: dict[str, int] = {}
    for name, size in rows:
        base = name
        for tbl in GROWTH_TABLES:
            if name == tbl or name.startswith(tbl):
                base = tbl
                break
        sizes[base] = sizes.get(base, 0) + int(size)
    return sizes


def _gaps(conn: sqlite3.Connection, table: str, expected_s: float,
          multiplier: int, window_s: float, now_ms: int,
          limit_symbols: int, valid_only: bool) -> dict[str, Any]:
    cutoff = now_ms - int(window_s * 1000)
    threshold_ms = int(expected_s * multiplier * 1000)
    where = "WHERE ts >= ?" + (" AND is_valid=1" if valid_only else "")
    rows = conn.execute(
        f"""
        SELECT symbol, ts, prev FROM (
            SELECT symbol, ts,
                   LAG(ts) OVER (PARTITION BY symbol ORDER BY ts) AS prev
            FROM {table} {where}
        )
        WHERE prev IS NOT NULL AND ts - prev > ?
        """, (cutoff, threshold_ms)).fetchall()
    per_symbol: dict[str, list[float]] = {}
    for r in rows:
        per_symbol.setdefault(r["symbol"], []).append((r["ts"] - r["prev"]) / 1000.0)
    worst = sorted(
        ((sym, len(g), sum(g)) for sym, g in per_symbol.items()),
        key=lambda t: -t[2])[:limit_symbols]
    longest = max((max(g) for g in per_symbol.values()), default=0.0)
    return {"count": len(rows), "longest_s": longest,
            "worst_symbols": worst, "window_s": window_s,
            "threshold_s": threshold_ms / 1000.0,
            "valid_only": valid_only}


def data_quality(conn: sqlite3.Connection, db_path: str | Path,
                 now_ms: Optional[int] = None, gap_window_s: float = 3600.0,
                 limit_symbols: int = 10,
                 max_dup_scan_rows: int = 2_000_000) -> dict[str, Any]:
    """Rows per table, DB size, growth/day, gap summary, duplicate rate,
    invalid order-book row count. Heavy checks are skipped on large tables."""
    from config.settings import get_settings

    s = get_settings()
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    counts = {t: _count(conn, t) for t in ROW_COUNT_TABLES}

    size = _db_size_bytes(db_path)
    table_bytes = _table_bytes(conn) if size <= 1_000_000_000 else {}

    growth = []
    for table in GROWTH_TABLES:
        if counts.get(table, 0) == 0:
            continue
        row = conn.execute(
            f"SELECT MIN(ts), MAX(ts) FROM {table}").fetchone()
        if not row or row[0] is None:
            continue
        span_days = (row[1] - row[0]) / 86_400_000
        if span_days < 1 / 24:  # growth/day only meaningful for span >= 1h
            continue
        rpd = counts[table] / span_days
        avg_b = (table_bytes.get(table, 0) / counts[table]) if table_bytes else 0
        growth.append({"table": table, "rows_per_day": rpd,
                       "mb_per_day": rpd * avg_b / 1024 / 1024,
                       "span_days": span_days})

    gaps = {
        "lbank_market": _gaps(
            conn, "lbank_market", expected_interval_s("lbank_market", s),
            s.gap_multiplier, gap_window_s, now_ms, limit_symbols, False)
        if _table_exists(conn, "lbank_market") else None,
        "lbank_orderbook": _gaps(
            conn, "lbank_orderbook", expected_interval_s("lbank_orderbook", s),
            s.gap_multiplier, gap_window_s, now_ms, limit_symbols, True)
        if _table_exists(conn, "lbank_orderbook") else None,
    }

    duplicates: dict[str, Any] = {}
    for table in ("lbank_market", "lbank_orderbook"):
        n = counts.get(table, 0)
        if n == 0:
            duplicates[table] = {"duplicates": 0, "rate": 0.0, "scanned": True}
            continue
        if n > max_dup_scan_rows:
            duplicates[table] = {"duplicates": None, "rate": None,
                                 "scanned": False,
                                 "note": f"skipped ({n} rows; UNIQUE index active)"}
            continue
        dup = int(conn.execute(
            f"SELECT COUNT(*) - COUNT(DISTINCT symbol || '|' || ts) "
            f"FROM {table}").fetchone()[0])
        duplicates[table] = {"duplicates": dup, "rate": dup / n, "scanned": True}

    book_total = counts.get("lbank_orderbook", 0)
    invalid_books = 0
    if _table_exists(conn, "lbank_orderbook"):
        invalid_books = int(conn.execute(
            "SELECT COUNT(*) FROM lbank_orderbook WHERE is_valid=0").fetchone()[0])

    storage_view = object.__new__(Storage)
    storage_view.conn = conn
    storage_view.read_only = True
    return {"counts": counts, "db_size_bytes": size,
            "growth": growth, "gaps": gaps, "duplicates": duplicates,
            "book_total": book_total, "book_invalid": invalid_books,
            "book_valid": book_total - invalid_books,
            "book_age": storage_view.book_age_distribution(
                now_ms, s.book_stale_after_s),
            "symbol_history": storage_view.symbol_history_coverage(),
            "continuity": continuity_status(conn),
            "gap_window_s": gap_window_s}


# --------------------------------------------------------------- symbols ----

def _funding_label(fee_interval_s: Optional[float]) -> str:
    if not fee_interval_s:
        return "—"
    hours = fee_interval_s / 3600
    return f"{hours:g}h"


def symbols(conn: sqlite3.Connection, search: str = "",
            category: Optional[str] = None, limit: int = 500) -> list[dict]:
    """Latest bulk snapshot per symbol, tagged by category, with funding
    interval label (4h vs 8h from positionFeeTime). Bounded by `limit`."""
    if not _table_exists(conn, "lbank_market"):
        return []
    latest = conn.execute("SELECT MAX(ts) FROM lbank_market").fetchone()[0]
    if latest is None:
        return []
    sql = ("SELECT symbol, last_price, volume_24h, turnover_24h, funding_rate, "
           "fee_interval_s, instrument_status, last_time_s "
           "FROM lbank_market WHERE ts=?")
    params: list[Any] = [latest]
    if search.strip():
        sql += " AND symbol LIKE ?"
        params.append(f"%{search.strip().upper()}%")
    sql += " ORDER BY turnover_24h DESC NULLS LAST, symbol"
    from config.settings import get_settings

    overrides = get_settings().category_overrides
    out = []
    for r in conn.execute(sql, params):
        cat = classify(r["symbol"], overrides)
        if category and category != "all" and cat != category:
            continue
        out.append({
            "symbol": r["symbol"], "category": cat,
            "last_price": r["last_price"],
            "volume_24h": r["volume_24h"],
            "turnover_24h": r["turnover_24h"],
            "funding_rate": r["funding_rate"],
            "funding_interval": _funding_label(r["fee_interval_s"]),
            "fee_interval_s": r["fee_interval_s"],
            "instrument_status": r["instrument_status"],
            "last_time_s": r["last_time_s"],
        })
        if len(out) >= limit:
            break
    return out


def symbol_price_series(conn: sqlite3.Connection, symbol: str,
                        limit: int = 2000) -> list[tuple[int, float]]:
    """Most recent `limit` price points, oldest-first for charting."""
    if not _table_exists(conn, "lbank_market"):
        return []
    rows = conn.execute(
        "SELECT ts, last_price FROM lbank_market WHERE symbol=? "
        "AND last_price IS NOT NULL ORDER BY ts DESC LIMIT ?",
        (symbol, limit)).fetchall()
    return [(r["ts"], r["last_price"]) for r in reversed(rows)]


def _parse_book_payload(payload: Optional[str]) -> tuple[list[dict], list[dict]]:
    try:
        data = json.loads(payload or "{}")
    except (TypeError, ValueError):
        return [], []
    def levels(side: Any) -> list[dict]:
        out = []
        for lv in side or []:
            if isinstance(lv, (list, tuple)) and len(lv) >= 2:
                out.append({"price": lv[0], "volume": lv[1],
                            "orders": lv[2] if len(lv) > 2 else None})
            elif isinstance(lv, dict):
                out.append({"price": lv.get("price"), "volume": lv.get("volume"),
                            "orders": lv.get("orders")})
        return out
    return levels(data.get("bids")), levels(data.get("asks"))


def latest_valid_orderbook(conn: sqlite3.Connection, symbol: str,
                           now_ms: Optional[int] = None) -> Optional[dict]:
    """Latest is_valid=1 snapshot only (legacy invalid rows are ignored).

    S2.2: age/staleness use recv_ts; legacy request-start books are
    explicitly stale with unknown age, and spread/depth analytics are
    computed only for recv-stamped books."""
    if not _table_exists(conn, "lbank_orderbook"):
        return None
    from config.settings import get_settings

    stale_after_s = get_settings().book_stale_after_s
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(lbank_orderbook)")]
    recv_expr = "recv_ts" if "recv_ts" in cols else "NULL AS recv_ts"
    quality_expr = ("ts_quality" if "ts_quality" in cols
                    else "'request_start' AS ts_quality")
    request_expr = "request_ts" if "request_ts" in cols else "NULL AS request_ts"
    row = conn.execute(
        f"SELECT ts, depth, best_bid, best_ask, mid, imbalance, payload, "
        f"{recv_expr}, {quality_expr}, {request_expr} "
        "FROM lbank_orderbook WHERE symbol=? AND is_valid=1 "
        "ORDER BY ts DESC LIMIT 1", (symbol,)).fetchone()
    if row is None:
        return None
    bids, asks = _parse_book_payload(row["payload"])
    recv_ts = row["recv_ts"] if row["ts_quality"] == "recv" else None
    age_s = (max(0.0, (now_ms - recv_ts) / 1000.0)
             if recv_ts is not None else None)
    analytics = None
    if recv_ts is not None:
        def levels(items: list[dict]) -> tuple[OrderBookLevel, ...]:
            return tuple(
                OrderBookLevel(price=float(lv["price"]),
                               volume=float(lv["volume"]),
                               orders=lv.get("orders"))
                for lv in items
                if lv.get("price") is not None
                and lv.get("volume") is not None)
        analytics = analyze_orderbook(
            OrderBookSnapshot(
                symbol=symbol, ts_ms=row["ts"], depth=row["depth"] or 0,
                bids=levels(bids), asks=levels(asks),
                request_ts_ms=row["request_ts"], recv_ts_ms=recv_ts,
                ts_quality=row["ts_quality"]),
            now_ms, stale_after_s)
    return {"ts": row["ts"], "recv_ts": recv_ts,
            "ts_quality": row["ts_quality"], "depth": row["depth"],
            "best_bid": row["best_bid"], "best_ask": row["best_ask"],
            "mid": row["mid"], "imbalance": row["imbalance"],
            "spread": analytics.spread if analytics else None,
            "spread_bps": analytics.spread_bps if analytics else None,
            "bid_depth": analytics.bid_depth if analytics else None,
            "ask_depth": analytics.ask_depth if analytics else None,
            "total_depth": analytics.total_depth if analytics else None,
            "bids": bids, "asks": asks, "age_s": age_s,
            "stale": is_book_stale(recv_ts, now_ms, stale_after_s),
            "stale_after_s": stale_after_s}


def external_status(conn: sqlite3.Connection) -> dict[str, Any]:
    """External OI/funding coverage. ALWAYS labeled as external reference —
    NOT LBank data, and marked disabled / not live-verified. Includes
    fresh/stale quality split when the S2.1 metadata columns exist."""
    out: dict[str, Any] = {"label": EXTERNAL_LABEL, "oi_rows": 0,
                           "funding_rows": 0, "divergence_events": 0,
                           "by_exchange": {}, "last_oi_ts": None,
                           "last_oi_recv_ts": None,
                           "oi_quality": {}, "funding_quality": {}}
    if _table_exists(conn, "ext_oi"):
        out["oi_rows"] = _count(conn, "ext_oi")
        out["last_oi_ts"] = conn.execute(
            "SELECT MAX(ts) FROM ext_oi").fetchone()[0]
        out["by_exchange"] = {
            r["exchange"]: r["n"] for r in conn.execute(
                "SELECT exchange, COUNT(*) AS n FROM ext_oi GROUP BY exchange")}
        cols = [r[1] for r in conn.execute("PRAGMA table_info(ext_oi)")]
        if "quality" in cols:
            out["oi_quality"] = {
                f"{r['exchange']}:{r['quality']}": r["n"] for r in conn.execute(
                    "SELECT exchange, quality, COUNT(*) AS n FROM ext_oi "
                    "GROUP BY exchange, quality")}
            out["last_oi_recv_ts"] = conn.execute(
                "SELECT MAX(recv_ts) FROM ext_oi").fetchone()[0]
    if _table_exists(conn, "ext_funding"):
        out["funding_rows"] = _count(conn, "ext_funding")
        cols = [r[1] for r in conn.execute("PRAGMA table_info(ext_funding)")]
        if "quality" in cols:
            out["funding_quality"] = {
                f"{r['exchange']}:{r['quality']}": r["n"] for r in conn.execute(
                    "SELECT exchange, quality, COUNT(*) AS n FROM ext_funding "
                    "GROUP BY exchange, quality")}
    if _table_exists(conn, "divergence_events"):
        out["divergence_events"] = _count(conn, "divergence_events")
    return out


def shadow_status(signals_db_path: str | Path) -> dict[str, Any]:
    """S3 shadow signals summary (read-only). Edge unproven, probability
    uncalibrated, fees unconfirmed — display only, no trading controls."""
    out: dict[str, Any] = {
        "available": False, "signals": 0, "open_positions": [],
        "closed_positions": 0, "net_pnl_usd": 0.0, "by_hypothesis": {},
        "risk_verdicts": {}, "signal_status": {},
        "note": "shadow signal-only; edge unproven; probability "
                "uncalibrated; modeled fees unconfirmed",
    }
    path = Path(signals_db_path)
    if not path.exists():
        return out
    conn = connect_ro(path)
    try:
        if not _table_exists(conn, "signals"):
            return out
        out["available"] = True
        out["signals"] = _count(conn, "signals")
        out["closed_positions"] = conn.execute(
            "SELECT COUNT(*) FROM shadow_positions WHERE status='closed'"
        ).fetchone()[0]
        out["net_pnl_usd"] = float(conn.execute(
            "SELECT COALESCE(SUM(net_pnl),0) FROM signal_outcomes"
        ).fetchone()[0])
        out["open_positions"] = [dict(r) for r in conn.execute(
            "SELECT symbol, hypothesis, direction, entry_ts, entry_price, "
            "stop_loss, take_profit, notional_usd, leverage "
            "FROM shadow_positions WHERE status='open' "
            "ORDER BY entry_ts LIMIT 50")]
        for r in conn.execute(
                "SELECT hypothesis, COUNT(*) n, "
                "COALESCE(SUM(o.net_pnl),0) pnl FROM signals s "
                "LEFT JOIN signal_outcomes o ON o.signal_id=s.signal_id "
                "GROUP BY hypothesis"):
            out["by_hypothesis"][r["hypothesis"]] = {
                "signals": r["n"], "net_pnl_usd": float(r["pnl"])}
        for r in conn.execute(
                "SELECT verdict, COUNT(*) n FROM risk_decisions "
                "GROUP BY verdict"):
            out["risk_verdicts"][r["verdict"]] = r["n"]
        for r in conn.execute(
                "SELECT status, COUNT(*) n FROM signals GROUP BY status"):
            out["signal_status"][r["status"]] = r["n"]
        return out
    finally:
        conn.close()


def backtest_status(signals_db_path: str | Path) -> dict[str, Any]:
    """Latest S4 backtest summary (read-only). Synthetic-validation
    only until real data is collected; assumptions stay labeled."""
    out: dict[str, Any] = {
        "available": False, "run_id": None, "created_ts": None,
        "assumptions": {}, "metrics": {}, "quality_warnings": [],
        "calibration_models": [],
        "note": "S4 offline replay; nothing executes; fees/slippage/"
                "funding are assumptions; tiny samples prove nothing",
    }
    path = Path(signals_db_path)
    if not path.exists():
        return out
    conn = connect_ro(path)
    try:
        if not _table_exists(conn, "backtest_runs"):
            return out
        row = conn.execute(
            "SELECT run_id, created_ts, config_json, metrics_json, "
            "quality_json FROM backtest_runs "
            "ORDER BY created_ts DESC LIMIT 1").fetchone()
        if row is None:
            return out
        out["available"] = True
        out["run_id"] = row["run_id"]
        out["created_ts"] = row["created_ts"]
        out["assumptions"] = json.loads(row["config_json"] or "{}")
        out["metrics"] = json.loads(row["metrics_json"] or "{}")
        quality = json.loads(row["quality_json"] or "{}")
        out["quality_warnings"] = quality.get("warnings", [])
        if _table_exists(conn, "calibration_models"):
            out["calibration_models"] = [
                {"model_id": r["model_id"], "method": r["method"],
                 "train_start_ts": r["train_start_ts"],
                 "train_end_ts": r["train_end_ts"]}
                for r in conn.execute(
                    "SELECT model_id, method, train_start_ts, "
                    "train_end_ts FROM calibration_models "
                    "WHERE run_id=? ORDER BY method", (row["run_id"],))]
        return out
    finally:
        conn.close()


def continuity_status(conn: sqlite3.Connection,
                      days: int = 7) -> dict[str, Any]:
    """S4.1 continuity/coverage summary (read-only, bounded).

    Raw recent data + indefinite 1m/5m aggregates + protected raw
    event windows. Missing aggregate tables (pre-S4.1 DB) report zeros
    instead of crashing; nothing is created or migrated here."""
    from data.retention import continuity_report

    report = continuity_report(conn, days=days)
    layers = []
    for layer, info in report["layers"].items():
        per_day = info.get("per_day") or []
        layers.append({
            "layer": layer, "rows": info["rows"],
            "symbols": info["symbols"],
            "first_ts": info["first_ts"], "last_ts": info["last_ts"],
            "gap_bars": info["gap_bars"],
            "latest_day_bucket_coverage": (
                per_day[-1]["bucket_coverage"] if per_day else None),
        })
    return {
        "layers": layers,
        "worst_symbol_gaps": report["worst_symbol_gaps"],
        "protected_event_windows": report["protected_event_windows"],
        "db_bytes": report["bytes"]["db_bytes"],
        "freelist_bytes": report["bytes"]["freelist_bytes"],
        "table_bytes": report["bytes"]["table_bytes"],
        "note": report["note"],
    }


def ml_status(signals_db_path: str | Path) -> dict[str, Any]:
    """ML layer summary (read-only): latest registry model, metrics,
    sample size, warnings. ML probability is shadow logging only and
    never replaces rule score / cost gate / risk manager."""
    out: dict[str, Any] = {
        "available": False, "models": 0, "predictions": 0,
        "latest_model": None,
        "note": "ML shadow probability only; disabled by default "
                "(ML_ENABLE=false); edge unproven until evaluated "
                "on later real data",
    }
    path = Path(signals_db_path)
    if not path.exists():
        return out
    conn = connect_ro(path)
    try:
        if not _table_exists(conn, "ml_models"):
            return out
        out["available"] = True
        out["models"] = _count(conn, "ml_models")
        if _table_exists(conn, "ml_predictions"):
            out["predictions"] = _count(conn, "ml_predictions")
        row = conn.execute(
            "SELECT model_id, created_ts, kind, version, "
            "feature_schema_version, metrics_json, metadata_json "
            "FROM ml_models ORDER BY created_ts DESC, model_id DESC "
            "LIMIT 1").fetchone()
        if row is not None:
            metrics = json.loads(row["metrics_json"] or "{}")
            metadata = json.loads(row["metadata_json"] or "{}")
            kind = row["kind"]
            test = (metrics.get(kind, {}).get("test", {})
                    .get("calibrated", {}))
            dataset = metadata.get("dataset", {})
            out["latest_model"] = {
                "model_id": row["model_id"],
                "created_ts": row["created_ts"],
                "kind": kind,
                "version": row["version"],
                "feature_schema_version":
                    row["feature_schema_version"],
                "labeled_samples": dataset.get("labeled"),
                "days_span": dataset.get("days_span"),
                "split_counts": metadata.get("split_counts", {}),
                "test_auc": test.get("auc"),
                "test_brier": test.get("brier"),
                "test_n": test.get("n"),
                "warnings": metadata.get("warnings", []),
            }
        return out
    finally:
        conn.close()


def paper_status(signals_db_path: str | Path,
                 account_id: str | None = None) -> dict[str, Any]:
    """Stage-7 paper account summary (read-only, display only).

    Simulated fills are modeled, not exchange-verified. Risk/SL/TP
    settings are shown from config in the UI and are NOT editable
    here: changing them goes through .env/CLI so every change is
    explicit and audited in paper_audit.
    """
    out: dict[str, Any] = {
        "available": False, "account": None, "open_positions": [],
        "recent_orders": [], "recent_fills": [],
        "closed_positions": 0, "closed_net_pnl_usd": 0.0,
        "order_status": {}, "latest_comparison": None,
        "note": "paper simulated fills only; modeled, not "
                "exchange-verified; fees/slippage/funding are "
                "assumptions; live trading blocked",
    }
    path = Path(signals_db_path)
    if not path.exists():
        return out
    conn = connect_ro(path)
    try:
        if not _table_exists(conn, "paper_accounts"):
            return out
        if account_id:
            row = conn.execute(
                "SELECT * FROM paper_accounts WHERE account_id=?",
                (account_id,)).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM paper_accounts ORDER BY created_ts "
                "LIMIT 1").fetchone()
        if row is None:
            return out
        out["available"] = True
        account = dict(row)
        account_id = account["account_id"]
        unrealized = 0.0
        if _table_exists(conn, "paper_positions"):
            unrealized = float(conn.execute(
                "SELECT COALESCE(SUM(unrealized_pnl),0) "
                "FROM paper_positions WHERE account_id=? "
                "AND status='open'", (account_id,)).fetchone()[0])
            out["open_positions"] = [dict(r) for r in conn.execute(
                "SELECT symbol, hypothesis, direction, entry_ts, "
                "entry_price, mark_price, stop_loss, take_profit, qty, "
                "notional_usd, leverage, margin_usd, unrealized_pnl, "
                "fees_usd, funding_usd FROM paper_positions "
                "WHERE account_id=? AND status='open' "
                "ORDER BY entry_ts LIMIT 50", (account_id,))]
            closed = conn.execute(
                "SELECT COUNT(*) n, COALESCE(SUM(net_pnl),0) pnl "
                "FROM paper_positions WHERE account_id=? "
                "AND status='closed'", (account_id,)).fetchone()
            out["closed_positions"] = closed["n"]
            out["closed_net_pnl_usd"] = float(closed["pnl"])
        account["unrealized_pnl_usd"] = unrealized
        account["equity_usd"] = float(account["cash_usd"] or 0) \
            + float(account["margin_usd"] or 0) + unrealized
        out["account"] = account
        if _table_exists(conn, "orders"):
            out["recent_orders"] = [dict(r) for r in conn.execute(
                "SELECT order_id, symbol, kind, side, qty, filled_qty, "
                "avg_fill_price, status, reason, created_ts "
                "FROM orders WHERE account_id=? "
                "ORDER BY created_ts DESC LIMIT 50", (account_id,))]
            for r in conn.execute(
                    "SELECT status, COUNT(*) n FROM orders "
                    "WHERE account_id=? GROUP BY status", (account_id,)):
                out["order_status"][r["status"]] = r["n"]
        if _table_exists(conn, "fills"):
            out["recent_fills"] = [dict(r) for r in conn.execute(
                "SELECT fill_id, order_id, symbol, side, qty, price, "
                "fee_usd, slippage_usd, ts FROM fills "
                "WHERE account_id=? ORDER BY ts DESC LIMIT 50",
                (account_id,))]
        if _table_exists(conn, "paper_comparisons"):
            comp = conn.execute(
                "SELECT comparison_id, created_ts, start_ms, end_ms, "
                "report_json FROM paper_comparisons "
                "WHERE account_id=? ORDER BY created_ts DESC LIMIT 1",
                (account_id,)).fetchone()
            if comp is not None:
                report = json.loads(comp["report_json"] or "{}")
                out["latest_comparison"] = {
                    "comparison_id": comp["comparison_id"],
                    "created_ts": comp["created_ts"],
                    "start_ms": comp["start_ms"],
                    "end_ms": comp["end_ms"],
                    "paper": report.get("paper", {}),
                    "backtest": report.get("backtest", {}),
                    "net_pnl_diff_usd": report.get("net_pnl_diff_usd"),
                    "matched": len(report.get("matched", [])),
                    "missed_in_paper": len(
                        report.get("missed_in_paper", [])),
                    "extra_in_paper": len(
                        report.get("extra_in_paper", [])),
                    "note": report.get("note", ""),
                }
        return out
    finally:
        conn.close()


def execution_status(signals_db_path: str | Path,
                     settings=None) -> dict[str, Any]:
    """Stage-8 execution-prep status (read-only).

    Gates state + mock/paper audit counts. Live is impossible:
    private LBank futures API UNCONFIRMED, code-level flag False.
    """
    from config.settings import get_settings
    from strategy.execution import execution_prep_status
    audit: dict[str, Any] = {"entries": 0, "by_action": {},
                             "by_adapter": {}}
    path = Path(signals_db_path)
    if path.exists():
        conn = connect_ro(path)
        try:
            if _table_exists(conn, "execution_audit"):
                audit["by_action"] = {
                    r[0]: r[1] for r in conn.execute(
                        "SELECT action, COUNT(*) FROM execution_audit "
                        "GROUP BY action")}
                audit["by_adapter"] = {
                    r[0]: r[1] for r in conn.execute(
                        "SELECT adapter, COUNT(*) FROM execution_audit "
                        "GROUP BY adapter")}
                audit["entries"] = sum(audit["by_action"].values())
        finally:
            conn.close()
    return execution_prep_status(settings or get_settings(), audit)
