"""Liquidity tiering + signal event clustering (improvement Stage 3;
top-4 suggestion: liquidity tiering of ~839 symbols + signal
dedupe/clustering into events).

Why: most of the ~839 collected symbols are thin/noisy, and the
detector fires repeatedly on the same move, so 70k signals are far
from 70k independent samples. This module (offline only, sources
read read-only, writes only to its own tiers DB):

- assigns each symbol a deterministic liquidity tier 1/2/3 from
  median spread (bps), near-mid book depth (USD), 24h turnover,
  market gap rate and book staleness over a stated window, using
  ``book_agg_1m``/``market_bars_1m`` aggregates when present and
  falling back to raw ``lbank_orderbook``/``lbank_market``
  snapshots otherwise;
- clusters overlapping signals (same symbol + direction, chained
  gaps <= ``window_min``, default 15 min) into event clusters with
  deterministic ids ``symbol|direction|cluster_start_ts`` and the
  first signal as representative, so audit/ML can bootstrap or
  group-split by event instead of pretending duplicates are
  independent.

Tier thresholds are absolute, documented in ``TierConfig`` and
stored with every run; they are a prioritisation heuristic, not a
validated edge claim. A symbol with no usable book data is tier 3
with reason ``no_book_data`` — never silently dropped. Depth from
aggregates is approximate USD (median total base-qty depth x
median last price; level volumes are assumed base quantities, the
same unverified-units caveat as labeling/book analytics); raw
depth is summed over levels within ``near_mid_bps`` of mid.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

TIER_VERSION = "tier-v1"
CLUSTER_VERSION = "cluster-v1"


@dataclass
class TierConfig:
    # Tier 1 (liquid): all must hold.
    t1_max_spread_bps: float = 5.0
    t1_min_depth_usd: float = 50_000.0
    t1_min_turnover_24h: float = 1_000_000.0
    t1_max_gap_rate: float = 0.05
    t1_max_stale_fraction: float = 0.2
    # Tier 2 (tradable with care): all must hold, else tier 3.
    t2_max_spread_bps: float = 20.0
    t2_min_depth_usd: float = 5_000.0
    t2_min_turnover_24h: float = 100_000.0
    t2_max_gap_rate: float = 0.2
    t2_max_stale_fraction: float = 0.5
    near_mid_bps: float = 50.0     # raw depth band around mid
    gap_threshold_s: float = 30.0  # raw market gap definition
    book_stale_after_s: float = 90.0
    tier_version: str = TIER_VERSION

    def as_dict(self) -> dict:
        return dict(self.__dict__)

    def config_hash(self) -> str:
        blob = json.dumps(self.as_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def _open_readonly(path: Path | str) -> sqlite3.Connection:
    uri = f"file:{Path(path).resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only=ON")
    conn.row_factory = sqlite3.Row
    return conn


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}


def _median(xs: Sequence[float]) -> Optional[float]:
    vals = [float(x) for x in xs if x is not None]
    return statistics.median(vals) if vals else None


# ------------------------------------------------------------------ tiers

def assign_tier(metrics: dict, config: TierConfig) -> tuple[int, list[str]]:
    """Deterministic absolute thresholds; reasons explain demotion."""
    reasons: list[str] = []
    spread = metrics.get("median_spread_bps")
    depth = metrics.get("median_depth_usd")
    turnover = metrics.get("median_turnover_24h")
    gap = metrics.get("gap_rate")
    stale = metrics.get("stale_fraction")
    if spread is None or depth is None:
        return 3, ["no_book_data"]

    def fails(limit_spread, min_depth, min_turn, max_gap, max_stale):
        out = []
        if spread > limit_spread:
            out.append(f"spread_bps>{limit_spread:g}")
        if depth < min_depth:
            out.append(f"depth_usd<{min_depth:g}")
        if turnover is None or turnover < min_turn:
            out.append(f"turnover_24h<{min_turn:g}")
        if gap is not None and gap > max_gap:
            out.append(f"gap_rate>{max_gap:g}")
        if stale is not None and stale > max_stale:
            out.append(f"stale_fraction>{max_stale:g}")
        return out

    if not fails(config.t1_max_spread_bps, config.t1_min_depth_usd,
                 config.t1_min_turnover_24h, config.t1_max_gap_rate,
                 config.t1_max_stale_fraction):
        return 1, []
    reasons = fails(config.t2_max_spread_bps, config.t2_min_depth_usd,
                    config.t2_min_turnover_24h, config.t2_max_gap_rate,
                    config.t2_max_stale_fraction)
    if not reasons:
        return 2, ["below_tier1_thresholds"]
    return 3, reasons


def liquidity_score(metrics: dict) -> Optional[float]:
    """Continuous ordering score (higher = more liquid).

    log10 depth + log10 turnover, penalised by spread/gap/stale.
    For ranking inside a tier only; tier itself is threshold-based."""
    depth = metrics.get("median_depth_usd")
    turnover = metrics.get("median_turnover_24h")
    if depth is None or turnover is None:
        return None
    score = math.log10(max(depth, 1.0)) + math.log10(max(turnover, 1.0))
    score -= 0.05 * min(metrics.get("median_spread_bps") or 100.0, 100.0)
    score -= 2.0 * (metrics.get("gap_rate") or 0.0)
    score -= 1.0 * (metrics.get("stale_fraction") or 0.0)
    return round(score, 6)


def _metrics_from_aggregates(conn, start_ms, end_ms) -> dict[str, dict]:
    market: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for r in conn.execute(
            "SELECT symbol, last_close, turnover_24h_last, "
            "volume_24h_last, gap_flag, sample_count, "
            "expected_sample_count FROM market_bars_1m "
            "WHERE bar_start_ts>=? AND bar_start_ts<?",
            (start_ms, end_ms)):
        market[r["symbol"]].append(r)
    book: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for r in conn.execute(
            "SELECT symbol, spread_bps_mean, total_depth_mean, "
            "stale_fraction, gap_flag, last_recv_ts FROM book_agg_1m "
            "WHERE bar_start_ts>=? AND bar_start_ts<?",
            (start_ms, end_ms)):
        book[r["symbol"]].append(r)
    out: dict[str, dict] = {}
    for symbol in sorted(set(market) | set(book)):
        mrows, brows = market.get(symbol, []), book.get(symbol, [])
        price = _median([r["last_close"] for r in mrows])
        depth_qty = _median([r["total_depth_mean"] for r in brows])
        expected = sum(r["expected_sample_count"] or 0 for r in mrows)
        samples = sum(r["sample_count"] or 0 for r in mrows)
        out[symbol] = {
            "symbol": symbol, "source": "aggregates_1m",
            "median_spread_bps": _median(
                [r["spread_bps_mean"] for r in brows]),
            "median_depth_usd": (depth_qty * price
                                 if depth_qty is not None
                                 and price else None),
            "median_turnover_24h": _median(
                [r["turnover_24h_last"] for r in mrows]),
            "median_volume_24h": _median(
                [r["volume_24h_last"] for r in mrows]),
            "gap_rate": (statistics.fmean(
                [r["gap_flag"] for r in mrows]) if mrows else None),
            "stale_fraction": _median(
                [r["stale_fraction"] for r in brows]),
            "market_coverage": (samples / expected
                                if expected else None),
            "n_market_bars": len(mrows), "n_book_bars": len(brows),
            "last_book_recv_ts": max(
                (r["last_recv_ts"] for r in brows
                 if r["last_recv_ts"] is not None), default=None),
        }
    return out


def _near_mid_depth_usd(payload: Optional[str], mid: Optional[float],
                        near_mid_bps: float) -> float:
    if not mid:
        return 0.0
    try:
        data = json.loads(payload or "{}")
    except (TypeError, ValueError):
        return 0.0
    band = mid * near_mid_bps / 10_000.0
    total = 0.0
    for side in ("bids", "asks"):
        for lv in data.get(side) or []:
            if isinstance(lv, (list, tuple)) and len(lv) >= 2:
                try:
                    price, vol = float(lv[0]), float(lv[1])
                except (TypeError, ValueError):
                    continue
                if price > 0 and vol > 0 and abs(price - mid) <= band:
                    total += price * vol
    return total


def _metrics_from_raw(conn, start_ms, end_ms,
                      config: TierConfig) -> dict[str, dict]:
    tables = _tables(conn)
    market: dict[str, list[sqlite3.Row]] = defaultdict(list)
    if "lbank_market" in tables:
        cols = {r[1] for r in conn.execute(
            "PRAGMA table_info(lbank_market)")}
        ts_col = "recv_ts" if "recv_ts" in cols else "ts"
        for r in conn.execute(
                f"SELECT symbol, {ts_col} AS ts, turnover_24h, "
                f"volume_24h FROM lbank_market WHERE {ts_col}>=? "
                f"AND {ts_col}<? AND {ts_col} IS NOT NULL "
                "ORDER BY symbol, ts", (start_ms, end_ms)):
            market[r["symbol"]].append(r)
    book: dict[str, list[sqlite3.Row]] = defaultdict(list)
    if "lbank_orderbook" in tables:
        cols = {r[1] for r in conn.execute(
            "PRAGMA table_info(lbank_orderbook)")}
        ts_col = "recv_ts" if "recv_ts" in cols else "ts"
        valid = "AND is_valid=1" if "is_valid" in cols else ""
        for r in conn.execute(
                f"SELECT symbol, {ts_col} AS ts, best_bid, best_ask, "
                f"mid, payload FROM lbank_orderbook WHERE {ts_col}>=? "
                f"AND {ts_col}<? AND {ts_col} IS NOT NULL {valid} "
                "ORDER BY symbol, ts", (start_ms, end_ms)):
            book[r["symbol"]].append(r)
    out: dict[str, dict] = {}
    for symbol in sorted(set(market) | set(book)):
        mrows, brows = market.get(symbol, []), book.get(symbol, [])
        mts = [int(r["ts"]) for r in mrows]
        gaps = sum(1 for a, b in zip(mts, mts[1:])
                   if b - a > config.gap_threshold_s * 1000)
        bts = [int(r["ts"]) for r in brows]
        stale = sum(1 for a, b in zip(bts, bts[1:])
                    if b - a > config.book_stale_after_s * 1000)
        spreads = [((r["best_ask"] - r["best_bid"]) / r["mid"] * 10_000.0)
                   for r in brows
                   if r["best_bid"] and r["best_ask"] and r["mid"]]
        out[symbol] = {
            "symbol": symbol, "source": "raw_snapshots",
            "median_spread_bps": _median(spreads),
            "median_depth_usd": _median([
                _near_mid_depth_usd(r["payload"], r["mid"],
                                    config.near_mid_bps)
                for r in brows]) if brows else None,
            "median_turnover_24h": _median(
                [r["turnover_24h"] for r in mrows]),
            "median_volume_24h": _median(
                [r["volume_24h"] for r in mrows]),
            "gap_rate": (gaps / (len(mts) - 1)
                         if len(mts) > 1 else None),
            "stale_fraction": (stale / (len(bts) - 1)
                               if len(bts) > 1 else None),
            "market_coverage": None,
            "n_market_bars": len(mrows), "n_book_bars": len(brows),
            "last_book_recv_ts": bts[-1] if bts else None,
        }
    return out


def compute_tiers(bot_db: Path | str, start_ms: int, end_ms: int,
                  config: Optional[TierConfig] = None) -> list[dict]:
    """Per-symbol tier rows for [start_ms, end_ms); source read-only."""
    config = config or TierConfig()
    conn = _open_readonly(bot_db)
    try:
        tables = _tables(conn)
        if {"market_bars_1m", "book_agg_1m"} <= tables:
            metrics = _metrics_from_aggregates(conn, start_ms, end_ms)
            if not metrics:  # aggregates exist but window empty
                metrics = _metrics_from_raw(conn, start_ms, end_ms, config)
        else:
            metrics = _metrics_from_raw(conn, start_ms, end_ms, config)
    finally:
        conn.close()
    rows = []
    for symbol in sorted(metrics):
        m = metrics[symbol]
        tier, reasons = assign_tier(m, config)
        rows.append({**m, "tier": tier, "tier_reasons": reasons,
                     "liquidity_score": liquidity_score(m),
                     "window_start_ts": start_ms,
                     "window_end_ts": end_ms,
                     "tier_version": config.tier_version})
    rows.sort(key=lambda r: (r["tier"],
                             -(r["liquidity_score"] or -1e18),
                             r["symbol"]))
    return rows


_TIER_SCHEMA = """
CREATE TABLE IF NOT EXISTS symbol_tiers (
    symbol TEXT NOT NULL, tier INTEGER NOT NULL,
    tier_version TEXT NOT NULL, computed_at INTEGER NOT NULL,
    window_start_ts INTEGER NOT NULL, window_end_ts INTEGER NOT NULL,
    source TEXT, median_spread_bps REAL, median_depth_usd REAL,
    median_turnover_24h REAL, median_volume_24h REAL,
    gap_rate REAL, stale_fraction REAL, market_coverage REAL,
    n_market_bars INTEGER, n_book_bars INTEGER,
    last_book_recv_ts INTEGER, liquidity_score REAL,
    tier_reasons TEXT, config_hash TEXT,
    PRIMARY KEY (symbol, tier_version, window_start_ts, window_end_ts)
);
CREATE TABLE IF NOT EXISTS tier_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT, computed_at INTEGER,
    window_start_ts INTEGER, window_end_ts INTEGER,
    tier_version TEXT, config_json TEXT, config_hash TEXT,
    n_symbols INTEGER, n_tier1 INTEGER, n_tier2 INTEGER,
    n_tier3 INTEGER
);
"""


def store_tiers(rows: Sequence[dict], out_db: Path | str,
                config: Optional[TierConfig] = None,
                computed_at: Optional[int] = None) -> dict:
    config = config or TierConfig()
    computed_at = computed_at or int(time.time() * 1000)
    Path(out_db).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(out_db))
    try:
        conn.executescript(_TIER_SCHEMA)
        for r in rows:
            conn.execute(
                "INSERT OR REPLACE INTO symbol_tiers VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (r["symbol"], r["tier"], r["tier_version"], computed_at,
                 r["window_start_ts"], r["window_end_ts"], r["source"],
                 r["median_spread_bps"], r["median_depth_usd"],
                 r["median_turnover_24h"], r["median_volume_24h"],
                 r["gap_rate"], r["stale_fraction"],
                 r["market_coverage"], r["n_market_bars"],
                 r["n_book_bars"], r["last_book_recv_ts"],
                 r["liquidity_score"], json.dumps(r["tier_reasons"]),
                 config.config_hash()))
        counts = {t: sum(1 for r in rows if r["tier"] == t)
                  for t in (1, 2, 3)}
        conn.execute(
            "INSERT INTO tier_runs (computed_at, window_start_ts, "
            "window_end_ts, tier_version, config_json, config_hash, "
            "n_symbols, n_tier1, n_tier2, n_tier3) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (computed_at,
             rows[0]["window_start_ts"] if rows else None,
             rows[0]["window_end_ts"] if rows else None,
             config.tier_version,
             json.dumps(config.as_dict(), sort_keys=True),
             config.config_hash(), len(rows),
             counts[1], counts[2], counts[3]))
        conn.commit()
    finally:
        conn.close()
    return {"n_symbols": len(rows), "tier_counts": counts,
            "computed_at": computed_at,
            "config_hash": config.config_hash()}


def load_tiers(tiers_db: Path | str) -> dict[str, int]:
    """Latest tier per symbol (for labeling/audit joins)."""
    if not Path(tiers_db).exists():
        return {}
    conn = _open_readonly(tiers_db)
    try:
        if "symbol_tiers" not in _tables(conn):
            return {}
        return {r["symbol"]: int(r["tier"]) for r in conn.execute(
            "SELECT symbol, tier FROM symbol_tiers WHERE "
            "(symbol, computed_at) IN (SELECT symbol, "
            "MAX(computed_at) FROM symbol_tiers GROUP BY symbol)")}
    finally:
        conn.close()


# ------------------------------------------------------------- clustering

def cluster_signals(signals: Sequence[dict],
                    window_min: float = 15.0) -> tuple[list[dict],
                                                         list[dict]]:
    """Chain same symbol+direction signals with gaps <= window.

    Returns (mapping rows, cluster stat rows). Deterministic:
    ordering by (decision_ts, signal_id); cluster_id =
    ``symbol|direction|start_ts``; representative = first signal."""
    window_ms = int(window_min * 60_000)
    ordered = sorted(
        signals,
        key=lambda s: (str(s.get("symbol")),
                       str(s.get("direction") or "unknown"),
                       int(s["decision_ts"]), str(s["signal_id"])))
    mapping: list[dict] = []
    clusters: list[dict] = []
    current: Optional[dict] = None
    prev_ts: Optional[int] = None
    for s in ordered:
        symbol = str(s.get("symbol"))
        direction = str(s.get("direction") or "unknown")
        ts = int(s["decision_ts"])
        if (current is None or current["symbol"] != symbol
                or current["direction"] != direction
                or prev_ts is None or ts - prev_ts > window_ms):
            current = {
                "cluster_id": f"{symbol}|{direction}|{ts}",
                "symbol": symbol, "direction": direction,
                "start_ts": ts, "end_ts": ts, "size": 0,
                "representative_signal_id": str(s["signal_id"]),
                "window_min": window_min,
                "cluster_version": CLUSTER_VERSION,
            }
            clusters.append(current)
        current["end_ts"] = ts
        current["size"] += 1
        mapping.append({
            "signal_id": str(s["signal_id"]),
            "cluster_id": current["cluster_id"],
            "symbol": symbol, "direction": direction,
            "decision_ts": ts,
            "is_representative": int(
                str(s["signal_id"])
                == current["representative_signal_id"]),
            "window_min": window_min,
            "cluster_version": CLUSTER_VERSION,
        })
        prev_ts = ts
    for c in clusters:
        c["span_ms"] = c["end_ts"] - c["start_ts"]
    return mapping, clusters


def load_signals(signals_db: Path | str) -> list[dict]:
    """Signals from signals.db, or distinct signals from labels.db."""
    conn = _open_readonly(signals_db)
    try:
        tables = _tables(conn)
        if "signals" in tables:
            rows = conn.execute(
                "SELECT signal_id, symbol, direction, decision_ts "
                "FROM signals WHERE decision_ts IS NOT NULL "
                "ORDER BY decision_ts, signal_id").fetchall()
        elif "signal_labels" in tables:
            rows = conn.execute(
                "SELECT signal_id, symbol, direction, "
                "MIN(decision_ts) AS decision_ts FROM signal_labels "
                "GROUP BY signal_id, symbol, direction "
                "ORDER BY decision_ts, signal_id").fetchall()
        else:
            raise ValueError(
                f"no signals/signal_labels table in {signals_db}")
        return [dict(r) for r in rows]
    finally:
        conn.close()


_CLUSTER_SCHEMA = """
CREATE TABLE IF NOT EXISTS signal_clusters (
    cluster_id TEXT NOT NULL, symbol TEXT, direction TEXT,
    start_ts INTEGER, end_ts INTEGER, span_ms INTEGER, size INTEGER,
    representative_signal_id TEXT, window_min REAL,
    cluster_version TEXT, computed_at INTEGER,
    PRIMARY KEY (cluster_id, window_min, cluster_version)
);
CREATE TABLE IF NOT EXISTS signal_cluster_map (
    signal_id TEXT NOT NULL, cluster_id TEXT NOT NULL,
    symbol TEXT, direction TEXT, decision_ts INTEGER,
    is_representative INTEGER, window_min REAL,
    cluster_version TEXT, computed_at INTEGER,
    PRIMARY KEY (signal_id, window_min, cluster_version)
);
CREATE INDEX IF NOT EXISTS idx_cluster_map_cluster
    ON signal_cluster_map(cluster_id);
"""


def store_clusters(mapping: Sequence[dict], clusters: Sequence[dict],
                   out_db: Path | str,
                   computed_at: Optional[int] = None) -> dict:
    computed_at = computed_at or int(time.time() * 1000)
    Path(out_db).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(out_db))
    try:
        conn.executescript(_CLUSTER_SCHEMA)
        if mapping:
            conn.execute(
                "DELETE FROM signal_cluster_map WHERE window_min=? "
                "AND cluster_version=?",
                (mapping[0]["window_min"], CLUSTER_VERSION))
            conn.execute(
                "DELETE FROM signal_clusters WHERE window_min=? "
                "AND cluster_version=?",
                (mapping[0]["window_min"], CLUSTER_VERSION))
        conn.executemany(
            "INSERT OR REPLACE INTO signal_clusters VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?)",
            [(c["cluster_id"], c["symbol"], c["direction"],
              c["start_ts"], c["end_ts"], c["span_ms"], c["size"],
              c["representative_signal_id"], c["window_min"],
              c["cluster_version"], computed_at) for c in clusters])
        conn.executemany(
            "INSERT OR REPLACE INTO signal_cluster_map VALUES "
            "(?,?,?,?,?,?,?,?,?)",
            [(m["signal_id"], m["cluster_id"], m["symbol"],
              m["direction"], m["decision_ts"],
              m["is_representative"], m["window_min"],
              m["cluster_version"], computed_at) for m in mapping])
        conn.commit()
    finally:
        conn.close()
    sizes = [c["size"] for c in clusters]
    return {
        "n_signals": len(mapping), "n_clusters": len(clusters),
        "max_cluster_size": max(sizes) if sizes else 0,
        "median_cluster_size": (statistics.median(sizes)
                                if sizes else None),
        "singleton_fraction": (
            sum(1 for s in sizes if s == 1) / len(sizes)
            if sizes else None),
        "computed_at": computed_at,
    }


def load_cluster_map(clusters_db: Path | str,
                     window_min: Optional[float] = None
                     ) -> dict[str, str]:
    """signal_id -> cluster_id (latest window if unspecified)."""
    if not Path(clusters_db).exists():
        return {}
    conn = _open_readonly(clusters_db)
    try:
        if "signal_cluster_map" not in _tables(conn):
            return {}
        if window_min is None:
            row = conn.execute(
                "SELECT window_min FROM signal_cluster_map "
                "ORDER BY computed_at DESC LIMIT 1").fetchone()
            if row is None:
                return {}
            window_min = row[0]
        return {r["signal_id"]: r["cluster_id"] for r in conn.execute(
            "SELECT signal_id, cluster_id FROM signal_cluster_map "
            "WHERE window_min=? AND cluster_version=?",
            (window_min, CLUSTER_VERSION))}
    finally:
        conn.close()
