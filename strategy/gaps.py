"""Gap-effect modeling, coverage reporting and veto audit.

Stage 5 (final top-6 item) of the 2026-12-30 improvement plan
(DeepSeek + Grok): gaps are not just deleted, their *effect* is
measured; coverage is reported per day/tier; risk-manager vetoes get
structured reasons and a counterfactual audit from Stage 1 labels
(which already include vetoed / cost-rejected signals).

What this module does, offline and read-only on every source DB:

- Coverage: per UTC day and per liquidity tier, labeled / unknown
  (gap) / pending / unfilled rates from ``signal_labels``; when a
  bot.db *copy* with 1m aggregates is supplied, market cadence
  estimate, aggregate gap-flag rate and book valid fraction
  (1 - stale_fraction, sample-weighted) per day.
- Gap effect: gap-adjacent labels (gap unknown, or a labeled horizon
  whose largest in-horizon poll gap exceeded ``adjacent_gap_s``)
  versus non-gap labels — volatility proxy (BTC 60m vol at decision
  time), spread/cost proxy, direction mix and median net. A bias
  flag fires when gap periods skew high-volatility, i.e. deleting
  them would bias the retained sample calm.
- Inverse-propensity sample weights by volatility bucket: propensity
  = P(labeled | labeled or gap-unknown, bucket); labeled rows get
  weight proportional to 1/propensity (Hajek-normalised to mean 1,
  capped). Stored in a separate ``signal_sample_weights`` table.
  Default weight is exactly 1.0 (missing vol, tiny bucket, or no
  gap-unknown rows) — weights are an analysis aid, never applied
  silently anywhere.
- Synthetic gap injection: mask intervals out of a continuous
  series and measure how far the mean/median estimate shifts —
  the sanity check for how much gap deletion can move conclusions.
- Veto audit: existing free-form reason codes from
  ``risk_decisions`` / ``signals`` are mapped onto a structured
  :class:`VetoReason` enum (unknown codes -> ``other`` with the raw
  code preserved verbatim). Counterfactual summary per reason from
  the labels of vetoed signals: n, median net bps, win rate, fee
  share of gross. Sensitivity *note* only — this module never
  changes risk configuration; relaxing a cap (e.g. max concurrent
  3 -> 5) stays a replay-only, owner-approved decision.

Caveats: counterfactual veto labels assume the vetoed signal would
have filled at the labeled modeled cost with no portfolio
interaction (no slot contention, no correlation) — an upper-bound
diagnostic, not a promise that lifting the veto earns that median.
Book-valid fraction from labels alone is a proxy (share of resolved
labels whose cost model saw a fresh book); the aggregate-based
number is the real one. Vol proxy is BTC context, not per-symbol
realized vol, when labels carry no symbol vol column.
"""
from __future__ import annotations

import json
import sqlite3
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional, Sequence

from strategy.audit import load_label_rows
from strategy.labeling import LABEL_VERSION

GAPS_VERSION = "gaps-v1"
DAY_MS = 86_400_000
_GAP_REASONS = ("gap_in_horizon", "entry_gap")


@dataclass
class GapsConfig:
    label_version: str = LABEL_VERSION
    # Labeled horizon counts as gap-adjacent when its largest poll
    # gap exceeded this (polls are ~10s; 15s = a missed poll).
    adjacent_gap_s: float = 15.0
    # Bias flag: gap-group median vol > non-gap median * this ratio.
    vol_skew_ratio: float = 1.25
    min_group_n: int = 20        # below this, no bias verdict
    n_vol_buckets: int = 4
    min_bucket_n: int = 20       # smaller bucket -> weight 1.0
    max_weight: float = 5.0


# ---------------------------------------------------------------- helpers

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
    return statistics.median(xs) if xs else None


def _round(x: Optional[float], nd: int = 6) -> Optional[float]:
    return round(x, nd) if x is not None else None


def _day(ts_ms: int) -> str:
    return datetime.fromtimestamp(
        ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _net_bps(row: dict) -> Optional[float]:
    if row.get("net_return_bps") is not None:
        return float(row["net_return_bps"])
    if row.get("net_return") is not None:
        return float(row["net_return"]) * 10_000.0
    return None


def _is_gap_unknown(row: dict) -> bool:
    return row.get("status") == "unknown" and (
        row.get("reason") in _GAP_REASONS or bool(row.get("gap_flag")))


def is_gap_adjacent(row: dict, config: GapsConfig) -> bool:
    if _is_gap_unknown(row) or bool(row.get("gap_flag")):
        return True
    max_gap = row.get("max_gap_s")
    return max_gap is not None and float(max_gap) > config.adjacent_gap_s


# ---------------------------------------------------------------- coverage

def _coverage_block(rows: Sequence[dict]) -> dict:
    n = len(rows)
    labeled = [r for r in rows if r.get("status") == "labeled"]
    unknown = [r for r in rows if r.get("status") == "unknown"]
    gap_unknown = [r for r in rows if _is_gap_unknown(r)]
    pending = [r for r in rows if r.get("status") == "pending"]
    unfilled = [r for r in rows if r.get("status") == "unfilled"]
    resolved = labeled + unfilled
    book_seen = [r for r in resolved
                 if r.get("cost_quality") in ("book_depth", "mixed")]
    def rate(k: int) -> Optional[float]:
        return _round(k / n) if n else None
    return {
        "n": n,
        "labeled": len(labeled), "unknown": len(unknown),
        "unknown_gap": len(gap_unknown),
        "pending": len(pending), "unfilled": len(unfilled),
        "labeled_rate": rate(len(labeled)),
        "unknown_gap_rate": rate(len(gap_unknown)),
        "outcome_rate": rate(len(labeled)),
        # Proxy only: share of resolved labels whose cost model saw
        # a fresh book. Aggregate-based book validity is separate.
        "book_seen_rate_proxy": (
            _round(len(book_seen) / len(resolved)) if resolved else None),
    }


def aggregate_coverage(bot_db: Path | str) -> dict:
    """Per-day cadence / gap / book-validity from 1m aggregates.

    Source is read read-only; pass a *copy* of bot.db, never the
    live collector DB. Missing tables -> explicit note, no zeros
    fabricated."""
    conn = _open_readonly(bot_db)
    try:
        tables = _tables(conn)
        out: dict = {"source": "aggregates_1m", "by_day": {}}
        if "market_bars_1m" not in tables:
            out["note"] = "market_bars_1m missing; aggregate coverage n/a"
            return out
        days: dict[str, dict] = defaultdict(lambda: {
            "market_bars": 0, "samples": 0, "expected": 0,
            "gap_bars": 0, "book_bars": 0, "book_samples": 0,
            "book_stale_weighted": 0.0})
        for r in conn.execute(
                "SELECT bar_start_ts, sample_count, "
                "expected_sample_count, gap_flag FROM market_bars_1m"):
            d = days[_day(int(r["bar_start_ts"]))]
            d["market_bars"] += 1
            d["samples"] += int(r["sample_count"] or 0)
            d["expected"] += int(r["expected_sample_count"] or 0)
            d["gap_bars"] += int(r["gap_flag"] or 0)
        if "book_agg_1m" in tables:
            for r in conn.execute(
                    "SELECT bar_start_ts, sample_count, stale_fraction "
                    "FROM book_agg_1m"):
                d = days[_day(int(r["bar_start_ts"]))]
                samples = int(r["sample_count"] or 0)
                d["book_bars"] += 1
                d["book_samples"] += samples
                if r["stale_fraction"] is not None:
                    d["book_stale_weighted"] += (
                        float(r["stale_fraction"]) * samples)
        for day in sorted(days):
            d = days[day]
            per_bar = (d["samples"] / d["market_bars"]
                       if d["market_bars"] else None)
            out["by_day"][day] = {
                "market_bars": d["market_bars"],
                "sample_coverage": (
                    _round(d["samples"] / d["expected"])
                    if d["expected"] else None),
                # Real cadence: a 1m bar holds ~6 polls at 10s.
                "cadence_s_estimate": (
                    _round(60.0 / per_bar, 3) if per_bar else None),
                "gap_bar_rate": (
                    _round(d["gap_bars"] / d["market_bars"])
                    if d["market_bars"] else None),
                "book_bars": d["book_bars"],
                "book_valid_fraction": (
                    _round(1.0 - d["book_stale_weighted"]
                           / d["book_samples"])
                    if d["book_samples"] else None),
            }
        return out
    finally:
        conn.close()


def coverage_report(rows: Sequence[dict],
                    tiers: Optional[dict[str, int]] = None,
                    bot_db: Optional[Path | str] = None) -> dict:
    """Coverage overall / by UTC day / by liquidity tier / horizon."""
    tiers = tiers or {}

    def tier_of(row: dict) -> str:
        if row.get("symbol") in tiers:
            return f"tier{tiers[row['symbol']]}"
        tier = str(row.get("liquidity_tier") or "unassigned")
        return tier if tier.startswith("tier") else (
            f"tier{tier}" if tier.isdigit() else tier)

    def grouped(key_fn) -> dict:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            groups[key_fn(r)].append(r)
        return {k: _coverage_block(groups[k]) for k in sorted(groups)}

    report = {
        "version": GAPS_VERSION,
        "overall": _coverage_block(rows),
        "by_day": grouped(lambda r: _day(int(r["decision_ts"]))),
        "by_tier": grouped(tier_of),
        "by_horizon_min": grouped(
            lambda r: str(r.get("horizon_min"))),
    }
    if bot_db is not None:
        report["aggregates"] = aggregate_coverage(bot_db)
    return report


# -------------------------------------------------------------- gap effect

def _group_stats(rows: Sequence[dict]) -> dict:
    labeled = [r for r in rows if r.get("status") == "labeled"
               and _net_bps(r) is not None]
    vols = [float(r["btc_vol_60m_bps"]) for r in rows
            if r.get("btc_vol_60m_bps") is not None]
    costs = [float(r["slippage_bps_cost"]) for r in labeled
             if r.get("slippage_bps_cost") is not None]
    longs = sum(1 for r in rows if r.get("direction") == "long")
    return {
        "n": len(rows),
        "n_labeled": len(labeled),
        "n_unknown_gap": sum(1 for r in rows if _is_gap_unknown(r)),
        "median_vol_proxy_bps": _round(_median(vols), 4),
        "median_slippage_bps": _round(_median(costs), 4),
        "long_share": _round(longs / len(rows)) if rows else None,
        "median_net_bps": _round(
            _median([_net_bps(r) for r in labeled]), 4),
        "win_rate": (
            _round(sum(1 for r in labeled if _net_bps(r) > 0)
                   / len(labeled)) if labeled else None),
    }


def gap_effect(rows: Sequence[dict],
               config: Optional[GapsConfig] = None) -> dict:
    """Gap-adjacent vs non-gap distributions + high-vol bias flag."""
    config = config or GapsConfig()
    gap_rows = [r for r in rows if is_gap_adjacent(r, config)]
    calm_rows = [r for r in rows if not is_gap_adjacent(r, config)]
    gap, calm = _group_stats(gap_rows), _group_stats(calm_rows)
    gv, cv = gap["median_vol_proxy_bps"], calm["median_vol_proxy_bps"]
    enough = (gap["n"] >= config.min_group_n
              and calm["n"] >= config.min_group_n
              and gv is not None and cv not in (None, 0))
    skew = bool(enough and gv > cv * config.vol_skew_ratio)
    return {
        "version": GAPS_VERSION,
        "adjacent_gap_s": config.adjacent_gap_s,
        "gap_adjacent": gap,
        "non_gap": calm,
        "vol_median_ratio": _round(gv / cv, 4) if enough else None,
        "bias_flag_gap_skews_high_vol": skew,
        "bias_verdict": (
            "gap periods skew high-vol; deleting them biases the "
            "retained sample calm — use sample weights"
            if skew else
            "no high-vol skew detected at configured threshold"
            if enough else
            "insufficient n or missing vol proxy; no verdict"),
    }


# ----------------------------------------------------------- sample weights

def _vol_bucket_edges(values: Sequence[float],
                      n_buckets: int) -> list[float]:
    """Deterministic quantile edges (interior cut points)."""
    if not values or n_buckets < 2:
        return []
    ordered = sorted(values)
    edges = []
    for i in range(1, n_buckets):
        idx = min(len(ordered) - 1,
                  max(0, int(round(i * len(ordered) / n_buckets)) - 1))
        edge = ordered[idx]
        if not edges or edge > edges[-1]:
            edges.append(edge)
    return edges


def compute_sample_weights(rows: Sequence[dict],
                           config: Optional[GapsConfig] = None
                           ) -> tuple[list[dict], dict]:
    """Inverse-propensity weights by BTC-vol bucket.

    Propensity per bucket = labeled / (labeled + gap-unknown).
    Labeled rows: weight ~ overall_rate / bucket_rate (Hajek,
    renormalised to mean 1 over labeled rows, capped at
    ``max_weight``). Every other row, missing-vol rows and rows in
    tiny buckets keep the documented default weight 1.0."""
    config = config or GapsConfig()
    vols = [float(r["btc_vol_60m_bps"]) for r in rows
            if r.get("btc_vol_60m_bps") is not None]
    edges = _vol_bucket_edges(vols, config.n_vol_buckets)

    def bucket_of(row: dict) -> str:
        vol = row.get("btc_vol_60m_bps")
        if vol is None:
            return "missing"
        idx = sum(1 for e in edges if float(vol) > e)
        return f"vol_q{idx + 1}"

    buckets: dict[str, dict] = defaultdict(
        lambda: {"labeled": 0, "gap_unknown": 0})
    for r in rows:
        b = buckets[bucket_of(r)]
        if r.get("status") == "labeled":
            b["labeled"] += 1
        elif _is_gap_unknown(r):
            b["gap_unknown"] += 1
    total_lab = sum(b["labeled"] for b in buckets.values())
    total_gap = sum(b["gap_unknown"] for b in buckets.values())
    overall_rate = (total_lab / (total_lab + total_gap)
                    if total_lab + total_gap else None)

    raw: list[dict] = []
    for r in rows:
        bucket = bucket_of(r)
        b = buckets[bucket]
        denom = b["labeled"] + b["gap_unknown"]
        propensity = (b["labeled"] / denom) if denom else None
        weight, method = 1.0, "default"
        if (r.get("status") == "labeled" and bucket != "missing"
                and denom >= config.min_bucket_n
                and propensity and overall_rate):
            weight = min(config.max_weight, overall_rate / propensity)
            method = "inverse_propensity_vol_bucket"
        raw.append({
            "signal_id": r["signal_id"],
            "horizon_min": r.get("horizon_min"),
            "label_version": r.get("label_version", config.label_version),
            "vol_bucket": bucket,
            "propensity": _round(propensity),
            "weight": weight,
            "method": method,
        })
    # Hajek renormalisation over weighted labeled rows -> mean 1.
    weighted = [w for w in raw if w["method"] != "default"]
    if weighted:
        mean_w = statistics.fmean(w["weight"] for w in weighted)
        if mean_w > 0:
            for w in weighted:
                w["weight"] = min(config.max_weight,
                                  w["weight"] / mean_w)
    for w in raw:
        w["weight"] = _round(w["weight"])
    summary = {
        "version": GAPS_VERSION,
        "vol_bucket_edges_bps": [_round(e, 4) for e in edges],
        "overall_labeled_rate": _round(overall_rate),
        "buckets": {k: dict(buckets[k]) for k in sorted(buckets)},
        "n_weighted": len(weighted),
        "n_default_weight_1": len(raw) - len(weighted),
        "max_weight_cap": config.max_weight,
        "note": "default weight is exactly 1.0; weights are opt-in "
                "for analysis, never applied silently",
    }
    return raw, summary


_WEIGHTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS signal_sample_weights (
    signal_id TEXT, horizon_min INTEGER, label_version TEXT,
    vol_bucket TEXT, propensity REAL, weight REAL, method TEXT,
    computed_at INTEGER,
    PRIMARY KEY (signal_id, horizon_min, label_version)
);
CREATE TABLE IF NOT EXISTS gap_weight_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT, computed_at INTEGER,
    summary_json TEXT
);
"""


def store_sample_weights(weights: Sequence[dict], summary: dict,
                         out_db: Path | str,
                         computed_at: Optional[int] = None) -> dict:
    computed_at = computed_at or int(time.time() * 1000)
    Path(out_db).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(out_db))
    try:
        conn.executescript(_WEIGHTS_SCHEMA)
        conn.executemany(
            "INSERT OR REPLACE INTO signal_sample_weights VALUES "
            "(?,?,?,?,?,?,?,?)",
            [(w["signal_id"], w["horizon_min"], w["label_version"],
              w["vol_bucket"], w["propensity"], w["weight"],
              w["method"], computed_at) for w in weights])
        conn.execute(
            "INSERT INTO gap_weight_runs (computed_at, summary_json) "
            "VALUES (?,?)",
            (computed_at, json.dumps(summary, sort_keys=True)))
        conn.commit()
    finally:
        conn.close()
    return {"stored": len(weights), "computed_at": computed_at,
            "out_db": str(out_db)}


# ------------------------------------------------------- synthetic injection

def synthetic_gap_injection(
        points: Sequence[tuple[int, float]],
        gap_intervals: Sequence[tuple[int, int]]) -> dict:
    """Mask [start, end) intervals from a continuous series and
    measure how far mean/median estimates shift. Pure helper for
    tests and what-if analysis; input is never mutated."""
    def masked(ts: int) -> bool:
        return any(start <= ts < end for start, end in gap_intervals)
    full = [float(v) for _, v in points]
    kept = [float(v) for ts, v in points if not masked(int(ts))]
    def stats(xs: list[float]) -> dict:
        return {"n": len(xs),
                "mean": _round(statistics.fmean(xs)) if xs else None,
                "median": _round(_median(xs))}
    f, k = stats(full), stats(kept)
    return {
        "full": f, "kept": k,
        "masked_n": len(full) - len(kept),
        "masked_fraction": (
            _round((len(full) - len(kept)) / len(full)) if full else None),
        "mean_shift": (
            _round(k["mean"] - f["mean"])
            if f["mean"] is not None and k["mean"] is not None else None),
        "median_shift": (
            _round(k["median"] - f["median"])
            if f["median"] is not None and k["median"] is not None
            else None),
    }


# ---------------------------------------------------------------- veto audit

class VetoReason(str, Enum):
    KILL_SWITCH = "kill_switch"
    INVALID_ENTRY = "invalid_entry"
    DAILY_LOSS_LIMIT = "daily_loss_limit"
    PROFIT_TARGET_STOP = "profit_target_stop"
    DUPLICATE = "duplicate"
    MAX_CONCURRENT = "max_concurrent"
    CATEGORY_CONCENTRATION = "category_concentration"
    LEVERAGE_CAP = "leverage_cap"
    ZERO_SIZE = "zero_size"
    COST_GATE = "cost_gate"
    OTHER = "other"
    NONE = "none"


_RAW_TO_ENUM = {
    "kill_switch": VetoReason.KILL_SWITCH,
    "invalid_entry_or_stop": VetoReason.INVALID_ENTRY,
    "daily_loss_limit": VetoReason.DAILY_LOSS_LIMIT,
    "profit_target_stop": VetoReason.PROFIT_TARGET_STOP,
    "duplicate_open_position": VetoReason.DUPLICATE,
    "duplicate_pending_signal": VetoReason.DUPLICATE,
    "max_concurrent_positions": VetoReason.MAX_CONCURRENT,
    "category_concentration": VetoReason.CATEGORY_CONCENTRATION,
    "leverage_cap_3x": VetoReason.LEVERAGE_CAP,
    "zero_size_after_caps": VetoReason.ZERO_SIZE,
    "cost_gate": VetoReason.COST_GATE,
}


def map_veto_reason(raw: str) -> tuple[VetoReason, str]:
    """Map one raw code; unknown -> OTHER, raw preserved verbatim."""
    return _RAW_TO_ENUM.get(str(raw), VetoReason.OTHER), str(raw)


def parse_reason_codes(value) -> list[tuple[VetoReason, str]]:
    """Accept the JSON list stored in DB, a list, or a bare string."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            parsed = [value] if value else []
    else:
        parsed = list(value)
    if not isinstance(parsed, list):
        parsed = [parsed]
    return [map_veto_reason(c) for c in parsed]


def load_veto_signals(signals_db: Path | str) -> dict[str, dict]:
    """signal_id -> {veto_reason, raw_reason, source, status}.

    Primary reason = last code of the latest VETO risk decision
    (risk.py appends the triggering code last); cost-rejected
    signals without a risk decision map to COST_GATE; vetoed
    signals with no decision fall back to their signal reason
    codes (unknown ones surface as OTHER + raw, never dropped)."""
    conn = _open_readonly(signals_db)
    try:
        tables = _tables(conn)
        out: dict[str, dict] = {}
        if "signals" in tables:
            for r in conn.execute(
                    "SELECT signal_id, status, reason_codes FROM signals "
                    "WHERE status IN ('vetoed', 'rejected_cost')"):
                if r["status"] == "rejected_cost":
                    reason, raw, source = (VetoReason.COST_GATE,
                                           "cost_gate", "signal_status")
                else:
                    codes = parse_reason_codes(r["reason_codes"])
                    known = [c for c in codes
                             if c[0] is not VetoReason.OTHER]
                    reason, raw = (known[-1] if known else
                                   (codes[-1] if codes else
                                    (VetoReason.OTHER, "")))
                    source = "signal_status"
                out[r["signal_id"]] = {
                    "veto_reason": reason.value, "raw_reason": raw,
                    "source": source, "signal_status": r["status"]}
        if "risk_decisions" in tables:
            for r in conn.execute(
                    "SELECT signal_id, verdict, reason_codes "
                    "FROM risk_decisions WHERE verdict='VETO' "
                    "ORDER BY id"):
                codes = parse_reason_codes(r["reason_codes"])
                reason, raw = (codes[-1] if codes
                               else (VetoReason.OTHER, ""))
                prev = out.get(r["signal_id"], {})
                out[r["signal_id"]] = {
                    "veto_reason": reason.value, "raw_reason": raw,
                    "source": "risk_decisions",
                    "signal_status": prev.get("signal_status", "vetoed")}
        return out
    finally:
        conn.close()


def veto_audit(rows: Sequence[dict],
               veto_signals: dict[str, dict]) -> dict:
    """Counterfactual label summary per structured veto reason.

    Labels already include vetoed/cost-rejected signals, so this is
    a join + grouping, not a re-simulation. No risk config is read
    or changed; the sensitivity note is text only."""
    by_reason: dict[str, list[dict]] = defaultdict(list)
    signal_counts: dict[str, int] = defaultdict(int)
    raw_codes: dict[str, set] = defaultdict(set)
    for info in veto_signals.values():
        signal_counts[info["veto_reason"]] += 1
        if info.get("raw_reason"):
            raw_codes[info["veto_reason"]].add(info["raw_reason"])
    for r in rows:
        info = veto_signals.get(r["signal_id"])
        if info is not None:
            by_reason[info["veto_reason"]].append(r)

    groups = {}
    for reason in sorted(set(signal_counts) | set(by_reason)):
        labels = by_reason.get(reason, [])
        labeled = [r for r in labels if r.get("status") == "labeled"
                   and _net_bps(r) is not None]
        fees = [abs(float(r["fee_bps"])) for r in labeled
                if r.get("fee_bps") is not None]
        gross = [abs(float(r["gross_return_bps"])) for r in labeled
                 if r.get("gross_return_bps") is not None]
        nets = [_net_bps(r) for r in labeled]
        groups[reason] = {
            "n_vetoed_signals": signal_counts.get(reason, 0),
            "raw_reason_codes": sorted(raw_codes.get(reason, set())),
            "n_label_rows": len(labels),
            "n_labeled": len(labeled),
            "n_unknown_gap": sum(1 for r in labels
                                 if _is_gap_unknown(r)),
            "median_net_bps": _round(_median(nets), 4),
            "mean_net_bps": (
                _round(statistics.fmean(nets), 4) if nets else None),
            "win_rate": (
                _round(sum(1 for x in nets if x > 0) / len(nets))
                if nets else None),
            "fee_share_of_gross_abs": (
                _round(sum(fees) / sum(gross))
                if fees and gross and sum(gross) else None),
            "by_horizon_min": {
                str(h): {
                    "n_labeled": sum(
                        1 for r in labeled
                        if r.get("horizon_min") == h),
                    "median_net_bps": _round(_median(
                        [_net_bps(r) for r in labeled
                         if r.get("horizon_min") == h]), 4),
                }
                for h in sorted({r.get("horizon_min")
                                 for r in labeled},
                                key=lambda x: (x is None, x))},
        }
    return {
        "version": GAPS_VERSION,
        "n_vetoed_signals": len(veto_signals),
        "by_reason": groups,
        "sensitivity_note": (
            "Counterfactual medians assume vetoed signals filled at "
            "labeled modeled cost with no slot contention or "
            "correlation; they are an upper-bound diagnostic. Any "
            "cap change (e.g. max concurrent 3 -> 5) is replay-only "
            "and owner-approved; this audit changes no risk config."),
    }


# ------------------------------------------------------------------- runner

def run_gaps(labels_db: Path | str,
             signals_db: Optional[Path | str] = None,
             tiers_db: Optional[Path | str] = None,
             bot_db: Optional[Path | str] = None,
             weights_db: Optional[Path | str] = None,
             config: Optional[GapsConfig] = None) -> dict:
    """Full Stage 5 report. Sources read-only; only optional write
    is the sample-weights table in ``weights_db``."""
    config = config or GapsConfig()
    rows = load_label_rows(labels_db, config.label_version)
    tiers: dict[str, int] = {}
    if tiers_db is not None:
        from strategy.tiers import load_tiers
        tiers = load_tiers(tiers_db)
    weights, weight_summary = compute_sample_weights(rows, config)
    report = {
        "version": GAPS_VERSION,
        "label_version": config.label_version,
        "n_label_rows": len(rows),
        "coverage": coverage_report(rows, tiers, bot_db),
        "gap_effect": gap_effect(rows, config),
        "sample_weights": weight_summary,
    }
    if weights_db is not None:
        report["sample_weights"]["stored"] = store_sample_weights(
            weights, weight_summary, weights_db)
    if signals_db is not None:
        report["veto_audit"] = veto_audit(
            rows, load_veto_signals(signals_db))
    return report
