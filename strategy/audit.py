"""Signal-family audit + honest small-sample statistics (Stage 2 of
the 2026-12-30 improvement plan; top-3 suggestion: baselines /
placebo / block bootstrap + variant registry + untouched holdout +
pre-registered acceptance criteria).

Reads Stage 1 ``signal_labels`` (labels.db) and answers, per
hypothesis/direction/horizon family: is the median net return
distinguishable from (a) time-shifted placebo labels and (b) a
cost-only random-entry baseline, with a block-bootstrap confidence
interval that respects day-level clustering? Losers, vetoed and
cost-rejected signals are included exactly like winners; unknown /
pending / unfilled labels are counted, never silently dropped.

Honesty mechanisms:
- Every audit run is appended to ``audit_variants`` (config hash +
  criteria hash + timestamp), so selective reporting / variant
  fishing is visible after the fact.
- The last ``holdout_frac`` of labels by decision time is reported
  separately; criteria are evaluated mechanically on the train
  split only, and the registry counts how many times the holdout
  has been inspected (repeated inspection is warned about).
- Acceptance criteria live in a pre-registered file
  (``audit_criteria.json``) and are evaluated with no discretion:
  PASS/FAIL per check, per family.

Placebo definition (approximation, stated plainly): true placebo
would re-label signals at shifted decision times from raw market
data. Here, within each (symbol, horizon, direction) pool of
labeled rows, each family label is replaced by the label at a
random circular time offset in the same pool — preserving symbol,
horizon, direction, cost structure and the marginal label
distribution while breaking the link between signal timing/family
and outcome. It is a label-pool time-shift placebo, not a
re-simulation; treat percentiles accordingly.

All randomness is seeded (``AuditConfig.seed``) and deterministic.
Offline only; source labels are read read-only, the only writes are
the ``audit_variants`` registry rows.
"""
from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from strategy.labeling import LABEL_VERSION

AUDIT_VERSION = "audit-v1"
DAY_MS = 86_400_000

DEFAULT_CRITERIA = {
    "version": "criteria-v1",
    "min_labeled_train": 500,
    "min_placebo_percentile": 95.0,
    "bootstrap_ci_low_bps_gt": 0.0,
    "max_fee_share": 0.5,
    "median_net_above_cost_baseline": True,
}


@dataclass
class AuditConfig:
    label_version: str = LABEL_VERSION
    seed: int = 20261230
    placebo_iters: int = 199
    bootstrap_iters: int = 399
    holdout_frac: float = 0.2
    # Cap rows used per family for placebo/bootstrap medians
    # (deterministic every-kth subsample by decision time) so a
    # 70k-signal audit stays CPU-light next to the collector.
    max_eval_n: int = 2000
    horizons_min: tuple[int, ...] = (1, 5, 15, 60)

    def as_dict(self) -> dict:
        return {
            "label_version": self.label_version, "seed": self.seed,
            "placebo_iters": self.placebo_iters,
            "bootstrap_iters": self.bootstrap_iters,
            "holdout_frac": self.holdout_frac,
            "max_eval_n": self.max_eval_n,
            "horizons_min": list(self.horizons_min),
            "audit_version": AUDIT_VERSION,
        }

    def config_hash(self) -> str:
        blob = json.dumps(self.as_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def load_criteria(path: Optional[Path | str] = None) -> dict:
    """Pre-registered criteria: file if given/exists, else defaults."""
    if path is None:
        candidate = Path(__file__).resolve().parent.parent \
            / "audit_criteria.json"
        path = candidate if candidate.exists() else None
    criteria = dict(DEFAULT_CRITERIA)
    if path is not None:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
        criteria.update(loaded)
    return criteria


def criteria_hash(criteria: dict) -> str:
    blob = json.dumps(criteria, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


# ------------------------------------------------------------------ rows

def _open_readonly(path: Path | str) -> sqlite3.Connection:
    uri = f"file:{Path(path).resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only=ON")
    conn.row_factory = sqlite3.Row
    return conn


def load_label_rows(labels_db: Path | str,
                    label_version: str = LABEL_VERSION) -> list[dict]:
    conn = _open_readonly(labels_db)
    try:
        rows = conn.execute(
            "SELECT * FROM signal_labels WHERE label_version=? "
            "ORDER BY decision_ts, signal_id, horizon_min",
            (label_version,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _net_bps(row: dict) -> Optional[float]:
    if row.get("net_return_bps") is not None:
        return float(row["net_return_bps"])
    if row.get("net_return") is not None:
        return float(row["net_return"]) * 10_000.0
    return None


def _cost_bps(row: dict) -> Optional[float]:
    parts = [row.get("fee_bps"), row.get("slippage_bps_cost"),
             row.get("funding_bps")]
    if all(p is not None for p in parts):
        return sum(float(p) for p in parts)
    if row.get("fee_paid") is not None:
        return (float(row["fee_paid"])
                + float(row.get("slippage_estimate") or 0.0)
                + float(row.get("funding_paid") or 0.0)) * 10_000.0
    return None


def _labeled(rows: Sequence[dict]) -> list[dict]:
    return [r for r in rows if r.get("status") == "labeled"
            and _net_bps(r) is not None]


def split_holdout(rows: Sequence[dict],
                  holdout_frac: float = 0.2) -> tuple[list, list, Optional[int]]:
    """Last ``holdout_frac`` by decision_ts = holdout (untouched).

    Split is by time cutoff, not row count, so no future label can
    leak into train. Returns (train, holdout, cutoff_ts)."""
    if not rows or holdout_frac <= 0:
        return list(rows), [], None
    ts_sorted = sorted(int(r["decision_ts"]) for r in rows)
    idx = min(len(ts_sorted) - 1,
              max(0, int(round((1.0 - holdout_frac)
                               * len(ts_sorted))) - 1))
    cutoff = ts_sorted[idx]
    train = [r for r in rows if int(r["decision_ts"]) <= cutoff]
    holdout = [r for r in rows if int(r["decision_ts"]) > cutoff]
    if not holdout:  # all timestamps tied; nothing can be held out
        return list(rows), [], None
    return train, holdout, cutoff


def _subsample(rows: list[dict], max_n: int) -> list[dict]:
    if len(rows) <= max_n:
        return rows
    step = len(rows) / max_n
    return [rows[int(i * step)] for i in range(max_n)]


# -------------------------------------------------------------- statistics

def family_stats(rows: Sequence[dict]) -> dict:
    """Counts + net stats for one family slice; losers included."""
    labeled = _labeled(rows)
    nets = [_net_bps(r) for r in labeled]
    stats: dict = {
        "n_rows": len(rows),
        "n_labeled": len(labeled),
        "n_unknown": sum(1 for r in rows
                         if r.get("status") == "unknown"),
        "n_pending": sum(1 for r in rows
                         if r.get("status") == "pending"),
        "n_unfilled": sum(1 for r in rows
                          if r.get("status") == "unfilled"),
        "n_losers": sum(1 for n in nets if n <= 0),
    }
    if nets:
        gross = [float(r["gross_return_bps"]) for r in labeled
                 if r.get("gross_return_bps") is not None]
        fees = [float(r["fee_bps"]) for r in labeled
                if r.get("fee_bps") is not None]
        costs = [c for c in (_cost_bps(r) for r in labeled)
                 if c is not None]
        mfe = [float(r["mfe_bps"]) for r in labeled
               if r.get("mfe_bps") is not None]
        mae = [float(r["mae_bps"]) for r in labeled
               if r.get("mae_bps") is not None]
        stats.update({
            "median_net_bps": statistics.median(nets),
            "mean_net_bps": statistics.fmean(nets),
            "win_rate": sum(1 for n in nets if n > 0) / len(nets),
            "median_gross_bps": (statistics.median(gross)
                                 if gross else None),
            "median_fee_bps": (statistics.median(fees)
                               if fees else None),
            "fee_share_of_gross_abs": (
                sum(abs(f) for f in fees) / sum(abs(g) for g in gross)
                if gross and fees and sum(abs(g) for g in gross)
                else None),
            "median_mfe_bps": (statistics.median(mfe)
                               if mfe else None),
            "median_mae_bps": (statistics.median(mae)
                               if mae else None),
            # Random-entry cost-only baseline: gross = 0, so the
            # expected net is minus the modeled costs actually paid.
            "cost_only_baseline_median_bps": (
                -statistics.median(costs) if costs else None),
        })
        if stats["cost_only_baseline_median_bps"] is not None:
            stats["median_net_minus_cost_baseline_bps"] = (
                stats["median_net_bps"]
                - stats["cost_only_baseline_median_bps"])
    return stats


def placebo_percentile(family_rows: Sequence[dict],
                       pool_rows: Sequence[dict],
                       iters: int, rng: random.Random,
                       max_eval_n: int = 2000) -> dict:
    """Time-shift placebo within (symbol, horizon, direction) pools.

    ``pool_rows`` is every labeled row (all families) in the same
    split; each family label is replaced by the pool label at a
    random circular offset for its symbol. Returns the percentile
    of the real median net in the placebo median distribution."""
    family = _subsample(_labeled(list(family_rows)), max_eval_n)
    if not family or iters <= 0:
        return {"placebo_percentile": None, "placebo_iters": 0,
                "placebo_median_of_medians_bps": None,
                "eval_n": len(family)}
    pools: dict[tuple, list[dict]] = defaultdict(list)
    for r in _labeled(list(pool_rows)):
        pools[(r.get("symbol"), r.get("horizon_min"),
               r.get("direction"))].append(r)
    for pool in pools.values():
        pool.sort(key=lambda r: (int(r["decision_ts"]),
                                 str(r.get("signal_id"))))
    index_of: dict[tuple, int] = {}
    for key, pool in pools.items():
        for i, r in enumerate(pool):
            index_of[(key, r.get("signal_id"))] = i

    real_median = statistics.median([_net_bps(r) for r in family])
    placebo_medians: list[float] = []
    for _ in range(iters):
        sampled: list[float] = []
        for r in family:
            key = (r.get("symbol"), r.get("horizon_min"),
                   r.get("direction"))
            pool = pools.get(key) or []
            if len(pool) < 2:
                sampled.append(_net_bps(r))
                continue
            # independent random circular time offset per signal:
            # a single coherent offset would preserve periodic
            # clustering of signal families in the pool
            start = index_of.get((key, r.get("signal_id")), 0)
            shift = rng.randrange(1, len(pool))
            shifted = pool[(start + shift) % len(pool)]
            sampled.append(_net_bps(shifted))
        placebo_medians.append(statistics.median(sampled))
    below = sum(1 for m in placebo_medians if m < real_median)
    equal = sum(1 for m in placebo_medians if m == real_median)
    percentile = 100.0 * (below + 0.5 * equal) / len(placebo_medians)
    return {
        "placebo_percentile": percentile,
        "placebo_iters": iters,
        "placebo_median_of_medians_bps":
            statistics.median(placebo_medians),
        "eval_n": len(family),
        "real_median_net_bps": real_median,
    }


def block_bootstrap_ci(rows: Sequence[dict], iters: int,
                       rng: random.Random,
                       max_eval_n: int = 2000,
                       cluster_map: Optional[dict] = None) -> dict:
    """Block bootstrap CI for median net bps (seeded).

    Default blocks are UTC days of decision_ts. When
    ``cluster_map`` (signal_id -> cluster_id, Stage 3 tiers) is
    supplied, blocks are signal event clusters instead, so
    overlapping duplicate signals move together; unmapped signals
    form singleton blocks. With <2 day-blocks present (and no
    cluster map), falls back to consecutive time blocks."""
    labeled = _subsample(_labeled(list(rows)), max_eval_n)
    if not labeled or iters <= 0:
        return {"ci_low_bps": None, "ci_high_bps": None,
                "bootstrap_iters": 0, "n_blocks": 0,
                "block_mode": None, "eval_n": len(labeled)}
    if cluster_map:
        by_cluster: dict[str, list[float]] = defaultdict(list)
        for r in labeled:
            key = cluster_map.get(str(r.get("signal_id")),
                                  f"singleton|{r.get('signal_id')}")
            by_cluster[key].append(_net_bps(r))
        blocks = [by_cluster[k] for k in sorted(by_cluster)]
        mode = "signal_cluster"
        medians = _bootstrap_medians(blocks, iters, rng)
        return _bootstrap_result(medians, iters, blocks, mode,
                                 len(labeled))
    by_day: dict[int, list[float]] = defaultdict(list)
    for r in labeled:
        by_day[int(r["decision_ts"]) // DAY_MS].append(_net_bps(r))
    if len(by_day) >= 2:
        blocks = [by_day[d] for d in sorted(by_day)]
        mode = "utc_day"
    else:
        ordered = [_net_bps(r) for r in sorted(
            labeled, key=lambda r: int(r["decision_ts"]))]
        size = max(1, len(ordered) // 10)
        blocks = [ordered[i:i + size]
                  for i in range(0, len(ordered), size)]
        mode = "consecutive_time_fallback_single_day"
    medians = _bootstrap_medians(blocks, iters, rng)
    return _bootstrap_result(medians, iters, blocks, mode,
                             len(labeled))


def _bootstrap_medians(blocks, iters, rng) -> list[float]:
    medians: list[float] = []
    for _ in range(iters):
        sample: list[float] = []
        for _ in range(len(blocks)):
            sample.extend(blocks[rng.randrange(len(blocks))])
        medians.append(statistics.median(sample))
    medians.sort()
    return medians


def _bootstrap_result(medians, iters, blocks, mode, eval_n) -> dict:
    lo = medians[int(0.025 * (len(medians) - 1))]
    hi = medians[int(0.975 * (len(medians) - 1))]
    return {"ci_low_bps": lo, "ci_high_bps": hi,
            "bootstrap_iters": iters, "n_blocks": len(blocks),
            "block_mode": mode, "eval_n": eval_n}


def evaluate_criteria(train_stats: dict, placebo: dict,
                      bootstrap: dict, criteria: dict) -> dict:
    """Mechanical PASS/FAIL; no discretion, missing data = FAIL."""
    checks: dict[str, dict] = {}

    def check(name: str, value, threshold, passed: bool) -> None:
        checks[name] = {"value": value, "threshold": threshold,
                        "pass": bool(passed)}

    n = train_stats.get("n_labeled", 0)
    check("min_labeled_train", n, criteria["min_labeled_train"],
          n >= criteria["min_labeled_train"])
    pct = placebo.get("placebo_percentile")
    check("placebo_percentile", pct,
          criteria["min_placebo_percentile"],
          pct is not None
          and pct >= criteria["min_placebo_percentile"])
    ci_low = bootstrap.get("ci_low_bps")
    check("bootstrap_ci_low_bps", ci_low,
          criteria["bootstrap_ci_low_bps_gt"],
          ci_low is not None
          and ci_low > criteria["bootstrap_ci_low_bps_gt"])
    fee_share = train_stats.get("fee_share_of_gross_abs")
    check("fee_share", fee_share, criteria["max_fee_share"],
          fee_share is not None
          and fee_share < criteria["max_fee_share"])
    if criteria.get("median_net_above_cost_baseline", True):
        diff = train_stats.get(
            "median_net_minus_cost_baseline_bps")
        check("median_net_above_cost_baseline", diff, 0.0,
              diff is not None and diff > 0)
    return {"checks": checks,
            "verdict": ("PASS" if all(c["pass"]
                                      for c in checks.values())
                        else "FAIL")}


# ---------------------------------------------------------------- registry

_REGISTRY_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_variants (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER, config_json TEXT, config_hash TEXT,
    criteria_json TEXT, criteria_hash TEXT, label_version TEXT,
    holdout_inspected INTEGER, holdout_inspection_count INTEGER,
    summary_json TEXT
);
"""


def _record_run(registry_db: Path | str, config: AuditConfig,
                criteria: dict, summary: dict) -> dict:
    Path(registry_db).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(registry_db))
    try:
        conn.executescript(_REGISTRY_SCHEMA)
        prior = conn.execute(
            "SELECT COUNT(*) FROM audit_variants "
            "WHERE holdout_inspected=1").fetchone()[0]
        count = prior + 1
        conn.execute(
            "INSERT INTO audit_variants (ts, config_json, "
            "config_hash, criteria_json, criteria_hash, "
            "label_version, holdout_inspected, "
            "holdout_inspection_count, summary_json) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (int(time.time() * 1000),
             json.dumps(config.as_dict(), sort_keys=True),
             config.config_hash(),
             json.dumps(criteria, sort_keys=True),
             criteria_hash(criteria), config.label_version, 1,
             count,
             json.dumps(summary, sort_keys=True, default=str)))
        conn.commit()
        return {"holdout_inspection_count": count,
                "holdout_warning": (
                    "holdout inspected %d times; repeated "
                    "inspection erodes its untouched status"
                    % count if count > 1 else None)}
    finally:
        conn.close()


def list_registry(registry_db: Path | str) -> list[dict]:
    if not Path(registry_db).exists():
        return []
    conn = _open_readonly(registry_db)
    try:
        if not conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name='audit_variants'").fetchone():
            return []
        return [dict(r) for r in conn.execute(
            "SELECT run_id, ts, config_hash, criteria_hash, "
            "label_version, holdout_inspection_count "
            "FROM audit_variants ORDER BY run_id")]
    finally:
        conn.close()


# -------------------------------------------------------------------- run

def run_audit(labels_db: Path | str, config: AuditConfig,
              criteria: Optional[dict] = None,
              registry_db: Optional[Path | str] = None,
              cluster_map: Optional[dict] = None) -> dict:
    """Full audit; appends one registry row per run."""
    criteria = criteria or load_criteria()
    rows = [r for r in load_label_rows(labels_db,
                                       config.label_version)
            if r.get("horizon_min") in config.horizons_min]
    train, holdout, cutoff = split_holdout(rows, config.holdout_frac)
    rng = random.Random(config.seed)

    families: dict[str, dict] = {}
    keys = sorted({(str(r.get("hypothesis")), str(r.get("direction")),
                    int(r["horizon_min"])) for r in rows})
    for hypothesis, direction, horizon in keys:
        def fam(split: Sequence[dict]) -> list[dict]:
            return [r for r in split
                    if str(r.get("hypothesis")) == hypothesis
                    and str(r.get("direction")) == direction
                    and int(r["horizon_min"]) == horizon]
        train_fam, holdout_fam = fam(train), fam(holdout)
        train_stats = family_stats(train_fam)
        placebo = placebo_percentile(
            train_fam, train, config.placebo_iters, rng,
            config.max_eval_n)
        bootstrap = block_bootstrap_ci(
            train_fam, config.bootstrap_iters, rng,
            config.max_eval_n, cluster_map=cluster_map)
        name = f"{hypothesis}|{direction}|{horizon}m"
        families[name] = {
            "hypothesis": hypothesis, "direction": direction,
            "horizon_min": horizon,
            "train": train_stats,
            "holdout": family_stats(holdout_fam),
            "placebo": placebo,
            "bootstrap": bootstrap,
            "criteria": evaluate_criteria(
                train_stats, placebo, bootstrap, criteria),
        }

    decay: dict[str, dict] = {}
    for hypothesis, direction in sorted(
            {(str(r.get("hypothesis")), str(r.get("direction")))
             for r in rows}):
        curve = {}
        for horizon in config.horizons_min:
            fam_rows = [r for r in rows
                        if str(r.get("hypothesis")) == hypothesis
                        and str(r.get("direction")) == direction
                        and int(r["horizon_min"]) == horizon]
            stats = family_stats(fam_rows)
            curve[str(horizon)] = {
                "n_labeled": stats["n_labeled"],
                "median_net_bps": stats.get("median_net_bps"),
                "win_rate": stats.get("win_rate"),
            }
        decay[f"{hypothesis}|{direction}"] = curve

    summary: dict = {
        "audit_version": AUDIT_VERSION,
        "label_version": config.label_version,
        "config": config.as_dict(),
        "config_hash": config.config_hash(),
        "criteria": criteria,
        "criteria_hash": criteria_hash(criteria),
        "n_label_rows": len(rows),
        "n_train_rows": len(train),
        "n_holdout_rows": len(holdout),
        "holdout_cutoff_ts": cutoff,
        "families": families,
        "decay_curves_all_rows": decay,
        "verdicts": {name: f["criteria"]["verdict"]
                     for name, f in families.items()},
        "bootstrap_block_mode": ("signal_cluster" if cluster_map
                                 else "utc_day"),
        "caveats": [
            "placebo is a label-pool time-shift approximation, "
            "not re-labeling at shifted decision times",
            "criteria evaluated on train split only; holdout "
            "reported separately and inspection-counted",
            "overlapping labels are not independent samples; "
            "day-block bootstrap only partly accounts for this",
        ],
    }
    registry = _record_run(registry_db or labels_db, config,
                           criteria, summary)
    summary.update(registry)
    return summary
