"""ML layer (stage 6): leakage-safe model on the project's own data.

A real ML model trained ONLY on shadow signals this project logged
(feature snapshot at decision time -> closed outcome net of modeled
fees/slippage/funding). No external LLM/API is involved.

Dependency choice: numpy / scikit-learn / LightGBM / XGBoost are NOT
installed and are NOT required. Both models are implemented here in
pure Python (standard library only), so the pipeline runs anywhere the
collector runs:

- ``logistic``: L2-regularized logistic regression (Adam, class-
  balanced sample weights) — the honest baseline.
- ``gbm``: histogram gradient-boosted regression trees (depth <= 3)
  on log loss, class-balanced — the tree-boosting option.

If LightGBM/XGBoost are ever added they must sit behind this same
interface and beat these baselines out-of-sample; they are not needed
for correctness.

Leakage rules (the whole point of this module):

- Features are exactly the FeatureSnapshot fields known at
  ``decision_ts`` plus signal fields fixed at decision time. Nothing
  from entry/exit/outcome is a feature.
- The label (net win / R-multiple after modeled costs) becomes known
  only at ``label_known_ts`` = outcome close time.
- Splits are by decision time with an embargo, AND purged: a train
  sample whose label is not known before the validation period starts
  is dropped; likewise validation samples whose label overlaps the
  test period are dropped. Labels can therefore never leak across a
  split boundary.
- Imputation/standardization/bin edges are fit on the train split
  only. Probability calibration (Platt/isotonic, S4) is fit on the
  validation split only and evaluated on test. Model selection uses
  validation, never test.
- Only signals that opened a shadow position have outcomes, so the
  dataset is conditioned on passing the cost gate + risk manager.
  That selection bias is reported, not hidden: the model estimates
  P(net win | signal opened), not P(net win | any detector event).

Insufficient-data guard: training refuses (InsufficientDataError)
below configurable minimum labeled samples / distinct days /
per-class examples. Until enough real data is collected this module
is validated on synthetic data only, and ML shadow logging stays
disabled by default (ML_ENABLE=false). The ML probability never
replaces the rule score, cost gate, or risk manager.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from strategy.backtest import Split, make_splits, walk_forward_folds
from strategy.calibration import (CalibrationSample, brier_score,
                                  fit_isotonic, fit_platt)

FEATURE_SCHEMA_VERSION = "ml-features-v1"
DAY_MS = 86_400_000
EPS = 1e-9

# ---------------------------------------------------------------- features
# Numeric features: name -> extractor(signal_row, features_dict).
# Every extractor reads ONLY decision-time information.
def _f(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _log1p_pos(value: Optional[float]) -> Optional[float]:
    return math.log1p(value) if value is not None and value > 0 else None


def _signed_log1p(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return math.copysign(math.log1p(abs(value)), value)


def _dir_sign(signal: dict) -> float:
    return 1.0 if signal.get("direction") == "long" else -1.0


NUMERIC_FEATURES: dict[str, Callable[[dict, dict], Optional[float]]] = {
    "rule_score": lambda s, f: _f(s.get("rule_score")),
    "stop_distance_pct": lambda s, f: _f(s.get("stop_distance_pct")),
    "target_distance_pct": lambda s, f: _f(s.get("target_distance_pct")),
    "cost_estimate_pct": lambda s, f: _f(s.get("cost_estimate_pct")),
    "expected_move_pct": lambda s, f: _f(s.get("expected_move_pct")),
    "ret": lambda s, f: _f(f.get("ret")),
    "abs_ret": lambda s, f: (abs(_f(f.get("ret")))
                             if _f(f.get("ret")) is not None else None),
    "price_z": lambda s, f: _f(f.get("price_z")),
    "abs_price_z": lambda s, f: (abs(_f(f.get("price_z")))
                                 if _f(f.get("price_z")) is not None
                                 else None),
    "volume_z": lambda s, f: _f(f.get("volume_z")),
    "log_turnover_24h": lambda s, f: _log1p_pos(_f(f.get("turnover_24h"))),
    "turnover_delta_log": lambda s, f: _signed_log1p(
        _f(f.get("turnover_delta_proxy"))),
    "volatility": lambda s, f: _f(f.get("volatility")),
    "funding_rate": lambda s, f: _f(f.get("funding_rate")),
    "funding_aligned": lambda s, f: (
        -_dir_sign(s) * _f(f.get("funding_rate"))
        if _f(f.get("funding_rate")) is not None else None),
    "gap_s": lambda s, f: _f(f.get("gap_s")),
    "book_age_s": lambda s, f: _f(f.get("book_age_s")),
    "spread_bps": lambda s, f: _f(f.get("spread_bps")),
    "imbalance": lambda s, f: _f(f.get("imbalance")),
    "imbalance_aligned": lambda s, f: (
        _dir_sign(s) * _f(f.get("imbalance"))
        if _f(f.get("imbalance")) is not None else None),
    "log_bid_depth": lambda s, f: _log1p_pos(_f(f.get("bid_depth"))),
    "log_ask_depth": lambda s, f: _log1p_pos(_f(f.get("ask_depth"))),
    "wall_share": lambda s, f: _f(f.get("wall_share")),
    "ext_oi_change_pct": lambda s, f: _f(f.get("ext_oi_change_pct")),
}

BOOL_FEATURES: dict[str, Callable[[dict, dict], bool]] = {
    "book_stale": lambda s, f: bool(f.get("book_stale", True)),
    "warmup_ok": lambda s, f: bool(f.get("warmup_ok", False)),
    "has_fresh_book": lambda s, f: (
        not f.get("book_stale", True) and f.get("spread_bps") is not None),
    "has_ext_oi": lambda s, f: f.get("ext_oi_change_pct") is not None,
    "wall_aligned": lambda s, f: (
        (f.get("wall_side") == "bid") == (s.get("direction") == "long")
        if f.get("wall_side") in ("bid", "ask") else False),
}

# Fixed vocabularies: unseen values fall into the last "other" bucket,
# so the feature schema is stable across datasets (schema versioning).
CATEGORICAL_FEATURES: dict[str, tuple[str, ...]] = {
    "hypothesis": ("momentum", "fade"),
    "direction": ("long", "short"),
    "mode": ("core", "core+external_OI"),
    "category": ("crypto", "stock", "commodity"),
    "z_source": ("symbol", "category", "none"),
    "oi_interpretation": (
        "unknown", "flat", "new_longs", "new_shorts", "short_covering",
        "long_unwinding", "price_up_oi_up_no_flow",
        "price_down_oi_up_no_flow"),
    "wall_side": ("bid", "ask"),
}


def _categorical_value(name: str, signal: dict, features: dict) -> str:
    if name in ("hypothesis", "direction", "mode", "category"):
        value = signal.get(name) or features.get(name)
    else:
        value = features.get(name)
    return str(value) if value is not None else "other"


def feature_names() -> list[str]:
    names = list(NUMERIC_FEATURES)
    names += [f"{n}__missing" for n in NUMERIC_FEATURES]
    names += list(BOOL_FEATURES)
    for name, vocab in CATEGORICAL_FEATURES.items():
        names += [f"{name}={v}" for v in vocab]
        names.append(f"{name}=other")
    return names


FEATURE_NAMES = feature_names()
FEATURE_SCHEMA_HASH = hashlib.sha256(
    json.dumps([FEATURE_SCHEMA_VERSION, FEATURE_NAMES]).encode()
).hexdigest()[:16]


def extract_raw_features(signal: dict, features: dict) -> dict:
    """Decision-time raw feature values (numeric may be None)."""
    return {
        "numeric": {name: fn(signal, features)
                    for name, fn in NUMERIC_FEATURES.items()},
        "bool": {name: bool(fn(signal, features))
                 for name, fn in BOOL_FEATURES.items()},
        "categorical": {name: _categorical_value(name, signal, features)
                        for name in CATEGORICAL_FEATURES},
    }


@dataclass
class Preprocessor:
    """Train-split-only imputation + standardization statistics."""
    medians: dict[str, float] = field(default_factory=dict)
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(cls, samples: Sequence["LabeledSample"]) -> "Preprocessor":
        medians, means, stds = {}, {}, {}
        for name in NUMERIC_FEATURES:
            values = [s.raw["numeric"][name] for s in samples
                      if s.raw["numeric"][name] is not None]
            median = statistics.median(values) if values else 0.0
            filled = [s.raw["numeric"][name]
                      if s.raw["numeric"][name] is not None else median
                      for s in samples]
            mean = statistics.fmean(filled) if filled else 0.0
            std = statistics.pstdev(filled) if len(filled) > 1 else 0.0
            medians[name] = median
            means[name] = mean
            stds[name] = std if std > 1e-12 else 1.0
        return cls(medians=medians, means=means, stds=stds)

    def transform_raw(self, raw: dict) -> list[float]:
        out: list[float] = []
        for name in NUMERIC_FEATURES:
            value = raw["numeric"].get(name)
            filled = self.medians.get(name, 0.0) if value is None else value
            out.append((filled - self.means.get(name, 0.0))
                       / self.stds.get(name, 1.0))
        for name in NUMERIC_FEATURES:
            out.append(1.0 if raw["numeric"].get(name) is None else 0.0)
        for name in BOOL_FEATURES:
            out.append(1.0 if raw["bool"].get(name) else 0.0)
        for name, vocab in CATEGORICAL_FEATURES.items():
            value = raw["categorical"].get(name, "other")
            for option in vocab:
                out.append(1.0 if value == option else 0.0)
            out.append(0.0 if value in vocab else 1.0)
        return out

    def transform(self, sample: "LabeledSample") -> list[float]:
        return self.transform_raw(sample.raw)

    def as_dict(self) -> dict:
        return {"medians": self.medians, "means": self.means,
                "stds": self.stds}

    @classmethod
    def from_dict(cls, data: dict) -> "Preprocessor":
        return cls(medians=dict(data["medians"]),
                   means=dict(data["means"]), stds=dict(data["stds"]))


# ------------------------------------------------------------------ dataset
@dataclass(frozen=True)
class LabeledSample:
    signal_id: str
    symbol: str
    category: str
    hypothesis: str
    direction: str
    decision_ts_ms: int
    label_known_ts_ms: int       # outcome close; label unknown before
    y: int                       # 1 = net win after modeled costs
    r_multiple: Optional[float]
    net_pnl: float
    rule_score: float
    raw: dict                    # extract_raw_features output


@dataclass
class MLConfig:
    min_samples: int = 500
    min_days: float = 14.0
    min_class_samples: int = 100
    min_split_samples: int = 50
    embargo_s: float = 3600.0
    model_kind: str = "auto"          # auto | logistic | gbm
    calibration: str = "platt"        # platt | isotonic
    walk_forward_folds: int = 3
    threshold: float = 0.6
    logistic_l2: float = 1.0
    logistic_iterations: int = 400
    gbm_trees: int = 200
    gbm_depth: int = 3
    gbm_learning_rate: float = 0.06
    gbm_min_leaf: int = 20
    gbm_bins: int = 32

    @classmethod
    def from_settings(cls, settings) -> "MLConfig":
        return cls(
            min_samples=settings.ml_min_samples,
            min_days=settings.ml_min_days,
            min_class_samples=settings.ml_min_class_samples,
            embargo_s=settings.backtest_embargo_s,
            model_kind=settings.ml_model_kind,
            calibration=settings.ml_calibration,
            walk_forward_folds=settings.ml_walk_forward_folds,
            threshold=settings.ml_threshold,
        )

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class InsufficientDataError(RuntimeError):
    """Training refused: not enough real labeled data yet."""

    def __init__(self, reasons: Sequence[str], summary: dict) -> None:
        self.reasons = list(reasons)
        self.summary = summary
        super().__init__(
            "insufficient labeled data for ML training: "
            + "; ".join(self.reasons))


def load_labeled_samples(conn: sqlite3.Connection,
                         ) -> tuple[list[LabeledSample], dict]:
    """Labeled samples from signals.db (signals JOIN closed outcomes).

    Read-only usage: caller supplies the connection. Signals without
    an outcome (vetoed / cost-rejected / still open) have no label and
    are counted in the summary — never silently treated as losses.
    """
    conn.row_factory = sqlite3.Row
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    summary: dict[str, Any] = {
        "signals_total": 0, "labeled": 0, "unlabeled_no_outcome": 0,
        "excluded_bad_features": 0,
        "selection_bias_note": (
            "only signals that opened a shadow position have outcomes; "
            "model estimates P(net win | signal opened), conditioned "
            "on cost gate + risk manager approval"),
    }
    if "signals" not in tables or "signal_outcomes" not in tables:
        summary["warning"] = "signals/signal_outcomes tables missing"
        return [], summary
    summary["signals_total"] = conn.execute(
        "SELECT COUNT(*) FROM signals").fetchone()[0]
    rows = conn.execute(
        "SELECT s.*, o.closed_ts AS outcome_closed_ts, "
        "o.net_pnl AS outcome_net_pnl, o.r_multiple AS outcome_r "
        "FROM signals s JOIN signal_outcomes o "
        "ON o.signal_id = s.signal_id "
        "ORDER BY s.decision_ts, s.signal_id").fetchall()
    samples: list[LabeledSample] = []
    for row in rows:
        signal = dict(row)
        try:
            features = json.loads(signal.get("features_json") or "{}")
        except (TypeError, ValueError):
            features = {}
        if not isinstance(features, dict) or not features:
            summary["excluded_bad_features"] += 1
            continue
        # Feature snapshot must be the decision-time snapshot.
        feat_ts = features.get("decision_ts_ms")
        if feat_ts is not None and int(feat_ts) != int(
                signal["decision_ts"]):
            summary["excluded_bad_features"] += 1
            continue
        if int(signal["outcome_closed_ts"]) < int(signal["decision_ts"]):
            summary["excluded_bad_features"] += 1
            continue
        net_pnl = float(signal["outcome_net_pnl"] or 0.0)
        samples.append(LabeledSample(
            signal_id=str(signal["signal_id"]),
            symbol=str(signal.get("symbol") or ""),
            category=str(signal.get("category") or "unknown"),
            hypothesis=str(signal.get("hypothesis") or ""),
            direction=str(signal.get("direction") or ""),
            decision_ts_ms=int(signal["decision_ts"]),
            label_known_ts_ms=int(signal["outcome_closed_ts"]),
            y=1 if net_pnl > 0 else 0,
            r_multiple=_f(signal.get("outcome_r")),
            net_pnl=net_pnl,
            rule_score=float(signal.get("rule_score") or 0.0),
            raw=extract_raw_features(signal, features),
        ))
    summary["labeled"] = len(samples)
    summary["unlabeled_no_outcome"] = max(
        0, summary["signals_total"] - len(rows))
    summary.update(dataset_summary(samples))
    return samples, summary


def build_dataset_from_db(path: Path | str,
                          ) -> tuple[list[LabeledSample], dict]:
    """Open signals.db read-only and build the labeled dataset."""
    path = Path(path)
    if not path.exists():
        return [], {"signals_total": 0, "labeled": 0,
                    "warning": f"signals db not found: {path}"}
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only=ON")
        return load_labeled_samples(conn)
    finally:
        conn.close()


def dataset_summary(samples: Sequence[LabeledSample]) -> dict:
    if not samples:
        return {"positive": 0, "negative": 0, "days_span": 0.0,
                "decision_start_ms": None, "decision_end_ms": None,
                "by_hypothesis": {}}
    start = min(s.decision_ts_ms for s in samples)
    end = max(s.decision_ts_ms for s in samples)
    by_hyp: dict[str, dict] = {}
    for s in samples:
        cell = by_hyp.setdefault(
            s.hypothesis, {"n": 0, "positive": 0, "net_pnl": 0.0})
        cell["n"] += 1
        cell["positive"] += s.y
        cell["net_pnl"] += s.net_pnl
    return {
        "positive": sum(s.y for s in samples),
        "negative": len(samples) - sum(s.y for s in samples),
        "days_span": (end - start) / DAY_MS,
        "decision_start_ms": start,
        "decision_end_ms": end,
        "by_hypothesis": by_hyp,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "n_features": len(FEATURE_NAMES),
    }


def insufficient_reasons(samples: Sequence[LabeledSample],
                         config: MLConfig) -> list[str]:
    summary = dataset_summary(samples)
    reasons = []
    if len(samples) < config.min_samples:
        reasons.append(
            f"{len(samples)} labeled samples < minimum "
            f"{config.min_samples}")
    if summary["days_span"] < config.min_days:
        reasons.append(
            f"decision span {summary['days_span']:.2f} days < minimum "
            f"{config.min_days} days")
    if summary["positive"] < config.min_class_samples:
        reasons.append(
            f"{summary['positive']} net-win examples < minimum "
            f"{config.min_class_samples}")
    if summary["negative"] < config.min_class_samples:
        reasons.append(
            f"{summary['negative']} non-win examples < minimum "
            f"{config.min_class_samples}")
    return reasons


def assign_purged_splits(
        samples: Sequence[LabeledSample],
        splits: Sequence[Split],
) -> tuple[dict[str, list[LabeledSample]], dict]:
    """Assign by decision time, purging label overlap across splits.

    Train: decision in train AND label known before validation starts.
    Validation: decision in validation AND label known before test
    starts. Test: decision in test. Everything else is dropped and
    counted (embargo-zone decisions, purged overlaps)."""
    by_name = {s.name: s for s in splits}
    out: dict[str, list[LabeledSample]] = {
        "train": [], "validation": [], "test": []}
    dropped = {"embargo_zone": 0, "purged_label_overlap": 0}
    train, val, test = (by_name.get("train"), by_name.get("validation"),
                        by_name.get("test"))
    for s in samples:
        if train and train.contains(s.decision_ts_ms):
            if val is None or s.label_known_ts_ms < val.start_ms:
                out["train"].append(s)
            else:
                dropped["purged_label_overlap"] += 1
        elif val and val.contains(s.decision_ts_ms):
            if test is None or s.label_known_ts_ms < test.start_ms:
                out["validation"].append(s)
            else:
                dropped["purged_label_overlap"] += 1
        elif test and test.contains(s.decision_ts_ms):
            out["test"].append(s)
        else:
            dropped["embargo_zone"] += 1
    return out, dropped


# ------------------------------------------------------------------- models
def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _class_weights(labels: Sequence[int]) -> list[float]:
    """Balanced weights so the minority class is not ignored."""
    n = len(labels)
    pos = sum(labels)
    neg = n - pos
    if pos == 0 or neg == 0:
        return [1.0] * n
    return [n / (2.0 * pos) if y else n / (2.0 * neg) for y in labels]


@dataclass
class LogisticModel:
    weights: list[float]
    bias: float
    n_train: int

    def predict_vector(self, x: Sequence[float]) -> float:
        return _sigmoid(self.bias + sum(
            w * v for w, v in zip(self.weights, x)))

    def as_dict(self) -> dict:
        return {"kind": "logistic", "weights": self.weights,
                "bias": self.bias, "n_train": self.n_train}

    @classmethod
    def from_dict(cls, data: dict) -> "LogisticModel":
        return cls(weights=[float(w) for w in data["weights"]],
                   bias=float(data["bias"]),
                   n_train=int(data["n_train"]))


def fit_logistic(vectors: Sequence[Sequence[float]],
                 labels: Sequence[int], l2: float = 1.0,
                 iterations: int = 400,
                 lr: float = 0.05) -> LogisticModel:
    """L2 logistic regression, full-batch Adam, class-balanced."""
    n = len(vectors)
    dim = len(vectors[0]) if n else len(FEATURE_NAMES)
    weights = [0.0] * dim
    bias = 0.0
    if n == 0:
        return LogisticModel(weights, bias, 0)
    sample_w = _class_weights(labels)
    total_w = sum(sample_w)
    m_w, v_w = [0.0] * dim, [0.0] * dim
    m_b = v_b = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for step in range(1, iterations + 1):
        grad_w = [0.0] * dim
        grad_b = 0.0
        for x, y, w in zip(vectors, labels, sample_w):
            err = (_sigmoid(bias + sum(wi * xi
                                       for wi, xi in zip(weights, x)))
                   - y) * w
            grad_b += err
            for j, xj in enumerate(x):
                if xj:
                    grad_w[j] += err * xj
        for j in range(dim):
            grad_w[j] = grad_w[j] / total_w + l2 * weights[j] / n
        grad_b /= total_w
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        for j in range(dim):
            m_w[j] = beta1 * m_w[j] + (1 - beta1) * grad_w[j]
            v_w[j] = beta2 * v_w[j] + (1 - beta2) * grad_w[j] ** 2
            weights[j] -= lr * (m_w[j] / bc1) / (
                math.sqrt(v_w[j] / bc2) + eps)
        m_b = beta1 * m_b + (1 - beta1) * grad_b
        v_b = beta2 * v_b + (1 - beta2) * grad_b ** 2
        bias -= lr * (m_b / bc1) / (math.sqrt(v_b / bc2) + eps)
    return LogisticModel(weights, bias, n)


@dataclass
class GBMModel:
    """Histogram gradient-boosted trees (pure Python, deterministic)."""
    init_log_odds: float
    learning_rate: float
    bin_edges: list[list[float]]     # per feature, ascending thresholds
    trees: list[dict]                # nested {feature, bin, left, right}
    n_train: int

    def _bin_index(self, feature: int, value: float) -> int:
        edges = self.bin_edges[feature]
        lo, hi = 0, len(edges)
        while lo < hi:
            mid = (lo + hi) // 2
            if value <= edges[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def predict_vector(self, x: Sequence[float]) -> float:
        score = self.init_log_odds
        bins = [self._bin_index(j, x[j]) for j in range(len(x))]
        for tree in self.trees:
            node = tree
            while "value" not in node:
                node = (node["left"]
                        if bins[node["feature"]] <= node["bin"]
                        else node["right"])
            score += self.learning_rate * node["value"]
        return _sigmoid(score)

    def as_dict(self) -> dict:
        return {"kind": "gbm", "init_log_odds": self.init_log_odds,
                "learning_rate": self.learning_rate,
                "bin_edges": self.bin_edges, "trees": self.trees,
                "n_train": self.n_train}

    @classmethod
    def from_dict(cls, data: dict) -> "GBMModel":
        return cls(init_log_odds=float(data["init_log_odds"]),
                   learning_rate=float(data["learning_rate"]),
                   bin_edges=[[float(e) for e in edges]
                              for edges in data["bin_edges"]],
                   trees=list(data["trees"]),
                   n_train=int(data["n_train"]))


def _quantile_edges(values: Sequence[float], bins: int) -> list[float]:
    ordered = sorted(values)
    if len(ordered) < 2 or ordered[0] == ordered[-1]:
        return []
    edges: list[float] = []
    for i in range(1, bins):
        pos = i * (len(ordered) - 1) / bins
        lo = int(math.floor(pos))
        hi = min(lo + 1, len(ordered) - 1)
        edge = ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
        if not edges or edge > edges[-1]:
            edges.append(edge)
    return edges


def fit_gbm(vectors: Sequence[Sequence[float]],
            labels: Sequence[int], trees: int = 200, depth: int = 3,
            learning_rate: float = 0.06, min_leaf: int = 20,
            bins: int = 32, l2_leaf: float = 1.0) -> GBMModel:
    """Gradient boosting on log loss with histogram splits.

    Class-balanced sample weights; deterministic (no row/feature
    subsampling). Bin edges come from the train vectors only."""
    n = len(vectors)
    dim = len(vectors[0]) if n else len(FEATURE_NAMES)
    if n == 0:
        return GBMModel(0.0, learning_rate, [[] for _ in range(dim)],
                        [], 0)
    bin_edges = [_quantile_edges([row[j] for row in vectors], bins)
                 for j in range(dim)]
    # Binned design matrix, feature-major for histogram scans.
    binned: list[list[int]] = []
    for j in range(dim):
        edges = bin_edges[j]
        column = []
        for row in vectors:
            value = row[j]
            lo, hi = 0, len(edges)
            while lo < hi:
                mid = (lo + hi) // 2
                if value <= edges[mid]:
                    hi = mid
                else:
                    lo = mid + 1
            column.append(lo)
        binned.append(column)
    sample_w = _class_weights(labels)
    pos_w = sum(w for w, y in zip(sample_w, labels) if y)
    neg_w = sum(w for w, y in zip(sample_w, labels) if not y)
    init = math.log((pos_w + 0.5) / (neg_w + 0.5))
    scores = [init] * n
    min_leaf = max(2, min(min_leaf, n // 10 or 2))
    fitted: list[dict] = []

    def build(indices: list[int], grads: list[float],
              hess: list[float], level: int) -> dict:
        total_g = sum(grads[i] for i in indices)
        total_h = sum(hess[i] for i in indices)
        leaf = {"value": -total_g / (total_h + l2_leaf)}
        if level >= depth or len(indices) < 2 * min_leaf:
            return leaf
        parent_score = total_g * total_g / (total_h + l2_leaf)
        best: Optional[tuple[float, int, int]] = None
        for j in range(dim):
            n_bins = len(bin_edges[j]) + 1
            if n_bins < 2:
                continue
            hist_g = [0.0] * n_bins
            hist_h = [0.0] * n_bins
            hist_n = [0] * n_bins
            column = binned[j]
            for i in indices:
                b = column[i]
                hist_g[b] += grads[i]
                hist_h[b] += hess[i]
                hist_n[b] += 1
            left_g = left_h = 0.0
            left_n = 0
            for b in range(n_bins - 1):
                left_g += hist_g[b]
                left_h += hist_h[b]
                left_n += hist_n[b]
                right_n = len(indices) - left_n
                if left_n < min_leaf or right_n < min_leaf:
                    continue
                right_g = total_g - left_g
                right_h = total_h - left_h
                gain = (left_g * left_g / (left_h + l2_leaf)
                        + right_g * right_g / (right_h + l2_leaf)
                        - parent_score)
                if best is None or gain > best[0]:
                    best = (gain, j, b)
        if best is None or best[0] <= 1e-12:
            return leaf
        _, feature, split_bin = best
        column = binned[feature]
        left_idx = [i for i in indices if column[i] <= split_bin]
        right_idx = [i for i in indices if column[i] > split_bin]
        if not left_idx or not right_idx:
            return leaf
        return {"feature": feature, "bin": split_bin,
                "left": build(left_idx, grads, hess, level + 1),
                "right": build(right_idx, grads, hess, level + 1)}

    def apply_tree(tree: dict, i: int) -> float:
        node = tree
        while "value" not in node:
            node = (node["left"]
                    if binned[node["feature"]][i] <= node["bin"]
                    else node["right"])
        return node["value"]

    for _ in range(trees):
        grads = [0.0] * n
        hess = [0.0] * n
        for i in range(n):
            p = _sigmoid(scores[i])
            grads[i] = sample_w[i] * (p - labels[i])
            hess[i] = sample_w[i] * max(p * (1.0 - p), 1e-9)
        tree = build(list(range(n)), grads, hess, 0)
        fitted.append(tree)
        for i in range(n):
            scores[i] += learning_rate * apply_tree(tree, i)
    return GBMModel(init, learning_rate, bin_edges, fitted, n)


def fit_model(kind: str, vectors, labels, config: MLConfig):
    if kind == "logistic":
        return fit_logistic(vectors, labels, l2=config.logistic_l2,
                            iterations=config.logistic_iterations)
    if kind == "gbm":
        return fit_gbm(vectors, labels, trees=config.gbm_trees,
                       depth=config.gbm_depth,
                       learning_rate=config.gbm_learning_rate,
                       min_leaf=config.gbm_min_leaf,
                       bins=config.gbm_bins)
    raise ValueError(f"unknown ML model kind: {kind!r}")


def model_from_dict(data: dict):
    if data.get("kind") == "logistic":
        return LogisticModel.from_dict(data)
    if data.get("kind") == "gbm":
        return GBMModel.from_dict(data)
    raise ValueError(f"unknown ML model kind: {data.get('kind')!r}")


# ------------------------------------------------------------------ metrics
def auc_score(probs: Sequence[float],
              labels: Sequence[int]) -> Optional[float]:
    pos = [p for p, y in zip(probs, labels) if y]
    neg = [p for p, y in zip(probs, labels) if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else 0.5 if p == q else 0.0
    return wins / (len(pos) * len(neg))


def log_loss(probs: Sequence[float],
             labels: Sequence[int]) -> Optional[float]:
    if not probs:
        return None
    total = 0.0
    for p, y in zip(probs, labels):
        p = min(1.0 - EPS, max(EPS, p))
        total += -(math.log(p) if y else math.log(1.0 - p))
    return total / len(probs)


def _expectancy(samples: Sequence[LabeledSample]) -> dict:
    if not samples:
        return {"n": 0, "win_rate": None, "mean_r": None,
                "mean_net_pnl": None, "total_net_pnl": 0.0}
    rs = [s.r_multiple for s in samples if s.r_multiple is not None]
    return {
        "n": len(samples),
        "win_rate": sum(s.y for s in samples) / len(samples),
        "mean_r": (statistics.fmean(rs) if rs else None),
        "mean_net_pnl": statistics.fmean([s.net_pnl for s in samples]),
        "total_net_pnl": sum(s.net_pnl for s in samples),
    }


def evaluate_probabilities(samples: Sequence[LabeledSample],
                           probs: Sequence[float],
                           threshold: float = 0.6) -> dict:
    """AUC/log-loss/Brier, precision/recall at thresholds, and the
    expectancy of ML-filtered signals vs rule-only baselines."""
    labels = [s.y for s in samples]
    out: dict[str, Any] = {
        "n": len(samples),
        "positive": sum(labels),
        "win_rate": (sum(labels) / len(labels) if labels else None),
        "auc": auc_score(probs, labels),
        "log_loss": log_loss(probs, labels),
        "brier": brier_score(list(probs), [bool(y) for y in labels]),
        "thresholds": {},
        "expectancy": {
            "all_rule_only": _expectancy(samples),
            "rule_score_ge_60": _expectancy(
                [s for s in samples if s.rule_score >= 60.0]),
            f"ml_prob_ge_{threshold}": _expectancy(
                [s for s, p in zip(samples, probs) if p >= threshold]),
        },
        "by_hypothesis": {},
    }
    for thr in (0.5, 0.6, 0.7):
        tp = sum(1 for p, y in zip(probs, labels) if p >= thr and y)
        fp = sum(1 for p, y in zip(probs, labels) if p >= thr and not y)
        fn = sum(1 for p, y in zip(probs, labels) if p < thr and y)
        out["thresholds"][str(thr)] = {
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "selected": tp + fp,
        }
    for hyp in sorted({s.hypothesis for s in samples}):
        idx = [i for i, s in enumerate(samples) if s.hypothesis == hyp]
        sub = [samples[i] for i in idx]
        sub_probs = [probs[i] for i in idx]
        out["by_hypothesis"][hyp] = {
            "n": len(sub),
            "auc": auc_score(sub_probs, [s.y for s in sub]),
            "brier": brier_score(sub_probs,
                                 [bool(s.y) for s in sub]),
            "expectancy_all": _expectancy(sub),
            "expectancy_ml_filtered": _expectancy(
                [s for s, p in zip(sub, sub_probs) if p >= threshold]),
        }
    return out


# ------------------------------------------------------------- calibration
def _calibration_samples(samples: Sequence[LabeledSample],
                         probs: Sequence[float],
                         ) -> list[CalibrationSample]:
    # S4 calibration maps a 0..100 score; ML probability x100 reuses
    # the exact Platt/isotonic machinery without duplicating it.
    return [CalibrationSample(
        signal_id=s.signal_id, rule_score=p * 100.0, win=bool(s.y),
        decision_ts_ms=s.decision_ts_ms,
        closed_ts_ms=s.label_known_ts_ms)
        for s, p in zip(samples, probs)]


def fit_calibrator(method: str, samples: Sequence[LabeledSample],
                   probs: Sequence[float]):
    cal_samples = _calibration_samples(samples, probs)
    if method == "platt":
        return fit_platt(cal_samples)
    if method == "isotonic":
        return fit_isotonic(cal_samples)
    raise ValueError(f"unknown calibration method: {method!r}")


def calibrator_from_dict(data: dict):
    from strategy.calibration import IsotonicModel, PlattModel
    if data.get("method") == "platt":
        return PlattModel(a=float(data["a"]), b=float(data["b"]),
                          n_train=int(data["n_train"]))
    if data.get("method") == "isotonic":
        return IsotonicModel(
            steps=tuple((float(s), float(p)) for s, p in data["steps"]),
            n_train=int(data["n_train"]))
    raise ValueError(
        f"unknown calibration method: {data.get('method')!r}")


def apply_calibrator(calibrator, probs: Sequence[float]) -> list[float]:
    return [calibrator.predict(p * 100.0) for p in probs]


# ---------------------------------------------------------------- training
def _train_eval_one(kind: str, parts: dict[str, list[LabeledSample]],
                    config: MLConfig) -> dict:
    """Train on train, calibrate on validation, evaluate on test.

    Returns the fitted objects plus metrics for every split. The
    preprocessor and model see train only; the calibrator sees
    validation only; test is touched only for final metrics."""
    preprocessor = Preprocessor.fit(parts["train"])
    vectors = {name: [preprocessor.transform(s) for s in part]
               for name, part in parts.items()}
    labels = {name: [s.y for s in part] for name, part in parts.items()}
    model = fit_model(kind, vectors["train"], labels["train"], config)
    raw_probs = {name: [model.predict_vector(x) for x in vecs]
                 for name, vecs in vectors.items()}
    calibrator = fit_calibrator(
        config.calibration, parts["validation"], raw_probs["validation"])
    cal_probs = {name: apply_calibrator(calibrator, probs)
                 for name, probs in raw_probs.items()}
    metrics = {}
    for name in ("train", "validation", "test"):
        metrics[name] = {
            "raw": evaluate_probabilities(
                parts[name], raw_probs[name], config.threshold),
            "calibrated": evaluate_probabilities(
                parts[name], cal_probs[name], config.threshold),
        }
    return {"kind": kind, "preprocessor": preprocessor, "model": model,
            "calibrator": calibrator, "metrics": metrics,
            "validation_brier_calibrated":
                metrics["validation"]["calibrated"]["brier"],
            "validation_auc_calibrated":
                metrics["validation"]["calibrated"]["auc"]}


def _split_counts(parts: dict[str, list[LabeledSample]]) -> dict:
    return {name: {"n": len(part), "positive": sum(s.y for s in part)}
            for name, part in parts.items()}


def train_pipeline(samples: Sequence[LabeledSample],
                   config: Optional[MLConfig] = None,
                   summary: Optional[dict] = None) -> dict:
    """Full leakage-safe training. Raises InsufficientDataError when
    the guard fails — never produces a junk model from thin data."""
    config = config or MLConfig()
    summary = summary or dataset_summary(samples)
    reasons = insufficient_reasons(samples, config)
    if reasons:
        raise InsufficientDataError(reasons, summary)
    ordered = sorted(samples, key=lambda s: (s.decision_ts_ms,
                                             s.signal_id))
    start = ordered[0].decision_ts_ms
    end = ordered[-1].decision_ts_ms + 1
    embargo_ms = int(config.embargo_s * 1000)
    splits = make_splits(start, end, embargo_ms)
    if len(splits) != 3:
        raise InsufficientDataError(
            ["time span too short for train/validation/test splits "
             f"with {config.embargo_s}s embargo"], summary)
    parts, dropped = assign_purged_splits(ordered, splits)
    split_reasons = [
        f"{name} split has {len(part)} samples after purging "
        f"(< minimum {config.min_split_samples})"
        for name, part in parts.items()
        if len(part) < config.min_split_samples]
    split_reasons += [
        f"{name} split has a single class after purging"
        for name, part in parts.items()
        if part and len({s.y for s in part}) < 2]
    if split_reasons:
        raise InsufficientDataError(split_reasons, summary)

    kinds = (["logistic", "gbm"] if config.model_kind == "auto"
             else [config.model_kind])
    results = {kind: _train_eval_one(kind, parts, config)
               for kind in kinds}
    # Selection on VALIDATION calibrated Brier (lower wins); test is
    # never used to choose the deployed model.
    chosen_kind = min(
        kinds,
        key=lambda k: (results[k]["validation_brier_calibrated"]
                       if results[k]["validation_brier_calibrated"]
                       is not None else float("inf")))
    chosen = results[chosen_kind]

    # Walk-forward: expanding train, purged folds, same protocol.
    walk_forward = []
    if config.walk_forward_folds > 0:
        for fold in walk_forward_folds(start, end,
                                       config.walk_forward_folds,
                                       embargo_ms):
            fold_splits = [fold["train"], fold["validation"],
                           fold["test"]]
            fold_parts, fold_dropped = assign_purged_splits(
                ordered, fold_splits)
            if any(len(p) < config.min_split_samples
                   or len({s.y for s in p}) < 2
                   for p in fold_parts.values()):
                walk_forward.append({
                    "fold": fold["fold"], "skipped": True,
                    "reason": "insufficient purged samples in a split",
                    "counts": _split_counts(fold_parts),
                    "dropped": fold_dropped})
                continue
            entry: dict[str, Any] = {
                "fold": fold["fold"], "skipped": False,
                "splits": [s.as_dict() for s in fold_splits],
                "counts": _split_counts(fold_parts),
                "dropped": fold_dropped, "models": {}}
            for kind in kinds:
                fold_result = _train_eval_one(kind, fold_parts, config)
                entry["models"][kind] = {
                    "validation": fold_result["metrics"]["validation"],
                    "test": fold_result["metrics"]["test"],
                }
            walk_forward.append(entry)

    created_ts = int(time.time() * 1000)
    metadata = {
        "created_ts_ms": created_ts,
        "data_decision_start_ms": start,
        "data_decision_end_ms": end - 1,
        "splits": [s.as_dict() for s in splits],
        "split_counts": _split_counts(parts),
        "dropped": dropped,
        "dataset": {k: summary.get(k) for k in (
            "signals_total", "labeled", "unlabeled_no_outcome",
            "positive", "negative", "days_span", "by_hypothesis",
            "selection_bias_note")},
        "config": config.as_dict(),
        "selection": ("validation calibrated Brier; test never used "
                      "for model selection"),
        "calibration_fit_on": "validation split only",
        "warnings": [
            "edge unproven until evaluated on later real data",
            "labels are net of MODELED fees/slippage/funding; fee "
            "tier unconfirmed",
            "dataset conditioned on cost-gate + risk approval "
            "(selection bias)",
            "external OI features are reference data, not live-verified",
        ],
    }
    artifact = {
        "kind": chosen_kind,
        "version": f"ml-v1-{chosen_kind}",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "feature_names": FEATURE_NAMES,
        "preprocessor": chosen["preprocessor"].as_dict(),
        "model": chosen["model"].as_dict(),
        "calibration": chosen["calibrator"].as_dict(),
        "metadata": metadata,
        "metrics": {kind: results[kind]["metrics"] for kind in kinds},
        "walk_forward": walk_forward,
    }
    digest = hashlib.sha256(json.dumps(
        {k: artifact[k] for k in (
            "kind", "feature_schema_hash", "preprocessor", "model",
            "calibration")}, sort_keys=True).encode()).hexdigest()[:12]
    artifact["model_id"] = f"ml-{chosen_kind}-{digest}"
    return artifact


# ---------------------------------------------------------------- predictor
class MLPredictor:
    """Load/predict from a registry artifact (JSON-serializable)."""

    def __init__(self, artifact: dict) -> None:
        if artifact.get("feature_schema_hash") != FEATURE_SCHEMA_HASH:
            raise ValueError(
                "ML artifact feature schema "
                f"{artifact.get('feature_schema_hash')!r} != current "
                f"{FEATURE_SCHEMA_HASH!r}; retrain before predicting")
        self.artifact = artifact
        self.model_id = str(artifact["model_id"])
        self.kind = str(artifact["kind"])
        self.preprocessor = Preprocessor.from_dict(
            artifact["preprocessor"])
        self.model = model_from_dict(artifact["model"])
        self.calibrator = calibrator_from_dict(artifact["calibration"])

    def predict_raw_features(self, raw: dict) -> float:
        vector = self.preprocessor.transform_raw(raw)
        raw_prob = self.model.predict_vector(vector)
        return self.calibrator.predict(raw_prob * 100.0)

    def predict_signal(self, signal: dict, features: dict) -> float:
        return self.predict_raw_features(
            extract_raw_features(signal, features))

    def predict_candidate(self, candidate) -> float:
        signal = {
            "hypothesis": candidate.hypothesis,
            "direction": candidate.direction,
            "mode": candidate.mode,
            "category": candidate.category,
            "rule_score": candidate.rule_score,
            "stop_distance_pct": candidate.stop_distance_pct,
            "target_distance_pct": candidate.target_distance_pct,
            "cost_estimate_pct": candidate.cost_estimate_pct,
            "expected_move_pct": candidate.expected_move_pct,
        }
        features = (candidate.features.as_dict()
                    if candidate.features else {})
        return self.predict_signal(signal, features)


def evaluate_artifact(artifact: dict,
                      samples: Sequence[LabeledSample],
                      threshold: float = 0.6) -> dict:
    """Out-of-sample evaluation on samples decided at/after the
    artifact's test split start (later data included as it accrues).
    Samples the model trained/calibrated on are never re-scored as
    evidence."""
    predictor = MLPredictor(artifact)
    splits = artifact.get("metadata", {}).get("splits", [])
    test_start = next((s["start_ms"] for s in splits
                       if s.get("name") == "test"), None)
    oos = [s for s in samples
           if test_start is None or s.decision_ts_ms >= test_start]
    probs = [predictor.predict_raw_features(s.raw) for s in oos]
    return {
        "model_id": predictor.model_id, "kind": predictor.kind,
        "test_start_ms": test_start,
        "n_oos": len(oos),
        "n_excluded_in_sample": len(samples) - len(oos),
        "metrics": evaluate_probabilities(oos, probs, threshold),
        "note": ("out-of-sample only (decision >= test split start); "
                 "tiny samples prove nothing"),
    }
