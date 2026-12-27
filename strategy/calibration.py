"""Probability calibration from shadow outcomes (S4).

The S3 ``rule_score`` (0..100) is a ranking, NOT a probability. This
module learns a mapping score -> P(net win) from CLOSED outcomes:

- Platt scaling: logistic regression on score/100, fit by Newton/IRLS
  with a small L2 prior (no heavy dependencies).
- Isotonic regression: pool-adjacent-violators (PAVA), monotone step
  function over score bins.

Honesty rules: fit ONLY on the train split, evaluate on later splits;
calibrated probabilities are stored separately and never overwrite the
raw rule_score or the signals.probability column semantics of S3.
Tiny samples are flagged, not dressed up.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

EPS = 1e-9


@dataclass(frozen=True)
class CalibrationSample:
    signal_id: str
    rule_score: float          # 0..100
    win: bool                  # net_pnl > 0 after modeled costs
    decision_ts_ms: int
    closed_ts_ms: int


def _clip(p: float) -> float:
    return min(1.0 - EPS, max(EPS, p))


def brier_score(probs: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    if not probs or len(probs) != len(labels):
        return None
    return sum((p - (1.0 if y else 0.0)) ** 2
               for p, y in zip(probs, labels)) / len(probs)


def reliability_bins(samples: Sequence[CalibrationSample],
                     probs: Sequence[float],
                     bins: int = 10) -> list[dict]:
    """Equal-width bins over predicted probability. Empty bins are
    reported with n=0 (never silently dropped)."""
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs)
               if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        n = len(idx)
        out.append({
            "bin_lo": lo, "bin_hi": hi, "n": n,
            "mean_predicted": (sum(probs[i] for i in idx) / n
                               if n else None),
            "observed_win_rate": (
                sum(1 for i in idx if samples[i].win) / n if n else None),
        })
    return out


@dataclass
class PlattModel:
    a: float                   # slope on score/100
    b: float                   # intercept
    n_train: int

    def predict(self, rule_score: float) -> float:
        x = rule_score / 100.0
        z = self.a * x + self.b
        if z >= 0:
            return _clip(1.0 / (1.0 + math.exp(-z)))
        ez = math.exp(z)
        return _clip(ez / (1.0 + ez))

    def as_dict(self) -> dict:
        return {"method": "platt", "a": self.a, "b": self.b,
                "n_train": self.n_train}


def fit_platt(samples: Sequence[CalibrationSample],
              l2: float = 1.0, iterations: int = 100) -> PlattModel:
    """Logistic regression by damped Newton steps. The L2 prior keeps
    tiny/separable samples finite instead of diverging."""
    if not samples:
        return PlattModel(a=0.0, b=0.0, n_train=0)
    xs = [s.rule_score / 100.0 for s in samples]
    ys = [1.0 if s.win else 0.0 for s in samples]
    a = b = 0.0
    for _ in range(iterations):
        ga = gb = haa = hab = hbb = 0.0
        for x, y in zip(xs, ys):
            z = a * x + b
            p = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else \
                math.exp(z) / (1.0 + math.exp(z))
            d = p - y
            w = max(p * (1.0 - p), 1e-9)
            ga += d * x
            gb += d
            haa += w * x * x
            hab += w * x
            hbb += w
        ga += l2 * a
        gb += l2 * b
        haa += l2
        hbb += l2
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        a -= da
        b -= db
        if abs(da) < 1e-10 and abs(db) < 1e-10:
            break
    return PlattModel(a=a, b=b, n_train=len(samples))


@dataclass
class IsotonicModel:
    # monotone steps: (max score in block, calibrated probability)
    steps: tuple[tuple[float, float], ...]
    n_train: int

    def predict(self, rule_score: float) -> float:
        if not self.steps:
            return 0.5
        prob = self.steps[0][1]
        for max_score, block_prob in self.steps:
            if rule_score >= max_score:
                prob = block_prob
            else:
                break
        return _clip(prob)

    def as_dict(self) -> dict:
        return {"method": "isotonic",
                "steps": [[s, p] for s, p in self.steps],
                "n_train": self.n_train}


def fit_isotonic(samples: Sequence[CalibrationSample]) -> IsotonicModel:
    """PAVA over samples sorted by rule_score. Equal scores are pooled
    first so the mapping is a function of score alone."""
    if not samples:
        return IsotonicModel(steps=(), n_train=0)
    pooled: dict[float, list[float]] = {}
    for s in samples:
        cell = pooled.setdefault(s.rule_score, [0.0, 0.0])
        cell[0] += 1.0 if s.win else 0.0
        cell[1] += 1.0
    # blocks: [max_score, wins, n]
    blocks: list[list[float]] = []
    for score in sorted(pooled):
        wins, n = pooled[score]
        blocks.append([score, wins, n])
        while len(blocks) >= 2 and \
                blocks[-2][1] / blocks[-2][2] > blocks[-1][1] / blocks[-1][2]:
            top = blocks.pop()
            blocks[-1][0] = top[0]
            blocks[-1][1] += top[1]
            blocks[-1][2] += top[2]
    steps = tuple((max_score, wins / n) for max_score, wins, n in blocks)
    return IsotonicModel(steps=steps, n_train=len(samples))


def evaluate_calibration(model, samples: Sequence[CalibrationSample],
                         bins: int = 10,
                         min_samples: int = 30) -> dict:
    """Out-of-sample evaluation: Brier vs the raw score/100 baseline,
    reliability bins, and an explicit tiny-sample flag."""
    probs = [model.predict(s.rule_score) for s in samples]
    labels = [s.win for s in samples]
    raw = [min(1.0, max(0.0, s.rule_score / 100.0)) for s in samples]
    n = len(samples)
    return {
        "n": n,
        "win_rate": (sum(labels) / n if n else None),
        "brier_calibrated": brier_score(probs, labels),
        "brier_raw_score": brier_score(raw, labels),
        "reliability_bins": reliability_bins(samples, probs, bins=bins),
        "tiny_sample": n < min_samples,
        "note": (f"only {n} outcomes (< {min_samples}); calibration is "
                 "indicative at best" if n < min_samples else
                 "evaluate on later data before trusting probabilities"),
    }
