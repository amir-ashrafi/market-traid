"""Book-change microstructure features (micro-v1), snapshot approximations.

Computed ONLY from consecutive ``marketOrder`` order-book snapshots.
LBank futures has no verified public trade tape / aggressor stream /
native OI (see docs/lbank-field-verification.md), so NOTHING here is
CVD, aggressor flow, or open interest. OFI is the Cont-style
order-flow-imbalance approximation between snapshots: it conflates
trades, cancellations and new orders that happened between polls, and
its quality degrades with poll cadence (hot ~6.7s, baseline ~44s).

Honesty rules: zero/crossed depth, stale or gap-spanning snapshot
pairs yield ``None`` plus a quality flag — values are never fabricated
or forward-filled across a gap.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Optional, Sequence

from data.models import OrderBookSnapshot

FEATURE_VERSION = "micro-v1"
_PREFIX = "micro_v1_"
FEATURE_NAMES = tuple(_PREFIX + n for n in (
    "ofi_best", "ofi_best_norm", "ofi_depth_weighted",
    "microprice_dev_bps", "imbalance_top1", "imbalance_top1_change",
    "imbalance_top5", "imbalance_top5_change",
    "wall_persistence", "wall_erosion",
    "spread_bps", "spread_bps_change", "spread_bps_vol",
    "book_delta_norm",
))
# Baseline book cadence is ~44s; a pair wider than this is a gap, not a
# book change. Staleness mirrors BOOK_STALE_AFTER_S=90 in settings.
DEFAULT_MAX_GAP_MS = 120_000
DEFAULT_MAX_AGE_MS = 90_000


@dataclass(frozen=True)
class MicroFeatures:
    values: dict[str, Optional[float]]
    quality: dict[str, bool] = field(default_factory=dict)
    feature_version: str = FEATURE_VERSION
    n_snapshots: int = 0
    decision_ts_ms: Optional[int] = None
    last_snapshot_ts_ms: Optional[int] = None


def _levels(snap: OrderBookSnapshot, side: str, k: int):
    lv = snap.bids if side == "bid" else snap.asks
    ok = [x for x in lv if x.price > 0 and x.volume > 0]
    ok.sort(key=lambda x: x.price, reverse=(side == "bid"))
    return ok[:k]


def _valid(snap: OrderBookSnapshot) -> bool:
    bb, ba = snap.best_bid, snap.best_ask
    return (bb is not None and ba is not None and 0 < bb < ba
            and bool(_levels(snap, "bid", 1))
            and bool(_levels(snap, "ask", 1)))


def _cont_term(prev_p: float, prev_v: float,
               cur_p: float, cur_v: float, is_bid: bool) -> float:
    """Cont et al. single-level contribution, signed so positive means
    buy-side pressure. Price improvement counts the full new size,
    price retreat removes the full old size, same price counts delta."""
    if is_bid:
        if cur_p > prev_p:
            return cur_v
        if cur_p < prev_p:
            return -prev_v
        return cur_v - prev_v
    if cur_p < prev_p:
        return cur_v
    if cur_p > prev_p:
        return -prev_v
    return -(cur_v - prev_v)


def ofi_best(prev: OrderBookSnapshot,
             cur: OrderBookSnapshot) -> Optional[float]:
    if not (_valid(prev) and _valid(cur)):
        return None
    pb, pa = _levels(prev, "bid", 1)[0], _levels(prev, "ask", 1)[0]
    cb, ca = _levels(cur, "bid", 1)[0], _levels(cur, "ask", 1)[0]
    return (_cont_term(pb.price, pb.volume, cb.price, cb.volume, True)
            + _cont_term(pa.price, pa.volume, ca.price, ca.volume, False))


def ofi_depth_weighted(prev: OrderBookSnapshot, cur: OrderBookSnapshot,
                       levels: int = 5) -> Optional[float]:
    """Rank-weighted multi-level Cont OFI approximation, weights
    1/(rank+1) normalized to sum 1 over ranks present in both books.
    Rank matching is an approximation when prices shift between polls."""
    if not (_valid(prev) and _valid(cur)):
        return None
    total, wsum = 0.0, 0.0
    for side, is_bid in (("bid", True), ("ask", False)):
        p, c = _levels(prev, side, levels), _levels(cur, side, levels)
        for i in range(min(len(p), len(c))):
            w = 1.0 / (i + 1)
            total += w * _cont_term(p[i].price, p[i].volume,
                                    c[i].price, c[i].volume, is_bid)
            wsum += w
    if wsum == 0:
        return None
    return total / (wsum / 2.0)  # normalize per-side weight mass


def microprice_dev_bps(snap: OrderBookSnapshot) -> Optional[float]:
    if not _valid(snap):
        return None
    b, a = _levels(snap, "bid", 1)[0], _levels(snap, "ask", 1)[0]
    micro = (a.price * b.volume + b.price * a.volume) / (b.volume + a.volume)
    mid = snap.mid
    if mid is None or mid <= 0:
        return None
    return (micro - mid) / mid * 10_000.0


def imbalance(snap: OrderBookSnapshot, k: int) -> Optional[float]:
    if not _valid(snap):
        return None
    bid = sum(x.volume for x in _levels(snap, "bid", k))
    ask = sum(x.volume for x in _levels(snap, "ask", k))
    if bid + ask <= 0:
        return None
    return (bid - ask) / (bid + ask)


def _depth(snap: OrderBookSnapshot, side: str, k: int = 5) -> float:
    return sum(x.volume for x in _levels(snap, side, k))


def _wall(snap: OrderBookSnapshot):
    best = None
    for side in ("bid", "ask"):
        for x in _levels(snap, side, 10):
            if best is None or x.volume > best[2]:
                best = (side, x.price, x.volume)
    return best


def wall_persistence(first: OrderBookSnapshot,
                     last: OrderBookSnapshot) -> Optional[float]:
    """Fraction of the first snapshot's largest level still present at
    the same side+price in the last snapshot (>1 means it grew).
    Visible depth is capped; this is a proxy, spoofing included."""
    if not (_valid(first) and _valid(last)):
        return None
    wall = _wall(first)
    if wall is None or wall[2] <= 0:
        return None
    side, price, vol = wall
    now = sum(x.volume for x in _levels(last, side, 10)
              if x.price == price)
    return now / vol


def extract_microstructure(
        snapshots: Sequence[OrderBookSnapshot], decision_ts_ms: int,
        max_gap_ms: int = DEFAULT_MAX_GAP_MS,
        max_age_ms: int = DEFAULT_MAX_AGE_MS) -> MicroFeatures:
    """Features from snapshots at or before ``decision_ts_ms`` only.

    Lookahead guard: snapshots after the decision time are ignored
    entirely, so mutating them cannot change the result. Static
    features come from the last usable snapshot; change features need
    at least one gap-free consecutive pair."""
    values: dict[str, Optional[float]] = {n: None for n in FEATURE_NAMES}
    quality = {"stale": False, "gap": False, "invalid_book": False,
               "insufficient_snapshots": False, "mixed_symbols": False,
               "tick_change": False}
    usable = sorted((s for s in snapshots if s.ts_ms <= decision_ts_ms),
                    key=lambda s: s.ts_ms)
    # Dedupe identical timestamps, keeping the last seen.
    dedup: list[OrderBookSnapshot] = []
    for s in usable:
        if dedup and dedup[-1].ts_ms == s.ts_ms:
            dedup[-1] = s
        else:
            dedup.append(s)
    usable = dedup
    if not usable:
        quality["insufficient_snapshots"] = True
        return MicroFeatures(values, quality, n_snapshots=0,
                             decision_ts_ms=decision_ts_ms)
    if len({s.symbol for s in usable}) > 1:
        quality["mixed_symbols"] = True
        return MicroFeatures(values, quality, n_snapshots=len(usable),
                             decision_ts_ms=decision_ts_ms,
                             last_snapshot_ts_ms=usable[-1].ts_ms)
    last = usable[-1]
    if decision_ts_ms - last.ts_ms > max_age_ms:
        quality["stale"] = True
        return MicroFeatures(values, quality, n_snapshots=len(usable),
                             decision_ts_ms=decision_ts_ms,
                             last_snapshot_ts_ms=last.ts_ms)
    if not _valid(last):
        quality["invalid_book"] = True
        return MicroFeatures(values, quality, n_snapshots=len(usable),
                             decision_ts_ms=decision_ts_ms,
                             last_snapshot_ts_ms=last.ts_ms)

    def put(name: str, v: Optional[float]) -> None:
        values[_PREFIX + name] = v

    put("microprice_dev_bps", microprice_dev_bps(last))
    put("imbalance_top1", imbalance(last, 1))
    put("imbalance_top5", imbalance(last, 5))
    put("spread_bps", last.spread_bps)

    valid = [s for s in usable if _valid(s)]
    if len(valid) < len(usable):
        quality["invalid_book"] = True
    pairs = [(a, b) for a, b in zip(valid, valid[1:])
             if 0 < b.ts_ms - a.ts_ms <= max_gap_ms]
    if len(valid) >= 2 and len(pairs) < len(valid) - 1:
        quality["gap"] = True
    if not pairs:
        quality["insufficient_snapshots"] = len(valid) < 2
        return MicroFeatures(values, quality, n_snapshots=len(usable),
                             decision_ts_ms=decision_ts_ms,
                             last_snapshot_ts_ms=last.ts_ms)

    # Tick-change flag: smallest nonzero adjacent price step differs
    # between first and last usable book (features still computed;
    # price comparisons remain valid).
    def _tick(s: OrderBookSnapshot) -> Optional[float]:
        steps = [abs(a.price - b.price)
                 for side in ("bid", "ask")
                 for a, b in zip(_levels(s, side, 10),
                                 _levels(s, side, 10)[1:])
                 if a.price != b.price]
        return min(steps) if steps else None
    t0, t1 = _tick(pairs[0][0]), _tick(last)
    if t0 and t1 and abs(t0 - t1) > 1e-12:
        quality["tick_change"] = True

    ofis = [ofi_best(a, b) for a, b in pairs]
    ofis = [x for x in ofis if x is not None]
    if ofis:
        total_ofi = sum(ofis)
        put("ofi_best", total_ofi)
        avg_depth = statistics.mean(
            _depth(s, "bid") + _depth(s, "ask") for s in valid)
        if avg_depth > 0:
            put("ofi_best_norm", total_ofi / avg_depth)
    dw = [ofi_depth_weighted(a, b) for a, b in pairs]
    dw = [x for x in dw if x is not None]
    if dw:
        put("ofi_depth_weighted", sum(dw))

    first = pairs[0][0]
    for k in (1, 5):
        a, b = imbalance(first, k), imbalance(last, k)
        if a is not None and b is not None:
            put(f"imbalance_top{k}_change", b - a)
    wp = wall_persistence(first, last)
    put("wall_persistence", wp)
    put("wall_erosion", None if wp is None else 1.0 - wp)

    spreads = [s.spread_bps for s in valid if s.spread_bps is not None]
    if len(spreads) >= 2:
        put("spread_bps_change", spreads[-1] - spreads[0])
        put("spread_bps_vol", statistics.pstdev(spreads))
    prev_total = _depth(first, "bid") + _depth(first, "ask")
    if prev_total > 0:
        put("book_delta_norm",
            ((_depth(last, "bid") - _depth(first, "bid"))
             - (_depth(last, "ask") - _depth(first, "ask"))) / prev_total)
    return MicroFeatures(values, quality, n_snapshots=len(usable),
                         decision_ts_ms=decision_ts_ms,
                         last_snapshot_ts_ms=last.ts_ms)
