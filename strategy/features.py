"""Feature math for S3: robust z-scores and honest proxies.

No trade tape exists on LBank futures, so there is NO CVD/aggressor-side
measure here. Turnover-delta and book-wall numbers are labeled proxies.
External OI is never interpreted alone: only jointly with price
direction and turnover flow, and only from fresh external rows.
"""
from __future__ import annotations

import math
import statistics
from typing import Optional, Sequence

from data.models import OrderBookSnapshot


def robust_z(values: Sequence[float], x: float) -> Optional[float]:
    """Median/MAD z-score of ``x`` against ``values`` (history only).

    Returns None with fewer than 5 history points. A zero MAD with x at
    the median is 0; a zero MAD with x away from the median is a large
    capped score (constant history + a jump is genuinely extreme)."""
    if len(values) < 5:
        return None
    med = statistics.median(values)
    mad = statistics.median([abs(v - med) for v in values])
    if mad <= 0:
        if x == med:
            return 0.0
        return math.copysign(10.0, x - med)
    return 0.6745 * (x - med) / mad


def stdev(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.pstdev(values)


def interpret_oi(ret: float, oi_change_pct: Optional[float],
                 turnover_delta_proxy: float) -> str:
    """Joint price/OI/flow interpretation. OI alone says nothing.

    Returns one of: unknown, new_longs, new_shorts, short_covering,
    long_unwinding, flat. These are hypotheses about positioning, not
    facts — external OI is reference data from another venue."""
    if oi_change_pct is None or abs(oi_change_pct) < 1e-9 or ret == 0:
        return "unknown" if oi_change_pct is None else "flat"
    flow = turnover_delta_proxy > 0
    if ret > 0 and oi_change_pct > 0:
        return "new_longs" if flow else "price_up_oi_up_no_flow"
    if ret > 0 and oi_change_pct < 0:
        return "short_covering"
    if ret < 0 and oi_change_pct > 0:
        return "new_shorts" if flow else "price_down_oi_up_no_flow"
    return "long_unwinding"


def wall_proxy(snap: OrderBookSnapshot) -> tuple[Optional[str], Optional[float]]:
    """Largest single level's share of visible depth, and its side.

    A proxy only: visible depth is capped (default 10 levels) and orders
    can be spoofed/pulled; never treat this as a real wall."""
    bid_total = sum(lv.volume for lv in snap.bids if lv.volume > 0)
    ask_total = sum(lv.volume for lv in snap.asks if lv.volume > 0)
    total = bid_total + ask_total
    if total <= 0:
        return None, None
    best_bid = max((lv.volume for lv in snap.bids), default=0.0)
    best_ask = max((lv.volume for lv in snap.asks), default=0.0)
    if best_bid >= best_ask:
        return "bid", best_bid / total
    return "ask", best_ask / total
