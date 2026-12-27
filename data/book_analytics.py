"""Order-book analytics readiness helpers (S2.2).

These are data-layer measurements only, not signals. Analytics are computed
only from valid, receive-time-stamped books (``ts_quality='recv'`` with a
non-null ``recv_ts_ms``). Legacy request-start rows and crossed/empty books
return ``None`` rather than being silently treated as fresh/usable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from data.models import OrderBookSnapshot


@dataclass(frozen=True)
class BookAnalytics:
    symbol: str
    recv_ts_ms: int
    age_s: float
    stale: bool
    best_bid: float
    best_ask: float
    mid: float
    spread: float
    spread_bps: float
    imbalance: Optional[float]
    bid_depth: float
    ask_depth: float
    total_depth: float
    levels: int


def book_age_s(recv_ts_ms: Optional[int], now_ms: int) -> Optional[float]:
    """Age in seconds, or None when receive time is unknown."""
    if recv_ts_ms is None:
        return None
    return max(0.0, (now_ms - recv_ts_ms) / 1000.0)


def is_book_stale(recv_ts_ms: Optional[int], now_ms: int,
                  stale_after_s: float) -> bool:
    """Unknown receive time is stale by definition."""
    age = book_age_s(recv_ts_ms, now_ms)
    return age is None or age > stale_after_s


def analyze_orderbook(
    snap: OrderBookSnapshot,
    now_ms: int,
    stale_after_s: float,
    levels: Optional[int] = None,
) -> Optional[BookAnalytics]:
    """Spread/depth/imbalance for one valid recv-stamped book.

    ``levels`` limits depth/imbalance to the top N levels per side; the
    default uses the snapshot's stored depth. Returns None for empty,
    crossed, non-positive, or non-recv-stamped books."""
    if snap.ts_quality != "recv" or snap.recv_ts_ms is None:
        return None
    best_bid, best_ask, mid = snap.best_bid, snap.best_ask, snap.mid
    if best_bid is None or best_ask is None or mid is None or mid <= 0 \
            or best_bid <= 0 or best_ask <= 0 or best_bid >= best_ask:
        return None
    use_levels = snap.depth if levels is None else max(1, int(levels))
    bid_depth = sum(lv.volume for lv in snap.bids[:use_levels]
                    if lv.volume > 0)
    ask_depth = sum(lv.volume for lv in snap.asks[:use_levels]
                    if lv.volume > 0)
    age = book_age_s(snap.recv_ts_ms, now_ms)
    assert age is not None  # recv_ts_ms checked above
    spread = best_ask - best_bid
    return BookAnalytics(
        symbol=snap.symbol,
        recv_ts_ms=snap.recv_ts_ms,
        age_s=age,
        stale=age > stale_after_s,
        best_bid=best_bid,
        best_ask=best_ask,
        mid=mid,
        spread=spread,
        spread_bps=spread / mid * 10_000.0,
        imbalance=snap.imbalance(use_levels),
        bid_depth=bid_depth,
        ask_depth=ask_depth,
        total_depth=bid_depth + ask_depth,
        levels=use_levels,
    )
