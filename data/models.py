"""Typed records shared across the data engine. No external deps."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class SymbolInfo:
    symbol: str
    base: str
    price_tick: float
    volume_tick: float
    min_order_volume: float
    max_order_volume: float
    min_order_cost: float
    max_leverage: float
    # VERIFIED against raw responses (Nov 15 2026): these are FRACTIONS of the
    # reference price, NOT absolute prices. 0.05 = +/-5%, 0.1 = +/-10%,
    # 0.2 = +/-20% (varies per symbol, e.g. BTCUSDT 0.05, SNDKUSDT 0.2).
    price_limit_upper: float
    price_limit_lower: float
    # Raw needSuspend flag from /instrument (persisted for delisting audits;
    # marketData omits non-active symbols silently).
    need_suspend: int = 0


@dataclass(frozen=True)
class MarketSnapshot:
    symbol: str
    # ts_ms is the RECEIVE time for new rows (ts_quality="recv"): the moment
    # the response arrived, never request start, so features built on ts_ms
    # cannot look ahead. Legacy rows keep their request-start ts and are
    # marked ts_quality="request_start" (see data/storage.py migration).
    ts_ms: int
    last_price: Optional[float]
    marked_price: Optional[float]
    underlying_price: Optional[float]
    funding_rate: Optional[float]
    next_fee_time_ms: Optional[int]
    fee_interval_s: Optional[int]
    volume_24h: Optional[float]
    turnover_24h: Optional[float]
    open_24h: Optional[float]
    high_24h: Optional[float]
    low_24h: Optional[float]
    last_time_s: Optional[int]
    instrument_status: Optional[str]
    request_ts_ms: Optional[int] = None
    recv_ts_ms: Optional[int] = None
    ts_quality: str = "request_start"


@dataclass(frozen=True)
class OrderBookLevel:
    price: float
    volume: float
    orders: Optional[int] = None


@dataclass(frozen=True)
class OrderBookSnapshot:
    symbol: str
    ts_ms: int  # receive time for new rows; see MarketSnapshot note
    depth: int
    bids: tuple[OrderBookLevel, ...]
    asks: tuple[OrderBookLevel, ...]
    request_ts_ms: Optional[int] = None
    recv_ts_ms: Optional[int] = None
    ts_quality: str = "request_start"

    @property
    def best_bid(self) -> Optional[float]:
        return max((lv.price for lv in self.bids), default=None)

    @property
    def best_ask(self) -> Optional[float]:
        return min((lv.price for lv in self.asks), default=None)

    @property
    def mid(self) -> Optional[float]:
        bb, ba = self.best_bid, self.best_ask
        if bb is None or ba is None:
            return None
        return (bb + ba) / 2

    def imbalance(self, levels: int) -> Optional[float]:
        """(bid_vol - ask_vol) / (bid_vol + ask_vol) over top `levels` levels."""
        bid = sum(lv.volume for lv in self.bids[:levels])
        ask = sum(lv.volume for lv in self.asks[:levels])
        if bid + ask <= 0:
            return None
        return (bid - ask) / (bid + ask)


@dataclass(frozen=True)
class ExtOIPoint:
    """External reference OI — NOT LBank data."""
    exchange: str
    symbol_ext: str
    symbol_lbank: Optional[str]
    ts_ms: int
    oi: float
    oi_value: Optional[float]
    interval: str


@dataclass(frozen=True)
class ExtFundingPoint:
    """External reference funding — NOT LBank data."""
    exchange: str
    symbol_ext: str
    symbol_lbank: Optional[str]
    ts_ms: int
    rate: Optional[float]


@dataclass(frozen=True)
class MappingRecord:
    lbank_symbol: str
    exchange: str
    status: str  # mapped | unmapped
    ext_symbol: Optional[str] = None
    base: Optional[str] = None
    multiplier: float = 1.0
    price_check_pct: Optional[float] = None
    reason: Optional[str] = None


@dataclass
class HealthStatus:
    source: str
    healthy: bool
    last_ok_ts_ms: Optional[int] = None
    last_error: Optional[str] = None
    detail: str = ""
