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
    """External reference OI — NOT LBank data.

    ``ts_ms`` is the exchange timestamp (epoch ms); ``recv_ts_ms`` is when
    the response arrived locally. ``quality`` is 'fresh' or 'stale' as
    judged against EXTERNAL_STALENESS_S at ingest ('legacy_unknown' for
    rows stored before S2.1). Stale points are kept for audit but must be
    excluded from divergence/features."""
    exchange: str
    symbol_ext: str
    symbol_lbank: Optional[str]
    ts_ms: int
    oi: float
    oi_value: Optional[float]
    interval: str
    recv_ts_ms: Optional[int] = None
    quality: str = "fresh"


@dataclass(frozen=True)
class ExtFundingPoint:
    """External reference funding — NOT LBank data. See ExtOIPoint for
    the ts_ms / recv_ts_ms / quality semantics."""
    exchange: str
    symbol_ext: str
    symbol_lbank: Optional[str]
    ts_ms: int
    rate: Optional[float]
    recv_ts_ms: Optional[int] = None
    quality: str = "fresh"


@dataclass(frozen=True)
class ExtPriceQuote:
    """External reference price — NOT LBank data.

    ``price_type`` is explicit ('last' for Bybit tickers, 'mark' for
    Binance premiumIndex) so divergence/mapping comparisons are always
    like-for-like against the matching LBank price field."""
    exchange: str
    symbol_ext: str
    price: float
    price_type: str  # last | mark
    ts_ms: int
    recv_ts_ms: Optional[int] = None


@dataclass(frozen=True)
class MappingRecord:
    lbank_symbol: str
    exchange: str
    status: str  # mapped | unmapped
    ext_symbol: Optional[str] = None
    base: Optional[str] = None
    # multiplier is the EXTERNAL symbol's contract multiplier;
    # lbank_multiplier is the LBank symbol's. Normalizing an external
    # price into LBank contract terms is ext_price / multiplier *
    # lbank_multiplier (S2.1 divergence fix).
    multiplier: float = 1.0
    lbank_multiplier: float = 1.0
    ext_price_type: Optional[str] = None  # last | mark (like-for-like)
    price_check_pct: Optional[float] = None
    reason: Optional[str] = None


@dataclass
class HealthStatus:
    source: str
    healthy: bool
    last_ok_ts_ms: Optional[int] = None
    last_error: Optional[str] = None
    detail: str = ""
