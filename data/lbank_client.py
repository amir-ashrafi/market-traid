"""Client for the four DOCUMENTED LBank Futures public endpoints.

Base: https://lbkperp.lbank.com — public path /cfd/openApi/v1/pub.
Gateway is a strict allowlist; anything else returns 403 (do not probe).

All requests go through data.resilience.ResilientHttpClient: one global
sequential limiter (settings.min_request_interval_s), backoff with jitter +
Retry-After on 403/429/5xx, circuit breaker after repeated 403s.

Private/authenticated endpoints are NOT implemented here (Stage 6).
"""
from __future__ import annotations

from typing import Any, Optional

import httpx

from config.settings import LBANK_PRODUCT_GROUP, LBANK_REST_BASE, Settings
from data.models import MarketSnapshot, OrderBookLevel, OrderBookSnapshot, SymbolInfo
from data.resilience import (  # noqa: F401  (re-exported for compatibility)
    RETRYABLE_HTTP,
    CircuitOpenError,
    ResilientHttpClient,
    jitter_backoff,
    make_http_client,
)

__all__ = [
    "LBankAPIError", "LBankClient", "parse_instrument", "parse_market",
    "parse_orderbook", "jitter_backoff", "RETRYABLE_HTTP", "CircuitOpenError",
]


class LBankAPIError(RuntimeError):
    """LBank returned an error envelope (or an unusable payload shape).

    Raised instead of silently converting errors to empty data, so a failed
    cycle can never masquerade as an empty-but-ok heartbeat."""


def _f(v: Any) -> Optional[float]:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _check_envelope(body: Any, endpoint: str) -> dict:
    """Validate the {"error_code":0,"msg":...,"success":true} envelope."""
    if not isinstance(body, dict):
        raise LBankAPIError(
            f"LBank {endpoint}: expected JSON object, got {type(body).__name__}")
    error_code = body.get("error_code")
    if error_code not in (0, None) or body.get("success") is False \
            or str(body.get("result", "")).lower() == "false":
        raise LBankAPIError(
            f"LBank {endpoint} error {error_code}: {body.get('msg')}")
    return body


def _data_list(body: dict, endpoint: str) -> list[dict]:
    data = body.get("data")
    if not isinstance(data, list):
        raise LBankAPIError(
            f"LBank {endpoint}: 'data' is {type(data).__name__}, expected list")
    rows = [d for d in data if isinstance(d, dict)]
    if not rows:
        # An empty instrument/market list is never a legitimate success for
        # the full SwapU universe; treat it as an API failure, not "ok".
        raise LBankAPIError(f"LBank {endpoint}: empty data list")
    return rows


def parse_instrument(raw: dict) -> SymbolInfo:
    """Fields verified against a raw real response (Nov 15 2026). Number
    fields arrive as MIXED types (priceTick numeric, minOrderVolume string);
    _f accepts both. priceLimitUpperValue/LowerValue are FRACTIONS of the
    reference price (0.05 = +/-5%, 0.2 = +/-20%), NOT absolute prices."""
    return SymbolInfo(
        symbol=str(raw["symbol"]),
        base=str(raw.get("baseCurrency", "")),
        price_tick=_f(raw.get("priceTick")) or 0.0,
        volume_tick=_f(raw.get("volumeTick")) or 0.0,
        min_order_volume=_f(raw.get("minOrderVolume")) or 0.0,
        max_order_volume=_f(raw.get("maxOrderVolume")) or 0.0,
        min_order_cost=_f(raw.get("minOrderCost")) or 0.0,
        max_leverage=_f(raw.get("maxLeverage")) or 0.0,
        price_limit_upper=_f(raw.get("priceLimitUpperValue")) or 0.0,
        price_limit_lower=_f(raw.get("priceLimitLowerValue")) or 0.0,
        need_suspend=int(_f(raw.get("needSuspend")) or 0),
    )


def parse_market(raw: dict, ts_ms: int,
                 request_ts_ms: Optional[int] = None,
                 recv_ts_ms: Optional[int] = None) -> MarketSnapshot:
    """Verified against a raw real response (Nov 15 2026): fundingRate and
    positionFeeRate are BOTH present and equal (e.g. "0.00005", "0" for
    tokenized stocks); positionFeeTime is the funding interval in seconds
    (14400 crypto, 28800 stocks). Numbers are mixed string/numeric -> _f.
    fundingRate is preferred; the "or" fallback is safe because a "0" string
    is truthy and a numeric 0 falls through to the equal positionFeeRate.

    ts_ms must be the receive time when recv_ts_ms is given; without timing
    arguments the row is conservatively marked ts_quality="request_start"."""
    return MarketSnapshot(
        symbol=str(raw["symbol"]),
        ts_ms=recv_ts_ms if recv_ts_ms is not None else ts_ms,
        last_price=_f(raw.get("lastPrice")),
        marked_price=_f(raw.get("markedPrice")),
        underlying_price=_f(raw.get("underlyingPrice")),
        funding_rate=_f(raw.get("fundingRate") or raw.get("positionFeeRate")),
        next_fee_time_ms=_f(raw.get("nextFeeTime")),
        fee_interval_s=_f(raw.get("positionFeeTime")),
        volume_24h=_f(raw.get("volume")),
        turnover_24h=_f(raw.get("turnover")),
        open_24h=_f(raw.get("openPrice")),
        high_24h=_f(raw.get("highestPrice")),
        low_24h=_f(raw.get("lowestPrice")),
        last_time_s=_f(raw.get("lastTime")),
        instrument_status=str(raw.get("instrumentStatus", "")) or None,
        request_ts_ms=request_ts_ms,
        recv_ts_ms=recv_ts_ms,
        ts_quality="recv" if recv_ts_ms is not None else "request_start",
    )


def parse_orderbook(symbol: str, raw: dict, depth: int, ts_ms: int,
                    request_ts_ms: Optional[int] = None,
                    recv_ts_ms: Optional[int] = None) -> OrderBookSnapshot:
    """Parse the REAL marketOrder response (owner-provided raw sample, Nov 15
    2026): payload lives under "data" as
    {"symbol": "BTCUSDT", "asks": [{"volume": "17.1036", "price": "64719.9",
    "orders": "1"}, ...], "bids": [...]}, string numbers, asks ascending,
    bids descending, wrapped in the {"error_code":0,"msg":...,"success":true}
    envelope.

    The PREVIOUS fixture was invented (top-level {asks, bids}, numeric
    values, no envelope) — root cause of 5823 NULL-best_bid rows. The real
    shape is now the primary path; legacy/list tolerances remain only for
    forward compatibility and any unrecognized/empty shape parses to an
    EMPTY book (the collector never stores empty books)."""

    def as_level(lv: Any) -> Optional[OrderBookLevel]:
        if isinstance(lv, dict):
            price = _f(lv.get("price"))
            volume = _f(lv.get("volume"))
            orders = _f(lv.get("orders"))
        elif isinstance(lv, (list, tuple)) and len(lv) >= 2:
            price, volume = _f(lv[0]), _f(lv[1])
            orders = _f(lv[2]) if len(lv) >= 3 else None
        else:
            return None
        if price is None or volume is None:
            return None
        return OrderBookLevel(price=price, volume=volume, orders=orders)

    def levels(side: Any) -> tuple[OrderBookLevel, ...]:
        out = []
        for lv in (side or []) if isinstance(side, list) else []:
            level = as_level(lv)
            if level:
                out.append(level)
        return tuple(out)

    body = raw.get("data") if isinstance(raw.get("data"), dict) else raw
    bids = levels(body.get("bids"))
    asks = levels(body.get("asks"))
    return OrderBookSnapshot(
        symbol=symbol,
        ts_ms=recv_ts_ms if recv_ts_ms is not None else ts_ms,
        depth=depth,
        bids=bids,
        asks=asks,
        request_ts_ms=request_ts_ms,
        recv_ts_ms=recv_ts_ms,
        ts_quality="recv" if recv_ts_ms is not None else "request_start",
    )


class LBankClient:
    """Thin async client over the shared resilience layer.

    Transport is injectable for offline fixture tests. ``last_request_ts_ms``
    / ``last_recv_ts_ms`` carry the timing of the most recent request so the
    collector stamps rows with receive time (no look-ahead)."""

    def __init__(
        self,
        settings: Settings,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        base_url: str = LBANK_REST_BASE,
        clock=None,
        sleep=None,
        wall_clock_ms=None,
        rng=None,
    ) -> None:
        self.settings = settings
        self._http = ResilientHttpClient(
            settings, "lbank",
            make_http_client(settings, base_url, transport),
            min_interval_s=settings.min_request_interval_s,
            clock=clock, sleep=sleep, wall_clock_ms=wall_clock_ms, rng=rng,
            # Fresh pool on stale-connection recycling; an injected
            # transport (tests) is reused, production gets a new pool.
            client_factory=lambda: make_http_client(
                settings, base_url, transport),
        )

    @property
    def policy(self):
        return self._http.policy

    @property
    def last_request_ts_ms(self) -> Optional[int]:
        return self._http.last_request_ts_ms

    @property
    def last_recv_ts_ms(self) -> Optional[int]:
        return self._http.last_recv_ts_ms

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _get(self, path: str, params: dict[str, Any]) -> httpx.Response:
        return await self._http.get(path, params=params)

    async def get_instrument(self, product_group: str = LBANK_PRODUCT_GROUP) -> list[dict]:
        resp = await self._get("/cfd/openApi/v1/pub/instrument",
                               {"productGroup": product_group})
        resp.raise_for_status()
        return _data_list(_check_envelope(resp.json(), "instrument"), "instrument")

    async def get_market_data(
        self, product_group: str = LBANK_PRODUCT_GROUP
    ) -> list[dict]:
        resp = await self._get("/cfd/openApi/v1/pub/marketData",
                               {"productGroup": product_group})
        resp.raise_for_status()
        return _data_list(_check_envelope(resp.json(), "marketData"), "marketData")

    async def get_orderbook(self, symbol: str, depth: int) -> dict:
        resp = await self._get("/cfd/openApi/v1/pub/marketOrder",
                               {"symbol": symbol, "depth": depth})
        resp.raise_for_status()
        return _check_envelope(resp.json(), "marketOrder")

    async def get_time(self) -> dict:
        resp = await self._get("/cfd/openApi/v1/pub/getTime", {})
        resp.raise_for_status()
        return _check_envelope(resp.json(), "getTime")

    # --- convenience typed wrappers ---
    async def fetch_symbols(self) -> list[SymbolInfo]:
        return [parse_instrument(d) for d in await self.get_instrument()]

    async def fetch_market_snapshots(
            self, ts_ms: Optional[int] = None) -> list[MarketSnapshot]:
        rows = await self.get_market_data()
        recv = self.last_recv_ts_ms
        return [parse_market(d, ts_ms if ts_ms is not None else (recv or 0),
                             request_ts_ms=self.last_request_ts_ms,
                             recv_ts_ms=recv)
                for d in rows]

    async def fetch_orderbook(self, symbol: str, depth: int,
                              ts_ms: Optional[int] = None) -> OrderBookSnapshot:
        body = await self.get_orderbook(symbol, depth)
        recv = self.last_recv_ts_ms
        return parse_orderbook(
            symbol, body, depth,
            ts_ms if ts_ms is not None else (recv or 0),
            request_ts_ms=self.last_request_ts_ms, recv_ts_ms=recv)
