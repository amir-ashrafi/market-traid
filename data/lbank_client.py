"""Client for the four DOCUMENTED LBank Futures public endpoints.

Base: https://lbkperp.lbank.com — public path /cfd/openApi/v1/pub.
Gateway is a strict allowlist; anything else returns 403 (do not probe).

Private/authenticated endpoints are NOT implemented here (Stage 6).
"""
from __future__ import annotations

import asyncio
import random
from typing import Any, Optional, Protocol

import httpx

from config.settings import LBANK_PRODUCT_GROUP, LBANK_REST_BASE, Settings
from data.models import MarketSnapshot, OrderBookLevel, OrderBookSnapshot, SymbolInfo

RETRYABLE_HTTP = {403, 429, 500, 502, 503, 504}


class Clock(Protocol):
    def time(self) -> float: ...


def _f(v: Any) -> Optional[float]:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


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


def parse_market(raw: dict, ts_ms: int) -> MarketSnapshot:
    """Verified against a raw real response (Nov 15 2026): fundingRate and
    positionFeeRate are BOTH present and equal (e.g. "0.00005", "0" for
    tokenized stocks); positionFeeTime is the funding interval in seconds
    (14400 crypto, 28800 stocks). Numbers are mixed string/numeric -> _f.
    fundingRate is preferred; the "or" fallback is safe because a "0" string
    is truthy and a numeric 0 falls through to the equal positionFeeRate."""
    return MarketSnapshot(
        symbol=str(raw["symbol"]),
        ts_ms=ts_ms,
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
    )


def parse_orderbook(symbol: str, raw: dict, depth: int, ts_ms: int) -> OrderBookSnapshot:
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
        ts_ms=ts_ms,
        depth=depth,
        bids=bids,
        asks=asks,
    )


class LBankClient:
    """Thin async client. Transport is injectable for offline fixture tests."""

    def __init__(
        self,
        settings: Settings,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        base_url: str = LBANK_REST_BASE,
    ) -> None:
        self.settings = settings
        self._client = httpx.AsyncClient(base_url=base_url, timeout=15.0, transport=transport)
        self._last_request_ts = 0.0
        # ONE global sequential limiter: every request (market bulk, order
        # book, time) passes through this lock, guaranteeing requests are
        # sequential and >= min_request_interval_s apart, across ALL loops.
        self._req_lock = asyncio.Lock()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _pace(self) -> None:
        """Sequential pacing: >= settings.min_request_interval_s between requests."""
        now = asyncio.get_running_loop().time()
        wait = self.settings.min_request_interval_s - (now - self._last_request_ts)
        if wait > 0:
            await asyncio.sleep(wait)
        self._last_request_ts = asyncio.get_running_loop().time()

    async def _get(
        self, path: str, params: dict[str, Any]
    ) -> httpx.Response:
        async with self._req_lock:
            await self._pace()
            return await self._client.get(path, params=params)

    async def get_instrument(self, product_group: str = LBANK_PRODUCT_GROUP) -> list[dict]:
        resp = await self._get("/cfd/openApi/v1/pub/instrument",
                               {"productGroup": product_group})
        resp.raise_for_status()
        data = resp.json().get("data") or []
        return [d for d in data if isinstance(d, dict)]

    async def get_market_data(
        self, product_group: str = LBANK_PRODUCT_GROUP
    ) -> list[dict]:
        resp = await self._get("/cfd/openApi/v1/pub/marketData",
                               {"productGroup": product_group})
        resp.raise_for_status()
        data = resp.json().get("data") or []
        return [d for d in data if isinstance(d, dict)]

    async def get_orderbook(self, symbol: str, depth: int) -> dict:
        resp = await self._get("/cfd/openApi/v1/pub/marketOrder",
                               {"symbol": symbol, "depth": depth})
        resp.raise_for_status()
        body = resp.json()
        if isinstance(body, dict) and body.get("error_code") not in (0, None):
            raise RuntimeError(f"LBank orderbook error {body.get('error_code')}: "
                               f"{body.get('msg')}")
        return body

    async def get_time(self) -> dict:
        resp = await self._get("/cfd/openApi/v1/pub/getTime", {})
        resp.raise_for_status()
        return resp.json()

    # --- convenience typed wrappers ---
    async def fetch_symbols(self) -> list[SymbolInfo]:
        return [parse_instrument(d) for d in await self.get_instrument()]

    async def fetch_market_snapshots(self, ts_ms: int) -> list[MarketSnapshot]:
        return [parse_market(d, ts_ms) for d in await self.get_market_data()]

    async def fetch_orderbook(self, symbol: str, depth: int, ts_ms: int) -> OrderBookSnapshot:
        return parse_orderbook(symbol, await self.get_orderbook(symbol, depth), depth, ts_ms)


def jitter_backoff(
    attempt: int, base_s: float, max_s: float, jitter_frac: float, rng: random.Random
) -> float:
    """Exponential backoff with multiplicative jitter. attempt starts at 0."""
    raw = min(max_s, base_s * (2 ** attempt))
    return raw * (1.0 - jitter_frac + 2 * jitter_frac * rng.random())
