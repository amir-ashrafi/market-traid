"""Bybit v5 public adapter (OFFICIAL public endpoints, no keys, read-only).

Endpoints used (documented at bybit-exchange.github.io/docs/v5/market/*):
- GET /v5/market/tickers?category=linear      -> lastPrice, openInterest, fundingRate
  (ONE bulk request for the whole linear universe; S2.1)
- GET /v5/market/open-interest?category=linear -> history back to symbol launch
  intervalTime: 5min|15min|30min|1h|4h|1d, limit<=200, cursor pagination.

STATUS: NOT LIVE-VIEWED from this machine (geo-blocked at build time).
Parsed against recorded fixtures + official docs; treat outputs as
"external reference — NOT LBank data". Schema drift raises AdapterDriftError.
"""
from __future__ import annotations

import time
from typing import Any, Optional, Sequence

import httpx

from config.settings import BYBIT_REST_BASE, Settings
from data.models import ExtFundingPoint, ExtOIPoint, ExtPriceQuote
from data.external.base import ExternalSource, is_retryable_status

OI_INTERVALS = {"5min", "15min", "30min", "1h", "4h", "1d"}


class AdapterDriftError(RuntimeError):
    """Response shape no longer matches the recorded/documented schema."""


def _f(v: Any) -> Optional[float]:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def parse_tickers(payload: dict, exchange_ts_ms: int,
                  recv_ts_ms: Optional[int] = None,
                  ) -> tuple[dict[str, ExtOIPoint],
                             dict[str, ExtFundingPoint],
                             dict[str, ExtPriceQuote]]:
    """Returns (open_interest, funding_rate, last-price quotes) per raw
    symbol. The payload's own ``time`` field wins over the caller's
    fallback timestamp; recv_ts_ms stamps local arrival."""
    result = payload.get("result") or {}
    if not isinstance(result, dict) or "list" not in result:
        raise AdapterDriftError(f"bybit tickers: unexpected shape {type(result).__name__}")
    payload_ts = _f(payload.get("time"))
    if payload_ts:
        exchange_ts_ms = int(payload_ts)
    oi: dict[str, ExtOIPoint] = {}
    funding: dict[str, ExtFundingPoint] = {}
    prices: dict[str, ExtPriceQuote] = {}
    for row in result["list"] or []:
        symbol = str(row.get("symbol", "")).upper()
        if not symbol:
            continue
        oi_v = _f(row.get("openInterest"))
        if oi_v is not None:
            oi[symbol] = ExtOIPoint(
                exchange="bybit", symbol_ext=symbol, symbol_lbank=None,
                ts_ms=exchange_ts_ms, oi=oi_v, oi_value=None,
                interval="snapshot", recv_ts_ms=recv_ts_ms,
            )
        rate = _f(row.get("fundingRate"))
        if rate is not None:
            funding[symbol] = ExtFundingPoint(
                exchange="bybit", symbol_ext=symbol, symbol_lbank=None,
                ts_ms=exchange_ts_ms, rate=rate, recv_ts_ms=recv_ts_ms,
            )
        price = _f(row.get("lastPrice"))
        if price is not None:
            prices[symbol] = ExtPriceQuote(
                exchange="bybit", symbol_ext=symbol, price=price,
                price_type="last", ts_ms=exchange_ts_ms,
                recv_ts_ms=recv_ts_ms)
    return oi, funding, prices


def parse_open_interest_history(payload: dict, interval: str) -> list[ExtOIPoint]:
    result = payload.get("result") or {}
    rows = result.get("list")
    if not isinstance(rows, list):
        raise AdapterDriftError(f"bybit open-interest: unexpected shape {type(result).__name__}")
    points: list[ExtOIPoint] = []
    for row in rows or []:
        oi = _f(row.get("openInterest"))
        ts = _f(row.get("timestamp"))
        if oi is None or ts is None:
            continue
        points.append(ExtOIPoint(
            exchange="bybit", symbol_ext=str(row.get("symbol", "")).upper(),
            symbol_lbank=None, ts_ms=int(ts), oi=oi, oi_value=None, interval=interval,
        ))
    points.sort(key=lambda p: p.ts_ms)
    return points


class BybitSource(ExternalSource):
    name = "bybit"

    def __init__(self, settings: Settings,
                 transport: Optional[httpx.AsyncBaseTransport] = None,
                 base_url: str = BYBIT_REST_BASE) -> None:
        super().__init__(settings, transport)
        self.rate_limit_s = settings.bybit_rate_limit_s
        self._http = self._resilient(base_url, self.rate_limit_s, transport)

    @property
    def policy(self):
        return self._http.policy

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _get(self, path: str, params: dict[str, Any]) -> dict:
        resp = await self._http.get(path, params=params)
        self.last_error = None
        if is_retryable_status(resp.status_code):
            self.last_error = f"http {resp.status_code}"
        if resp.status_code >= 400:
            resp.raise_for_status()
        body = resp.json()
        if body.get("retCode") != 0:
            self.last_error = f"bybit retCode {body.get('retCode')}: {body.get('retMsg')}"
            raise RuntimeError(self.last_error)
        return body

    async def _fetch_tickers_bulk(
        self,
    ) -> tuple[dict[str, ExtOIPoint], dict[str, ExtFundingPoint],
               dict[str, ExtPriceQuote]]:
        """ONE bulk tickers request for the whole linear universe
        (instead of one request per symbol)."""
        body = await self._get("/v5/market/tickers", {"category": "linear"})
        return parse_tickers(body, int(time.time() * 1000),
                             recv_ts_ms=self._http.last_recv_ts_ms)

    async def fetch_price_universe(self) -> dict[str, ExtPriceQuote]:
        _oi, _funding, prices = await self._fetch_tickers_bulk()
        return prices

    async def fetch_latest_oi_funding_prices(
        self, ext_symbols: Sequence[str]
    ) -> tuple[dict[str, ExtOIPoint], dict[str, ExtFundingPoint],
               dict[str, ExtPriceQuote]]:
        oi, funding, prices = await self._fetch_tickers_bulk()
        wanted = {s.upper() for s in ext_symbols}
        return ({k: v for k, v in oi.items() if k in wanted},
                {k: v for k, v in funding.items() if k in wanted},
                {k: v for k, v in prices.items() if k in wanted})

    async def fetch_oi_history(
        self, ext_symbol: str, interval: str = "5min", limit: int = 200
    ) -> list[ExtOIPoint]:
        if interval not in OI_INTERVALS:
            raise ValueError(f"bybit interval must be one of {sorted(OI_INTERVALS)}")
        points: list[ExtOIPoint] = []
        seen_ts: set[int] = set()
        seen_cursors: set[str] = set()
        cursor: Optional[str] = None
        while True:
            params: dict[str, Any] = {
                "category": "linear", "symbol": ext_symbol.upper(),
                "intervalTime": interval, "limit": min(200, limit),
            }
            if cursor:
                params["cursor"] = cursor
            body = await self._get("/v5/market/open-interest", params)
            batch = parse_open_interest_history(body, interval)
            fresh = [pt for pt in batch if pt.ts_ms not in seen_ts]
            seen_ts.update(pt.ts_ms for pt in fresh)
            points.extend(fresh)
            limit -= len(fresh)
            cursor = ((body.get("result") or {}).get("nextPageCursor")) or None
            if not cursor or limit <= 0 or not fresh:
                break
            if cursor in seen_cursors:  # defensive: never loop on a cursor
                break
            seen_cursors.add(cursor)
        points.sort(key=lambda pt: pt.ts_ms)
        return points
