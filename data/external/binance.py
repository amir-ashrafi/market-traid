"""Binance USDⓈ-M futures public adapter (OFFICIAL public endpoints, no keys).

Endpoints used (developers.binance.com/docs/derivatives/usds-margined-futures):
- GET /fapi/v1/openInterest?symbol=            -> current OI
- GET /futures/data/openInterestHist           -> ONLY latest 30 days,
  period: 5m|15m|30m|1h|2h|4h|6h|12h|1d, limit<=500
- GET /fapi/v1/premiumIndex?symbol=            -> current funding (lastFundingRate)
  and markPrice.
- GET /fapi/v1/fundingRate?symbol=             -> funding history

STATUS: NOT LIVE-VIEWED from this machine (geo-blocked at build time).
Parsed against recorded fixtures + official docs; outputs are
"external reference — NOT LBank data". Schema drift raises AdapterDriftError.
"""
from __future__ import annotations

import asyncio
from typing import Any, Optional, Sequence

import httpx

from config.settings import BINANCE_FAPI_BASE, Settings
from data.models import ExtFundingPoint, ExtOIPoint
from data.external.base import ExternalSource

OI_PERIODS = {"5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"}


class AdapterDriftError(RuntimeError):
    """Response shape no longer matches the recorded/documented schema."""


def _f(v: Any) -> Optional[float]:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def parse_current_oi(payload: dict, exchange_ts_ms: int) -> Optional[ExtOIPoint]:
    if "openInterest" not in payload or "symbol" not in payload:
        raise AdapterDriftError(f"binance openInterest: unexpected shape {payload.keys()}")
    oi = _f(payload.get("openInterest"))
    if oi is None:
        return None
    return ExtOIPoint(
        exchange="binance", symbol_ext=str(payload["symbol"]).upper(),
        symbol_lbank=None, ts_ms=int(_f(payload.get("time")) or exchange_ts_ms),
        oi=oi, oi_value=None, interval="snapshot",
    )


def parse_oi_history(payload: Any, period: str) -> list[ExtOIPoint]:
    if not isinstance(payload, list):
        raise AdapterDriftError(f"binance openInterestHist: unexpected shape {type(payload).__name__}")
    points: list[ExtOIPoint] = []
    for row in payload:
        oi = _f(row.get("sumOpenInterest"))
        ts = _f(row.get("timestamp"))
        if oi is None or ts is None:
            continue
        points.append(ExtOIPoint(
            exchange="binance", symbol_ext=str(row.get("symbol", "")).upper(),
            symbol_lbank=None, ts_ms=int(ts), oi=oi,
            oi_value=_f(row.get("sumOpenInterestValue")), interval=period,
        ))
    points.sort(key=lambda p: p.ts_ms)
    return points


def parse_premium_index(payload: dict, exchange_ts_ms: int) -> tuple[Optional[ExtFundingPoint],
                                                                     Optional[float]]:
    if "symbol" not in payload:
        raise AdapterDriftError(f"binance premiumIndex: unexpected shape {payload.keys()}")
    rate = _f(payload.get("lastFundingRate"))
    mark = _f(payload.get("markPrice"))
    fund = None
    if rate is not None:
        fund = ExtFundingPoint(
            exchange="binance", symbol_ext=str(payload["symbol"]).upper(),
            symbol_lbank=None, ts_ms=int(_f(payload.get("time")) or exchange_ts_ms),
            rate=rate,
        )
    return fund, mark


def parse_funding_history(payload: Any) -> list[ExtFundingPoint]:
    if not isinstance(payload, list):
        raise AdapterDriftError(f"binance fundingRate: unexpected shape {type(payload).__name__}")
    points: list[ExtFundingPoint] = []
    for row in payload:
        rate = _f(row.get("fundingRate"))
        ts = _f(row.get("fundingTime"))
        if rate is None or ts is None:
            continue
        points.append(ExtFundingPoint(
            exchange="binance", symbol_ext=str(row.get("symbol", "")).upper(),
            symbol_lbank=None, ts_ms=int(ts), rate=rate,
        ))
    points.sort(key=lambda p: p.ts_ms)
    return points


class BinanceSource(ExternalSource):
    name = "binance"

    def __init__(self, settings: Settings,
                 transport: Optional[httpx.AsyncBaseTransport] = None,
                 base_url: str = BINANCE_FAPI_BASE) -> None:
        super().__init__(settings, transport)
        self.rate_limit_s = settings.binance_rate_limit_s
        self._client = httpx.AsyncClient(base_url=base_url, timeout=15.0,
                                         transport=transport)
        self._last_ts = 0.0
        self.last_error: Optional[str] = None

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _pace(self) -> None:
        now = asyncio.get_running_loop().time()
        wait = self.rate_limit_s - (now - self._last_ts)
        if wait > 0:
            await asyncio.sleep(wait)
        self._last_ts = asyncio.get_running_loop().time()

    async def _get(self, path: str, params: dict[str, Any]) -> Any:
        await self._pace()
        resp = await self._client.get(path, params=params)
        self.last_error = None if resp.status_code < 400 else f"http {resp.status_code}"
        resp.raise_for_status()
        return resp.json()

    async def fetch_latest_oi_funding_prices(
        self, ext_symbols: Sequence[str]
    ) -> tuple[dict[str, ExtOIPoint], dict[str, ExtFundingPoint], dict[str, float]]:
        oi: dict[str, ExtOIPoint] = {}
        funding: dict[str, ExtFundingPoint] = {}
        prices: dict[str, float] = {}
        now_ms = int(asyncio.get_running_loop().time() * 1000)
        for symbol in ext_symbols:
            s = symbol.upper()
            oi_point = parse_current_oi(
                await self._get("/fapi/v1/openInterest", {"symbol": s}), now_ms)
            if oi_point:
                oi[s] = oi_point
            fund, mark = parse_premium_index(
                await self._get("/fapi/v1/premiumIndex", {"symbol": s}), now_ms)
            if fund:
                funding[s] = fund
            if mark:
                prices[s] = mark
        return oi, funding, prices

    async def fetch_oi_history(
        self, ext_symbol: str, period: str = "5m", limit: int = 500
    ) -> list[ExtOIPoint]:
        if period not in OI_PERIODS:
            raise ValueError(f"binance period must be one of {sorted(OI_PERIODS)}")
        points: list[ExtOIPoint] = []
        remaining = min(limit, 500)
        while remaining > 0:
            payload = await self._get("/futures/data/openInterestHist", {
                "symbol": ext_symbol.upper(), "period": period,
                "limit": remaining,
            })
            batch = parse_oi_history(payload, period)
            points.extend(batch)
            remaining -= len(batch)
            if not batch:
                break
        return points
