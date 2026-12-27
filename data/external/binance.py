"""Binance USDⓈ-M futures public adapter (OFFICIAL public endpoints, no keys).

Endpoints used (developers.binance.com/docs/derivatives/usds-margined-futures):
- GET /fapi/v1/openInterest?symbol=            -> current OI
- GET /futures/data/openInterestHist           -> ONLY latest 30 days,
  period: 5m|15m|30m|1h|2h|4h|6h|12h|1d, limit<=500
- GET /fapi/v1/premiumIndex (no symbol)       -> bulk funding
  (lastFundingRate) + markPrice for the whole universe in ONE request.
- GET /fapi/v1/openInterest?symbol= stays per-symbol (no bulk current-OI
  endpoint is documented); the collector caps how many symbols are polled.
- GET /fapi/v1/fundingRate?symbol=             -> funding history

STATUS: NOT LIVE-VIEWED from this machine (geo-blocked at build time).
Parsed against recorded fixtures + official docs; outputs are
"external reference — NOT LBank data". Schema drift raises AdapterDriftError.
"""
from __future__ import annotations

import time
from typing import Any, Optional, Sequence

import httpx

from config.settings import BINANCE_FAPI_BASE, Settings
from data.models import ExtFundingPoint, ExtOIPoint, ExtPriceQuote
from data.external.base import CircuitOpenError, ExternalSource

OI_PERIODS = {"5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"}


class AdapterDriftError(RuntimeError):
    """Response shape no longer matches the recorded/documented schema."""


def _f(v: Any) -> Optional[float]:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def parse_current_oi(payload: dict, exchange_ts_ms: int,
                     recv_ts_ms: Optional[int] = None) -> Optional[ExtOIPoint]:
    if "openInterest" not in payload or "symbol" not in payload:
        raise AdapterDriftError(f"binance openInterest: unexpected shape {payload.keys()}")
    oi = _f(payload.get("openInterest"))
    if oi is None:
        return None
    return ExtOIPoint(
        exchange="binance", symbol_ext=str(payload["symbol"]).upper(),
        symbol_lbank=None, ts_ms=int(_f(payload.get("time")) or exchange_ts_ms),
        oi=oi, oi_value=None, interval="snapshot", recv_ts_ms=recv_ts_ms,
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


def parse_premium_index(payload: dict, exchange_ts_ms: int,
                        recv_ts_ms: Optional[int] = None,
                        ) -> tuple[Optional[ExtFundingPoint],
                                   Optional[ExtPriceQuote]]:
    """One premiumIndex row -> (funding, MARK-price quote). The price is
    a mark price, never a last price; the quote says so explicitly."""
    if "symbol" not in payload:
        raise AdapterDriftError(f"binance premiumIndex: unexpected shape {payload.keys()}")
    symbol = str(payload["symbol"]).upper()
    ts_ms = int(_f(payload.get("time")) or exchange_ts_ms)
    rate = _f(payload.get("lastFundingRate"))
    mark = _f(payload.get("markPrice"))
    fund = None
    if rate is not None:
        fund = ExtFundingPoint(
            exchange="binance", symbol_ext=symbol, symbol_lbank=None,
            ts_ms=ts_ms, rate=rate, recv_ts_ms=recv_ts_ms,
        )
    quote = None
    if mark is not None:
        quote = ExtPriceQuote(
            exchange="binance", symbol_ext=symbol, price=mark,
            price_type="mark", ts_ms=ts_ms, recv_ts_ms=recv_ts_ms)
    return fund, quote


def parse_premium_index_bulk(payload: Any, exchange_ts_ms: int,
                             recv_ts_ms: Optional[int] = None,
                             ) -> tuple[dict[str, ExtFundingPoint],
                                        dict[str, ExtPriceQuote]]:
    """Bulk premiumIndex (no symbol param) returns a list; a single dict
    is also accepted. Returns (funding, mark-price quotes) per symbol."""
    rows = payload if isinstance(payload, list) else [payload]
    funding: dict[str, ExtFundingPoint] = {}
    prices: dict[str, ExtPriceQuote] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise AdapterDriftError(
                f"binance premiumIndex bulk: unexpected row {type(row).__name__}")
        fund, quote = parse_premium_index(row, exchange_ts_ms, recv_ts_ms)
        if fund:
            funding[fund.symbol_ext] = fund
        if quote:
            prices[quote.symbol_ext] = quote
    return funding, prices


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
        self._http = self._resilient(base_url, self.rate_limit_s, transport)

    @property
    def policy(self):
        return self._http.policy

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _get(self, path: str, params: dict[str, Any]) -> Any:
        resp = await self._http.get(path, params=params)
        self.last_error = None if resp.status_code < 400 else f"http {resp.status_code}"
        resp.raise_for_status()
        return resp.json()

    async def fetch_price_universe(self) -> dict[str, ExtPriceQuote]:
        """ONE bulk premiumIndex request: mark-price quotes, whole
        universe. External reference — NOT LBank data."""
        payload = await self._get("/fapi/v1/premiumIndex", {})
        _funding, prices = parse_premium_index_bulk(
            payload, int(time.time() * 1000),
            recv_ts_ms=self._http.last_recv_ts_ms)
        return prices

    async def fetch_latest_oi_funding_prices(
        self, ext_symbols: Sequence[str]
    ) -> tuple[dict[str, ExtOIPoint], dict[str, ExtFundingPoint],
               dict[str, ExtPriceQuote]]:
        wanted = [s.upper() for s in ext_symbols]
        # funding + mark prices for ALL symbols in one bulk request
        payload = await self._get("/fapi/v1/premiumIndex", {})
        funding_all, prices_all = parse_premium_index_bulk(
            payload, int(time.time() * 1000),
            recv_ts_ms=self._http.last_recv_ts_ms)
        funding = {k: funding_all[k] for k in wanted if k in funding_all}
        prices = {k: prices_all[k] for k in wanted if k in prices_all}
        # current OI has no documented bulk endpoint: one request per
        # symbol, paced by the resilience limiter. The collector caps the
        # symbol set (EXTERNAL_MAX_SYMBOLS, highest turnover first).
        oi: dict[str, ExtOIPoint] = {}
        last_error: Optional[BaseException] = None
        for symbol in wanted:
            try:
                point = parse_current_oi(
                    await self._get("/fapi/v1/openInterest",
                                    {"symbol": symbol}),
                    int(time.time() * 1000),
                    recv_ts_ms=self._http.last_recv_ts_ms)
            except CircuitOpenError:
                raise  # breaker open: fail fast, do not spin per symbol
            except Exception as exc:  # one bad/delisted symbol must not
                last_error = exc       # kill OI for every other symbol
                continue
            if point:
                oi[symbol] = point
        if wanted and not oi and last_error is not None:
            raise last_error
        return oi, funding, prices

    async def fetch_oi_history(
        self, ext_symbol: str, period: str = "5m", limit: int = 500
    ) -> list[ExtOIPoint]:
        """OI history, oldest->newest. Pages backwards with ``endTime``
        set just before the oldest point of the previous page (S2.1 fix:
        without it every page repeated the latest window and duplicated
        points). Duplicates are dropped defensively; a short page means
        the 30-day window is exhausted."""
        if period not in OI_PERIODS:
            raise ValueError(f"binance period must be one of {sorted(OI_PERIODS)}")
        points: list[ExtOIPoint] = []
        seen_ts: set[int] = set()
        end_time: Optional[int] = None
        while len(points) < limit:
            page_size = min(500, limit - len(points))
            params: dict[str, Any] = {
                "symbol": ext_symbol.upper(), "period": period,
                "limit": page_size,
            }
            if end_time is not None:
                params["endTime"] = end_time
            payload = await self._get(
                "/futures/data/openInterestHist", params)
            batch = parse_oi_history(payload, period)
            fresh = [pt for pt in batch if pt.ts_ms not in seen_ts]
            if not fresh:
                break
            seen_ts.update(pt.ts_ms for pt in fresh)
            points.extend(fresh)
            if len(batch) < page_size:
                break  # short page: no older data in the 30-day window
            end_time = min(pt.ts_ms for pt in batch) - 1
        points.sort(key=lambda pt: pt.ts_ms)
        return points[:limit]
