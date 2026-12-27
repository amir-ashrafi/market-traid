"""Binance adapter tests — RECORDED FIXTURES ONLY, NOT LIVE-VERIFIED.

Fixtures follow official Binance fapi docs. Note: openInterestHist officially
covers only the latest 30 days — enforced nowhere here, but recorded in docs.
"""
from __future__ import annotations

import pytest

from config.settings import get_settings
from data.external.binance import (
    AdapterDriftError, BinanceSource, parse_current_oi, parse_oi_history,
    parse_premium_index,
)
from tests.conftest import load


def make_source(routes):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        key = (request.method, request.url.path)
        assert key in routes, f"unexpected request {key}"
        return routes[key]

    settings = get_settings()
    src = BinanceSource(settings, transport=httpx.MockTransport(handler))
    src.rate_limit_s = 0.0
    return src


def test_parse_current_oi_fixture():
    point = parse_current_oi(load("binance_open_interest.json"), 0)
    assert point is not None
    assert point.symbol_ext == "BTCUSDT"
    assert point.oi == 52150.25
    assert point.exchange == "binance"


def test_parse_oi_history_fixture():
    points = parse_oi_history(load("binance_open_interest_hist.json"), "5m")
    assert len(points) == 2
    assert points[0].oi_value == 150570784.07
    assert points[0].ts_ms < points[1].ts_ms


def test_parse_premium_index_fixture():
    fund, mark = parse_premium_index(load("binance_premium_index.json"), 0)
    assert fund is not None and fund.rate == 0.0001
    assert mark is not None and mark.price == 64750.00
    assert mark.price_type == "mark"  # never confused with a last price


def test_drift_shapes():
    with pytest.raises(AdapterDriftError):
        parse_current_oi({"symbol": "X"}, 0)  # missing openInterest
    with pytest.raises(AdapterDriftError):
        parse_oi_history({"nope": 1}, "5m")


def test_latest_oi_funding_prices_roundtrip():
    import httpx

    src = make_source({
        ("GET", "/fapi/v1/openInterest"):
            httpx.Response(200, json=load("binance_open_interest.json")),
        ("GET", "/fapi/v1/premiumIndex"):
            httpx.Response(200, json=load("binance_premium_index.json")),
    })
    oi, funding, prices = _run(src.fetch_latest_oi_funding_prices(["BTCUSDT"]))
    assert oi["BTCUSDT"].oi == 52150.25
    assert funding["BTCUSDT"].rate == 0.0001
    assert prices["BTCUSDT"].price == 64750.00
    assert prices["BTCUSDT"].price_type == "mark"


def _run(coro):
    import asyncio
    return asyncio.run(coro)
