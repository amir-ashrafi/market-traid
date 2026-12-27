"""Bybit adapter tests — RECORDED FIXTURES ONLY, NOT LIVE-VERIFIED.

Fixtures follow the official Bybit v5 docs; the adapter must detect schema
drift via AdapterDriftError if the live shape differs.
"""
from __future__ import annotations

import pytest

from config.settings import get_settings
from data.external.bybit import AdapterDriftError, BybitSource, parse_tickers
from tests.conftest import load


def make_source(routes):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        key = (request.method, request.url.path)
        assert key in routes, f"unexpected request {key}"
        return routes[key]

    settings = get_settings()
    src = BybitSource(settings, transport=httpx.MockTransport(handler))
    # disable pacing sleep in tests
    src.rate_limit_s = 0.0
    return src


def test_parse_tickers_fixture():
    body = load("bybit_tickers.json")
    oi, funding, prices = parse_tickers(body, 1794753630000)
    assert oi["BTCUSDT"].oi == 52000.5
    assert funding["BTCUSDT"].rate == 0.0001
    assert prices["BTCUSDT"].price == 64750.10
    assert prices["BTCUSDT"].price_type == "last"
    assert oi["1000PEPEUSDT"].oi == 987654321.0
    # external reference labeling rule: exchange name always present
    assert all(p.exchange == "bybit" for p in oi.values())


def test_drift_on_bad_shape():
    with pytest.raises(AdapterDriftError):
        parse_tickers({"retCode": 0, "result": {"unexpected": 1}}, 0)


def test_error_retcode_raises():
    import httpx

    body = load("bybit_error.json")
    src = make_source({
        ("GET", "/v5/market/tickers"): httpx.Response(200, json=body),
    })
    with pytest.raises(RuntimeError, match="retCode"):
        _run(src.fetch_latest_oi_funding_prices(["BTCUSDT"]))


def test_oi_history_fixture():
    import httpx

    body = load("bybit_open_interest.json")
    src = make_source({
        ("GET", "/v5/market/open-interest"): httpx.Response(200, json=body),
    })
    points = _run(src.fetch_oi_history("BTCUSDT", "5min", limit=200))
    assert [p.oi for p in points] == [51980.12, 51990.44]
    assert points[0].ts_ms < points[1].ts_ms  # oldest -> newest


def _run(coro):
    import asyncio
    return asyncio.run(coro)
