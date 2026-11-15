from __future__ import annotations

from config.settings import get_settings
from data.lbank_client import LBankClient, jitter_backoff, parse_market
from tests.conftest import load


def make_client(routes):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        key = (request.method, request.url.path)
        assert key in routes, f"unexpected request {key}"
        return routes[key]

    settings = get_settings()
    transport = httpx.MockTransport(handler)
    return LBankClient(settings, transport=transport)


def test_parse_market_fixture():
    raw = load("lbank_market_data.json")["data"][0]
    snap = parse_market(raw, ts_ms=1794753630000)
    assert snap.symbol == "SPACE1USDT"
    assert snap.last_price == 0.002733
    assert snap.funding_rate == 0.00005
    assert snap.fee_interval_s == 14400
    assert snap.volume_24h == 181353846.5


def test_market_data_via_mock_transport():
    import httpx

    body = load("lbank_market_data.json")
    client = make_client({
        ("GET", "/cfd/openApi/v1/pub/marketData"): httpx.Response(200, json=body),
    })
    snaps = _run(client.fetch_market_snapshots(1794753630000))
    assert len(snaps) == 3
    assert snaps[1].symbol == "BIANRENSHENGUSDT"


def _run(coro):
    import asyncio
    return asyncio.run(coro)


def test_orderbook_parse_and_imbalance():
    import httpx

    body = load("lbank_orderbook.json")
    client = make_client({
        ("GET", "/cfd/openApi/v1/pub/marketOrder"): httpx.Response(200, json=body),
    })
    snap = _run(client.fetch_orderbook("BTCUSDT", 2, 1794753630000))
    assert snap.best_bid == 64799.5
    assert snap.best_ask == 64800.5
    # bids 0.75+0.1=0.85 vs asks 0.25+1.5=1.75 -> imbalance
    imb = snap.imbalance(2)
    assert imb is not None and abs(imb - (0.85 - 1.75) / 2.6) < 1e-9


def test_instrument_parse():
    import httpx

    body = load("lbank_instrument.json")
    client = make_client({
        ("GET", "/cfd/openApi/v1/pub/instrument"): httpx.Response(200, json=body),
    })
    symbols = _run(client.fetch_symbols())
    assert symbols[0].symbol == "BTCUSDT"
    assert symbols[0].max_leverage == 200
    assert symbols[1].symbol == "1000PEPEUSDT"


def test_jitter_backoff_bounds():
    import random
    rng = random.Random(42)
    for attempt in range(6):
        d = jitter_backoff(attempt, 2.0, 300.0, 0.25, rng)
        expected = 2.0 * (2 ** attempt)
        assert expected * 0.75 <= d <= expected * 1.25
        assert d <= 300.0 * 1.25 or attempt >= 7
