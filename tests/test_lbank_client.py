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
    snap = parse_market(raw, ts_ms=1794775792000)
    assert snap.symbol == "SPACE1USDT"
    assert snap.last_price == 0.002910
    assert snap.funding_rate == 0.00005
    assert snap.fee_interval_s == 14400
    assert snap.volume_24h == 224179899.2


def test_parse_market_accepts_string_and_numeric_fields():
    """Real responses mix types (e.g. priceTick numeric, minOrderVolume
    string); the parser must accept both."""
    from data.lbank_client import parse_instrument

    raw = {
        "symbol": "TUSDT", "baseCurrency": "T",
        "priceTick": 0.01, "volumeTick": "0.5",
        "minOrderVolume": 1, "maxOrderVolume": "100",
        "minOrderCost": 5.0, "maxLeverage": "50",
        "priceLimitUpperValue": 0.05, "priceLimitLowerValue": "0.05",
    }
    info = parse_instrument(raw)
    assert info.price_tick == 0.01
    assert info.volume_tick == 0.5
    assert info.min_order_volume == 1.0
    assert info.max_order_volume == 100.0
    assert info.max_leverage == 50.0
    assert info.price_limit_lower == 0.05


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


def test_orderbook_parse_real_fixture():
    """Against the REAL owner-provided marketOrder response (Nov 15 2026):
    payload under "data", dict levels with STRING numbers, asks ascending,
    bids descending. The previous fixture was invented — root cause of the
    5823 NULL-best_bid rows."""
    import httpx

    body = load("lbank_orderbook.json")
    client = make_client({
        ("GET", "/cfd/openApi/v1/pub/marketOrder"): httpx.Response(200, json=body),
    })
    snap = _run(client.fetch_orderbook("BTCUSDT", 10, 1794753630000))
    assert len(snap.bids) == 10 and len(snap.asks) == 10
    assert snap.best_bid == 64719.8
    assert snap.best_ask == 64719.9
    assert snap.best_bid < snap.best_ask
    # string numbers ("64719.9") parsed to floats
    assert all(isinstance(lv.price, float) for lv in snap.bids + snap.asks)
    # real shape ordering: bids descending, asks ascending
    bid_prices = [lv.price for lv in snap.bids]
    ask_prices = [lv.price for lv in snap.asks]
    assert bid_prices == sorted(bid_prices, reverse=True)
    assert ask_prices == sorted(ask_prices)
    # imbalance computed over top-10
    bids_vol = sum(lv.volume for lv in snap.bids)
    asks_vol = sum(lv.volume for lv in snap.asks)
    imb = snap.imbalance(10)
    assert imb is not None
    assert abs(imb - (bids_vol - asks_vol) / (bids_vol + asks_vol)) < 1e-9


def test_orderbook_parse_empty_levels_to_empty_book():
    """Shape drift (e.g. empty lists) must parse to an EMPTY book — the
    collector then skips storing it and counts it (never NULL rows again)."""
    from data.lbank_client import parse_orderbook

    snap = parse_orderbook("X", {"data": {"asks": [], "bids": []},
                                 "error_code": 0, "success": True},
                           depth=10, ts_ms=1)
    assert snap.bids == () and snap.asks == ()


def test_instrument_parse():
    import httpx

    body = load("lbank_instrument.json")
    client = make_client({
        ("GET", "/cfd/openApi/v1/pub/instrument"): httpx.Response(200, json=body),
    })
    symbols = _run(client.fetch_symbols())
    assert symbols[0].symbol == "BTCUSDT"
    assert symbols[0].max_leverage == 200
    assert symbols[1].symbol == "ETHUSDT"
    assert symbols[2].symbol == "SNDKUSDT"
    # priceLimitUpper/LowerValue are FRACTIONS of the reference price
    # (BTCUSDT 0.05 = +/-5%, SNDKUSDT 0.2 = +/-20%) — NOT absolute prices
    assert symbols[0].price_limit_upper == 0.05
    assert symbols[2].price_limit_upper == 0.2
    assert symbols[2].price_limit_lower == 0.2


def test_jitter_backoff_bounds():
    import random
    rng = random.Random(42)
    for attempt in range(6):
        d = jitter_backoff(attempt, 2.0, 300.0, 0.25, rng)
        expected = 2.0 * (2 ** attempt)
        assert expected * 0.75 <= d <= expected * 1.25
        assert d <= 300.0 * 1.25 or attempt >= 7


def test_parse_instrument_persists_need_suspend():
    from data.lbank_client import parse_instrument

    raw = {"symbol": "DEADUSDT", "base": "DEAD", "priceTick": 0.01,
           "volumeTick": 1, "minOrderVolume": "1", "maxOrderVolume": "100",
           "minOrderCost": "1", "maxLeverage": 20,
           "priceLimitUpperValue": 0.1, "priceLimitLowerValue": 0.1,
           "needSuspend": 1}
    info = parse_instrument(raw)
    assert info.need_suspend == 1
    assert parse_instrument({**raw, "needSuspend": 0}).need_suspend == 0
