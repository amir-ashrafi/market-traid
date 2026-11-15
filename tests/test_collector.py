"""Collector wiring tests — fully offline (mock transports, no network).

Covers: sequential cycle, graceful external degradation to core mode,
mode recording, divergence events stored with the external label.
"""
from __future__ import annotations

import asyncio
import time
from typing import Optional

from config.settings import LBANK_REST_BASE, Settings
from data.collector import Collector
from data.external.bybit import BybitSource
from data.lbank_client import LBankClient
from data.storage import Storage
from tests.conftest import load

TS = 1794753630000


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


class FakeBybit(BybitSource):
    """Offline stand-in: canned responses, zero pacing."""

    def __init__(self, settings: Settings, fail: bool = False) -> None:
        import httpx

        self.fail = fail

        def handler(request: httpx.Request) -> httpx.Response:
            if self.fail:
                return httpx.Response(403, json={"retCode": -1})
            if request.url.path == "/v5/market/tickers":
                return httpx.Response(200, json=load("bybit_tickers.json"))
            return httpx.Response(200, json=load("bybit_open_interest.json"))

        super().__init__(settings, transport=httpx.MockTransport(handler))
        self.rate_limit_s = 0.0


def build_collector(tmp_path, bybit: Optional[FakeBybit] = None,
                    settings: Optional[Settings] = None) -> Collector:
    import httpx

    s = settings or Settings(min_request_interval_s=0.0)
    instrument = load("lbank_instrument.json")
    market = load("lbank_market_data.json")

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/instrument"):
            return httpx.Response(200, json=instrument)
        if path.endswith("/marketData"):
            return httpx.Response(200, json=market)
        if path.endswith("/marketOrder"):
            return httpx.Response(200, json=load("lbank_orderbook.json"))
        raise AssertionError(f"unexpected path {path}")

    lbank = LBankClient(s, transport=httpx.MockTransport(handler),
                        base_url=LBANK_REST_BASE)
    storage = Storage(tmp_path / "collector.db")
    return Collector(s, storage, lbank, bybit=bybit)


def test_run_once_persists_lbank_data(tmp_path):
    collector = build_collector(tmp_path)
    asyncio.run(collector.refresh_symbols())
    asyncio.run(collector.poll_market())
    asyncio.run(collector.poll_one_book())
    counts = collector.storage.row_counts()
    assert counts["lbank_symbols"] == 2
    assert counts["lbank_market"] == 3
    # one round-robin book request per poll_one_book call
    assert counts["lbank_orderbook"] == 1
    collector.storage.close()


def test_round_robin_cycles_top_n(tmp_path):
    collector = build_collector(tmp_path)
    asyncio.run(collector.refresh_symbols())
    asyncio.run(collector.poll_market())
    seen = []
    for _ in range(4):
        asyncio.run(collector.poll_one_book())
    rows = collector.storage.conn.execute(
        "SELECT symbol FROM lbank_orderbook ORDER BY ts, rowid").fetchall()
    seen = [r[0] for r in rows]
    # top-N by turnover from fixture: SPACE1USDT(496k) < CGPTUSDT(556k)
    # < BIANRENSHENGUSDT(3.4M) -> descending: BIAN, CGPT, SPACE, then wrap BIAN
    assert seen[0] == "BIANRENSHENGUSDT"
    assert seen[1] == "CGPTUSDT"
    assert seen[2] == "SPACE1USDT"
    assert seen[3] == "BIANRENSHENGUSDT"  # wrapped -> list refreshed
    collector.storage.close()


def test_decoupled_loops_market_independent_of_books(tmp_path):
    """Market loop must not wait for book requests: with a book loop burning
    the request budget, market rows still appear every ~market_interval_s."""
    import time as _time

    s = Settings(min_request_interval_s=0.05, market_interval_s=0.15)
    collector = build_collector(tmp_path, settings=s)
    asyncio.run(collector.refresh_symbols())

    async def scenario():
        tasks = [asyncio.create_task(collector._market_loop()),
                 asyncio.create_task(collector._book_loop())]
        await asyncio.sleep(0.8)
        for t in tasks:
            t.cancel()

    asyncio.run(scenario())
    market_batches = collector.storage.conn.execute(
        "SELECT COUNT(DISTINCT ts) FROM lbank_market").fetchone()[0]
    book_rows = collector.storage.row_counts()["lbank_orderbook"]
    # >= 3 distinct market batches in 0.8s at 0.15s interval
    assert market_batches >= 3, market_batches
    assert book_rows >= 1
    collector.storage.close()


def test_global_limiter_sequential(tmp_path):
    """All requests (market + books) go through one limiter: request STARTS
    must be >= min_request_interval_s apart, and never concurrent."""
    import httpx

    starts: list[float] = []

    def timing_handler(request: httpx.Request) -> httpx.Response:
        starts.append(time.time())
        if request.url.path.endswith("/marketData"):
            return httpx.Response(200, json=load("lbank_market_data.json"))
        if request.url.path.endswith("/instrument"):
            return httpx.Response(200, json=load("lbank_instrument.json"))
        return httpx.Response(200, json=load("lbank_orderbook.json"))

    s = Settings(min_request_interval_s=0.05, market_interval_s=0.12)
    lbank = LBankClient(s, transport=httpx.MockTransport(timing_handler),
                        base_url=LBANK_REST_BASE)
    storage = Storage(tmp_path / "pacer.db")
    collector = Collector(s, storage, lbank)

    async def scenario():
        await collector.refresh_symbols()
        tasks = [asyncio.create_task(collector._market_loop()),
                 asyncio.create_task(collector._book_loop())]
        await asyncio.sleep(0.5)
        for t in tasks:
            t.cancel()

    asyncio.run(scenario())
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert gaps and min(gaps) >= s.min_request_interval_s * 0.9
    collector.storage.close()


def test_mapping_built_and_coverage_recorded(tmp_path):
    collector = build_collector(tmp_path)
    asyncio.run(collector.refresh_symbols())
    asyncio.run(collector.poll_market())
    prices = dict(collector.storage.conn.execute(
        "SELECT symbol, last_price FROM lbank_market "
        "WHERE ts=(SELECT MAX(ts) FROM lbank_market)").fetchall())
    records = collector.build_mapping(prices, {"bybit": {}})
    assert records
    coverage = collector.storage.mapping_coverage()
    assert "bybit" in coverage
    collector.storage.close()


def test_external_failure_degrades_to_core(tmp_path):
    s = Settings(min_request_interval_s=0.0, external_enable=True)
    collector = build_collector(tmp_path, FakeBybit(s, fail=True), settings=s)
    asyncio.run(collector.refresh_symbols())
    asyncio.run(collector.poll_market())
    prices = dict(collector.storage.conn.execute(
        "SELECT symbol, last_price FROM lbank_market "
        "WHERE ts=(SELECT MAX(ts) FROM lbank_market)").fetchall())
    # BTCUSDT exists in instrument fixture (not in market fixture): inject price
    collector.build_mapping({**prices, "BTCUSDT": 64750.10},
                            {"bybit": {"BTCUSDT": 64750.10}})
    fresh = asyncio.run(collector.poll_external())
    assert fresh is False
    assert collector.mode == "core"
    health = collector.storage.conn.execute(
        "SELECT source, status FROM collector_health WHERE source='bybit'"
    ).fetchall()
    assert health and health[-1][1] == "degraded"
    collector.storage.close()


def test_external_success_upgrades_mode_and_labels_data(tmp_path):
    s = Settings(min_request_interval_s=0.0, external_enable=True)
    # BTCUSDT maps directly against bybit fixture price 64750.10
    collector = build_collector(tmp_path, FakeBybit(s, fail=False), settings=s)
    asyncio.run(collector.refresh_symbols())
    asyncio.run(collector.poll_market())
    prices = dict(collector.storage.conn.execute(
        "SELECT symbol, last_price FROM lbank_market "
        "WHERE ts=(SELECT MAX(ts) FROM lbank_market)").fetchall())
    collector.build_mapping({**prices, "BTCUSDT": 64750.10},
                            {"bybit": {"BTCUSDT": 64750.10}})
    fresh = asyncio.run(collector.poll_external())
    assert fresh is True
    assert collector.mode == "core+external_OI"
    oi_rows = collector.storage.conn.execute(
        "SELECT label, symbol_lbank FROM ext_oi WHERE exchange='bybit'").fetchall()
    assert oi_rows
    assert all(label == "external reference — NOT LBank data" for label, _ in oi_rows)
    collector.storage.close()
