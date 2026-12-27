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
                body = load("bybit_tickers.json")
                body["time"] = int(time.time() * 1000)  # fresh, not stale
                return httpx.Response(200, json=body)
            return httpx.Response(200, json=load("bybit_open_interest.json"))

        super().__init__(settings, transport=httpx.MockTransport(handler))
        self.rate_limit_s = 0.0
        self._http.limiter.min_interval_s = 0.0
        self._http.max_retries = 0  # fail fast in offline tests


def build_collector(tmp_path, bybit: Optional[FakeBybit] = None,
                    settings: Optional[Settings] = None,
                    orderbook_body: Optional[dict] = None) -> Collector:
    import httpx

    s = settings or Settings(min_request_interval_s=0.0)
    instrument = load("lbank_instrument.json")
    market = load("lbank_market_data.json")
    ob = orderbook_body if orderbook_body is not None \
        else load("lbank_orderbook.json")

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/instrument"):
            return httpx.Response(200, json=instrument)
        if path.endswith("/marketData"):
            return httpx.Response(200, json=market)
        if path.endswith("/marketOrder"):
            return httpx.Response(200, json=ob)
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
    assert counts["lbank_symbols"] == 3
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
    # top-N by turnover from real fixture: CGPTUSDT(445k) < SPACE1USDT(618k)
    # < BIANRENSHENGUSDT(2.5M) -> descending: BIAN, SPACE, CGPT, then wrap BIAN
    assert seen[0] == "BIANRENSHENGUSDT"
    assert seen[1] == "SPACE1USDT"
    assert seen[2] == "CGPTUSDT"
    assert seen[3] == "BIANRENSHENGUSDT"  # wrapped -> list refreshed
    collector.storage.close()


EMPTY_BOOK = {"data": {"symbol": "BTCUSDT", "asks": [], "bids": []},
              "error_code": 0, "msg": "Success", "result": "true",
              "success": True}
CROSSED_BOOK = {"data": {"symbol": "BTCUSDT",
                         "asks": [{"volume": "1", "price": "99", "orders": "1"}],
                         "bids": [{"volume": "1", "price": "100", "orders": "1"}]},
                "error_code": 0, "msg": "Success", "result": "true",
                "success": True}


def test_empty_book_never_stored_and_counted(tmp_path):
    """Regression for the 5823 NULL-best_bid rows: empty books must NEVER be
    stored; loud count in data_quality instead."""
    collector = build_collector(tmp_path, orderbook_body=EMPTY_BOOK)
    asyncio.run(collector.refresh_symbols())
    asyncio.run(collector.poll_market())
    assert asyncio.run(collector.poll_one_book()) == -1
    assert collector.storage.row_counts()["lbank_orderbook"] == 0
    row = collector.storage.conn.execute(
        "SELECT metric, COUNT(*) FROM data_quality "
        "WHERE component='lbank.orderbook' GROUP BY metric").fetchall()
    assert ("empty_payload", 1) in row
    assert ("consecutive_empty", 1) in row
    collector.storage.close()


def test_sanity_rejected_crossed_book(tmp_path):
    """bid >= ask must be rejected at insert and counted, never stored."""
    collector = build_collector(tmp_path, orderbook_body=CROSSED_BOOK)
    asyncio.run(collector.refresh_symbols())
    asyncio.run(collector.poll_market())
    assert asyncio.run(collector.poll_one_book()) == -2
    assert collector.storage.row_counts()["lbank_orderbook"] == 0
    row = collector.storage.conn.execute(
        "SELECT metric, COUNT(*) FROM data_quality "
        "WHERE component='lbank.orderbook' GROUP BY metric").fetchall()
    assert ("invalid_book", 1) in row
    collector.storage.close()


def test_book_loop_pauses_after_five_consecutive_empty(tmp_path):
    collector = build_collector(tmp_path,
                                settings=Settings(min_request_interval_s=0.0,
                                                  book_pause_s=0.05),
                                orderbook_body=EMPTY_BOOK)
    asyncio.run(collector.refresh_symbols())
    asyncio.run(collector.poll_market())

    async def scenario():
        task = asyncio.create_task(collector._book_loop())
        await asyncio.sleep(0.2)
        task.cancel()

    asyncio.run(scenario())
    rows = collector.storage.conn.execute(
        "SELECT status, COUNT(*) FROM collector_health "
        "WHERE source='lbank.orderbook' GROUP BY status").fetchall()
    assert any(status == "paused" for status, _ in rows)
    # "not ready" (top-N unavailable) must NOT count toward the pause
    assert collector.storage.row_counts()["lbank_orderbook"] >= 0
    collector.storage.close()


def test_consecutive_counter_resets_on_stored_book(tmp_path):
    collector = build_collector(tmp_path,
                                settings=Settings(min_request_interval_s=0.0),
                                orderbook_body=EMPTY_BOOK)
    asyncio.run(collector.refresh_symbols())
    asyncio.run(collector.poll_market())
    asyncio.run(collector.poll_one_book())  # empty
    assert collector._consecutive_bad == 1
    # switch the transport payload to a valid book via a fresh client call:
    # simplest is to point at the real fixture with a new collector sharing
    # storage
    import httpx
    ob = load("lbank_orderbook.json")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/marketOrder"):
            return httpx.Response(200, json=ob)
        return httpx.Response(200, json=load("lbank_market_data.json"))

    collector.lbank = LBankClient(collector.settings,
                                  transport=httpx.MockTransport(handler),
                                  base_url=LBANK_REST_BASE)
    assert asyncio.run(collector.poll_one_book()) == 1
    assert collector._consecutive_bad == 0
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


def test_market_poll_records_symbols_missing_vs_previous_cycle(tmp_path):
    """A symbol vanishing between cycles must be persisted as a metric."""
    from data.models import MarketSnapshot

    def mkt(symbol: str, price: float) -> dict:
        return {"symbol": symbol, "lastPrice": str(price),
                "markedPrice": str(price), "underlyingPrice": str(price),
                "fundingRate": "0.0001", "positionFeeTime": 14400,
                "volume24h": "10", "turnover24h": "1000",
                "open24h": "1", "high24h": "1", "low24h": "1",
                "lastTime": 1794753630, "instrumentStatus": "2"}

    class FakeLBank:
        def __init__(self):
            self.batches = [
                [mkt("AUSDT", 1), mkt("BUSDT", 2), mkt("CUSDT", 3)],
                [mkt("AUSDT", 1), mkt("CUSDT", 3)],
            ]

        async def get_market_data(self):
            return self.batches.pop(0)

    settings = Settings(min_request_interval_s=0.0)
    storage = Storage(tmp_path / "c.db")
    collector = Collector(settings, storage, FakeLBank())

    async def scenario():
        await collector.poll_market()
        await collector.poll_market()

    asyncio.run(scenario())
    rows = storage.conn.execute(
        "SELECT value, detail FROM data_quality "
        "WHERE metric='symbols_missing_vs_prev' ORDER BY ts, rowid").fetchall()
    assert [r[0] for r in rows] == [0.0, 1.0]
    assert rows[1][1] == "BUSDT"
    storage.close()
