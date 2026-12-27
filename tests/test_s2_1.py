"""S2.1 external OI service tests — fully offline (mock transports/fakes).

Covers: independent external loop + core-mode degradation, divergence
multiplier normalization + like-for-like price types + staleness/gap
exclusion, Binance OI-history endTime pagination, bulk endpoints,
mapping/category edge cases, latest-run coverage, report read-only.
No live exchange requests anywhere.
"""
from __future__ import annotations

import asyncio
import sqlite3
import time
from typing import Optional

import pytest

from config.settings import Settings
from data.categories import classify
from data.collector import Collector
from data.external.binance import BinanceSource
from data.external.bybit import BybitSource
from data.external.divergence import DivergenceTracker
from data.external.mapping import MAPPED, SymbolMapper, normalize_symbol
from data.models import (ExtFundingPoint, ExtOIPoint, ExtPriceQuote,
                         MappingRecord, MarketSnapshot, SymbolInfo)
from data.storage import Storage
from tests.conftest import load
from tests.test_collector import build_collector


def run(coro):
    return asyncio.run(coro)


def now_ms() -> int:
    return int(time.time() * 1000)


def sym(name: str) -> SymbolInfo:
    return SymbolInfo(
        symbol=name, base=name.replace("USDT", ""), price_tick=0.01,
        volume_tick=0.001, min_order_volume=0.001, max_order_volume=100.0,
        min_order_cost=1.0, max_leverage=200.0, price_limit_upper=0.05,
        price_limit_lower=0.05)


def snap(symbol: str, last: float, marked: Optional[float] = None,
         ts_ms: Optional[int] = None, turnover: float = 1000.0) -> MarketSnapshot:
    return MarketSnapshot(
        symbol=symbol, ts_ms=ts_ms if ts_ms is not None else now_ms(),
        last_price=last, marked_price=marked if marked is not None else last,
        underlying_price=last, funding_rate=0.0001, next_fee_time_ms=None,
        fee_interval_s=14400, volume_24h=1.0, turnover_24h=turnover,
        open_24h=last, high_24h=last, low_24h=last, last_time_s=None,
        instrument_status="2", recv_ts_ms=ts_ms, ts_quality="recv")


class FakeSource:
    """In-memory external source: counts calls, can fail on demand."""

    def __init__(self, name: str, universe: dict[str, ExtPriceQuote],
                 oi_ts_ms: Optional[int] = None, fail: bool = False) -> None:
        self.name = name
        self.universe = universe
        self.oi_ts_ms = oi_ts_ms
        self.fail = fail
        self.universe_calls = 0
        self.poll_calls = 0

    async def fetch_price_universe(self):
        self.universe_calls += 1
        if self.fail:
            raise RuntimeError("geo-blocked (fake)")
        return dict(self.universe)

    async def fetch_latest_oi_funding_prices(self, ext_symbols):
        self.poll_calls += 1
        if self.fail:
            raise RuntimeError("geo-blocked (fake)")
        ts = self.oi_ts_ms if self.oi_ts_ms is not None else now_ms()
        oi = {s: ExtOIPoint(exchange=self.name, symbol_ext=s,
                            symbol_lbank=None, ts_ms=ts, oi=100.0,
                            oi_value=None, interval="snapshot",
                            recv_ts_ms=now_ms())
              for s in ext_symbols}
        funding = {s: ExtFundingPoint(exchange=self.name, symbol_ext=s,
                                      symbol_lbank=None, ts_ms=ts,
                                      rate=0.0001, recv_ts_ms=now_ms())
                   for s in ext_symbols}
        prices = {s: self.universe[s] for s in ext_symbols
                  if s in self.universe}
        return oi, funding, prices

    async def aclose(self) -> None:
        return None


def bare_collector(tmp_path, settings: Optional[Settings] = None,
                   sources: Optional[dict] = None,
                   db_name: str = "s21.db") -> Collector:
    s = settings or Settings(min_request_interval_s=0.0, external_enable=True)
    storage = Storage(tmp_path / db_name)
    collector = Collector(s, storage, lbank=object())  # type: ignore[arg-type]
    if sources:
        collector.ext_sources = sources
    return collector


# ------------------------------------------------------------ mapping ----

def test_normalize_power_of_ten_prefixes_and_digit_bases():
    assert normalize_symbol("1000000MOGUSDT") == ("MOG", 1_000_000.0)
    assert normalize_symbol("10000SATSUSDT") == ("SATS", 10_000.0)
    assert normalize_symbol("1000PEPEUSDT") == ("PEPE", 1000.0)
    assert normalize_symbol("1MSHIBUSDT") == ("SHIB", 1_000_000.0)
    assert normalize_symbol("1INCHUSDT") == ("1INCH", 1.0)  # real base
    assert normalize_symbol("BTCUSDT") == ("BTC", 1.0)


def test_category_gas_is_crypto_and_overrides_win():
    assert classify("GASUSDT") == "crypto"       # Neo Gas token
    assert classify("NATGASUSDT") == "commodity"
    assert classify("AAPLUSDT") == "stock"
    assert classify("GASUSDT", "GAS=commodity") == "commodity"
    assert classify("AAPLUSDT", "AAPL=crypto") == "crypto"
    assert classify("1000PEPEUSDT", "PEPE=stock") == "stock"


def test_mapping_exact_symbol_wins_over_other_multiplier_candidate():
    mapper = SymbolMapper(Settings())
    records = mapper.map_all(
        [sym("1000PEPEUSDT")], {"1000PEPEUSDT": 0.0112},
        {"bybit": {"1000PEPEUSDT": 0.0112, "1MPEPEUSDT": 11.2}})
    assert records[0].status == MAPPED
    assert records[0].ext_symbol == "1000PEPEUSDT"
    assert records[0].lbank_multiplier == 1000.0


def test_mapping_mark_quote_compared_to_lbank_marked_price():
    mapper = SymbolMapper(Settings())
    quote = ExtPriceQuote(exchange="binance", symbol_ext="BTCUSDT",
                          price=100.0, price_type="mark", ts_ms=now_ms())
    # LBank last is 10% away from the mark; marked price matches exactly.
    records = mapper.map_all([sym("BTCUSDT")], {"BTCUSDT": 110.0},
                             {"binance": {"BTCUSDT": quote}},
                             lbank_mark_prices={"BTCUSDT": 100.0})
    assert records[0].status == MAPPED
    assert records[0].ext_price_type == "mark"


# --------------------------------------------------------- divergence ----

class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


def test_divergence_gap_does_not_count_as_sustained():
    clock = FakeClock()
    tracker = DivergenceTracker(0.01, 60.0, clock=clock, max_gap_s=90.0)
    assert tracker.observe("XUSDT", "bybit", 102.0, 100.0) is None
    clock.advance(3600)  # an hour later: fresh window, not sustained
    assert tracker.observe("XUSDT", "bybit", 102.0, 100.0) is None
    clock.advance(61)
    assert tracker.observe("XUSDT", "bybit", 102.0, 100.0) is not None


def _divergence_collector(tmp_path, record: MappingRecord,
                          snapshot: MarketSnapshot) -> Collector:
    s = Settings(min_request_interval_s=0.0, external_enable=True,
                 divergence_threshold=0.01, divergence_sustain_s=0.0,
                 external_staleness_s=90.0)
    collector = bare_collector(tmp_path, settings=s)
    collector.mapping = {f"{record.exchange}|{record.lbank_symbol}": record}
    collector._latest_market = {snapshot.symbol: snapshot}
    return collector


def test_divergence_multiplier_normalization_equal_prices_no_event(tmp_path):
    # Both sides 1000PEPE at the same contract price: old code reported
    # 99.9% divergence; correct form ext/mult_ext*mult_lbank is equal.
    record = MappingRecord(lbank_symbol="1000PEPEUSDT", exchange="bybit",
                           status="mapped", ext_symbol="1000PEPEUSDT",
                           base="PEPE", multiplier=1000.0,
                           lbank_multiplier=1000.0, ext_price_type="last")
    collector = _divergence_collector(
        tmp_path, record, snap("1000PEPEUSDT", 0.0112))
    quote = ExtPriceQuote("bybit", "1000PEPEUSDT", 0.0112, "last", now_ms())
    collector._divergence_check("bybit", {"1000PEPEUSDT": quote})
    assert collector.storage.row_counts()["divergence_events"] == 0
    # a real 2% move still flags
    quote2 = ExtPriceQuote("bybit", "1000PEPEUSDT", 0.0112 * 1.02,
                           "last", now_ms())
    collector._divergence_check("bybit", {"1000PEPEUSDT": quote2})
    assert collector.storage.row_counts()["divergence_events"] == 1
    collector.storage.close()


def test_divergence_bare_vs_prefixed_and_mark_vs_last(tmp_path):
    record = MappingRecord(lbank_symbol="PEPEUSDT", exchange="binance",
                           status="mapped", ext_symbol="1000PEPEUSDT",
                           base="PEPE", multiplier=1000.0,
                           lbank_multiplier=1.0, ext_price_type="mark")
    # LBank last=1.232e-5 (10% above mark), marked=1.12e-5 matches the
    # external mark 0.0112/1000. Like-for-like: no divergence.
    collector = _divergence_collector(
        tmp_path, record,
        snap("PEPEUSDT", last=0.00001232, marked=0.0000112))
    quote = ExtPriceQuote("binance", "1000PEPEUSDT", 0.0112, "mark", now_ms())
    collector._divergence_check("binance", {"1000PEPEUSDT": quote})
    assert collector.storage.row_counts()["divergence_events"] == 0
    collector.storage.close()


def test_divergence_stale_quote_and_stale_lbank_excluded(tmp_path):
    record = MappingRecord(lbank_symbol="BTCUSDT", exchange="bybit",
                           status="mapped", ext_symbol="BTCUSDT", base="BTC",
                           ext_price_type="last")
    collector = _divergence_collector(tmp_path, record, snap("BTCUSDT", 100.0))
    stale = ExtPriceQuote("bybit", "BTCUSDT", 50.0, "last",
                          now_ms() - 3_600_000)
    collector._divergence_check("bybit", {"BTCUSDT": stale})
    assert collector.storage.row_counts()["divergence_events"] == 0
    # fresh quote but the LBank snapshot itself is stale
    collector._latest_market["BTCUSDT"] = snap(
        "BTCUSDT", 100.0, ts_ms=now_ms() - 3_600_000)
    fresh = ExtPriceQuote("bybit", "BTCUSDT", 50.0, "last", now_ms())
    collector._divergence_check("bybit", {"BTCUSDT": fresh})
    assert collector.storage.row_counts()["divergence_events"] == 0
    collector.storage.close()


# ------------------------------------------------------------ adapters ----

def test_bybit_bulk_tickers_one_request_for_many_symbols():
    import httpx

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(dict(request.url.params))
        body = load("bybit_tickers.json")
        body["time"] = now_ms()
        return httpx.Response(200, json=body)

    src = BybitSource(Settings(bybit_rate_limit_s=0.0),
                      transport=httpx.MockTransport(handler))
    oi, funding, prices = run(src.fetch_latest_oi_funding_prices(
        ["BTCUSDT", "1000PEPEUSDT", "ETHUSDT"]))
    assert len(calls) == 1
    assert "symbol" not in calls[0]  # bulk, not per-symbol
    assert set(oi) == {"BTCUSDT", "1000PEPEUSDT"}
    assert prices["BTCUSDT"].price_type == "last"
    assert prices["BTCUSDT"].recv_ts_ms is not None
    universe = run(src.fetch_price_universe())
    assert set(universe) == {"BTCUSDT", "1000PEPEUSDT"}


def test_binance_bulk_premium_index_one_request():
    import httpx

    premium_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal premium_calls
        if request.url.path == "/fapi/v1/premiumIndex":
            premium_calls += 1
            assert "symbol" not in dict(request.url.params)
            return httpx.Response(200, json=[
                {"symbol": s, "markPrice": "100.0",
                 "lastFundingRate": "0.0001", "time": now_ms()}
                for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")])
        symbol = dict(request.url.params)["symbol"]
        return httpx.Response(200, json={
            "symbol": symbol, "openInterest": "123.0", "time": now_ms()})

    src = BinanceSource(Settings(binance_rate_limit_s=0.0),
                        transport=httpx.MockTransport(handler))
    oi, funding, prices = run(src.fetch_latest_oi_funding_prices(
        ["BTCUSDT", "ETHUSDT", "SOLUSDT"]))
    assert premium_calls == 1  # funding+mark for all symbols, one request
    assert set(oi) == {"BTCUSDT", "ETHUSDT", "SOLUSDT"}
    assert all(q.price_type == "mark" for q in prices.values())
    assert set(funding) == {"BTCUSDT", "ETHUSDT", "SOLUSDT"}


def test_binance_oi_history_pagination_uses_end_time_no_duplicates():
    import httpx

    requests: list[dict] = []
    base_ts = 1_800_000_000_000

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        requests.append(params)
        limit = int(params["limit"])
        end = int(params["endTime"]) if "endTime" in params else base_ts
        rows = [{"symbol": "BTCUSDT", "sumOpenInterest": "1.0",
                 "sumOpenInterestValue": "2.0",
                 "timestamp": end - i * 300_000} for i in range(limit)]
        return httpx.Response(200, json=rows)

    src = BinanceSource(Settings(binance_rate_limit_s=0.0),
                        transport=httpx.MockTransport(handler))
    points = run(src.fetch_oi_history("BTCUSDT", "5m", limit=600))
    assert len(requests) == 2
    assert "endTime" not in requests[0]
    oldest_first_page = base_ts - 499 * 300_000
    assert int(requests[1]["endTime"]) == oldest_first_page - 1
    assert len(points) == 600
    assert len({p.ts_ms for p in points}) == 600  # no duplicates
    assert [p.ts_ms for p in points] == sorted(p.ts_ms for p in points)


def test_binance_oi_history_short_page_stops():
    import httpx

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200, json=load("binance_open_interest_hist.json"))

    src = BinanceSource(Settings(binance_rate_limit_s=0.0),
                        transport=httpx.MockTransport(handler))
    points = run(src.fetch_oi_history("BTCUSDT", "5m", limit=500))
    assert calls == 1  # short page: window exhausted, no repeat requests
    assert len(points) == 2


# ------------------------------------------------------- collector svc ----

def _mapped_collector(tmp_path, source: FakeSource,
                      settings: Optional[Settings] = None,
                      db_name: str = "s21.db") -> Collector:
    collector = bare_collector(tmp_path, settings=settings,
                               sources={source.name: source},
                               db_name=db_name)
    collector.symbols = [sym("BTCUSDT")]
    collector._latest_market = {"BTCUSDT": snap("BTCUSDT", 100.0)}
    collector.mapping = {"bybit|BTCUSDT": MappingRecord(
        lbank_symbol="BTCUSDT", exchange="bybit", status="mapped",
        ext_symbol="BTCUSDT", base="BTC", ext_price_type="last")}
    return collector


def test_poll_external_fresh_upgrades_stale_degrades(tmp_path):
    universe = {"BTCUSDT": ExtPriceQuote("bybit", "BTCUSDT", 100.0,
                                         "last", now_ms())}
    fresh_src = FakeSource("bybit", universe)
    collector = _mapped_collector(tmp_path, fresh_src)
    assert run(collector.poll_external()) is True
    assert collector.mode == "core+external_OI"
    row = collector.storage.conn.execute(
        "SELECT quality, recv_ts, label FROM ext_oi").fetchone()
    assert row[0] == "fresh" and row[1] is not None
    assert row[2] == "external reference — NOT LBank data"
    collector.storage.close()

    stale_src = FakeSource("bybit", universe,
                           oi_ts_ms=now_ms() - 3_600_000)
    collector2 = _mapped_collector(tmp_path, stale_src, db_name="s21b.db")
    assert run(collector2.poll_external()) is False
    assert collector2.mode == "core"  # stale-only never upgrades mode
    row2 = collector2.storage.conn.execute(
        "SELECT quality FROM ext_oi").fetchone()
    assert row2[0] == "stale"  # kept for audit, flagged
    health = collector2.storage.conn.execute(
        "SELECT status FROM collector_health WHERE source='bybit'"
    ).fetchall()
    assert health[-1][0] == "stale"
    collector2.storage.close()


def test_poll_external_per_source_isolation(tmp_path):
    universe = {"BTCUSDT": ExtPriceQuote("bybit", "BTCUSDT", 100.0,
                                         "last", now_ms())}
    good = FakeSource("bybit", universe)
    bad = FakeSource("binance", {}, fail=True)
    collector = _mapped_collector(tmp_path, good)
    collector.ext_sources["binance"] = bad
    collector.mapping["binance|BTCUSDT"] = MappingRecord(
        lbank_symbol="BTCUSDT", exchange="binance", status="mapped",
        ext_symbol="BTCUSDT", base="BTC", ext_price_type="mark")
    assert run(collector.poll_external()) is True  # binance failure isolated
    assert collector.mode == "core+external_OI"
    collector.storage.close()


def test_external_cap_highest_turnover_first(tmp_path):
    s = Settings(min_request_interval_s=0.0, external_enable=True,
                 external_max_symbols=2)
    collector = bare_collector(tmp_path, settings=s)
    for name, turnover in (("AUSDT", 10.0), ("BUSDT", 999.0),
                           ("CUSDT", 500.0)):
        collector._latest_market[name] = snap(name, 1.0, turnover=turnover)
        collector.mapping[f"bybit|{name}"] = MappingRecord(
            lbank_symbol=name, exchange="bybit", status="mapped",
            ext_symbol=name, base=name[:-4])
    capped = collector._capped_records("bybit")
    assert [r.lbank_symbol for r in capped] == ["BUSDT", "CUSDT"]
    collector.storage.close()


def test_external_loop_polls_and_builds_mapping_once(tmp_path):
    universe = {"BTCUSDT": ExtPriceQuote("bybit", "BTCUSDT", 100.0,
                                         "last", now_ms())}
    source = FakeSource("bybit", universe)
    s = Settings(min_request_interval_s=0.0, external_enable=True,
                 external_poll_interval_s=0.05,
                 external_mapping_refresh_s=3600.0)
    collector = bare_collector(tmp_path, settings=s,
                               sources={"bybit": source})
    collector.symbols = [sym("BTCUSDT")]
    collector._latest_market = {"BTCUSDT": snap("BTCUSDT", 100.0)}

    async def scenario():
        task = asyncio.create_task(collector._external_loop())
        await asyncio.sleep(0.24)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run(scenario())
    assert source.universe_calls == 1       # mapping built once, then fresh
    assert source.poll_calls >= 3           # independent poll cadence
    assert collector.mode == "core+external_OI"
    assert collector.storage.row_counts()["ext_oi"] >= 3
    collector.storage.close()


def test_external_loop_failure_degrades_and_keeps_running(tmp_path):
    source = FakeSource("bybit", {}, fail=True)
    s = Settings(min_request_interval_s=0.0, external_enable=True,
                 external_poll_interval_s=0.05)
    collector = bare_collector(tmp_path, settings=s,
                               sources={"bybit": source})
    collector.symbols = [sym("BTCUSDT")]
    collector._latest_market = {"BTCUSDT": snap("BTCUSDT", 100.0)}

    async def scenario():
        task = asyncio.create_task(collector._external_loop())
        await asyncio.sleep(0.18)
        assert not task.done()  # failure never kills the service loop
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run(scenario())
    assert collector.mode == "core"
    health = collector.storage.conn.execute(
        "SELECT status FROM collector_health WHERE source='bybit'"
    ).fetchall()
    assert health and all(h[0] == "degraded" for h in health)
    collector.storage.close()


def test_run_once_builds_mapping_and_polls_external(tmp_path):
    s = Settings(min_request_interval_s=0.0, external_enable=True)
    collector = build_collector(tmp_path, settings=s)
    universe = {"SPACE1USDT": ExtPriceQuote(
        "bybit", "SPACE1USDT", 0.002910, "last", now_ms())}
    source = FakeSource("bybit", universe)
    collector.ext_sources = {"bybit": source}
    run(collector.refresh_symbols())
    collector.symbols.append(sym("SPACE1USDT"))
    stats = run(collector.run_once())
    assert stats["market"] == 3
    assert source.universe_calls == 1 and source.poll_calls == 1
    assert "bybit|SPACE1USDT" in collector.mapping
    assert collector.mode == "core+external_OI"
    assert collector.storage.row_counts()["ext_oi"] == 1
    collector.storage.close()


def test_run_forever_external_task_and_clean_cancellation(tmp_path):
    s = Settings(min_request_interval_s=0.0, market_interval_s=0.05,
                 external_enable=True, external_poll_interval_s=0.05)
    collector = build_collector(tmp_path, settings=s)
    universe = {"SPACE1USDT": ExtPriceQuote(
        "bybit", "SPACE1USDT", 0.002910, "last", now_ms())}
    source = FakeSource("bybit", universe)
    collector.ext_sources = {"bybit": source}
    orig_refresh = collector.refresh_symbols

    async def refresh_with_space1():
        await orig_refresh()
        collector.symbols.append(sym("SPACE1USDT"))

    collector.refresh_symbols = refresh_with_space1  # type: ignore[method-assign]

    async def scenario():
        task = asyncio.create_task(collector.run_forever())
        await asyncio.sleep(0.35)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        pending = [t for t in asyncio.all_tasks()
                   if t is not asyncio.current_task() and not t.done()]
        assert pending == []

    run(scenario())
    assert source.poll_calls >= 1
    assert collector.storage.row_counts()["lbank_market"] >= 3
    collector.storage.close()


def test_run_forever_external_disabled_is_core(tmp_path):
    s = Settings(min_request_interval_s=0.0, market_interval_s=0.05,
                 external_enable=False)
    collector = build_collector(tmp_path, settings=s)

    async def scenario():
        task = asyncio.create_task(collector.run_forever())
        await asyncio.sleep(0.16)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run(scenario())
    assert collector.mode == "core"
    assert collector._external_task is None
    collector.storage.close()


# ---------------------------------------------------- storage / report ----

def test_mapping_coverage_latest_run_only(tmp_path):
    storage = Storage(tmp_path / "cov.db")
    storage.save_mapping([
        MappingRecord(lbank_symbol="BTCUSDT", exchange="bybit",
                      status="unmapped", reason="no_external_candidate"),
        MappingRecord(lbank_symbol="ETHUSDT", exchange="bybit",
                      status="unmapped", reason="no_external_candidate"),
    ], ts=1000)
    assert storage.mapping_coverage()["bybit"] == 0.0
    storage.save_mapping([
        MappingRecord(lbank_symbol="BTCUSDT", exchange="bybit",
                      status="mapped", ext_symbol="BTCUSDT"),
        MappingRecord(lbank_symbol="ETHUSDT", exchange="bybit",
                      status="mapped", ext_symbol="ETHUSDT"),
    ], ts=2000)
    assert storage.mapping_coverage()["bybit"] == 1.0  # not diluted to 0.5
    assert storage.unmapped_symbols() == []
    storage.close()


def test_external_metadata_migration_legacy_rows_kept(tmp_path):
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE ext_oi (ts INTEGER, exchange TEXT, "
                 "symbol_ext TEXT, symbol_lbank TEXT, oi REAL, "
                 "oi_value REAL, interval TEXT, label TEXT)")
    conn.execute("INSERT INTO ext_oi VALUES (1,'bybit','BTCUSDT',"
                 "'BTCUSDT',10,NULL,'snapshot','external reference — NOT LBank data')")
    conn.commit()
    conn.close()
    storage = Storage(db)
    row = storage.conn.execute(
        "SELECT quality, recv_ts FROM ext_oi").fetchone()
    assert row == ("legacy_unknown", None)
    storage.save_ext_oi([ExtOIPoint(
        exchange="bybit", symbol_ext="BTCUSDT", symbol_lbank="BTCUSDT",
        ts_ms=2, oi=11.0, oi_value=None, interval="snapshot",
        recv_ts_ms=3, quality="fresh")])
    assert storage.row_counts()["ext_oi"] == 2
    storage.close()


def test_report_is_truly_read_only(tmp_path):
    from report import report

    db = tmp_path / "rep.db"
    storage = Storage(db)
    storage.save_market([snap("BTCUSDT", 100.0, ts_ms=1_000_000),
                         snap("BTCUSDT", 101.0, ts_ms=1_010_000)])
    storage.save_mapping([
        MappingRecord(lbank_symbol="BTCUSDT", exchange="bybit",
                      status="mapped", ext_symbol="BTCUSDT")], ts=1000)
    storage.save_ext_oi([ExtOIPoint(
        exchange="bybit", symbol_ext="BTCUSDT", symbol_lbank="BTCUSDT",
        ts_ms=1_000_000, oi=10.0, oi_value=None, interval="snapshot",
        recv_ts_ms=1_000_100, quality="fresh")])
    storage.close()
    before = db.read_bytes()
    text = report(db, settings=Settings())
    assert "Mapping coverage (latest run per exchange)" in text
    assert "bybit: 100.0%" in text
    assert "quality=fresh" in text
    assert db.read_bytes() == before  # no migrations, no writes

    ro = Storage(db, read_only=True)
    with pytest.raises(RuntimeError, match="read-only"):
        ro.save_quality("x", "y", 1)
    ro.close()


def test_report_read_only_on_legacy_minimal_db(tmp_path):
    from report import report

    db = tmp_path / "minimal.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE lbank_market (ts INTEGER, symbol TEXT, "
                 "last_price REAL)")
    conn.execute("INSERT INTO lbank_market VALUES (1000,'BTCUSDT',100.0)")
    conn.commit()
    conn.close()
    before = db.read_bytes()
    text = report(db, settings=Settings())  # must not migrate or crash
    assert "DATA-QUALITY" in text
    assert db.read_bytes() == before
    cols = [r[1] for r in sqlite3.connect(db).execute(
        "PRAGMA table_info(lbank_market)")]
    assert cols == ["ts", "symbol", "last_price"]  # schema untouched


def test_settings_external_validation():
    with pytest.raises(ValueError, match="EXTERNAL_POLL_INTERVAL_S"):
        Settings(external_poll_interval_s=0)
    with pytest.raises(ValueError, match="EXTERNAL_MAX_SYMBOLS"):
        Settings(external_max_symbols=-1)
    with pytest.raises(ValueError, match="CATEGORY_OVERRIDES"):
        Settings(category_overrides="GAS=banana")
    ok = Settings(category_overrides="GAS=crypto,FOO=stock")
    assert ok.external_max_symbols == 100


def test_binance_one_bad_symbol_does_not_kill_oi():
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/fapi/v1/premiumIndex":
            return httpx.Response(200, json=[
                {"symbol": s, "markPrice": "100.0",
                 "lastFundingRate": "0.0001", "time": now_ms()}
                for s in ("BTCUSDT", "DEADUSDT")])
        symbol = dict(request.url.params)["symbol"]
        if symbol == "DEADUSDT":
            return httpx.Response(400, json={"code": -1121,
                                             "msg": "Invalid symbol."})
        return httpx.Response(200, json={
            "symbol": symbol, "openInterest": "1.0", "time": now_ms()})

    src = BinanceSource(Settings(binance_rate_limit_s=0.0),
                        transport=httpx.MockTransport(handler))
    oi, _funding, _prices = run(
        src.fetch_latest_oi_funding_prices(["BTCUSDT", "DEADUSDT"]))
    assert set(oi) == {"BTCUSDT"}


def test_mapping_refresh_failure_keeps_previous_mapping(tmp_path):
    universe = {"BTCUSDT": ExtPriceQuote("bybit", "BTCUSDT", 100.0,
                                         "last", now_ms())}
    source = FakeSource("bybit", universe)
    collector = _mapped_collector(tmp_path, source)
    source.fail = True  # universe fetch now fails; poll would too
    assert run(collector.refresh_external_mapping(force=True)) is True
    assert "bybit|BTCUSDT" in collector.mapping  # previous mapping kept
    collector.storage.close()
