"""S2.2 tests: two-tier book scheduler, symbol history, book analytics.

Fully offline: fake clients / fixture DBs only, no network.
"""
from __future__ import annotations

import asyncio
import sqlite3
from collections import Counter

import pytest

from config.settings import Settings
from dashboard import queries
from data.book_analytics import analyze_orderbook, is_book_stale
from data.book_scheduler import BASELINE, HOT, TwoTierBookScheduler
from data.collector import Collector
from data.models import (MarketSnapshot, OrderBookLevel, OrderBookSnapshot,
                         SymbolInfo)
from data.storage import Storage


def sym(name: str, tick: float = 0.01, need_suspend: int = 0) -> SymbolInfo:
    return SymbolInfo(
        symbol=name, base=name.replace("USDT", ""), price_tick=tick,
        volume_tick=1.0, min_order_volume=1.0, max_order_volume=100.0,
        min_order_cost=1.0, max_leverage=20.0, price_limit_upper=0.1,
        price_limit_lower=0.1, need_suspend=need_suspend)


def market(symbol: str, turnover: float, volume: float = 100.0,
           price: float = 100.0, ts_ms: int = 1_000) -> MarketSnapshot:
    return MarketSnapshot(
        symbol=symbol, ts_ms=ts_ms, last_price=price, marked_price=price,
        underlying_price=price, funding_rate=0.0001, next_fee_time_ms=None,
        fee_interval_s=14400, volume_24h=volume, turnover_24h=turnover,
        open_24h=price, high_24h=price, low_24h=price,
        last_time_s=ts_ms // 1000, instrument_status="2",
        recv_ts_ms=ts_ms, ts_quality="recv")


def book(symbol: str = "BTCUSDT", ts_ms: int = 10_000,
         quality: str = "recv") -> OrderBookSnapshot:
    return OrderBookSnapshot(
        symbol=symbol, ts_ms=ts_ms, depth=2,
        bids=(OrderBookLevel(99.5, 2.0, 1), OrderBookLevel(99.0, 3.0, 1)),
        asks=(OrderBookLevel(100.5, 1.0, 1), OrderBookLevel(101.0, 4.0, 1)),
        recv_ts_ms=ts_ms if quality == "recv" else None,
        ts_quality=quality)


# ------------------------------------------------------------- scheduler ----

def test_scheduler_budget_shares_and_cadences():
    sched = TwoTierBookScheduler(budget_rps=0.9, hot_share=0.5)
    hot = [f"H{i}USDT" for i in range(3)]
    base = [f"B{i}USDT" for i in range(20)]
    sched.update(hot, base)
    assert sched.tier_rates() == {HOT: 0.45, BASELINE: 0.45}
    assert sched.cadence_s(hot[0]) == pytest.approx(3 / 0.45)
    assert sched.cadence_s(base[0]) == pytest.approx(20 / 0.45)

    counts = Counter(sched.next_symbol() for _ in range(900))
    # Half the selections go to each tier; within a tier, fairness is
    # near-exact and nobody starves.
    assert sum(counts[s] for s in hot) == pytest.approx(450, abs=3)
    assert sum(counts[s] for s in base) == pytest.approx(450, abs=3)
    assert all(145 <= counts[s] <= 155 for s in hot)
    assert all(counts[s] >= 20 for s in base)
    # Hot symbols are polled ~6.7x as often as baseline symbols.
    assert counts[hot[0]] > 6 * counts[base[0]]


def test_scheduler_deterministic_and_no_starvation_small_universe():
    def sequence() -> list[str]:
        sched = TwoTierBookScheduler()
        sched.update(["HOTUSDT"], ["AUSDT", "BUSDT"])
        return [sched.next_symbol() for _ in range(30)]

    first, second = sequence(), sequence()
    assert first == second  # deterministic
    counts = Counter(first)
    assert set(counts) == {"HOTUSDT", "AUSDT", "BUSDT"}
    assert counts["HOTUSDT"] > counts["AUSDT"] > 0


def test_scheduler_single_tier_empty_and_duplicates():
    sched = TwoTierBookScheduler(budget_rps=0.9, hot_share=0.5)
    assert sched.next_symbol() is None
    assert sched.status(0, 90.0) == []
    sched.update([], ["AUSDT", "AUSDT", "BUSDT"])
    assert sched.baseline_symbols == ["AUSDT", "BUSDT"]
    assert sched.tier_rates() == {BASELINE: 0.9}
    assert sched.cadence_s("AUSDT") == pytest.approx(2 / 0.9)
    # Hot membership wins over a duplicate baseline entry.
    sched.update(["AUSDT"], ["AUSDT", "BUSDT"])
    assert sched.hot_symbols == ["AUSDT"]
    assert sched.baseline_symbols == ["BUSDT"]
    with pytest.raises(ValueError):
        TwoTierBookScheduler(budget_rps=0)
    with pytest.raises(ValueError):
        TwoTierBookScheduler(hot_share=1.0)


def test_scheduler_status_age_stale_and_preserved_state():
    sched = TwoTierBookScheduler()
    sched.update(["HOTUSDT"], ["BASEUSDT"])
    status = {s.symbol: s for s in sched.status(100_000, 90.0)}
    # No recv-stamped book yet: explicitly stale, unknown age.
    assert status["HOTUSDT"].stale is True
    assert status["HOTUSDT"].age_s is None

    sched.record_attempt("HOTUSDT", 90_000, recv_ts_ms=90_000, success=True)
    sched.seed_last_recv("BASEUSDT", 1_000)
    status = {s.symbol: s for s in sched.status(100_000, 90.0)}
    assert status["HOTUSDT"].age_s == pytest.approx(10.0)
    assert status["HOTUSDT"].stale is False
    assert status["BASEUSDT"].stale is True

    # Tier promotion preserves age/attempt history.
    sched.update(["BASEUSDT"], ["HOTUSDT"])
    status = {s.symbol: s for s in sched.status(100_000, 90.0)}
    assert status["HOTUSDT"].attempts == 1
    assert status["HOTUSDT"].age_s == pytest.approx(10.0)
    assert status["BASEUSDT"].tier == HOT


def test_settings_validation_s2_2():
    with pytest.raises(ValueError):
        Settings(hot_book_symbols=-1)
    with pytest.raises(ValueError):
        Settings(book_request_budget_rps=0)
    with pytest.raises(ValueError):
        Settings(hot_book_budget_share=1.0)
    with pytest.raises(ValueError):
        Settings(book_stale_after_s=0)
    with pytest.raises(ValueError):
        Settings(symbol_refresh_interval_s=0)
    # Book budget + market share must fit the global rate.
    with pytest.raises(ValueError):
        Settings(min_request_interval_s=1.0, market_interval_s=10.0,
                 book_request_budget_rps=0.95)
    ok = Settings(min_request_interval_s=1.0, market_interval_s=10.0,
                  book_request_budget_rps=0.9, hot_book_symbols=0)
    assert ok.trading_mode == "signal_only"


# ------------------------------------------------------------- analytics ----

def test_book_analytics_recv_only_and_stale_flag():
    analytics = analyze_orderbook(book(), now_ms=20_000, stale_after_s=90.0)
    assert analytics is not None
    assert analytics.age_s == pytest.approx(10.0)
    assert analytics.stale is False
    assert analytics.spread == pytest.approx(1.0)
    assert analytics.spread_bps == pytest.approx(100.0)
    assert analytics.bid_depth == pytest.approx(5.0)
    assert analytics.ask_depth == pytest.approx(5.0)
    assert analytics.imbalance == pytest.approx(0.0)

    stale = analyze_orderbook(book(), now_ms=200_000, stale_after_s=90.0)
    assert stale is not None and stale.stale is True
    # Legacy request-start books never produce analytics.
    assert analyze_orderbook(
        book(quality="request_start"), 20_000, 90.0) is None
    crossed = OrderBookSnapshot(
        symbol="X", ts_ms=1, depth=1,
        bids=(OrderBookLevel(101.0, 1.0),),
        asks=(OrderBookLevel(100.0, 1.0),),
        recv_ts_ms=1, ts_quality="recv")
    assert analyze_orderbook(crossed, 2_000, 90.0) is None
    assert is_book_stale(None, 2_000, 90.0) is True


def test_storage_latest_book_analytics_and_age_distribution(tmp_path):
    storage = Storage(tmp_path / "books.db")
    storage.save_orderbook(book("BTCUSDT", 10_000))
    storage.save_orderbook(book("BTCUSDT", 20_000))
    storage.save_orderbook(book("ETHUSDT", 15_000))
    # Legacy-only symbol: unknown age, counted stale, no analytics.
    storage.save_orderbook(book("OLDUSDT", 19_000, quality="request_start"))

    analytics = storage.latest_book_analytics(
        now_ms=30_000, stale_after_s=90.0)
    assert [a.symbol for a in analytics] == ["BTCUSDT", "ETHUSDT"]
    assert analytics[0].age_s == pytest.approx(10.0)

    dist = storage.book_age_distribution(now_ms=30_000, stale_after_s=90.0)
    assert dist["symbols"] == 3
    assert dist["fresh"] == 2
    assert dist["stale"] == 1
    assert dist["unknown"] == 1
    assert dist["cadence_median_s"] == pytest.approx(10.0)
    storage.close()


# ---------------------------------------------------------- symbol history ----

def test_symbol_history_append_only_changes_and_as_of(tmp_path):
    storage = Storage(tmp_path / "hist.db")
    stats = storage.save_symbols(
        [sym("BTCUSDT"), sym("1000PEPEUSDT"), sym("GASUSDT")], ts=1_000)
    assert stats == {"history_rows": 3, "current_symbols": 3,
                     "absent_symbols": 0}
    # Unchanged refresh appends nothing.
    stats = storage.save_symbols(
        [sym("BTCUSDT"), sym("1000PEPEUSDT"), sym("GASUSDT")], ts=2_000)
    assert stats["history_rows"] == 0
    # Tick change + disappearance append exactly two rows.
    stats = storage.save_symbols(
        [sym("BTCUSDT", tick=0.1), sym("1000PEPEUSDT")], ts=3_000)
    assert stats["history_rows"] == 2
    assert stats["absent_symbols"] == 1

    before = storage.symbol_history_as_of("BTCUSDT", 2_500)
    after = storage.symbol_history_as_of("BTCUSDT", 3_000)
    assert before is not None and before.price_tick == 0.01
    assert after is not None and after.price_tick == 0.1
    assert storage.symbol_history_as_of("BTCUSDT", 500) is None
    gas_then = storage.symbol_history_as_of("GASUSDT", 2_500)
    gas_now = storage.symbol_history_as_of("GASUSDT", 3_000)
    assert gas_then is not None and gas_then.present is True
    assert gas_then.category == "crypto"  # GAS is not natural gas
    assert gas_now is not None and gas_now.present is False
    pepe = storage.symbol_history_as_of("1000PEPEUSDT", 3_000)
    assert pepe is not None and pepe.multiplier == 1000.0

    present = [r.symbol for r in storage.symbols_as_of(3_000)]
    assert present == ["1000PEPEUSDT", "BTCUSDT"]
    everyone = [r.symbol for r in storage.symbols_as_of(
        3_000, present_only=False)]
    assert everyone == ["1000PEPEUSDT", "BTCUSDT", "GASUSDT"]
    cov = storage.symbol_history_coverage()
    assert cov["rows"] == 5 and cov["present"] == 2 and cov["absent"] == 1
    assert storage.row_counts()["symbol_history"] == 5

    # Append-only is enforced by triggers, not just convention.
    with pytest.raises(sqlite3.IntegrityError):
        storage.conn.execute(
            "UPDATE symbol_history SET price_tick=9 WHERE symbol='BTCUSDT'")
    storage.conn.rollback()
    with pytest.raises(sqlite3.IntegrityError):
        storage.conn.execute("DELETE FROM symbol_history")
    storage.conn.rollback()
    storage.close()


def test_symbol_history_reappearance_and_partial_universe(tmp_path):
    storage = Storage(tmp_path / "hist2.db")
    storage.save_symbols([sym("AUSDT"), sym("BUSDT")], ts=1_000)
    storage.save_symbols([sym("AUSDT")], ts=2_000)  # B disappears
    stats = storage.save_symbols([sym("AUSDT"), sym("BUSDT")], ts=3_000)
    assert stats["history_rows"] == 1  # only B's reappearance
    b = storage.symbol_history_as_of("BUSDT", 3_000)
    assert b is not None and b.present is True
    # Partial saves do not mark other symbols absent.
    stats = storage.save_symbols([sym("AUSDT", tick=0.5)], ts=4_000,
                                 complete_universe=False)
    assert stats["absent_symbols"] == 0
    assert storage.symbol_history_as_of("BUSDT", 4_000).present is True
    storage.close()


def test_symbol_history_migration_seeds_legacy_symbols(tmp_path):
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE lbank_symbols (ts INTEGER, symbol TEXT PRIMARY KEY, "
        "base TEXT, price_tick REAL, volume_tick REAL, min_order_volume REAL, "
        "max_order_volume REAL, min_order_cost REAL, max_leverage REAL, "
        "price_limit_upper REAL, price_limit_lower REAL)")
    conn.execute(
        "INSERT INTO lbank_symbols VALUES "
        "(5000,'1000PEPEUSDT','PEPE',0.000001,1,1,100,1,20,0.1,0.1)")
    conn.commit()
    conn.close()

    storage = Storage(db)
    rec = storage.symbol_history_as_of("1000PEPEUSDT", 6_000)
    assert rec is not None
    assert rec.quality == "legacy_seed_unknown_start"
    assert rec.valid_from_ts_ms == 5_000
    assert rec.multiplier == 1000.0
    assert rec.present is True
    # Reopening does not duplicate the seed.
    storage.close()
    storage = Storage(db)
    assert storage.row_counts()["symbol_history"] == 1
    storage.close()


# --------------------------------------------------------------- collector ----

class FakeLBank:
    def __init__(self, instruments=None, fail=False):
        self.instruments = instruments or []
        self.fail = fail
        self.last_recv_ts_ms = 50_000
        self.last_request_ts_ms = 49_000
        self.book_calls: list[str] = []

    async def get_instrument(self):
        if self.fail:
            raise RuntimeError("instrument unavailable")
        return self.instruments

    async def fetch_orderbook(self, symbol, depth):
        self.book_calls.append(symbol)
        return book(symbol, ts_ms=60_000 + len(self.book_calls) * 1000)


def instrument(symbol: str) -> dict:
    return {"symbol": symbol, "baseCurrency": symbol.replace("USDT", ""),
            "priceTick": "0.01", "volumeTick": "1", "minOrderVolume": "1",
            "maxOrderVolume": "100", "minOrderCost": "1",
            "maxLeverage": "20", "priceLimitUpperValue": "0.1",
            "priceLimitLowerValue": "0.1", "needSuspend": "0"}


def test_collector_hot_selection_uses_volume_change(tmp_path):
    settings = Settings(min_request_interval_s=0.0, hot_book_symbols=1,
                        deep_book_symbols=2)
    storage = Storage(tmp_path / "c.db")
    collector = Collector(settings, storage, FakeLBank())
    collector._prev_market = {
        "BIGUSDT": market("BIGUSDT", turnover=1_000_000, volume=1000),
        "MOVEUSDT": market("MOVEUSDT", turnover=100_000, volume=100),
        "MIDUSDT": market("MIDUSDT", turnover=500_000, volume=500),
        "LOWUSDT": market("LOWUSDT", turnover=10_000, volume=50),
    }
    collector._latest_market = {
        "BIGUSDT": market("BIGUSDT", turnover=1_000_000, volume=1010),
        # Volume explodes: detector candidate despite lower turnover.
        "MOVEUSDT": market("MOVEUSDT", turnover=100_000, volume=500,
                           price=120.0),
        "MIDUSDT": market("MIDUSDT", turnover=500_000, volume=505),
        "LOWUSDT": market("LOWUSDT", turnover=10_000, volume=51),
    }
    collector._refresh_book_symbols()
    assert collector._book_scheduler.hot_symbols == ["MOVEUSDT"]
    assert collector._book_scheduler.baseline_symbols == [
        "BIGUSDT", "MIDUSDT"]
    status = collector.book_schedule_status(now_ms=100_000)
    assert {s.symbol for s in status} == {
        "MOVEUSDT", "BIGUSDT", "MIDUSDT"}
    assert all(s.stale for s in status)  # no books yet: never fresh
    storage.close()


def test_collector_poll_one_book_uses_scheduler_and_records_age(tmp_path):
    settings = Settings(min_request_interval_s=0.0, hot_book_symbols=1,
                        deep_book_symbols=1)
    storage = Storage(tmp_path / "c2.db")
    fake = FakeLBank()
    collector = Collector(settings, storage, fake)
    collector._latest_market = {
        "HOTUSDT": market("HOTUSDT", turnover=1000),
        "BASEUSDT": market("BASEUSDT", turnover=500),
    }
    collector._refresh_book_symbols()
    assert asyncio.run(collector.poll_one_book()) == 1
    status = {s.symbol: s for s in collector.book_schedule_status(70_000)}
    polled = fake.book_calls[0]
    assert status[polled].attempts == 1
    assert status[polled].successes == 1
    assert status[polled].age_s is not None
    storage.close()


def test_symbol_refresh_failure_keeps_previous_universe(tmp_path):
    settings = Settings(min_request_interval_s=0.0,
                        symbol_refresh_interval_s=0.01)
    storage = Storage(tmp_path / "c3.db")
    fake = FakeLBank([instrument("BTCUSDT"), instrument("ETHUSDT")])
    collector = Collector(settings, storage, fake)
    asyncio.run(collector.refresh_symbols())
    assert [s.symbol for s in collector.symbols] == ["BTCUSDT", "ETHUSDT"]
    assert storage.row_counts()["symbol_history"] == 2

    fake.fail = True
    with pytest.raises(RuntimeError):
        asyncio.run(collector.refresh_symbols())
    assert [s.symbol for s in collector.symbols] == ["BTCUSDT", "ETHUSDT"]

    async def scenario():
        task = asyncio.create_task(collector._symbol_refresh_loop())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert [s.symbol for s in collector.symbols] == ["BTCUSDT", "ETHUSDT"]
    health = storage.conn.execute(
        "SELECT status FROM collector_health WHERE source='lbank.symbols'"
    ).fetchall()
    assert health and health[-1][0] == "error"
    storage.close()


def test_symbol_refresh_records_disappearance(tmp_path):
    settings = Settings(min_request_interval_s=0.0)
    storage = Storage(tmp_path / "c4.db")
    fake = FakeLBank([instrument("BTCUSDT"), instrument("DEADUSDT")])
    collector = Collector(settings, storage, fake)
    asyncio.run(collector.refresh_symbols())
    fake.instruments = [instrument("BTCUSDT")]
    fake.last_recv_ts_ms = 60_000
    asyncio.run(collector.refresh_symbols())
    dead = storage.symbol_history_as_of("DEADUSDT", 60_000)
    assert dead is not None and dead.present is False
    present = storage.conn.execute(
        "SELECT is_present FROM lbank_symbols WHERE symbol='DEADUSDT'"
    ).fetchone()
    assert present == (0,)
    storage.close()


# ------------------------------------------------------- dashboard/report ----

def test_dashboard_and_report_book_age_and_history(tmp_path):
    from report import report

    db = tmp_path / "dash.db"
    storage = Storage(db)
    storage.save_symbols([sym("BTCUSDT"), sym("ETHUSDT")], ts=1_000)
    storage.save_orderbook(book("BTCUSDT", 10_000))
    storage.save_orderbook(book("BTCUSDT", 20_000))
    storage.save_orderbook(book("ETHUSDT", 15_000))
    storage.close()

    conn = queries.connect_ro(db)
    q = queries.data_quality(conn, db, now_ms=30_000)
    assert q["counts"]["symbol_history"] == 2
    assert q["book_age"]["fresh"] == 2
    assert q["book_age"]["cadence_median_s"] == pytest.approx(10.0)
    assert q["symbol_history"]["present"] == 2
    latest = queries.latest_valid_orderbook(conn, "BTCUSDT", now_ms=30_000)
    assert latest["age_s"] == pytest.approx(10.0)
    assert latest["stale"] is False
    assert latest["spread_bps"] == pytest.approx(100.0)
    assert latest["total_depth"] == pytest.approx(10.0)
    conn.close()

    text = report(db, settings=Settings())
    assert "Order-book age/cadence" in text
    assert "Symbol history (append-only" in text
    assert "present=2" in text
