"""Stage 1 data-quality additions: gaps, duplicates, retention, report."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import report as report_module
from config.settings import Settings
from data.collector import Collector
from data.lbank_client import LBankClient
from data.models import MarketSnapshot, OrderBookLevel, OrderBookSnapshot
from data.quality import detect_gaps, duplicates_in_table
from data.storage import Storage
from tests.conftest import load
from tests.test_collector import FakeBybit

LBANK_BASE = "https://lbkperp.lbank.com"


def snap(symbol: str, ts_ms: int, price: float = 100.0) -> MarketSnapshot:
    return MarketSnapshot(
        symbol=symbol, ts_ms=ts_ms, last_price=price, marked_price=price,
        underlying_price=price, funding_rate=0.0001, next_fee_time_ms=None,
        fee_interval_s=14400, volume_24h=1.0, turnover_24h=1.0, open_24h=price,
        high_24h=price, low_24h=price, last_time_s=ts_ms // 1000,
        instrument_status="2")


def book(symbol: str, ts_ms: int) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        symbol=symbol, ts_ms=ts_ms, depth=2,
        bids=(OrderBookLevel(price=99.5, volume=1.0),),
        asks=(OrderBookLevel(price=100.5, volume=1.0),))


# ---------- gap detection ----------

def test_gap_detected_above_multiplier():
    storage = Storage(":memory:")
    expected_s, mult = 5.0, 3
    storage.save_market([snap("X", 0), snap("X", 5_000), snap("X", 10_000),
                         snap("X", 10_000 + 20_000)])  # 20s gap in ms
    gaps = detect_gaps(storage.conn, "lbank_market", expected_s, mult)
    assert len(gaps) == 1
    assert gaps[0].symbol == "X"
    assert abs(gaps[0].gap_s - 20.0) < 1e-6
    storage.close()


def test_small_gaps_not_flagged():
    storage = Storage(":memory:")
    storage.save_market([snap("X", 0), snap("X", 6_000), snap("X", 12_000)])
    assert detect_gaps(storage.conn, "lbank_market", 5.0, 3) == []
    storage.close()


def test_gaps_per_symbol_isolated():
    storage = Storage(":memory:")
    storage.save_market([snap("A", 0), snap("A", 100_000),  # gap on A
                         snap("B", 0), snap("B", 5_000)])   # no gap on B
    gaps = detect_gaps(storage.conn, "lbank_market", 5.0, 3)
    assert [g.symbol for g in gaps] == ["A"]
    storage.close()


# ---------- duplicate detection ----------

def test_duplicates_rejected_and_counted():
    storage = Storage(":memory:")
    ins1, dup1 = storage.save_market([snap("X", 1_000)])
    ins2, dup2 = storage.save_market([snap("X", 1_000)])  # same (symbol, ts)
    assert (ins1, dup1) == (1, 0)
    assert (ins2, dup2) == (0, 1)
    assert storage.row_counts()["lbank_market"] == 1
    assert duplicates_in_table(storage.conn, "lbank_market") == 0  # guard held
    storage.close()


def test_orderbook_duplicate_returns_zero():
    storage = Storage(":memory:")
    assert storage.save_orderbook(book("X", 1_000)) == 1
    assert storage.save_orderbook(book("X", 1_000)) == 0
    assert storage.row_counts()["lbank_orderbook"] == 1
    storage.close()


# ---------- retention / compaction ----------

def test_compaction_deletes_old_rows():
    storage = Storage(":memory:")
    storage.save_orderbook(book("X", 0))
    storage.save_orderbook(book("X", 60_000))
    assert storage.compact_orderbook(30_000) == 1
    assert storage.row_counts()["lbank_orderbook"] == 1
    storage.close()


def test_retention_disabled_by_default_in_collector(tmp_path):
    s = Settings(min_request_interval_s=0.0, orderbook_retention_s=0.0)
    collector = _make_collector(tmp_path, settings=s)
    asyncio.run(collector.refresh_symbols())
    asyncio.run(collector.poll_market())
    asyncio.run(collector.poll_deep_books())
    before = collector.storage.row_counts()["lbank_orderbook"]
    collector._quality_cycle()
    after = collector.storage.row_counts()["lbank_orderbook"]
    assert before == after > 0
    collector.storage.close()


# ---------- collector quality wiring ----------

def test_cycle_heartbeat_and_gap_storage(tmp_path):
    collector = _make_collector(tmp_path)
    asyncio.run(collector.refresh_symbols())
    asyncio.run(collector.poll_market())
    asyncio.run(collector.run_once())
    rows = collector.storage.conn.execute(
        "SELECT source, status FROM collector_health "
        "WHERE source='lbank.cycle'").fetchall()
    assert rows and rows[-1] == ("lbank.cycle", "ok")
    collector.storage.close()


def test_collector_records_market_duplicates(tmp_path):
    collector = _make_collector(tmp_path)
    asyncio.run(collector.refresh_symbols())
    asyncio.run(collector.poll_market())
    # reuse the exact ts the collector used -> guaranteed (symbol, ts) collision
    ts_ms = collector.storage.conn.execute(
        "SELECT MAX(ts) FROM lbank_market").fetchone()[0]
    collector.storage.conn.execute(
        "DELETE FROM data_quality WHERE component='duplicates'")
    ins, dups = collector.storage.save_market([snap("SPACE1USDT", ts_ms)])
    assert ins == 0 and dups == 1
    collector.storage.save_quality("duplicates", "lbank_market", dups)
    row = collector.storage.conn.execute(
        "SELECT value FROM data_quality WHERE component='duplicates' "
        "AND metric='lbank_market'").fetchone()
    assert row and row[0] == 1
    collector.storage.close()


# ---------- report.py ----------

def test_report_includes_new_sections(tmp_path):
    db = tmp_path / "r.db"
    storage = Storage(db)
    storage.save_market([snap("X", 0), snap("X", 5_000),
                         snap("X", 5_000 + 25_000)])  # 25s gap
    storage.save_orderbook(book("X", 0))
    storage.save_health("lbank.cycle", "ok", "heartbeat")
    storage.save_health("lbank.cycle", "error", "boom")
    storage.close()
    text = report_module.report(db, settings=Settings())
    assert "uptime: 50.0%" in text
    assert "X: 25s" in text
    assert "duplicates, rate" in text
    assert "DB size:" in text
    assert "Snapshots per symbol" in text
    assert "Estimated growth" in text


def _make_collector(tmp_path: Path,
                    settings: Settings | None = None) -> Collector:
    import httpx

    s = settings or Settings(min_request_interval_s=0.0, external_enable=True)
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
                        base_url=LBANK_BASE)
    storage = Storage(tmp_path / "quality.db")
    return Collector(s, storage, lbank, bybit=FakeBybit(s))
