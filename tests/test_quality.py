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


def test_orderbook_sanity_rejects_bad_levels():
    storage = Storage(":memory:")
    crossed = OrderBookSnapshot(symbol="X", ts_ms=1, depth=2,
                                bids=(OrderBookLevel(price=100.0, volume=1.0),),
                                asks=(OrderBookLevel(price=99.0, volume=1.0),))
    zero = OrderBookSnapshot(symbol="X", ts_ms=2, depth=2,
                             bids=(OrderBookLevel(price=0.0, volume=1.0),),
                             asks=(OrderBookLevel(price=1.0, volume=1.0),))
    assert storage.save_orderbook(crossed) == -1
    assert storage.save_orderbook(zero) == -1
    assert storage.row_counts()["lbank_orderbook"] == 0
    storage.close()


def test_legacy_null_book_rows_marked_invalid_kept(tmp_path):
    """The 5823 legacy NULL-best_bid rows must be flagged is_valid=0 and
    KEPT (never deleted); analysis queries use is_valid=1 only."""
    import sqlite3

    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE lbank_orderbook (ts INTEGER, symbol TEXT, "
                 "depth INTEGER, best_bid REAL, best_ask REAL, mid REAL, "
                 "imbalance REAL, payload TEXT)")
    conn.execute("INSERT INTO lbank_orderbook VALUES "
                 "(1000,'BTCUSDT',10,NULL,NULL,NULL,NULL,'{\"bids\": [], \"asks\": []}')")
    conn.commit()
    conn.close()
    storage = Storage(db)
    assert storage.orderbook_validity() == {"total": 1, "valid": 0, "invalid": 1}
    # valid-only analysis sees nothing from the invalid row
    assert storage.snapshots_per_symbol("lbank_orderbook") == []
    storage.close()


def test_valid_rows_marked_is_valid_1(tmp_path):
    db = tmp_path / "valid.db"
    storage = Storage(db)
    storage.save_orderbook(book("X", 1_000))
    row = storage.conn.execute(
        "SELECT is_valid FROM lbank_orderbook").fetchone()
    assert row[0] == 1
    storage.close()


def test_report_flags_invalid_books_and_pauses(tmp_path):
    db = tmp_path / "inv.db"
    storage = Storage(db)
    storage.save_market([snap("X", 0)])
    storage.save_orderbook(book("X", 1_000))
    storage.conn.execute(
        "INSERT INTO lbank_orderbook "
        "(ts, symbol, depth, best_bid, best_ask, mid, imbalance, payload, "
        " is_valid) VALUES (2000,'X',10,NULL,NULL,NULL,NULL,'{}',0)"
    )  # simulate a legacy invalid row
    storage.conn.commit()
    storage.save_quality("lbank.orderbook", "empty_payload", 1, detail="X")
    storage.save_health("lbank.orderbook", "paused", "5 consecutive")
    storage.close()
    text = report_module.report(db, settings=Settings())
    assert "valid=1" in text and "invalid=1" in text
    assert "empty books skipped" in text
    assert "BOOK LOOP PAUSED 1x" in text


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
    asyncio.run(collector.poll_one_book())
    before = collector.storage.row_counts()["lbank_orderbook"]
    collector._quality_cycle()
    after = collector.storage.row_counts()["lbank_orderbook"]
    assert before == after > 0
    collector.storage.close()


def test_legacy_retention_settings_never_delete_in_collector(tmp_path):
    # S4.1: pre-S4.1 retention settings are deprecated/ignored; the
    # collector must never delete data silently. Pruning is explicit
    # via retention.py after verified aggregation.
    s = Settings(min_request_interval_s=0.0, retention_full_days=1.0,
                 orderbook_retention_s=1.0)
    collector = _make_collector(tmp_path, settings=s)
    old = 1_000_000
    collector.storage.save_orderbook(book("X", old))
    collector.storage.save_orderbook(book("X", old + 1_000))
    collector.storage.save_orderbook(book("X", old + 2_000))
    collector._quality_cycle()
    assert collector.storage.row_counts()["lbank_orderbook"] == 3
    rows = collector.storage.conn.execute(
        "SELECT metric FROM data_quality WHERE component='retention'"
    ).fetchall()
    assert rows == [("legacy_settings_ignored",)]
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
    # single session with a 50s gap on X (5000 -> 55000)
    storage.save_market([snap("X", 0), snap("X", 5_000), snap("X", 55_000)])
    storage.save_orderbook(book("X", 0))
    storage.save_health("lbank.cycle", "ok", "heartbeat")
    storage.save_health("lbank.cycle", "error", "boom")
    storage.save_health("lbank.cycle", "error", "boom")
    storage.close()
    text = report_module.report(db, settings=Settings())
    assert "DB file:" in text
    assert "Collection sessions" in text
    assert "uptime: 33.3%" in text
    assert "X: 1 gaps, 50s total" in text
    assert "boom" in text  # failed cycles listed with error type
    assert "duplicates, rate" in text
    assert "Snapshots per symbol" in text
    assert "[crypto]" in text
    assert "rows/day" in text
    assert "Disk estimate" in text


def test_report_marks_short_span_as_rough(tmp_path):
    db = tmp_path / "short.db"
    storage = Storage(db)
    storage.save_market([snap("X", 0), snap("X", 30_000)])  # 30s span only
    storage.close()
    text = report_module.report(db, settings=Settings())
    assert "(span < 1h: rough)" in text
    assert "whole-DB average" not in text


def test_report_categories(tmp_path):
    db = tmp_path / "cat.db"
    storage = Storage(db)
    storage.save_market([snap("AAPLUSDT", 0), snap("SILVERUSDT", 0),
                         snap("BTCUSDT", 0)])
    storage.close()
    text = report_module.report(db, settings=Settings())
    assert "AAPLUSDT" in text and "[stock]" in text
    assert "SILVERUSDT" in text and "[commodity]" in text
    assert "BTCUSDT" in text and "[crypto]" in text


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


def test_orderbook_expected_interval_includes_market_bulk_share():
    from data.quality import expected_interval_s

    s = Settings(min_request_interval_s=1.0, market_interval_s=10.0,
                 deep_book_symbols=20)
    assert expected_interval_s("lbank_market", s) == 10.0
    # S2.2: book budget 0.9 req/s, baseline tier gets half -> 20 / 0.45
    assert abs(expected_interval_s("lbank_orderbook", s) - 20 / 0.45) < 1e-9

    # A market interval that leaves no room for books inside the global
    # rate is rejected at settings validation time.
    import pytest
    with pytest.raises(ValueError):
        Settings(min_request_interval_s=1.0, market_interval_s=1.0)


def test_report_disk_estimate_uses_measured_rates_and_monthly(tmp_path):
    storage = Storage(tmp_path / "d.db")
    # 1h session, 7 batches (336 rows/day for one symbol)
    for t in range(0, 3_600_000 + 1, 600_000):
        storage.save_market([snap("X", t)])
    db = tmp_path / "d.db"
    storage.close()
    text = report_module.report(db, Settings())
    assert "Disk estimate (measured latest-session rates" in text
    assert "lbank_market:" in text and "rows/day" in text
    assert "GiB/month" in text and "TOTAL:" in text


def test_report_missing_vs_prev_cycle_metric(tmp_path):
    storage = Storage(tmp_path / "m.db")
    storage.save_market([snap("AUSDT", 0), snap("BUSDT", 0)])
    storage.save_quality("lbank", "symbols_missing_vs_prev", 1,
                         detail="BUSDT")
    db = tmp_path / "m.db"
    storage.close()
    text = report_module.report(db, Settings())
    assert "Symbols missing vs previous cycle" in text
    assert "1 missing — BUSDT" in text
