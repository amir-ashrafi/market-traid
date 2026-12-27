"""Offline tests for the READ-ONLY dashboard data access. No network, no
Streamlit import, fixture DBs only."""
from __future__ import annotations

import sqlite3

import pytest

from dashboard import queries
from data.models import (ExtOIPoint, MarketSnapshot, OrderBookLevel,
                         OrderBookSnapshot)
from data.storage import EXTERNAL_LABEL, Storage

NOW = 100_000  # ms; keeps age/gap windows deterministic


def snap(symbol: str, ts_ms: int, price: float, fee_s: int = 14400,
         turnover: float = 1.0, volume: float = 1.0) -> MarketSnapshot:
    return MarketSnapshot(
        symbol=symbol, ts_ms=ts_ms, last_price=price, marked_price=price,
        underlying_price=price, funding_rate=0.0001, next_fee_time_ms=None,
        fee_interval_s=fee_s, volume_24h=volume, turnover_24h=turnover,
        open_24h=price, high_24h=price, low_24h=price,
        last_time_s=ts_ms // 1000, instrument_status="2")


def book(symbol: str, ts_ms: int, bid: float = 99.5,
         ask: float = 100.5) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        symbol=symbol, ts_ms=ts_ms, depth=2,
        bids=(OrderBookLevel(price=bid, volume=1.0, orders=2),),
        asks=(OrderBookLevel(price=ask, volume=1.0, orders=3),),
        recv_ts_ms=ts_ms, ts_quality="recv")


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "dash.db"
    s = Storage(path)
    s.save_market([
        snap("BTCUSDT", 1_000, 100.0, 14400, 300.0),
        snap("BTCUSDT", 60_000, 101.0, 14400, 310.0),
        snap("AAPLUSDT", 60_000, 50.0, 28800, 500.0),
        snap("SNDKUSDT", 60_000, 900.0, 28800, 100.0),
    ])
    s.save_orderbook(book("BTCUSDT", 50_000))
    s.save_orderbook(book("BTCUSDT", 60_000))
    # legacy invalid row, NEWER than the valid one -> must be ignored
    s.conn.execute(
        "INSERT INTO lbank_orderbook "
        "(ts, symbol, depth, best_bid, best_ask, mid, imbalance, payload, "
        " is_valid) VALUES "
        "(70000,'BTCUSDT',10,NULL,NULL,NULL,NULL,'{\"bids\": [], \"asks\": []}',0)")
    s.conn.commit()
    s.save_health("lbank.cycle", "ok", "heartbeat", ts=1_000)
    s.save_health("lbank.cycle", "ok", "heartbeat", ts=11_000)
    s.save_health("lbank.cycle", "ok", "heartbeat", ts=21_000)
    s.save_health("lbank.cycle", "error", "ValueError: boom", ts=31_000)
    s.save_health("lbank.cycle", "error", "ValueError: boom", ts=41_000)
    s.save_ext_oi([ExtOIPoint(exchange="bybit", symbol_ext="BTCUSDT",
                              symbol_lbank="BTCUSDT", ts_ms=60_000,
                              oi=1.0, oi_value=None, interval="5min")])
    s.close()
    return path


def _conn(db):
    return queries.connect_ro(db)


# ------------------------------------------------------------- read-only ----

def test_connection_is_read_only(db):
    conn = _conn(db)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("INSERT INTO collector_health VALUES (1,'x','ok','')")
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM lbank_market")
    conn.close()


def test_missing_db_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        queries.connect_ro(tmp_path / "nope.db")


def test_empty_db_is_safe(tmp_path):
    p = tmp_path / "empty.db"
    sqlite3.connect(str(p)).close()
    conn = queries.connect_ro(p)
    assert queries.collector_health(conn, now_ms=NOW)["total_cycles"] == 0
    q = queries.data_quality(conn, p, now_ms=NOW)
    assert q["counts"]["lbank_market"] == 0 and q["book_invalid"] == 0
    assert queries.symbols(conn) == []
    assert queries.latest_valid_orderbook(conn, "BTCUSDT", now_ms=NOW) is None
    assert queries.external_status(conn)["oi_rows"] == 0
    conn.close()


# ---------------------------------------------------------------- health ----

def test_collector_health(db):
    conn = _conn(db)
    h = queries.collector_health(conn, now_ms=NOW)
    assert (h["ok_cycles"], h["total_cycles"]) == (3, 5)
    assert h["uptime_pct"] == pytest.approx(60.0)
    assert h["last_cycle"]["ts"] == 41_000
    assert h["last_cycle"]["status"] == "error"
    assert h["last_ok_ts"] == 21_000 and h["last_error_ts"] == 41_000
    assert len(h["failed"]) == 1
    assert h["failed"][0]["error"] == "ValueError: boom"
    assert h["failed"][0]["count"] == 2
    assert h["failed"][0]["sample_ts"] == [31_000, 41_000]
    # 3 ok cycles over (41s-1s) = 0.01111h -> 270/h
    assert h["cycles_per_hour"] == pytest.approx(270.0)
    assert h["cycles_last_hour"] == 3
    conn.close()


# --------------------------------------------------------------- quality ----

def test_data_quality_rows_gaps_duplicates_invalid(db):
    conn = _conn(db)
    q = queries.data_quality(conn, db, now_ms=NOW)
    assert q["counts"]["lbank_market"] == 4
    assert q["counts"]["lbank_orderbook"] == 3
    assert (q["book_total"], q["book_valid"], q["book_invalid"]) == (3, 2, 1)
    # 59s gap on BTCUSDT (1000 -> 60000), threshold 3x10s = 30s
    m = q["gaps"]["lbank_market"]
    assert m["count"] == 1 and m["threshold_s"] == 30.0
    assert m["worst_symbols"][0] == ("BTCUSDT", 1, 59.0)
    assert m["longest_s"] == pytest.approx(59.0)
    assert q["duplicates"]["lbank_market"] == {
        "duplicates": 0, "rate": 0.0, "scanned": True}
    assert q["db_size_bytes"] > 0
    conn.close()


def test_gaps_use_valid_book_rows_only(db):
    conn = _conn(db)
    q = queries.data_quality(conn, db, now_ms=NOW)
    ob = q["gaps"]["lbank_orderbook"]
    assert ob["valid_only"] is True
    # valid rows at 50s and 60s -> no gap; the invalid row at 70s is ignored
    assert ob["count"] == 0
    conn.close()


def test_growth_requires_one_hour_span(tmp_path):
    p = tmp_path / "growth.db"
    s = Storage(p)
    s.save_market([snap("X", 0, 1.0), snap("X", 3_700_000, 1.0)])  # ~1.03h
    s.close()
    conn = _conn(p)
    q = queries.data_quality(conn, p, now_ms=4_000_000)
    growth = {g["table"]: g for g in q["growth"]}
    assert "lbank_market" in growth
    assert growth["lbank_market"]["rows_per_day"] > 0
    assert "lbank_orderbook" not in growth  # empty table
    conn.close()


def test_duplicate_scan_skipped_on_large_table(db):
    conn = _conn(db)
    q = queries.data_quality(conn, db, now_ms=NOW, max_dup_scan_rows=1)
    d = q["duplicates"]["lbank_market"]
    assert d["scanned"] is False and d["duplicates"] is None
    conn.close()


# --------------------------------------------------------------- symbols ----

def test_symbols_latest_category_funding_label_and_limit(db):
    conn = _conn(db)
    rows = queries.symbols(conn)
    assert [r["symbol"] for r in rows] == ["AAPLUSDT", "BTCUSDT", "SNDKUSDT"]
    by = {r["symbol"]: r for r in rows}
    assert by["BTCUSDT"]["category"] == "crypto"
    assert by["BTCUSDT"]["funding_interval"] == "4h"
    assert by["BTCUSDT"]["last_price"] == 101.0
    assert by["AAPLUSDT"]["category"] == "stock"
    assert by["AAPLUSDT"]["funding_interval"] == "8h"
    assert by["SNDKUSDT"]["category"] == "stock"
    assert len(queries.symbols(conn, limit=1)) == 1
    conn.close()


def test_symbols_search_and_category_filter(db):
    conn = _conn(db)
    assert [r["symbol"] for r in queries.symbols(conn, search="btc")] == ["BTCUSDT"]
    stocks = queries.symbols(conn, category="stock")
    assert {r["symbol"] for r in stocks} == {"AAPLUSDT", "SNDKUSDT"}
    assert queries.symbols(conn, search="ZZZ") == []
    conn.close()


# ---------------------------------------------------------- symbol detail ----

def test_price_series_oldest_first(db):
    conn = _conn(db)
    assert queries.symbol_price_series(conn, "BTCUSDT") == [
        (1_000, 100.0), (60_000, 101.0)]
    conn.close()


def test_latest_valid_orderbook_skips_invalid(db):
    conn = _conn(db)
    b = queries.latest_valid_orderbook(conn, "BTCUSDT", now_ms=NOW)
    assert b["ts"] == 60_000  # newer invalid row at 70_000 ignored
    assert b["best_bid"] == 99.5 and b["best_ask"] == 100.5
    assert b["mid"] == 100.0
    assert b["imbalance"] == pytest.approx(0.0)
    assert b["age_s"] == pytest.approx(40.0)
    assert b["bids"] == [{"price": 99.5, "volume": 1.0, "orders": 2}]
    assert b["asks"] == [{"price": 100.5, "volume": 1.0, "orders": 3}]
    conn.close()


def test_latest_valid_orderbook_missing_symbol(db):
    conn = _conn(db)
    assert queries.latest_valid_orderbook(conn, "NOPEUSDT", now_ms=NOW) is None
    conn.close()


# --------------------------------------------------------------- external ----

def test_external_status_labeled(db):
    conn = _conn(db)
    e = queries.external_status(conn)
    assert e["label"] == EXTERNAL_LABEL
    assert "NOT LBank data" in e["label"]
    assert e["oi_rows"] == 1
    assert e["by_exchange"] == {"bybit": 1}
    assert e["last_oi_ts"] == 60_000
    conn.close()
