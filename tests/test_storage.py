from __future__ import annotations

from pathlib import Path

from data.models import ExtOIPoint, MappingRecord, MarketSnapshot, SymbolInfo
from data.storage import Storage


def make_storage(tmp_path: Path) -> Storage:
    return Storage(tmp_path / "test.db")


def test_roundtrip_lbank_data(tmp_path):
    storage = make_storage(tmp_path)
    storage.save_symbols([SymbolInfo(
        symbol="BTCUSDT", base="BTC", price_tick=0.1, volume_tick=0.0001,
        min_order_volume=0.0001, max_order_volume=150.0, min_order_cost=1.0,
        max_leverage=200.0, price_limit_upper=0.05, price_limit_lower=0.05)])
    snap = MarketSnapshot(
        symbol="BTCUSDT", ts_ms=1794753630000, last_price=64750.0,
        marked_price=64750.0, underlying_price=64731.5, funding_rate=0.00005,
        next_fee_time_ms=1794758400000, fee_interval_s=14400,
        volume_24h=1e6, turnover_24h=1e5, open_24h=64000.0, high_24h=65000.0,
        low_24h=63000.0, last_time_s=1794753630, instrument_status="2")
    storage.save_market([snap])
    counts = storage.row_counts()
    assert counts["lbank_symbols"] == 1
    assert counts["lbank_market"] == 1
    assert counts["lbank_funding"] == 1  # funding_rate present -> funding row
    row = storage.conn.execute(
        "SELECT last_price, funding_rate FROM lbank_market").fetchone()
    assert row == (64750.0, 0.00005)
    storage.close()


def test_ext_tables_are_labeled(tmp_path):
    storage = make_storage(tmp_path)
    storage.save_ext_oi([ExtOIPoint(
        exchange="bybit", symbol_ext="BTCUSDT", symbol_lbank="BTCUSDT",
        ts_ms=1, oi=52000.0, oi_value=None, interval="snapshot")])
    row = storage.conn.execute("SELECT label, exchange FROM ext_oi").fetchone()
    assert row[0] == "external reference — NOT LBank data"
    assert row[1] == "bybit"
    storage.close()


def test_mapping_coverage_and_unmapped(tmp_path):
    storage = make_storage(tmp_path)
    ts = 1
    storage.save_mapping([
        MappingRecord(lbank_symbol="BTCUSDT", exchange="bybit", status="mapped",
                      ext_symbol="BTCUSDT", base="BTC"),
        MappingRecord(lbank_symbol="SPACE1USDT", exchange="bybit", status="unmapped",
                      base="SPACE1", reason="no_external_candidate"),
    ], ts=ts)
    cov = storage.mapping_coverage()
    assert cov["bybit"] == 0.5
    unmapped = storage.unmapped_symbols()
    assert len(unmapped) == 1
    assert unmapped[0][1] == "SPACE1USDT"
    assert "no_external_candidate" in unmapped[0][2]
    storage.close()


def test_quality_and_health_and_divergence(tmp_path):
    storage = make_storage(tmp_path)
    storage.save_quality("lbank", "market_rows", 100)
    storage.save_health("bybit", "degraded", "geo-blocked")
    storage.save_divergence(1, "XUSDT", "bybit", 0.015, 61.0)
    summary = storage.data_quality_summary()
    assert summary[0][0] == "lbank" and summary[0][2] == 1
    assert storage.row_counts()["divergence_events"] == 1
    storage.close()
