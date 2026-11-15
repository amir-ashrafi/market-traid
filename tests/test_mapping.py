from __future__ import annotations

import dataclasses

from config.settings import get_settings
from data.external.mapping import MAPPED, UNMAPPED, SymbolMapper, normalize_symbol
from data.models import SymbolInfo


def sym(name: str, base: str = "") -> SymbolInfo:
    return SymbolInfo(
        symbol=name, base=base or name.replace("USDT", ""),
        price_tick=0.01, volume_tick=0.001, min_order_volume=0.001,
        max_order_volume=100.0, min_order_cost=1.0, max_leverage=200.0,
        price_limit_upper=0.05, price_limit_lower=0.05,
    )


def test_normalize_basic_and_prefixes():
    assert normalize_symbol("BTCUSDT") == ("BTC", 1.0)
    assert normalize_symbol("1000PEPEUSDT") == ("PEPE", 1000.0)
    assert normalize_symbol("1MSHIBUSDT") == ("SHIB", 1_000_000.0)


def test_map_direct_match():
    mapper = SymbolMapper(get_settings())
    rec = mapper.map_one(sym("BTCUSDT"), "BTCUSDT", 64750.0, 64750.10, "bybit")
    assert rec.status == MAPPED
    assert rec.multiplier == 1.0
    assert rec.price_check_pct is not None and rec.price_check_pct < 0.01


def test_map_both_sides_prefixed_1000pepe():
    """LBank 1000PEPEUSDT @0.0000112 vs external 1000PEPEUSDT @0.0000112:
    identical contract conventions -> per-unit prices match -> mapped."""
    mapper = SymbolMapper(get_settings())
    rec = mapper.map_one(sym("1000PEPEUSDT"), "1000PEPEUSDT",
                         0.0000112, 0.0000112, "bybit")
    assert rec.status == MAPPED
    assert rec.multiplier == 1000.0


def test_map_lbank_bare_vs_external_prefixed():
    """LBank PEPEUSDT @1.12e-5 (per unit) vs external 1000PEPEUSDT @0.0112
    (per 1000 units): normalized per-unit prices match -> mapped, and the
    recorded multiplier (1000) normalizes external size to base units."""
    mapper = SymbolMapper(get_settings())
    rec = mapper.map_one(sym("PEPEUSDT"), "1000PEPEUSDT", 0.0112, 0.0000112, "bybit")
    assert rec.status == MAPPED
    assert rec.multiplier == 1000.0


def test_map_price_check_fails():
    mapper = SymbolMapper(get_settings())
    rec = mapper.map_one(sym("BTCUSDT"), "BTCUSDT", 64750.0, 70000.0, "bybit")
    assert rec.status == UNMAPPED
    assert rec.reason == "price_check_failed"


def test_map_no_candidate_and_missing_price():
    mapper = SymbolMapper(get_settings())
    rec = mapper.map_one(sym("SPACE1USDT"), "", None, None, "bybit")
    assert rec.status == UNMAPPED
    assert rec.reason == "no_external_candidate"
    rec2 = mapper.map_one(sym("BTCUSDT"), "BTCUSDT", None, 64750.0, "bybit")
    assert rec2.status == UNMAPPED
    assert rec2.reason == "missing_price"


def test_map_all_coverage():
    mapper = SymbolMapper(get_settings())
    lbank_symbols = [sym("BTCUSDT"), sym("ETHUSDT"), sym("SPACE1USDT")]
    lbank_prices = {"BTCUSDT": 64750.0, "ETHUSDT": 1805.0, "SPACE1USDT": 0.0027}
    ext_prices = {"bybit": {"BTCUSDT": 64750.1, "ETHUSDT": 1804.9}}
    records = mapper.map_all(lbank_symbols, lbank_prices, ext_prices)
    mapped = [r for r in records if r.status == MAPPED]
    unmapped = [r for r in records if r.status == UNMAPPED]
    assert len(mapped) == 2
    assert len(unmapped) == 1
    assert unmapped[0].reason == "no_external_candidate"
    coverage = len(mapped) / len(records)
    assert abs(coverage - 2 / 3) < 1e-9


def test_map_all_matches_prefixed_external_variant():
    mapper = SymbolMapper(get_settings())
    lbank_symbols = [sym("PEPEUSDT")]
    lbank_prices = {"PEPEUSDT": 0.0000112}
    ext_prices = {"bybit": {"1000PEPEUSDT": 0.0112}}
    records = mapper.map_all(lbank_symbols, lbank_prices, ext_prices)
    assert records[0].status == MAPPED
    assert records[0].multiplier == 1000.0


def test_map_all_ambiguous_goes_unmapped():
    mapper = SymbolMapper(get_settings())
    records = mapper.map_all(
        [sym("PEPEUSDT")], {"PEPEUSDT": 0.0000112},
        {"bybit": {"1000PEPEUSDT": 0.0112, "1MPEPEUSDT": 11.2}})
    assert records[0].status == UNMAPPED
    assert records[0].reason.startswith("ambiguous_candidates")


def test_settings_freeze_safety():
    s = get_settings()
    with_dataclasses = dataclasses.replace(s, external_enable=False)
    assert with_dataclasses is not s
