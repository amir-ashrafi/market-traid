"""Symbol category tagging: crypto vs tokenized-stock vs tokenized-commodity.

LBank lists tokenized equities (AAPLUSDT, NVDAUSDT, ...) and commodities
(SILVERUSDT, GOLDUSDT, ...). Reports tag symbols so pump/dump analytics are
never compared across asset classes blindly.
"""
from __future__ import annotations

from data.external.mapping import normalize_symbol

STOCK_BASES = frozenset({
    "AAPL", "NVDA", "TSLA", "GOOG", "GOOGL", "AMZN", "META", "MSFT", "NFLX",
    "AMD", "INTC", "COIN", "MSTR", "PLTR", "SPY", "QQQ", "XLI", "BA", "DIS",
    "JPM", "BAC", "V", "MA", "KO", "PEP", "WMT", "XOM", "CVX", "PFE", "MRNA",
    # verified from the real instrument/marketData samples (Nov 15 2026)
    "SNDK", "SKHYNIX", "KORU", "VLO", "SLX",
})

COMMODITY_BASES = frozenset({
    "SILVER", "GOLD", "XAG", "XAU", "OIL", "BRENT", "WTI", "NATGAS", "GAS",
    "PLATINUM", "PALLADIUM", "COPPER", "WHEAT", "CORN", "SOYBEAN", "COFFEE",
    "SUGAR", "COCOA", "COTTON",
})

CRYPTO = "crypto"
STOCK = "stock"
COMMODITY = "commodity"


def classify(symbol: str) -> str:
    base, _mult = normalize_symbol(symbol)
    if base in STOCK_BASES:
        return STOCK
    if base in COMMODITY_BASES:
        return COMMODITY
    return CRYPTO
