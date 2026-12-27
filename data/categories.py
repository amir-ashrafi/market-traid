"""Symbol category tagging: crypto vs tokenized-stock vs tokenized-commodity.

LBank lists tokenized equities (AAPLUSDT, NVDAUSDT, ...) and commodities
(SILVERUSDT, GOLDUSDT, ...). Reports tag symbols so pump/dump analytics are
never compared across asset classes blindly.

The built-in lists are best-effort; operators can correct any symbol via
CATEGORY_OVERRIDES="BASE=crypto|stock|commodity,..." (config/settings.py),
which always wins over the built-in lists. Note GAS is a crypto token
(Neo Gas), not natural gas — natural gas is NATGAS (S2.1 review fix).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Mapping, Optional, Union

from data.external.mapping import normalize_symbol

STOCK_BASES = frozenset({
    "AAPL", "NVDA", "TSLA", "GOOG", "GOOGL", "AMZN", "META", "MSFT", "NFLX",
    "AMD", "INTC", "COIN", "MSTR", "PLTR", "SPY", "QQQ", "XLI", "BA", "DIS",
    "JPM", "BAC", "V", "MA", "KO", "PEP", "WMT", "XOM", "CVX", "PFE", "MRNA",
    # verified from the real instrument/marketData samples (Nov 15 2026)
    "SNDK", "SKHYNIX", "KORU", "VLO", "SLX",
})

COMMODITY_BASES = frozenset({
    "SILVER", "GOLD", "XAG", "XAU", "OIL", "BRENT", "WTI", "NATGAS",
    "PLATINUM", "PALLADIUM", "COPPER", "WHEAT", "CORN", "SOYBEAN", "COFFEE",
    "SUGAR", "COCOA", "COTTON",
})

CRYPTO = "crypto"
STOCK = "stock"
COMMODITY = "commodity"
CATEGORIES = (CRYPTO, STOCK, COMMODITY)


@lru_cache(maxsize=16)
def _parse_overrides(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        base, sep, cat = part.partition("=")
        base, cat = base.strip().upper(), cat.strip().lower()
        if sep and base and cat in CATEGORIES:
            out[base] = cat
    return out


def classify(
    symbol: str,
    overrides: Optional[Union[str, Mapping[str, str]]] = None,
) -> str:
    """Category for a symbol. ``overrides`` is the raw CATEGORY_OVERRIDES
    string (or an already-parsed mapping); it wins over the built-in
    lists. Multiplier prefixes are normalized first (1000PEPE -> PEPE)."""
    base, _mult = normalize_symbol(symbol)
    if overrides:
        parsed = (_parse_overrides(overrides)
                  if isinstance(overrides, str) else overrides)
        hit = parsed.get(base)
        if hit in CATEGORIES:
            return hit
    if base in STOCK_BASES:
        return STOCK
    if base in COMMODITY_BASES:
        return COMMODITY
    return CRYPTO
