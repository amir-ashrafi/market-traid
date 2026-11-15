"""LBank symbol -> external perp symbol mapping with contract-multiplier
normalization, price verification, unmapped-reason logging, coverage stats.

Rules (owner-approved defaults):
- normalize base asset: strip quote suffixes (USDT/USD/PERP) and known
  multiplier prefixes (1000, 10000, 1M, ...). Both LBank and external symbols
  use the same prefix convention, so the price check compares PER-BASE-UNIT
  prices: p_lbank / mult_lbank vs p_ext / mult_ext. The recorded multiplier is
  the external symbol's, used to normalize external size (OI) to base units.
- inverse / quanto style symbols -> unmapped with reason.
- price check must be <= tolerance (default 5%, configurable).
- anything uncertain or ambiguous -> unmapped with a logged reason.
"""
from __future__ import annotations

import re
from typing import Optional

from config.settings import Settings
from data.models import MappingRecord, SymbolInfo

UNMAPPED = "unmapped"
MAPPED = "mapped"

# Contract-size multiplier prefixes seen on derivatives venues (lowercase).
_PREFIX_MULTIPLIERS: dict[str, float] = {
    "1000": 1000.0,
    "10000": 10000.0,
    "100": 100.0,
    "1m": 1_000_000.0,   # "1MSHIB" style
    "1b": 1_000_000_000.0,
    "1k": 1000.0,
    "10k": 10000.0,
}

_INVERSE_MARKS = re.compile(r"(INVERSE|COINM|COIN_M)$", re.IGNORECASE)


def normalize_symbol(symbol: str) -> tuple[str, float]:
    """Returns (base_asset, contract_multiplier). Works for LBank and
    external symbols alike: 'BTCUSDT'->('BTC',1), '1000PEPEUSDT'->('PEPE',1000),
    '1MSHIBUSDT'->('SHIB',1e6)."""
    s = symbol.upper().strip()
    for quote in ("USDT", "USD", "PERP", "_USDT", "_USD"):
        if s.endswith(quote) and len(s) > len(quote):
            s = s[: -len(quote)]
            break
    low = s.lower()
    for prefix, mult in sorted(_PREFIX_MULTIPLIERS.items(), key=lambda kv: -len(kv[0])):
        if low.startswith(prefix) and len(s) > len(prefix):
            return s[len(prefix):], mult
    return s, 1.0


class SymbolMapper:
    """Builds and validates the mapping table."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def map_one(
        self,
        lbank: SymbolInfo,
        ext_symbol: str,
        ext_price: Optional[float],
        lbank_price: Optional[float],
        exchange: str,
    ) -> MappingRecord:
        base, mult_lb = normalize_symbol(lbank.symbol)
        if _INVERSE_MARKS.search(base) or lbank.base.upper() in {"USD", "USDC"}:
            return MappingRecord(
                lbank_symbol=lbank.symbol, exchange=exchange, status=UNMAPPED,
                base=base, multiplier=mult_lb, reason="inverse_or_quanto_style",
            )
        if not ext_symbol:
            return MappingRecord(
                lbank_symbol=lbank.symbol, exchange=exchange, status=UNMAPPED,
                base=base, multiplier=mult_lb, reason="no_external_candidate",
            )
        ext_base, mult_ext = normalize_symbol(ext_symbol)
        if ext_base != base:
            return MappingRecord(
                lbank_symbol=lbank.symbol, exchange=exchange, status=UNMAPPED,
                ext_symbol=ext_symbol, base=base, multiplier=mult_ext,
                reason="base_mismatch",
            )
        if lbank_price is None or ext_price is None or ext_price <= 0 or mult_lb <= 0 \
                or mult_ext <= 0:
            return MappingRecord(
                lbank_symbol=lbank.symbol, exchange=exchange, status=UNMAPPED,
                ext_symbol=ext_symbol, base=base, multiplier=mult_ext,
                reason="missing_price",
            )
        lb_unit = lbank_price / mult_lb
        ext_unit = ext_price / mult_ext
        pct = abs(lb_unit - ext_unit) / ext_unit
        if pct > self.settings.mapping_price_tolerance:
            return MappingRecord(
                lbank_symbol=lbank.symbol, exchange=exchange, status=UNMAPPED,
                ext_symbol=ext_symbol, base=base, multiplier=mult_ext,
                price_check_pct=pct, reason="price_check_failed",
            )
        return MappingRecord(
            lbank_symbol=lbank.symbol, exchange=exchange, status=MAPPED,
            ext_symbol=ext_symbol, base=base, multiplier=mult_ext,
            price_check_pct=pct,
        )

    def map_all(
        self,
        lbank_symbols: list[SymbolInfo],
        lbank_prices: dict[str, float],
        ext_prices: dict[str, dict[str, float]],  # exchange -> raw ext symbol -> price
    ) -> list[MappingRecord]:
        """One record per (exchange, lbank symbol). Candidates are found by
        normalized base-asset match; the price check verifies the pair.
        Ambiguous or unverified -> unmapped with reason."""
        records: list[MappingRecord] = []
        for exchange, prices in ext_prices.items():
            # index ext symbols by normalized base
            by_base: dict[str, list[tuple[str, float]]] = {}
            for raw_ext, price in prices.items():
                base, _mult = normalize_symbol(raw_ext)
                by_base.setdefault(base, []).append((raw_ext, price))
            for sym in lbank_symbols:
                base, _ = normalize_symbol(sym.symbol)
                candidates = by_base.get(base, [])
                lb_price = lbank_prices.get(sym.symbol)
                if not candidates:
                    records.append(MappingRecord(
                        lbank_symbol=sym.symbol, exchange=exchange, status=UNMAPPED,
                        base=base, reason="no_external_candidate"))
                    continue
                if len(candidates) > 1:
                    records.append(MappingRecord(
                        lbank_symbol=sym.symbol, exchange=exchange, status=UNMAPPED,
                        base=base,
                        reason=f"ambiguous_candidates:{','.join(c[0] for c in candidates)}"))
                    continue
                ext_symbol, ext_price = candidates[0]
                records.append(self.map_one(
                    sym, ext_symbol, ext_price, lb_price, exchange))
        return records
