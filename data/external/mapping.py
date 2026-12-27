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
from data.models import ExtPriceQuote, MappingRecord, SymbolInfo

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
# Pure power-of-ten contract prefixes of any size: 100PEPE, 1000PEPE,
# 10000SATS, 1000000MOG (the S2.1 review case: previously parsed as base
# "00MOG"). At least two zeros so bases that merely start with a digit
# (e.g. 1INCH) are never stripped.
_POWER_OF_TEN_PREFIX = re.compile(r"^(10{2,})([A-Z].*)$")


def normalize_symbol(symbol: str) -> tuple[str, float]:
    """Returns (base_asset, contract_multiplier). Works for LBank and
    external symbols alike: 'BTCUSDT'->('BTC',1), '1000PEPEUSDT'->('PEPE',1000),
    '1MSHIBUSDT'->('SHIB',1e6)."""
    s = symbol.upper().strip()
    for quote in ("USDT", "USD", "PERP", "_USDT", "_USD"):
        if s.endswith(quote) and len(s) > len(quote):
            s = s[: -len(quote)]
            break
    m = _POWER_OF_TEN_PREFIX.match(s)
    if m:
        return m.group(2), float(m.group(1))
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
        ext_price_type: Optional[str] = None,
    ) -> MappingRecord:
        base, mult_lb = normalize_symbol(lbank.symbol)
        if _INVERSE_MARKS.search(base) or lbank.base.upper() in {"USD", "USDC"}:
            return MappingRecord(
                lbank_symbol=lbank.symbol, exchange=exchange, status=UNMAPPED,
                base=base, multiplier=mult_lb, lbank_multiplier=mult_lb,
                reason="inverse_or_quanto_style",
            )
        if not ext_symbol:
            return MappingRecord(
                lbank_symbol=lbank.symbol, exchange=exchange, status=UNMAPPED,
                base=base, multiplier=mult_lb, lbank_multiplier=mult_lb,
                reason="no_external_candidate",
            )
        ext_base, mult_ext = normalize_symbol(ext_symbol)
        if ext_base != base:
            return MappingRecord(
                lbank_symbol=lbank.symbol, exchange=exchange, status=UNMAPPED,
                ext_symbol=ext_symbol, base=base, multiplier=mult_ext,
                lbank_multiplier=mult_lb, ext_price_type=ext_price_type,
                reason="base_mismatch",
            )
        if lbank_price is None or ext_price is None or ext_price <= 0 or mult_lb <= 0 \
                or mult_ext <= 0:
            return MappingRecord(
                lbank_symbol=lbank.symbol, exchange=exchange, status=UNMAPPED,
                ext_symbol=ext_symbol, base=base, multiplier=mult_ext,
                lbank_multiplier=mult_lb, ext_price_type=ext_price_type,
                reason="missing_price",
            )
        lb_unit = lbank_price / mult_lb
        ext_unit = ext_price / mult_ext
        pct = abs(lb_unit - ext_unit) / ext_unit
        if pct > self.settings.mapping_price_tolerance:
            return MappingRecord(
                lbank_symbol=lbank.symbol, exchange=exchange, status=UNMAPPED,
                ext_symbol=ext_symbol, base=base, multiplier=mult_ext,
                lbank_multiplier=mult_lb, ext_price_type=ext_price_type,
                price_check_pct=pct, reason="price_check_failed",
            )
        return MappingRecord(
            lbank_symbol=lbank.symbol, exchange=exchange, status=MAPPED,
            ext_symbol=ext_symbol, base=base, multiplier=mult_ext,
            lbank_multiplier=mult_lb, ext_price_type=ext_price_type,
            price_check_pct=pct,
        )

    def map_all(
        self,
        lbank_symbols: list[SymbolInfo],
        lbank_prices: dict[str, float],
        ext_prices: dict[str, dict[str, "float | ExtPriceQuote"]],
        lbank_mark_prices: Optional[dict[str, float]] = None,
    ) -> list[MappingRecord]:
        """One record per (exchange, lbank symbol). Candidates are found by
        normalized base-asset match; the price check verifies the pair
        like-for-like (external 'mark' quotes compare against LBank marked
        price, 'last' quotes against LBank last price).

        Multiple candidates (e.g. 1000PEPE and 1MPEPE for PEPE) are
        disambiguated deterministically: an exact raw-symbol match wins,
        otherwise the single candidate passing the price check wins; if
        several pass, the pair is ambiguous -> unmapped with reason."""
        records: list[MappingRecord] = []
        for exchange, prices in ext_prices.items():
            # index ext symbols by normalized base
            by_base: dict[str, list[tuple[str, float, Optional[str]]]] = {}
            for raw_ext, quote in prices.items():
                if isinstance(quote, ExtPriceQuote):
                    price, price_type = quote.price, quote.price_type
                else:
                    price, price_type = float(quote), None
                base, _mult = normalize_symbol(raw_ext)
                by_base.setdefault(base, []).append((raw_ext, price, price_type))
            for sym in lbank_symbols:
                base, mult_lb = normalize_symbol(sym.symbol)
                candidates = by_base.get(base, [])
                if not candidates:
                    records.append(MappingRecord(
                        lbank_symbol=sym.symbol, exchange=exchange, status=UNMAPPED,
                        base=base, multiplier=mult_lb,
                        lbank_multiplier=mult_lb,
                        reason="no_external_candidate"))
                    continue
                evaluated = []
                for ext_symbol, ext_price, price_type in candidates:
                    if price_type == "mark" and lbank_mark_prices is not None:
                        lb_price = lbank_mark_prices.get(sym.symbol)
                    else:
                        lb_price = lbank_prices.get(sym.symbol)
                    evaluated.append(self.map_one(
                        sym, ext_symbol, ext_price, lb_price, exchange,
                        ext_price_type=price_type))
                mapped = [r for r in evaluated if r.status == MAPPED]
                if len(mapped) == 1:
                    records.append(mapped[0])
                elif len(mapped) > 1:
                    exact = [r for r in mapped
                             if r.ext_symbol == sym.symbol]
                    if len(exact) == 1:
                        records.append(exact[0])
                    else:
                        records.append(MappingRecord(
                            lbank_symbol=sym.symbol, exchange=exchange,
                            status=UNMAPPED, base=base,
                            lbank_multiplier=mult_lb,
                            reason="ambiguous_candidates:"
                            + ",".join(r.ext_symbol or "" for r in mapped)))
                elif len(evaluated) == 1:
                    records.append(evaluated[0])
                else:
                    # none passed: keep the closest price check for audit
                    evaluated.sort(
                        key=lambda r: (r.price_check_pct is None,
                                       r.price_check_pct or 0.0))
                    records.append(evaluated[0])
        return records
