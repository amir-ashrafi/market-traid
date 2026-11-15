"""Sustained price-divergence tracker between LBank and external reference.

Flags a symbol when |p_lbank - p_ext| / p_ext >= threshold (default 1%)
persistently for >= sustain window (default 60s). Configurable in settings.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class DivergenceEvent:
    symbol_lbank: str
    exchange: str
    pct: float
    sustained_s: float
    detected_ts_ms: int


class DivergenceTracker:
    def __init__(self, threshold: float, sustain_s: float,
                 clock: Optional[time.Clock] = None) -> None:
        self.threshold = threshold
        self.sustain_s = sustain_s
        self._clock = clock or time.monotonic
        self._window: dict[tuple[str, str], list[tuple[float, float]]] = {}

    def observe(
        self, symbol_lbank: str, exchange: str,
        lbank_price: Optional[float], ext_price: Optional[float],
    ) -> Optional[DivergenceEvent]:
        if lbank_price is None or ext_price is None or ext_price <= 0:
            return None
        pct = abs(lbank_price - ext_price) / ext_price
        now = self._clock()
        key = (symbol_lbank, exchange)
        window = self._window.setdefault(key, [])
        if pct >= self.threshold:
            window.append((now, pct))
        else:
            window.clear()
            return None
        first_ts = window[0][0]
        sustained = now - first_ts
        if sustained >= self.sustain_s:
            event = DivergenceEvent(
                symbol_lbank=symbol_lbank, exchange=exchange,
                pct=max(p for _, p in window), sustained_s=sustained,
                detected_ts_ms=int(time.time() * 1000),
            )
            window.clear()
            return event
        return None
