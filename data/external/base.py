"""Pluggable interface for EXTERNAL REFERENCE data sources.

Everything produced by these adapters is "external reference — NOT LBank data".
They must degrade gracefully: any failure returns/raises and the caller flips
the system to core mode. Unofficial endpoints are forbidden here; only the
official public, read-only, key-free REST APIs are used.
"""
from __future__ import annotations

import abc
import time
from typing import Optional, Protocol, Sequence

import httpx

from config.settings import Settings
from data.models import ExtFundingPoint, ExtOIPoint, MappingRecord

EXTERNAL_LABEL = "external reference — NOT LBank data"


class SupportsFailure(Protocol):
    def last_error(self) -> Optional[str]: ...


class ExternalSource(abc.ABC):
    """One external exchange adapter. Offline-testable via injected transport."""

    name: str = "external"
    rate_limit_s: float = 1.0

    def __init__(self, settings: Settings,
                 transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        self.settings = settings
        self.transport = transport

    @abc.abstractmethod
    async def fetch_oi_history(
        self, ext_symbol: str, interval: str, limit: int
    ) -> list[ExtOIPoint]:
        """OI history, oldest->newest. interval is adapter-specific."""

    @abc.abstractmethod
    async def fetch_latest_oi_funding_prices(
        self, ext_symbols: Sequence[str]
    ) -> tuple[dict[str, ExtOIPoint], dict[str, ExtFundingPoint], dict[str, float]]:
        """Current OI + funding + last/mark price per symbol (batched when the
        API allows)."""

    async def aclose(self) -> None:  # pragma: no cover - default no-op
        return None


class RetryPolicy:
    """Shared resilience: backoff with jitter on 403/429/5xx,
    circuit breaker pauses `pause_s` after `threshold` consecutive 403s."""

    def __init__(self, settings: Settings, source: str, rng=None) -> None:
        import random

        self.settings = settings
        self.source = source
        self._rng = rng or random.Random()
        self.consecutive_403 = 0
        self.open_until = 0.0
        self.last_error: Optional[str] = None

    def is_open(self, now: Optional[float] = None) -> bool:
        now = self._now(now)
        return now < self.open_until

    def seconds_remaining(self, now: Optional[float] = None) -> float:
        now = self._now(now)
        return max(0.0, self.open_until - now)

    def record_403(self, now: Optional[float] = None) -> bool:
        """Returns True if the breaker just opened."""
        self.consecutive_403 += 1
        self.last_error = "403"
        if self.consecutive_403 >= self.settings.circuit_breaker_threshold:
            self.open_until = self._now(now) + self.settings.circuit_breaker_pause_s
            self.consecutive_403 = 0
            return True
        return False

    def record_success(self) -> None:
        self.consecutive_403 = 0
        self.last_error = None

    def next_delay(self, attempt: int, now: Optional[float] = None) -> float:
        from data.lbank_client import jitter_backoff

        return jitter_backoff(
            attempt,
            self.settings.backoff_base_s,
            self.settings.backoff_max_s,
            self.settings.backoff_jitter_frac,
            self._rng,
        )

    def _now(self, override: Optional[float]) -> float:
        return override if override is not None else time.monotonic()


def is_retryable_status(status: int) -> bool:
    return status in (403, 429, 500, 502, 503, 504)


def mapping_coverage(records: Sequence[MappingRecord]) -> float:
    """Fraction of LBank symbols mapped per exchange. 0.0 if no records."""
    if not records:
        return 0.0
    mapped = sum(1 for r in records if r.status == "mapped")
    return mapped / len(records)
