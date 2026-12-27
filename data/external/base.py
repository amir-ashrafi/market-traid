"""Pluggable interface for EXTERNAL REFERENCE data sources.

Everything produced by these adapters is "external reference — NOT LBank data".
They must degrade gracefully: any failure returns/raises and the caller flips
the system to core mode. Unofficial endpoints are forbidden here; only the
official public, read-only, key-free REST APIs are used.

Resilience (rate limiter, backoff + Retry-After, circuit breaker) is the
shared implementation in data/resilience.py, wired into every adapter.
"""
from __future__ import annotations

import abc
from typing import Optional, Protocol, Sequence

import httpx

from config.settings import Settings
from data.models import (ExtFundingPoint, ExtOIPoint, ExtPriceQuote,
                         MappingRecord)
from data.resilience import (  # noqa: F401  (re-exported for compatibility)
    CircuitOpenError,
    ResilientHttpClient,
    RetryPolicy,
    is_retryable_status,
    make_http_client,
)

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
        self.last_error: Optional[str] = None

    def _resilient(self, base_url: str, min_interval_s: float,
                   transport: Optional[httpx.AsyncBaseTransport],
                   clock=None, sleep=None, rng=None) -> ResilientHttpClient:
        return ResilientHttpClient(
            self.settings, self.name,
            make_http_client(self.settings, base_url, transport),
            min_interval_s=min_interval_s,
            clock=clock, sleep=sleep, rng=rng,
            client_factory=lambda: make_http_client(
                self.settings, base_url, transport),
        )

    @abc.abstractmethod
    async def fetch_oi_history(
        self, ext_symbol: str, interval: str, limit: int
    ) -> list[ExtOIPoint]:
        """OI history, oldest->newest. interval is adapter-specific."""

    @abc.abstractmethod
    async def fetch_latest_oi_funding_prices(
        self, ext_symbols: Sequence[str]
    ) -> tuple[dict[str, ExtOIPoint], dict[str, ExtFundingPoint],
               dict[str, ExtPriceQuote]]:
        """Current OI + funding + price quote per symbol. Bulk endpoints
        are used wherever the API allows (S2.1); the quote carries an
        explicit price_type ('last' | 'mark') for like-for-like checks."""

    @abc.abstractmethod
    async def fetch_price_universe(self) -> dict[str, ExtPriceQuote]:
        """Bulk price quotes for the whole listed universe (one request),
        used to build/refresh the symbol mapping. External reference —
        NOT LBank data."""

    async def aclose(self) -> None:  # pragma: no cover - default no-op
        return None


def mapping_coverage(records: Sequence[MappingRecord]) -> float:
    """Fraction of LBank symbols mapped per exchange. 0.0 if no records."""
    if not records:
        return 0.0
    mapped = sum(1 for r in records if r.status == "mapped")
    return mapped / len(records)
