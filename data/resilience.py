"""Shared HTTP resilience for every production client (S2.0).

One implementation used by the LBank client and the external reference
adapters, so the documented behaviour is the behaviour that actually runs:

- sequential rate limiting (``RateLimiter``): requests through one limiter
  never overlap and start at least ``min_interval_s`` apart;
- exponential backoff with jitter on retryable statuses (403/429/5xx) and
  transport errors, honouring ``Retry-After`` as a floor;
- circuit breaker: after ``circuit_breaker_threshold`` consecutive 403s the
  breaker opens for ``circuit_breaker_pause_s``; calls fail fast with
  :class:`CircuitOpenError` (no request is sent). After the pause a single
  half-open probe is allowed; success closes the breaker, another failure
  re-opens it.

Clock and sleep are injectable so offline tests can drive the policy
deterministically with mock transports. No live calls happen here.

Stale-connection self-healing: live incidents showed the process alive
but every request ReadTimeout-ing for 9-13 minutes while the endpoint
answered a fresh client in <1s (stale proxy/server keep-alive pool);
only a restart fixed it. So after
``settings.http_client_recycle_after_failures`` consecutive transport
failures the underlying httpx client (and its pool) is recreated
in-process, idle keep-alives expire quickly, and every attempt has a
hard deadline. The sequential lock is held per attempt only — never
across a backoff sleep — so one loop's retries cannot stall the other.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Awaitable, Callable, Optional

import httpx

from config.settings import Settings

RETRYABLE_HTTP = frozenset({403, 429, 500, 502, 503, 504})

ClockFn = Callable[[], float]          # monotonic seconds
SleepFn = Callable[[float], Awaitable[None]]
WallClockMsFn = Callable[[], int]      # epoch milliseconds
ClientFactory = Callable[[], httpx.AsyncClient]

log = logging.getLogger(__name__)


def make_http_client(settings: Settings, base_url: str,
                     transport: Optional[httpx.AsyncBaseTransport] = None,
                     ) -> httpx.AsyncClient:
    """The one way production clients are built: bounded per-phase
    timeouts and a tiny pool (requests are sequential by design) whose
    idle keep-alives expire instead of going silently stale."""
    return httpx.AsyncClient(
        base_url=base_url,
        transport=transport,
        timeout=httpx.Timeout(
            connect=settings.http_connect_timeout_s,
            read=settings.http_timeout_s,
            write=settings.http_timeout_s,
            pool=settings.http_connect_timeout_s,
        ),
        limits=httpx.Limits(
            max_connections=2,
            max_keepalive_connections=1,
            keepalive_expiry=settings.http_keepalive_expiry_s,
        ),
    )


def _wall_now_ms() -> int:
    return int(time.time() * 1000)


def is_retryable_status(status: int) -> bool:
    return status in RETRYABLE_HTTP


def jitter_backoff(
    attempt: int, base_s: float, max_s: float, jitter_frac: float,
    rng: random.Random,
) -> float:
    """Exponential backoff with multiplicative jitter. attempt starts at 0."""
    raw = min(max_s, base_s * (2 ** attempt))
    return raw * (1.0 - jitter_frac + 2 * jitter_frac * rng.random())


def parse_retry_after(value: Optional[str],
                      now_epoch_s: Optional[float] = None) -> Optional[float]:
    """Parse a Retry-After header (delta-seconds or HTTP-date) to seconds.

    Returns None when absent/unparseable; negative results clamp to 0."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    now = datetime.fromtimestamp(
        time.time() if now_epoch_s is None else now_epoch_s, tz=timezone.utc)
    return max(0.0, (when - now).total_seconds())


class CircuitOpenError(RuntimeError):
    """Raised instead of sending a request while the breaker is open."""

    def __init__(self, source: str, seconds_remaining: float) -> None:
        super().__init__(
            f"circuit breaker open for {source}: "
            f"{seconds_remaining:.0f}s remaining, request not sent")
        self.source = source
        self.seconds_remaining = seconds_remaining


class RetryPolicy:
    """Backoff + circuit-breaker state for one source.

    Backwards-compatible with the original policy in data/external/base.py
    (record_403/is_open/seconds_remaining/next_delay/record_success), plus
    half-open probing and generic failure recording."""

    def __init__(self, settings: Settings, source: str, rng=None,
                 clock: Optional[ClockFn] = None) -> None:
        self.settings = settings
        self.source = source
        self._rng = rng or random.Random()
        self._clock: ClockFn = clock or time.monotonic
        self.consecutive_403 = 0
        self.open_until = 0.0
        self.last_error: Optional[str] = None
        self._half_open_probe = False

    def _now(self, override: Optional[float]) -> float:
        return override if override is not None else self._clock()

    def is_open(self, now: Optional[float] = None) -> bool:
        return self._now(now) < self.open_until

    def seconds_remaining(self, now: Optional[float] = None) -> float:
        return max(0.0, self.open_until - self._now(now))

    def try_acquire(self, now: Optional[float] = None) -> bool:
        """May a request be sent now? After the pause exactly one half-open
        probe is admitted; further calls fail fast until it resolves."""
        now = self._now(now)
        if now < self.open_until:
            return False
        if self.open_until > 0.0:
            # pause elapsed -> half-open: admit a single probe
            if self._half_open_probe:
                return False
            self._half_open_probe = True
        return True

    def record_403(self, now: Optional[float] = None) -> bool:
        """Returns True if the breaker just opened (or re-opened)."""
        self.last_error = "403"
        if self._half_open_probe:
            return self._open(now)
        self.consecutive_403 += 1
        if self.consecutive_403 >= self.settings.circuit_breaker_threshold:
            return self._open(now)
        return False

    def record_failure(self, status: Optional[int] = None,
                       now: Optional[float] = None) -> bool:
        """Record a non-403 failure. Only a failed half-open probe re-opens
        the breaker; ordinary 429/5xx/transport errors just back off."""
        self.last_error = f"http {status}" if status else "transport error"
        if self._half_open_probe:
            return self._open(now)
        return False

    def _open(self, now: Optional[float]) -> bool:
        self.open_until = self._now(now) + self.settings.circuit_breaker_pause_s
        self.consecutive_403 = 0
        self._half_open_probe = False
        return True

    def record_success(self) -> None:
        self.consecutive_403 = 0
        self.last_error = None
        self.open_until = 0.0
        self._half_open_probe = False

    def next_delay(self, attempt: int, now: Optional[float] = None,
                   retry_after_s: Optional[float] = None) -> float:
        delay = jitter_backoff(
            attempt,
            self.settings.backoff_base_s,
            self.settings.backoff_max_s,
            self.settings.backoff_jitter_frac,
            self._rng,
        )
        if retry_after_s is not None:
            # Retry-After is a floor set by the server; honour it even when
            # it exceeds the local backoff cap (bounded to 1h for sanity).
            delay = max(delay, min(retry_after_s, 3600.0))
        return delay


class RateLimiter:
    """Sequential pacing: one request at a time, starts spaced by
    ``min_interval_s``. The lock is held only while pacing, not during the
    request itself; callers that need strict sequentiality hold their own
    lock around limiter+request (see ResilientHttpClient)."""

    def __init__(self, min_interval_s: float,
                 clock: Optional[ClockFn] = None,
                 sleep: Optional[SleepFn] = None) -> None:
        self.min_interval_s = max(0.0, min_interval_s)
        self._clock: ClockFn = clock or time.monotonic
        self._sleep: SleepFn = sleep or asyncio.sleep
        self._lock = asyncio.Lock()
        self._last_start: Optional[float] = None

    async def acquire(self) -> None:
        async with self._lock:
            now = self._clock()
            if self._last_start is not None and self.min_interval_s > 0:
                wait = self.min_interval_s - (now - self._last_start)
                if wait > 0:
                    await self._sleep(wait)
                    now = self._clock()
            self._last_start = now


class ResilientHttpClient:
    """httpx wrapper: limiter + retry/backoff/Retry-After + circuit breaker.

    Requests through one instance are sequential while in flight (a lock
    spans pacing and the request itself), which is what the conservative
    1 req/s mandate requires; the lock is released during backoff sleeps
    so a retrying market cycle cannot stall the book loop (or vice versa).
    ``last_request_ts_ms`` / ``last_recv_ts_ms`` expose wall-clock timing
    of the most recent attempt so callers can stamp data with receive
    time instead of request-start time (no look-ahead).

    ``client_factory`` enables stale-pool self-healing: after
    ``settings.http_client_recycle_after_failures`` consecutive transport
    failures the client is recreated (old pool closed) and the counter
    resets; any HTTP response also resets it. Without a factory the
    counter still tracks but nothing is recreated.
    """

    def __init__(self, settings: Settings, source: str,
                 client: httpx.AsyncClient,
                 min_interval_s: float,
                 clock: Optional[ClockFn] = None,
                 sleep: Optional[SleepFn] = None,
                 wall_clock_ms: Optional[WallClockMsFn] = None,
                 rng=None,
                 client_factory: Optional[ClientFactory] = None) -> None:
        self.settings = settings
        self.source = source
        self._client = client
        self._client_factory = client_factory
        self.policy = RetryPolicy(settings, source, rng=rng, clock=clock)
        self.limiter = RateLimiter(min_interval_s, clock=clock, sleep=sleep)
        self._sleep: SleepFn = sleep or asyncio.sleep
        self._wall_ms: WallClockMsFn = wall_clock_ms or _wall_now_ms
        self.max_retries = settings.http_max_retries
        self._lock = asyncio.Lock()
        self.last_request_ts_ms: Optional[int] = None
        self.last_recv_ts_ms: Optional[int] = None
        self.consecutive_transport_failures = 0
        self.client_recycles = 0

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _recycle_client(self, reason: str) -> None:
        """Swap in a fresh client/pool; caller holds the attempt lock, so
        no request is in flight on the old client."""
        if self._client_factory is None:
            return
        old = self._client
        self._client = self._client_factory()
        self.consecutive_transport_failures = 0
        self.client_recycles += 1
        log.warning(
            "%s: recreated HTTP client after %s (recycle #%d); "
            "stale connection pool discarded",
            self.source, reason, self.client_recycles)
        try:
            await old.aclose()
        except Exception:  # noqa: BLE001 - old pool is being discarded
            pass

    async def get(self, path: str, params: Optional[dict] = None) -> httpx.Response:
        """GET with resilience. Returns the final response for non-retryable
        statuses and for retryable statuses after retries are exhausted
        (callers raise_for_status). Raises CircuitOpenError without sending
        a request while the breaker is open, and re-raises transport errors
        after retries are exhausted."""
        attempt = 0
        while True:
            delay: Optional[float] = None
            async with self._lock:
                if not self.policy.try_acquire():
                    raise CircuitOpenError(
                        self.source, self.policy.seconds_remaining())
                await self.limiter.acquire()
                self.last_request_ts_ms = self._wall_ms()
                try:
                    # Hard whole-attempt deadline on top of httpx's
                    # per-phase timeouts: a trickling/stale connection
                    # cannot block the cycle beyond connect+timeout.
                    resp = await asyncio.wait_for(
                        self._client.get(path, params=params or {}),
                        timeout=(self.settings.http_connect_timeout_s
                                 + self.settings.http_timeout_s))
                except (httpx.TransportError, asyncio.TimeoutError) as exc:
                    self.last_recv_ts_ms = self._wall_ms()
                    self.consecutive_transport_failures += 1
                    opened = self.policy.record_failure(None)
                    threshold = (
                        self.settings.http_client_recycle_after_failures)
                    if threshold > 0 and (
                            self.consecutive_transport_failures >= threshold):
                        await self._recycle_client(
                            f"{self.consecutive_transport_failures} "
                            f"consecutive transport failures "
                            f"({type(exc).__name__})")
                    if opened or attempt >= self.max_retries:
                        raise
                    delay = self.policy.next_delay(attempt)
                else:
                    self.last_recv_ts_ms = self._wall_ms()
                    # Any HTTP response proves the connection works.
                    self.consecutive_transport_failures = 0
                    if resp.status_code < 400:
                        self.policy.record_success()
                        return resp
                    if not is_retryable_status(resp.status_code):
                        # e.g. 400/404: not a resilience event; caller
                        # handles it. A half-open probe that gets a
                        # definitive non-retryable answer proves
                        # reachability, so close the breaker.
                        self.policy.record_success()
                        return resp
                    if resp.status_code == 403:
                        opened = self.policy.record_403()
                    else:
                        opened = self.policy.record_failure(resp.status_code)
                    if opened or attempt >= self.max_retries:
                        return resp
                    retry_after = parse_retry_after(
                        resp.headers.get("Retry-After"))
                    delay = self.policy.next_delay(
                        attempt, retry_after_s=retry_after)
            # Backoff WITHOUT the lock: the other loop may use the client
            # (and the limiter still paces starts) while this one waits.
            await self._sleep(delay)
            attempt += 1
