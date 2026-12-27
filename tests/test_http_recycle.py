"""Stale-connection self-healing tests — fully offline (mock transports).

Live evidence: collector alive but every request ReadTimeouts for
9-13 minutes while a fresh client gets 200 in <1s (stale keep-alive
pool); watchdog restart fixed it instantly. The client must now heal
itself: recycle the pool after N consecutive transport failures, bound
every attempt, and never let one loop's backoff stall the other.
"""
from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from config.settings import Settings
from data.resilience import ResilientHttpClient, make_http_client


def run(coro):
    return asyncio.run(coro)


def settings(**kw) -> Settings:
    base = dict(min_request_interval_s=0.0, backoff_base_s=0.01,
                backoff_max_s=0.05, backoff_jitter_frac=0.0,
                http_max_retries=3)
    base.update(kw)
    return Settings(**base)


async def no_sleep(_s: float) -> None:
    return None


def timeout_exc(request: httpx.Request) -> httpx.ReadTimeout:
    return httpx.ReadTimeout("stale connection", request=request)


def test_recycles_pool_after_consecutive_timeouts_then_succeeds():
    """First pool always times out; after 3 consecutive failures the
    client is recreated and the retry on the fresh pool succeeds —
    no process restart needed."""
    s = settings()  # recycle threshold default 3, retries 3
    pools = {"created": 0}

    def factory() -> httpx.AsyncClient:
        pools["created"] += 1
        if pools["created"] == 1:
            def stale(request):
                raise timeout_exc(request)
            transport = httpx.MockTransport(stale)
        else:
            transport = httpx.MockTransport(
                lambda request: httpx.Response(200, json={"ok": True}))
        return make_http_client(s, "https://example.test", transport)

    async def scenario():
        client = ResilientHttpClient(
            s, "test", factory(), min_interval_s=0.0, sleep=no_sleep,
            client_factory=factory)
        resp = await client.get("/x")
        assert resp.status_code == 200
        assert client.client_recycles == 1
        assert pools["created"] == 2
        assert client.consecutive_transport_failures == 0
        await client.aclose()

    run(scenario())


def test_failure_counter_resets_on_success_no_recycle():
    """fail, fail, success, fail, fail, success: never 3 in a row, so
    the pool is never recycled."""
    s = settings(http_max_retries=0)
    outcomes = [False, False, True, False, False, True]
    calls = {"n": 0}

    def handler(request):
        ok = outcomes[calls["n"]]
        calls["n"] += 1
        if not ok:
            raise timeout_exc(request)
        return httpx.Response(200, json={"ok": True})

    async def scenario():
        client = ResilientHttpClient(
            s, "test",
            make_http_client(s, "https://example.test",
                             httpx.MockTransport(handler)),
            min_interval_s=0.0, sleep=no_sleep,
            client_factory=lambda: make_http_client(
                s, "https://example.test", httpx.MockTransport(handler)))
        for ok in outcomes:
            if ok:
                assert (await client.get("/x")).status_code == 200
                assert client.consecutive_transport_failures == 0
            else:
                with pytest.raises(httpx.ReadTimeout):
                    await client.get("/x")
        assert client.client_recycles == 0
        await client.aclose()

    run(scenario())


def test_http_error_response_resets_counter():
    """Any HTTP response (even 500) proves the connection works."""
    s = settings(http_max_retries=0)
    outcomes = ["timeout", "timeout", 500, "timeout", "timeout", 200]
    calls = {"n": 0}

    def handler(request):
        item = outcomes[calls["n"]]
        calls["n"] += 1
        if item == "timeout":
            raise timeout_exc(request)
        return httpx.Response(item, json={})

    async def scenario():
        client = ResilientHttpClient(
            s, "test",
            make_http_client(s, "https://example.test",
                             httpx.MockTransport(handler)),
            min_interval_s=0.0, sleep=no_sleep,
            client_factory=lambda: make_http_client(
                s, "https://example.test", httpx.MockTransport(handler)))
        for item in outcomes:
            if item == "timeout":
                with pytest.raises(httpx.ReadTimeout):
                    await client.get("/x")
            else:
                assert (await client.get("/x")).status_code == item
        assert client.client_recycles == 0
        await client.aclose()

    run(scenario())


def test_recycle_threshold_configurable_and_disableable():
    s = settings(http_max_retries=5,
                 http_client_recycle_after_failures=2)

    def stale(request):
        raise timeout_exc(request)

    async def scenario():
        client = ResilientHttpClient(
            s, "test",
            make_http_client(s, "https://example.test",
                             httpx.MockTransport(stale)),
            min_interval_s=0.0, sleep=no_sleep,
            client_factory=lambda: make_http_client(
                s, "https://example.test", httpx.MockTransport(stale)))
        with pytest.raises(httpx.ReadTimeout):
            await client.get("/x")
        # 6 attempts, recycle every 2 consecutive failures
        assert client.client_recycles == 3
        await client.aclose()

        s_off = settings(http_max_retries=2,
                         http_client_recycle_after_failures=0)
        client = ResilientHttpClient(
            s_off, "test",
            make_http_client(s_off, "https://example.test",
                             httpx.MockTransport(stale)),
            min_interval_s=0.0, sleep=no_sleep,
            client_factory=lambda: make_http_client(
                s_off, "https://example.test",
                httpx.MockTransport(stale)))
        with pytest.raises(httpx.ReadTimeout):
            await client.get("/x")
        assert client.client_recycles == 0
        assert client.consecutive_transport_failures == 3
        await client.aclose()

    run(scenario())


def test_attempt_has_hard_deadline():
    """A handler that hangs far beyond the deadline is cut off in
    ~connect+timeout, not minutes."""
    s = settings(http_max_retries=0, http_timeout_s=0.05,
                 http_connect_timeout_s=0.05)

    async def hang(request):
        await asyncio.sleep(30)
        return httpx.Response(200)

    async def scenario():
        client = ResilientHttpClient(
            s, "test",
            make_http_client(s, "https://example.test",
                             httpx.MockTransport(hang)),
            min_interval_s=0.0, sleep=no_sleep)
        started = time.monotonic()
        with pytest.raises((asyncio.TimeoutError, httpx.TimeoutException)):
            await client.get("/x")
        assert time.monotonic() - started < 2.0
        await client.aclose()

    run(scenario())


def test_backoff_does_not_stall_other_loop():
    """While one get() is in backoff sleep, a concurrent get() (the
    other collector loop) must proceed immediately."""
    s = settings(http_max_retries=1)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if request.url.path == "/flaky" and calls["n"] == 1:
            raise timeout_exc(request)
        return httpx.Response(200, json={"ok": True})

    async def scenario():
        backoff_entered = asyncio.Event()
        release_backoff = asyncio.Event()

        async def blocking_sleep(_s: float) -> None:
            backoff_entered.set()
            await release_backoff.wait()

        client = ResilientHttpClient(
            s, "test",
            make_http_client(s, "https://example.test",
                             httpx.MockTransport(handler)),
            min_interval_s=0.0, sleep=blocking_sleep)
        flaky = asyncio.create_task(client.get("/flaky"))
        await asyncio.wait_for(backoff_entered.wait(), timeout=2)
        # Other loop's request completes during the backoff.
        resp = await asyncio.wait_for(client.get("/book"), timeout=2)
        assert resp.status_code == 200
        assert not flaky.done()
        release_backoff.set()
        assert (await asyncio.wait_for(flaky, timeout=2)).status_code == 200
        await client.aclose()

    run(scenario())


def test_settings_defaults_and_validation():
    s = Settings()
    assert s.http_timeout_s == 10.0
    assert s.http_connect_timeout_s == 5.0
    assert s.http_client_recycle_after_failures == 3
    assert s.http_keepalive_expiry_s == 30.0
    with pytest.raises(ValueError):
        Settings(http_timeout_s=0)
    with pytest.raises(ValueError):
        Settings(http_connect_timeout_s=-1)
    with pytest.raises(ValueError):
        Settings(http_client_recycle_after_failures=-1)
    with pytest.raises(ValueError):
        Settings(http_keepalive_expiry_s=0)
