"""S2.0 collector-stabilization tests — fully offline (mock transports).

Covers: shared resilience wiring (limiter/backoff/Retry-After/breaker/
half-open), API error envelopes, request/recv timestamps + legacy marking,
.env parsing/validation, incremental quality checks, SQLite
indexes/VIEWs/pragmas/transactions, book-loop bad-book counting.
"""
from __future__ import annotations

import asyncio
import os
import sqlite3
import time

import httpx
import pytest

from config.settings import Settings, _load_env_file, _parse_env_value
from data.collector import Collector
from data.external.bybit import BybitSource
from data.lbank_client import LBankAPIError, LBankClient, parse_market
from data.models import OrderBookLevel, OrderBookSnapshot
from data.quality import IncrementalGapTracker
from data.resilience import CircuitOpenError, RateLimiter, parse_retry_after
from data.storage import Storage
from tests.conftest import load


def run(coro):
    return asyncio.run(coro)


class FakeTime:
    """Deterministic monotonic clock + sleep recorder."""

    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.t

    async def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def resilient_settings(**kw) -> Settings:
    base = dict(min_request_interval_s=0.0, backoff_base_s=0.5,
                backoff_max_s=10.0, backoff_jitter_frac=0.0,
                http_max_retries=3, circuit_breaker_threshold=3,
                circuit_breaker_pause_s=300.0)
    base.update(kw)
    return Settings(**base)


def sequence_client(responses, settings=None, fake=None):
    fake = fake or FakeTime()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        item = responses[min(calls["n"] - 1, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    client = LBankClient(settings or resilient_settings(),
                         transport=httpx.MockTransport(handler),
                         clock=fake.clock, sleep=fake.sleep)
    return client, calls, fake


MARKET_OK = lambda: httpx.Response(200, json=load("lbank_market_data.json"))  # noqa: E731


# ---------- resilience wiring ----------

def test_retry_after_is_honoured_as_floor():
    client, calls, fake = sequence_client([
        httpx.Response(429, headers={"Retry-After": "7"}, json={}),
        MARKET_OK(),
    ])
    rows = run(client.get_market_data())
    assert len(rows) == 3 and calls["n"] == 2
    assert fake.sleeps == [7.0]  # Retry-After beats the 0.5s backoff


def test_exponential_backoff_on_5xx_then_success():
    client, calls, fake = sequence_client([
        httpx.Response(500, json={}), httpx.Response(502, json={}),
        MARKET_OK(),
    ])
    assert len(run(client.get_market_data())) == 3
    assert calls["n"] == 3
    assert fake.sleeps == [0.5, 1.0]  # base * 2**attempt, jitter off


def test_transport_error_retried():
    req = httpx.Request("GET", "https://lbkperp.lbank.com/x")
    client, calls, fake = sequence_client([
        httpx.ConnectError("boom", request=req), MARKET_OK(),
    ])
    assert len(run(client.get_market_data())) == 3
    assert calls["n"] == 2 and fake.sleeps == [0.5]


def test_circuit_breaker_opens_fails_fast_and_half_open_recovers():
    client, calls, fake = sequence_client([
        httpx.Response(403, json={}), httpx.Response(403, json={}),
        httpx.Response(403, json={}), MARKET_OK(),
    ])
    with pytest.raises(httpx.HTTPStatusError):
        run(client.get_market_data())
    assert calls["n"] == 3               # 3rd consecutive 403 opened it
    assert fake.sleeps == [0.5, 1.0]     # no sleep after the opening 403
    with pytest.raises(CircuitOpenError):
        run(client.get_market_data())
    assert calls["n"] == 3               # fail-fast: NO request was sent
    fake.t += 301.0                      # pause elapsed -> half-open probe
    assert len(run(client.get_market_data())) == 3
    assert calls["n"] == 4
    assert not client.policy.is_open()   # probe success closed the breaker


def test_half_open_probe_failure_reopens():
    client, calls, fake = sequence_client([
        httpx.Response(403, json={}), httpx.Response(403, json={}),
        httpx.Response(403, json={}), httpx.Response(403, json={}),
    ])
    with pytest.raises(httpx.HTTPStatusError):
        run(client.get_market_data())
    fake.t += 301.0
    with pytest.raises(httpx.HTTPStatusError):
        run(client.get_market_data())    # probe fails -> re-open at once
    assert calls["n"] == 4
    with pytest.raises(CircuitOpenError):
        run(client.get_market_data())
    assert calls["n"] == 4


def test_rate_limiter_spaces_request_starts():
    fake = FakeTime()
    limiter = RateLimiter(1.0, clock=fake.clock, sleep=fake.sleep)

    async def scenario():
        await limiter.acquire()
        await limiter.acquire()
        fake.t += 0.25
        await limiter.acquire()

    run(scenario())
    assert fake.sleeps == [1.0, 0.75]


def test_parse_retry_after_delta_and_date():
    assert parse_retry_after("12") == 12.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("garbage") is None
    # HTTP-date 60s ahead of a fixed epoch
    import email.utils
    date = email.utils.formatdate(1_700_000_060, usegmt=True)
    assert abs(parse_retry_after(date, now_epoch_s=1_700_000_000) - 60) < 1


def test_external_adapter_uses_shared_resilience():
    fake = FakeTime()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, json={})
        return httpx.Response(200, json=load("bybit_tickers.json"))

    s = resilient_settings(bybit_rate_limit_s=0.0)
    bybit = BybitSource(s, transport=httpx.MockTransport(handler))
    bybit._http._sleep = fake.sleep
    bybit._http.policy._clock = fake.clock
    oi, funding, prices = run(
        bybit.fetch_latest_oi_funding_prices(["BTCUSDT"]))
    assert calls["n"] == 2 and fake.sleeps == [0.5]
    assert "BTCUSDT" in prices
    # epoch timestamps, not monotonic loop time
    assert oi["BTCUSDT"].ts_ms > 1_700_000_000_000


# ---------- API error envelopes ----------

@pytest.mark.parametrize("body", [
    {"error_code": 1001, "msg": "bad symbol", "success": False, "data": []},
    {"error_code": 0, "msg": "Success", "success": True, "data": []},
    {"error_code": 0, "msg": "Success", "success": True, "data": None},
    {"error_code": 0, "msg": "Success", "success": False,
     "data": [{"symbol": "X"}]},
])
def test_market_error_envelope_never_empty_success(body):
    client, _, _ = sequence_client([httpx.Response(200, json=body)])
    with pytest.raises(LBankAPIError):
        run(client.get_market_data())


def test_instrument_error_envelope_raises():
    body = {"error_code": 500, "msg": "oops", "success": False, "data": []}
    client, _, _ = sequence_client([httpx.Response(200, json=body)])
    with pytest.raises(LBankAPIError):
        run(client.get_instrument())


def test_orderbook_error_envelope_raises():
    body = {"error_code": 1001, "msg": "bad", "success": False, "data": {}}
    client, _, _ = sequence_client([httpx.Response(200, json=body)])
    with pytest.raises(LBankAPIError):
        run(client.get_orderbook("BTCUSDT", 10))


# ---------- timestamps ----------

def test_parse_market_legacy_marking_without_timing():
    raw = load("lbank_market_data.json")["data"][0]
    snap = parse_market(raw, ts_ms=123)
    assert snap.ts_ms == 123 and snap.ts_quality == "request_start"
    assert snap.recv_ts_ms is None
    snap2 = parse_market(raw, ts_ms=100, request_ts_ms=100, recv_ts_ms=250)
    assert snap2.ts_ms == 250 and snap2.ts_quality == "recv"


def test_collector_stamps_receive_time(tmp_path):
    s = resilient_settings()
    instrument = load("lbank_instrument.json")
    market = load("lbank_market_data.json")
    ob = load("lbank_orderbook.json")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/instrument"):
            return httpx.Response(200, json=instrument)
        if request.url.path.endswith("/marketData"):
            return httpx.Response(200, json=market)
        return httpx.Response(200, json=ob)

    lbank = LBankClient(s, transport=httpx.MockTransport(handler))
    storage = Storage(tmp_path / "ts.db")
    collector = Collector(s, storage, lbank)
    run(collector.refresh_symbols())
    before = int(time.time() * 1000)
    run(collector.poll_market())
    run(collector.poll_one_book())
    after = int(time.time() * 1000)
    for table in ("lbank_market", "lbank_orderbook"):
        rows = storage.conn.execute(
            f"SELECT ts, request_ts, recv_ts, ts_quality FROM {table}"
        ).fetchall()
        assert rows
        for ts, req, recv, quality in rows:
            assert quality == "recv"
            assert ts == recv and before <= recv <= after
            assert req is not None and req <= recv
    storage.close()


# ---------- .env parsing / validation ----------

def test_parse_env_value_inline_comments_and_quotes():
    assert _parse_env_value("true             # master switch") == "true"
    assert _parse_env_value("signal_only  # signal_only | paper") == "signal_only"
    assert _parse_env_value('"a # b"  # comment') == "a # b"
    assert _parse_env_value("'x # y'") == "x # y"
    assert _parse_env_value("value#not-a-comment") == "value#not-a-comment"
    assert _parse_env_value("") == ""
    assert _parse_env_value("  90  ") == "90"


def test_env_file_copy_of_example_parses(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "TRADING_MODE=signal_only          # signal_only | paper | live\n"
        "EXTERNAL_ENABLE=true             # master switch\n"
        "export EXTERNAL_STALENESS_S=90   # seconds\n"
        'QUOTED="keep # this"\n')
    for key in ("TRADING_MODE", "EXTERNAL_ENABLE", "EXTERNAL_STALENESS_S",
                "QUOTED"):
        monkeypatch.delenv(key, raising=False)
    _load_env_file(env)
    assert os.environ["TRADING_MODE"] == "signal_only"
    assert os.environ["EXTERNAL_ENABLE"] == "true"
    assert os.environ["QUOTED"] == "keep # this"
    s = Settings()
    assert s.trading_mode == "signal_only"
    assert s.external_enable is True
    assert s.external_staleness_s == 90.0


def test_invalid_env_values_fail_loudly(monkeypatch):
    monkeypatch.setenv("EXTERNAL_ENABLE", "maybe")
    with pytest.raises(ValueError, match="EXTERNAL_ENABLE"):
        Settings()
    monkeypatch.setenv("EXTERNAL_ENABLE", "false")
    monkeypatch.setenv("MARKET_INTERVAL_S", "ten")
    with pytest.raises(ValueError, match="MARKET_INTERVAL_S"):
        Settings()


def test_settings_range_validation():
    with pytest.raises(ValueError, match="TRADING_MODE"):
        Settings(trading_mode="yolo")
    with pytest.raises(ValueError, match="BACKOFF_MAX_S"):
        Settings(backoff_base_s=10.0, backoff_max_s=1.0)
    with pytest.raises(ValueError, match="BACKOFF_JITTER_FRAC"):
        Settings(backoff_jitter_frac=1.5)
    with pytest.raises(ValueError, match="DEEP_BOOK_SYMBOLS"):
        Settings(deep_book_symbols=0)
    with pytest.raises(ValueError, match="HTTP_MAX_RETRIES"):
        Settings(http_max_retries=99)
    # signal-only default is untouched
    assert Settings().trading_mode == "signal_only"


# ---------- storage: migration, indexes, views, pragmas, transactions ----------

def test_legacy_rows_kept_and_marked_request_start(tmp_path):
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE lbank_market (ts INTEGER, symbol TEXT, last_price REAL,"
        " marked_price REAL, underlying_price REAL, funding_rate REAL,"
        " next_fee_time_ms REAL, fee_interval_s REAL, volume_24h REAL,"
        " turnover_24h REAL, open_24h REAL, high_24h REAL, low_24h REAL,"
        " last_time_s REAL, instrument_status TEXT)")
    conn.execute("INSERT INTO lbank_market VALUES "
                 "(1000,'BTCUSDT',1,1,1,0,0,0,0,0,0,0,0,0,'2')")
    conn.execute(
        "CREATE TABLE lbank_orderbook (ts INTEGER, symbol TEXT, depth INTEGER,"
        " best_bid REAL, best_ask REAL, mid REAL, imbalance REAL, payload TEXT)")
    conn.execute("INSERT INTO lbank_orderbook VALUES "
                 "(1000,'BTCUSDT',10,NULL,NULL,NULL,NULL,'{}')")
    conn.execute("INSERT INTO lbank_orderbook VALUES "
                 "(2000,'BTCUSDT',10,99,101,100,0,'{}')")
    conn.commit()
    conn.close()

    storage = Storage(db)
    # nothing deleted
    assert storage.row_counts()["lbank_market"] == 1
    assert storage.row_counts()["lbank_orderbook"] == 2
    row = storage.conn.execute(
        "SELECT ts_quality, recv_ts FROM lbank_market").fetchone()
    assert row == ("request_start", None)
    # safe VIEW excludes the legacy invalid book
    valid = storage.conn.execute(
        "SELECT ts FROM lbank_orderbook_valid").fetchall()
    assert valid == [(2000,)]
    assert storage.conn.execute(
        "SELECT COUNT(*) FROM lbank_market_recv").fetchone()[0] == 0
    storage.close()


def test_storage_indexes_views_pragmas(tmp_path):
    storage = Storage(tmp_path / "idx.db")
    names = {r[0] for r in storage.conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('index','view')")}
    assert {"idx_lbank_market_ts", "idx_lbank_orderbook_ts",
            "idx_lbank_orderbook_valid_symbol_ts",
            "lbank_orderbook_valid", "lbank_market_recv"} <= names
    assert storage.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert storage.conn.execute("PRAGMA synchronous").fetchone()[0] == 1
    assert storage.conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    storage.close()


def test_transaction_rolls_back_cycle_writes(tmp_path):
    storage = Storage(tmp_path / "txn.db")
    with pytest.raises(RuntimeError):
        with storage.transaction():
            storage.save_quality("a", "m", 1)
            storage.save_quality_many([("b", "m", 2, "")])
            raise RuntimeError("boom")
    assert storage.row_counts()["data_quality"] == 0
    with storage.transaction():
        storage.save_quality_many([("a", "m", 1, ""), ("b", "m", 2, "")])
    assert storage.row_counts()["data_quality"] == 2
    storage.close()


# ---------- incremental quality ----------

def test_incremental_gap_tracker():
    tracker = IncrementalGapTracker()
    assert tracker.observe("lbank_market", "X", 0, 10.0, 3) is None
    assert tracker.observe("lbank_market", "X", 10_000, 10.0, 3) is None
    gap = tracker.observe("lbank_market", "X", 100_000, 10.0, 3)
    assert gap is not None and gap.gap_s == 90.0
    # duplicate / out-of-order rows never create gaps
    assert tracker.observe("lbank_market", "X", 100_000, 10.0, 3) is None
    assert tracker.observe("lbank_market", "X", 50_000, 10.0, 3) is None
    assert tracker.summary("lbank_market") == {"count": 1.0,
                                               "worst_gap_s": 90.0}


def test_quality_cycle_bounded_with_large_history(tmp_path, monkeypatch):
    """150k historical rows: the per-cycle quality pass must stay fast and
    must not call the full-history scanners at all."""
    storage = Storage(tmp_path / "big.db")
    symbols = [f"S{i}USDT" for i in range(100)]
    rows = [(batch * 10_000, sym, 1.0, 1.0, 1.0, 0.0, 0, 0, 0, 0, 0, 0, 0,
             0, "2", None, batch * 10_000, "recv")
            for batch in range(1500) for sym in symbols]
    with storage.transaction():
        storage.conn.executemany(
            "INSERT INTO lbank_market VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    assert storage.row_counts()["lbank_market"] == 150_000

    import data.quality as quality

    def forbidden(*a, **k):
        raise AssertionError("full-history scan in per-cycle quality pass")

    monkeypatch.setattr(quality, "summarize_gaps", forbidden)
    monkeypatch.setattr(quality, "duplicates_in_table", forbidden)

    s = resilient_settings()
    collector = Collector(s, storage, LBankClient(
        s, transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json=load("lbank_market_data.json")))))
    assert collector._gap_tracker.tracked_symbols == 100
    started = time.perf_counter()
    collector._quality_cycle()
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5, f"quality cycle took {elapsed:.3f}s at 150k rows"
    storage.close()


# ---------- book-loop bad-book counting ----------

def _collector_with_book_handler(tmp_path, handler, settings=None):
    s = settings or resilient_settings(http_max_retries=0)
    lbank = LBankClient(s, transport=httpx.MockTransport(handler))
    storage = Storage(tmp_path / "book.db")
    collector = Collector(s, storage, lbank)
    collector._book_symbols = ["BTCUSDT"]
    return collector


def test_book_network_error_is_not_a_bad_book(tmp_path):
    collector = _collector_with_book_handler(
        tmp_path, lambda r: httpx.Response(500, json={}))
    for _ in range(6):
        assert run(collector.poll_one_book()) == -4
    assert collector._consecutive_bad == 0
    assert collector.storage.row_counts()["lbank_orderbook"] == 0
    collector.storage.close()


def test_book_duplicate_is_not_a_bad_book(tmp_path):
    collector = _collector_with_book_handler(
        tmp_path, lambda r: httpx.Response(200, json=load("lbank_orderbook.json")))
    snap = OrderBookSnapshot(
        symbol="BTCUSDT", ts_ms=5000, depth=2,
        bids=(OrderBookLevel(99.0, 1.0),), asks=(OrderBookLevel(101.0, 1.0),),
        request_ts_ms=4900, recv_ts_ms=5000, ts_quality="recv")
    assert collector.storage.save_orderbook(snap) == 1

    async def same_book(symbol, depth, ts_ms=None):
        return snap

    collector.lbank.fetch_orderbook = same_book
    collector._consecutive_bad = 3
    assert run(collector.poll_one_book()) == 0  # duplicate
    assert collector._consecutive_bad == 3      # unchanged, not incremented
    collector.storage.close()


def test_book_loop_pauses_only_on_genuine_bad_books(tmp_path):
    s = resilient_settings(book_pause_s=0.01)
    collector = _collector_with_book_handler(
        tmp_path, lambda r: httpx.Response(200, json={}), settings=s)
    # errors/duplicates interleaved must not advance the pause counter;
    # five genuine bad books (-1/-2) must pause exactly once
    codes = iter([-4, 0, -4, -1, -2, -1, -2, 1,
                  -1, -1, -1, -1, -1])

    async def fake_poll():
        return next(codes, -3)

    collector.poll_one_book = fake_poll

    async def scenario():
        task = asyncio.create_task(collector._book_loop())
        await asyncio.sleep(0.3)
        task.cancel()

    run(scenario())
    paused = collector.storage.conn.execute(
        "SELECT COUNT(*) FROM collector_health "
        "WHERE source='lbank.orderbook' AND status='paused'").fetchone()[0]
    assert paused == 1
    collector.storage.close()
