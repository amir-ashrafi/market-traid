"""Deterministic replay through the exact S3 engine path (for S4).

Events are ordered by receive time; at equal timestamps books and
external OI land before market snapshots (they were received by then),
and market batches use the engine's deterministic symbol order. Only
recv-stamped rows are replayed — legacy request-start rows cannot be
used without look-ahead and are excluded.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

from config.settings import Settings
from data.models import (ExtOIPoint, MarketSnapshot, OrderBookLevel,
                         OrderBookSnapshot)
from strategy.engine import ShadowSignalEngine
from strategy.store import SignalsStore

Event = Union[MarketSnapshot, OrderBookSnapshot, ExtOIPoint]


def _event_key(ev: Event) -> tuple[int, int, str]:
    if isinstance(ev, OrderBookSnapshot):
        return (ev.recv_ts_ms or ev.ts_ms, 0, ev.symbol)
    if isinstance(ev, ExtOIPoint):
        return (ev.recv_ts_ms or ev.ts_ms, 1, ev.symbol_lbank or "")
    return (ev.recv_ts_ms or ev.ts_ms, 2, ev.symbol)


def event_ts_ms(ev: Event) -> int:
    """Availability clock: receive time, never request start."""
    return ev.recv_ts_ms or ev.ts_ms


def event_symbol(ev: Event) -> str:
    if isinstance(ev, ExtOIPoint):
        return ev.symbol_lbank or ""
    return ev.symbol


def replay_ordered_events(
    events: Iterable[Event],
    settings: Settings,
    store: Optional[SignalsStore] = None,
    run_id: str = "replay",
    categories: Optional[dict[str, str]] = None,
    before_event: Optional[Callable[[Event, ShadowSignalEngine], None]] = None,
) -> ShadowSignalEngine:
    """Stream ALREADY recv-time-ordered events through a fresh engine.

    Market snapshots sharing a receive timestamp are fed as one batch
    (the engine sorts symbols deterministically), matching the live
    collector path. ``before_event`` lets the S4 backtest apply
    point-in-time symbol_history categories as time advances. Memory
    is O(batch), not O(history): no full-history rescans per event.
    """
    engine = ShadowSignalEngine(settings, store=store, run_id=run_id,
                                categories=categories)
    batch: list[MarketSnapshot] = []
    batch_ts: Optional[int] = None

    def flush() -> None:
        nonlocal batch, batch_ts
        if batch:
            engine.on_market_batch(batch)
            batch = []
            batch_ts = None

    for ev in events:
        if before_event is not None:
            before_event(ev, engine)
        if isinstance(ev, MarketSnapshot):
            ts = event_ts_ms(ev)
            if batch and ts != batch_ts:
                flush()
            batch.append(ev)
            batch_ts = ts
        elif isinstance(ev, OrderBookSnapshot):
            flush()
            engine.on_book(ev)
        else:
            flush()
            engine.on_external_oi([ev])
    flush()
    return engine


def replay_events(
    events: Iterable[Event],
    settings: Settings,
    store: Optional[SignalsStore] = None,
    run_id: str = "replay",
    categories: Optional[dict[str, str]] = None,
) -> ShadowSignalEngine:
    """Feed events through a fresh engine; returns it for inspection."""
    ordered = sorted(events, key=_event_key)
    return replay_ordered_events(
        ordered, settings, store=store, run_id=run_id,
        categories=categories)


def load_events(db_path: Path | str,
                start_ms: Optional[int] = None,
                end_ms: Optional[int] = None) -> list[Event]:
    """Load recv-stamped market/book/external-OI rows from bot.db (ro)."""
    path = Path(db_path)
    conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    events: list[Event] = []
    try:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}

        def window(col: str) -> tuple[str, list]:
            clauses, params = [], []
            if start_ms is not None:
                clauses.append(f"{col}>=?")
                params.append(start_ms)
            if end_ms is not None:
                clauses.append(f"{col}<?")
                params.append(end_ms)
            return (" AND " + " AND ".join(clauses) if clauses else "",
                    params)

        if "lbank_market" in tables:
            where, params = window("recv_ts")
            for r in conn.execute(
                    "SELECT * FROM lbank_market WHERE ts_quality='recv' "
                    f"AND recv_ts IS NOT NULL{where} ORDER BY recv_ts",
                    params):
                events.append(MarketSnapshot(
                    symbol=r["symbol"], ts_ms=r["ts"],
                    last_price=r["last_price"],
                    marked_price=r["marked_price"],
                    underlying_price=r["underlying_price"],
                    funding_rate=r["funding_rate"],
                    next_fee_time_ms=r["next_fee_time_ms"],
                    fee_interval_s=r["fee_interval_s"],
                    volume_24h=r["volume_24h"],
                    turnover_24h=r["turnover_24h"],
                    open_24h=r["open_24h"], high_24h=r["high_24h"],
                    low_24h=r["low_24h"], last_time_s=r["last_time_s"],
                    instrument_status=r["instrument_status"],
                    request_ts_ms=r["request_ts"], recv_ts_ms=r["recv_ts"],
                    ts_quality="recv"))
        if "lbank_orderbook" in tables:
            where, params = window("recv_ts")
            for r in conn.execute(
                    "SELECT * FROM lbank_orderbook WHERE is_valid=1 "
                    "AND ts_quality='recv' AND recv_ts IS NOT NULL"
                    f"{where} ORDER BY recv_ts", params):
                payload = json.loads(r["payload"] or "{}")

                def levels(side: str) -> tuple[OrderBookLevel, ...]:
                    return tuple(OrderBookLevel(
                        price=float(x[0]), volume=float(x[1]),
                        orders=x[2] if len(x) > 2 else None)
                        for x in payload.get(side, []))

                events.append(OrderBookSnapshot(
                    symbol=r["symbol"], ts_ms=r["ts"], depth=r["depth"],
                    bids=levels("bids"), asks=levels("asks"),
                    request_ts_ms=r["request_ts"], recv_ts_ms=r["recv_ts"],
                    ts_quality="recv"))
        if "ext_oi" in tables:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(ext_oi)")]
            if "recv_ts" in cols and "quality" in cols:
                where, params = window("recv_ts")
                for r in conn.execute(
                        "SELECT * FROM ext_oi WHERE quality='fresh' "
                        "AND recv_ts IS NOT NULL AND symbol_lbank IS NOT NULL"
                        f"{where} ORDER BY recv_ts", params):
                    events.append(ExtOIPoint(
                        exchange=r["exchange"], symbol_ext=r["symbol_ext"],
                        symbol_lbank=r["symbol_lbank"], ts_ms=r["ts"],
                        oi=r["oi"], oi_value=r["oi_value"],
                        interval=r["interval"], recv_ts_ms=r["recv_ts"],
                        quality="fresh"))
    finally:
        conn.close()
    return sorted(events, key=_event_key)
