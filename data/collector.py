"""Data collector for Stage 0/1 with DECOUPLED loops (post-live-run fix).

Live-run finding (2.4h, 270 cycles): sequential book polls starved the
marketData cadence (~33s effective). New design:

- marketData loop: ONE bulk request every settings.market_interval_s (~5s),
  all symbols.
- order-book loop: independent task, round-robin over top-N by 24h turnover,
  paced by the SAME global limiter (LBankClient._req_lock +
  min_request_interval_s=1s), so total requests stay sequential and
  conservative. Per-symbol book cadence ~= N / (rate - 1/market_interval_s)
  (e.g. N=20, rate=1/s -> ~25s/symbol).
- external layer optional, degrades gracefully to core mode.
- All external outputs are "external reference — NOT LBank data".
- No live calls at import time or in tests; run via main.py only.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from config.settings import Settings, get_settings
from data.external.base import EXTERNAL_LABEL
from data.external.binance import AdapterDriftError as BinanceDrift
from data.external.binance import BinanceSource
from data.external.bybit import AdapterDriftError as BybitDrift
from data.external.bybit import BybitSource
from data.external.divergence import DivergenceEvent, DivergenceTracker
from data.external.mapping import SymbolMapper
from data.lbank_client import LBankClient, parse_instrument, parse_market
from data.models import (ExtFundingPoint, ExtOIPoint, MappingRecord,
                         MarketSnapshot, SymbolInfo)
from data.quality import IncrementalGapTracker, expected_interval_s
from data.storage import Storage

log = logging.getLogger("collector")


def fmt_exc(exc: BaseException) -> str:
    """Never log a bare '' for an exception: always include the type name."""
    return f"{type(exc).__name__}: {exc}"


class Collector:
    def __init__(
        self,
        settings: Settings,
        storage: Storage,
        lbank: LBankClient,
        bybit: Optional[BybitSource] = None,
        binance: Optional[BinanceSource] = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.lbank = lbank
        self.bybit = bybit
        self.binance = binance
        self.mapper = SymbolMapper(settings)
        self.divergence = DivergenceTracker(
            settings.divergence_threshold, settings.divergence_sustain_s)
        self.symbols: list[SymbolInfo] = []
        self.mapping: dict[str, MappingRecord] = {}  # key: f"{exchange}|{lbank_symbol}"
        self.mode: str = "core"  # core | core+external_OI
        self.ext_sources: dict[str, object] = {}
        if bybit:
            self.ext_sources[bybit.name] = bybit
        if binance:
            self.ext_sources[binance.name] = binance
        # round-robin state for the order-book loop
        self._book_symbols: list[str] = []
        self._rr_index = 0
        # consecutive empty/sanity-rejected books (pause circuit at 5);
        # network/HTTP errors and duplicates NEVER count toward it
        self._consecutive_bad = 0
        # latest market snapshot per symbol, kept in memory so per-cycle
        # bookkeeping never re-queries history (S2.0)
        self._latest_market: dict[str, MarketSnapshot] = {}
        # incremental gap detection: O(new rows) per cycle, seeded once
        # from MAX(ts) per symbol (bounded by symbol count, not history)
        self._gap_tracker = IncrementalGapTracker()
        self._gap_tracker.seed(storage.conn, "lbank_market")
        self._gap_tracker.seed(storage.conn, "lbank_orderbook",
                               valid_only=True)

    # ---------- LBank ----------
    async def refresh_symbols(self) -> None:
        self.symbols = [parse_instrument(d) for d in await self.lbank.get_instrument()]
        self.storage.save_symbols(self.symbols)
        self.storage.save_quality("lbank", "symbols_count", len(self.symbols))
        log.info("lbank symbols refreshed: %d", len(self.symbols))

    async def poll_market(self) -> int:
        prev_symbols = set(self._latest_market)
        rows = await self.lbank.get_market_data()
        # Stamp with RECEIVE time (after limiter wait + response), never
        # request start: features on ts_ms cannot look ahead (S2.0).
        recv_ts = getattr(self.lbank, "last_recv_ts_ms", None) \
            or int(time.time() * 1000)
        request_ts = getattr(self.lbank, "last_request_ts_ms", None)
        snaps = [parse_market(d, recv_ts, request_ts_ms=request_ts,
                              recv_ts_ms=recv_ts) for d in rows]
        stale = sum(1 for sn in snaps
                    if sn.last_time_s and recv_ts / 1000 - sn.last_time_s > 120)
        missing = sorted(prev_symbols - {sn.symbol for sn in snaps})
        quality_rows: list[tuple[str, str, float, str]] = []
        with self.storage.transaction():
            inserted, duplicates = self.storage.save_market(snaps)
            if duplicates:
                quality_rows.append(
                    ("duplicates", "lbank_market", duplicates,
                     "rejected by UNIQUE(symbol, ts)"))
            quality_rows.append(("lbank", "market_rows", inserted, ""))
            quality_rows.append(("lbank", "stale_gt120s", stale, ""))
            # traceability: which symbols disappeared vs the previous cycle
            quality_rows.append(
                ("lbank", "symbols_missing_vs_prev", len(missing),
                 ",".join(missing[:50])))
            self.storage.save_quality_many(quality_rows, ts=recv_ts)
        if inserted:
            expected = expected_interval_s("lbank_market", self.settings)
            for sn in snaps:
                self._gap_tracker.observe(
                    "lbank_market", sn.symbol, sn.ts_ms, expected,
                    self.settings.gap_multiplier)
            self._latest_market = {sn.symbol: sn for sn in snaps}
        if missing:
            log.warning("symbols missing vs previous cycle: %d (%s%s)",
                        len(missing), ", ".join(missing[:10]),
                        " ..." if len(missing) > 10 else "")
        log.info("market poll: %d inserted, %d dup, %d stale, %d missing",
                 inserted, duplicates, stale, len(missing))
        return inserted

    # ---------- order-book loop (one symbol per request, round-robin) ----------
    def _refresh_book_symbols(self) -> None:
        if self._latest_market:
            ranked = sorted(
                self._latest_market.values(),
                key=lambda sn: sn.turnover_24h or 0.0, reverse=True)
            self._book_symbols = [
                sn.symbol for sn in ranked[:self.settings.deep_book_symbols]]
        else:
            # restart before the first market poll: bounded latest-batch
            # query (idx_lbank_market_ts), not a history scan
            rows = self.storage.conn.execute(
                "SELECT symbol FROM lbank_market "
                "WHERE ts=(SELECT MAX(ts) FROM lbank_market) "
                "ORDER BY turnover_24h DESC LIMIT ?",
                (self.settings.deep_book_symbols,)).fetchall()
            self._book_symbols = [r[0] for r in rows]
        self._rr_index = 0

    async def poll_one_book(self) -> int:
        """One round-robin order-book request. The global client limiter
        paces this at <=1 req/s. Return codes:
          1  stored
          0  duplicate (UNIQUE(symbol, ts)) — never counts as a bad book
         -4  network/HTTP/API error — never counts as a bad book
         -1  EMPTY book -> NEVER stored (bug of the first live run): loud
             log + data_quality 'empty_payload'; counts toward the pause
             circuit in _book_loop.
         -2  sanity-rejected (bid/ask missing or bid >= ask) -> not stored,
             counted as 'invalid_book', also counts toward the pause.
         -3  not ready yet (top-N list unavailable) — never counted."""
        if not self._book_symbols or self._rr_index >= len(self._book_symbols):
            previous = self._book_symbols
            self._refresh_book_symbols()
            if not self._book_symbols and previous:
                self._book_symbols = previous  # keep last known top-N
        if not self._book_symbols:
            return -3  # not ready (no market rows yet) — NOT a failure
        symbol = self._book_symbols[self._rr_index % len(self._book_symbols)]
        self._rr_index += 1
        try:
            # no ts argument: the client stamps receive time (S2.0)
            snap = await self.lbank.fetch_orderbook(
                symbol, self.settings.orderbook_depth)
        except Exception as exc:  # degrade + log, never crash the loop
            log.warning("orderbook %s failed: %s", symbol, fmt_exc(exc))
            self.storage.save_health("lbank.orderbook", "error",
                                     f"{symbol}: {fmt_exc(exc)}")
            return -4  # network/API error is NOT an empty/bad book
        ts_ms = snap.ts_ms
        if not snap.bids and not snap.asks:
            # NEVER store an empty book (the first live run stored 5823 of
            # them because the fixture was invented). Loud error + counter;
            # after 5 consecutive, _book_loop pauses.
            log.error("EMPTY order book for %s at ts=%s — response shape "
                      "drift or dead endpoint; NOT storing", symbol, ts_ms)
            self.storage.save_quality("lbank.orderbook", "empty_payload", 1,
                                      detail=symbol)
            self._consecutive_bad += 1
            self.storage.save_quality("lbank.orderbook", "consecutive_empty",
                                      self._consecutive_bad, detail=symbol)
            return -1
        stored = self.storage.save_orderbook(snap)
        if stored == 0:
            self.storage.save_quality("duplicates", "lbank_orderbook", 1,
                                      detail="rejected by UNIQUE(symbol, ts)")
            return 0  # duplicate: neither a bad book nor a reset
        elif stored == -1:
            log.error("SANITY-REJECTED order book for %s at ts=%s "
                      "(best_bid/best_ask missing or bid >= ask); NOT storing",
                      symbol, ts_ms)
            self.storage.save_quality("lbank.orderbook", "invalid_book", 1,
                                      detail=symbol)
            self._consecutive_bad += 1
            self.storage.save_quality("lbank.orderbook", "consecutive_empty",
                                      self._consecutive_bad, detail=symbol)
            return -2
        self._consecutive_bad = 0
        self._gap_tracker.observe(
            "lbank_orderbook", symbol, snap.ts_ms,
            expected_interval_s("lbank_orderbook", self.settings),
            self.settings.gap_multiplier)
        return stored

    # ---------- mapping / external ----------
    def build_mapping(
        self, lbank_prices: dict[str, float], ext_prices: dict[str, dict[str, float]]
    ) -> list[MappingRecord]:
        records = self.mapper.map_all(self.symbols, lbank_prices, ext_prices)
        self.mapping = {
            f"{r.exchange}|{r.lbank_symbol}": r for r in records if r.status == "mapped"
        }
        self.storage.save_mapping(records)
        for exchange, cov in self.storage.mapping_coverage().items():
            self.storage.save_quality("mapping", f"coverage_{exchange}", cov)
        unmapped = self.storage.unmapped_symbols()
        log.info("mapping built: coverage=%s unmapped=%d",
                 self.storage.mapping_coverage(), len(unmapped))
        return records

    async def poll_external(self) -> bool:
        """Fetch fresh external OI/funding/prices. Returns True if fresh data
        arrived (mode -> core+external_OI); on any failure degrade to core."""
        if not self.settings.external_enable or not self.mapping:
            self._set_mode("core", "external disabled or mapping empty")
            return False
        by_exchange: dict[str, list[str]] = {}
        for rec in self.mapping.values():
            by_exchange.setdefault(rec.exchange, []).append(rec.ext_symbol or "")
        fresh_any = False
        for name, source in self.ext_sources.items():
            ext_symbols = [s for s in by_exchange.get(name, []) if s]
            if not ext_symbols:
                continue
            try:
                oi_map, fund_map, price_map = \
                    await source.fetch_latest_oi_funding_prices(ext_symbols)  # type: ignore[attr-defined]
            except (BybitDrift, BinanceDrift) as drift:  # schema drift = loud alert
                log.error("SCHEMA DRIFT on %s: %s", name, drift)
                self.storage.save_health(name, "schema_drift", str(drift)[:400])
                continue
            except Exception as exc:  # noqa: BLE001 - graceful degradation
                log.warning("external %s failed: %s -> core mode", name, fmt_exc(exc))
                self.storage.save_health(name, "degraded", fmt_exc(exc)[:400])
                continue
            self._store_external(name, oi_map, fund_map)
            self._divergence_check(name, price_map)
            self.storage.save_health(name, "ok",
                                     f"oi={len(oi_map)} funding={len(fund_map)}")
            fresh_any = fresh_any or bool(oi_map)
        self._set_mode("core+external_OI" if fresh_any else "core",
                       "external" if fresh_any else "external unavailable")
        return fresh_any

    def _store_external(self, exchange: str,
                        oi_map: dict[str, ExtOIPoint],
                        fund_map: dict[str, ExtFundingPoint]) -> None:
        import dataclasses

        labeled_oi = []
        for oi in oi_map.values():
            rec = self._find_record(exchange, oi.symbol_ext)
            labeled_oi.append(dataclasses.replace(
                oi, symbol_lbank=rec.lbank_symbol if rec else None))
        labeled_funding = []
        for fu in fund_map.values():
            rec = self._find_record(exchange, fu.symbol_ext)
            labeled_funding.append(dataclasses.replace(
                fu, symbol_lbank=rec.lbank_symbol if rec else None))
        self.storage.save_ext_oi(labeled_oi)
        self.storage.save_ext_funding(labeled_funding)

    def _divergence_check(self, exchange: str, ext_prices: dict[str, float]) -> None:
        if self._latest_market:
            latest_lbank = {sym: sn.last_price
                            for sym, sn in self._latest_market.items()}
        else:
            latest_lbank = dict(self.storage.conn.execute(
                "SELECT symbol, last_price FROM lbank_market "
                "WHERE ts=(SELECT MAX(ts) FROM lbank_market)").fetchall())
        for rec in self.mapping.values():
            if rec.exchange != exchange or rec.ext_symbol not in ext_prices:
                continue
            lb_price = latest_lbank.get(rec.lbank_symbol)
            ext_price = ext_prices[rec.ext_symbol]
            if lb_price is None or rec.multiplier <= 0:
                continue
            normalized_ext = rec.multiplier * ext_price
            event = self.divergence.observe(
                rec.lbank_symbol, exchange, lb_price, normalized_ext)
            if event:
                log.warning("DIVERGENCE %s vs %s: %.2f%% for %.0fs [%s]",
                            rec.lbank_symbol, exchange,
                            event.pct * 100, event.sustained_s, EXTERNAL_LABEL)
                self.storage.save_divergence(
                    event.detected_ts_ms, event.symbol_lbank, event.exchange,
                    event.pct, event.sustained_s)

    def _find_record(self, exchange: str, ext_symbol: str) -> Optional[MappingRecord]:
        for rec in self.mapping.values():
            if rec.exchange == exchange and rec.ext_symbol == ext_symbol:
                return rec
        return None

    def _set_mode(self, mode: str, why: str) -> None:
        if mode != self.mode:
            log.info("mode %s -> %s (%s)", self.mode, mode, why)
            self.storage.save_health("mode", mode, why)
            self.mode = mode

    # ---------- quality bookkeeping ----------
    def _quality_cycle(self) -> None:
        """Optional retention + incremental gap summary.

        Per-cycle cost is O(symbols + new rows), independent of stored
        history: gap state lives in IncrementalGapTracker (seeded once),
        duplicates are counted at insert time, and full-history analysis
        stays in report.py. All metrics land in one transaction."""
        now_ms = int(time.time() * 1000)
        quality_rows: list[tuple[str, str, float, str]] = []
        with self.storage.transaction():
            # raw-delete retention (default OFF)
            if self.settings.orderbook_retention_s > 0:
                deleted = self.storage.compact_orderbook(
                    now_ms - int(self.settings.orderbook_retention_s * 1000))
                if deleted:
                    quality_rows.append(
                        ("retention", "orderbook_deleted", deleted, ""))
            # downsample retention (default OFF): older than N days -> 1/min
            if self.settings.retention_full_days > 0:
                cutoff = now_ms - int(
                    self.settings.retention_full_days * 86400 * 1000)
                for table in ("lbank_market", "lbank_orderbook",
                              "lbank_funding"):
                    deleted = self.storage.downsample_table(table, cutoff)
                    if deleted:
                        quality_rows.append(
                            ("retention", f"{table}_downsampled", deleted, ""))
            for table in ("lbank_market", "lbank_orderbook"):
                summary = self._gap_tracker.summary(table)
                if summary["count"] > 0:
                    quality_rows.append(
                        ("gaps", f"{table}_count", summary["count"],
                         "incremental, since collector start"))
                    quality_rows.append(
                        ("gaps", f"{table}_worst_s", summary["worst_gap_s"],
                         "incremental, since collector start"))
            self.storage.save_quality_many(quality_rows, ts=now_ms)

    # ---------- drivers ----------
    async def run_once(self) -> dict[str, int]:
        """Single step for --once: one market poll + one round-robin book
        request + external + quality bookkeeping."""
        stats: dict[str, int] = {}
        stats["market"] = await self.poll_market()
        stats["orderbook"] = await self.poll_one_book()
        await self.poll_external()
        self._quality_cycle()
        self.storage.save_health("lbank.cycle", "ok", "heartbeat")
        return stats

    async def _market_loop(self) -> None:
        while True:
            started = time.monotonic()
            try:
                await self.poll_market()
                self._quality_cycle()
                self.storage.save_health("lbank.cycle", "ok", "heartbeat")
            except Exception as exc:  # noqa: BLE001
                log.error("market cycle failed: %s", fmt_exc(exc))
                self.storage.save_health("lbank.cycle", "error", fmt_exc(exc)[:400])
            elapsed = time.monotonic() - started
            await asyncio.sleep(max(0.0, self.settings.market_interval_s - elapsed))

    async def _book_loop(self) -> None:
        # pacing is enforced by the shared global limiter inside LBankClient
        consecutive_bad = 0
        while True:
            try:
                code = await self.poll_one_book()
            except Exception as exc:  # noqa: BLE001
                log.error("book loop failed: %s", fmt_exc(exc))
                code = -4
            if code == 1:
                consecutive_bad = 0
            elif code == -3:  # top-N not ready; wait for the market loop
                await asyncio.sleep(0.05)
                continue
            elif code in (-1, -2):
                # ONLY genuine empty/sanity-rejected books count toward the
                # pause; duplicates (0) and network/API errors (-4) do not
                consecutive_bad += 1
                if consecutive_bad >= 5:
                    pause = self.settings.book_pause_s
                    log.error("book loop PAUSED %.0fs after %d consecutive "
                              "empty/invalid books (flagged in report.py)",
                              pause, consecutive_bad)
                    self.storage.save_health(
                        "lbank.orderbook", "paused",
                        f"{consecutive_bad} consecutive empty/invalid books; "
                        f"paused {pause:.0f}s")
                    await asyncio.sleep(pause)
                    consecutive_bad = 0
                    continue
            elif code == -4:
                # if the circuit breaker is open, wait it out instead of
                # spinning (and flooding health rows) against a dead API
                policy = getattr(self.lbank, "policy", None)
                remaining = policy.seconds_remaining() if policy else 0.0
                if remaining > 0:
                    await asyncio.sleep(
                        min(remaining, max(self.settings.book_pause_s, 0.05)))
                    continue
            await asyncio.sleep(0.01)

    async def run_forever(self) -> None:
        await self.refresh_symbols()
        await asyncio.gather(self._market_loop(), self._book_loop())


async def build_collector(settings: Optional[Settings] = None) -> Collector:
    """Wires real clients. Network only on .run_* — never at import time."""
    s = settings or get_settings()
    s.assert_safe_mode()
    storage = Storage(s.db_path)
    lbank = LBankClient(s)
    bybit = BybitSource(s) if s.external_enable else None
    binance = BinanceSource(s) if s.external_enable else None
    return Collector(s, storage, lbank, bybit, binance)
