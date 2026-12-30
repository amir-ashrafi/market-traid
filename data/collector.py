"""Data collector with decoupled loops and two-tier book scheduling.

Live-run finding (2.4h, 270 cycles): sequential book polls starved the
marketData cadence (~33s effective). Design:

- marketData loop: ONE bulk request every settings.market_interval_s,
  all symbols.
- order-book loop (S2.2): independent task using a deterministic
  weighted-fair two-tier scheduler inside the book budget (default
  0.9 req/s of the global 1 req/s): hot detector candidates (turnover +
  volume/price change) share half the budget (~6.7s for 3 symbols),
  baseline deep-book symbols share the rest (~44.4s for 20 symbols).
  The SAME global limiter paces every request.
- symbol loop (S2.2): instrument universe refresh on its own cadence,
  feeding append-only symbol_history; failures keep the previous
  universe and never stall market/book loops.
- external layer (S2.1): independent service task in --loop (mapping
  refresh + OI/funding polling on its own cadence, per-source failure
  isolation); optional and degrades gracefully to core mode. It never
  blocks the market/book loops.
- All external outputs are "external reference — NOT LBank data".
- No live calls at import time or in tests; run via main.py only.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from typing import Optional

from config.settings import Settings, get_settings
from data.book_scheduler import BookScheduleStatus, TwoTierBookScheduler
from data.categories import classify
from data.external.base import EXTERNAL_LABEL
from data.external.binance import AdapterDriftError as BinanceDrift
from data.external.binance import BinanceSource
from data.external.bybit import AdapterDriftError as BybitDrift
from data.external.bybit import BybitSource
from data.external.divergence import DivergenceEvent, DivergenceTracker
from data.external.mapping import SymbolMapper, normalize_symbol
from data.lbank_client import LBankClient, parse_instrument, parse_market
from data.models import (ExtFundingPoint, ExtOIPoint, ExtPriceQuote,
                         MappingRecord, MarketSnapshot, SymbolInfo)
from data.quality import IncrementalGapTracker, expected_interval_s
from data.sqlite_lock import is_lock_error
from data.storage import Storage
from strategy.engine import ShadowSignalEngine
from strategy.paper import PaperTradingEngine
from strategy.store import SignalsStore

log = logging.getLogger("collector")


def fmt_exc(exc: BaseException) -> str:
    """Never log a bare '' for an exception: always include the type name."""
    return f"{type(exc).__name__}: {exc}"


def _best_effort(what: str, fn, *args, **kwargs) -> None:
    """Health/quality bookkeeping must never kill a collector loop:
    if the DB is locked beyond the storage retry budget (or any other
    bookkeeping error), log and continue collecting. Market/book data
    writes themselves are NOT best-effort — they retry in Storage and
    propagate so the loop logs the lost cycle."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - bookkeeping isolation
        log.warning("%s bookkeeping failed (continuing): %s",
                    what, fmt_exc(exc))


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
            settings.divergence_threshold, settings.divergence_sustain_s,
            max_gap_s=settings.external_staleness_s)
        self.symbols: list[SymbolInfo] = []
        self.mapping: dict[str, MappingRecord] = {}  # key: f"{exchange}|{lbank_symbol}"
        self.mode: str = "core"  # core | core+external_OI
        self.ext_sources: dict[str, object] = {}
        if bybit:
            self.ext_sources[bybit.name] = bybit
        if binance:
            self.ext_sources[binance.name] = binance
        # S2.2 two-tier order-book scheduler state. _book_symbols is kept
        # as the combined hot+baseline list for compatibility/inspection.
        self._book_scheduler = TwoTierBookScheduler(
            budget_rps=settings.book_request_budget_rps,
            hot_share=settings.hot_book_budget_share)
        self._book_symbols: list[str] = []
        self._rr_index = 0  # legacy attribute; scheduler owns selection
        self._next_book_slot_mono: Optional[float] = None
        # consecutive empty/sanity-rejected books (pause circuit at 5);
        # network/HTTP errors and duplicates NEVER count toward it
        self._consecutive_bad = 0
        # latest market snapshot per symbol, kept in memory so per-cycle
        # bookkeeping never re-queries history (S2.0)
        self._latest_market: dict[str, MarketSnapshot] = {}
        self._prev_market: dict[str, MarketSnapshot] = {}
        # incremental gap detection: O(new rows) per cycle, seeded once
        # via loose index scan (bounded by symbol count, not history;
        # see IncrementalGapTracker.seed)
        _seed_started = time.monotonic()
        self._gap_tracker = IncrementalGapTracker()
        self._gap_tracker.seed(storage.conn, "lbank_market")
        self._gap_tracker.seed(storage.conn, "lbank_orderbook",
                               valid_only=True)
        log.info("startup: gap tracker seeded (%d symbols) in %.2fs",
                 self._gap_tracker.tracked_symbols,
                 time.monotonic() - _seed_started)
        self._last_checkpoint_mono = time.monotonic()
        self._legacy_retention_warned = False
        # external service state (S2.1)
        self._external_lock = asyncio.Lock()
        self._mapping_built_mono: Optional[float] = None
        self._external_task: Optional[asyncio.Task] = None
        self._symbols_refreshed_mono: Optional[float] = None
        self._symbol_task: Optional[asyncio.Task] = None
        # S3 shadow signal engine (signal-only; nothing executes).
        # Disabled only by SHADOW_ENABLE=false; store lives next to bot.db
        # unless SIGNALS_DB_PATH overrides it.
        self.shadow: Optional[ShadowSignalEngine] = None
        self.paper: Optional[PaperTradingEngine] = None
        self._shadow_store: Optional[SignalsStore] = None
        # Paper needs the shadow signal source, so enabling paper
        # also enables shadow logging even if SHADOW_ENABLE=false.
        if settings.shadow_enable or settings.paper_enabled:
            signals_path = settings.signals_db_path or str(
                storage.path.with_name("signals.db"))
            _store_started = time.monotonic()
            self._shadow_store = SignalsStore(signals_path)
            log.info("startup: signals store ready in %.2fs",
                     time.monotonic() - _store_started)
            ml_predictor = None
            if settings.ml_enable:
                # ML shadow logging only (stage 6). A missing/invalid
                # model disables ML; it never blocks collection and
                # never replaces cost gate / risk manager.
                try:
                    from strategy.ml import MLPredictor
                    artifact = self._shadow_store.latest_ml_model()
                    if artifact is None:
                        log.warning(
                            "ML_ENABLE=true but no trained model in "
                            "registry; ML shadow logging disabled "
                            "(train with ml.py train)")
                    else:
                        ml_predictor = MLPredictor(artifact)
                        log.info("ML shadow logging enabled: model %s",
                                 ml_predictor.model_id)
                except Exception as exc:  # noqa: BLE001 - isolation
                    log.error("ML model load failed, ML disabled: %s",
                              exc)
                    ml_predictor = None
            paper_engine = None
            if settings.paper_enabled:
                # Simulated fills only; PaperTradingEngine has no
                # network client and refuses live mode outright.
                paper_engine = PaperTradingEngine(
                    settings, self._shadow_store)
                self.paper = paper_engine
                log.info("paper trading enabled: account %s "
                         "(simulated fills, no network orders)",
                         paper_engine.account_id)
            self.shadow = ShadowSignalEngine(
                settings, store=self._shadow_store,
                run_id=f"live-{int(time.time() * 1000)}",
                ml_predictor=ml_predictor, paper_engine=paper_engine)

    # ---------- LBank ----------
    async def refresh_symbols(self) -> dict[str, int]:
        """Refresh the instrument universe through the resilience layer.

        On any fetch/parse/storage failure the previous universe stays in
        place (the exception propagates to the caller/loop, which logs and
        retries next cadence). Successful refreshes append symbol_history
        rows only for actual metadata changes/appearances/disappearances."""
        rows = await self.lbank.get_instrument()
        recv_ts = getattr(self.lbank, "last_recv_ts_ms", None) \
            or int(time.time() * 1000)
        enriched: list[SymbolInfo] = []
        for raw in rows:
            info = parse_instrument(raw)
            _base, multiplier = normalize_symbol(info.symbol)
            latest = self._latest_market.get(info.symbol)
            enriched.append(dataclasses.replace(
                info,
                category=classify(info.symbol,
                                  self.settings.category_overrides),
                multiplier=multiplier,
                instrument_status=(latest.instrument_status
                                   if latest else info.instrument_status),
            ))
        stats = self.storage.save_symbols(
            enriched, ts=recv_ts,
            category_overrides=self.settings.category_overrides,
            complete_universe=True)
        # Assign only after persistence succeeds: a failed refresh must
        # never replace a working universe with a partial one.
        self.symbols = enriched
        self._symbols_refreshed_mono = time.monotonic()
        if self.shadow is not None:
            self.shadow.set_categories(
                {i.symbol: i.category for i in enriched if i.category})
        _best_effort("symbols_count", self.storage.save_quality,
                     "lbank", "symbols_count", len(enriched))
        if stats.get("history_rows"):
            _best_effort("symbol_history_rows",
                         self.storage.save_quality,
                         "lbank", "symbol_history_rows",
                         stats["history_rows"],
                         detail=f"absent={stats.get('absent_symbols', 0)}")
        log.info("lbank symbols refreshed: %d (history +%d, absent %d)",
                 len(enriched), stats.get("history_rows", 0),
                 stats.get("absent_symbols", 0))
        return stats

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
            self._prev_market = self._latest_market
            self._latest_market = {sn.symbol: sn for sn in snaps}
            self._refresh_book_symbols()
            if self.shadow is not None:
                try:
                    self.shadow.on_market_batch(snaps)
                except Exception as exc:  # shadow must never break collection
                    log.error("shadow engine market feed failed: %s",
                              fmt_exc(exc))
            if self.paper is not None:
                try:
                    # After shadow: orders created from this batch's
                    # approved signals fill on this first post-signal
                    # quote; existing paper positions mark/exit here.
                    self.paper.on_market_batch(snaps)
                except Exception as exc:  # paper must never break collection
                    log.error("paper engine market feed failed: %s",
                              fmt_exc(exc))
        if missing:
            log.warning("symbols missing vs previous cycle: %d (%s%s)",
                        len(missing), ", ".join(missing[:10]),
                        " ..." if len(missing) > 10 else "")
        log.info("market poll: %d inserted, %d dup, %d stale, %d missing",
                 inserted, duplicates, stale, len(missing))
        return inserted

    # ---------- order-book loop (two-tier weighted-fair scheduler) ----------
    def _hot_candidates(
            self, ranked: list[MarketSnapshot]) -> list[str]:
        """Detector candidates: turnover strength plus recent volume/price
        change versus the previous market snapshot. Deterministic ties by
        turnover then symbol. This only prioritizes book polling; it is
        not a signal."""
        hot_n = self.settings.hot_book_symbols
        if hot_n <= 0 or not ranked:
            return []
        pool_size = min(len(ranked), max(
            hot_n + self.settings.deep_book_symbols, hot_n * 10))
        pool = ranked[:pool_size]
        total = max(len(ranked) - 1, 1)
        rank_of = {sn.symbol: i for i, sn in enumerate(ranked)}

        def score(sn: MarketSnapshot) -> tuple[float, float, str]:
            turnover_pct = 1.0 - rank_of[sn.symbol] / total
            prev = self._prev_market.get(sn.symbol)
            volume_change = 0.0
            price_change = 0.0
            if prev is not None:
                if sn.volume_24h is not None and prev.volume_24h:
                    volume_change = min(1.0, abs(
                        sn.volume_24h - prev.volume_24h)
                        / max(abs(prev.volume_24h), 1.0))
                if sn.last_price and prev.last_price:
                    price_change = min(1.0, abs(
                        sn.last_price / prev.last_price - 1.0) / 0.20)
            value = (0.55 * turnover_pct + 0.30 * volume_change
                     + 0.15 * price_change)
            return (value, sn.turnover_24h or 0.0, sn.symbol)

        return [sn.symbol for sn in sorted(pool, key=score, reverse=True)
                [:hot_n]]

    def _seed_book_ages(self, symbols: list[str]) -> None:
        """Seed scheduler age from latest valid recv-stamped books for
        newly scheduled symbols (bounded, index-backed)."""
        if not symbols:
            return
        cols = [r[1] for r in self.storage.conn.execute(
            "PRAGMA table_info(lbank_orderbook)").fetchall()]
        if "recv_ts" not in cols or "ts_quality" not in cols:
            return
        placeholders = ",".join("?" for _ in symbols)
        for symbol, recv_ts in self.storage.conn.execute(
                "SELECT symbol, MAX(recv_ts) FROM lbank_orderbook "
                f"WHERE symbol IN ({placeholders}) AND is_valid=1 "
                "AND ts_quality='recv' AND recv_ts IS NOT NULL "
                "GROUP BY symbol", symbols):
            self._book_scheduler.seed_last_recv(symbol, recv_ts)

    def _refresh_book_symbols(self) -> None:
        """Recompute hot/baseline tiers from in-memory market snapshots
        (or, before the first poll after restart, the latest stored
        market batch). Scheduler state/age is preserved for symbols that
        remain scheduled."""
        if self._latest_market:
            ranked = sorted(
                self._latest_market.values(),
                key=lambda sn: (sn.turnover_24h or 0.0, sn.symbol),
                reverse=True)
            hot = self._hot_candidates(ranked)
            hot_set = set(hot)
            baseline = [sn.symbol for sn in ranked
                        if sn.symbol not in hot_set
                        ][:self.settings.deep_book_symbols]
        else:
            # restart before the first market poll: bounded latest-batch
            # query (idx_lbank_market_ts), not a history scan
            limit = (self.settings.hot_book_symbols
                     + self.settings.deep_book_symbols)
            rows = self.storage.conn.execute(
                "SELECT symbol FROM lbank_market "
                "WHERE ts=(SELECT MAX(ts) FROM lbank_market) "
                "ORDER BY turnover_24h DESC, symbol LIMIT ?",
                (limit,)).fetchall()
            symbols = [r[0] for r in rows]
            hot = symbols[:self.settings.hot_book_symbols]
            baseline = symbols[self.settings.hot_book_symbols:]
        previous = set(self._book_scheduler.symbols)
        self._book_scheduler.update(hot, baseline)
        self._book_symbols = self._book_scheduler.symbols
        self._seed_book_ages(
            [s for s in self._book_symbols if s not in previous])

    def book_schedule_status(
            self, now_ms: Optional[int] = None) -> list[BookScheduleStatus]:
        """Per-symbol tier/cadence/age/staleness for reports/features."""
        now_ms = int(now_ms or int(time.time() * 1000))
        return self._book_scheduler.status(
            now_ms, self.settings.book_stale_after_s)

    async def poll_one_book(self) -> int:
        """One scheduler-selected order-book request. The global client
        limiter paces total requests; the two-tier scheduler decides which
        symbol is due. Return codes:
          1  stored
          0  duplicate (UNIQUE(symbol, ts)) — never counts as a bad book
         -4  network/HTTP/API error — never counts as a bad book
         -1  EMPTY book -> NEVER stored (bug of the first live run): loud
             log + data_quality 'empty_payload'; counts toward the pause
             circuit in _book_loop.
         -2  sanity-rejected (bid/ask missing or bid >= ask) -> not stored,
             counted as 'invalid_book', also counts toward the pause.
         -3  not ready yet (top-N list unavailable) — never counted."""
        if not self._book_scheduler:
            if self._book_symbols:
                # compatibility: a manually seeded symbol list becomes
                # the baseline tier
                self._book_scheduler.update([], self._book_symbols)
                self._seed_book_ages(self._book_symbols)
            else:
                self._refresh_book_symbols()
        symbol = self._book_scheduler.next_symbol()
        if symbol is None:
            return -3  # not ready (no market rows yet) — NOT a failure
        attempt_ts = int(time.time() * 1000)
        try:
            # no ts argument: the client stamps receive time (S2.0)
            snap = await self.lbank.fetch_orderbook(
                symbol, self.settings.orderbook_depth)
        except Exception as exc:  # degrade + log, never crash the loop
            log.warning("orderbook %s failed: %s", symbol, fmt_exc(exc))
            _best_effort("orderbook health", self.storage.save_health,
                         "lbank.orderbook", "error",
                         f"{symbol}: {fmt_exc(exc)}")
            self._book_scheduler.record_attempt(symbol, attempt_ts)
            return -4  # network/API error is NOT an empty/bad book
        ts_ms = snap.ts_ms
        if not snap.bids and not snap.asks:
            # NEVER store an empty book (the first live run stored 5823 of
            # them because the fixture was invented). Loud error + counter;
            # after 5 consecutive, _book_loop pauses.
            log.error("EMPTY order book for %s at ts=%s — response shape "
                      "drift or dead endpoint; NOT storing", symbol, ts_ms)
            _best_effort("empty_payload", self.storage.save_quality,
                         "lbank.orderbook", "empty_payload", 1,
                         detail=symbol)
            self._consecutive_bad += 1
            _best_effort("consecutive_empty", self.storage.save_quality,
                         "lbank.orderbook", "consecutive_empty",
                         self._consecutive_bad, detail=symbol)
            self._book_scheduler.record_attempt(symbol, attempt_ts)
            return -1
        stored = self.storage.save_orderbook(snap)
        if stored == 0:
            _best_effort("book duplicates", self.storage.save_quality,
                         "duplicates", "lbank_orderbook", 1,
                         detail="rejected by UNIQUE(symbol, ts)")
            self._book_scheduler.record_attempt(
                symbol, attempt_ts, recv_ts_ms=snap.recv_ts_ms,
                success=snap.ts_quality == "recv")
            return 0  # duplicate: neither a bad book nor a reset
        elif stored == -1:
            log.error("SANITY-REJECTED order book for %s at ts=%s "
                      "(best_bid/best_ask missing or bid >= ask); NOT storing",
                      symbol, ts_ms)
            _best_effort("invalid_book", self.storage.save_quality,
                         "lbank.orderbook", "invalid_book", 1,
                         detail=symbol)
            self._consecutive_bad += 1
            _best_effort("consecutive_empty", self.storage.save_quality,
                         "lbank.orderbook", "consecutive_empty",
                         self._consecutive_bad, detail=symbol)
            self._book_scheduler.record_attempt(symbol, attempt_ts)
            return -2
        self._consecutive_bad = 0
        self._book_scheduler.record_attempt(
            symbol, attempt_ts, recv_ts_ms=snap.recv_ts_ms,
            success=snap.ts_quality == "recv")
        if self.shadow is not None:
            try:
                self.shadow.on_book(snap)
            except Exception as exc:
                log.error("shadow engine book feed failed: %s", fmt_exc(exc))
        if self.paper is not None:
            try:
                self.paper.on_book(snap)
            except Exception as exc:
                log.error("paper engine book feed failed: %s", fmt_exc(exc))
        self._gap_tracker.observe(
            "lbank_orderbook", symbol, snap.ts_ms,
            self._book_scheduler.cadence_s(symbol)
            or expected_interval_s("lbank_orderbook", self.settings),
            self.settings.gap_multiplier)
        return stored

    # ---------- mapping / external (S2.1 service) ----------
    def build_mapping(
        self, lbank_prices: dict[str, float],
        ext_prices: dict[str, dict[str, "float | ExtPriceQuote"]],
        lbank_mark_prices: Optional[dict[str, float]] = None,
    ) -> list[MappingRecord]:
        """Build + persist mapping for the given exchanges. Exchanges not
        in ``ext_prices`` keep their previous mapping (one source failing
        must not wipe the other's mapping)."""
        records = self.mapper.map_all(
            self.symbols, lbank_prices, ext_prices,
            lbank_mark_prices=lbank_mark_prices)
        refreshed = set(ext_prices)
        self.mapping = {
            k: r for k, r in self.mapping.items()
            if r.exchange not in refreshed}
        self.mapping.update({
            f"{r.exchange}|{r.lbank_symbol}": r
            for r in records if r.status == "mapped"})
        self.storage.save_mapping(records)
        coverage = self.storage.mapping_coverage()
        for exchange in refreshed:
            if exchange in coverage:
                _best_effort("mapping coverage",
                             self.storage.save_quality,
                             "mapping", f"coverage_{exchange}",
                             coverage[exchange])
        self._mapping_built_mono = time.monotonic()
        log.info("mapping built: coverage=%s mapped=%d",
                 coverage, len(self.mapping))
        return records

    async def refresh_external_mapping(self, force: bool = False) -> bool:
        """Fetch bulk price universes (one request per source, sources in
        parallel) and rebuild the mapping. Returns False when external is
        disabled, no LBank prices are available yet, or every source
        failed (previous mapping is kept)."""
        if not self.settings.external_enable or not self.ext_sources:
            return False
        if not force and self.mapping and self._mapping_built_mono is not None \
                and time.monotonic() - self._mapping_built_mono \
                < self.settings.external_mapping_refresh_s:
            return True  # still fresh
        if not self.symbols or not self._latest_market:
            return False  # wait for the market loop's first poll
        names = list(self.ext_sources)
        results = await asyncio.gather(
            *(self.ext_sources[n].fetch_price_universe()  # type: ignore[attr-defined]
              for n in names),
            return_exceptions=True)
        ext_prices: dict[str, dict[str, ExtPriceQuote]] = {}
        for name, result in zip(names, results):
            if isinstance(result, BaseException):
                self._external_source_failed(name, result)
            elif result:
                ext_prices[name] = result
        if not ext_prices:
            if self.mapping:
                # keep polling with the previous mapping; a failed
                # refresh must not take a working external layer down
                log.warning("external mapping refresh failed; "
                            "keeping previous mapping (%d symbols)",
                            len(self.mapping))
                self._mapping_built_mono = time.monotonic()
                return True
            self._set_mode("core", "external mapping unavailable")
            return False
        lbank_last = {sym: sn.last_price for sym, sn in
                      self._latest_market.items() if sn.last_price}
        lbank_mark = {sym: sn.marked_price for sym, sn in
                      self._latest_market.items() if sn.marked_price}
        self.build_mapping(lbank_last, ext_prices,
                           lbank_mark_prices=lbank_mark)
        return bool(self.mapping)

    def _external_source_failed(self, name: str, exc: BaseException) -> None:
        if isinstance(exc, (BybitDrift, BinanceDrift)):
            log.error("SCHEMA DRIFT on %s: %s", name, exc)
            _best_effort("external health", self.storage.save_health,
                         name, "schema_drift", str(exc)[:400])
        else:
            log.warning("external %s failed: %s -> core mode",
                        name, fmt_exc(exc))
            _best_effort("external health", self.storage.save_health,
                         name, "degraded", fmt_exc(exc)[:400])

    def _quality_for(self, ts_ms: int, now_ms: int) -> str:
        """fresh iff the exchange timestamp is within EXTERNAL_STALENESS_S
        of now (future timestamps beyond the window are clock skew)."""
        age_ms = now_ms - ts_ms
        limit_ms = self.settings.external_staleness_s * 1000
        return "fresh" if -limit_ms <= age_ms <= limit_ms else "stale"

    def _capped_records(self, exchange: str) -> list[MappingRecord]:
        """Mapped records for one exchange, highest LBank turnover first,
        capped at EXTERNAL_MAX_SYMBOLS (0 = no cap)."""
        records = [r for r in self.mapping.values()
                   if r.exchange == exchange and r.ext_symbol]
        records.sort(
            key=lambda r: (self._latest_market.get(r.lbank_symbol).turnover_24h
                           if self._latest_market.get(r.lbank_symbol)
                           else 0.0) or 0.0,
            reverse=True)
        cap = self.settings.external_max_symbols
        return records[:cap] if cap > 0 else records

    async def poll_external(self) -> bool:
        """Fetch fresh external OI/funding/prices from all sources in
        parallel (per-source failure isolation). Returns True if FRESH
        data arrived (mode -> core+external_OI); stale-only or failed
        polls degrade to core. Stale rows are stored flagged
        quality='stale' for audit and excluded from divergence."""
        if not self.settings.external_enable or not self.mapping:
            self._set_mode("core", "external disabled or mapping empty")
            return False
        jobs = []
        for name, source in self.ext_sources.items():
            records = self._capped_records(name)
            if records:
                jobs.append(self._poll_external_source(name, source, records))
        if not jobs:
            self._set_mode("core", "no mapped external symbols")
            return False
        results = await asyncio.gather(*jobs, return_exceptions=True)
        fresh_any = False
        for result in results:
            if isinstance(result, BaseException):
                log.error("external poll task failed: %s", fmt_exc(result))
            else:
                fresh_any = fresh_any or bool(result)
        self._set_mode("core+external_OI" if fresh_any else "core",
                       "external" if fresh_any else "external unavailable/stale")
        return fresh_any

    async def _poll_external_source(self, name: str, source: object,
                                    records: list[MappingRecord]) -> bool:
        ext_symbols = [r.ext_symbol or "" for r in records]
        try:
            oi_map, fund_map, price_map = \
                await source.fetch_latest_oi_funding_prices(ext_symbols)  # type: ignore[attr-defined]
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - graceful degradation
            self._external_source_failed(name, exc)
            return False
        now_ms = int(time.time() * 1000)
        fresh_oi, stale_oi = self._store_external(name, oi_map, fund_map,
                                                  now_ms)
        self._divergence_check(name, price_map, now_ms)
        _best_effort("external health", self.storage.save_health,
                     name, "ok" if fresh_oi else "stale",
                     f"oi={len(oi_map)} fresh={fresh_oi} "
                     f"stale={stale_oi} funding={len(fund_map)} "
                     f"symbols={len(ext_symbols)}")
        return fresh_oi > 0

    def _store_external(self, exchange: str,
                        oi_map: dict[str, ExtOIPoint],
                        fund_map: dict[str, ExtFundingPoint],
                        now_ms: int) -> tuple[int, int]:
        """Label + quality-stamp + store. Returns (fresh_oi, stale_oi)."""
        by_ext = {r.ext_symbol: r for r in self.mapping.values()
                  if r.exchange == exchange and r.ext_symbol}
        labeled_oi = []
        fresh = stale = 0
        for oi in oi_map.values():
            rec = by_ext.get(oi.symbol_ext)
            quality = self._quality_for(oi.ts_ms, now_ms)
            if quality == "fresh":
                fresh += 1
            else:
                stale += 1
            labeled_oi.append(dataclasses.replace(
                oi, symbol_lbank=rec.lbank_symbol if rec else None,
                quality=quality))
        labeled_funding = []
        for fu in fund_map.values():
            rec = by_ext.get(fu.symbol_ext)
            labeled_funding.append(dataclasses.replace(
                fu, symbol_lbank=rec.lbank_symbol if rec else None,
                quality=self._quality_for(fu.ts_ms, now_ms)))
        self.storage.save_ext_oi(labeled_oi)
        self.storage.save_ext_funding(labeled_funding)
        if self.shadow is not None:
            try:
                self.shadow.on_external_oi(labeled_oi)
            except Exception as exc:
                log.error("shadow engine OI feed failed: %s", fmt_exc(exc))
        return fresh, stale

    def _divergence_check(self, exchange: str,
                          ext_prices: dict[str, ExtPriceQuote],
                          now_ms: Optional[int] = None) -> None:
        """Like-for-like divergence: external 'mark' vs LBank marked
        price, external 'last' vs LBank last price; external price
        normalized into LBank contract terms as
        ext_price / mult_ext * mult_lbank (S2.1 fix). Stale quotes and
        stale LBank snapshots are excluded."""
        now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        for rec in self.mapping.values():
            if rec.exchange != exchange or rec.ext_symbol not in ext_prices:
                continue
            quote = ext_prices[rec.ext_symbol]
            if self._quality_for(quote.ts_ms, now_ms) != "fresh":
                continue
            snap = self._latest_market.get(rec.lbank_symbol)
            if snap is None or self._quality_for(snap.ts_ms, now_ms) != "fresh":
                continue
            lb_price = (snap.marked_price if quote.price_type == "mark"
                        else snap.last_price)
            if not lb_price or rec.multiplier <= 0 or rec.lbank_multiplier <= 0:
                continue
            normalized_ext = quote.price / rec.multiplier * rec.lbank_multiplier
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
        return self.mapping.get(f"{exchange}|{ext_symbol}") or next(
            (r for r in self.mapping.values()
             if r.exchange == exchange and r.ext_symbol == ext_symbol), None)

    def _set_mode(self, mode: str, why: str) -> None:
        if mode != self.mode:
            log.info("mode %s -> %s (%s)", self.mode, mode, why)
            _best_effort("mode health", self.storage.save_health,
                         "mode", mode, why)
            self.mode = mode

    async def _external_cycle(self) -> str:
        """One external service cycle: mapping refresh if due, then poll.
        Returns disabled|waiting|ok|degraded for loop pacing."""
        if not self.settings.external_enable or not self.ext_sources:
            self._set_mode("core", "external disabled")
            return "disabled"
        async with self._external_lock:
            if not self.mapping or self._mapping_built_mono is None or \
                    time.monotonic() - self._mapping_built_mono \
                    >= self.settings.external_mapping_refresh_s:
                if not await self.refresh_external_mapping(force=True):
                    return "waiting" if not self._latest_market else "degraded"
            fresh = await self.poll_external()
            return "ok" if fresh else "degraded"

    async def _external_loop(self) -> None:
        """Independent external service task: never blocks market/book
        loops; failures degrade to core and retry next cycle; clean
        cancellation on shutdown."""
        while True:
            started = time.monotonic()
            try:
                status = await self._external_cycle()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.error("external cycle failed: %s", fmt_exc(exc))
                _best_effort("external health", self.storage.save_health,
                             "external", "error", fmt_exc(exc)[:400])
                status = "degraded"
            elapsed = time.monotonic() - started
            interval = self.settings.external_poll_interval_s
            if status == "waiting":
                interval = min(interval, 5.0)  # retry once market data lands
            await asyncio.sleep(max(0.01, interval - elapsed))

    # ---------- quality bookkeeping ----------
    def _quality_cycle(self) -> None:
        """Optional retention + incremental gap summary.

        Per-cycle cost is O(symbols + new rows), independent of stored
        history: gap state lives in IncrementalGapTracker (seeded once),
        duplicates are counted at insert time, and full-history analysis
        stays in report.py. All metrics land in one transaction."""
        now_ms = int(time.time() * 1000)
        quality_rows: list[tuple[str, str, float, str]] = []
        try:
            self._quality_cycle_inner(now_ms, quality_rows)
        except Exception as exc:  # noqa: BLE001 - bookkeeping isolation
            log.warning("quality cycle failed (continuing): %s",
                        fmt_exc(exc))
        # Bound WAL growth (restart recovery scans the WAL before the
        # first query): PASSIVE checkpoint at most once a minute. It
        # never blocks readers/writers and is best-effort housekeeping.
        now_mono = time.monotonic()
        if now_mono - self._last_checkpoint_mono >= 60.0:
            self._last_checkpoint_mono = now_mono
            self.storage.checkpoint_passive()
            if self._shadow_store is not None:
                self._shadow_store.checkpoint_passive()

    def _quality_cycle_inner(
            self, now_ms: int,
            quality_rows: list[tuple[str, str, float, str]]) -> None:
        with self.storage.transaction():
            # S4.1: the collector NEVER deletes data. Pre-S4.1 retention
            # settings are deprecated/ignored; pruning is explicit via
            # retention.py (verified aggregates, dry-run default).
            if (self.settings.orderbook_retention_s > 0
                    or self.settings.retention_full_days > 0) \
                    and not self._legacy_retention_warned:
                self._legacy_retention_warned = True
                log.warning(
                    "ORDERBOOK_RETENTION_S/RETENTION_FULL_DAYS are "
                    "deprecated and ignored; use retention.py "
                    "(aggregate-then-prune, dry-run default)")
                quality_rows.append(
                    ("retention", "legacy_settings_ignored", 1,
                     "use retention.py"))
            if self._book_scheduler:
                statuses = self.book_schedule_status(now_ms)
                fresh = sum(1 for st in statuses if not st.stale)
                ages = [st.age_s for st in statuses if st.age_s is not None]
                quality_rows.append(
                    ("lbank.orderbook", "scheduled_symbols",
                     len(statuses), "hot+baseline"))
                quality_rows.append(
                    ("lbank.orderbook", "fresh_symbols", fresh,
                     f"stale_after_s={self.settings.book_stale_after_s:g}"))
                quality_rows.append(
                    ("lbank.orderbook", "stale_symbols",
                     len(statuses) - fresh,
                     f"stale_after_s={self.settings.book_stale_after_s:g}"))
                if ages:
                    quality_rows.append(
                        ("lbank.orderbook", "max_book_age_s", max(ages), ""))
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

    def close(self) -> None:
        if self._shadow_store is not None:
            self._shadow_store.close()
            self._shadow_store = None

    # ---------- drivers ----------
    async def run_once(self) -> dict[str, int]:
        """Single step for --once: one market poll + one round-robin book
        request + external + quality bookkeeping."""
        stats: dict[str, int] = {}
        stats["market"] = await self.poll_market()
        stats["orderbook"] = await self.poll_one_book()
        if self.settings.external_enable and self.ext_sources:
            # --once must build the mapping itself (S2.1); previously
            # poll_external always saw an empty mapping and stayed core.
            await self._external_cycle()
        else:
            await self.poll_external()
        self._quality_cycle()
        _best_effort("cycle health", self.storage.save_health,
                     "lbank.cycle", "ok", "heartbeat")
        return stats

    async def _market_loop(self) -> None:
        first_poll = True
        while True:
            started = time.monotonic()
            try:
                await self.poll_market()
                if first_poll:
                    first_poll = False
                    log.info("startup: first market poll stored %.2fs "
                             "after loop start",
                             time.monotonic() - started)
                self._quality_cycle()
                _best_effort("cycle health", self.storage.save_health,
                             "lbank.cycle", "ok", "heartbeat")
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                # Includes database-locked beyond the storage retry
                # budget: log the lost cycle and keep looping — a
                # transient lock must never kill the collector.
                log.error("market cycle failed: %s", fmt_exc(exc))
                _best_effort("cycle health", self.storage.save_health,
                             "lbank.cycle", "error", fmt_exc(exc)[:400])
            elapsed = time.monotonic() - started
            await asyncio.sleep(max(0.0, self.settings.market_interval_s - elapsed))

    async def _initial_symbol_refresh(self) -> None:
        """First universe refresh after startup, in the background.

        A restart can collide with a running aggregation holding the
        write lock, so retry a few times on lock errors. Any failure
        is logged and left to the periodic loop: market/book collection
        must never wait for (or die with) the instrument refresh — the
        bulk market poll needs no universe, the book scheduler seeds
        from the latest stored batch, and shadow categories fall back
        to classify() until refresh sets them (identical mapping)."""
        for attempt in range(1, 6):
            try:
                await self.refresh_symbols()
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                if is_lock_error(exc) and attempt < 5:
                    log.warning("initial symbol refresh locked "
                                "(attempt %d/5), retrying: %s",
                                attempt, fmt_exc(exc))
                    await asyncio.sleep(min(2.0 * attempt, 10.0))
                    continue
                log.error("initial symbol refresh failed; collecting "
                          "without a universe until the periodic "
                          "refresh succeeds: %s", fmt_exc(exc))
                _best_effort("symbols health", self.storage.save_health,
                             "lbank.symbols", "error", fmt_exc(exc)[:400])
                return

    async def _symbol_refresh_loop(self) -> None:
        """Initial + periodic instrument refresh (S2.2). Failures keep
        the previous universe and retry next cadence."""
        await self._initial_symbol_refresh()
        while True:
            # Until a universe is loaded (initial refresh failed), retry
            # every minute instead of waiting the full refresh interval;
            # collection continues meanwhile either way.
            await asyncio.sleep(
                self.settings.symbol_refresh_interval_s if self.symbols
                else min(60.0, self.settings.symbol_refresh_interval_s))
            try:
                await self.refresh_symbols()
                _best_effort("symbols health", self.storage.save_health,
                             "lbank.symbols", "ok",
                             f"{len(self.symbols)} symbols")
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.error("symbol refresh failed; keeping previous "
                          "universe (%d symbols): %s",
                          len(self.symbols), fmt_exc(exc))
                _best_effort("symbols health", self.storage.save_health,
                             "lbank.symbols", "error", fmt_exc(exc)[:400])

    async def _book_loop(self) -> None:
        # The shared global limiter paces ALL requests; this loop also
        # paces book requests to BOOK_REQUEST_BUDGET_RPS (default 0.9/s)
        # so market/symbol/external calls keep headroom. Pacing is skipped
        # when the global limiter is disabled (offline tests).
        consecutive_bad = 0
        pacing = self.settings.min_request_interval_s > 0
        slot_interval = 1.0 / self.settings.book_request_budget_rps
        while True:
            scheduled = time.monotonic()
            if pacing and self._next_book_slot_mono is not None:
                delay = self._next_book_slot_mono - scheduled
                if delay > 0:
                    await asyncio.sleep(delay)
                    scheduled = time.monotonic()
            try:
                code = await self.poll_one_book()
            except Exception as exc:  # noqa: BLE001
                log.error("book loop failed: %s", fmt_exc(exc))
                code = -4
            if pacing and code != -3:
                self._next_book_slot_mono = max(
                    time.monotonic(), scheduled + slot_interval)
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
                    _best_effort(
                        "book pause health", self.storage.save_health,
                        "lbank.orderbook", "paused",
                        f"{consecutive_bad} consecutive empty/invalid "
                        f"books; paused {pause:.0f}s")
                    await asyncio.sleep(pause)
                    consecutive_bad = 0
                    self._next_book_slot_mono = None  # no catch-up burst
                    continue
            elif code == -4:
                # if the circuit breaker is open, wait it out instead of
                # spinning (and flooding health rows) against a dead API
                policy = getattr(self.lbank, "policy", None)
                remaining = policy.seconds_remaining() if policy else 0.0
                if remaining > 0:
                    await asyncio.sleep(
                        min(remaining, max(self.settings.book_pause_s, 0.05)))
                    self._next_book_slot_mono = None  # no catch-up burst
                    continue
            if not pacing:
                await asyncio.sleep(0.01)

    async def run_forever(self) -> None:
        """Market + book + symbol-refresh loops, plus the independent
        external service task when enabled. Cancellation (Ctrl-C / task
        cancel) stops all loops cleanly; a crashing loop cancels the rest
        instead of leaving a half-running collector.

        Market/book loops start IMMEDIATELY: the initial instrument
        refresh runs inside the symbol task (see
        _initial_symbol_refresh) so a slow/locked refresh can no longer
        delay the first market poll after a restart."""
        self._symbol_task = asyncio.create_task(
            self._symbol_refresh_loop(), name="symbols")
        tasks = [asyncio.create_task(self._market_loop(), name="market"),
                 asyncio.create_task(self._book_loop(), name="orderbook"),
                 self._symbol_task]
        if self.settings.external_enable and self.ext_sources:
            self._external_task = asyncio.create_task(
                self._external_loop(), name="external")
            tasks.append(self._external_task)
        else:
            self._set_mode("core", "external disabled")
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def build_collector(settings: Optional[Settings] = None) -> Collector:
    """Wires real clients. Network only on .run_* — never at import time."""
    s = settings or get_settings()
    s.assert_safe_mode()
    _storage_started = time.monotonic()
    storage = Storage(s.db_path)
    log.info("startup: market storage ready in %.2fs",
             time.monotonic() - _storage_started)
    lbank = LBankClient(s)
    bybit = BybitSource(s) if s.external_enable else None
    binance = BinanceSource(s) if s.external_enable else None
    return Collector(s, storage, lbank, bybit, binance)
