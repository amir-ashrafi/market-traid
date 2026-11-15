"""Sequential data collector for Stage 0/1.

Design constraints (owner-mandated):
- 1 req/s sequential pacing (settings.min_request_interval_s).
- Backoff with jitter on 403/429/5xx; circuit breaker: 3 consecutive 403s
  -> pause that source 5 min (settings).
- External layer optional; any failure degrades gracefully to core mode.
- All external outputs are "external reference — NOT LBank data".
- No live calls at import time or in tests; run via main.py only.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from config.settings import Settings, get_settings
from data.external.base import EXTERNAL_LABEL, RetryPolicy
from data.external.binance import AdapterDriftError as BinanceDrift
from data.external.binance import BinanceSource
from data.external.bybit import AdapterDriftError as BybitDrift
from data.external.bybit import BybitSource
from data.external.divergence import DivergenceEvent, DivergenceTracker
from data.external.mapping import SymbolMapper
from data.lbank_client import LBankClient, parse_instrument, parse_market
from data.models import ExtFundingPoint, ExtOIPoint, MappingRecord, SymbolInfo
from data.storage import Storage

log = logging.getLogger("collector")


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
        self.lbank_retry = RetryPolicy(settings, "lbank")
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

    # ---------- LBank ----------
    async def refresh_symbols(self) -> None:
        self.symbols = [parse_instrument(d) for d in await self.lbank.get_instrument()]
        self.storage.save_symbols(self.symbols)
        self.storage.save_quality("lbank", "symbols_count", len(self.symbols))
        log.info("lbank symbols refreshed: %d", len(self.symbols))

    async def poll_market(self) -> int:
        ts_ms = int(time.time() * 1000)
        snaps = [parse_market(d, ts_ms) for d in await self.lbank.get_market_data()]
        inserted, duplicates = self.storage.save_market(snaps)
        if duplicates:
            self.storage.save_quality("duplicates", "lbank_market", duplicates,
                                      detail="rejected by UNIQUE(symbol, ts)")
        stale = sum(1 for s in snaps if s.last_time_s and ts_ms / 1000 - s.last_time_s > 120)
        self.storage.save_quality("lbank", "market_rows", inserted)
        self.storage.save_quality("lbank", "stale_gt120s", stale)
        log.info("market poll: %d inserted, %d dup, %d stale",
                 inserted, duplicates, stale)
        return inserted

    async def poll_deep_books(self) -> int:
        """Order-book polling only for top-N symbols by 24h turnover."""
        rows = self.storage.conn.execute(
            "SELECT symbol FROM lbank_market "
            "WHERE ts=(SELECT MAX(ts) FROM lbank_market) "
            "ORDER BY turnover_24h DESC LIMIT ?", (self.settings.deep_book_symbols,)
        ).fetchall()
        ts_ms = int(time.time() * 1000)
        n = 0
        dups = 0
        for (symbol,) in rows:
            try:
                snap = await self.lbank.fetch_orderbook(
                    symbol, self.settings.orderbook_depth, ts_ms)
            except Exception as exc:  # degrade + log, never crash the loop
                log.warning("orderbook %s failed: %s", symbol, exc)
                self.storage.save_health("lbank.orderbook", "error", f"{symbol}: {exc}")
                continue
            dups += 1 - self.storage.save_orderbook(snap)
            n += 1
        if dups:
            self.storage.save_quality("duplicates", "lbank_orderbook", dups,
                                      detail="rejected by UNIQUE(symbol, ts)")
        self.storage.save_quality("lbank.orderbook", "polled", n)
        return n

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
                log.warning("external %s failed: %s -> core mode", name, exc)
                self.storage.save_health(name, "degraded", str(exc)[:400])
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
        # mapping key is lbank_symbol; find by ext_symbol
        for rec in self.mapping.values():
            if rec.exchange == exchange and rec.ext_symbol == ext_symbol:
                return rec
        return None

    def _set_mode(self, mode: str, why: str) -> None:
        if mode != self.mode:
            log.info("mode %s -> %s (%s)", self.mode, mode, why)
            self.storage.save_health("mode", mode, why)
            self.mode = mode

    # ---------- driver ----------
    async def run_once(self) -> dict[str, int]:
        stats: dict[str, int] = {}
        stats["market"] = await self.poll_market()
        stats["orderbook"] = await self.poll_deep_books()
        await self.poll_external()
        self._quality_cycle()
        self.storage.save_health("lbank.cycle", "ok", "heartbeat")
        return stats

    def _quality_cycle(self) -> None:
        """Per-cycle quality bookkeeping: retention (optional), gap summary,
        defensive duplicate count."""
        # retention/compaction (default OFF)
        if self.settings.orderbook_retention_s > 0:
            now_ms = int(time.time() * 1000)
            deleted = self.storage.compact_orderbook(
                now_ms - int(self.settings.orderbook_retention_s * 1000))
            if deleted:
                self.storage.save_quality("retention", "orderbook_deleted", deleted)
        # gap detection summary (detailed per-symbol view lives in report.py)
        from data.quality import duplicates_in_table, summarize_gaps
        for table in ("lbank_market", "lbank_orderbook"):
            summary = summarize_gaps(
                self.storage.conn, table,
                self.settings.loop_interval_s, self.settings.gap_multiplier)
            if summary["count"] > 0:
                self.storage.save_quality(
                    "gaps", f"{table}_count", summary["count"])
                self.storage.save_quality(
                    "gaps", f"{table}_worst_s", summary["worst_gap_s"])
            dups = duplicates_in_table(self.storage.conn, table)
            if dups > 0:
                self.storage.save_quality(
                    "duplicates", f"{table}_residual", dups)

    async def run_forever(self, interval_s: Optional[float] = None) -> None:
        interval_s = interval_s or self.settings.loop_interval_s
        await self.refresh_symbols()
        while True:
            try:
                await self.run_once()
            except Exception as exc:  # noqa: BLE001
                log.error("cycle failed: %s", exc)
                self.storage.save_health("lbank.cycle", "error", str(exc)[:400])
                self.storage.save_health("lbank", "error", str(exc)[:400])
            await asyncio.sleep(interval_s)


async def build_collector(settings: Optional[Settings] = None) -> Collector:
    """Wires real clients. Network only on .run_* — never at import time."""
    s = settings or get_settings()
    s.assert_safe_mode()
    storage = Storage(s.db_path)
    lbank = LBankClient(s)
    bybit = BybitSource(s) if s.external_enable else None
    binance = BinanceSource(s) if s.external_enable else None
    return Collector(s, storage, lbank, bybit, binance)
