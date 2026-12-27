"""S3 shadow signal engine: pump/dump detector + dual hypotheses.

Design invariants:
- Decisions use ONLY data with recv_ts <= decision_ts (receive time,
  never request start). Legacy request-start rows are ignored.
- Every detector event logs BOTH momentum and fade hypotheses; the
  edge is unknown, so neither is privileged or hidden.
- Entry is priced from the FIRST market snapshot after the signal
  (long at ask / short at bid with a fresh book, else a pessimistic
  spread), never from the trigger price.
- rule_score is an uncalibrated 0..100 ranking; probability stays None.
- Nothing executes. Positions are shadow ledger entries net of modeled
  fees, slippage (embedded in prices) and funding.
"""
from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Optional

from config.settings import Settings
from data.book_analytics import BookAnalytics, analyze_orderbook
from data.categories import classify
from data.models import ExtOIPoint, MarketSnapshot, OrderBookSnapshot
from strategy.features import interpret_oi, robust_z, stdev, wall_proxy
from strategy.models import (FADE, LONG, MOMENTUM, SHORT, FeatureSnapshot,
                             ShadowPosition, SignalCandidate, SignalOutcome)
from strategy.risk import RiskManager
from strategy.store import SignalsStore

log = logging.getLogger("shadow")


@dataclass
class _SymbolState:
    samples: deque = field(default_factory=deque)       # (ts, price, turnover)
    returns: deque = field(default_factory=deque)
    flow: deque = field(default_factory=deque)          # log1p turnover delta
    last_ts_ms: Optional[int] = None
    last_snap: Optional[MarketSnapshot] = None
    book: Optional[OrderBookSnapshot] = None
    book_analytics: Optional[BookAnalytics] = None
    oi_points: dict = field(default_factory=dict)       # exchange -> deque


class ShadowSignalEngine:
    def __init__(
        self,
        settings: Settings,
        store: Optional[SignalsStore] = None,
        run_id: str = "shadow-run",
        categories: Optional[dict[str, str]] = None,
        ml_predictor=None,
        paper_engine=None,
    ) -> None:
        self.s = settings
        self.store = store
        self.run_id = run_id
        # ML layer (stage 6): optional predictor with
        # predict_candidate(candidate) -> calibrated probability and
        # a model_id. Logging only — it never gates, sizes, or vetoes;
        # cost gate + risk manager keep full authority. Disabled by
        # default (ML_ENABLE=false) until validated out-of-sample.
        self.ml_predictor = ml_predictor if settings.ml_enable else None
        # Paper trading (stage 7): receives ONLY risk-approved shadow
        # signals and creates simulated orders. It has no network
        # client; a paper failure must never break shadow logging.
        self.paper_engine = paper_engine
        self.risk = RiskManager(settings)
        self.categories = dict(categories or {})
        self._state: dict[str, _SymbolState] = {}
        self._cat_returns: dict[str, deque] = {}
        self._cat_flow: dict[str, deque] = {}
        self.pending: list[SignalCandidate] = []
        self.positions: list[ShadowPosition] = []
        self._cooldown: dict[tuple[str, str], int] = {}
        self._seq = 0
        self._pos_seq = 0
        self._daily_pnl: dict[int, float] = {}
        if store is not None:
            store.start_run(run_id, "shadow_signal_only", {
                "warmup": settings.shadow_warmup_samples,
                "price_z": settings.shadow_price_z_threshold,
                "volume_z": settings.shadow_volume_z_threshold,
                "max_leverage": settings.shadow_max_leverage,
                "max_positions": settings.shadow_max_positions,
                "taker_fee_rate": settings.shadow_taker_fee_rate,
                "fees_confirmed": False,
            })

    # ------------------------------------------------------------- inputs
    def set_categories(self, categories: dict[str, str]) -> None:
        self.categories.update(categories)

    def _category(self, symbol: str) -> str:
        return self.categories.get(symbol) or classify(
            symbol, self.s.category_overrides)

    def on_book(self, snap: OrderBookSnapshot) -> None:
        """Latest valid recv-stamped book per symbol (staleness judged
        at decision time, never assumed fresh)."""
        if snap.ts_quality != "recv" or snap.recv_ts_ms is None:
            return
        st = self._state.setdefault(snap.symbol, _SymbolState())
        if st.book is None or (snap.recv_ts_ms or 0) >= (st.book.recv_ts_ms or 0):
            st.book = snap

    def on_external_oi(self, points: Iterable[ExtOIPoint]) -> None:
        """Fresh external OI only (reference data — NOT LBank data)."""
        for p in points:
            if p.quality != "fresh" or not p.symbol_lbank \
                    or p.recv_ts_ms is None or p.oi <= 0:
                continue
            st = self._state.setdefault(p.symbol_lbank, _SymbolState())
            dq = st.oi_points.setdefault(p.exchange, deque(maxlen=4))
            if dq and p.recv_ts_ms < dq[-1].recv_ts_ms:
                continue
            dq.append(p)

    def on_market_batch(
            self, snaps: Iterable[MarketSnapshot]) -> list[SignalCandidate]:
        """Deterministic symbol order so live and replay agree."""
        out: list[SignalCandidate] = []
        for snap in sorted(snaps, key=lambda x: x.symbol):
            out.extend(self.on_market(snap))
        return out

    def on_market(self, snap: MarketSnapshot) -> list[SignalCandidate]:
        if snap.ts_quality != "recv" or snap.recv_ts_ms is None \
                or not snap.last_price or snap.last_price <= 0:
            return []
        ts = snap.recv_ts_ms
        st = self._state.setdefault(snap.symbol, _SymbolState())
        if st.last_ts_ms is not None and ts <= st.last_ts_ms:
            return []  # duplicate / out-of-order: never re-decide
        # 1) outcomes for positions opened on earlier snapshots
        self.update_outcomes(snap.symbol, ts, snap.last_price)
        # 2) pending entries activate on this first post-signal snapshot
        self._activate_pending(snap)
        # 3) features + detector on data received by decision time
        prev = st.last_snap
        gap_s = ((ts - st.last_ts_ms) / 1000.0
                 if st.last_ts_ms is not None else None)
        if gap_s is not None and gap_s > self.s.shadow_max_gap_s:
            # Gapped data: reset history, emit nothing this sample.
            st.samples.clear(); st.returns.clear(); st.flow.clear()
            self._append_sample(st, snap, None, None)
            return []
        ret = (snap.last_price / prev.last_price - 1.0
               if prev is not None and prev.last_price else None)
        turnover_delta = 0.0
        if prev is not None and snap.turnover_24h is not None \
                and prev.turnover_24h is not None:
            turnover_delta = max(0.0, snap.turnover_24h - prev.turnover_24h)
        flow = math.log1p(turnover_delta)
        candidates: list[SignalCandidate] = []
        if ret is not None:
            features = self._features(st, snap, ret, turnover_delta, gap_s)
            candidates = self._detect(features)
            self._append_sample(st, snap, ret, flow)
            cat = features.category
            self._cat_returns.setdefault(cat, deque(maxlen=4000)).append(ret)
            self._cat_flow.setdefault(cat, deque(maxlen=4000)).append(flow)
        else:
            self._append_sample(st, snap, None, None)
        return candidates

    def _append_sample(self, st: _SymbolState, snap: MarketSnapshot,
                       ret: Optional[float], flow: Optional[float]) -> None:
        st.samples.append((snap.recv_ts_ms, snap.last_price,
                           snap.turnover_24h))
        while len(st.samples) > self.s.shadow_window_samples:
            st.samples.popleft()
        if ret is not None:
            st.returns.append(ret)
            while len(st.returns) > self.s.shadow_window_samples:
                st.returns.popleft()
        if flow is not None:
            st.flow.append(flow)
            while len(st.flow) > self.s.shadow_window_samples:
                st.flow.popleft()
        st.last_ts_ms = snap.recv_ts_ms
        st.last_snap = snap

    # ----------------------------------------------------------- features
    def _features(self, st: _SymbolState, snap: MarketSnapshot, ret: float,
                  turnover_delta: float,
                  gap_s: Optional[float]) -> FeatureSnapshot:
        s = self.s
        ts = snap.recv_ts_ms or snap.ts_ms
        category = self._category(snap.symbol)
        warmup = s.shadow_warmup_samples
        flow = math.log1p(turnover_delta)
        if len(st.returns) >= warmup:
            price_z = robust_z(list(st.returns), ret)
            volume_z = robust_z(list(st.flow), flow)
            z_source, warmup_ok = "symbol", True
        elif len(st.samples) >= 5 and \
                len(self._cat_returns.get(category, ())) >= warmup:
            price_z = robust_z(list(self._cat_returns[category]), ret)
            volume_z = robust_z(list(self._cat_flow.get(category, ())), flow)
            z_source, warmup_ok = "category", True
        else:
            price_z = volume_z = None
            z_source, warmup_ok = "none", False
        # book analytics judged at decision time
        analytics = None
        wall_side = wall_share = None
        if st.book is not None and (st.book.recv_ts_ms or 0) <= ts:
            analytics = analyze_orderbook(st.book, ts, s.book_stale_after_s)
            if analytics is not None and not analytics.stale:
                wall_side, wall_share = wall_proxy(st.book)
        book_fresh = analytics is not None and not analytics.stale
        # fresh external OI change (recv time is the availability clock)
        oi_change = None
        oi_exchange = None
        for exchange, dq in st.oi_points.items():
            fresh = [p for p in dq if (p.recv_ts_ms or 0) <= ts
                     and ts - (p.recv_ts_ms or 0)
                     <= s.external_staleness_s * 1000]
            if len(fresh) >= 2 and fresh[-2].oi > 0:
                oi_change = fresh[-1].oi / fresh[-2].oi - 1.0
                oi_exchange = exchange
                break
        return FeatureSnapshot(
            symbol=snap.symbol, category=category, decision_ts_ms=ts,
            price=snap.last_price or 0.0, ret=ret,
            price_z=price_z, volume_z=volume_z,
            turnover_24h=snap.turnover_24h,
            turnover_delta_proxy=turnover_delta,
            volatility=stdev(list(st.returns)),
            funding_rate=snap.funding_rate,
            warmup_ok=warmup_ok, z_source=z_source, gap_s=gap_s,
            book_age_s=analytics.age_s if analytics else None,
            book_stale=not book_fresh,
            spread_bps=analytics.spread_bps if book_fresh else None,
            imbalance=analytics.imbalance if book_fresh else None,
            bid_depth=analytics.bid_depth if book_fresh else None,
            ask_depth=analytics.ask_depth if book_fresh else None,
            wall_side=wall_side, wall_share=wall_share,
            ext_oi_change_pct=oi_change, ext_oi_exchange=oi_exchange,
            oi_interpretation=interpret_oi(ret, oi_change, turnover_delta),
            mode="core+external_OI" if oi_change is not None else "core",
        )

    # ----------------------------------------------------------- detector
    def _cost_estimate_pct(self, f: FeatureSnapshot) -> float:
        s = self.s
        spread_bps = f.spread_bps if f.spread_bps is not None \
            else s.shadow_pessimistic_spread_bps
        funding = (abs(f.funding_rate or 0.0) * s.shadow_funding_mult
                   * (s.shadow_timeout_s / 28_800.0))
        return (2 * s.shadow_taker_fee_rate
                + 2 * s.shadow_slippage_bps / 10_000.0
                + spread_bps / 10_000.0 + funding)

    def _detect(self, f: FeatureSnapshot) -> list[SignalCandidate]:
        s = self.s
        if not f.warmup_ok or f.price_z is None:
            return []
        if (f.turnover_24h or 0.0) < s.shadow_min_turnover_usd:
            return []
        if abs(f.ret) < s.shadow_min_abs_return:
            return []
        if abs(f.price_z) < s.shadow_price_z_threshold:
            return []
        volume_ok = (f.volume_z is not None
                     and f.volume_z >= s.shadow_volume_z_threshold)
        extreme = abs(f.price_z) >= 1.5 * s.shadow_price_z_threshold
        if not (volume_ok or extreme):
            return []
        pump = f.ret > 0
        stop_pct = max(s.shadow_min_stop_pct,
                       s.shadow_stop_vol_mult * f.volatility)
        target_pct = stop_pct * s.shadow_reward_risk
        cost_pct = self._cost_estimate_pct(f)
        out: list[SignalCandidate] = []
        for hypothesis, direction in (
                (MOMENTUM, LONG if pump else SHORT),
                (FADE, SHORT if pump else LONG)):
            key = (f.symbol, hypothesis)
            last = self._cooldown.get(key)
            if last is not None and \
                    f.decision_ts_ms - last < s.shadow_cooldown_s * 1000:
                continue
            self._cooldown[key] = f.decision_ts_ms
            self._seq += 1
            reasons = [
                "pump" if pump else "dump",
                f"price_z={f.price_z:.2f}",
                f"z_source={f.z_source}",
            ]
            if volume_ok:
                reasons.append(f"volume_z={f.volume_z:.2f}")
            if f.book_stale:
                reasons.append("book_stale_or_missing")
            elif f.imbalance is not None:
                reasons.append(f"book_imbalance={f.imbalance:.2f}")
            if f.wall_side:
                reasons.append(
                    f"wall_proxy={f.wall_side}:{f.wall_share:.2f}")
            if f.ext_oi_change_pct is not None:
                reasons.append(
                    f"ext_oi[{f.ext_oi_exchange}]={f.oi_interpretation}")
            score = self._rule_score(f, hypothesis, direction)
            candidate = SignalCandidate(
                signal_id=f"{self.run_id}-sig-{self._seq:06d}",
                run_id=self.run_id, symbol=f.symbol, category=f.category,
                hypothesis=hypothesis, direction=direction,
                decision_ts_ms=f.decision_ts_ms, reference_price=f.price,
                stop_distance_pct=stop_pct, target_distance_pct=target_pct,
                rule_score=score, probability=None, features=f,
                reason_codes=tuple(reasons), mode=f.mode,
                cost_estimate_pct=cost_pct, expected_move_pct=target_pct)
            if target_pct < cost_pct * s.shadow_cost_buffer_mult:
                candidate.status = "rejected_cost"
                candidate.reason_codes += ("cost_gate",)
            else:
                self.pending.append(candidate)
            if self.ml_predictor is not None:
                # Shadow logging only; a predictor failure must never
                # break signal logging or collection.
                try:
                    candidate.ml_probability = float(
                        self.ml_predictor.predict_candidate(candidate))
                    candidate.ml_model_id = str(
                        self.ml_predictor.model_id)
                except Exception as exc:  # noqa: BLE001 - isolation
                    log.error("ML shadow prediction failed: %s", exc)
                    candidate.ml_probability = None
                    candidate.ml_model_id = None
            if self.store is not None:
                self.store.save_signal(candidate)
                if candidate.ml_probability is not None \
                        and candidate.ml_model_id:
                    self.store.save_ml_prediction(
                        candidate.ml_model_id, candidate.signal_id,
                        candidate.decision_ts_ms,
                        candidate.ml_probability, candidate.rule_score)
            out.append(candidate)
            log.info("shadow signal %s %s %s %s score=%.1f status=%s",
                     candidate.signal_id, f.symbol, hypothesis, direction,
                     score, candidate.status)
        return out

    def _rule_score(self, f: FeatureSnapshot, hypothesis: str,
                    direction: str) -> float:
        score = 40.0
        score += min(25.0, abs(f.price_z or 0.0) * 4.0)
        score += min(15.0, max(0.0, f.volume_z or 0.0) * 3.0)
        if f.imbalance is not None:
            aligned = (f.imbalance > 0) == (direction == LONG)
            score += 8.0 if aligned else -8.0
        if f.book_stale:
            score -= 5.0
        oi_aligned = {
            (MOMENTUM, LONG): "new_longs", (MOMENTUM, SHORT): "new_shorts",
            (FADE, SHORT): "short_covering", (FADE, LONG): "long_unwinding",
        }.get((hypothesis, direction))
        if f.oi_interpretation == oi_aligned:
            score += 7.0
        if hypothesis == FADE and f.funding_rate is not None:
            # crowded side pays funding: fade against the crowd
            if (direction == SHORT and f.funding_rate > 0) or \
                    (direction == LONG and f.funding_rate < 0):
                score += 5.0
        return max(0.0, min(100.0, score))

    # ------------------------------------------------------ entry / exits
    def _entry_price(self, candidate: SignalCandidate,
                     snap: MarketSnapshot) -> float:
        st = self._state.get(candidate.symbol)
        ts = snap.recv_ts_ms or snap.ts_ms
        if st is not None and st.book is not None \
                and (st.book.recv_ts_ms or 0) <= ts:
            analytics = analyze_orderbook(
                st.book, ts, self.s.book_stale_after_s)
            if analytics is not None and not analytics.stale:
                raw = analytics.best_ask if candidate.direction == LONG \
                    else analytics.best_bid
                return self._apply_slippage(raw, candidate.direction,
                                            entering=True)
        half = self.s.shadow_pessimistic_spread_bps / 2 / 10_000.0
        raw = (snap.last_price or candidate.reference_price) * (
            1 + half if candidate.direction == LONG else 1 - half)
        return self._apply_slippage(raw, candidate.direction, entering=True)

    def _apply_slippage(self, price: float, direction: str,
                        entering: bool) -> float:
        slip = self.s.shadow_slippage_bps / 10_000.0
        adverse_up = (direction == LONG) == entering
        return price * (1 + slip if adverse_up else 1 - slip)

    def _activate_pending(self, snap: MarketSnapshot) -> None:
        ts = snap.recv_ts_ms or snap.ts_ms
        due = [c for c in self.pending
               if c.symbol == snap.symbol and c.decision_ts_ms < ts]
        for candidate in due:
            self.pending.remove(candidate)
            entry = self._entry_price(candidate, snap)
            decision = self.risk.evaluate(
                candidate, entry, self.positions, self.pending,
                self._realized_today(ts), ts)
            if self.store is not None:
                self.store.save_risk_decision(decision)
            if decision.verdict == "VETO":
                candidate.status = "vetoed"
                if self.store is not None:
                    self.store.update_signal_status(
                        candidate.signal_id, "vetoed")
                continue
            sign = 1.0 if candidate.direction == LONG else -1.0
            self._pos_seq += 1
            position = ShadowPosition(
                position_id=f"{self.run_id}-pos-{self._pos_seq:06d}",
                signal_id=candidate.signal_id, run_id=self.run_id,
                symbol=candidate.symbol, category=candidate.category,
                hypothesis=candidate.hypothesis,
                direction=candidate.direction, entry_ts_ms=ts,
                entry_price=entry,
                stop_loss=entry * (1 - sign * candidate.stop_distance_pct),
                take_profit=entry * (
                    1 + sign * candidate.target_distance_pct),
                qty=decision.qty, notional_usd=decision.notional_usd,
                leverage=decision.leverage,
                funding_rate_at_entry=snap.funding_rate,
                fee_interval_s=snap.fee_interval_s)
            self.positions.append(position)
            candidate.status = "open"
            if self.store is not None:
                self.store.save_position(position)
                self.store.update_signal_status(candidate.signal_id, "open")
            if self.paper_engine is not None:
                try:
                    self.paper_engine.submit_signal(
                        candidate, decision, snap)
                except Exception as exc:  # noqa: BLE001 - isolation
                    log.error("paper submit failed for %s: %s",
                              candidate.signal_id, exc)

    def update_outcomes(self, symbol: str, ts_ms: int, price: float,
                        low: Optional[float] = None,
                        high: Optional[float] = None) -> list[ShadowPosition]:
        """Close shadow positions on SL/TP/timeout. When one observation
        range touches both SL and TP, SL is assumed first (pessimistic)."""
        lo = low if low is not None else price
        hi = high if high is not None else price
        closed: list[ShadowPosition] = []
        for p in self.positions:
            if p.status != "open" or p.symbol != symbol \
                    or ts_ms <= p.entry_ts_ms:
                continue
            reason = None
            raw_exit = price
            if p.direction == LONG:
                if lo <= p.stop_loss:
                    reason, raw_exit = "stop_loss", p.stop_loss
                elif hi >= p.take_profit:
                    reason, raw_exit = "take_profit", p.take_profit
            else:
                if hi >= p.stop_loss:
                    reason, raw_exit = "stop_loss", p.stop_loss
                elif lo <= p.take_profit:
                    reason, raw_exit = "take_profit", p.take_profit
            if reason is None and \
                    ts_ms - p.entry_ts_ms >= self.s.shadow_timeout_s * 1000:
                reason, raw_exit = "timeout", price
            if reason is None:
                continue
            self._close(p, ts_ms, raw_exit, reason)
            closed.append(p)
        return closed

    def _close(self, p: ShadowPosition, ts_ms: int, raw_exit: float,
               reason: str) -> None:
        exit_price = self._apply_slippage(raw_exit, p.direction,
                                          entering=False)
        sign = 1.0 if p.direction == LONG else -1.0
        p.status = "closed"
        p.exit_ts_ms = ts_ms
        p.exit_price = exit_price
        p.exit_reason = reason
        p.gross_pnl = sign * p.qty * (exit_price - p.entry_price)
        p.fees_usd = self.s.shadow_taker_fee_rate * (
            p.notional_usd + p.qty * exit_price)
        interval = p.fee_interval_s or 28_800
        held_frac = max(0.0, (ts_ms - p.entry_ts_ms) / 1000.0) / interval
        p.funding_usd = sign * (p.funding_rate_at_entry or 0.0) \
            * self.s.shadow_funding_mult * held_frac * p.notional_usd
        p.net_pnl = p.gross_pnl - p.fees_usd - p.funding_usd
        day = ts_ms // 86_400_000
        self._daily_pnl[day] = self._daily_pnl.get(day, 0.0) + p.net_pnl
        stop_distance = abs(p.entry_price - p.stop_loss)
        initial_risk = p.qty * stop_distance
        outcome = SignalOutcome(
            signal_id=p.signal_id, position_id=p.position_id,
            closed_ts_ms=ts_ms, exit_reason=reason, exit_price=exit_price,
            net_pnl=p.net_pnl,
            r_multiple=(p.net_pnl / initial_risk
                        if initial_risk > 0 else None))
        if self.store is not None:
            self.store.save_outcome(outcome, p)
            self.store.update_signal_status(p.signal_id, "closed")

    def _realized_today(self, ts_ms: int) -> float:
        day = ts_ms // 86_400_000
        if day not in self._daily_pnl:
            self._daily_pnl[day] = (
                self.store.realized_pnl_between(
                    day * 86_400_000, (day + 1) * 86_400_000)
                if self.store is not None else 0.0)
        return self._daily_pnl[day]

    @property
    def open_positions(self) -> list[ShadowPosition]:
        return [p for p in self.positions if p.status == "open"]
