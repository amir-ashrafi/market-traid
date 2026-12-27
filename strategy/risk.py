"""Risk manager with veto power over shadow positions (S3).

Sizing is derived from risk, never from desired leverage:
qty = (equity * risk_pct) / stop_distance, then capped so notional
never exceeds equity * max_leverage (owner hard cap 3x). A cap hit is
a REDUCE, not a silent resize. Kill switch, daily loss limit,
profit-target stop, concurrency and category concentration are VETOs
with explicit reason codes. Duplicate same symbol+hypothesis entries
are vetoed; momentum and fade on one symbol may coexist because they
are separate shadow hypotheses being compared honestly.
"""
from __future__ import annotations

from typing import Iterable

from config.settings import Settings
from strategy.models import RiskDecision, ShadowPosition, SignalCandidate


class RiskManager:
    def __init__(self, settings: Settings) -> None:
        self.s = settings

    def evaluate(
        self,
        candidate: SignalCandidate,
        entry_price: float,
        open_positions: Iterable[ShadowPosition],
        pending: Iterable[SignalCandidate],
        realized_pnl_today: float,
        decision_ts_ms: int,
    ) -> RiskDecision:
        s = self.s
        reasons: list[str] = []

        def veto(code: str) -> RiskDecision:
            return RiskDecision(candidate.signal_id, decision_ts_ms,
                                "VETO", tuple(reasons + [code]))

        if s.shadow_kill_switch:
            return veto("kill_switch")
        if entry_price <= 0 or candidate.stop_distance_pct <= 0:
            return veto("invalid_entry_or_stop")
        equity = s.shadow_equity_usd
        if s.shadow_daily_loss_pct > 0 and \
                realized_pnl_today <= -equity * s.shadow_daily_loss_pct:
            return veto("daily_loss_limit")
        if s.shadow_profit_target_pct > 0 and \
                realized_pnl_today >= equity * s.shadow_profit_target_pct:
            return veto("profit_target_stop")
        opens = [p for p in open_positions if p.status == "open"]
        if any(p.symbol == candidate.symbol
               and p.hypothesis == candidate.hypothesis for p in opens):
            return veto("duplicate_open_position")
        if any(p.symbol == candidate.symbol
               and p.hypothesis == candidate.hypothesis
               and p.signal_id != candidate.signal_id for p in pending):
            return veto("duplicate_pending_signal")
        if len(opens) >= s.shadow_max_positions:
            return veto("max_concurrent_positions")
        same_cat = sum(1 for p in opens if p.category == candidate.category)
        if same_cat >= s.shadow_max_category_positions:
            return veto("category_concentration")

        risk_usd = equity * s.shadow_risk_pct
        stop_distance = entry_price * candidate.stop_distance_pct
        qty = risk_usd / stop_distance
        notional = qty * entry_price
        max_notional = equity * s.shadow_max_leverage
        verdict = "APPROVE"
        if notional > max_notional:
            qty = max_notional / entry_price
            notional = max_notional
            risk_usd = qty * stop_distance
            verdict = "REDUCE"
            reasons.append("leverage_cap_3x")
        if qty <= 0 or notional <= 0:
            return veto("zero_size_after_caps")
        return RiskDecision(
            signal_id=candidate.signal_id,
            decision_ts_ms=decision_ts_ms,
            verdict=verdict,
            reason_codes=tuple(reasons),
            qty=qty,
            notional_usd=notional,
            leverage=notional / equity,
            risk_usd=risk_usd,
        )
