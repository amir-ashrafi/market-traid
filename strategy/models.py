"""Typed records for the S3 shadow signal engine.

Shadow mode only: signals and hypothetical positions are logged with
modeled costs; nothing is ever sent to an exchange. ``probability`` is
always None in S3 — a rule score is not a calibrated probability.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

LONG = "long"
SHORT = "short"
NONE = "none"
MOMENTUM = "momentum"
FADE = "fade"


@dataclass(frozen=True)
class FeatureSnapshot:
    symbol: str
    category: str
    decision_ts_ms: int
    price: float
    ret: float                       # return vs previous market snapshot
    price_z: Optional[float]
    volume_z: Optional[float]
    turnover_24h: Optional[float]
    turnover_delta_proxy: float      # clipped d(turnover_24h); NOT tape flow
    volatility: float                # stdev of recent per-step returns
    funding_rate: Optional[float]
    warmup_ok: bool
    z_source: str                    # symbol | category | none
    gap_s: Optional[float]
    # book (None when no fresh valid recv-stamped book)
    book_age_s: Optional[float] = None
    book_stale: bool = True
    spread_bps: Optional[float] = None
    imbalance: Optional[float] = None
    bid_depth: Optional[float] = None
    ask_depth: Optional[float] = None
    wall_side: Optional[str] = None  # bid | ask (largest-level proxy)
    wall_share: Optional[float] = None
    # external OI (reference only — NOT LBank data; fresh rows only)
    ext_oi_change_pct: Optional[float] = None
    ext_oi_exchange: Optional[str] = None
    oi_interpretation: str = "unknown"
    mode: str = "core"               # core | core+external_OI

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class SignalCandidate:
    signal_id: str
    run_id: str
    symbol: str
    category: str
    hypothesis: str                  # momentum | fade
    direction: str                   # long | short
    decision_ts_ms: int
    reference_price: float
    stop_distance_pct: float
    target_distance_pct: float
    rule_score: float                # 0..100, NOT a probability
    probability: Optional[float] = None
    # ML layer (stage 6): calibrated P(net win | opened) logged
    # alongside rule_score when ML_ENABLE and a model exists. Never
    # replaces the cost gate or risk manager; None when disabled.
    ml_probability: Optional[float] = None
    ml_model_id: Optional[str] = None
    features: Optional[FeatureSnapshot] = None
    reason_codes: tuple[str, ...] = ()
    mode: str = "core"
    status: str = "pending_entry"    # pending_entry|rejected_cost|vetoed|open|closed
    cost_estimate_pct: float = 0.0
    expected_move_pct: float = 0.0


@dataclass(frozen=True)
class RiskDecision:
    signal_id: str
    decision_ts_ms: int
    verdict: str                     # APPROVE | REDUCE | VETO
    reason_codes: tuple[str, ...]
    qty: float = 0.0
    notional_usd: float = 0.0
    leverage: float = 0.0
    risk_usd: float = 0.0


@dataclass
class ShadowPosition:
    position_id: str
    signal_id: str
    run_id: str
    symbol: str
    category: str
    hypothesis: str
    direction: str
    entry_ts_ms: int
    entry_price: float
    stop_loss: float
    take_profit: float
    qty: float
    notional_usd: float
    leverage: float
    funding_rate_at_entry: Optional[float] = None
    fee_interval_s: Optional[int] = None
    status: str = "open"             # open | closed
    exit_ts_ms: Optional[int] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None  # stop_loss|take_profit|timeout
    gross_pnl: float = 0.0
    fees_usd: float = 0.0
    funding_usd: float = 0.0
    net_pnl: float = 0.0


@dataclass(frozen=True)
class SignalOutcome:
    signal_id: str
    position_id: Optional[str]
    closed_ts_ms: int
    exit_reason: str
    exit_price: Optional[float]
    net_pnl: float
    r_multiple: Optional[float]
