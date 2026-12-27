"""Stage 8 execution PREPARATION — offline only, live impossible.

What exists here: the execution *interface* and its safety machinery,
exercised against a mock exchange and the stage-7 paper engine.

What deliberately does NOT exist: any live order path. The private
LBank futures API (orders, positions, SL/TP, clientOrderId, fills,
testnet) is UNCONFIRMED — no official documentation for it was found
through official routes during review. ``LBankPrivateAdapter`` is a
disabled skeleton that raises :class:`PrivateApiNotConfirmed` and
carries the exact support checklist; it contains no invented URLs,
parameters, or signing code presented as usable.

Live enablement is multi-gate and every gate defaults closed:
TRADING_MODE=live + LIVE_TRADING + LIVE_TRADING_ACK (+ exact ack
phrase) + small-capital cap + trade-only key present in .env +
preflight checks. Even with every config gate open, submission still
fails on the code-level ``PRIVATE_API_CONFIRMED = False`` flag, which
only a future, separately reviewed change may flip after written
confirmation from LBank support. Settings.assert_safe_mode also
refuses live mode at startup. There are no network imports in this
module.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

from config.settings import Settings
from strategy.models import LONG, RiskDecision, SignalCandidate

EPS = 1e-12

# Code-level confirmation flag. NOT a config/env knob: flipping it
# requires a reviewed code change after LBank confirms the private
# futures API in writing (see SUPPORT_QUESTIONS). Default False means
# live submission is impossible even if every config gate is opened.
PRIVATE_API_CONFIRMED = False

ACK_PHRASE = "I_UNDERSTAND_LIVE_RISK"

SUPPORT_QUESTIONS: tuple[str, ...] = (
    "Does LBank offer a private API for USDT-margined perpetual "
    "futures (SwapU) order placement? What is the official base URL "
    "and documentation link?",
    "Authentication: API key/secret scheme, signature algorithm, "
    "timestamp/nonce rules, required headers, IP allowlisting?",
    "Order placement: endpoint, parameters (symbol format, side, "
    "position side / hedge vs one-way mode, order types, "
    "time-in-force, reduce-only, post-only), quantity/price "
    "precision and minimums per symbol?",
    "Is a client-supplied order ID (clientOrderId) supported, what "
    "are its format/length/uniqueness rules, and can an order be "
    "queried by clientOrderId after a network timeout?",
    "Stop-loss / take-profit: native conditional orders? Trigger "
    "price source (last/mark/index), bracket/OCO semantics, "
    "partial-fill behavior, amend/cancel rules?",
    "Positions and balances: endpoints for open positions, margin "
    "mode (isolated/cross), leverage setting per symbol, "
    "liquidation price, available balance?",
    "Fills/trades history: endpoint, pagination, fee reporting per "
    "fill, funding payment history?",
    "Rate limits for private endpoints (per key/IP), error codes, "
    "and retry guidance?",
    "Is there a testnet/sandbox for futures with fake funds?",
    "What is the exact maker/taker fee schedule for our account "
    "tier, and the funding interval per symbol?",
    "WebSocket private streams for order/position updates: "
    "availability, auth, heartbeat?",
    "API key permissions: can a key be restricted to futures "
    "trading only, with withdrawals and transfers disabled?",
)


class ExecutionError(Exception):
    """Base for execution-prep errors."""


class PrivateApiNotConfirmed(ExecutionError):
    """Raised by the LBank skeleton: private API is unconfirmed."""


class UnknownOutcome(ExecutionError):
    """Submit outcome unknown (e.g. timeout): reconcile, never resend."""


class OrderRejected(ExecutionError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _hash_id(prefix: str, *parts: object) -> str:
    digest = hashlib.sha256(
        "|".join(str(p) for p in parts).encode()).hexdigest()[:24]
    return f"{prefix}-{digest}"


@dataclass(frozen=True)
class OrderIntent:
    """One risk-approved order intention (entry + bracket levels)."""
    client_order_id: str
    signal_id: str
    symbol: str
    category: str
    hypothesis: str
    direction: str                 # long | short
    side: str                      # buy | sell (entry side)
    qty: float
    reference_price: float
    stop_loss: float
    take_profit: float
    notional_usd: float
    leverage: float
    risk_usd: float
    created_ts_ms: int
    kind: str = "entry"


@dataclass
class OrderState:
    client_order_id: str
    status: str = "new"   # new|submitted|partial|filled|cancelled|
                          # rejected|unknown|reconciled
    filled_qty: float = 0.0
    avg_fill_price: Optional[float] = None
    exchange_order_id: Optional[str] = None
    reason: str = ""
    bracket_qty: float = 0.0       # qty covered by SL/TP bracket
    bracket_status: str = "none"   # none|active|adjusted|cancelled|
                                   # triggered
    updated_ts_ms: int = 0

    @property
    def terminal(self) -> bool:
        return self.status in ("filled", "cancelled", "rejected")


@dataclass(frozen=True)
class PreTradeContext:
    equity_usd: float
    available_capital_usd: float
    open_positions: int
    daily_realized_pnl_usd: float
    est_fee_rate: float
    est_slippage_bps: float
    expected_move_pct: float


class ExchangeAdapter(Protocol):
    """Adapter contract. Implementations: mock, paper bridge, and
    (future, post-confirmation) a real private-API adapter."""

    name: str
    confirmed: bool

    def submit(self, intent: OrderIntent) -> OrderState: ...
    def query(self, client_order_id: str) -> Optional[OrderState]: ...
    def cancel(self, client_order_id: str) -> OrderState: ...


def build_intent(candidate: SignalCandidate, decision: RiskDecision,
                 entry_price: float, *, account_id: str,
                 ts_ms: Optional[int] = None) -> OrderIntent:
    """Order intent from a risk-APPROVED signal only."""
    if decision.verdict not in ("APPROVE", "REDUCE") \
            or decision.qty <= 0:
        raise OrderRejected(
            f"risk_not_approved:{decision.verdict}:"
            f"{','.join(decision.reason_codes)}")
    if candidate.status in ("vetoed", "rejected_cost"):
        raise OrderRejected(f"signal_not_approved:{candidate.status}")
    if entry_price <= 0:
        raise OrderRejected("invalid_entry_price")
    sign = 1.0 if candidate.direction == LONG else -1.0
    return OrderIntent(
        client_order_id=_hash_id("exec-entry", account_id,
                                 candidate.signal_id),
        signal_id=candidate.signal_id, symbol=candidate.symbol,
        category=candidate.category, hypothesis=candidate.hypothesis,
        direction=candidate.direction,
        side="buy" if candidate.direction == LONG else "sell",
        qty=decision.qty, reference_price=entry_price,
        stop_loss=entry_price * (1 - sign * candidate.stop_distance_pct),
        take_profit=entry_price
        * (1 + sign * candidate.target_distance_pct),
        notional_usd=decision.notional_usd,
        leverage=decision.leverage, risk_usd=decision.risk_usd,
        created_ts_ms=ts_ms if ts_ms is not None
        else int(time.time() * 1000))


# ---------------------------------------------------------------- gates

@dataclass(frozen=True)
class GateResult:
    gates: dict[str, bool]
    blockers: tuple[str, ...]

    @property
    def all_open(self) -> bool:
        return not self.blockers

    def as_dict(self) -> dict:
        return {"gates": dict(self.gates),
                "blockers": list(self.blockers),
                "all_open": self.all_open,
                "private_api_confirmed": PRIVATE_API_CONFIRMED}


def evaluate_live_gates(settings: Settings, *,
                        adapter_confirmed: bool = False,
                        preflight_ok: bool = False) -> GateResult:
    """Every gate defaults closed; each missing gate is a blocker.

    Even all_open=True does not enable live trading while the
    code-level PRIVATE_API_CONFIRMED flag is False — that gate is
    included here so the matrix is complete and tested.
    """
    s = settings
    gates = {
        "trading_mode_live": s.trading_mode == "live",
        "live_trading_flag": bool(s.live_trading),
        "live_ack_flag": bool(s.live_ack),
        "ack_phrase_exact": s.execution_ack_phrase == ACK_PHRASE,
        "small_capital_cap": 0 < s.execution_max_capital_usd
        <= s.execution_capital_cap_ceiling_usd,
        "trade_only_key_present": bool(s.execution_key_present)
        and bool(s.execution_trade_only_confirmed),
        "fee_tier_confirmed": bool(s.execution_fee_tier_confirmed),
        "kill_switch_off": not s.execution_kill_switch
        and not s.shadow_kill_switch,
        "preflight_ok": bool(preflight_ok),
        "adapter_confirmed": bool(adapter_confirmed),
        "private_api_confirmed_code_flag": PRIVATE_API_CONFIRMED,
    }
    blockers = tuple(k for k, v in gates.items() if not v)
    return GateResult(gates=gates, blockers=blockers)


def preflight(settings: Settings, ctx: PreTradeContext) -> dict:
    """Offline preflight checks (no network, no secrets read)."""
    checks = {
        "equity_positive": ctx.equity_usd > 0,
        "capital_within_cap": settings.execution_max_capital_usd > 0
        and ctx.available_capital_usd
        <= settings.execution_max_capital_usd + EPS,
        "leverage_cap_sane": 0 < settings.shadow_max_leverage <= 3.0,
        "max_positions_sane": 1 <= settings.shadow_max_positions <= 3,
        "daily_loss_limit_set": settings.shadow_daily_loss_pct > 0,
        "kill_switch_off": not settings.execution_kill_switch,
    }
    return {"checks": checks, "ok": all(checks.values())}


# ------------------------------------------------------------- adapters

class MockExchange:
    """Deterministic fake exchange for offline tests.

    Scriptable: fill_fraction per submit, unknown-outcome submits
    (order recorded, UnknownOutcome raised — the classic timeout),
    rejected symbols. Idempotent by client_order_id like a real
    venue should be.
    """

    name = "mock"
    confirmed = True  # confirmed as a MOCK; never a live venue

    def __init__(self, *, fill_fraction: float = 1.0,
                 fill_price_offset_bps: float = 0.0,
                 unknown_first_submit: bool = False,
                 reject_symbols: frozenset[str] = frozenset()) -> None:
        self.fill_fraction = fill_fraction
        self.fill_price_offset_bps = fill_price_offset_bps
        self.unknown_first_submit = unknown_first_submit
        self.reject_symbols = reject_symbols
        self.orders: dict[str, OrderState] = {}
        self.intents: dict[str, OrderIntent] = {}
        self.submit_calls = 0
        self.query_calls = 0
        self.cancel_calls = 0

    def submit(self, intent: OrderIntent) -> OrderState:
        self.submit_calls += 1
        existing = self.orders.get(intent.client_order_id)
        if existing is not None:
            return existing  # idempotent replay, no second order
        if intent.symbol in self.reject_symbols:
            state = OrderState(intent.client_order_id,
                               status="rejected",
                               reason="mock_reject_symbol")
            self.orders[intent.client_order_id] = state
            self.intents[intent.client_order_id] = intent
            return state
        filled = intent.qty * self.fill_fraction
        price = intent.reference_price * (
            1 + self.fill_price_offset_bps / 10_000.0
            * (1 if intent.side == "buy" else -1))
        state = OrderState(
            intent.client_order_id,
            status="filled" if filled >= intent.qty - EPS else "partial",
            filled_qty=filled, avg_fill_price=price,
            exchange_order_id=f"mock-{intent.client_order_id}",
            bracket_qty=filled, bracket_status="active")
        self.orders[intent.client_order_id] = state
        self.intents[intent.client_order_id] = intent
        if self.unknown_first_submit:
            self.unknown_first_submit = False
            raise UnknownOutcome(
                "mock timeout after venue accepted the order")
        return state

    def query(self, client_order_id: str) -> Optional[OrderState]:
        self.query_calls += 1
        return self.orders.get(client_order_id)

    def cancel(self, client_order_id: str) -> OrderState:
        self.cancel_calls += 1
        state = self.orders.get(client_order_id)
        if state is None:
            raise OrderRejected("unknown_client_order_id")
        if state.status in ("partial", "submitted"):
            state.status = "cancelled"
            state.bracket_status = "adjusted" \
                if state.filled_qty > EPS else "cancelled"
            state.bracket_qty = state.filled_qty
        return state

    def complete_fill(self, client_order_id: str) -> OrderState:
        """Test helper: venue fills the remainder of a partial."""
        state = self.orders[client_order_id]
        intent = self.intents[client_order_id]
        state.filled_qty = intent.qty
        state.status = "filled"
        state.bracket_qty = intent.qty
        state.bracket_status = "active"
        return state


class PaperAdapterBridge:
    """Bridge: execution intents -> stage-7 paper engine.

    Lets the exact execution state machine run against simulated
    paper fills. Requires the originating candidate/decision/quote,
    registered by signal_id before submit.
    """

    name = "paper"
    confirmed = True  # simulated venue; never live

    def __init__(self, paper_engine) -> None:
        self.paper = paper_engine
        self._pending: dict[str, tuple] = {}
        self._by_client: dict[str, str] = {}  # exec id -> paper id

    def register(self, candidate: SignalCandidate,
                 decision: RiskDecision, quote) -> None:
        self._pending[candidate.signal_id] = (candidate, decision,
                                              quote)

    def submit(self, intent: OrderIntent) -> OrderState:
        if intent.client_order_id in self._by_client:
            return self.query(intent.client_order_id)  # type: ignore
        entry = self._pending.get(intent.signal_id)
        if entry is None:
            raise OrderRejected("paper_bridge_missing_candidate")
        candidate, decision, quote = entry
        order = self.paper.submit_signal_quote(candidate, decision,
                                               quote)
        # Drive the simulated fill attempt with the same quote, then
        # re-read the order so the state reflects any fill.
        self.paper.process_quote(quote)
        order = self.paper._order_by_client_id(
            order.client_order_id) or order
        self._by_client[intent.client_order_id] = order.client_order_id
        return self._state(intent.client_order_id, order)

    def query(self, client_order_id: str) -> Optional[OrderState]:
        paper_id = self._by_client.get(client_order_id)
        if paper_id is None:
            return None
        order = self.paper._order_by_client_id(paper_id)
        if order is None:
            return None
        return self._state(client_order_id, order)

    def cancel(self, client_order_id: str) -> OrderState:
        paper_id = self._by_client.get(client_order_id)
        if paper_id is None:
            raise OrderRejected("unknown_client_order_id")
        order = self.paper.cancel_order(
            paper_id, int(time.time() * 1000),
            reason="execution_cancel")
        return self._state(client_order_id, order)

    @staticmethod
    def _state(client_order_id: str, order) -> OrderState:
        status = {"pending": "submitted"}.get(order.status,
                                              order.status)
        return OrderState(
            client_order_id, status=status,
            filled_qty=order.filled_qty,
            avg_fill_price=order.avg_fill_price,
            exchange_order_id=order.order_id, reason=order.reason,
            bracket_qty=order.filled_qty,
            bracket_status="active" if order.filled_qty > EPS
            else "none")


class LBankPrivateAdapter:
    """DISABLED skeleton. Private LBank futures API is UNCONFIRMED.

    Every method raises PrivateApiNotConfirmed. No endpoints,
    parameters, or signing scheme are guessed here; SUPPORT_QUESTIONS
    is the checklist to resolve with LBank support in writing first.
    """

    name = "lbank_private_unconfirmed"
    confirmed = False
    support_questions = SUPPORT_QUESTIONS

    def _blocked(self) -> PrivateApiNotConfirmed:
        return PrivateApiNotConfirmed(
            "LBank private futures API is UNCONFIRMED (orders/"
            "positions/SL-TP/clientOrderId/fills/testnet unknown). "
            "Resolve SUPPORT_QUESTIONS with LBank support in writing "
            "before implementing this adapter.")

    def submit(self, intent: OrderIntent) -> OrderState:
        raise self._blocked()

    def query(self, client_order_id: str) -> Optional[OrderState]:
        raise self._blocked()

    def cancel(self, client_order_id: str) -> OrderState:
        raise self._blocked()


# --------------------------------------------------------------- engine

@dataclass
class ExecutionEngine:
    """Idempotent, reconciliation-first execution state machine.

    Rules that must never regress:
    - Same client_order_id submitted twice = one venue order.
    - Unknown outcome -> query/reconcile; NEVER blind resubmit.
      Resubmit is allowed only after query proves absence.
    - Bracket (SL/TP) covers filled qty only; partial fills adjust
      the bracket, cancel of the remainder keeps bracket on filled.
    - Kill switch blocks new entries; flatten is explicit.
    - Pre-trade checks re-verify fee/slippage/capital/duplicate/
      risk limits immediately before submit.
    """

    settings: Settings
    adapter: ExchangeAdapter
    audit_sink: Optional[Callable[[dict], None]] = None
    kill_switch: bool = False
    states: dict[str, OrderState] = field(default_factory=dict)
    intents: dict[str, OrderIntent] = field(default_factory=dict)
    audit: list[dict] = field(default_factory=list)

    def _log(self, action: str, **detail) -> None:
        entry = {"ts_ms": int(time.time() * 1000), "action": action,
                 "adapter": self.adapter.name, **detail}
        self.audit.append(entry)
        if self.audit_sink is not None:
            self.audit_sink(entry)

    # -- pre-trade ---------------------------------------------------
    def pre_trade_check(self, intent: OrderIntent,
                        ctx: PreTradeContext) -> tuple[str, ...]:
        s = self.settings
        problems: list[str] = []
        if self.kill_switch or s.execution_kill_switch \
                or s.shadow_kill_switch:
            problems.append("kill_switch")
        if intent.client_order_id in self.states and \
                not self.states[intent.client_order_id].terminal:
            problems.append("duplicate_active_order")
        if any(i.symbol == intent.symbol
               and i.hypothesis == intent.hypothesis
               and self.states[i.client_order_id].status
               in ("submitted", "partial", "filled")
               for i in self.intents.values()
               if i.client_order_id != intent.client_order_id):
            problems.append("duplicate_symbol_hypothesis")
        if ctx.open_positions >= s.shadow_max_positions:
            problems.append("max_concurrent_positions")
        if intent.leverage > s.shadow_max_leverage + EPS:
            problems.append("leverage_cap")
        if intent.notional_usd > ctx.available_capital_usd \
                * s.shadow_max_leverage + EPS:
            problems.append("insufficient_capital")
        if s.shadow_daily_loss_pct > 0 and \
                ctx.daily_realized_pnl_usd <= \
                -ctx.equity_usd * s.shadow_daily_loss_pct:
            problems.append("daily_loss_limit")
        cost_pct = 2 * ctx.est_fee_rate \
            + ctx.est_slippage_bps / 10_000.0
        if cost_pct > ctx.expected_move_pct:
            problems.append("cost_exceeds_expected_move")
        return tuple(problems)

    # -- submit / reconcile -------------------------------------------
    def submit(self, intent: OrderIntent,
               ctx: PreTradeContext) -> OrderState:
        existing = self.states.get(intent.client_order_id)
        if existing is not None:
            self._log("submit_idempotent_replay",
                      client_order_id=intent.client_order_id,
                      status=existing.status)
            return existing
        problems = self.pre_trade_check(intent, ctx)
        if problems:
            state = OrderState(intent.client_order_id,
                               status="rejected",
                               reason=",".join(problems))
            self.states[intent.client_order_id] = state
            self.intents[intent.client_order_id] = intent
            self._log("pre_trade_rejected",
                      client_order_id=intent.client_order_id,
                      reasons=list(problems))
            return state
        self.intents[intent.client_order_id] = intent
        try:
            state = self.adapter.submit(intent)
        except UnknownOutcome:
            # Reconcile BEFORE any retry: the venue may hold the
            # order. Blind resubmit could double the position.
            state = OrderState(intent.client_order_id,
                               status="unknown",
                               reason="unknown_outcome_reconciling")
            self.states[intent.client_order_id] = state
            self._log("unknown_outcome",
                      client_order_id=intent.client_order_id)
            return self.reconcile(intent.client_order_id)
        self.states[intent.client_order_id] = state
        self._sync_bracket(intent, state)
        self._log("submitted", client_order_id=intent.client_order_id,
                  status=state.status, filled_qty=state.filled_qty)
        return state

    def reconcile(self, client_order_id: str) -> OrderState:
        """Query the venue; adopt its truth. Resubmit only if the
        venue proves the order absent AND pre-trade still passes is
        the caller's explicit decision (never automatic here)."""
        found = self.adapter.query(client_order_id)
        if found is None:
            state = OrderState(client_order_id, status="rejected",
                               reason="venue_absent_after_unknown")
            self.states[client_order_id] = state
            self._log("reconciled_absent",
                      client_order_id=client_order_id)
            return state
        intent = self.intents.get(client_order_id)
        if intent is not None:
            self._sync_bracket(intent, found)
        self.states[client_order_id] = found
        self._log("reconciled", client_order_id=client_order_id,
                  status=found.status, filled_qty=found.filled_qty)
        return found

    def refresh(self, client_order_id: str) -> OrderState:
        found = self.adapter.query(client_order_id)
        if found is None:
            raise OrderRejected("unknown_client_order_id")
        intent = self.intents.get(client_order_id)
        if intent is not None:
            self._sync_bracket(intent, found)
        self.states[client_order_id] = found
        return found

    def _sync_bracket(self, intent: OrderIntent,
                      state: OrderState) -> None:
        # Bracket covers exactly the filled qty — never the
        # unfilled remainder, never more than filled.
        state.bracket_qty = min(state.filled_qty, intent.qty)
        if state.filled_qty > EPS:
            state.bracket_status = "active" \
                if state.filled_qty >= intent.qty - EPS else "adjusted"
        else:
            state.bracket_status = "none"

    # -- cancel / replace / kill ---------------------------------------
    def cancel(self, client_order_id: str) -> OrderState:
        state = self.adapter.cancel(client_order_id)
        intent = self.intents.get(client_order_id)
        if intent is not None and state.filled_qty > EPS:
            # Remainder cancelled; bracket stays on the filled part.
            state.bracket_qty = state.filled_qty
            state.bracket_status = "adjusted"
        self.states[client_order_id] = state
        self._log("cancelled", client_order_id=client_order_id,
                  filled_qty=state.filled_qty,
                  bracket_qty=state.bracket_qty)
        return state

    def replace(self, client_order_id: str,
                new_intent: OrderIntent,
                ctx: PreTradeContext) -> OrderState:
        """Cancel/replace = cancel first, then submit the new intent
        only if the old remainder is confirmed cancelled (or the old
        order is terminal). Never two live entries for one signal."""
        old = self.states.get(client_order_id)
        if old is None:
            raise OrderRejected("unknown_client_order_id")
        if not old.terminal:
            old = self.cancel(client_order_id)
        if old.status not in ("cancelled", "rejected", "filled"):
            raise OrderRejected(
                f"replace_blocked_old_status:{old.status}")
        return self.submit(new_intent, ctx)

    def set_kill_switch(self, enabled: bool, *,
                        cancel_open: bool = True) -> dict:
        self.kill_switch = bool(enabled)
        cancelled = []
        if enabled and cancel_open:
            for cid, state in list(self.states.items()):
                if state.status in ("submitted", "partial", "unknown"):
                    try:
                        self.cancel(cid)
                        cancelled.append(cid)
                    except ExecutionError as exc:
                        self._log("kill_cancel_failed",
                                  client_order_id=cid,
                                  error=str(exc))
        self._log("kill_switch", enabled=self.kill_switch,
                  cancelled=cancelled)
        return {"kill_switch": self.kill_switch,
                "cancelled": cancelled}


def execution_prep_status(settings: Settings,
                          audit_summary: Optional[dict] = None) -> dict:
    """Read-only stage-8 status for dashboard/report."""
    gates = evaluate_live_gates(settings)
    return {
        "stage": 8,
        "mode": "execution_preparation_offline_only",
        "live_possible": False,
        "private_api_confirmed": PRIVATE_API_CONFIRMED,
        "gates": gates.as_dict(),
        "adapters": {
            "mock": "available (offline tests)",
            "paper_bridge": "available (stage-7 simulated fills)",
            "lbank_private": "DISABLED skeleton — private API "
                             "UNCONFIRMED, raises on any call",
        },
        "support_questions": list(SUPPORT_QUESTIONS),
        "audit": audit_summary or {},
        "note": "No live order path exists. Even with every config "
                "gate open, the code-level PRIVATE_API_CONFIRMED="
                "False flag blocks live submission until LBank "
                "confirms the private futures API in writing.",
    }
