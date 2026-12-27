"""Stage 8 execution-prep tests: offline mock/paper only."""
from __future__ import annotations

import inspect

import pytest

from config.settings import Settings
from dashboard.queries import execution_status
from strategy import execution as ex
from strategy.execution import (ACK_PHRASE, ExecutionEngine,
                                LBankPrivateAdapter, MockExchange,
                                PaperAdapterBridge, PreTradeContext,
                                PrivateApiNotConfirmed, build_intent,
                                evaluate_live_gates, preflight)
from strategy.models import RiskDecision, SignalCandidate
from strategy.paper import PaperQuote, PaperTradingEngine
from strategy.store import SignalsStore

T0 = 1_700_000_000_000


def settings(**kw) -> Settings:
    base = dict(min_request_interval_s=0.0)
    base.update(kw)
    return Settings(**base)


def candidate(signal_id="sig-1", symbol="BTCUSDT", **kw):
    return SignalCandidate(
        signal_id=signal_id, run_id="test", symbol=symbol,
        category="crypto", hypothesis="momentum", direction="long",
        decision_ts_ms=T0, reference_price=100.0,
        stop_distance_pct=0.01, target_distance_pct=0.02,
        rule_score=80.0, status=kw.pop("status", "open"), **kw)


def decision(signal_id="sig-1", verdict="APPROVE", qty=0.5):
    return RiskDecision(signal_id, T0, verdict, (), qty=qty,
                        notional_usd=qty * 100, leverage=0.005,
                        risk_usd=0.5)


def ctx(**kw) -> PreTradeContext:
    base = dict(equity_usd=10_000.0, available_capital_usd=10_000.0,
                open_positions=0, daily_realized_pnl_usd=0.0,
                est_fee_rate=0.0006, est_slippage_bps=2.0,
                expected_move_pct=0.02)
    base.update(kw)
    return PreTradeContext(**base)


def intent(signal_id="sig-1", symbol="BTCUSDT"):
    return build_intent(candidate(signal_id, symbol),
                        decision(signal_id), 100.0,
                        account_id="acct", ts_ms=T0)


def test_intent_requires_risk_approval_and_bracket_levels():
    i = intent()
    assert i.stop_loss == pytest.approx(99.0)
    assert i.take_profit == pytest.approx(102.0)
    assert i.client_order_id == intent().client_order_id  # deterministic
    with pytest.raises(ex.OrderRejected):
        build_intent(candidate(), decision(verdict="VETO", qty=0),
                     100.0, account_id="acct")
    with pytest.raises(ex.OrderRejected):
        build_intent(candidate(status="vetoed"), decision(), 100.0,
                     account_id="acct")


def test_idempotent_submit_one_venue_order():
    mock = MockExchange()
    eng = ExecutionEngine(settings(), mock)
    a = eng.submit(intent(), ctx())
    b = eng.submit(intent(), ctx())
    assert a is b and a.status == "filled"
    assert mock.submit_calls == 1 and len(mock.orders) == 1
    assert a.bracket_qty == pytest.approx(0.5)
    assert a.bracket_status == "active"


def test_unknown_outcome_reconciles_never_resubmits():
    mock = MockExchange(unknown_first_submit=True)
    eng = ExecutionEngine(settings(), mock)
    state = eng.submit(intent(), ctx())
    assert state.status == "filled"          # adopted venue truth
    assert mock.submit_calls == 1            # never blind-resubmitted
    assert mock.query_calls >= 1
    actions = [e["action"] for e in eng.audit]
    assert "unknown_outcome" in actions and "reconciled" in actions


def test_partial_fill_bracket_adjusts_and_cancel_keeps_filled():
    mock = MockExchange(fill_fraction=0.4)
    eng = ExecutionEngine(settings(), mock)
    state = eng.submit(intent(), ctx())
    assert state.status == "partial"
    assert state.filled_qty == pytest.approx(0.2)
    assert state.bracket_qty == pytest.approx(0.2)
    assert state.bracket_status == "adjusted"
    cancelled = eng.cancel(state.client_order_id)
    assert cancelled.status == "cancelled"
    assert cancelled.bracket_qty == pytest.approx(0.2)
    assert cancelled.bracket_status == "adjusted"


def test_partial_then_complete_fill_bracket_grows():
    mock = MockExchange(fill_fraction=0.4)
    eng = ExecutionEngine(settings(), mock)
    state = eng.submit(intent(), ctx())
    mock.complete_fill(state.client_order_id)
    refreshed = eng.refresh(state.client_order_id)
    assert refreshed.status == "filled"
    assert refreshed.bracket_qty == pytest.approx(0.5)
    assert refreshed.bracket_status == "active"


def test_pre_trade_checks_block():
    eng = ExecutionEngine(settings(), MockExchange())
    s = eng.submit(intent(), ctx(expected_move_pct=0.0001))
    assert s.status == "rejected"
    assert "cost_exceeds_expected_move" in s.reason
    eng2 = ExecutionEngine(settings(), MockExchange())
    s2 = eng2.submit(intent(), ctx(open_positions=3))
    assert "max_concurrent_positions" in s2.reason
    eng3 = ExecutionEngine(settings(), MockExchange())
    s3 = eng3.submit(intent(),
                     ctx(daily_realized_pnl_usd=-500.0))
    assert "daily_loss_limit" in s3.reason


def test_kill_switch_blocks_and_cancels_open():
    mock = MockExchange(fill_fraction=0.4)
    eng = ExecutionEngine(settings(), mock)
    state = eng.submit(intent(), ctx())
    out = eng.set_kill_switch(True)
    assert out["kill_switch"] and state.client_order_id in out["cancelled"]
    blocked = eng.submit(intent("sig-2", "ETHUSDT"), ctx())
    assert blocked.status == "rejected"
    assert "kill_switch" in blocked.reason


def test_replace_cancels_first():
    mock = MockExchange(fill_fraction=0.4)
    eng = ExecutionEngine(settings(), mock)
    old = eng.submit(intent(), ctx())
    mock.fill_fraction = 1.0
    new = eng.replace(old.client_order_id, intent("sig-2", "ETHUSDT"),
                      ctx())
    assert mock.orders[old.client_order_id].status == "cancelled"
    assert new.status == "filled"


def _all_gates_open_settings(**override) -> Settings:
    base = dict(trading_mode="live", live_trading=True, live_ack=True,
                execution_ack_phrase=ACK_PHRASE,
                execution_max_capital_usd=500.0,
                execution_key_present=True,
                execution_trade_only_confirmed=True,
                execution_fee_tier_confirmed=True)
    base.update(override)
    return settings(**base)


def test_gate_matrix_each_missing_gate_blocks():
    full = evaluate_live_gates(_all_gates_open_settings(),
                               adapter_confirmed=True,
                               preflight_ok=True)
    # Every config gate open STILL blocked by the code-level flag.
    assert full.blockers == ("private_api_confirmed_code_flag",)
    assert not full.all_open
    assert ex.PRIVATE_API_CONFIRMED is False
    cases = [
        (dict(trading_mode="paper"), "trading_mode_live"),
        (dict(live_trading=False), "live_trading_flag"),
        (dict(live_ack=False), "live_ack_flag"),
        (dict(execution_ack_phrase="yes"), "ack_phrase_exact"),
        (dict(execution_max_capital_usd=0.0), "small_capital_cap"),
        (dict(execution_max_capital_usd=5000.0), "small_capital_cap"),
        (dict(execution_key_present=False),
         "trade_only_key_present"),
        (dict(execution_trade_only_confirmed=False),
         "trade_only_key_present"),
        (dict(execution_fee_tier_confirmed=False),
         "fee_tier_confirmed"),
        (dict(execution_kill_switch=True), "kill_switch_off"),
    ]
    for override, gate in cases:
        result = evaluate_live_gates(
            _all_gates_open_settings(**override),
            adapter_confirmed=True, preflight_ok=True)
        assert gate in result.blockers, override
        assert not result.all_open
    # adapter / preflight gates
    assert "adapter_confirmed" in evaluate_live_gates(
        _all_gates_open_settings(), preflight_ok=True).blockers
    assert "preflight_ok" in evaluate_live_gates(
        _all_gates_open_settings(),
        adapter_confirmed=True).blockers
    # defaults: nearly everything closed
    default = evaluate_live_gates(settings())
    assert len(default.blockers) >= 8


def test_live_mode_refused_at_startup_even_with_gates():
    with pytest.raises(RuntimeError, match="UNCONFIRMED"):
        _all_gates_open_settings().assert_safe_mode()


def test_lbank_skeleton_raises_and_lists_questions():
    adapter = LBankPrivateAdapter()
    assert adapter.confirmed is False
    with pytest.raises(PrivateApiNotConfirmed):
        adapter.submit(intent())
    with pytest.raises(PrivateApiNotConfirmed):
        adapter.query("x")
    with pytest.raises(PrivateApiNotConfirmed):
        adapter.cancel("x")
    questions = " ".join(adapter.support_questions).lower()
    for needle in ("clientorderid", "stop-loss", "testnet",
                   "rate limit", "fee", "withdrawal"):
        assert needle in questions


def test_no_network_imports_in_execution_path():
    src = inspect.getsource(ex)
    for banned in ("import httpx", "import requests", "import socket",
                   "urllib", "http.client", "websocket"):
        assert banned not in src


def test_paper_bridge_and_audit_ledger(tmp_path):
    s = settings(paper_enable=True)
    store = SignalsStore(tmp_path / "signals.db")
    paper = PaperTradingEngine(s, store)
    bridge = PaperAdapterBridge(paper)
    cand, dec = candidate(), decision()
    bridge.register(cand, dec, PaperQuote(
        symbol="BTCUSDT", ts_ms=T0, last_price=100.0,
        bid=99.9, ask=100.1))
    eng = ExecutionEngine(s, bridge,
                          audit_sink=store.save_execution_audit)
    state = eng.submit(intent(), ctx())
    assert state.status in ("filled", "partial", "submitted")
    assert state.filled_qty > 0
    again = eng.submit(intent(), ctx())
    assert again is state  # idempotent through the bridge too
    summary = store.execution_audit_summary()
    assert summary["entries"] >= 1
    assert summary["by_adapter"].get("paper", 0) >= 1
    status = execution_status(tmp_path / "signals.db", s)
    assert status["live_possible"] is False
    assert status["audit"]["entries"] >= 1
    store.close()


def test_preflight_checks():
    ok = preflight(_all_gates_open_settings(),
                   ctx(available_capital_usd=500.0))
    assert ok["ok"]
    bad = preflight(settings(), ctx())
    assert not bad["ok"]
    assert not bad["checks"]["capital_within_cap"]
