"""Stage 7 paper-trading tests: offline synthetic quotes only."""
from __future__ import annotations

import inspect

import pytest

from config.settings import Settings
from dashboard.queries import paper_status
from strategy.models import RiskDecision, SignalCandidate
from strategy.paper import (PaperQuote, PaperTradingEngine,
                            compare_paper_backtest)
from strategy.store import SignalsStore

T0 = 1_700_000_000_000


def settings(**kw) -> Settings:
    base = dict(
        min_request_interval_s=0.0, paper_enable=True,
        paper_starting_equity_usd=10_000.0,
        shadow_risk_pct=0.005, shadow_max_leverage=3.0,
        shadow_max_positions=3, shadow_taker_fee_rate=0.0006,
        shadow_slippage_bps=2.0, shadow_timeout_s=3600.0,
        paper_order_expiry_s=0.0,
    )
    base.update(kw)
    return Settings(**base)


def candidate(signal_id="sig-1", symbol="BTCUSDT", direction="long",
              hypothesis="momentum", category="crypto",
              decision_ts=T0) -> SignalCandidate:
    return SignalCandidate(
        signal_id=signal_id, run_id="test", symbol=symbol,
        category=category, hypothesis=hypothesis, direction=direction,
        decision_ts_ms=decision_ts, reference_price=100.0,
        stop_distance_pct=0.01, target_distance_pct=0.02,
        rule_score=80.0, status="open")


def approved(c: SignalCandidate) -> RiskDecision:
    return RiskDecision(c.signal_id, c.decision_ts_ms, "APPROVE", (),
                        qty=1.0, notional_usd=100.0, leverage=0.01,
                        risk_usd=50.0)


def quote(ts_s=10, last=100.0, bid=99.9, ask=100.1, funding=0.0,
          symbol="BTCUSDT", low=None, high=None) -> PaperQuote:
    return PaperQuote(symbol=symbol, ts_ms=T0 + int(ts_s * 1000),
                      last_price=last, bid=bid, ask=ask,
                      funding_rate=funding, fee_interval_s=28_800,
                      low=low, high=high)


def open_position(engine, c=None, q=None):
    c = c or candidate()
    order = engine.submit_signal_quote(c, approved(c), q or quote())
    fills = engine.process_quote(q or quote())
    return order, fills


def test_hand_computed_accounting_entry_funding_exit():
    store = SignalsStore(":memory:")
    engine = PaperTradingEngine(
        settings(shadow_timeout_s=32_400.0), store)
    c = candidate()
    q0 = quote(10, funding=0.0001)
    order = engine.submit_signal_quote(c, approved(c), q0)
    # entry estimate: ask 100.1 + 2bps slippage; risk $50 / 1% stop
    entry = 100.1 * 1.0002
    qty = 50.0 / (entry * 0.01)
    assert order.qty == pytest.approx(qty)
    fills = engine.process_quote(q0)
    assert len(fills) == 1 and fills[0]["price"] == pytest.approx(entry)
    entry_fee = qty * entry * 0.0006
    margin = qty * entry / 3.0
    snap = engine.account_snapshot()
    assert snap["cash_usd"] == pytest.approx(10_000 - margin - entry_fee)
    assert snap["margin_usd"] == pytest.approx(margin)
    assert snap["realized_pnl_usd"] == pytest.approx(-entry_fee)
    pos = engine.positions(statuses=("open",))[0]
    assert pos.leverage == pytest.approx(qty * entry / 10_000)
    assert pos.leverage <= 3.0

    # one funding interval at +0.01%: long pays on entry notional
    engine.process_quote(quote(10 + 28_800, last=101.0, bid=100.9,
                               ask=101.1, funding=0.0001))
    funding = 0.0001 * qty * entry
    snap = engine.account_snapshot()
    assert snap["funding_usd"] == pytest.approx(funding)
    assert snap["cash_usd"] == pytest.approx(
        10_000 - margin - entry_fee - funding)

    # timeout exit at last 101 minus slippage (timeout is 3600s, so
    # use a later quote; funding accrues for the extra hour too)
    engine.process_quote(quote(10 + 28_800 + 3600, last=101.0,
                               bid=100.9, ask=101.1, funding=0.0))
    pos = engine.positions(statuses=("closed",))[0]
    assert pos.exit_reason == "timeout"
    exit_price = 101.0 * (1 - 0.0002)
    gross = qty * (exit_price - entry)
    exit_fee = qty * exit_price * 0.0006
    # extra hour funding at rate 0 (quote funding=0) adds nothing,
    # but the accrual to that quote used the new rate: no extra cost
    net = gross - entry_fee - exit_fee - funding
    assert pos.gross_pnl == pytest.approx(gross)
    assert pos.fees_usd == pytest.approx(entry_fee + exit_fee)
    assert pos.net_pnl == pytest.approx(net)
    snap = engine.account_snapshot()
    assert snap["margin_usd"] == pytest.approx(0.0)
    assert snap["cash_usd"] == pytest.approx(10_000 + net)
    assert snap["equity_usd"] == pytest.approx(10_000 + net)
    ledger = store.conn.execute(
        "SELECT COALESCE(SUM(amount_usd),0) FROM pnl_ledger "
        "WHERE account_id='paper-main'").fetchone()[0]
    assert ledger == pytest.approx(net)


def test_partial_fills_across_quotes():
    engine = PaperTradingEngine(
        settings(paper_fill_fraction=0.4), SignalsStore(":memory:"))
    c = candidate()
    order = engine.submit_signal_quote(c, approved(c), quote(10))
    total = order.qty
    f1 = engine.process_quote(quote(10))
    assert f1[0]["qty"] == pytest.approx(total * 0.4)
    assert engine.orders()[0].status == "pending"
    f2 = engine.process_quote(quote(20, last=100.2, bid=100.1, ask=100.3))
    assert f2[0]["qty"] == pytest.approx(total * 0.4)
    f3 = engine.process_quote(quote(30, last=100.4, bid=100.3, ask=100.5))
    assert f3[0]["qty"] == pytest.approx(total * 0.2)
    done = engine.orders()[0]
    assert done.status == "filled"
    assert done.filled_qty == pytest.approx(total)
    pos = engine.positions(statuses=("open",))[0]
    assert pos.qty == pytest.approx(total)
    # weighted-average entry across the three simulated fills
    prices = [f[0]["price"] for f in (f1, f2, f3)]
    expected = (prices[0] * 0.4 + prices[1] * 0.4 + prices[2] * 0.2)
    assert pos.entry_price == pytest.approx(expected)


def test_idempotent_submit_and_duplicate_quote():
    store = SignalsStore(":memory:")
    engine = PaperTradingEngine(settings(), store)
    c = candidate()
    o1 = engine.submit_signal_quote(c, approved(c), quote(10))
    o2 = engine.submit_signal_quote(c, approved(c), quote(10))
    assert o1.order_id == o2.order_id
    assert len(engine.orders()) == 1
    assert len(engine.process_quote(quote(10))) == 1
    assert engine.process_quote(quote(10)) == []  # same quote again
    assert store.conn.execute(
        "SELECT COUNT(*) FROM fills").fetchone()[0] == 1
    assert len(engine.positions(statuses=("open",))) == 1


def test_restart_recovery_open_and_pending(tmp_path):
    path = tmp_path / "signals.db"
    s = settings(paper_fill_fraction=0.5)
    store = SignalsStore(path)
    engine = PaperTradingEngine(s, store)
    c = candidate()
    engine.submit_signal_quote(c, approved(c), quote(10))
    engine.process_quote(quote(10))  # half filled, order pending
    cash_before = engine.account.cash_usd
    store.close()

    store2 = SignalsStore(path)
    engine2 = PaperTradingEngine(s, store2)
    assert engine2.account.cash_usd == pytest.approx(cash_before)
    assert len(engine2.positions(statuses=("open",))) == 1
    assert len(engine2.orders(statuses=("pending",))) == 1
    fills = engine2.process_quote(quote(20))
    assert len(fills) == 1
    assert engine2.orders()[0].status == "filled"
    # duplicate resubmit after restart still idempotent
    again = engine2.submit_signal_quote(c, approved(c), quote(30))
    assert again.status == "filled"
    assert len(engine2.orders()) == 1
    store2.close()


def test_kill_switch_blocks_entries_and_flattens():
    engine = PaperTradingEngine(settings(), SignalsStore(":memory:"))
    open_position(engine)
    assert len(engine.positions(statuses=("open",))) == 1
    result = engine.set_kill_switch(
        True, flatten=True, ts_ms=T0 + 20_000,
        quotes={"BTCUSDT": quote(20, last=100.5, bid=100.4, ask=100.6)})
    assert result["kill_switch"] is True
    assert engine.positions(statuses=("open",)) == []
    closed = engine.positions(statuses=("closed",))[0]
    assert closed.exit_reason == "kill_switch"
    c2 = candidate(signal_id="sig-2", decision_ts=T0 + 30_000)
    rejected = engine.submit_signal_quote(
        c2, approved(c2), quote(30))
    assert rejected.status == "rejected"
    assert rejected.reason == "kill_switch"
    audit = engine.store.conn.execute(
        "SELECT COUNT(*) FROM paper_audit "
        "WHERE action='paper_kill_switch'").fetchone()[0]
    assert audit == 1


def test_sl_first_when_range_touches_both():
    engine = PaperTradingEngine(settings(), SignalsStore(":memory:"))
    open_position(engine)
    pos = engine.positions(statuses=("open",))[0]
    # range spans both SL (~99.12) and TP (~102.12): SL assumed first
    engine.process_quote(quote(20, last=100.0, low=98.0, high=103.0))
    closed = engine.positions(statuses=("closed",))[0]
    assert closed.exit_reason == "stop_loss"
    assert closed.net_pnl < 0
    assert closed.exit_price == pytest.approx(
        pos.stop_loss * (1 - 0.0002))


def test_risk_veto_max_concurrent_and_unapproved():
    engine = PaperTradingEngine(
        settings(shadow_max_positions=1,
                 shadow_max_category_positions=1), SignalsStore(":memory:"))
    open_position(engine)
    c2 = candidate(signal_id="sig-2", symbol="ETHUSDT",
                   decision_ts=T0 + 5_000)
    order = engine.submit_signal_quote(
        c2, approved(c2), quote(20, symbol="ETHUSDT"))
    assert order.status == "rejected"
    assert order.reason == "max_concurrent_positions"
    vetoed = candidate(signal_id="sig-3", symbol="SOLUSDT",
                       decision_ts=T0 + 6_000)
    vetoed.status = "vetoed"
    order3 = engine.submit_signal_quote(
        vetoed, RiskDecision("sig-3", T0, "VETO", ("kill_switch",)),
        quote(20, symbol="SOLUSDT"))
    assert order3.status == "rejected"
    assert order3.reason == "shadow_not_approved"


def test_safety_live_blocked_and_no_network_surface():
    with pytest.raises(RuntimeError):
        PaperTradingEngine(
            settings(trading_mode="live", live_trading=True,
                     live_ack=True), SignalsStore(":memory:"))
    with pytest.raises(RuntimeError):
        settings(trading_mode="live").assert_safe_mode()
    with pytest.raises(RuntimeError):
        PaperTradingEngine(settings(paper_enable=False),
                           SignalsStore(":memory:"))
    import strategy.paper as paper_module
    imports = [line for line in inspect.getsource(paper_module)
               .splitlines() if line.startswith(("import ", "from "))]
    for banned in ("httpx", "requests", "socket", "urllib",
                   "lbank_client"):
        assert not any(banned in line for line in imports)
    # TRADING_MODE=paper alone enables the stage
    engine = PaperTradingEngine(
        settings(paper_enable=False, trading_mode="paper"),
        SignalsStore(":memory:"))
    assert engine.account_snapshot()["equity_usd"] == 10_000.0


def test_comparison_divergence_missed_extra():
    def trade(sig, decision, entry, exit_, qty, fees, net,
              reason="take_profit"):
        return {"position_id": sig, "signal_id": sig,
                "symbol": "BTCUSDT", "category": "crypto",
                "hypothesis": "momentum", "direction": "long",
                "decision_ts_ms": decision, "entry_ts_ms": decision + 10,
                "exit_ts_ms": decision + 100, "entry_price": entry,
                "exit_price": exit_, "exit_reason": reason, "qty": qty,
                "notional_usd": qty * entry, "leverage": 0.5,
                "gross_pnl": net + fees, "fees_usd": fees,
                "funding_usd": 0.0, "slippage_est_usd": 1.0,
                "net_pnl": net}
    paper = [trade("p1", T0, 100.2, 101.8, 40.0, 5.0, 55.0),
             trade("p2", T0 + 1000, 100.0, 99.0, 10.0, 1.0, -11.0,
                   reason="stop_loss")]
    backtest = [trade("b1", T0, 100.1, 102.0, 50.0, 6.0, 89.0),
                trade("b3", T0 + 2000, 100.0, 101.0, 10.0, 1.0, 9.0)]
    report = compare_paper_backtest(
        paper, backtest, start_ms=T0, end_ms=T0 + 10_000,
        equity_usd=10_000.0)
    assert report["paper"]["trades"] == 2
    assert report["backtest"]["trades"] == 2
    assert report["net_pnl_diff_usd"] == pytest.approx(44.0 - 98.0)
    assert len(report["matched"]) == 1
    reasons = report["matched"][0]["reasons"]
    assert "partial_fill_or_size_difference" in reasons
    assert "entry_fill_price_difference" in reasons
    assert "fee_difference" in reasons
    assert len(report["missed_in_paper"]) == 1
    assert len(report["extra_in_paper"]) == 1


def test_dashboard_paper_status_read_only(tmp_path):
    path = tmp_path / "signals.db"
    store = SignalsStore(path)
    engine = PaperTradingEngine(settings(), store)
    open_position(engine)
    store.close()
    status = paper_status(path, "paper-main")
    assert status["available"] is True
    assert status["account"]["account_id"] == "paper-main"
    assert len(status["open_positions"]) == 1
    assert len(status["recent_orders"]) == 1
    assert len(status["recent_fills"]) == 1
    assert status["order_status"] == {"filled": 1}
    assert "not" in status["note"] and "exchange-verified" in status["note"]
    assert paper_status(tmp_path / "missing.db")["available"] is False


def test_collector_wires_paper_when_enabled(tmp_path):
    from data.collector import Collector
    from data.storage import Storage
    s = settings(shadow_enable=False)  # paper forces shadow source on
    storage = Storage(tmp_path / "bot.db")
    collector = Collector(s, storage, lbank=object())  # type: ignore[arg-type]
    try:
        assert collector.paper is not None
        assert collector.shadow is not None
        assert collector.shadow.paper_engine is collector.paper
    finally:
        collector.close()
        storage.close()
