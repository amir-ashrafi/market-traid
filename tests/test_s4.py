"""S4 backtest/calibration tests: offline synthetic data only."""
from __future__ import annotations

import json
import math

import pytest

from config.settings import Settings
from data.models import (MarketSnapshot, OrderBookLevel,
                         OrderBookSnapshot, SymbolInfo)
from dashboard.queries import backtest_status
from strategy.backtest import (BacktestConfig, HistoryTimeline,
                               HistoryVersion, data_quality_report,
                               iter_db_events, make_splits, parse_ts_ms,
                               run_backtest_db, run_backtest_events,
                               run_sensitivity, walk_forward_folds,
                               write_equity_csv, write_json,
                               write_trades_csv)
from strategy.calibration import (CalibrationSample, brier_score,
                                  evaluate_calibration, fit_isotonic,
                                  fit_platt, reliability_bins)
from strategy.metrics import TradeRecord, compute_metrics, daily_sharpe, \
    equity_curve, max_drawdown

T0 = 1_700_000_000_000
DAY = 86_400_000


def settings(**kw) -> Settings:
    base = dict(
        min_request_interval_s=0.0,
        shadow_warmup_samples=10, shadow_window_samples=60,
        shadow_min_turnover_usd=0.0, shadow_price_z_threshold=2.5,
        shadow_volume_z_threshold=1.5, shadow_min_abs_return=0.002,
        shadow_cooldown_s=300.0, shadow_timeout_s=600.0,
        shadow_equity_usd=10_000.0, shadow_risk_pct=0.005,
        backtest_embargo_s=60.0,
    )
    base.update(kw)
    return Settings(**base)


def snap(symbol="BTCUSDT", ts_s=0, price=100.0, turnover=1_000_000.0,
         funding=0.0, quality="recv") -> MarketSnapshot:
    ts = T0 + int(ts_s * 1000)
    return MarketSnapshot(
        symbol=symbol, ts_ms=ts, last_price=price, marked_price=price,
        underlying_price=price, funding_rate=funding,
        next_fee_time_ms=ts + 28_800_000, fee_interval_s=28_800,
        volume_24h=turnover / price, turnover_24h=turnover,
        open_24h=price, high_24h=price, low_24h=price,
        last_time_s=ts // 1000, instrument_status="1",
        request_ts_ms=ts - 50,
        recv_ts_ms=ts if quality == "recv" else None,
        ts_quality=quality)


def book(symbol="BTCUSDT", ts_s=0, bid=99.9, ask=100.1) -> OrderBookSnapshot:
    ts = T0 + int(ts_s * 1000)
    return OrderBookSnapshot(
        symbol=symbol, ts_ms=ts, depth=2,
        bids=(OrderBookLevel(bid, 10.0), OrderBookLevel(bid - 0.1, 5.0)),
        asks=(OrderBookLevel(ask, 8.0), OrderBookLevel(ask + 0.1, 4.0)),
        request_ts_ms=ts - 50, recv_ts_ms=ts, ts_quality="recv")


def pump_events(cycles=1):
    """Deterministic synthetic pump(s): baseline, pump, entry, TP/SL."""
    events = []
    price = 100.0
    for cycle in range(cycles):
        start = cycle * 1000
        for i in range(15):
            p = price * (1.0005 if i % 2 else 1.0)
            events.append(snap(ts_s=start + i * 10, price=p,
                               turnover=1_000_000.0 + i * 1000.0))
        events.append(snap(ts_s=start + 150, price=price * 1.02,
                           turnover=2_000_000.0))
        events.append(book(ts_s=start + 155, bid=price * 1.019,
                           ask=price * 1.021))
        events.append(snap(ts_s=start + 160, price=price * 1.02,
                           turnover=2_001_000.0))
        events.append(snap(ts_s=start + 170, price=price * 1.04,
                           turnover=2_002_000.0))
        price *= 1.04
    return events


def trade(net, exit_day=0, hypothesis="momentum", r=None, fees=1.0):
    ts = T0 + exit_day * DAY
    return TradeRecord(
        position_id=f"p{exit_day}-{net}", signal_id=f"s{exit_day}-{net}",
        symbol="BTCUSDT", category="crypto", hypothesis=hypothesis,
        direction="long", mode="core", rule_score=60.0,
        decision_ts_ms=ts - 1000, entry_ts_ms=ts - 500, exit_ts_ms=ts,
        entry_price=100.0, exit_price=101.0, exit_reason="take_profit",
        qty=1.0, notional_usd=100.0, leverage=0.01,
        gross_pnl=net + fees, fees_usd=fees, funding_usd=0.0,
        slippage_est_usd=0.5, net_pnl=net, r_multiple=r)


# ---------------------------------------------------------------- metrics
def test_metrics_hand_computed():
    trades = [trade(100.0, 0, r=2.0), trade(-50.0, 1, "fade", r=-1.0),
              trade(30.0, 2, r=0.6)]
    m = compute_metrics(trades, equity_usd=1000.0, start_ms=T0,
                        end_ms=T0 + 3 * DAY, min_trades=30)
    assert m["net_pnl_usd"] == pytest.approx(80.0)
    assert m["return_pct"] == pytest.approx(0.08)
    assert m["win_rate"] == pytest.approx(2 / 3)
    assert m["profit_factor"] == pytest.approx(130.0 / 50.0)
    assert m["expectancy_usd"] == pytest.approx(80.0 / 3)
    assert m["max_drawdown_usd"] == pytest.approx(50.0)
    assert m["max_drawdown_pct"] == pytest.approx(50.0 / 1100.0)
    assert m["fees_usd"] == pytest.approx(3.0)
    assert m["r_multiple"]["median"] == pytest.approx(0.6)
    assert m["by_hypothesis"]["momentum"]["trades"] == 2
    assert m["by_hypothesis"]["fade"]["net_pnl_usd"] == pytest.approx(-50.0)
    assert m["tiny_sample"] is True
    curve = equity_curve(trades, 1000.0, start_ms=T0)
    assert [c["equity_usd"] for c in curve] == [1000.0, 1100.0, 1050.0, 1080.0]
    assert max_drawdown(curve)["max_drawdown_usd"] == pytest.approx(50.0)


def test_sharpe_and_profit_factor_undefined_cases():
    out = daily_sharpe([trade(10.0, 0)], 1000.0, T0, T0 + DAY)
    assert out["sharpe_daily_annualized"] is None
    trades = [trade(100.0, 0), trade(-50.0, 1), trade(30.0, 2)]
    out = daily_sharpe(trades, 1000.0, T0, T0 + 3 * DAY)
    returns = [0.1, -50 / 1100, 30 / 1050]
    mean = sum(returns) / 3
    std = math.sqrt(sum((r - mean) ** 2 for r in returns) / 2)
    assert out["sharpe_daily_annualized"] == pytest.approx(
        mean / std * math.sqrt(365))
    only_wins = compute_metrics([trade(10.0, 0)], equity_usd=1000.0,
                                start_ms=T0, end_ms=T0 + DAY)
    assert only_wins["profit_factor"] is None
    json.dumps(only_wins)  # JSON-safe, no inf


# ------------------------------------------------------------- calibration
def _samples(pairs):
    return [CalibrationSample(signal_id=f"s{i}", rule_score=score,
                              win=win, decision_ts_ms=T0 + i,
                              closed_ts_ms=T0 + i + 1)
            for i, (score, win) in enumerate(pairs)]


def test_calibration_platt_isotonic_brier_bins():
    train = _samples([(30, False)] * 8 + [(30, True)] * 2
                     + [(70, True)] * 8 + [(70, False)] * 2)
    platt = fit_platt(train)
    assert platt.predict(70) > platt.predict(30)
    assert 0 < platt.predict(30) < 0.5 < platt.predict(70) < 1
    iso = fit_isotonic(train)
    assert iso.predict(30) == pytest.approx(0.2)
    assert iso.predict(70) == pytest.approx(0.8)
    assert iso.predict(50) == pytest.approx(0.2)   # step function
    # PAVA pools non-monotone blocks
    pooled = fit_isotonic(_samples([(10, True), (20, False),
                                    (30, True)]))
    probs = [pooled.predict(s) for s in (10, 20, 30)]
    assert probs == sorted(probs)
    assert brier_score([1.0, 0.0], [True, False]) == 0.0
    assert brier_score([0.5, 0.5], [True, False]) == pytest.approx(0.25)
    ev = evaluate_calibration(iso, train, bins=10, min_samples=30)
    assert ev["tiny_sample"] is True
    assert ev["brier_calibrated"] < ev["brier_raw_score"]
    bins = reliability_bins(train, [iso.predict(s.rule_score)
                                    for s in train], bins=10)
    assert sum(b["n"] for b in bins) == len(train)
    assert len(bins) == 10


def test_splits_embargo_and_walk_forward():
    splits = make_splits(T0, T0 + 100 * DAY, embargo_ms=DAY)
    assert [s.name for s in splits] == ["train", "validation", "test"]
    assert splits[1].start_ms - splits[0].end_ms == DAY
    assert splits[2].start_ms - splits[1].end_ms == DAY
    folds = walk_forward_folds(T0, T0 + 100 * DAY, folds=3,
                               embargo_ms=DAY)
    assert len(folds) == 3
    for fold in folds:
        assert fold["validation"].start_ms - fold["train"].end_ms == DAY
        assert fold["test"].start_ms - fold["validation"].end_ms == DAY
    assert folds[1]["train"].end_ms > folds[0]["train"].end_ms


def test_parse_ts_ms():
    assert parse_ts_ms(str(T0)) == T0
    assert parse_ts_ms(str(T0 // 1000)) == T0
    assert parse_ts_ms("2023-11-14T22:13:20Z") == T0


# ------------------------------------------------------------------ runner
def test_backtest_synthetic_deterministic_and_exports(tmp_path):
    events = pump_events()
    cfg = BacktestConfig(run_id="bt", start_ms=T0, end_ms=T0 + 200_000)
    result = run_backtest_events(lambda: list(events), settings(), cfg)
    again = run_backtest_events(lambda: list(events), settings(), cfg)
    assert result.metrics == again.metrics
    assert result.signals["signals"] == 2
    assert result.metrics["trades"] == 2
    assert result.metrics["tiny_sample"] is True
    assert result.metrics["by_hypothesis"]["momentum"]["net_pnl_usd"] > 0
    assert result.metrics["by_hypothesis"]["fade"]["net_pnl_usd"] < 0
    assert [s["name"] for s in result.splits] == [
        "train", "validation", "test"]
    assert set(result.calibration["methods"]) == {"platt", "isotonic"}
    assert result.assumptions["legacy_rows"].startswith("excluded")
    out = write_json(result, tmp_path / "bt.json")
    payload = json.loads(out.read_text())
    assert payload["metrics"]["trades"] == 2
    assert len(payload["trades"]) == 2
    assert write_equity_csv(result, tmp_path / "eq.csv").exists()
    trades_csv = write_trades_csv(result, tmp_path / "tr.csv").read_text()
    assert "momentum" in trades_csv and "fade" in trades_csv


def test_cost_sensitivity_monotonic():
    events = pump_events()
    cfg = BacktestConfig(run_id="bt", start_ms=T0, end_ms=T0 + 200_000)
    # Multipliers stay inside the cost gate so the trade set is
    # unchanged and net PnL must fall monotonically with costs.
    variations = [{"fee_mult": 0.0}, {"fee_mult": 0.5},
                  {"fee_mult": 1.0}, {"slippage_mult": 2.0}]
    out = run_sensitivity(lambda: list(events), settings(), cfg,
                          variations)
    nets = [o["metrics"]["net_pnl_usd"] for o in out]
    assert nets[0] > nets[1] > nets[2]      # higher fees, lower net
    assert nets[3] < nets[2]                # higher slippage, lower net
    assert all("overfitting" in o["note"] for o in out)


def _fixture_db(tmp_path):
    from data.storage import Storage
    db = tmp_path / "bot.db"
    storage = Storage(db)
    storage.save_symbols([SymbolInfo(
        symbol="BTCUSDT", base="BTC", price_tick=0.1, volume_tick=0.001,
        min_order_volume=0.001, max_order_volume=100.0,
        min_order_cost=5.0, max_leverage=50.0, price_limit_upper=0.0,
        price_limit_lower=0.0, need_suspend=0)], ts=T0)
    for ev in pump_events():
        if isinstance(ev, MarketSnapshot):
            storage.save_market([ev])
        else:
            storage.save_orderbook(ev)
    # legacy request-start row that must be excluded by default
    storage.save_market([snap(ts_s=300, price=200.0,
                              turnover=9_000_000.0,
                              quality="request_start")])
    storage.close()
    return db


def test_db_backtest_legacy_exclusion_and_quality(tmp_path):
    db = _fixture_db(tmp_path)
    cfg = BacktestConfig(run_id="bt", start_ms=T0, end_ms=T0 + 400_000)
    events = list(iter_db_events(db, cfg, settings()))
    market = [e for e in events if isinstance(e, MarketSnapshot)]
    assert all(e.recv_ts_ms is not None for e in market)
    assert max(e.last_price for e in market) < 110.0   # legacy excluded
    lagged = BacktestConfig(run_id="bt", start_ms=T0,
                            end_ms=T0 + 400_000,
                            include_legacy_lag_ms=60_000)
    lagged_events = list(iter_db_events(db, lagged, settings()))
    legacy = [e for e in lagged_events
              if isinstance(e, MarketSnapshot) and e.last_price == 200.0]
    assert legacy and legacy[0].recv_ts_ms == T0 + 360_000

    quality = data_quality_report(db, cfg, settings(),
                                  history=[])
    assert quality["market_legacy_rows_in_range"] == 1
    assert quality["sufficient_for_edge_conclusions"] is False
    assert any("legacy" in w for w in quality["warnings"])

    result = run_backtest_db(db, settings(), cfg)
    assert result.metrics["trades"] == 2
    assert result.event_counts["market"] == len(market)


def test_history_timeline_point_in_time():
    versions = [
        HistoryVersion("BTCUSDT", T0, "crypto", True, "observed"),
        HistoryVersion("BTCUSDT", T0 + 100_000, "stock", True,
                       "observed"),
        HistoryVersion("BTCUSDT", T0 + 200_000, "stock", False,
                       "observed"),
    ]
    timeline = HistoryTimeline(versions)
    assert timeline.category_at("BTCUSDT", T0 + 50_000) == "crypto"
    assert timeline.category_at("BTCUSDT", T0 + 150_000) == "stock"
    assert timeline.present_at("BTCUSDT", T0 + 250_000) is False
    assert timeline.advance(T0 + 50_000) == {"BTCUSDT": "crypto"}
    assert timeline.advance(T0 + 150_000) == {"BTCUSDT": "stock"}


def test_cli_smoke_and_persistence(tmp_path, capsys):
    from backtest import main
    db = _fixture_db(tmp_path)
    signals_db = tmp_path / "signals.db"
    out_json = tmp_path / "out.json"
    rc = main(["--db", str(db), "--run-id", "cli-bt",
               "--start", str(T0), "--end", str(T0 + 400_000),
               "--signals-db", str(signals_db),
               "--out-json", str(out_json),
               "--equity-csv", str(tmp_path / "eq.csv"),
               "--trades-csv", str(tmp_path / "tr.csv"),
               "--embargo-s", "60", "--warmup", "10", "--price-z", "2.5",
               "--volume-z", "1.5", "--min-turnover", "0",
               "--sensitivity", "fee=0.5,2"])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "closed trades: 2" in printed
    assert "sensitivity" in printed
    payload = json.loads(out_json.read_text())
    assert payload["metrics"]["trades"] == 2
    assert len(payload["sensitivity"]) == 2
    status = backtest_status(signals_db)
    assert status["available"] is True
    assert status["run_id"] == "cli-bt"
    assert {c["method"] for c in status["calibration_models"]} == {
        "platt", "isotonic"}
    # calibrated probabilities stored separately; raw scores untouched
    import sqlite3
    conn = sqlite3.connect(signals_db)
    probs = conn.execute(
        "SELECT COUNT(*) FROM calibrated_probabilities").fetchone()[0]
    raw = conn.execute(
        "SELECT COUNT(*) FROM signals WHERE probability IS NOT NULL"
    ).fetchone()[0]
    conn.close()
    assert probs > 0
    assert raw == 0
    assert main(["--db", str(tmp_path / "missing.db")]) == 2
