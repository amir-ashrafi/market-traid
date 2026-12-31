"""Labeling factory tests (improvement Stage 1, offline/synthetic).

Known paths: TP hit, SL hit (SL-first), timeout, gap -> unknown,
horizon not elapsed -> pending, depth-walk VWAP hand-computed,
insufficient depth -> unfilled, idempotent rerun, vetoed signals
labeled too, sources never written.
"""
from __future__ import annotations

import json
import sqlite3

import pytest

from strategy.labeling import (BookPoint, LabelConfig, MarketPoint,
                               label_signal, run_labeling,
                               summarize_labels, walk_book)

T0 = 1_700_000_000_000
STEP = 10_000  # 10s polls


def _market(prices, start=T0, funding=0.0):
    points = [MarketPoint(start + i * STEP, p, funding, 28_800)
              for i, p in enumerate(prices)]
    return points, [p.ts_ms for p in points]


def _signal(**over):
    base = {"signal_id": "s1", "symbol": "BTCUSDT",
            "hypothesis": "momentum", "direction": "long",
            "decision_ts": T0 - 5_000, "status": "vetoed",
            "stop_distance_pct": 0.01, "target_distance_pct": 0.02}
    base.update(over)
    return base


def _config(**over):
    base = dict(horizons_min=(1,), taker_fee_rate=0.0006,
                slippage_bps=0.0, pessimistic_spread_bps=0.0)
    base.update(over)
    return LabelConfig(**base)


def _label(prices, config=None, books=(), dataset_end=None, **sig_over):
    market, market_ts = _market(prices)
    book_ts = [b.ts_ms for b in books]
    end = dataset_end if dataset_end is not None else market_ts[-1]
    return label_signal(_signal(**sig_over), market, market_ts,
                        list(books), book_ts, end,
                        config or _config())[0]


def test_take_profit_hit():
    # entry 100 at T0, rises through +2% target within 1 minute
    lab = _label([100.0, 100.5, 101.0, 102.5, 103.0, 103.0, 103.0])
    assert lab.status == "labeled" and lab.outcome == "take_profit"
    assert lab.exit_ref_price == pytest.approx(
        lab.entry_fill_price * 1.02)
    assert lab.net_return > 0
    assert lab.mfe == pytest.approx(0.025)


def test_stop_loss_hit_and_sl_first():
    lab = _label([100.0, 99.5, 98.9, 103.0, 103.0, 103.0, 103.0])
    assert lab.status == "labeled" and lab.outcome == "stop_loss"
    assert lab.net_return < 0  # loser kept, not hidden
    assert lab.mae == pytest.approx(-0.011)


def test_timeout_net_decomposition():
    lab = _label([100.0] + [100.4] * 6)
    assert lab.outcome == "timeout"
    assert lab.gross_return == pytest.approx(0.004)
    assert lab.fee_paid == pytest.approx(0.0006 * 2, rel=0.01)
    assert lab.net_return == pytest.approx(
        lab.gross_return - lab.slippage_estimate - lab.fee_paid
        - lab.funding_paid)


def test_gap_in_horizon_unknown():
    market, market_ts = _market([100.0, 100.1, 100.2])
    # jump 10 minutes: gap inside the 15m horizon
    later = MarketPoint(T0 + 600_000, 101.0, 0.0, 28_800)
    market.append(later)
    market_ts.append(later.ts_ms)
    lab = label_signal(_signal(), market, market_ts, [], [],
                       later.ts_ms, _config(horizons_min=(15,)))[0]
    assert lab.status == "unknown" and lab.reason == "gap_in_horizon"
    assert lab.net_return is None


def test_pending_vs_unknown_missing_exit():
    prices = [100.0, 100.1, 100.2]  # only 20s of path
    pending = _label(prices)  # dataset ends before horizon
    assert pending.status == "pending"
    assert pending.reason == "horizon_not_elapsed"
    unknown = _label(prices, dataset_end=T0 + 3_600_000)
    assert unknown.status == "unknown"
    assert unknown.reason == "missing_exit_snapshot"


def test_entry_gap_unknown():
    lab = _label([100.0] * 8, decision_ts=T0 - 120_000)
    assert lab.status == "unknown" and lab.reason == "entry_gap"


def test_walk_book_vwap_hand_computed():
    asks = [(100.0, 1.0), (101.0, 2.0), (103.0, 5.0)]
    fill = walk_book(asks, "buy", 2.0)
    assert not fill.unfilled
    assert fill.vwap == pytest.approx((100.0 + 101.0) / 2)
    assert fill.levels_used == 2
    bids = [(99.0, 1.0), (98.0, 3.0)]
    fill = walk_book(bids, "sell", 2.0)
    assert fill.vwap == pytest.approx((99.0 + 98.0) / 2)


def test_walk_book_unfilled_not_forced():
    fill = walk_book([(100.0, 0.5)], "buy", 10.0)
    assert fill.unfilled and fill.vwap is None
    assert fill.filled_qty == pytest.approx(0.5)


def test_book_depth_fill_and_unfilled_label():
    book = BookPoint(T0, bids=((99.9, 100.0),),
                     asks=((100.1, 5.0), (100.3, 5.0)))
    # notional 1000 / price 100 = 10 units: walks both ask levels
    lab = _label([100.0] + [100.4] * 6, books=[book])
    assert lab.cost_quality in ("book_depth", "mixed")
    assert lab.entry_fill_price == pytest.approx(
        (100.1 * 5 + 100.3 * 5) / 10)
    # tiny book: 0.1 units visible vs 10 needed -> unfilled
    thin = BookPoint(T0, bids=((99.9, 0.1),), asks=((100.1, 0.1),))
    lab = _label([100.0] + [100.4] * 6, books=[thin])
    assert lab.status == "unfilled" and lab.entry_unfilled
    assert lab.net_return is None


def test_short_direction_and_funding_sign():
    market, market_ts = _market([100.0] + [99.6] * 6, funding=0.001)
    lab = label_signal(_signal(direction="short"), market, market_ts,
                       [], [], market_ts[-1], _config())[0]
    assert lab.gross_return == pytest.approx(0.004)
    assert lab.funding_paid < 0  # short receives when funding > 0


# ------------------------------------------------------------ DB round-trip

def _make_dbs(tmp_path):
    signals_db = tmp_path / "signals.db"
    bot_db = tmp_path / "bot.db"
    conn = sqlite3.connect(signals_db)
    conn.execute(
        "CREATE TABLE signals (signal_id TEXT PRIMARY KEY, run_id TEXT,"
        " symbol TEXT, category TEXT, hypothesis TEXT, direction TEXT,"
        " decision_ts INTEGER, reference_price REAL,"
        " stop_distance_pct REAL, target_distance_pct REAL,"
        " rule_score REAL, probability REAL, mode TEXT, status TEXT,"
        " cost_estimate_pct REAL, expected_move_pct REAL,"
        " reason_codes TEXT, features_json TEXT)")
    for sid, status in (("s-veto", "vetoed"), ("s-cost", "rejected_cost"),
                        ("s-open", "closed")):
        conn.execute(
            "INSERT INTO signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, "r1", "BTCUSDT", "crypto", "momentum", "long",
             T0 - 5_000, 100.0, 0.01, 0.02, 55.0, None, "core", status,
             0.002, 0.02, "[]", "{}"))
    conn.commit()
    conn.close()

    conn = sqlite3.connect(bot_db)
    conn.execute(
        "CREATE TABLE lbank_market (ts INTEGER, symbol TEXT,"
        " last_price REAL, funding_rate REAL, fee_interval_s REAL,"
        " request_ts INTEGER, recv_ts INTEGER, ts_quality TEXT)")
    conn.execute(
        "CREATE TABLE lbank_orderbook (ts INTEGER, symbol TEXT,"
        " depth INTEGER, best_bid REAL, best_ask REAL, mid REAL,"
        " imbalance REAL, payload TEXT, is_valid INTEGER,"
        " request_ts INTEGER, recv_ts INTEGER, ts_quality TEXT)")
    for i in range(400):  # ~66 minutes of 10s polls, gentle rise
        ts = T0 + i * STEP
        conn.execute(
            "INSERT INTO lbank_market VALUES (?,?,?,?,?,?,?,?)",
            (ts, "BTCUSDT", 100.0 + i * 0.001, 0.0, 28_800, ts, ts,
             "recv"))
    payload = json.dumps({"bids": [[99.9, 100.0, 1]],
                          "asks": [[100.1, 100.0, 1]]})
    conn.execute(
        "INSERT INTO lbank_orderbook VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (T0, "BTCUSDT", 10, 99.9, 100.1, 100.0, 0.0, payload, 1,
         T0, T0, "recv"))
    conn.commit()
    conn.close()
    return signals_db, bot_db


def test_run_labeling_idempotent_and_all_statuses(tmp_path):
    signals_db, bot_db = _make_dbs(tmp_path)
    labels_db = tmp_path / "labels.db"
    config = _config(horizons_min=(1, 5, 15, 60))
    first = run_labeling(signals_db, bot_db, labels_db, config)
    # 3 signals (incl. vetoed + cost-rejected) x 4 horizons
    assert first["total_labels"] == 12
    assert first["by_signal_status"] == {
        "vetoed": 4, "rejected_cost": 4, "closed": 4}
    assert first["by_status"].get("labeled", 0) == 12
    second = run_labeling(signals_db, bot_db, labels_db, config)
    assert second["total_labels"] == 12          # no duplicates
    assert second["run_written"] == 0            # finals skipped
    assert second["run_skipped_final"] == 12
    summary = summarize_labels(labels_db)
    assert summary["horizons"]["60"]["labeled"] == 3
    assert "median_net_return" in summary["horizons"]["60"]
    # sources untouched: no label tables leaked into them
    for db in (signals_db, bot_db):
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        assert "signal_labels" not in tables
        conn.close()


def test_ml_fields_bps_r_time_known_ts():
    lab = _label([100.0, 100.5, 101.0, 102.5, 103.0, 103.0, 103.0],
                 features_json='{"price_z": 3.5}', category="crypto")
    assert lab.net_return_bps == pytest.approx(lab.net_return * 10_000)
    assert lab.r_multiple == pytest.approx(lab.net_return / 0.01)
    assert lab.time_to_tp_s == pytest.approx(30.0)
    assert lab.time_to_sl_s is None
    assert lab.label_known_ts == lab.exit_ts
    assert not lab.gap_flag and not lab.unknown_flag
    assert lab.category == "crypto"
    assert lab.liquidity_tier == "unassigned"
    assert len(lab.feature_snapshot_hash) == 64
    assert lab.feature_schema_version.startswith("fs-")
    pending = _label([100.0, 100.1])
    assert pending.label_known_ts is None


def test_btc_context_pre_decision_only():
    from strategy.labeling import btc_context
    prices = [100.0 + i * 0.01 for i in range(400)]
    market, market_ts = _market(prices)
    decision = T0 + 399 * STEP
    ret_bps, vol_bps = btc_context(market, market_ts, decision)
    assert ret_bps == pytest.approx(
        (prices[-1] / prices[-91] - 1) * 10_000, rel=0.02)
    assert vol_bps is not None and vol_bps >= 0
    assert btc_context(market, market_ts, T0 - 1) == (None, None)


def test_export_csv_and_ml_view(tmp_path):
    from strategy.labeling import export_labels
    signals_db, bot_db = _make_dbs(tmp_path)
    labels_db = tmp_path / "labels.db"
    run_labeling(signals_db, bot_db, labels_db,
                 _config(horizons_min=(1, 60)))
    out = tmp_path / "labels.csv"
    result = export_labels(labels_db, out, "csv")
    assert result["rows"] == 6
    header = out.read_text().splitlines()[0]
    for column in ("net_return_bps", "r_multiple", "label_known_ts",
                   "feature_snapshot_hash", "btc_ret_15m_bps",
                   "liquidity_tier", "gap_flag"):
        assert column in header
    conn = sqlite3.connect(f"file:{labels_db}?mode=ro", uri=True)
    assert conn.execute(
        "SELECT COUNT(*) FROM ml_signal_labels").fetchone()[0] == 6
    conn.close()
