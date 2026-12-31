"""Stage 5 gaps/coverage/veto tests: synthetic, offline, deterministic."""
from __future__ import annotations

import json
import sqlite3

from strategy.gaps import (GapsConfig, VetoReason, compute_sample_weights,
                           coverage_report, gap_effect,
                           load_veto_signals, map_veto_reason,
                           parse_reason_codes, run_gaps,
                           store_sample_weights,
                           synthetic_gap_injection, veto_audit)

DAY = 86_400_000
T0 = 1_700_000_000_000  # fixed epoch ms


def row(signal_id="s1", symbol="BTCUSDT", ts=T0, horizon=15,
        status="labeled", reason="", direction="long", net=10.0,
        gross=30.0, fee=12.0, slip=5.0, vol=50.0, max_gap=10.0,
        gap_flag=0, cost_quality="book_depth", tier="unassigned"):
    return {
        "signal_id": signal_id, "symbol": symbol,
        "decision_ts": ts, "horizon_min": horizon, "status": status,
        "reason": reason, "direction": direction,
        "net_return_bps": net if status == "labeled" else None,
        "gross_return_bps": gross if status == "labeled" else None,
        "fee_bps": fee if status == "labeled" else None,
        "slippage_bps_cost": slip if status == "labeled" else None,
        "btc_vol_60m_bps": vol, "max_gap_s": max_gap,
        "gap_flag": gap_flag, "cost_quality": cost_quality,
        "liquidity_tier": tier, "label_version": "label-v1",
    }


def test_coverage_by_day_tier_horizon():
    rows = [
        row("a", ts=T0, tier="tier1"),
        row("b", ts=T0 + DAY, status="unknown",
            reason="gap_in_horizon", gap_flag=1, tier="tier1"),
        row("c", ts=T0 + DAY, symbol="XYZUSDT", status="pending",
            horizon=60),
        row("d", ts=T0, symbol="XYZUSDT", status="unfilled",
            cost_quality="pessimistic_spread"),
    ]
    rep = coverage_report(rows, tiers={"XYZUSDT": 3})
    assert rep["overall"]["n"] == 4
    assert rep["overall"]["labeled_rate"] == 0.25
    assert rep["overall"]["unknown_gap_rate"] == 0.25
    assert rep["overall"]["outcome_rate"] == 0.25
    assert rep["overall"]["book_seen_rate_proxy"] == 0.5
    assert len(rep["by_day"]) == 2
    assert rep["by_tier"]["tier1"]["unknown_gap"] == 1
    assert rep["by_tier"]["tier3"]["n"] == 2  # tiers map wins
    assert rep["by_horizon_min"]["60"]["pending"] == 1


def test_aggregate_coverage_cadence_and_book_valid(tmp_path):
    bot = tmp_path / "bot.db"
    conn = sqlite3.connect(bot)
    conn.execute("CREATE TABLE market_bars_1m (symbol TEXT, "
                 "bar_start_ts INTEGER, sample_count INTEGER, "
                 "expected_sample_count INTEGER, gap_flag INTEGER)")
    conn.execute("CREATE TABLE book_agg_1m (symbol TEXT, "
                 "bar_start_ts INTEGER, sample_count INTEGER, "
                 "stale_fraction REAL)")
    for i in range(10):  # 3 samples/bar -> 20s cadence, half gap
        conn.execute("INSERT INTO market_bars_1m VALUES "
                     "('BTCUSDT', ?, 3, 6, ?)",
                     (T0 + i * 60_000, i % 2))
        conn.execute("INSERT INTO book_agg_1m VALUES "
                     "('BTCUSDT', ?, 2, 0.25)", (T0 + i * 60_000,))
    conn.commit(); conn.close()
    rep = coverage_report([], bot_db=bot)
    day = next(iter(rep["aggregates"]["by_day"].values()))
    assert day["cadence_s_estimate"] == 20.0
    assert day["sample_coverage"] == 0.5
    assert day["gap_bar_rate"] == 0.5
    assert day["book_valid_fraction"] == 0.75


def test_aggregate_coverage_missing_tables_no_fabrication(tmp_path):
    bot = tmp_path / "bot.db"
    sqlite3.connect(bot).close()
    rep = coverage_report([], bot_db=bot)
    assert "missing" in rep["aggregates"]["note"]
    assert rep["aggregates"]["by_day"] == {}


def test_gap_effect_bias_flag_and_no_verdict_small_n():
    calm = [row(f"c{i}", vol=40.0, net=5.0) for i in range(30)]
    gap = [row(f"g{i}", status="unknown", reason="gap_in_horizon",
               gap_flag=1, vol=120.0, direction="short")
           for i in range(30)]
    eff = gap_effect(calm + gap)
    assert eff["bias_flag_gap_skews_high_vol"] is True
    assert eff["vol_median_ratio"] == 3.0
    assert eff["gap_adjacent"]["long_share"] == 0.0
    assert eff["non_gap"]["median_net_bps"] == 5.0
    small = gap_effect(calm[:5] + gap[:5])
    assert small["bias_flag_gap_skews_high_vol"] is False
    assert "insufficient" in small["bias_verdict"]


def test_gap_adjacent_labeled_via_max_gap():
    rows = [row(f"a{i}", max_gap=20.0, vol=100.0) for i in range(25)]
    rows += [row(f"b{i}", max_gap=10.0, vol=40.0) for i in range(25)]
    eff = gap_effect(rows)
    assert eff["gap_adjacent"]["n_labeled"] == 25
    assert eff["bias_flag_gap_skews_high_vol"] is True


def test_sample_weights_inverse_propensity_and_default():
    rows = []
    # low vol: all labeled; high vol: half gap-unknown
    rows += [row(f"l{i}", vol=10.0) for i in range(40)]
    rows += [row(f"h{i}", vol=200.0) for i in range(20)]
    rows += [row(f"hg{i}", vol=200.0, status="unknown",
                 reason="entry_gap", gap_flag=1) for i in range(20)]
    rows += [row("novol", vol=None)]
    weights, summary = compute_sample_weights(
        rows, GapsConfig(n_vol_buckets=2, min_bucket_n=10))
    by_id = {w["signal_id"]: w for w in weights}
    assert by_id["novol"]["weight"] == 1.0
    assert by_id["novol"]["method"] == "default"
    assert by_id["hg0"]["weight"] == 1.0  # unknown rows not weighted
    assert by_id["h0"]["weight"] > by_id["l0"]["weight"]
    weighted = [w["weight"] for w in weights
                if w["method"] != "default"]
    assert abs(sum(weighted) / len(weighted) - 1.0) < 1e-6
    assert summary["n_weighted"] == 60
    # deterministic
    again, _ = compute_sample_weights(
        rows, GapsConfig(n_vol_buckets=2, min_bucket_n=10))
    assert again == weights


def test_sample_weights_store_separate_table(tmp_path):
    rows = [row(f"s{i}", vol=10.0 + i) for i in range(30)]
    weights, summary = compute_sample_weights(rows)
    out = tmp_path / "gaps.db"
    stored = store_sample_weights(weights, summary, out,
                                  computed_at=T0)
    assert stored["stored"] == 30
    conn = sqlite3.connect(out)
    n = conn.execute(
        "SELECT COUNT(*) FROM signal_sample_weights").fetchone()[0]
    assert n == 30
    conn.close()


def test_synthetic_gap_injection_shift():
    points = [(i * 10_000, float(i)) for i in range(100)]
    # mask the high tail -> median/mean must shift down
    rep = synthetic_gap_injection(points, [(800_000, 1_000_000)])
    assert rep["masked_n"] == 20
    assert rep["masked_fraction"] == 0.2
    assert rep["median_shift"] < 0 and rep["mean_shift"] < 0
    # no gaps -> no shift, input untouched
    rep2 = synthetic_gap_injection(points, [])
    assert rep2["mean_shift"] == 0.0 and rep2["masked_n"] == 0


def test_veto_reason_mapping_unknown_preserved():
    assert map_veto_reason("max_concurrent_positions") == (
        VetoReason.MAX_CONCURRENT, "max_concurrent_positions")
    assert map_veto_reason("duplicate_pending_signal")[0] is \
        VetoReason.DUPLICATE
    assert map_veto_reason("brand_new_code") == (
        VetoReason.OTHER, "brand_new_code")
    codes = parse_reason_codes(
        json.dumps(["leverage_cap_3x", "max_concurrent_positions"]))
    assert [c[0] for c in codes] == [VetoReason.LEVERAGE_CAP,
                                     VetoReason.MAX_CONCURRENT]
    assert parse_reason_codes(None) == []
    assert parse_reason_codes("cost_gate")[0][0] is VetoReason.COST_GATE


def _signals_db(tmp_path):
    db = tmp_path / "signals.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE signals (signal_id TEXT, status TEXT, "
                 "reason_codes TEXT)")
    conn.execute("CREATE TABLE risk_decisions (id INTEGER PRIMARY KEY, "
                 "signal_id TEXT, verdict TEXT, reason_codes TEXT)")
    conn.executemany("INSERT INTO signals VALUES (?,?,?)", [
        ("v1", "vetoed", json.dumps(["pump", "price_z=3.0"])),
        ("v2", "vetoed", json.dumps(["dump"])),
        ("c1", "rejected_cost", json.dumps(["pump", "cost_gate"])),
        ("ok1", "closed", json.dumps(["pump"])),
    ])
    conn.executemany(
        "INSERT INTO risk_decisions (signal_id, verdict, reason_codes) "
        "VALUES (?,?,?)", [
            ("v1", "VETO", json.dumps(
                ["leverage_cap_3x", "max_concurrent_positions"])),
            ("v2", "VETO", json.dumps(["mystery_code"])),
            ("ok1", "APPROVE", json.dumps([])),
        ])
    conn.commit(); conn.close()
    return db


def test_load_veto_signals_primary_reason(tmp_path):
    veto = load_veto_signals(_signals_db(tmp_path))
    assert set(veto) == {"v1", "v2", "c1"}
    # triggering code is last in risk.py's list
    assert veto["v1"]["veto_reason"] == "max_concurrent"
    assert veto["v1"]["source"] == "risk_decisions"
    assert veto["v2"]["veto_reason"] == "other"
    assert veto["v2"]["raw_reason"] == "mystery_code"
    assert veto["c1"]["veto_reason"] == "cost_gate"


def test_veto_audit_counterfactual(tmp_path):
    veto = load_veto_signals(_signals_db(tmp_path))
    rows = [row("v1", net=20.0, gross=40.0, fee=10.0),
            row("v1", horizon=60, net=-10.0, gross=-30.0, fee=10.0),
            row("c1", net=-5.0, gross=20.0, fee=15.0),
            row("ok1", net=99.0)]  # approved: excluded
    audit = veto_audit(rows, veto)
    assert audit["n_vetoed_signals"] == 3
    mc = audit["by_reason"]["max_concurrent"]
    assert mc["n_vetoed_signals"] == 1 and mc["n_labeled"] == 2
    assert mc["median_net_bps"] == 5.0
    assert mc["win_rate"] == 0.5
    assert abs(mc["fee_share_of_gross_abs"] - 20.0 / 70.0) < 1e-6
    assert mc["by_horizon_min"]["60"]["median_net_bps"] == -10.0
    assert audit["by_reason"]["other"]["raw_reason_codes"] == [
        "mystery_code"]
    assert "replay-only" in audit["sensitivity_note"]


def test_run_gaps_end_to_end_deterministic(tmp_path):
    labels = tmp_path / "labels.db"
    conn = sqlite3.connect(labels)
    conn.execute(
        "CREATE TABLE signal_labels (signal_id TEXT, symbol TEXT, "
        "decision_ts INTEGER, horizon_min INTEGER, status TEXT, "
        "reason TEXT, direction TEXT, net_return_bps REAL, "
        "gross_return_bps REAL, fee_bps REAL, "
        "slippage_bps_cost REAL, btc_vol_60m_bps REAL, "
        "max_gap_s REAL, gap_flag INTEGER, cost_quality TEXT, "
        "liquidity_tier TEXT, label_version TEXT)")
    for i in range(30):
        conn.execute(
            "INSERT INTO signal_labels VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (f"s{i}", "BTCUSDT", T0 + i * 60_000, 15, "labeled", "",
             "long", 5.0, 25.0, 12.0, 5.0, 40.0, 10.0, 0,
             "book_depth", "tier1", "label-v1"))
    conn.commit(); conn.close()
    weights_db = tmp_path / "gaps.db"
    signals = _signals_db(tmp_path)
    rep1 = run_gaps(labels, signals_db=signals,
                    weights_db=weights_db)
    rep2 = run_gaps(labels, signals_db=signals)
    assert rep1["n_label_rows"] == 30
    assert rep1["coverage"]["overall"]["labeled_rate"] == 1.0
    assert rep1["sample_weights"]["stored"]["stored"] == 30
    assert rep1["veto_audit"]["n_vetoed_signals"] == 3
    # same inputs -> identical report (minus stored-run timestamp)
    rep1["sample_weights"].pop("stored")
    assert rep1 == rep2
