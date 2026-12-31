"""Audit tests (improvement Stage 2, offline/synthetic).

Planted edge must be detected, pure noise must not be significant,
seeds deterministic, registry appends, holdout split by time,
losers/unknowns counted, criteria mechanical.
"""
from __future__ import annotations

import random
import sqlite3

import audit as audit_cli
from strategy.audit import (AuditConfig, block_bootstrap_ci,
                            evaluate_criteria, family_stats,
                            list_registry, load_criteria, run_audit,
                            split_holdout)

T0 = 1_700_000_000_000
DAY = 86_400_000

_SCHEMA = """
CREATE TABLE signal_labels (
    signal_id TEXT, symbol TEXT, hypothesis TEXT, direction TEXT,
    horizon_min INTEGER, decision_ts INTEGER, status TEXT,
    net_return_bps REAL, gross_return_bps REAL, fee_bps REAL,
    slippage_bps_cost REAL, funding_bps REAL, mfe_bps REAL,
    mae_bps REAL, label_version TEXT,
    PRIMARY KEY (signal_id, horizon_min, label_version));
"""


def _row(sid, ts, hypothesis, net, horizon=15, status="labeled",
         direction="long", symbol="BTCUSDT"):
    fee, slip = 12.0, 2.0
    return (sid, symbol, hypothesis, direction, horizon, ts, status,
            net if status == "labeled" else None,
            (net + fee + slip) if status == "labeled" else None,
            fee, slip, 0.0, 60.0, -30.0, "label-v1")


def _make_db(path, rows):
    conn = sqlite3.connect(str(path))
    conn.executescript(_SCHEMA)
    conn.executemany(
        "INSERT INTO signal_labels VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows)
    conn.commit()
    conn.close()
    return path


def _synthetic_rows():
    """800 noise (fade) + 200 planted-edge (momentum), 10 days."""
    rng = random.Random(7)
    rows = []
    for i in range(800):
        ts = T0 + int(i / 800 * 10 * DAY)
        rows.append(_row(f"n{i}", ts, "fade",
                         rng.gauss(-14.0, 20.0)))
    for i in range(200):
        ts = T0 + int(i / 200 * 10 * DAY) + 1000
        rows.append(_row(f"p{i}", ts, "momentum",
                         rng.gauss(40.0, 20.0)))
    for i in range(10):  # unknowns counted, never dropped
        rows.append(_row(f"u{i}", T0 + i * DAY, "momentum", 0.0,
                         status="unknown"))
    return rows


def _config(**over):
    base = dict(placebo_iters=99, bootstrap_iters=199,
                horizons_min=(15,))
    base.update(over)
    return AuditConfig(**base)


def _criteria(**over):
    base = dict(load_criteria(None), min_labeled_train=100)
    base.update(over)
    return base


def test_planted_edge_passes_noise_fails(tmp_path):
    db = _make_db(tmp_path / "labels.db", _synthetic_rows())
    summary = run_audit(db, _config(), _criteria())
    planted = summary["families"]["momentum|long|15m"]
    noise = summary["families"]["fade|long|15m"]
    assert planted["placebo"]["placebo_percentile"] >= 95
    assert planted["bootstrap"]["ci_low_bps"] > 0
    assert planted["criteria"]["verdict"] == "PASS"
    assert noise["placebo"]["placebo_percentile"] < 95
    assert noise["criteria"]["verdict"] == "FAIL"
    # losers and unknowns are in the report, not hidden
    assert planted["train"]["n_losers"] > 0
    assert planted["train"]["n_unknown"] > 0
    assert planted["train"]["win_rate"] > noise["train"]["win_rate"]
    # cost-only baseline: gross=0 => median net = -(fee+slippage)
    assert planted["train"][
        "cost_only_baseline_median_bps"] == -14.0
    assert planted["train"][
        "median_net_minus_cost_baseline_bps"] > 40


def test_default_criteria_fail_on_small_n(tmp_path):
    db = _make_db(tmp_path / "labels.db", _synthetic_rows())
    summary = run_audit(db, _config(), load_criteria(None))
    planted = summary["families"]["momentum|long|15m"]
    check = planted["criteria"]["checks"]["min_labeled_train"]
    assert check["threshold"] == 500 and not check["pass"]
    assert planted["criteria"]["verdict"] == "FAIL"


def test_deterministic_and_registry_appends(tmp_path):
    db = _make_db(tmp_path / "labels.db", _synthetic_rows())
    first = run_audit(db, _config(), _criteria())
    second = run_audit(db, _config(), _criteria())
    assert first["families"] == second["families"]
    assert first["holdout_inspection_count"] == 1
    assert first["holdout_warning"] is None
    assert second["holdout_inspection_count"] == 2
    assert "inspected 2 times" in second["holdout_warning"]
    registry = list_registry(db)
    assert len(registry) == 2
    assert registry[0]["config_hash"] == first["config_hash"]
    assert registry[0]["criteria_hash"] == first["criteria_hash"]


def test_holdout_split_by_time():
    rows = [{"decision_ts": T0 + i * 1000} for i in range(100)]
    train, holdout, cutoff = split_holdout(rows, 0.2)
    assert len(train) == 80 and len(holdout) == 20
    assert max(r["decision_ts"] for r in train) == cutoff
    assert min(r["decision_ts"] for r in holdout) > cutoff


def test_decay_curve_and_family_stats(tmp_path):
    rows = []
    for horizon, net in ((1, 30.0), (5, 20.0), (15, 10.0),
                         (60, -5.0)):
        for i in range(20):
            rows.append(_row(f"d{horizon}-{i}",
                             T0 + i * DAY // 2, "momentum", net,
                             horizon=horizon))
    db = _make_db(tmp_path / "labels.db", rows)
    summary = run_audit(db, _config(horizons_min=(1, 5, 15, 60),
                                    placebo_iters=9,
                                    bootstrap_iters=19),
                        _criteria())
    curve = summary["decay_curves_all_rows"]["momentum|long"]
    medians = [curve[str(h)]["median_net_bps"]
               for h in (1, 5, 15, 60)]
    assert medians == [30.0, 20.0, 10.0, -5.0]


def test_bootstrap_seeded_and_criteria_missing_data_fails():
    rows = [dict(zip(
        ("signal_id", "symbol", "hypothesis", "direction",
         "horizon_min", "decision_ts", "status", "net_return_bps",
         "gross_return_bps", "fee_bps", "slippage_bps_cost",
         "funding_bps", "mfe_bps", "mae_bps", "label_version"),
        _row(f"s{i}", T0 + (i % 5) * DAY, "momentum", 25.0)))
        for i in range(100)]
    a = block_bootstrap_ci(rows, 99, random.Random(1))
    b = block_bootstrap_ci(rows, 99, random.Random(1))
    assert a == b and a["block_mode"] == "utc_day"
    assert a["ci_low_bps"] == a["ci_high_bps"] == 25.0
    verdict = evaluate_criteria(family_stats([]),
                                {"placebo_percentile": None},
                                {"ci_low_bps": None}, _criteria())
    assert verdict["verdict"] == "FAIL"
    assert not any(c["pass"] for c in verdict["checks"].values())


def test_cli_run_registry_and_missing(tmp_path, capsys):
    db = _make_db(tmp_path / "labels.db", _synthetic_rows())
    assert audit_cli.main(["run", "--labels-db", str(db),
                           "--placebo-iters", "9",
                           "--bootstrap-iters", "19"]) == 0
    assert audit_cli.main(["registry", "--labels-db", str(db)]) == 0
    assert audit_cli.main(["criteria"]) == 0
    assert audit_cli.main(
        ["run", "--labels-db", str(tmp_path / "nope.db")]) == 2
    out = capsys.readouterr().out
    assert "momentum|long|15m" in out
