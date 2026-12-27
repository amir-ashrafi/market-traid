"""ML layer tests (stage 6): leakage safety, guard, synthetic learning.

All offline/synthetic. The synthetic signal is learnable by
construction (win probability rises with aligned book imbalance and
volume z); a correct pipeline must find it out-of-sample, and must
refuse to train when data is thin.
"""
from __future__ import annotations

import dataclasses
import json
import math
import random

import pytest

from config.settings import get_settings
from strategy.engine import ShadowSignalEngine
from strategy.ml import (FEATURE_NAMES, InsufficientDataError,
                         LabeledSample, MLConfig, MLPredictor,
                         assign_purged_splits, auc_score,
                         build_dataset_from_db, evaluate_artifact,
                         extract_raw_features, insufficient_reasons,
                         load_labeled_samples, train_pipeline)
from strategy.backtest import Split
from strategy.models import FeatureSnapshot
from strategy.store import SignalsStore

DAY = 86_400_000
T0 = 1_700_000_000_000


def _signal_dict(**over):
    base = {"hypothesis": "momentum", "direction": "long",
            "mode": "core", "category": "crypto", "rule_score": 55.0,
            "stop_distance_pct": 0.01, "target_distance_pct": 0.015,
            "cost_estimate_pct": 0.002, "expected_move_pct": 0.015}
    base.update(over)
    return base


def _features_dict(ts, **over):
    base = {"decision_ts_ms": ts, "ret": 0.01, "price_z": 3.5,
            "volume_z": 2.5, "turnover_24h": 5_000_000.0,
            "turnover_delta_proxy": 50_000.0, "volatility": 0.004,
            "funding_rate": 0.0001, "warmup_ok": True,
            "z_source": "symbol", "gap_s": 10.0, "book_age_s": 5.0,
            "book_stale": False, "spread_bps": 3.0, "imbalance": 0.2,
            "bid_depth": 1000.0, "ask_depth": 800.0,
            "wall_side": "bid", "wall_share": 0.2,
            "ext_oi_change_pct": None, "oi_interpretation": "unknown",
            "mode": "core"}
    base.update(over)
    return base


def synthetic_samples(n=900, days=30, seed=7):
    """Learnable: P(win) rises with imbalance + volume_z."""
    rng = random.Random(seed)
    samples = []
    for i in range(n):
        ts = T0 + int(i * days * DAY / n)
        imbalance = rng.uniform(-0.9, 0.9)
        volume_z = rng.uniform(0.0, 5.0)
        logit = 2.2 * imbalance + 0.55 * (volume_z - 2.5)
        p = 1.0 / (1.0 + math.exp(-logit))
        y = 1 if rng.random() < p else 0
        hypothesis = "momentum" if i % 2 == 0 else "fade"
        signal = _signal_dict(
            hypothesis=hypothesis,
            direction="long" if hypothesis == "momentum" else "short",
            rule_score=50.0 + rng.uniform(-10, 10))  # weak baseline
        features = _features_dict(
            ts, imbalance=imbalance if hypothesis == "momentum"
            else -imbalance, volume_z=volume_z)
        samples.append(LabeledSample(
            signal_id=f"syn-{i}", symbol="BTCUSDT", category="crypto",
            hypothesis=hypothesis, direction=signal["direction"],
            decision_ts_ms=ts, label_known_ts_ms=ts + 3_600_000,
            y=y, r_multiple=1.5 if y else -1.0,
            net_pnl=15.0 if y else -10.0,
            rule_score=signal["rule_score"],
            raw=extract_raw_features(signal, features)))
    return samples


def fast_config(**over):
    base = dict(min_samples=300, min_days=14, min_class_samples=50,
                min_split_samples=40, walk_forward_folds=2,
                logistic_iterations=250, gbm_trees=80)
    base.update(over)
    return MLConfig(**base)


def test_feature_schema_missing_and_unknown():
    raw = extract_raw_features(
        _signal_dict(category="mystery"),
        _features_dict(T0, imbalance=None, spread_bps=None))
    assert raw["numeric"]["imbalance"] is None
    assert raw["categorical"]["category"] == "mystery"
    from strategy.ml import Preprocessor
    vector = Preprocessor().transform_raw(raw)
    assert len(vector) == len(FEATURE_NAMES)
    missing_idx = FEATURE_NAMES.index("imbalance__missing")
    assert vector[missing_idx] == 1.0
    assert vector[FEATURE_NAMES.index("category=other")] == 1.0


def test_purged_splits_drop_label_overlap():
    splits = [Split("train", 0, 100), Split("validation", 200, 300),
              Split("test", 400, 500)]

    def sample(i, decision, known):
        return LabeledSample(
            signal_id=f"s{i}", symbol="X", category="crypto",
            hypothesis="momentum", direction="long",
            decision_ts_ms=decision, label_known_ts_ms=known, y=1,
            r_multiple=1.0, net_pnl=1.0, rule_score=50.0,
            raw=extract_raw_features(_signal_dict(),
                                     _features_dict(decision)))

    samples = [
        sample(1, 50, 90),      # train, label known in time
        sample(2, 90, 250),     # train decision, label overlaps val
        sample(3, 150, 160),    # embargo zone
        sample(4, 250, 290),    # validation ok
        sample(5, 290, 450),    # validation, label overlaps test
        sample(6, 450, 460),    # test
    ]
    parts, dropped = assign_purged_splits(samples, splits)
    assert [s.signal_id for s in parts["train"]] == ["s1"]
    assert [s.signal_id for s in parts["validation"]] == ["s4"]
    assert [s.signal_id for s in parts["test"]] == ["s6"]
    assert dropped == {"embargo_zone": 1, "purged_label_overlap": 2}


def test_insufficient_data_guard_refuses():
    samples = synthetic_samples(n=60, days=2)
    reasons = insufficient_reasons(samples, MLConfig())
    assert any("labeled samples" in r for r in reasons)
    assert any("days" in r for r in reasons)
    with pytest.raises(InsufficientDataError):
        train_pipeline(samples, MLConfig())


def test_dataset_builder_counts_unlabeled_and_bad():
    store = SignalsStore(":memory:")
    conn = store.conn
    for i in range(3):
        ts = T0 + i * DAY
        conn.execute(
            "INSERT INTO signals (signal_id, run_id, symbol, category,"
            " hypothesis, direction, decision_ts, reference_price,"
            " stop_distance_pct, target_distance_pct, rule_score,"
            " probability, mode, status, cost_estimate_pct,"
            " expected_move_pct, reason_codes, features_json)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (f"s{i}", "r", "BTCUSDT", "crypto", "momentum", "long",
             ts, 100.0, 0.01, 0.015, 55.0, None, "core", "closed",
             0.002, 0.015, "[]",
             json.dumps(_features_dict(ts))))
    # s0 win, s1 loss, s2 no outcome (unlabeled, not a loss)
    conn.execute("INSERT INTO signal_outcomes VALUES (?,?,?,?,?,?,?)",
                 ("s0", "p0", T0 + 1000, "take_profit", 101.0, 15.0,
                  1.5))
    conn.execute("INSERT INTO signal_outcomes VALUES (?,?,?,?,?,?,?)",
                 ("s1", "p1", T0 + DAY + 1000, "stop_loss", 99.0,
                  -10.0, -1.0))
    conn.commit()
    samples, summary = load_labeled_samples(conn)
    assert summary["signals_total"] == 3
    assert summary["labeled"] == 2
    assert summary["unlabeled_no_outcome"] == 1
    assert [s.y for s in samples] == [1, 0]
    assert samples[0].label_known_ts_ms == T0 + 1000
    store.close()


def test_training_learns_synthetic_signal_and_calibrates():
    samples = synthetic_samples()
    artifact = train_pipeline(samples, fast_config())
    assert artifact["kind"] in ("logistic", "gbm")
    chosen = artifact["metrics"][artifact["kind"]]
    test = chosen["test"]["calibrated"]
    assert test["n"] >= 100
    assert test["auc"] is not None and test["auc"] > 0.65
    # Beats the weak rule-score baseline on the same test split.
    splits = artifact["metadata"]["splits"]
    test_start = [s for s in splits if s["name"] == "test"][0][
        "start_ms"]
    test_samples = [s for s in samples
                    if s.decision_ts_ms >= test_start]
    baseline_auc = auc_score(
        [s.rule_score / 100.0 for s in test_samples],
        [s.y for s in test_samples])
    assert test["auc"] > (baseline_auc or 0.5) + 0.1
    assert test["brier"] is not None and test["brier"] < 0.25
    assert test["log_loss"] is not None
    assert set(test["by_hypothesis"]) == {"momentum", "fade"}
    assert artifact["metadata"]["calibration_fit_on"] == \
        "validation split only"
    assert len(artifact["walk_forward"]) == 2
    assert all(not fold["skipped"]
               for fold in artifact["walk_forward"])
    # Expectancy reporting present for ML-filtered vs rule-only.
    exp = test["expectancy"]
    assert exp["all_rule_only"]["n"] == test["n"]
    assert any(k.startswith("ml_prob_ge_") for k in exp)


def test_registry_round_trip_and_oos_evaluation(tmp_path):
    samples = synthetic_samples()
    artifact = train_pipeline(samples, fast_config())
    store = SignalsStore(tmp_path / "signals.db")
    store.save_ml_model(artifact)
    loaded = store.latest_ml_model()
    assert loaded["model_id"] == artifact["model_id"]
    predictor = MLPredictor(loaded)
    prob = predictor.predict_signal(_signal_dict(),
                                    _features_dict(T0))
    assert 0.0 < prob < 1.0
    summary = store.ml_summary()
    assert summary["models"] == 1
    assert summary["latest_model"]["model_id"] == artifact["model_id"]
    result = evaluate_artifact(loaded, samples)
    assert result["n_oos"] > 0
    assert result["n_excluded_in_sample"] > 0
    assert result["metrics"]["auc"] > 0.65
    # Schema mismatch must refuse prediction.
    bad = dict(loaded, feature_schema_hash="deadbeef")
    with pytest.raises(ValueError):
        MLPredictor(bad)
    store.close()


def _write_synthetic_db(path, samples):
    store = SignalsStore(path)
    conn = store.conn
    for s in samples:
        features = _features_dict(
            s.decision_ts_ms,
            imbalance=(s.raw["numeric"]["imbalance"] or 0.0),
            volume_z=(s.raw["numeric"]["volume_z"] or 0.0))
        conn.execute(
            "INSERT INTO signals (signal_id, run_id, symbol, category,"
            " hypothesis, direction, decision_ts, reference_price,"
            " stop_distance_pct, target_distance_pct, rule_score,"
            " probability, mode, status, cost_estimate_pct,"
            " expected_move_pct, reason_codes, features_json)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (s.signal_id, "syn", s.symbol, s.category, s.hypothesis,
             s.direction, s.decision_ts_ms, 100.0, 0.01, 0.015,
             s.rule_score, None, "core", "closed", 0.002, 0.015,
             "[]", json.dumps(features)))
        conn.execute(
            "INSERT INTO signal_outcomes VALUES (?,?,?,?,?,?,?)",
            (s.signal_id, f"p-{s.signal_id}", s.label_known_ts_ms,
             "take_profit" if s.y else "stop_loss", 101.0,
             s.net_pnl, s.r_multiple))
    conn.commit()
    store.close()


def test_cli_guard_train_evaluate_smoke(tmp_path, capsys):
    import ml as ml_cli
    db = tmp_path / "signals.db"
    # Thin data: guard refuses with exit 2, no model stored.
    _write_synthetic_db(db, synthetic_samples(n=40, days=3))
    assert ml_cli.main(["train", "--signals-db", str(db)]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["trained"] is False and out["reasons"]
    assert ml_cli.main(["predict-smoke", "--signals-db",
                        str(db)]) == 2
    capsys.readouterr()
    # Enough synthetic data with lowered guard: trains + evaluates.
    db2 = tmp_path / "signals2.db"
    _write_synthetic_db(db2, synthetic_samples())
    assert ml_cli.main([
        "build-dataset", "--signals-db", str(db2),
        "--min-samples", "300", "--min-class-samples", "50"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["guard"]["ready_to_train"] is True
    assert ml_cli.main([
        "train", "--signals-db", str(db2), "--min-samples", "300",
        "--min-class-samples", "50", "--folds", "1",
        "--model-kind", "logistic"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["trained"] is True and out["model_id"]
    assert ml_cli.main(["evaluate", "--signals-db", str(db2)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_oos"] > 0
    assert ml_cli.main(["predict-smoke", "--signals-db",
                        str(db2)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert 0.0 < out["smoke_probability"] < 1.0
    samples, summary = build_dataset_from_db(db2)
    assert summary["labeled"] == 900


class _FakePredictor:
    model_id = "ml-fake-1"

    def predict_candidate(self, candidate):
        return 0.05  # low probability must NOT gate the signal


def test_shadow_logging_never_gates():
    settings = dataclasses.replace(get_settings(), ml_enable=True)
    store = SignalsStore(":memory:")
    engine = ShadowSignalEngine(settings, store=store, run_id="t",
                                ml_predictor=_FakePredictor())
    f = FeatureSnapshot(
        symbol="BTCUSDT", category="crypto", decision_ts_ms=T0,
        price=100.0, ret=0.01, price_z=4.0, volume_z=3.0,
        turnover_24h=5_000_000.0, turnover_delta_proxy=50_000.0,
        volatility=0.004, funding_rate=0.0001, warmup_ok=True,
        z_source="symbol", gap_s=10.0, book_age_s=5.0,
        book_stale=False, spread_bps=3.0, imbalance=0.2,
        bid_depth=1000.0, ask_depth=800.0, wall_side="bid",
        wall_share=0.2)
    candidates = engine._detect(f)
    assert len(candidates) == 2
    for c in candidates:
        assert c.ml_probability == 0.05
        assert c.ml_model_id == "ml-fake-1"
        assert c.probability is None       # rule semantics unchanged
        assert c.status == "pending_entry"  # ML did not veto/gate
    rows = store.conn.execute(
        "SELECT model_id, probability, rule_score FROM "
        "ml_predictions").fetchall()
    assert len(rows) == 2
    assert all(r[1] == 0.05 for r in rows)
    # Disabled by default: predictor ignored when ML_ENABLE=false.
    settings_off = dataclasses.replace(get_settings(), ml_enable=False)
    engine_off = ShadowSignalEngine(settings_off, store=None,
                                    run_id="t2",
                                    ml_predictor=_FakePredictor())
    assert engine_off.ml_predictor is None
    store.close()
