"""ML layer CLI (stage 6, offline; nothing executes, no network).

Trains a real model on this project's own shadow signals
(decision-time features -> closed outcome net of modeled costs) with
purged/embargoed time splits, validation-only calibration, and an
insufficient-data guard that refuses to produce a junk model.

Examples:
    .venv/bin/python ml.py build-dataset --signals-db data/signals.db
    .venv/bin/python ml.py train --signals-db data/signals.db
    .venv/bin/python ml.py evaluate --signals-db data/signals.db
    .venv/bin/python ml.py predict-smoke --signals-db data/signals.db

Exit codes: 0 ok, 2 insufficient data / no model / missing DB.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config.settings import get_settings
from strategy.ml import (InsufficientDataError, MLConfig, MLPredictor,
                         build_dataset_from_db, dataset_summary,
                         evaluate_artifact, extract_raw_features,
                         insufficient_reasons, train_pipeline)
from strategy.store import SignalsStore


def _config(args) -> MLConfig:
    config = MLConfig.from_settings(get_settings())
    if getattr(args, "min_samples", None) is not None:
        config.min_samples = args.min_samples
    if getattr(args, "min_days", None) is not None:
        config.min_days = args.min_days
    if getattr(args, "min_class_samples", None) is not None:
        config.min_class_samples = args.min_class_samples
    if getattr(args, "model_kind", None):
        config.model_kind = args.model_kind
    if getattr(args, "calibration", None):
        config.calibration = args.calibration
    if getattr(args, "folds", None) is not None:
        config.walk_forward_folds = args.folds
    if getattr(args, "threshold", None) is not None:
        config.threshold = args.threshold
    return config


def _emit(payload: dict, out_json: str | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, default=str)
    print(text)
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(text + "\n", encoding="utf-8")


def _guard_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--signals-db", default="data/signals.db")
    parser.add_argument("--min-samples", type=int, default=None,
                        help="override ML_MIN_SAMPLES")
    parser.add_argument("--min-days", type=float, default=None,
                        help="override ML_MIN_DAYS")
    parser.add_argument("--min-class-samples", type=int, default=None,
                        help="override ML_MIN_CLASS_SAMPLES")
    parser.add_argument("--out-json", default=None)


def cmd_build_dataset(args) -> int:
    config = _config(args)
    samples, summary = build_dataset_from_db(args.signals_db)
    reasons = insufficient_reasons(samples, config)
    _emit({
        "dataset": summary,
        "guard": {
            "min_samples": config.min_samples,
            "min_days": config.min_days,
            "min_class_samples": config.min_class_samples,
            "ready_to_train": not reasons,
            "reasons": reasons,
        },
        "note": ("features are decision-time only; labels known at "
                 "outcome close; dataset conditioned on cost-gate + "
                 "risk approval (selection bias)"),
    }, args.out_json)
    return 0 if samples else 2


def cmd_train(args) -> int:
    config = _config(args)
    samples, summary = build_dataset_from_db(args.signals_db)
    try:
        artifact = train_pipeline(samples, config, summary)
    except InsufficientDataError as exc:
        _emit({"trained": False, "reasons": exc.reasons,
               "dataset": exc.summary,
               "note": ("refusing to train a junk model; collect "
                        "more real labeled shadow outcomes first")},
              args.out_json)
        return 2
    store = SignalsStore(args.signals_db)
    try:
        store.save_ml_model(artifact)
    finally:
        store.close()
    chosen = artifact["kind"]
    _emit({
        "trained": True,
        "model_id": artifact["model_id"],
        "kind": chosen,
        "version": artifact["version"],
        "feature_schema_version": artifact["feature_schema_version"],
        "metadata": artifact["metadata"],
        "test_metrics_calibrated":
            artifact["metrics"][chosen]["test"]["calibrated"],
        "validation_metrics_calibrated":
            artifact["metrics"][chosen]["validation"]["calibrated"],
        "walk_forward_folds": len(artifact["walk_forward"]),
        "note": ("model stored in signals.db registry; shadow "
                 "logging stays off until ML_ENABLE=true; evaluate "
                 "on later real data before trusting it"),
    }, args.out_json)
    return 0


def _load_artifact(args) -> dict | None:
    if not Path(args.signals_db).exists():
        return None
    store = SignalsStore(args.signals_db)
    try:
        if getattr(args, "model_id", None):
            return store.ml_model(args.model_id)
        return store.latest_ml_model()
    finally:
        store.close()


def cmd_evaluate(args) -> int:
    artifact = _load_artifact(args)
    if artifact is None:
        _emit({"evaluated": False,
               "reason": "no trained ML model in registry "
                         "(run ml.py train first)"}, args.out_json)
        return 2
    samples, summary = build_dataset_from_db(args.signals_db)
    result = evaluate_artifact(artifact, samples,
                               threshold=_config(args).threshold)
    result["dataset"] = dataset_summary(samples)
    _emit(result, args.out_json)
    return 0


def cmd_predict_smoke(args) -> int:
    artifact = _load_artifact(args)
    if artifact is None:
        _emit({"predicted": False,
               "reason": "no trained ML model in registry "
                         "(run ml.py train first)"}, args.out_json)
        return 2
    predictor = MLPredictor(artifact)
    # Smoke input: a neutral synthetic decision-time snapshot. This
    # proves load/predict wiring only; it is not a market view.
    signal = {"hypothesis": "momentum", "direction": "long",
              "mode": "core", "category": "crypto",
              "rule_score": 60.0, "stop_distance_pct": 0.01,
              "target_distance_pct": 0.015,
              "cost_estimate_pct": 0.002,
              "expected_move_pct": 0.015}
    features = {"ret": 0.01, "price_z": 3.5, "volume_z": 2.5,
                "turnover_24h": 5_000_000.0,
                "turnover_delta_proxy": 50_000.0, "volatility": 0.004,
                "funding_rate": 0.0001, "warmup_ok": True,
                "z_source": "symbol", "gap_s": 10.0,
                "book_age_s": 5.0, "book_stale": False,
                "spread_bps": 3.0, "imbalance": 0.2,
                "bid_depth": 1000.0, "ask_depth": 800.0,
                "wall_side": "bid", "wall_share": 0.2,
                "ext_oi_change_pct": None,
                "oi_interpretation": "unknown", "mode": "core"}
    prob = predictor.predict_raw_features(
        extract_raw_features(signal, features))
    _emit({"predicted": True, "model_id": predictor.model_id,
           "kind": predictor.kind,
           "smoke_probability": prob,
           "note": "synthetic smoke input; wiring check only"},
          args.out_json)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LBANK_AI_BOT ML layer (offline, shadow-only)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-dataset",
                       help="summarize labeled dataset + guard status")
    _guard_args(p)
    p.set_defaults(func=cmd_build_dataset)

    p = sub.add_parser("train",
                       help="train + calibrate + store in registry")
    _guard_args(p)
    p.add_argument("--model-kind", choices=["auto", "logistic", "gbm"],
                   default=None)
    p.add_argument("--calibration", choices=["platt", "isotonic"],
                   default=None)
    p.add_argument("--folds", type=int, default=None,
                   help="walk-forward folds (override "
                        "ML_WALK_FORWARD_FOLDS)")
    p.add_argument("--threshold", type=float, default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate",
                       help="out-of-sample evaluation of stored model")
    p.add_argument("--signals-db", default="data/signals.db")
    p.add_argument("--model-id", default=None)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--out-json", default=None)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("predict-smoke",
                       help="load latest model and predict once")
    p.add_argument("--signals-db", default="data/signals.db")
    p.add_argument("--model-id", default=None)
    p.add_argument("--out-json", default=None)
    p.set_defaults(func=cmd_predict_smoke)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
