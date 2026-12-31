"""Signal-family audit CLI (improvement Stage 2; offline, no network).

Per hypothesis/direction/horizon: family stats (losers included),
time-shift placebo percentile, day-block bootstrap CI, cost-only
random-entry baseline, train/holdout split, and mechanical
PASS/FAIL against pre-registered criteria (audit_criteria.json).
Every run is appended to the audit_variants registry so variant
fishing and repeated holdout inspection stay visible.

Examples:
    .venv/bin/python audit.py run --labels-db data/labels.db
    .venv/bin/python audit.py registry --labels-db data/labels.db
    .venv/bin/python audit.py criteria

Exit codes: 0 ok, 2 missing DB.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from strategy.audit import (AuditConfig, criteria_hash, list_registry,
                            load_criteria, run_audit)


def _emit(payload, out_json: str | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, default=str)
    print(text)
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(text + "\n", encoding="utf-8")


def cmd_run(args) -> int:
    if not Path(args.labels_db).exists():
        print(f"missing DB: {args.labels_db}", file=sys.stderr)
        return 2
    try:
        os.nice(10)  # never starve the live collector
    except (AttributeError, OSError):
        pass
    config = AuditConfig(
        seed=args.seed, placebo_iters=args.placebo_iters,
        bootstrap_iters=args.bootstrap_iters,
        holdout_frac=args.holdout_frac)
    criteria = load_criteria(args.criteria)
    cluster_map = None
    if args.cluster_db:
        from strategy.tiers import load_cluster_map
        cluster_map = load_cluster_map(args.cluster_db) or None
    summary = run_audit(args.labels_db, config, criteria,
                        registry_db=args.registry_db,
                        cluster_map=cluster_map)
    _emit(summary, args.out_json)
    return 0


def cmd_registry(args) -> int:
    _emit(list_registry(args.registry_db or args.labels_db), None)
    return 0


def cmd_criteria(args) -> int:
    criteria = load_criteria(args.criteria)
    _emit({"criteria": criteria,
           "criteria_hash": criteria_hash(criteria)}, None)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="audit labels (registers run)")
    run.add_argument("--labels-db", default="data/labels.db")
    run.add_argument("--registry-db", default=None,
                     help="default: same DB as labels")
    run.add_argument("--criteria", default=None,
                     help="default: audit_criteria.json if present")
    run.add_argument("--seed", type=int, default=20261230)
    run.add_argument("--placebo-iters", type=int, default=199)
    run.add_argument("--bootstrap-iters", type=int, default=399)
    run.add_argument("--holdout-frac", type=float, default=0.2)
    run.add_argument("--cluster-db", default=None,
                     help="tiers.db with signal_cluster_map; "
                          "bootstrap by event cluster instead "
                          "of UTC day")
    run.add_argument("--out-json", default=None)
    run.set_defaults(func=cmd_run)

    reg = sub.add_parser("registry", help="list past audit runs")
    reg.add_argument("--labels-db", default="data/labels.db")
    reg.add_argument("--registry-db", default=None)
    reg.set_defaults(func=cmd_registry)

    crit = sub.add_parser("criteria", help="show pre-registered "
                                           "acceptance criteria")
    crit.add_argument("--criteria", default=None)
    crit.set_defaults(func=cmd_criteria)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
