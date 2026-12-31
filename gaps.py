"""Gap-effect / coverage / veto-audit CLI (Stage 5; offline).

Examples (always on DB *copies*, never the live collector DBs):
    .venv/bin/python gaps.py run --labels-db data/labels.db \
        --signals-db /tmp/signals-copy.db --tiers-db data/tiers.db \
        --bot-db /tmp/bot-copy.db --weights-db data/gaps.db
    .venv/bin/python gaps.py weights --labels-db data/labels.db \
        --weights-db data/gaps.db
    .venv/bin/python gaps.py veto --labels-db data/labels.db \
        --signals-db /tmp/signals-copy.db

Exit codes: 0 ok, 2 missing DB.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from strategy.audit import load_label_rows
from strategy.gaps import (GapsConfig, compute_sample_weights,
                           load_veto_signals, run_gaps,
                           store_sample_weights, veto_audit)


def _emit(payload, out_json: str | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, default=str)
    print(text)
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(text + "\n", encoding="utf-8")


def _missing(*paths: str | None) -> int:
    for p in paths:
        if p and not Path(p).exists():
            print(f"missing DB: {p}", file=sys.stderr)
            return 2
    return 0


def _nice() -> None:
    try:
        os.nice(10)  # never starve the live collector
    except (AttributeError, OSError):
        pass


def cmd_run(args) -> int:
    if _missing(args.labels_db, args.signals_db, args.tiers_db,
                args.bot_db):
        return 2
    _nice()
    report = run_gaps(args.labels_db, signals_db=args.signals_db,
                      tiers_db=args.tiers_db, bot_db=args.bot_db,
                      weights_db=args.weights_db,
                      config=GapsConfig(
                          adjacent_gap_s=args.adjacent_gap_s))
    _emit(report, args.out_json)
    return 0


def cmd_weights(args) -> int:
    if _missing(args.labels_db):
        return 2
    _nice()
    rows = load_label_rows(args.labels_db)
    weights, summary = compute_sample_weights(rows)
    if args.weights_db:
        summary["stored"] = store_sample_weights(
            weights, summary, args.weights_db)
    _emit(summary, args.out_json)
    return 0


def cmd_veto(args) -> int:
    if _missing(args.labels_db, args.signals_db):
        return 2
    _nice()
    rows = load_label_rows(args.labels_db)
    _emit(veto_audit(rows, load_veto_signals(args.signals_db)),
          args.out_json)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="coverage + gap effect + weights "
                                     "+ veto audit")
    run.add_argument("--labels-db", default="data/labels.db")
    run.add_argument("--signals-db", default=None,
                     help="signals.db copy (veto audit)")
    run.add_argument("--tiers-db", default=None)
    run.add_argument("--bot-db", default=None,
                     help="bot.db copy with 1m aggregates")
    run.add_argument("--weights-db", default=None,
                     help="store signal_sample_weights here")
    run.add_argument("--adjacent-gap-s", type=float, default=15.0)
    run.add_argument("--out-json", default=None)
    run.set_defaults(func=cmd_run)

    weights = sub.add_parser("weights", help="sample weights only")
    weights.add_argument("--labels-db", default="data/labels.db")
    weights.add_argument("--weights-db", default=None)
    weights.add_argument("--out-json", default=None)
    weights.set_defaults(func=cmd_weights)

    veto = sub.add_parser("veto", help="counterfactual veto audit")
    veto.add_argument("--labels-db", default="data/labels.db")
    veto.add_argument("--signals-db", required=True)
    veto.add_argument("--out-json", default=None)
    veto.set_defaults(func=cmd_veto)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
