"""Offline signal labeling CLI (improvement Stage 1; no network).

Labels every shadow signal (approved, vetoed, cost-rejected) at
1/5/15/60-minute horizons from collected market/book data, with a
conservative depth-walking cost model. Sources are opened read-only;
labels go to their own DB and never overwrite signals/outcomes/paper.

Examples:
    .venv/bin/python label.py run --signals-db data/signals.db \
        --bot-db data/bot.db --labels-db data/labels.db
    .venv/bin/python label.py summary --labels-db data/labels.db

Exit codes: 0 ok, 2 missing DB.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from config.settings import get_settings
from strategy.labeling import (DEFAULT_HORIZONS_MIN, LabelConfig,
                               export_labels, run_labeling,
                               summarize_labels)


def _emit(payload: dict, out_json: str | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, default=str)
    print(text)
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(text + "\n", encoding="utf-8")


def _config(args) -> LabelConfig:
    s = get_settings()
    horizons = DEFAULT_HORIZONS_MIN
    if args.horizons:
        horizons = tuple(int(h) for h in args.horizons.split(",") if h)
    return LabelConfig(
        horizons_min=horizons,
        notional_usd=args.notional,
        taker_fee_rate=(args.taker_fee if args.taker_fee is not None
                        else s.shadow_taker_fee_rate),
        slippage_bps=(args.slippage_bps if args.slippage_bps is not None
                      else s.shadow_slippage_bps),
        pessimistic_spread_bps=s.shadow_pessimistic_spread_bps,
        funding_mult=s.shadow_funding_mult,
        gap_threshold_s=args.gap_threshold_s,
    )


def cmd_run(args) -> int:
    for path in (args.signals_db, args.bot_db):
        if not Path(path).exists():
            print(f"missing DB: {path}", file=sys.stderr)
            return 2
    try:
        os.nice(10)  # never starve the live collector
    except (AttributeError, OSError):
        pass
    summary = run_labeling(
        args.signals_db, args.bot_db, args.labels_db, _config(args),
        limit=args.limit, force=args.force,
        symbols=args.symbol or None)
    _emit(summary, args.out_json)
    return 0


def cmd_export(args) -> int:
    if not Path(args.labels_db).exists():
        print(f"missing DB: {args.labels_db}", file=sys.stderr)
        return 2
    try:
        result = export_labels(args.labels_db, args.out, args.format)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    _emit(result, None)
    return 0


def cmd_summary(args) -> int:
    if not Path(args.labels_db).exists():
        print(f"missing DB: {args.labels_db}", file=sys.stderr)
        return 2
    _emit(summarize_labels(args.labels_db), args.out_json)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="label all signals (idempotent)")
    run.add_argument("--signals-db", default="data/signals.db")
    run.add_argument("--bot-db", default="data/bot.db")
    run.add_argument("--labels-db", default="data/labels.db")
    run.add_argument("--horizons", default=None,
                     help="comma list of minutes, default 1,5,15,60")
    run.add_argument("--notional", type=float, default=1000.0,
                     help="USD notional sizing the depth walk")
    run.add_argument("--taker-fee", type=float, default=None)
    run.add_argument("--slippage-bps", type=float, default=None)
    run.add_argument("--gap-threshold-s", type=float, default=30.0)
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--symbol", action="append", default=[])
    run.add_argument("--force", action="store_true",
                     help="re-label even final rows")
    run.add_argument("--out-json", default=None)
    run.set_defaults(func=cmd_run)

    exp = sub.add_parser("export", help="export ml_signal_labels")
    exp.add_argument("--labels-db", default="data/labels.db")
    exp.add_argument("--out", required=True)
    exp.add_argument("--format", choices=("csv", "parquet"),
                     default="csv")
    exp.set_defaults(func=cmd_export)

    summ = sub.add_parser("summary", help="report existing labels")
    summ.add_argument("--labels-db", default="data/labels.db")
    summ.add_argument("--out-json", default=None)
    summ.set_defaults(func=cmd_summary)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
