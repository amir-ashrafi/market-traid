"""Liquidity tiers + signal clustering CLI (improvement Stage 3;
offline, no network, sources read read-only).

Examples:
    .venv/bin/python tiers.py compute --bot-db /tmp/bot-copy.db \
        --out-db data/tiers.db --window-days 3
    .venv/bin/python tiers.py cluster --signals-db data/signals.db \
        --out-db data/tiers.db --window-min 15
    .venv/bin/python tiers.py show --out-db data/tiers.db

Never point --bot-db/--signals-db at the live collector DBs for
writing: they are opened read-only, and all writes go to --out-db.
Exit codes: 0 ok, 2 missing DB.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from strategy.tiers import (TierConfig, cluster_signals, compute_tiers,
                            load_cluster_map, load_signals, load_tiers,
                            store_clusters, store_tiers)


def _nice() -> None:
    try:
        os.nice(10)  # never starve the live collector
    except (AttributeError, OSError):
        pass


def cmd_compute(args) -> int:
    if not Path(args.bot_db).exists():
        print(f"missing DB: {args.bot_db}", file=sys.stderr)
        return 2
    _nice()
    end_ms = args.end_ms or int(time.time() * 1000)
    start_ms = args.start_ms or int(
        end_ms - args.window_days * 86_400_000)
    config = TierConfig()
    rows = compute_tiers(args.bot_db, start_ms, end_ms, config)
    summary = store_tiers(rows, args.out_db, config)
    summary.update({
        "window_start_ts": start_ms, "window_end_ts": end_ms,
        "top_tier1": [r["symbol"] for r in rows if r["tier"] == 1][:20],
        "thresholds": config.as_dict(),
    })
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


def cmd_cluster(args) -> int:
    if not Path(args.signals_db).exists():
        print(f"missing DB: {args.signals_db}", file=sys.stderr)
        return 2
    _nice()
    signals = load_signals(args.signals_db)
    mapping, clusters = cluster_signals(signals, args.window_min)
    summary = store_clusters(mapping, clusters, args.out_db)
    summary["window_min"] = args.window_min
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


def cmd_show(args) -> int:
    tiers = load_tiers(args.out_db)
    clusters = load_cluster_map(args.out_db)
    counts = {t: sum(1 for v in tiers.values() if v == t)
              for t in (1, 2, 3)}
    print(json.dumps({
        "n_symbols": len(tiers), "tier_counts": counts,
        "n_clustered_signals": len(clusters),
        "n_clusters": len(set(clusters.values())),
    }, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    comp = sub.add_parser("compute", help="compute symbol tiers")
    comp.add_argument("--bot-db", required=True,
                      help="bot.db copy (opened read-only)")
    comp.add_argument("--out-db", default="data/tiers.db")
    comp.add_argument("--window-days", type=float, default=3.0)
    comp.add_argument("--start-ms", type=int, default=None)
    comp.add_argument("--end-ms", type=int, default=None)
    comp.set_defaults(func=cmd_compute)

    clus = sub.add_parser("cluster", help="cluster overlapping signals")
    clus.add_argument("--signals-db", required=True,
                      help="signals.db or labels.db (read-only)")
    clus.add_argument("--out-db", default="data/tiers.db")
    clus.add_argument("--window-min", type=float, default=15.0)
    clus.set_defaults(func=cmd_cluster)

    show = sub.add_parser("show", help="summarise tiers/clusters DB")
    show.add_argument("--out-db", default="data/tiers.db")
    show.set_defaults(func=cmd_show)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
