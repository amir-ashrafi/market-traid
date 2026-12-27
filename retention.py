"""S4.1 continuous-data retention CLI (offline; no network).

Examples:
  # Incremental aggregates from the persisted watermark (default;
  # steady-state runs touch only new buckets + overlap):
  .venv/bin/python retention.py aggregate --db data/bot.db
  # Full-history rebuild (explicit only; slow, CPU-heavy):
  .venv/bin/python retention.py aggregate --db data/bot.db --full

  # Protect raw windows around shadow signals, then dry-run retention
  # (DEFAULT: deletes nothing):
  .venv/bin/python retention.py retention --db data/bot.db \
      --signals-db data/signals.db

  # Actually prune verified, unprotected raw rows older than the cutoff:
  .venv/bin/python retention.py retention --db data/bot.db \
      --signals-db data/signals.db --apply

  # Continuity/coverage report (read-only):
  .venv/bin/python retention.py coverage --db data/bot.db --days 30

Retention never deletes silently: dry-run is the default, pruning
requires verified complete aggregates per bucket, protected event
windows and legacy rows are always kept, and VACUUM only runs with an
explicit --vacuum alongside --apply.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from config.settings import get_settings
from data.retention import (RetentionPolicy, apply_retention,
                            build_aggregates, continuity_report,
                            ensure_schema, plan_retention,
                            sync_signal_event_windows)


def _parse_ts(value: str | None) -> int | None:
    if not value:
        return None
    text = value.strip()
    if text.isdigit():
        return int(text)
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _policy(args: argparse.Namespace) -> RetentionPolicy:
    s = get_settings()
    return RetentionPolicy(
        raw_keep_days=(args.raw_keep_days if args.raw_keep_days is not None
                       else s.retention_raw_keep_days),
        event_pre_minutes=s.retention_event_pre_minutes,
        event_post_minutes=s.retention_event_post_minutes,
        aggregate_yield_s=(args.yield_s if getattr(args, "yield_s", None)
                           is not None
                           else s.retention_aggregate_yield_s),
        market_interval_s=s.market_interval_s,
        gap_threshold_s=s.retention_gap_threshold_s,
        book_stale_after_s=s.book_stale_after_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="S4.1 aggregation + tiered retention (offline)")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--db", default="data/bot.db")
        p.add_argument("--signals-db", default=None,
                       help="signals.db for event-window protection "
                            "(default: signals.db next to --db)")
        p.add_argument("--raw-keep-days", type=float, default=None,
                       help="override RETENTION_RAW_KEEP_DAYS (default 30)")

    p_agg = sub.add_parser("aggregate", help="build 1m/5m aggregates")
    common(p_agg)
    p_agg.add_argument("--start", default=None,
                       help="ISO date/datetime or epoch ms")
    p_agg.add_argument("--end", default=None,
                       help="ISO date/datetime or epoch ms")
    p_agg.add_argument("--full", action="store_true",
                       help="rebuild from the earliest raw row "
                            "(default: incremental from watermark)")
    p_agg.add_argument("--yield-s", type=float, default=None,
                       help="sleep between 5m chunks so aggregation "
                            "never starves the collector "
                            "(default RETENTION_AGGREGATE_YIELD_S=0.2)")
    p_agg.add_argument("--nice", type=int, default=10,
                       help="os.nice increment for aggregate "
                            "(default 10; 0 disables)")

    p_ret = sub.add_parser(
        "retention", help="dry-run (default) or --apply verified pruning")
    common(p_ret)
    p_ret.add_argument("--apply", action="store_true",
                       help="actually delete verified unprotected raw rows")
    p_ret.add_argument("--dry-run", action="store_true",
                       help="explicit dry-run (the default)")
    p_ret.add_argument("--vacuum", action="store_true",
                       help="VACUUM after --apply (explicit opt-in only)")

    p_cov = sub.add_parser("coverage", help="continuity report (read-only)")
    common(p_cov)
    p_cov.add_argument("--days", type=int, default=7)

    args = parser.parse_args(argv)
    db_path = Path(args.db)
    if not db_path.exists():
        print(f"database not found: {db_path}", file=sys.stderr)
        return 2
    signals_db = (Path(args.signals_db) if args.signals_db
                  else db_path.parent / "signals.db")
    policy = _policy(args)

    if args.command == "coverage":
        conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
        try:
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            print(json.dumps(continuity_report(conn, days=args.days),
                             indent=2, default=str))
        finally:
            conn.close()
        return 0

    if args.command == "retention" and not args.apply:
        # Dry-run is truly read-only: no schema creation, no writes.
        conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
        try:
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            plan = plan_retention(conn, policy)
        finally:
            conn.close()
        print(json.dumps(plan, indent=2, default=str))
        print("dry-run: nothing deleted. Re-run with --apply to prune "
              "verified, unprotected raw rows.", file=sys.stderr)
        return 0

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        # busy_timeout + the bounded lock retry in data.retention /
        # data.sqlite_lock let aggregation coexist with the live
        # collector writer instead of failing "database is locked".
        conn.execute("PRAGMA busy_timeout=5000")
        ensure_schema(conn)
        conn.commit()
        if args.command == "aggregate":
            if args.nice:
                try:
                    os.nice(args.nice)  # collector keeps CPU priority
                except (AttributeError, OSError):
                    pass
            result = build_aggregates(
                conn, _parse_ts(args.start), _parse_ts(args.end), policy,
                full=args.full)
            result["event_windows"] = sync_signal_event_windows(
                conn, signals_db, policy)
            print(json.dumps(result, indent=2, default=str))
            return 0
        # retention --apply: protect events first, then aggregate+prune.
        protected = sync_signal_event_windows(conn, signals_db, policy)
        result = apply_retention(conn, policy, vacuum=args.vacuum)
        result["event_windows"] = protected
        print(json.dumps(result, indent=2, default=str))
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
