"""Paper-trading CLI (stage 7): status, comparison, kill switch.

Examples:
  .venv/bin/python paper.py status --signals-db data/signals.db
  .venv/bin/python paper.py compare --signals-db data/signals.db \
      --db data/bot.db --start 2026-12-01 --end 2026-12-20
  .venv/bin/python paper.py kill --signals-db data/signals.db --flatten
  .venv/bin/python paper.py release-kill --signals-db data/signals.db

Paper fills are simulated/modeled from collected quotes, never sent
to an exchange and not exchange-verified. Live trading is blocked.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from config.settings import get_settings
from dashboard.queries import paper_status
from strategy.backtest import BacktestConfig, parse_ts_ms, run_backtest_db
from strategy.paper import (PaperTradingEngine, compare_paper_backtest,
                            paper_trades_from_store,
                            rejected_reasons_from_store)
from strategy.store import SignalsStore


def _engine(signals_db: str, account_id: str | None) -> PaperTradingEngine:
    settings = replace(get_settings(), paper_enable=True)
    settings.assert_safe_mode()
    return PaperTradingEngine(settings, SignalsStore(signals_db),
                              account_id=account_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LBANK_AI_BOT paper trading (simulated fills only)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("status", "compare", "kill", "release-kill", "flatten"):
        p = sub.add_parser(name)
        p.add_argument("--signals-db", default="data/signals.db")
        p.add_argument("--account-id", default=None)
        if name == "compare":
            p.add_argument("--db", default=None,
                           help="bot.db: run same-period backtest; "
                                "omit to compare vs stored shadow "
                                "positions")
            p.add_argument("--start", required=True,
                           help="ISO date/time or epoch s/ms")
            p.add_argument("--end", required=True)
            p.add_argument("--store", action="store_true",
                           help="persist comparison in signals.db")
            p.add_argument("--out-json", default=None)
        if name == "kill":
            p.add_argument("--flatten", action="store_true",
                           help="also create simulated exit orders "
                                "(fill on next collected quote)")
    args = parser.parse_args(argv)
    settings = get_settings()
    settings.assert_safe_mode()
    account_id = args.account_id or settings.paper_account_id

    if args.cmd == "status":
        print(json.dumps(paper_status(args.signals_db, account_id),
                         indent=2, default=str))
        return 0

    if args.cmd == "compare":
        start_ms, end_ms = parse_ts_ms(args.start), parse_ts_ms(args.end)
        if end_ms <= start_ms:
            print("error: --end must be after --start", file=sys.stderr)
            return 2
        store = SignalsStore(args.signals_db)
        try:
            paper = paper_trades_from_store(
                store, account_id, start_ms, end_ms)
            if args.db:
                result = run_backtest_db(
                    args.db, settings,
                    BacktestConfig(
                        run_id="paper-compare", start_ms=start_ms,
                        end_ms=end_ms,
                        equity_usd=settings.paper_starting_equity_usd,
                        calibration_methods=()))
                backtest = [t.as_dict() for t in result.trades]
                baseline = "backtest_replay"
            else:
                rows = store.conn.execute(
                    "SELECT p.*, s.decision_ts AS decision_ts_ms "
                    "FROM shadow_positions p LEFT JOIN signals s "
                    "ON s.signal_id=p.signal_id "
                    "WHERE p.status='closed' AND p.entry_ts>=? "
                    "AND p.entry_ts<? ORDER BY p.entry_ts",
                    (start_ms, end_ms)).fetchall()
                backtest = [{
                    "position_id": r["position_id"],
                    "signal_id": r["signal_id"], "symbol": r["symbol"],
                    "category": r["category"],
                    "hypothesis": r["hypothesis"],
                    "direction": r["direction"],
                    "decision_ts_ms": r["decision_ts_ms"],
                    "entry_ts_ms": r["entry_ts"],
                    "exit_ts_ms": r["exit_ts"],
                    "entry_price": r["entry_price"],
                    "exit_price": r["exit_price"],
                    "exit_reason": r["exit_reason"], "qty": r["qty"],
                    "notional_usd": r["notional_usd"],
                    "leverage": r["leverage"],
                    "gross_pnl": r["gross_pnl"],
                    "fees_usd": r["fees_usd"],
                    "funding_usd": r["funding_usd"],
                    "slippage_est_usd": (
                        settings.shadow_slippage_bps / 10_000.0) * (
                            r["notional_usd"]
                            + r["qty"] * (r["exit_price"] or 0.0)),
                    "net_pnl": r["net_pnl"],
                } for r in rows]
                baseline = "stored_shadow_positions"
            report = compare_paper_backtest(
                paper, backtest, start_ms=start_ms, end_ms=end_ms,
                equity_usd=settings.paper_starting_equity_usd,
                slippage_bps=settings.shadow_slippage_bps,
                rejected_reasons=rejected_reasons_from_store(
                    store, account_id))
            report["baseline"] = baseline
            if args.store:
                comparison_id = f"cmp-{int(time.time() * 1000)}"
                with store.conn:
                    store.conn.execute(
                        "INSERT OR REPLACE INTO paper_comparisons "
                        "VALUES (?,?,?,?,?,?)",
                        (comparison_id, account_id,
                         int(time.time() * 1000), start_ms, end_ms,
                         json.dumps(report, sort_keys=True,
                                    default=str)))
                report["comparison_id"] = comparison_id
        finally:
            store.close()
        text = json.dumps(report, indent=2, default=str)
        if args.out_json:
            Path(args.out_json).write_text(text, encoding="utf-8")
        print(text)
        return 0

    engine = _engine(args.signals_db, account_id)
    try:
        if args.cmd == "kill":
            result = engine.set_kill_switch(
                True, flatten=args.flatten, source="cli")
        elif args.cmd == "release-kill":
            result = engine.set_kill_switch(False, source="cli")
        else:  # flatten
            orders = engine.flatten(reason="manual_flatten")
            result = {"flatten_orders": [o.as_dict() for o in orders],
                      "account": engine.account_snapshot(),
                      "note": "simulated exits fill on next quote"}
        print(json.dumps(result, indent=2, default=str))
        return 0
    finally:
        engine.store.close()


if __name__ == "__main__":
    raise SystemExit(main())
