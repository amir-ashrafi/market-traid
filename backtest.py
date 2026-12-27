"""S4 backtest CLI: offline replay of stored bot.db data.

Examples:
    .venv/bin/python backtest.py --db data/bot.db
    .venv/bin/python backtest.py --db data/bot.db \
        --start 2026-12-01 --end 2026-12-20 \
        --symbols BTCUSDT,ETHUSDT --categories crypto \
        --equity 10000 --risk-pct 0.005 \
        --fee-mult 1 --slippage-mult 2 --funding-mult 1 \
        --walk-forward-folds 3 \
        --out-json data/backtest.json \
        --equity-csv data/equity.csv --trades-csv data/trades.csv
    .venv/bin/python backtest.py --db data/bot.db \
        --sensitivity fee=0.5,1,2 --sensitivity slippage=1,2,4

No live requests are made and nothing executes. Until real data is
collected, results are synthetic-validation only. Legacy
request-start rows are excluded unless --include-legacy-lag-ms is
given explicitly (conservative lag, recorded as an assumption).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from config.settings import get_settings
from strategy.backtest import (BacktestConfig, iter_db_events,
                               load_history, parse_ts_ms,
                               run_backtest_db, run_sensitivity,
                               write_equity_csv, write_json,
                               write_trades_csv)


def _csv_list(raw: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def _parse_sensitivity(specs: list[str]) -> list[dict]:
    variations: list[dict] = []
    for spec in specs:
        key, sep, values = spec.partition("=")
        if not sep:
            raise ValueError(
                f"--sensitivity {spec!r} must look like fee=0.5,1,2")
        key = key.strip().lower()
        for raw in values.split(","):
            value = float(raw)
            if key in ("fee", "fee_mult"):
                variations.append({"fee_mult": value})
            elif key in ("slippage", "slippage_mult"):
                variations.append({"slippage_mult": value})
            elif key in ("funding", "funding_mult"):
                variations.append({"funding_mult": value})
            elif key in ("price_z", "shadow_price_z_threshold"):
                variations.append({"settings_overrides": {
                    "shadow_price_z_threshold": value}})
            elif key in ("volume_z", "shadow_volume_z_threshold"):
                variations.append({"settings_overrides": {
                    "shadow_volume_z_threshold": value}})
            else:
                raise ValueError(
                    f"unknown sensitivity key {key!r} (fee|slippage|"
                    "funding|price_z|volume_z)")
    return variations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LBANK_AI_BOT S4 backtest (offline replay; "
                    "signal-only, nothing executes)")
    parser.add_argument("--db", default="data/bot.db",
                        help="collector SQLite DB (opened read-only)")
    parser.add_argument("--start", help="ISO-8601 or epoch s/ms")
    parser.add_argument("--end", help="ISO-8601 or epoch s/ms (exclusive)")
    parser.add_argument("--symbols", default="",
                        help="comma-separated symbol filter")
    parser.add_argument("--categories", default="",
                        help="comma-separated: crypto,stock,commodity")
    parser.add_argument("--equity", type=float,
                        help="hypothetical equity USD")
    parser.add_argument("--risk-pct", type=float,
                        help="risk fraction per trade, e.g. 0.005")
    parser.add_argument("--fee-mult", type=float, default=1.0,
                        help="ASSUMPTION multiplier on modeled fees")
    parser.add_argument("--slippage-mult", type=float, default=1.0,
                        help="ASSUMPTION multiplier on modeled slippage")
    parser.add_argument("--funding-mult", type=float, default=1.0,
                        help="ASSUMPTION multiplier on modeled funding")
    parser.add_argument("--include-legacy-lag-ms", type=int,
                        help="include legacy request-start rows lagged "
                             "by this many ms (default: exclude)")
    parser.add_argument("--walk-forward-folds", type=int, default=0)
    parser.add_argument("--embargo-s", type=float,
                        help="walk-forward embargo seconds override")
    parser.add_argument("--warmup", type=int,
                        help="detector warm-up samples override")
    parser.add_argument("--price-z", type=float,
                        help="detector price z-threshold override")
    parser.add_argument("--volume-z", type=float,
                        help="detector volume z-threshold override")
    parser.add_argument("--min-turnover", type=float,
                        help="detector min 24h turnover USD override")
    parser.add_argument("--calibration", default="platt,isotonic",
                        help="comma-separated: platt,isotonic")
    parser.add_argument("--sensitivity", action="append", default=[],
                        help="e.g. fee=0.5,1,2 (repeatable)")
    parser.add_argument("--signals-db",
                        help="persist backtest signals/results/"
                             "calibration to this signals.db")
    parser.add_argument("--run-id",
                        default=f"backtest-{int(time.time())}")
    parser.add_argument("--out-json", help="write full result JSON")
    parser.add_argument("--equity-csv", help="write equity curve CSV")
    parser.add_argument("--trades-csv", help="write trades CSV")
    args = parser.parse_args(argv)

    settings = get_settings()
    config = BacktestConfig(
        run_id=args.run_id,
        start_ms=parse_ts_ms(args.start) if args.start else None,
        end_ms=parse_ts_ms(args.end) if args.end else None,
        symbols=_csv_list(args.symbols),
        categories=_csv_list(args.categories),
        equity_usd=args.equity,
        risk_pct=args.risk_pct,
        fee_mult=args.fee_mult,
        slippage_mult=args.slippage_mult,
        funding_mult=args.funding_mult,
        include_legacy_lag_ms=args.include_legacy_lag_ms,
        calibration_methods=_csv_list(args.calibration),
        walk_forward_folds=args.walk_forward_folds,
        embargo_s=args.embargo_s,
        signals_db_path=args.signals_db,
        settings_overrides={
            k: v for k, v in {
                "shadow_warmup_samples": args.warmup,
                "shadow_price_z_threshold": args.price_z,
                "shadow_volume_z_threshold": args.volume_z,
                "shadow_min_turnover_usd": args.min_turnover,
            }.items() if v is not None},
    )
    try:
        result = run_backtest_db(args.db, settings, config)
        sensitivity = []
        if args.sensitivity:
            history = load_history(args.db)
            sensitivity = run_sensitivity(
                lambda: iter_db_events(args.db, config, settings,
                                       history),
                settings, config,
                _parse_sensitivity(args.sensitivity),
                quality=result.quality, history=history)
    except (FileNotFoundError, ValueError) as exc:
        print(f"backtest failed: {exc}", file=sys.stderr)
        return 2

    m = result.metrics
    print("S4 backtest (offline replay; nothing executes; fees/"
          "slippage/funding are labeled assumptions)")
    print(f"events: {result.event_counts}  signals: "
          f"{result.signals['signals']}  vetoed: "
          f"{result.signals['vetoed']}  cost-rejected: "
          f"{result.signals['cost_rejected']}")
    print(f"closed trades: {m['trades']}  win rate: "
          f"{m['win_rate']}  profit factor: {m['profit_factor']}")
    print(f"net PnL (modeled): ${m['net_pnl_usd']:.2f}  return: "
          f"{m['return_pct']}  max drawdown: "
          f"${m['max_drawdown_usd']:.2f} ({m['max_drawdown_pct']:.2%})")
    print(f"Sharpe (daily, annualized): "
          f"{m['sharpe_daily_annualized']} over {m['sharpe_days']} days")
    for split in result.splits:
        sm = split["metrics"]
        print(f"  {split['name']}: trades={sm['trades']} "
              f"net=${sm['net_pnl_usd']:.2f} "
              f"tiny_sample={sm['tiny_sample']}")
    for method, entry in result.calibration.get("methods", {}).items():
        test = entry.get("test", {})
        print(f"  calibration[{method}] test n={test.get('n')} "
              f"brier={test.get('brier_calibrated')} "
              f"(raw score {test.get('brier_raw_score')}) "
              f"tiny_sample={test.get('tiny_sample')}")
    for entry in sensitivity:
        sm = entry["metrics"]
        print(f"  sensitivity {entry['variation']}: "
              f"trades={sm['trades']} net=${sm['net_pnl_usd']:.2f}")
    for warning in result.warnings:
        print(f"WARNING: {warning}")
    if args.out_json:
        payload = result.as_dict()
        if sensitivity:
            payload["sensitivity"] = sensitivity
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str),
            encoding="utf-8")
        print(f"wrote {args.out_json}")
    if args.equity_csv:
        print(f"wrote {write_equity_csv(result, args.equity_csv)}")
    if args.trades_csv:
        print(f"wrote {write_trades_csv(result, args.trades_csv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
