"""Backtest metrics (S4): honest, net-of-costs, no cherry-picking.

All PnL figures are NET of modeled fees, slippage (embedded in
entry/exit prices) and funding, exactly as the S3 shadow ledger
records them. Every closed position is included — losing trades are
never filtered out. Open positions are reported separately with a
mark-to-market estimate and are NOT counted as wins or losses.

Sharpe caveat: trades are irregularly spaced, so the headline Sharpe
is computed from DAILY realized-equity returns and annualized with
sqrt(365). With few trading days it is noise; the sample size is
always reported next to it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

from strategy.models import ShadowPosition

DAY_MS = 86_400_000


@dataclass(frozen=True)
class TradeRecord:
    """One closed shadow position flattened for metrics/export."""
    position_id: str
    signal_id: str
    symbol: str
    category: str
    hypothesis: str
    direction: str
    mode: str
    rule_score: Optional[float]
    decision_ts_ms: Optional[int]
    entry_ts_ms: int
    exit_ts_ms: int
    entry_price: float
    exit_price: float
    exit_reason: str
    qty: float
    notional_usd: float
    leverage: float
    gross_pnl: float
    fees_usd: float
    funding_usd: float
    slippage_est_usd: float
    net_pnl: float
    r_multiple: Optional[float]

    @property
    def win(self) -> bool:
        return self.net_pnl > 0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def trade_record(p: ShadowPosition, *, mode: str = "core",
                 rule_score: Optional[float] = None,
                 decision_ts_ms: Optional[int] = None,
                 slippage_bps: float = 0.0) -> TradeRecord:
    """Flatten a CLOSED position. Slippage is embedded in prices, so
    its dollar impact is an estimate: bps applied to entry+exit
    notional. It is reported for attribution only, never subtracted
    again from net PnL."""
    assert p.status == "closed" and p.exit_ts_ms is not None \
        and p.exit_price is not None
    stop_distance = abs(p.entry_price - p.stop_loss)
    initial_risk = p.qty * stop_distance
    slip = (slippage_bps / 10_000.0) * (
        p.notional_usd + p.qty * p.exit_price)
    return TradeRecord(
        position_id=p.position_id, signal_id=p.signal_id, symbol=p.symbol,
        category=p.category, hypothesis=p.hypothesis,
        direction=p.direction, mode=mode, rule_score=rule_score,
        decision_ts_ms=decision_ts_ms, entry_ts_ms=p.entry_ts_ms,
        exit_ts_ms=p.exit_ts_ms, entry_price=p.entry_price,
        exit_price=p.exit_price, exit_reason=p.exit_reason or "",
        qty=p.qty, notional_usd=p.notional_usd, leverage=p.leverage,
        gross_pnl=p.gross_pnl, fees_usd=p.fees_usd,
        funding_usd=p.funding_usd, slippage_est_usd=slip,
        net_pnl=p.net_pnl,
        r_multiple=(p.net_pnl / initial_risk if initial_risk > 0 else None))


def _percentile(sorted_vals: Sequence[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def equity_curve(trades: Sequence[TradeRecord], equity_usd: float,
                 start_ms: Optional[int] = None) -> list[dict]:
    """Realized equity step series ordered by exit time (deterministic
    tie-break by position id). Starts at equity_usd."""
    ordered = sorted(trades, key=lambda t: (t.exit_ts_ms, t.position_id))
    curve = []
    if start_ms is not None:
        curve.append({"ts_ms": int(start_ms), "equity_usd": equity_usd,
                      "net_pnl_usd": 0.0, "position_id": None})
    equity = equity_usd
    for t in ordered:
        equity += t.net_pnl
        curve.append({"ts_ms": t.exit_ts_ms, "equity_usd": equity,
                      "net_pnl_usd": t.net_pnl,
                      "position_id": t.position_id})
    return curve


def max_drawdown(curve: Sequence[dict]) -> dict:
    """Max peak-to-trough decline of the realized equity curve."""
    peak = None
    peak_ts = None
    worst_usd = 0.0
    worst_pct = 0.0
    trough_ts = None
    for point in curve:
        eq = point["equity_usd"]
        if peak is None or eq > peak:
            peak, peak_ts = eq, point["ts_ms"]
        dd = peak - eq
        if dd > worst_usd:
            worst_usd = dd
            worst_pct = dd / peak if peak and peak > 0 else 0.0
            trough_ts = point["ts_ms"]
    return {"max_drawdown_usd": worst_usd,
            "max_drawdown_pct": worst_pct,
            "peak_ts_ms": peak_ts, "trough_ts_ms": trough_ts}


def daily_sharpe(trades: Sequence[TradeRecord], equity_usd: float,
                 start_ms: int, end_ms: int) -> dict:
    """Sharpe from daily realized-equity returns, sqrt(365) annualized.

    Days with no exits contribute a 0 return (capital was idle/at
    risk in open positions — a stated simplification). Returns None
    Sharpe when there are <2 days or zero variance."""
    if end_ms <= start_ms or equity_usd <= 0:
        return {"sharpe_daily_annualized": None, "sharpe_days": 0,
                "sharpe_note": "empty range"}
    # 24h buckets anchored at the range start (not calendar days, so
    # a 24h range is exactly one bucket regardless of timezone).
    n_days = max(1, math.ceil((end_ms - start_ms) / DAY_MS))
    pnl_by_day: dict[int, float] = {}
    for t in trades:
        day = (t.exit_ts_ms - start_ms) // DAY_MS
        if 0 <= day < n_days:
            pnl_by_day[day] = pnl_by_day.get(day, 0.0) + t.net_pnl
    equity = equity_usd
    returns: list[float] = []
    for day in range(n_days):
        pnl = pnl_by_day.get(day, 0.0)
        returns.append(pnl / equity if equity > 0 else 0.0)
        equity += pnl
    if len(returns) < 2:
        return {"sharpe_daily_annualized": None,
                "sharpe_days": len(returns),
                "sharpe_note": "fewer than 2 days; Sharpe is meaningless"}
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    std = math.sqrt(var)
    if std == 0:
        return {"sharpe_daily_annualized": None,
                "sharpe_days": len(returns),
                "sharpe_note": "zero daily-return variance"}
    return {"sharpe_daily_annualized": mean / std * math.sqrt(365.0),
            "sharpe_days": len(returns),
            "sharpe_note": "daily realized-equity returns x sqrt(365); "
                           "irregular trades, idle days count as 0"}


def _group_stats(trades: Sequence[TradeRecord]) -> dict:
    n = len(trades)
    wins = [t for t in trades if t.win]
    losses = [t for t in trades if t.net_pnl < 0]
    gross_win = sum(t.net_pnl for t in wins)
    gross_loss = -sum(t.net_pnl for t in losses)
    return {
        "trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": (len(wins) / n if n else None),
        "net_pnl_usd": sum(t.net_pnl for t in trades),
        "profit_factor": (gross_win / gross_loss if gross_loss > 0
                          else None),
        "expectancy_usd": (sum(t.net_pnl for t in trades) / n
                           if n else None),
    }


def compute_metrics(
    trades: Sequence[TradeRecord],
    *,
    equity_usd: float,
    start_ms: int,
    end_ms: int,
    open_positions: Sequence[ShadowPosition] = (),
    last_prices: Optional[dict[str, float]] = None,
    min_trades: int = 30,
) -> dict:
    """Full metric set for one backtest run/split. JSON-serializable
    (no inf/NaN: undefined ratios are None with the counts beside)."""
    ordered = sorted(trades, key=lambda t: (t.exit_ts_ms, t.position_id))
    curve = equity_curve(ordered, equity_usd, start_ms=start_ms)
    base = _group_stats(ordered)
    net = base["net_pnl_usd"]
    r_vals = sorted(t.r_multiple for t in ordered
                    if t.r_multiple is not None)
    # exposure: union of [entry, exit] intervals over the range
    intervals = sorted(
        (max(t.entry_ts_ms, start_ms), min(t.exit_ts_ms, end_ms))
        for t in ordered if t.exit_ts_ms > start_ms
        and t.entry_ts_ms < end_ms)
    for p in open_positions:
        intervals.append((max(p.entry_ts_ms, start_ms), end_ms))
    intervals.sort()
    in_market_ms = 0
    cur_lo = cur_hi = None
    for lo, hi in intervals:
        if hi <= lo:
            continue
        if cur_lo is None:
            cur_lo, cur_hi = lo, hi
        elif lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            in_market_ms += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    if cur_lo is not None:
        in_market_ms += cur_hi - cur_lo
    span_ms = max(0, end_ms - start_ms)
    notional_time = sum(
        t.notional_usd * max(0, min(t.exit_ts_ms, end_ms)
                             - max(t.entry_ts_ms, start_ms))
        for t in ordered)
    # open-position mark-to-market (estimate; not in realized metrics)
    unrealized = 0.0
    open_unknown = 0
    for p in open_positions:
        price = (last_prices or {}).get(p.symbol)
        if price is None:
            open_unknown += 1
            continue
        sign = 1.0 if p.direction == "long" else -1.0
        unrealized += sign * p.qty * (price - p.entry_price)

    def grouped(key) -> dict:
        buckets: dict[str, list[TradeRecord]] = {}
        for t in ordered:
            buckets.setdefault(str(key(t)), []).append(t)
        return {k: _group_stats(v) for k, v in sorted(buckets.items())}

    n = len(ordered)
    metrics = {
        "equity_start_usd": equity_usd,
        "equity_end_realized_usd": equity_usd + net,
        "equity_end_mark_to_market_usd": equity_usd + net + unrealized,
        "net_pnl_usd": net,
        "return_pct": (net / equity_usd if equity_usd > 0 else None),
        "trades": n,
        "wins": base["wins"],
        "losses": base["losses"],
        "win_rate": base["win_rate"],
        "profit_factor": base["profit_factor"],
        "profit_factor_note": (
            None if base["profit_factor"] is not None else
            "undefined (no losing trades in sample)"),
        "expectancy_usd": base["expectancy_usd"],
        "avg_win_usd": (sum(t.net_pnl for t in ordered if t.win)
                        / base["wins"] if base["wins"] else None),
        "avg_loss_usd": (sum(t.net_pnl for t in ordered if t.net_pnl < 0)
                         / base["losses"] if base["losses"] else None),
        "gross_pnl_usd": sum(t.gross_pnl for t in ordered),
        "fees_usd": sum(t.fees_usd for t in ordered),
        "funding_usd": sum(t.funding_usd for t in ordered),
        "slippage_est_usd": sum(t.slippage_est_usd for t in ordered),
        "avg_fee_usd": (sum(t.fees_usd for t in ordered) / n if n else None),
        "avg_slippage_est_usd": (
            sum(t.slippage_est_usd for t in ordered) / n if n else None),
        "avg_funding_usd": (
            sum(t.funding_usd for t in ordered) / n if n else None),
        "r_multiple": {
            "n": len(r_vals),
            "mean": (sum(r_vals) / len(r_vals) if r_vals else None),
            "median": _percentile(r_vals, 0.5),
            "p10": _percentile(r_vals, 0.10),
            "p90": _percentile(r_vals, 0.90),
            "min": (r_vals[0] if r_vals else None),
            "max": (r_vals[-1] if r_vals else None),
        },
        "exposure": {
            "time_in_market_pct": (in_market_ms / span_ms
                                   if span_ms else None),
            "avg_gross_exposure_x_equity": (
                notional_time / (equity_usd * span_ms)
                if span_ms and equity_usd > 0 else None),
        },
        "open_positions": len(open_positions),
        "open_unrealized_usd": unrealized,
        "open_without_last_price": open_unknown,
        "by_hypothesis": grouped(lambda t: t.hypothesis),
        "by_symbol": grouped(lambda t: t.symbol),
        "by_category": grouped(lambda t: t.category),
        "by_signal_type": grouped(
            lambda t: f"{t.hypothesis}:{t.direction}:{t.mode}"),
        "by_exit_reason": grouped(lambda t: t.exit_reason),
        "tiny_sample": n < min_trades,
        "min_trades_for_conclusions": min_trades,
        "sample_note": (
            f"only {n} closed trades (< {min_trades}); do not draw "
            "conclusions about edge" if n < min_trades else
            f"{n} closed trades; still validate out-of-sample"),
    }
    metrics.update(max_drawdown(curve))
    metrics.update(daily_sharpe(ordered, equity_usd, start_ms, end_ms))
    return metrics
