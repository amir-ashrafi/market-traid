"""READ-ONLY Streamlit dashboard — data health only.

Run:  .venv/bin/streamlit run dashboard/app.py

Safety:
- opens data/bot.db with sqlite URI mode=ro + PRAGMA query_only (never writes,
  never locks, does not interfere with the running collector);
- no trading controls, no state-changing buttons, no live API calls, no keys;
- external OI is labeled "external reference — NOT LBank data" and shown as
  disabled / not live-verified;
- all order-book views use is_valid=1 rows only.

Every page auto-refreshes every 30s (st.fragment run_every) and queries are
cached for 30s. Row counts / windows are bounded to stay light on large DBs.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import get_settings
from dashboard import queries

DB_PATH = get_settings().db_path

st.set_page_config(page_title="LBANK_AI_BOT — data health",
                   page_icon="📊", layout="wide")

EXTERNAL_BANNER = (
    "External OI/funding (Bybit/Binance) is **external reference — NOT LBank "
    "data**. It is currently **disabled / not live-verified** and must never "
    "be treated as LBank market data."
)


def _refresh(fn):
    """Auto-refresh every 30s using st.fragment(run_every=...), with a safe
    fallback for older Streamlit versions."""
    fragment = getattr(st, "fragment", None)
    if fragment is None:
        return fn
    try:
        return fragment(run_every=30)(fn)
    except TypeError:
        return fragment()(fn)


def _fmt_ts(ts_ms) -> str:
    if ts_ms is None:
        return "—"
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC")


@st.cache_data(ttl=30, show_spinner=False)
def q_health(db: str) -> dict:
    conn = queries.connect_ro(db)
    try:
        return queries.collector_health(conn)
    finally:
        conn.close()


@st.cache_data(ttl=30, show_spinner=False)
def q_quality(db: str, window_s: float) -> dict:
    conn = queries.connect_ro(db)
    try:
        return queries.data_quality(conn, db, gap_window_s=window_s)
    finally:
        conn.close()


@st.cache_data(ttl=30, show_spinner=False)
def q_symbols(db: str, search: str, category: str, limit: int) -> list[dict]:
    conn = queries.connect_ro(db)
    try:
        return queries.symbols(conn, search, category, limit)
    finally:
        conn.close()


@st.cache_data(ttl=30, show_spinner=False)
def q_series(db: str, symbol: str) -> list[tuple[int, float]]:
    conn = queries.connect_ro(db)
    try:
        return queries.symbol_price_series(conn, symbol)
    finally:
        conn.close()


@st.cache_data(ttl=30, show_spinner=False)
def q_book(db: str, symbol: str) -> dict | None:
    conn = queries.connect_ro(db)
    try:
        return queries.latest_valid_orderbook(conn, symbol)
    finally:
        conn.close()


@st.cache_data(ttl=30, show_spinner=False)
def q_external(db: str) -> dict:
    conn = queries.connect_ro(db)
    try:
        return queries.external_status(conn)
    finally:
        conn.close()


@st.cache_data(ttl=30, show_spinner=False)
def q_shadow(signals_db: str) -> dict:
    return queries.shadow_status(signals_db)


@st.cache_data(ttl=30, show_spinner=False)
def q_backtest(signals_db: str) -> dict:
    return queries.backtest_status(signals_db)


@st.cache_data(ttl=30, show_spinner=False)
def q_ml(signals_db: str) -> dict:
    return queries.ml_status(signals_db)


@st.cache_data(ttl=30, show_spinner=False)
def q_paper(signals_db: str, account_id: str) -> dict:
    return queries.paper_status(signals_db, account_id)


@st.cache_data(ttl=30, show_spinner=False)
def q_execution(signals_db: str) -> dict:
    return queries.execution_status(signals_db)


def _open_or_stop(db: str) -> bool:
    if not Path(db).exists():
        st.error(f"Database not found: `{db}`. Run the collector first "
                 "(`main.py --once`).")
        return False
    return True


# ------------------------------------------------------------- page: health --

@_refresh
def page_health() -> None:
    st.subheader("1 · Collector health")
    h = q_health(str(DB_PATH))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Uptime", f"{h['uptime_pct']:.1f}%" if h["uptime_pct"] is not None else "—")
    c2.metric("Cycles (ok/total)",
              f"{h['ok_cycles']} / {h['total_cycles']}")
    c3.metric("Cycles / hour",
              f"{h['cycles_per_hour']:.0f}" if h["cycles_per_hour"] is not None else "—")
    c4.metric("Cycles last hour", f"{h['cycles_last_hour']}")

    last = h["last_cycle"]
    if last:
        st.write(f"**Last cycle:** {_fmt_ts(last['ts'])} — "
                 f"`{last['status']}` {last['detail']}")
    else:
        st.info("No cycle heartbeats yet.")
    st.caption(f"Last ok: {_fmt_ts(h['last_ok_ts'])} · "
               f"Last error: {_fmt_ts(h['last_error_ts'])} · "
               f"Observed span: {h['span_hours']:.2f}h")

    st.markdown("#### Failed cycles (grouped by error type)")
    if not h["failed"]:
        st.success("No failed cycles recorded.")
    else:
        st.dataframe(pd.DataFrame([
            {"error": f["error"], "count": f["count"],
             "first": _fmt_ts(f["first_ts"]), "last": _fmt_ts(f["last_ts"]),
             "sample timestamps": ", ".join(_fmt_ts(t) for t in f["sample_ts"])}
            for f in h["failed"]]), use_container_width=True, hide_index=True)
    st.caption("Historical rows from before the logging fix may show "
               "'(empty detail)'.")


# ------------------------------------------------------------ page: quality --

@_refresh
def page_quality() -> None:
    st.subheader("2 · Data quality")
    window_h = st.select_slider("Gap analysis window (hours)",
                                options=[1, 2, 6, 12, 24], value=1)
    q = q_quality(str(DB_PATH), float(window_h * 3600))

    c1, c2, c3 = st.columns(3)
    c1.metric("DB size", f"{q['db_size_bytes'] / 1024 / 1024:.1f} MiB")
    c2.metric("Order-book rows valid / total",
              f"{q['book_valid']} / {q['book_total']}")
    c3.metric("Invalid order-book rows (is_valid=0)", f"{q['book_invalid']}")

    st.markdown("#### Rows per table")
    st.dataframe(pd.DataFrame(
        [{"table": t, "rows": n} for t, n in q["counts"].items()]),
        use_container_width=True, hide_index=True)

    st.markdown("#### Growth per day (only for tables with span ≥ 1h)")
    if q["growth"]:
        st.dataframe(pd.DataFrame([
            {"table": g["table"], "rows/day": round(g["rows_per_day"]),
             "MiB/day": round(g["mb_per_day"], 2),
             "measured over days": round(g["span_days"], 2)}
            for g in q["growth"]]), use_container_width=True, hide_index=True)
    else:
        st.info("Not enough time span yet for a per-day estimate.")

    st.markdown(f"#### Gaps (last {window_h}h; worst 10 symbols)")
    for table, g in q["gaps"].items():
        if g is None:
            continue
        scope = "valid rows only" if g["valid_only"] else "all rows"
        st.write(f"**{table}** — {scope}; expected ~"
                 f"{g['threshold_s'] / get_settings().gap_multiplier:.0f}s, "
                 f"threshold {g['threshold_s']:.0f}s")
        c1, c2 = st.columns(2)
        c1.metric("Gaps", g["count"])
        c2.metric("Longest gap", f"{g['longest_s']:.0f}s")
        if g["worst_symbols"]:
            st.dataframe(pd.DataFrame([
                {"symbol": s, "gaps": n, "total gap (s)": round(t)}
                for s, n, t in g["worst_symbols"]]),
                use_container_width=True, hide_index=True)
        else:
            st.success("No gaps in window.")

    st.markdown("#### Order-book age / cadence (latest valid recv-stamped "
                "book per symbol)")
    age = q.get("book_age") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Book symbols fresh / stale",
              f"{age.get('fresh', 0)} / {age.get('stale', 0)}")
    c2.metric("Median book age",
              f"{age['age_median_s']:.0f}s"
              if age.get("age_median_s") is not None else "—")
    c3.metric("p90 book age",
              f"{age['age_p90_s']:.0f}s"
              if age.get("age_p90_s") is not None else "—")
    c4.metric("Median cadence",
              f"{age['cadence_median_s']:.0f}s"
              if age.get("cadence_median_s") is not None else "—")
    st.caption(
        f"Stale after {age.get('stale_after_s', 90):g}s; "
        f"unknown-age (legacy-only) symbols: {age.get('unknown', 0)}. "
        "Hot tier polls faster than baseline (S2.2 two-tier scheduler).")

    st.markdown("#### Symbol history coverage (append-only)")
    hist = q.get("symbol_history") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("History rows", f"{hist.get('rows', 0)}")
    c2.metric("Symbols tracked", f"{hist.get('symbols', 0)}")
    c3.metric("Present / absent",
              f"{hist.get('present', 0)} / {hist.get('absent', 0)}")
    c4.metric("Latest version", _fmt_ts(hist.get("last_valid_from_ts")))

    st.markdown("#### Continuity / retention layers (S4.1)")
    cont = q.get("continuity") or {}
    st.dataframe(pd.DataFrame([
        {"layer": row["layer"], "rows": row["rows"],
         "symbols": row["symbols"],
         "first": _fmt_ts(row["first_ts"]),
         "last": _fmt_ts(row["last_ts"]),
         "gap_bars": row["gap_bars"],
         "latest_day_coverage": (
             "—" if row["latest_day_bucket_coverage"] is None
             else f"{row['latest_day_bucket_coverage']:.1%}")}
        for row in cont.get("layers", [])]),
        use_container_width=True, hide_index=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Protected event windows",
              f"{cont.get('protected_event_windows', 0)}")
    c2.metric("DB size", f"{cont.get('db_bytes', 0) / 1024 / 1024:.1f} MiB")
    c3.metric("Freelist (reusable)",
              f"{cont.get('freelist_bytes', 0) / 1024 / 1024:.1f} MiB")
    if cont.get("worst_symbol_gaps"):
        st.dataframe(pd.DataFrame(cont["worst_symbol_gaps"]),
                     use_container_width=True, hide_index=True)
    st.caption(cont.get("note", ""))

    st.markdown("#### Duplicates (defensive; UNIQUE(symbol, ts) enforced)")
    st.dataframe(pd.DataFrame([
        {"table": t, "duplicates": v["duplicates"],
         "rate": "—" if v["rate"] is None else f"{v['rate']:.3%}",
         "note": v.get("note", "")}
        for t, v in q["duplicates"].items()]),
        use_container_width=True, hide_index=True)


# ------------------------------------------------------------ page: symbols --

@_refresh
def page_symbols() -> None:
    st.subheader("3 · Symbols")
    c1, c2, c3 = st.columns([2, 1, 1])
    search = c1.text_input("Search symbol", placeholder="e.g. BTC, AAPL")
    category = c2.selectbox("Category", ["all", "crypto", "stock", "commodity"])
    limit = c3.number_input("Max rows", min_value=25, max_value=2000,
                            value=500, step=25)
    rows = q_symbols(str(DB_PATH), search, category, int(limit))
    if not rows:
        st.info("No symbols match (or no market data yet).")
        return
    df = pd.DataFrame(rows)[[
        "symbol", "category", "last_price", "volume_24h", "turnover_24h",
        "funding_rate", "funding_interval"]]
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption("Funding interval derived from positionFeeTime: 4h (14400s) "
               "for crypto, 8h (28800s) for tokenized stocks/commodities. "
               "Funding is per-interval, not annualized.")


# ------------------------------------------------------- page: symbol detail --

@_refresh
def page_detail() -> None:
    st.subheader("4 · Symbol detail")
    rows = q_symbols(str(DB_PATH), "", "all", 2000)
    if not rows:
        st.info("No symbols yet.")
        return
    names = [r["symbol"] for r in rows]
    c1, c2 = st.columns([2, 3])
    default = names.index("BTCUSDT") if "BTCUSDT" in names else 0
    symbol = c1.selectbox("Symbol", names, index=default)
    c2.caption("Price chart uses lbank_market; order book uses the latest "
               "is_valid=1 snapshot only.")

    series = q_series(str(DB_PATH), symbol)
    st.markdown("#### Price over time")
    if len(series) < 2:
        st.info("Not enough price points yet.")
    else:
        df = pd.DataFrame(series, columns=["ts", "price"])
        df["time"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        st.line_chart(df.set_index("time")["price"], height=280)

    st.markdown("#### Latest valid order-book snapshot")
    book = q_book(str(DB_PATH), symbol)
    if book is None:
        st.warning("No valid order-book snapshot for this symbol.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best bid", f"{book['best_bid']}")
    c2.metric("Best ask", f"{book['best_ask']}")
    c3.metric("Mid", f"{book['mid']:.8g}" if book["mid"] else "—")
    c4.metric("Imbalance", f"{book['imbalance']:+.3f}"
              if book["imbalance"] is not None else "—")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spread", f"{book['spread']:.8g}"
              if book.get("spread") is not None else "—")
    c2.metric("Spread (bps)", f"{book['spread_bps']:.1f}"
              if book.get("spread_bps") is not None else "—")
    c3.metric("Bid / ask depth",
              f"{book['bid_depth']:.4g} / {book['ask_depth']:.4g}"
              if book.get("bid_depth") is not None else "—")
    c4.metric("Stale", "YES" if book.get("stale") else "no")
    age_text = (f"{book['age_s']:.0f}s" if book.get("age_s") is not None
                else "unknown (legacy request-start row)")
    st.caption(f"Snapshot age: {age_text}; stale after "
               f"{book.get('stale_after_s', 90):g}s. Hot symbols poll "
               "faster than baseline; treat books as lagging confirmation.")

    levels = []
    for lv in book["bids"]:
        levels.append({"price": lv["price"], "bid_volume": lv["volume"],
                       "ask_volume": None})
    for lv in book["asks"]:
        levels.append({"price": lv["price"], "bid_volume": None,
                       "ask_volume": lv["volume"]})
    if levels:
        df = pd.DataFrame(levels).sort_values("price")
        st.bar_chart(df, x="price", y=["bid_volume", "ask_volume"], height=260)
    else:
        st.info("Snapshot payload has no levels.")


# ------------------------------------------------------------ page: external --

@_refresh
def page_external() -> None:
    st.subheader("5 · External reference layer")
    st.warning(EXTERNAL_BANNER)
    e = q_external(str(DB_PATH))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("External OI rows", f"{e['oi_rows']:,}")
    c2.metric("External funding rows", f"{e['funding_rows']:,}")
    c3.metric("Divergence events", f"{e['divergence_events']:,}")
    c4.metric("Last external OI", _fmt_ts(e["last_oi_ts"]))
    if e["by_exchange"]:
        st.dataframe(pd.DataFrame(
            [{"exchange": k, "oi rows": v} for k, v in e["by_exchange"].items()]),
            use_container_width=True, hide_index=True)
    st.caption("Status: disabled by default (EXTERNAL_ENABLE=false) and NOT "
               "live-verified (both exchanges geo-blocked from the build "
               "machine). Signals must record core vs core+external_OI "
               "separately.")


# ------------------------------------------------------------- page: shadow --

@_refresh
def page_shadow() -> None:
    st.subheader("6 · Shadow signals (S3, signal-only)")
    st.warning("Shadow mode: nothing executes. Edge is unproven, "
               "probability is uncalibrated (rule score only), and modeled "
               "fees are unconfirmed for the account tier.")
    settings = get_settings()
    signals_db = settings.signals_db_path or str(
        DB_PATH.with_name("signals.db"))
    s = q_shadow(signals_db)
    if not s["available"]:
        st.info("No signals.db yet — run the collector with "
                "SHADOW_ENABLE=true.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Signals logged", f"{s['signals']:,}")
    c2.metric("Open shadow positions", f"{len(s['open_positions']):,}")
    c3.metric("Closed shadow positions", f"{s['closed_positions']:,}")
    c4.metric("Net shadow PnL (modeled $)", f"{s['net_pnl_usd']:,.2f}")
    if s["by_hypothesis"]:
        st.dataframe(pd.DataFrame(
            [{"hypothesis": k, **v} for k, v in s["by_hypothesis"].items()]),
            use_container_width=True, hide_index=True)
    if s["open_positions"]:
        st.dataframe(pd.DataFrame(s["open_positions"]),
                     use_container_width=True, hide_index=True)
    st.caption(f"Risk verdicts: {s['risk_verdicts']} · "
               f"Signal status: {s['signal_status']}")
    st.subheader("Latest backtest (S4, offline replay)")
    bt = q_backtest(signals_db)
    if not bt["available"]:
        st.info("No backtest run stored yet — run "
                "`.venv/bin/python backtest.py --db data/bot.db "
                "--signals-db data/signals.db`.")
    else:
        m = bt["metrics"]
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Backtest trades", f"{m.get('trades', 0):,}")
        b2.metric("Win rate", f"{(m.get('win_rate') or 0):.1%}")
        b3.metric("Net PnL (modeled $)",
                  f"{m.get('net_pnl_usd', 0):,.2f}")
        b4.metric("Max drawdown $",
                  f"{m.get('max_drawdown_usd', 0):,.2f}")
        if m.get("tiny_sample"):
            st.warning(m.get("sample_note", "Tiny sample."))
        for warning in bt["quality_warnings"]:
            st.warning(warning)
        st.caption(f"Run {bt['run_id']} · calibration models: "
                   f"{[c['method'] for c in bt['calibration_models']]}"
                   f" · {bt['note']}")
    st.subheader("ML layer (stage 6, shadow probability only)")
    ml = q_ml(signals_db)
    if not ml["available"] or ml["latest_model"] is None:
        st.info("No ML model trained yet — training refuses until "
                "enough real labeled outcomes exist. Check with "
                "`.venv/bin/python ml.py build-dataset "
                "--signals-db data/signals.db`.")
    else:
        latest = ml["latest_model"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("ML model", str(latest["kind"]))
        m2.metric("Labeled samples",
                  f"{latest.get('labeled_samples') or 0:,}")
        m3.metric("Test AUC", f"{latest.get('test_auc') or 0:.3f}")
        m4.metric("Shadow predictions", f"{ml['predictions']:,}")
        for warning in latest.get("warnings", []):
            st.warning(warning)
        st.caption(f"Model {latest['model_id']} · "
                   f"{latest['feature_schema_version']} · "
                   f"{ml['note']}")


@_refresh
def page_paper() -> None:
    st.subheader("7 · Paper trading (stage 7, simulated fills)")
    st.warning("Paper only: fills are modeled from collected quotes, "
               "not exchange-verified. No network orders exist and "
               "live trading is blocked. Risk/SL/TP settings below "
               "are display-only; change them via .env/CLI so changes "
               "stay explicit and audited.")
    settings = get_settings()
    signals_db = settings.signals_db_path or str(
        DB_PATH.with_name("signals.db"))
    p = q_paper(signals_db, settings.paper_account_id)
    st.caption(
        f"Config: PAPER_ENABLE={settings.paper_enable} · "
        f"TRADING_MODE={settings.trading_mode} · account "
        f"{settings.paper_account_id} · starting equity "
        f"${settings.paper_starting_equity_usd:,.2f} · risk/trade "
        f"{settings.shadow_risk_pct:.2%} · leverage cap "
        f"{settings.shadow_max_leverage:g}x · max positions "
        f"{settings.shadow_max_positions} · stop "
        f"{settings.shadow_stop_vol_mult:g}x vol (min "
        f"{settings.shadow_min_stop_pct:.2%}) · reward:risk "
        f"{settings.shadow_reward_risk:g} · kill switch "
        f"{settings.paper_kill_switch}")
    if not p["available"] or p["account"] is None:
        st.info("No paper account yet — enable PAPER_ENABLE=true "
                "(or TRADING_MODE=paper) and run the collector.")
        return
    a = p["account"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Paper equity (modeled $)", f"{a['equity_usd']:,.2f}")
    c2.metric("Cash / margin $",
              f"{a['cash_usd']:,.2f} / {a['margin_usd']:,.2f}")
    c3.metric("Realized net PnL $", f"{a['realized_pnl_usd']:,.2f}")
    c4.metric("Kill switch", "ON" if a["kill_switch"] else "off")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Open paper positions", f"{len(p['open_positions']):,}")
    c2.metric("Closed paper positions", f"{p['closed_positions']:,}")
    c3.metric("Closed net PnL $", f"{p['closed_net_pnl_usd']:,.2f}")
    c4.metric("Fees / funding $",
              f"{a['fees_usd']:,.2f} / {a['funding_usd']:,.2f}")
    if p["open_positions"]:
        st.markdown("#### Open paper positions")
        st.dataframe(pd.DataFrame(p["open_positions"]),
                     use_container_width=True, hide_index=True)
    if p["recent_orders"]:
        st.markdown("#### Recent paper orders")
        st.dataframe(pd.DataFrame(p["recent_orders"]),
                     use_container_width=True, hide_index=True)
    if p["recent_fills"]:
        st.markdown("#### Recent simulated fills")
        st.dataframe(pd.DataFrame(p["recent_fills"]),
                     use_container_width=True, hide_index=True)
    st.caption(f"Order status: {p['order_status']} · {p['note']}")
    comp = p["latest_comparison"]
    st.markdown("#### Paper vs backtest (latest stored comparison)")
    if comp is None:
        st.info("No stored comparison yet — run "
                "`.venv/bin/python paper.py compare --signals-db "
                "data/signals.db --db data/bot.db --start ... "
                "--end ... --store`.")
    else:
        rows = []
        for label in ("paper", "backtest"):
            m = comp[label]
            rows.append({"side": label, "trades": m.get("trades"),
                         "win_rate": m.get("win_rate"),
                         "net_pnl_usd": m.get("net_pnl_usd"),
                         "profit_factor": m.get("profit_factor"),
                         "max_drawdown_usd":
                             m.get("max_drawdown_usd")})
        st.dataframe(pd.DataFrame(rows), use_container_width=True,
                     hide_index=True)
        st.caption(
            f"Net PnL diff (paper-backtest): "
            f"{comp['net_pnl_diff_usd']} · matched {comp['matched']} · "
            f"missed in paper {comp['missed_in_paper']} · extra in "
            f"paper {comp['extra_in_paper']} · {comp['note']}")


def page_execution() -> None:
    st.subheader("8 · Execution preparation (stage 8, offline only)")
    st.error("Live trading is IMPOSSIBLE in this stage: the private "
             "LBank futures API is UNCONFIRMED and the code-level "
             "PRIVATE_API_CONFIRMED flag is False. Mock/paper "
             "adapters only; the LBank adapter is a disabled "
             "skeleton that raises on any call.")
    signals_db = settings.signals_db_path or str(
        Path(DB_PATH).with_name("signals.db"))
    e = q_execution(signals_db)
    gates = e["gates"]["gates"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Live possible", str(e["live_possible"]))
    c2.metric("Gates open", f"{sum(gates.values())}/{len(gates)}")
    c3.metric("Audit entries", e["audit"].get("entries", 0))
    st.markdown("#### Live-enablement gates (all default closed)")
    st.dataframe([{"gate": k, "open": v} for k, v in gates.items()],
                 use_container_width=True, hide_index=True)
    st.caption(f"Blockers: {e['gates']['blockers']}")
    st.markdown("#### Adapters")
    for name, desc in e["adapters"].items():
        st.write(f"- **{name}**: {desc}")
    st.markdown("#### Questions for LBank support (written answers "
                "required before any live code)")
    for i, q in enumerate(e["support_questions"], 1):
        st.write(f"{i}. {q}")
    st.caption(e["note"])


PAGES = {
    "Collector health": page_health,
    "Data quality": page_quality,
    "Symbols": page_symbols,
    "Symbol detail": page_detail,
    "External reference": page_external,
    "Shadow signals": page_shadow,
    "Paper trading": page_paper,
    "Execution prep": page_execution,
}


def main() -> None:
    st.title("LBANK_AI_BOT — data health (read-only)")
    st.caption(f"DB: `{DB_PATH}` · opened read-only (mode=ro, query_only) · "
               "auto-refresh 30s · no trading controls")
    if not _open_or_stop(str(DB_PATH)):
        return
    try:
        st.sidebar.header("Pages")
        page = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")
        st.sidebar.divider()
        st.sidebar.caption("External OI: disabled / not live-verified. "
                           "External reference — NOT LBank data.")
        st.sidebar.caption("Read-only: this dashboard never writes to the DB.")
        PAGES[page]()
    except sqlite3.Error as exc:
        st.error(f"Read-only DB query failed: {type(exc).__name__}: {exc}")
        st.caption("If the DB is in WAL mode, the -wal/-shm files must exist "
                   "and be readable (they do while the collector runs).")


main()
