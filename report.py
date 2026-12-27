"""Data-quality + mapping-coverage report from the stored DB (no network).

Run: .venv/bin/python report.py [--db data/bot.db]

Sessions: the stored snapshots are split into continuous collection runs at
gaps > 10 min. Gaps, rows/day and growth are computed ONLY over the latest
continuous session; whole-DB totals are shown separately and are explicitly
NOT used for those metrics (they include downtime).

The report also measures and explains per-cycle coverage: how many symbols
LBank's marketData actually returns vs how many instruments are listed, and
whether the collector skips unchanged rows (it does not).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from config.settings import Settings, get_settings

SESSION_GAP_S = 600.0  # split collection runs at gaps > 10 min
TABLES = ("lbank_market", "lbank_orderbook", "lbank_funding")


def _exists(storage, table: str) -> bool:
    return storage.conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table,)).fetchone() is not None


def _fetchone_or(storage, table: str, sql: str, default):
    """fetchone() when the table exists, else a default row (read-only
    report on a legacy/minimal DB must not crash or migrate)."""
    if not _exists(storage, table):
        return default
    return storage.conn.execute(sql).fetchone()


def _fmt_ts(ms: int | None) -> str:
    if not ms:
        return "—"
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S")


def _fmt_dur(seconds: float) -> str:
    if seconds >= 86400:
        return f"{seconds / 86400:.2f}d"
    if seconds >= 3600:
        return f"{seconds / 3600:.2f}h"
    if seconds >= 60:
        return f"{seconds / 60:.1f}m"
    return f"{seconds:.0f}s"


def report(db_path: Path, settings: Settings | None = None) -> str:
    from data.categories import classify
    from data.quality import (detect_gaps, detect_sessions, duplicates_in_table,
                              expected_interval_s)
    from data.storage import Storage

    s = settings or get_settings()
    # S2.1: truly read-only — mode=ro URI, no schema, no migrations,
    # no writes of any kind (previously Storage() could migrate the DB).
    storage = Storage(db_path, read_only=True)
    try:
        counts = storage.row_counts()
        lines = ["=" * 60, "DATA-QUALITY + MAPPING REPORT (offline, from DB)",
                 f"DB file: {db_path.resolve()}", "=" * 60]

        # ------------------------------------------------------- sessions --
        sessions = (detect_sessions(storage.conn, "lbank_market",
                                    gap_s=SESSION_GAP_S)
                    if _exists(storage, "lbank_market") else [])
        latest = sessions[-1] if sessions else None
        lines += ["", f"Collection sessions (split at gaps > "
                  f"{SESSION_GAP_S / 60:.0f} min, from lbank_market batches):"]
        if not sessions:
            lines.append("  (no market data yet)")
        for i, sess in enumerate(sessions, 1):
            tag = "  <-- LATEST" if sess is latest else ""
            lines.append(
                f"  #{i}: {_fmt_ts(sess.start_ms)} -> {_fmt_ts(sess.end_ms)}  "
                f"dur={_fmt_dur(sess.duration_s)}  batches={sess.batches}  "
                f"rows={sess.rows}  symbols={sess.symbols}  "
                f"avg_cycle={sess.avg_cycle_s:.1f}s{tag}")
        if len(sessions) > 1:
            lines.append("  downtime between sessions:")
            for prev, nxt in zip(sessions, sessions[1:]):
                gap = (nxt.start_ms - prev.end_ms) / 1000
                lines.append(f"    {_fmt_ts(prev.end_ms)} -> "
                             f"{_fmt_ts(nxt.start_ms)}  ({_fmt_dur(gap)})")

        # ----------------------------------- latest session: rows/day+gaps --
        table_bytes = storage.table_bytes()
        avg_bytes: dict[str, float] = {}
        for table in TABLES:
            n = counts.get(table, 0)
            if n and table_bytes.get(table):
                avg_bytes[table] = table_bytes[table] / n

        measured_rpd: dict[str, float] = {}
        rough = False
        if latest is not None:
            days = latest.duration_s / 86400
            rough = latest.duration_s < 3600
            lines += ["", "Latest continuous session — rows/day, growth and "
                      "gaps use THIS window only:"]
            lines.append(f"  window: {_fmt_ts(latest.start_ms)} -> "
                         f"{_fmt_ts(latest.end_ms)} "
                         f"(span {_fmt_dur(latest.duration_s)})")
            for table in TABLES:
                if not _exists(storage, table):
                    continue
                n = storage.conn.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE ts BETWEEN ? AND ?",
                    (latest.start_ms, latest.end_ms)).fetchone()[0]
                if n == 0:
                    continue
                if latest.duration_s <= 0:
                    lines.append(f"  {table}: {n} rows (single batch; "
                                 "no rate yet)")
                    continue
                rpd = n / days
                measured_rpd[table] = rpd
                mbpd = rpd * avg_bytes.get(table, 0) / 1024 / 1024
                note = " (span < 1h: rough)" if rough else ""
                lines.append(f"  {table}: {n} rows in session, "
                             f"{rpd:,.0f} rows/day, {mbpd:.2f} MiB/day{note}")

            # gaps within the latest session only
            lines += ["", "Gap summary (latest session only; flag when > "
                      f"{s.gap_multiplier}x expected):"]
            for table in ("lbank_market", "lbank_orderbook"):
                if not _exists(storage, table):
                    continue
                expected = expected_interval_s(table, s)
                valid_only = table == "lbank_orderbook"
                gaps = detect_gaps(storage.conn, table, expected,
                                   s.gap_multiplier, valid_only=valid_only,
                                   since_ms=latest.start_ms,
                                   until_ms=latest.end_ms)
                lines.append(f"  [{table}] expected interval ~{expected:.0f}s, "
                             f"threshold {expected * s.gap_multiplier:.0f}s"
                             + (", valid rows only" if valid_only else ""))
                if not gaps:
                    lines.append("    (no gaps)")
                    continue
                worst = max(gaps, key=lambda g: g.gap_s)
                by_symbol: dict[str, list[float]] = {}
                for g in gaps:
                    by_symbol.setdefault(g.symbol, []).append(g.gap_s)
                causes = _gap_causes(storage, gaps, expected)
                lines.append(f"    total gaps: {len(gaps)}  "
                             f"longest: {worst.symbol} {worst.gap_s:.0f}s")
                lines.append("    worst symbols by total gap time:")
                for symbol, gap_list in sorted(
                        by_symbol.items(), key=lambda kv: -sum(kv[1]))[:10]:
                    lines.append(f"      {symbol}: {len(gap_list)} gaps, "
                                 f"{sum(gap_list):.0f}s total")
                lines.append(f"    causes: routine={causes['routine']} "
                             f"downtime?={causes['downtime']} "
                             f"error-overlap={causes['error']}")

            # ---------------------------------- per-cycle coverage analysis --
            lines += _per_cycle_analysis(storage, latest, counts, s)
            lines += _missing_metric(storage)

        # ------------------------------------------------ whole-DB totals --
        size = db_path.stat().st_size if db_path.exists() else 0
        lines += ["", "Whole-DB totals (include downtime — NOT used for gap / "
                  "rows-per-day / growth metrics):"]
        for table, n in counts.items():
            lines.append(f"  {table:20s} {n}")
        lines.append(f"  DB size: {size / 1024 / 1024:.2f} MiB "
                     f"({size} bytes)")
        if table_bytes:
            lines.append("  measured per table+indexes (dbstat):")
            for table, b in sorted(table_bytes.items(), key=lambda kv: -kv[1]):
                lines.append(f"    {table:20s} {b / 1024 / 1024:.2f} MiB")
        for table in TABLES:
            span = storage.time_span_ms(table)
            n = counts.get(table, 0)
            if not span or span[1] <= span[0] or n == 0:
                continue
            days = (span[1] - span[0]) / 1000 / 86400
            if days < 1 / 24:  # whole-DB average only if span >= 1h
                continue
            rpd = n / days
            mbpd = rpd * avg_bytes.get(table, 0) / 1024 / 1024
            lines.append(f"  {table} whole-DB average: {rpd:,.0f} rows/day, "
                         f"{mbpd:.2f} MiB/day over {days:.2f} days "
                         "(includes downtime)")

        # --- disk estimate from MEASURED latest-session rates + retention ---
        lines += ["", "Disk estimate (measured latest-session rates; "
                  "monthly = 30 days):"]
        if latest is not None and measured_rpd:
            total_mb_day = 0.0
            for table, rpd in measured_rpd.items():
                mbpd = rpd * avg_bytes.get(table, 0) / 1024 / 1024
                total_mb_day += mbpd
                lines.append(
                    f"  {table}: {rpd:,.0f} rows/day -> {mbpd:.2f} MiB/day "
                    f"-> {mbpd * 30 / 1024:.2f} GiB/month")
            lines.append(f"  TOTAL: {total_mb_day:.2f} MiB/day -> "
                         f"{total_mb_day * 30 / 1024:.2f} GiB/month")
            if rough:
                lines.append("  (latest session is < 1h: rates are rough)")
            if "lbank_funding" in measured_rpd:
                lines.append("  lbank_funding above was measured with the OLD "
                             "every-cycle writes; the new change-only logic "
                             "(rate/time change + 1/h heartbeat) will be much "
                             "lower — re-measure after the next session.")
        else:
            lines.append("  (no measurable latest session yet; run the "
                         "collector to get measured rates)")
        lines.append("  Retention (S4.1): raw recv rows kept "
                     f"{s.retention_raw_keep_days:g} days by default "
                     "(RETENTION_RAW_KEEP_DAYS), 1m/5m aggregates and "
                     "protected event windows kept indefinitely. Pruning "
                     "is explicit via retention.py (dry-run default, "
                     "verified aggregates only); the collector never "
                     "deletes data.")

        # --- uptime ---
        lines += ["", "Uptime (collector cycles, whole DB, from "
                  "collector_health):"]
        total, ok = _cycle_stats(storage)
        if total:
            lines.append(f"  cycles: {total}  ok: {ok}  uptime: {ok / total:.1%}")
        else:
            lines.append("  (no cycle heartbeats yet)")

        # --- failed cycles ---
        lines += ["", "Failed cycles (error heartbeats):"]
        failed = _failed_cycles(storage)
        if not failed:
            lines.append("  (none)")
        for detail, n, examples in failed:
            lines.append(f"  {n}x '{detail[:80]}' e.g. ts={examples}")
        lines.append("  (historical rows may show empty detail; newer builds "
                     "log 'ExceptionType: message')")

        # --- duplicates ---
        lines += ["", "Duplicates (defensive check, whole DB; inserts are "
                  "UNIQUE-guarded):"]
        for table in ("lbank_market", "lbank_orderbook"):
            if not _exists(storage, table):
                lines.append(f"  {table}: (table missing)")
                continue
            dup = duplicates_in_table(storage.conn, table)
            total_rows = counts.get(table, 0)
            rate_dup = dup / total_rows if total_rows else 0.0
            lines.append(f"  {table}: {dup} duplicates, rate {rate_dup:.2%}")

        # --- order-book validity (legacy NULL-book bug) ---
        lines += ["", "Order-book validity (invalid rows are KEPT, never "
                  "deleted; analysis uses is_valid=1 only):"]
        validity = storage.orderbook_validity()
        if validity["total"] == 0:
            lines.append("  (no order-book rows)")
        else:
            lines.append(f"  total={validity['total']}  "
                         f"valid={validity['valid']}  "
                         f"invalid={validity['invalid']}")
        empty_rows = _fetchone_or(
            storage, "data_quality",
            "SELECT COUNT(*), MAX(value) FROM data_quality "
            "WHERE component='lbank.orderbook' AND metric='empty_payload'",
            (0, None))
        consec = _fetchone_or(
            storage, "data_quality",
            "SELECT MAX(value) FROM data_quality "
            "WHERE component='lbank.orderbook' AND metric='consecutive_empty'",
            (None,))
        if empty_rows and empty_rows[0]:
            lines.append(f"  empty books skipped (not stored): {empty_rows[0]}"
                         f"  (max consecutive: {int(consec[0]) if consec[0] else 0})")
        invalid_rows = _fetchone_or(
            storage, "data_quality",
            "SELECT COUNT(*) FROM data_quality "
            "WHERE component='lbank.orderbook' AND metric='invalid_book'",
            (0,))
        if invalid_rows and invalid_rows[0]:
            lines.append(f"  sanity-rejected books (not stored): {invalid_rows[0]}")
        paused = _fetchone_or(
            storage, "collector_health",
            "SELECT COUNT(*), MAX(ts) FROM collector_health "
            "WHERE source='lbank.orderbook' AND status='paused'",
            (0, None))
        if paused and paused[0]:
            lines.append(f"  ** BOOK LOOP PAUSED {paused[0]}x "
                         f"(last ts={paused[1]}) — 5+ consecutive empty/invalid "
                         f"books; investigate response shape before trusting "
                         f"book analysis **")

        lines += _book_age_summary(storage, s)
        lines += _symbol_history_summary(storage)
        lines += _continuity_summary(storage)

        # --- snapshots per symbol with category tags ---
        for table in ("lbank_market", "lbank_orderbook"):
            lines += ["", f"Snapshots per symbol [{table}] (category tag):"]
            rows = storage.snapshots_per_symbol(table)
            if not rows:
                lines.append("  (no data yet)")
            cat_totals: dict[str, int] = {}
            for symbol, n in rows:
                cat = classify(symbol, s.category_overrides)
                cat_totals[cat] = cat_totals.get(cat, 0) + n
            for symbol, n in rows[:50]:
                lines.append(f"  {symbol:24s} {n:>8d}  [{classify(symbol, s.category_overrides)}]")
            if len(rows) > 50:
                lines.append(f"  ... and {len(rows) - 50} more")
            lines.append(f"  category totals: " +
                         ", ".join(f"{k}={v}" for k, v in sorted(cat_totals.items())))

        lines += ["", "Data quality metrics (recorded per cycle):"]
        quality = storage.data_quality_summary()
        if not quality:
            lines.append("  (no data-quality rows yet)")
        for component, metric, count, avg, lo, hi in quality:
            lines.append(
                f"  {component}.{metric}: n={count} avg={avg:.3g} "
                f"min={lo:.3g} max={hi:.3g}")

        lines += ["", "Mapping coverage (latest run per exchange):"]
        coverage = storage.mapping_coverage()
        if not coverage:
            lines.append("  (no mapping rows yet)")
        for exchange, cov in coverage.items():
            lines.append(f"  {exchange}: {cov:.1%}")

        lines += ["", "Unmapped symbols (with reason):"]
        unmapped = storage.unmapped_symbols()
        if not unmapped:
            lines.append("  (none)")
        for row in unmapped[:50]:
            lines.append(f"  {row}")
        if len(unmapped) > 50:
            lines.append(f"  ... and {len(unmapped) - 50} more")

        lines += _external_summary(storage)
        lines += _shadow_summary(db_path, s)
        lines += _backtest_summary(db_path, s)
        lines += _ml_summary(db_path, s)
        lines += _paper_summary(db_path, s)
        lines += _execution_summary(db_path, s)
        lines += ["", "NOTE: ext_* tables are 'external reference — NOT LBank data'.",
                  "NOTE: S2.2 two-tier book cadence at defaults is ~6.7s for "
                  "hot symbols and ~44.4s for baseline symbols inside a "
                  "0.9 req/s book budget; book confirmations lag fast "
                  "moves — see README."]
        return "\n".join(lines)
    finally:
        storage.close()


def _book_age_summary(storage, settings) -> list[str]:
    """Latest valid recv-stamped book age/cadence distribution (S2.2).
    Legacy-only symbols count as unknown/stale, never fresh."""
    out = ["", "Order-book age/cadence (latest valid recv-stamped book "
           "per symbol):"]
    dist = storage.book_age_distribution(
        stale_after_s=settings.book_stale_after_s)
    if not dist["symbols"]:
        out.append("  (no valid order-book rows)")
        return out

    def fmt(value) -> str:
        return f"{value:.1f}s" if value is not None else "—"

    out.append(
        f"  symbols={dist['symbols']} fresh={dist['fresh']} "
        f"stale={dist['stale']} unknown_age={dist['unknown']} "
        f"(stale after {settings.book_stale_after_s:g}s)")
    out.append(
        f"  age median={fmt(dist['age_median_s'])} "
        f"p90={fmt(dist['age_p90_s'])} max={fmt(dist['age_max_s'])}")
    out.append(
        f"  cadence median={fmt(dist['cadence_median_s'])} "
        f"p90={fmt(dist['cadence_p90_s'])} "
        f"max={fmt(dist['cadence_max_s'])} "
        "(interval between two latest books per symbol)")
    return out


def _symbol_history_summary(storage) -> list[str]:
    """Append-only instrument history coverage (S2.2)."""
    out = ["", "Symbol history (append-only instrument metadata):"]
    cov = storage.symbol_history_coverage()
    if not cov["rows"]:
        out.append("  (no symbol_history rows yet)")
        return out
    out.append(
        f"  rows={cov['rows']} symbols={cov['symbols']} "
        f"present={cov['present']} absent={cov['absent']}")
    out.append(
        f"  valid_from {_fmt_ts(cov['first_valid_from_ts'])} -> "
        f"{_fmt_ts(cov['last_valid_from_ts'])}; quality={cov['quality']}")
    out.append("  Point-in-time lookup uses valid_from<=as_of; legacy "
               "seeds are marked legacy_seed_unknown_start.")
    return out


def _continuity_summary(storage) -> list[str]:
    """S4.1 continuity layers + storage by table (read-only)."""
    from data.retention import continuity_report

    out = ["", "Continuity / retention layers (S4.1; raw recent + "
           "1m/5m aggregates indefinite + protected event windows):"]
    rep = continuity_report(storage.conn, days=7)
    for layer, info in rep["layers"].items():
        per_day = info.get("per_day") or []
        latest_cov = (f"{per_day[-1]['bucket_coverage']:.1%}"
                      if per_day else "—")
        out.append(
            f"  {layer:12s} rows={info['rows']} symbols={info['symbols']} "
            f"{_fmt_ts(info['first_ts'])} -> {_fmt_ts(info['last_ts'])} "
            f"gap_bars={info['gap_bars']} "
            f"latest_day_bucket_coverage={latest_cov}")
    out.append(
        f"  protected_event_windows={rep['protected_event_windows']} "
        f"db={rep['bytes']['db_bytes'] / 1024 / 1024:.2f} MiB "
        f"freelist={rep['bytes']['freelist_bytes'] / 1024 / 1024:.2f} MiB")
    table_bytes = rep["bytes"].get("table_bytes") or {}
    if table_bytes:
        out.append("  storage by table+indexes (dbstat, top 12):")
        for name, size in sorted(table_bytes.items(),
                                 key=lambda kv: -kv[1])[:12]:
            out.append(f"    {name:28s} {size / 1024 / 1024:.2f} MiB")
    if rep["worst_symbol_gaps"]:
        out.append("  worst per-symbol 1m-bar gaps:")
        for gap in rep["worst_symbol_gaps"][:10]:
            out.append(
                f"    {gap['symbol']}: missing={gap['missing_bars']} "
                f"of {gap['expected_bars']} bars "
                f"(coverage {gap['coverage']:.1%}, "
                f"gap_flag_bars={gap['gap_flag_bars']})")
    out.append("  Aggregates are analysis/ML features, not ticks; "
               "backtests replay raw recv rows only.")
    return out


def _per_cycle_analysis(storage, session, counts, settings) -> list[str]:
    """Measure why per-symbol rows per cycle are lower than 'instruments'."""
    conn = storage.conn
    batches = session.batches
    instruments = counts.get("lbank_symbols") or 0
    avg_rows = session.rows / batches if batches else 0.0
    latest_ts = session.end_ms
    latest_batch = conn.execute(
        "SELECT COUNT(*) FROM lbank_market WHERE ts=?", (latest_ts,)).fetchone()[0]
    ever = conn.execute(
        "SELECT COUNT(DISTINCT symbol) FROM lbank_market").fetchone()[0]
    short = conn.execute(
        "SELECT COUNT(*) FROM ("
        "  SELECT symbol, COUNT(*) AS c FROM lbank_market "
        "  WHERE ts BETWEEN ? AND ? GROUP BY symbol"
        ") WHERE c < ?", (session.start_ms, session.end_ms, batches)).fetchone()[0]

    missing: list[tuple[str, int | None, int]] = []
    symbol_cols = [r[1] for r in conn.execute(
        "PRAGMA table_info(lbank_symbols)")] if _exists(
            storage, "lbank_symbols") else []
    if instruments and "need_suspend" in symbol_cols:
        missing = [(r[0], r[1], r[2]) for r in conn.execute(
            "SELECT s.symbol, MAX(m.ts), COALESCE(s.need_suspend, 0) "
            "FROM lbank_symbols s "
            "LEFT JOIN lbank_market m ON m.symbol = s.symbol "
            "WHERE s.symbol NOT IN "
            "  (SELECT symbol FROM lbank_market WHERE ts=?) "
            "GROUP BY s.symbol ORDER BY s.symbol", (latest_ts,)).fetchall()]
    never = [m for m in missing if m[1] is None]
    dropped = [m for m in missing if m[1] is not None]
    suspended = sum(1 for m in missing if m[2])

    out = ["", "Why per-symbol rows are fewer than expected per cycle "
           "(measured from the DB):"]
    out.append(f"  marketData rows per cycle: {avg_rows:.1f} on average; "
               f"{latest_batch} in the latest batch; {instruments} instruments "
               f"listed; {ever} distinct symbols ever returned.")
    out.append(f"  Every symbol that LBank returns is written on EVERY cycle: "
               f"{short} symbol(s) have fewer rows than the session's "
               f"{batches} batches. The collector does not skip unchanged rows "
               "(marketData is a full bulk snapshot and is stored wholesale).")
    if instruments:
        out.append(f"  {len(missing)} listed instrument(s) are absent from the "
                   f"latest batch: {len(never)} never returned since collection "
                   f"began, {len(dropped)} appeared earlier but dropped out. "
                   f"needSuspend=1 on {suspended} of them.")
        if dropped:
            ex = ", ".join(
                f"{sym} (last {_fmt_ts(ts)}"
                + (", needSuspend=1" if ns else "") + ")"
                for sym, ts, ns in dropped[:5])
            out.append(f"  Dropped out: {ex}"
                       + (" ..." if len(dropped) > 5 else ""))
        out.append("  Interpretation: LBank's marketData returns only its "
                   "active set; suspended/delisted instruments are omitted "
                   "silently. needSuspend is now persisted, so a flagged "
                   "instrument is traceable as suspended; instruments that "
                   "vanish without the flag were delisted or removed from the "
                   "instrument list.")
    out.append(f"  Cycle interval measured: {session.avg_cycle_s:.1f}s "
               f"(configured MARKET_INTERVAL_S={settings.market_interval_s}). "
               + ("Cycles are running slower than configured."
                  if session.avg_cycle_s > settings.market_interval_s * 1.5
                  else "Matches the configured interval."))
    if session.duration_s > 0:
        expected = avg_rows * 86400 / session.avg_cycle_s if session.avg_cycle_s else 0
        out.append(f"  Rows/day at this cadence: ~{expected:,.0f} "
                   f"(rows/cycle x 86400/cycle_s). Whole-DB per-day averages "
                   "are lower because sessions are separated by downtime.")
    return out


def _missing_metric(storage) -> list[str]:
    """Recent per-cycle 'symbols missing vs previous cycle' events."""
    conn = storage.conn
    out = ["", "Symbols missing vs previous cycle (recorded every cycle):"]
    if not _exists(storage, "data_quality"):
        out.append("  (no data-quality rows yet)")
        return out
    rows = conn.execute(
        "SELECT ts, value, detail FROM data_quality "
        "WHERE metric='symbols_missing_vs_prev' AND value > 0 "
        "ORDER BY ts DESC LIMIT 10").fetchall()
    events, worst = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(value), 0) FROM data_quality "
        "WHERE metric='symbols_missing_vs_prev' AND value > 0").fetchone()
    if not events:
        out.append("  (no cycle has dropped a symbol vs its predecessor)")
        return out
    out.append(f"  cycles with a drop: {events}; max in one cycle: {worst}")
    for ts, value, detail in rows:
        out.append(f"  {_fmt_ts(ts)}: {value:g} missing — "
                   f"{detail or '(no detail)'}")
    if events > len(rows):
        out.append(f"  ... and {events - len(rows)} earlier event(s)")
    return out


def _cycle_stats(storage) -> tuple[int, int]:
    if not _exists(storage, "collector_health"):
        return 0, 0
    rows = storage.conn.execute(
        "SELECT status, COUNT(*) FROM collector_health "
        "WHERE source='lbank.cycle' GROUP BY status").fetchall()
    stats = {status: n for status, n in rows}
    total = sum(stats.values())
    return total, stats.get("ok", 0)


def _failed_cycles(storage) -> list[tuple[str, int, str]]:
    """Group cycle errors by detail (error type); show sample timestamps."""
    if not _exists(storage, "collector_health"):
        return []
    rows = storage.conn.execute(
        "SELECT detail, COUNT(*), MIN(ts), MAX(ts) FROM collector_health "
        "WHERE source='lbank.cycle' AND status='error' "
        "GROUP BY detail ORDER BY COUNT(*) DESC").fetchall()
    out = []
    for detail, n, lo, hi in rows:
        stamps = storage.conn.execute(
            "SELECT ts FROM collector_health WHERE source='lbank.cycle' "
            "AND status='error' AND detail=? ORDER BY ts LIMIT 5",
            (detail,)).fetchall()
        out.append((detail or "(empty detail)", n,
                    ",".join(str(t[0]) for t in stamps)))
    return out


def _gap_causes(storage, gaps, expected_s: float) -> dict[str, int]:
    """Classify gaps: 'error' = overlaps a recorded error heartbeat;
    'downtime' = > 10x expected (long outage, no error row recorded);
    'routine' = everything else."""
    if not _exists(storage, "collector_health"):
        err_ts = []
    else:
        err_ts = [r[0] for r in storage.conn.execute(
            "SELECT ts FROM collector_health WHERE status='error'").fetchall()]
    causes = {"routine": 0, "downtime": 0, "error": 0}
    for g in gaps:
        if any(g.from_ts_ms <= t <= g.to_ts_ms for t in err_ts):
            causes["error"] += 1
        elif g.gap_s > 10 * expected_s:
            causes["downtime"] += 1
        else:
            causes["routine"] += 1
    return causes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(get_settings().db_path))
    args = parser.parse_args()
    print(report(Path(args.db)))


if __name__ == "__main__":
    main()


def _external_summary(storage) -> list[str]:
    """External reference status: counts by source/quality. Stale rows are
    kept for audit but excluded from divergence/features (S2.1)."""
    out = ["", "External reference (NOT LBank data; fixture-tested only, "
           "not live-verified):"]
    conn = storage.conn
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ext_oi'"
    ).fetchone()
    if not exists:
        out.append("  (no external tables yet)")
        return out
    cols = [r[1] for r in conn.execute("PRAGMA table_info(ext_oi)")]
    if "quality" in cols:
        rows = conn.execute(
            "SELECT exchange, quality, COUNT(*), MAX(ts), MAX(recv_ts) "
            "FROM ext_oi GROUP BY exchange, quality "
            "ORDER BY exchange, quality").fetchall()
    else:  # pre-S2.1 schema read read-only: no quality metadata stored
        rows = [(ex, "legacy_unknown", n, mx, None) for ex, n, mx in
                conn.execute(
                    "SELECT exchange, COUNT(*), MAX(ts) FROM ext_oi "
                    "GROUP BY exchange ORDER BY exchange").fetchall()]
    if not rows:
        out.append("  (no external OI rows; layer disabled or degraded)")
    for exchange, quality, n, max_ts, max_recv in rows:
        out.append(f"  {exchange} OI quality={quality}: {n} rows, "
                   f"latest ts={_fmt_ts(max_ts)}, "
                   f"latest recv={_fmt_ts(max_recv)}")
    return out


def _shadow_summary(db_path: Path, settings) -> list[str]:
    """S3 shadow summary from signals.db next to bot.db (read-only).
    Edge unproven; probability uncalibrated; modeled fees unconfirmed."""
    from dashboard.queries import shadow_status
    signals_db = settings.signals_db_path or str(
        Path(db_path).with_name("signals.db"))
    s = shadow_status(signals_db)
    out = ["", "Shadow signals (S3, signal-only; edge unproven; "
           "probability uncalibrated; modeled fees unconfirmed):"]
    if not s["available"]:
        out.append("  (no signals.db yet)")
        return out
    out.append(f"  signals={s['signals']} open={len(s['open_positions'])} "
               f"closed={s['closed_positions']} "
               f"net_pnl_modeled=${s['net_pnl_usd']:.2f}")
    for hyp, stats in sorted(s["by_hypothesis"].items()):
        out.append(f"  {hyp}: signals={stats['signals']} "
                   f"net_pnl_modeled=${stats['net_pnl_usd']:.2f}")
    out.append(f"  risk verdicts: {s['risk_verdicts']}")
    out.append(f"  signal status: {s['signal_status']}")
    return out


def _backtest_summary(db_path: Path, settings) -> list[str]:
    """Latest S4 backtest from signals.db (read-only)."""
    from dashboard.queries import backtest_status
    signals_db = settings.signals_db_path or str(
        Path(db_path).with_name("signals.db"))
    bt = backtest_status(signals_db)
    out = ["", "Backtest (S4, offline replay; nothing executes; "
           "assumptions labeled):"]
    if not bt["available"]:
        out.append("  (no stored backtest run; see backtest.py --help)")
        return out
    m = bt["metrics"]
    out.append(f"  run={bt['run_id']} trades={m.get('trades')} "
               f"win_rate={m.get('win_rate')} "
               f"net_pnl_modeled=${m.get('net_pnl_usd', 0):.2f} "
               f"max_drawdown=${m.get('max_drawdown_usd', 0):.2f} "
               f"tiny_sample={m.get('tiny_sample')}")
    for warning in bt["quality_warnings"]:
        out.append(f"  WARNING: {warning}")
    return out


def _ml_summary(db_path: Path, settings) -> list[str]:
    """ML layer registry summary from signals.db (read-only).

    Shadow probability only; disabled by default; edge unproven
    until evaluated on later real data."""
    from dashboard.queries import ml_status
    signals_db = settings.signals_db_path or str(
        Path(db_path).with_name("signals.db"))
    ml = ml_status(signals_db)
    out = ["", "ML layer (stage 6, shadow probability only; "
           "ML_ENABLE=false by default):"]
    if not ml["available"] or ml["latest_model"] is None:
        out.append("  (no ML model trained yet; training refuses "
                   "until enough real labeled outcomes exist — "
                   "see ml.py build-dataset)")
        return out
    latest = ml["latest_model"]
    out.append(
        f"  model={latest['model_id']} kind={latest['kind']} "
        f"labeled={latest.get('labeled_samples')} "
        f"days={latest.get('days_span')} "
        f"test_auc={latest.get('test_auc')} "
        f"test_brier={latest.get('test_brier')} "
        f"shadow_predictions={ml['predictions']}")
    for warning in latest.get("warnings", []):
        out.append(f"  WARNING: {warning}")
    return out


def _paper_summary(db_path: Path, settings) -> list[str]:
    """Stage-7 paper account from signals.db (read-only).

    Simulated fills are modeled, not exchange-verified; live trading
    is blocked and no network order path exists."""
    from dashboard.queries import paper_status
    signals_db = settings.signals_db_path or str(
        Path(db_path).with_name("signals.db"))
    p = paper_status(signals_db, settings.paper_account_id)
    out = ["", "Paper trading (stage 7, simulated fills only; modeled, "
           "not exchange-verified; live blocked):"]
    if not p["available"] or p["account"] is None:
        out.append("  (no paper account yet; PAPER_ENABLE=false by "
                   "default — see paper.py status)")
        return out
    a = p["account"]
    out.append(
        f"  account={a['account_id']} equity_modeled="
        f"${a['equity_usd']:.2f} cash=${a['cash_usd']:.2f} "
        f"margin=${a['margin_usd']:.2f} realized_net="
        f"${a['realized_pnl_usd']:.2f} kill_switch="
        f"{bool(a['kill_switch'])}")
    out.append(
        f"  open={len(p['open_positions'])} "
        f"closed={p['closed_positions']} closed_net="
        f"${p['closed_net_pnl_usd']:.2f} orders={p['order_status']}")
    comp = p["latest_comparison"]
    if comp:
        out.append(
            f"  latest paper-vs-backtest: net_diff="
            f"{comp['net_pnl_diff_usd']} matched={comp['matched']} "
            f"missed={comp['missed_in_paper']} "
            f"extra={comp['extra_in_paper']}")
    return out


def _execution_summary(db_path: Path, settings) -> list[str]:
    """Stage-8 execution preparation (offline only; live impossible)."""
    from dashboard.queries import execution_status
    signals_db = settings.signals_db_path or str(
        Path(db_path).with_name("signals.db"))
    e = execution_status(signals_db, settings)
    gates = e["gates"]
    out = ["", "Execution preparation (stage 8, OFFLINE only; live "
           "impossible — private LBank futures API UNCONFIRMED):",
           f"  private_api_confirmed={e['private_api_confirmed']} "
           f"live_possible={e['live_possible']} "
           f"gates_open={sum(gates['gates'].values())}/"
           f"{len(gates['gates'])} blockers={gates['blockers']}",
           f"  adapters: mock/paper_bridge available; "
           f"lbank_private DISABLED skeleton (raises on any call)",
           f"  audit entries={e['audit'].get('entries', 0)} "
           f"by_adapter={e['audit'].get('by_adapter', {})}",
           "  next step: written LBank support confirmation "
           "(see README stage-8 runbook) — do not guess endpoints"]
    return out
