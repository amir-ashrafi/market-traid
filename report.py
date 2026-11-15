"""Data-quality + mapping-coverage report from the stored DB (no network).

Run: .venv/bin/python report.py [--db data/bot.db]

Includes (per owner request, Stage 1): uptime %, gaps per symbol,
duplicate rate, snapshots per symbol, DB size and estimated growth/day.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from config.settings import Settings, get_settings


def report(db_path: Path, settings: Settings | None = None) -> str:
    from data.quality import detect_gaps, duplicates_in_table
    from data.storage import Storage

    s = settings or get_settings()
    storage = Storage(db_path)
    try:
        lines = ["=" * 60, "DATA-QUALITY + MAPPING REPORT (offline, from DB)",
                 "=" * 60, "", "Table row counts:"]
        counts = storage.row_counts()
        for table, n in counts.items():
            lines.append(f"  {table:20s} {n}")

        # --- DB size & growth ---
        size = db_path.stat().st_size if db_path.exists() else 0
        lines += ["", f"DB size: {size / 1024:.1f} KiB ({size} bytes)"]
        span = storage.time_span_ms()
        if span and span[1] > span[0]:
            days = (span[1] - span[0]) / 1000 / 86400
            growth = size / days if days > 0 else size
            lines.append(f"Data span: {days:.2f} days")
            lines.append(f"Estimated growth: {growth / 1024 / 1024:.2f} MiB/day "
                         "(based on actual span so far)")

        # --- uptime % ---
        lines += ["", "Uptime (collector cycles, from collector_health):"]
        total, ok = _cycle_stats(storage)
        if total:
            lines.append(f"  cycles: {total}  ok: {ok}  uptime: {ok / total:.1%}")
        else:
            lines.append("  (no cycle heartbeats yet)")

        # --- gaps per symbol ---
        lines += ["", "Gaps (per symbol, > gap_multiplier x loop_interval_s = "
                  f"{s.gap_multiplier}x {s.loop_interval_s:.0f}s = "
                  f"{s.gap_multiplier * s.loop_interval_s:.0f}s):"]
        any_gaps = False
        for table in ("lbank_market", "lbank_orderbook"):
            gaps = detect_gaps(storage.conn, table,
                               s.loop_interval_s, s.gap_multiplier)
            if gaps:
                any_gaps = True
            lines.append(f"  [{table}]")
            if not gaps:
                lines.append("    (no gaps)")
            for g in gaps[:50]:
                lines.append(f"    {g.symbol}: {g.gap_s:.0f}s "
                             f"(ts {g.from_ts_ms} -> {g.to_ts_ms})")
            if len(gaps) > 50:
                lines.append(f"    ... and {len(gaps) - 50} more")
        if not any_gaps:
            pass

        # --- duplicates ---
        lines += ["", "Duplicates (defensive check; inserts are UNIQUE-guarded):"]
        for table in ("lbank_market", "lbank_orderbook"):
            dup = duplicates_in_table(storage.conn, table)
            total_rows = counts.get(table, 0)
            rate = dup / total_rows if total_rows else 0.0
            lines.append(f"  {table}: {dup} duplicates, rate {rate:.2%}")

        # --- snapshots per symbol ---
        for table in ("lbank_market", "lbank_orderbook"):
            lines += ["", f"Snapshots per symbol [{table}]:"]
            rows = storage.snapshots_per_symbol(table)
            if not rows:
                lines.append("  (no data yet)")
            for symbol, n in rows[:50]:
                lines.append(f"  {symbol:24s} {n}")
            if len(rows) > 50:
                lines.append(f"  ... and {len(rows) - 50} more")

        lines += ["", "Data quality metrics (recorded per cycle):"]
        quality = storage.data_quality_summary()
        if not quality:
            lines.append("  (no data-quality rows yet)")
        for component, metric, count, avg, lo, hi in quality:
            lines.append(
                f"  {component}.{metric}: n={count} avg={avg:.3g} "
                f"min={lo:.3g} max={hi:.3g}")

        lines += ["", "Mapping coverage (per exchange):"]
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

        lines += ["", "NOTE: ext_* tables are 'external reference — NOT LBank data'.",
                  "NOTE: order-book resolution is ~loop-interval x deep_book_symbols "
                  f"(~{s.loop_interval_s * s.deep_book_symbols:.0f}s/symbol at 1 req/s) "
                  "— see README."]
        return "\n".join(lines)
    finally:
        storage.close()


def _cycle_stats(storage) -> tuple[int, int]:
    rows = storage.conn.execute(
        "SELECT status, COUNT(*) FROM collector_health "
        "WHERE source='lbank.cycle' GROUP BY status").fetchall()
    stats = {status: n for status, n in rows}
    total = sum(stats.values())
    return total, stats.get("ok", 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(get_settings().db_path))
    args = parser.parse_args()
    print(report(Path(args.db)))


if __name__ == "__main__":
    main()
