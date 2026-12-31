"""Stage 3 tiers/clustering tests (synthetic, offline)."""
import json
import random
import sqlite3

from strategy.audit import block_bootstrap_ci
from strategy.tiers import (TierConfig, assign_tier, cluster_signals,
                            compute_tiers, liquidity_score,
                            load_cluster_map, load_tiers, store_clusters,
                            store_tiers)

MIN = 60_000
START = 1_700_000_000_000
END = START + 60 * MIN


def _agg_db(path):
    conn = sqlite3.connect(str(path))
    conn.executescript("""
    CREATE TABLE market_bars_1m (symbol TEXT, bar_start_ts INTEGER,
      bar_end_ts INTEGER, last_open REAL, last_high REAL,
      last_low REAL, last_close REAL, mark_open REAL, mark_high REAL,
      mark_low REAL, mark_close REAL, volume_delta REAL,
      turnover_delta REAL, volume_24h_last REAL,
      turnover_24h_last REAL, funding_last REAL, funding_mean REAL,
      sample_count INTEGER, expected_sample_count INTEGER,
      gap_flag INTEGER, max_gap_ms INTEGER, reset_count INTEGER,
      first_recv_ts INTEGER, last_recv_ts INTEGER, built_ts INTEGER);
    CREATE TABLE book_agg_1m (symbol TEXT, bar_start_ts INTEGER,
      bar_end_ts INTEGER, spread_mean REAL, spread_min REAL,
      spread_max REAL, spread_last REAL, spread_bps_mean REAL,
      spread_bps_last REAL, bid_depth_mean REAL, bid_depth_last REAL,
      ask_depth_mean REAL, ask_depth_last REAL,
      total_depth_mean REAL, total_depth_last REAL,
      imbalance_mean REAL, imbalance_min REAL, imbalance_max REAL,
      imbalance_last REAL, sample_count INTEGER, stale_count INTEGER,
      stale_fraction REAL, gap_flag INTEGER, max_gap_ms INTEGER,
      first_recv_ts INTEGER, last_recv_ts INTEGER, built_ts INTEGER);
    """)
    # symbol: price, spread_bps, depth_qty, turnover, gap, stale
    specs = {
        "LIQUSDT": (100.0, 2.0, 2000.0, 5_000_000.0, 0, 0.0),
        "MIDUSDT": (10.0, 10.0, 2000.0, 500_000.0, 0, 0.1),
        "THINUSDT": (1.0, 80.0, 100.0, 5_000.0, 0, 0.9),
        "GAPUSDT": (100.0, 2.0, 2000.0, 5_000_000.0, 1, 0.0),
        "NOBOOKUSDT": (100.0, None, None, 5_000_000.0, 0, None),
    }
    for sym, (price, spread, depth, turn, gap, stale) in specs.items():
        for i in range(60):
            ts = START + i * MIN
            conn.execute(
                "INSERT INTO market_bars_1m VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (sym, ts, ts + MIN, price, price, price, price,
                 price, price, price, price, 1, 1, 1000, turn,
                 0, 0, 6, 6, gap, 0, 0, ts, ts, ts))
            if spread is not None:
                conn.execute(
                    "INSERT INTO book_agg_1m VALUES "
                    "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (sym, ts, ts + MIN, 0.01, 0.01, 0.01, 0.01,
                     spread, spread, depth / 2, depth / 2,
                     depth / 2, depth / 2, depth, depth,
                     0, 0, 0, 0, 2, 0, stale, 0, 0, ts, ts, ts))
    conn.commit()
    conn.close()


def test_tier_ordering_spread_depth_and_gap_penalty(tmp_path):
    db = tmp_path / "bot.db"
    _agg_db(db)
    rows = {r["symbol"]: r for r in compute_tiers(db, START, END)}
    assert rows["LIQUSDT"]["tier"] == 1
    assert rows["MIDUSDT"]["tier"] == 2
    assert rows["THINUSDT"]["tier"] == 3
    # Same liquidity as LIQ but every bar gapped: demoted out of
    # tier 1 and tier 2 by gap_rate.
    assert rows["GAPUSDT"]["tier"] == 3
    assert any("gap_rate" in x
               for x in rows["GAPUSDT"]["tier_reasons"])
    assert rows["NOBOOKUSDT"]["tier"] == 3
    assert rows["NOBOOKUSDT"]["tier_reasons"] == ["no_book_data"]
    assert (rows["LIQUSDT"]["liquidity_score"]
            > rows["MIDUSDT"]["liquidity_score"]
            > rows["THINUSDT"]["liquidity_score"])
    assert rows["LIQUSDT"]["source"] == "aggregates_1m"
    assert rows["LIQUSDT"]["median_depth_usd"] == 200_000.0


def test_assign_tier_thresholds_documented():
    cfg = TierConfig()
    good = {"median_spread_bps": 5.0, "median_depth_usd": 50_000.0,
            "median_turnover_24h": 1_000_000.0, "gap_rate": 0.05,
            "stale_fraction": 0.2}
    assert assign_tier(good, cfg) == (1, [])
    assert assign_tier({**good, "median_spread_bps": 5.1}, cfg)[0] == 2
    assert assign_tier({**good, "median_depth_usd": None}, cfg) == \
        (3, ["no_book_data"])
    assert liquidity_score({**good, "gap_rate": 1.0}) < \
        liquidity_score(good)


def test_raw_fallback_tiers(tmp_path):
    db = tmp_path / "bot.db"
    conn = sqlite3.connect(str(db))
    conn.executescript("""
    CREATE TABLE lbank_market (ts INTEGER, recv_ts INTEGER,
      symbol TEXT, last_price REAL, volume_24h REAL,
      turnover_24h REAL);
    CREATE TABLE lbank_orderbook (ts INTEGER, recv_ts INTEGER,
      symbol TEXT, best_bid REAL, best_ask REAL, mid REAL,
      payload TEXT, is_valid INTEGER);
    """)
    payload = json.dumps({
        "bids": [[99.99, 1000.0], [90.0, 1000.0]],
        "asks": [[100.01, 1000.0], [110.0, 1000.0]]})
    for i in range(30):
        ts = START + i * 10_000
        conn.execute("INSERT INTO lbank_market VALUES (?,?,?,?,?,?)",
                     (ts, ts, "RAWUSDT", 100.0, 1e5, 5e6))
        conn.execute(
            "INSERT INTO lbank_orderbook VALUES (?,?,?,?,?,?,?,1)",
            (ts, ts, "RAWUSDT", 99.99, 100.01, 100.0, payload))
    conn.commit()
    conn.close()
    rows = compute_tiers(db, START, END)
    assert len(rows) == 1
    row = rows[0]
    assert row["source"] == "raw_snapshots"
    assert row["tier"] == 1
    # Near-mid band excludes the far 90/110 levels.
    assert abs(row["median_depth_usd"] - 200_000.0) < 1.0
    assert row["gap_rate"] == 0.0


def test_store_and_load_tiers(tmp_path):
    db = tmp_path / "bot.db"
    _agg_db(db)
    rows = compute_tiers(db, START, END)
    out = tmp_path / "tiers.db"
    summary = store_tiers(rows, out, computed_at=START)
    assert summary["tier_counts"] == {1: 1, 2: 1, 3: 3}
    tiers = load_tiers(out)
    assert tiers["LIQUSDT"] == 1 and tiers["THINUSDT"] == 3
    # Idempotent re-store of same window.
    store_tiers(rows, out, computed_at=START + 1)
    assert load_tiers(out) == tiers


def _sig(i, symbol, direction, ts):
    return {"signal_id": f"s{i}", "symbol": symbol,
            "direction": direction, "decision_ts": ts}


def test_clustering_merges_overlapping_splits_separated():
    signals = [
        _sig(1, "BTCUSDT", "long", START),
        _sig(2, "BTCUSDT", "long", START + 10 * MIN),
        _sig(3, "BTCUSDT", "long", START + 24 * MIN),  # chain merge
        _sig(4, "BTCUSDT", "long", START + 60 * MIN),  # separated
        _sig(5, "BTCUSDT", "short", START + 5 * MIN),  # direction
        _sig(6, "ETHUSDT", "long", START + 5 * MIN),   # symbol
    ]
    mapping, clusters = cluster_signals(signals, window_min=15)
    by_id = {m["signal_id"]: m for m in mapping}
    assert by_id["s1"]["cluster_id"] == by_id["s3"]["cluster_id"]
    assert by_id["s4"]["cluster_id"] != by_id["s1"]["cluster_id"]
    assert by_id["s5"]["cluster_id"] != by_id["s1"]["cluster_id"]
    assert by_id["s6"]["cluster_id"] != by_id["s1"]["cluster_id"]
    assert by_id["s1"]["is_representative"] == 1
    assert by_id["s2"]["is_representative"] == 0
    big = [c for c in clusters if c["size"] == 3][0]
    assert big["span_ms"] == 24 * MIN
    assert big["representative_signal_id"] == "s1"
    assert len(clusters) == 4


def test_clustering_deterministic_ids_and_store(tmp_path):
    signals = [_sig(2, "BTCUSDT", "long", START + MIN),
               _sig(1, "BTCUSDT", "long", START)]
    m1, c1 = cluster_signals(signals, 15)
    m2, c2 = cluster_signals(list(reversed(signals)), 15)
    assert m1 == m2 and c1 == c2
    assert c1[0]["cluster_id"] == f"BTCUSDT|long|{START}"
    out = tmp_path / "tiers.db"
    summary = store_clusters(m1, c1, out, computed_at=START)
    assert summary["n_clusters"] == 1
    assert summary["max_cluster_size"] == 2
    assert load_cluster_map(out) == {"s1": c1[0]["cluster_id"],
                                     "s2": c1[0]["cluster_id"]}
    # Re-store replaces, never duplicates.
    store_clusters(m1, c1, out, computed_at=START + 1)
    assert len(load_cluster_map(out)) == 2


def test_audit_cluster_bootstrap_path():
    rows = []
    cluster_map = {}
    for i in range(20):
        rows.append({"signal_id": f"s{i}", "status": "labeled",
                     "decision_ts": START + i * MIN,
                     "net_return_bps": float(i - 10)})
        cluster_map[f"s{i}"] = f"c{i // 5}"  # 4 event clusters
    by_cluster = block_bootstrap_ci(rows, 99, random.Random(1),
                                    cluster_map=cluster_map)
    assert by_cluster["block_mode"] == "signal_cluster"
    assert by_cluster["n_blocks"] == 4
    assert by_cluster["ci_low_bps"] <= by_cluster["ci_high_bps"]
    # Default path unchanged: day blocks / fallback.
    by_day = block_bootstrap_ci(rows, 99, random.Random(1))
    assert by_day["block_mode"] != "signal_cluster"
    # Unmapped signals become singleton blocks.
    partial = block_bootstrap_ci(rows, 99, random.Random(1),
                                 cluster_map={"s0": "only"})
    assert partial["n_blocks"] == 20
