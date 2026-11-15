# LBANK_AI_BOT

Order-flow signal system for LBank USDT perpetual futures. **Signal-only by
default; live trading does not exist yet (Stage 6).**

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
cp .env.example .env   # optional; defaults are safe (external disabled)
```

## Exact commands

```bash
# Tests (offline, fixtures only — no network, no live API):
.venv/bin/python -m pytest tests/ -q

# One collection cycle (LIVE network — needs owner authorization):
.venv/bin/python main.py --once

# Continuous loop (LIVE network; interval from LOOP_INTERVAL_S, default 5s):
.venv/bin/python main.py --loop

# Data-quality + mapping report (offline, from the stored DB):
.venv/bin/python report.py
```

## Order-book resolution limit (read before using pump/dump signals)

At the mandated 1 req/s sequential pacing with `DEEP_BOOK_SYMBOLS=20`, each
deep-book symbol is refreshed roughly once per
`loop_interval x deep_book_symbols` ≈ **20+ seconds**. Consequences:

- Order-book imbalance / wall detection **lags fast moves**; a pump that
  completes in <20 s may never show a coherent book state.
- Price/volume/funding for ALL symbols refresh every loop cycle (~5 s) via one
  `marketData` request, so price-level detection is much faster than book-level.
- LBank's futures WebSocket is undocumented/token-gated (see
  `docs/STAGE0_1_REPORT.md`), so this is a REST-pacing constraint, not an
  implementation choice. Treat book-based confirmations as secondary to
  price/volume/tape-based ones.

## Data-quality features (Stage 1)

- Gap detection per symbol (> `GAP_MULTIPLIER` x `LOOP_INTERVAL_S`, default
  3x5s = 15s), stored in `data_quality` + reported per symbol.
- Duplicate protection: `UNIQUE(symbol, ts)` on market/orderbook/funding rows;
  rejected duplicates are counted and their rate reported.
- Uptime % from per-cycle heartbeats; snapshots per symbol; DB size and
  estimated growth/day in `report.py`.
- Optional order-book retention/compaction (`ORDERBOOK_RETENTION_S`, default 0
  = off; e.g. 86400 keeps only the last 24h of book snapshots).

See `docs/STAGE0_1_REPORT.md` for the Stage 0/1 verification report, measured
facts, and known limitations. See `AGENTS.md` for hard safety rules.
