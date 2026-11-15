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

# Continuous loop (LIVE network; decoupled loops — see below):
.venv/bin/python main.py --loop

# Data-quality + mapping report (offline, from the stored DB):
.venv/bin/python report.py            # or: report.py --db data/bot.db
```

## Decoupled collection loops (post-live-run redesign)

The 2.4h live run showed a single sequential cycle starved the marketData
cadence (~33s effective). The collector now runs two independent loops:

- **marketData loop**: one bulk request every `MARKET_INTERVAL_S` (5s) for all
  symbols — price/volume/funding refresh stays fast.
- **order-book loop**: round-robin over the top-`DEEP_BOOK_SYMBOLS` symbols by
  24h turnover, paced by the same global 1 req/s limiter, so total request
  rate never exceeds the mandated cap. Per-symbol book cadence ≈
  `deep_book_symbols / (rate − market bulk share)` ≈ **25s** at defaults
  (20 symbols, 1 req/s, 5s market interval).

## Order-book resolution limit (read before using pump/dump signals)

At the mandated 1 req/s sequential pacing with `DEEP_BOOK_SYMBOLS=20`, each
deep-book symbol is refreshed roughly once per **~25 seconds** (see decoupled
loops above). Consequences:

- Order-book imbalance / wall detection **lags fast moves**; a pump that
  completes in <20 s may never show a coherent book state.
- Price/volume/funding for ALL symbols refresh every loop cycle (~5 s) via one
  `marketData` request, so price-level detection is much faster than book-level.
- LBank's futures WebSocket is undocumented/token-gated (see
  `docs/STAGE0_1_REPORT.md`), so this is a REST-pacing constraint, not an
  implementation choice. Treat book-based confirmations as secondary to
  price/volume/tape-based ones.

## Data-quality features (Stage 1)

- Gap detection per symbol with **per-table expected intervals** — market:
  `GAP_MULTIPLIER x MARKET_INTERVAL_S` (default 3x5s = 15s); orderbook:
  `GAP_MULTIPLIER x (deep_book_symbols / request rate)` (default 3x~20s =
  ~60s) — stored in `data_quality` and summarized in `report.py` (total,
  worst 10 symbols by total gap time, longest, cause split routine /
  downtime / error-overlap).
- Duplicate protection: `UNIQUE(symbol, ts)` on market/orderbook/funding rows;
  rejected duplicates are counted and their rate reported.
- Uptime % from per-cycle heartbeats; failed cycles listed with timestamps
  and error types; snapshots per symbol with category tags (crypto / stock /
  commodity); measured rows/day and MiB/day per table (span >= 1h); disk
  estimate for the current cadence.
- Optional retention, both default OFF: `ORDERBOOK_RETENTION_S` raw-deletes
  old book snapshots; `RETENTION_FULL_DAYS` downsamples market/orderbook/
  funding older than N days to the last row per (symbol, minute).

See `docs/STAGE0_1_REPORT.md` for the Stage 0/1 verification report, measured
facts, and known limitations. See `AGENTS.md` for hard safety rules.
