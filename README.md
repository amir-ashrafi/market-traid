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

# Read-only dashboard (data health only; no trading controls, no live calls):
.venv/bin/pip install streamlit       # if missing
.venv/bin/streamlit run dashboard/app.py
```

## Decoupled collection loops (post-live-run redesign)

The 2.4h live run showed a single sequential cycle starved the marketData
cadence (~33s effective). The collector now runs two independent loops:

- **marketData loop**: one bulk request every `MARKET_INTERVAL_S` (10s) for all
  symbols — price/volume/funding refresh stays fast.
- **order-book loop**: round-robin over the top-`DEEP_BOOK_SYMBOLS` symbols by
  24h turnover, paced by the same global 1 req/s limiter, so total request
  rate never exceeds the mandated cap. Per-symbol book cadence ≈
  `deep_book_symbols / (rate − market bulk share)` ≈ **22s** at defaults
  (20 symbols, 1 req/s, 10s market interval).
- **Order-book validity**: empty or crossed books are NEVER stored; empty
  books are counted (`empty_payload`) and after 5 consecutive the book loop
  pauses (`BOOK_PAUSE_S`, 5 min) and the pause is flagged in `report.py`.
  Legacy rows from the first live run (5823 NULL-best_bid rows caused by an
  invented fixture) are kept but flagged `is_valid=0` and excluded from all
  analysis.

## Order-book resolution limit (read before using pump/dump signals)

At the mandated 1 req/s sequential pacing with `DEEP_BOOK_SYMBOLS=20`, each
deep-book symbol is refreshed roughly once per **~22 seconds** (see decoupled
loops above). Consequences:

- Order-book imbalance / wall detection **lags fast moves**; a pump that
  completes in <22 s may never show a coherent book state.
- Price/volume/funding for ALL symbols refresh every market cycle (~10 s) via
  one `marketData` request, so price-level detection is much faster than
  book-level.
- LBank's futures WebSocket is undocumented/token-gated (see
  `docs/STAGE0_1_REPORT.md`), so this is a REST-pacing constraint, not an
  implementation choice. Treat book-based confirmations as secondary to
  price/volume/tape-based ones.

## Data-quality features (Stage 1)

- Gap detection per symbol with **per-table expected intervals** — market:
  `GAP_MULTIPLIER x MARKET_INTERVAL_S` (default 3x10s = 30s); orderbook:
  `GAP_MULTIPLIER x deep_book_symbols / (request rate - 1/MARKET_INTERVAL_S)`
  (default 3x~22s = ~67s) — stored in `data_quality` and summarized in
  `report.py` (total, worst 10 symbols by total gap time, longest, cause
  split routine / downtime / error-overlap). Orderbook gaps use valid rows
  only.
- `lbank_funding` is **change-only**: a row is stored only when `fundingRate`
  or the funding time changes, plus one heartbeat row per symbol per hour
  (schema unchanged). This cuts the funding table from ~845 rows/cycle to a
  tiny fraction.
- `needSuspend` from `/instrument` is persisted, and every market cycle records
  `symbols_missing_vs_prev` (count + symbols) in `data_quality`, so a symbol
  vanishing between cycles is traceable in `report.py`.
- Duplicate protection: `UNIQUE(symbol, ts)` on market/orderbook/funding rows;
  rejected duplicates are counted and their rate reported.
- Uptime % from per-cycle heartbeats; failed cycles listed with timestamps
  and error types; snapshots per symbol with category tags (crypto / stock /
  commodity); measured rows/day and MiB/day per table (span >= 1h); disk
  estimate uses the measured latest-session rates and prints a monthly
  (30-day) projection per table plus a total.
- Optional retention, both default OFF: `ORDERBOOK_RETENTION_S` raw-deletes
  old book snapshots; `RETENTION_FULL_DAYS` downsamples market/orderbook/
  funding older than N days to the last row per (symbol, minute).

See `docs/STAGE0_1_REPORT.md` for the Stage 0/1 verification report, measured
facts, and known limitations. See `AGENTS.md` for hard safety rules.

## Dashboard (read-only, data health only)

`dashboard/app.py` is a minimal Streamlit UI that opens `data/bot.db` with
SQLite URI `mode=ro` + `PRAGMA query_only=ON`, so it never writes, locks, or
interferes with the running collector. No trading controls, no state-changing
buttons, no API calls, no keys. Auto-refreshes every 30s; queries are cached
and bounded (time windows / row limits) to stay light on a large DB.

Pages: collector health (uptime, last cycle, failed cycles by error type,
cycles/hour); data quality (rows/table, DB size, growth/day, worst-10 gap
summary, duplicate rate, invalid order-book rows); symbols (search/filter,
category, last price, 24h volume, funding rate + 4h/8h interval from
`positionFeeTime`); symbol detail (price chart + latest valid order-book
snapshot with depth chart and imbalance); external reference status. All
order-book views use `is_valid=1` rows only, and external OI is labeled
"external reference — NOT LBank data" and shown as disabled/not live-verified.
