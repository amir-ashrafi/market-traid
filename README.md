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
  Network/HTTP errors and duplicates do NOT count toward that pause.
  Legacy rows from the first live run (5823 NULL-best_bid rows caused by an
  invented fixture) are kept but flagged `is_valid=0` and excluded from all
  analysis (read them only via the raw table; default reads use the
  `lbank_orderbook_valid` VIEW).

## Collector stabilization (S2.0)

- **Shared resilience** (`data/resilience.py`), wired into the LBank client
  and both external adapters: sequential rate limiting (default 1 req/s),
  exponential backoff with jitter + `Retry-After` on 403/429/5xx and
  transport errors (`HTTP_MAX_RETRIES`, default 3), and a circuit breaker
  that pauses 5 min after 3 consecutive 403s, fails fast while open, then
  admits one half-open probe.
- **Timestamps**: new market/book rows store `request_ts`, `recv_ts` and
  `ts_quality='recv'`; `ts` is the receive time, so features cannot look
  ahead. Legacy rows are kept, marked `ts_quality='request_start'` with
  `recv_ts=NULL` (lag them conservatively in backtests);
  `lbank_market_recv` exposes recv-stamped rows only.
- **Error envelopes**: LBank `error_code`/`success` failures and empty
  instrument/market payloads raise instead of becoming empty "ok" cycles.
- **Incremental quality checks**: per-cycle gap bookkeeping is O(new rows)
  via in-memory last-seen state (seeded once per symbol); full-history gap
  analysis stays in `report.py`. Cycle writes commit in one transaction.
- **SQLite**: WAL + `synchronous=NORMAL` + `busy_timeout`, indexes on
  `(symbol, ts)`, `ts`, and a partial valid-book index.
- **.env**: inline comments are stripped (quoted values keep `#`), and
  invalid values/ranges fail loudly at startup instead of silently
  falling back.

## External OI service (S2.1)

LBank has no public OI endpoint, so OI/funding reference data comes from
the optional external layer (Bybit primary, Binance secondary). It is
**disabled by default** (`EXTERNAL_ENABLE=false`), **fixture-tested only
and NOT live-verified** (both venues were geo-blocked from the build
machine), and every row is stored in `ext_*` tables labeled
"external reference — NOT LBank data". Enable it with
`EXTERNAL_ENABLE=true` in `.env`; any failure degrades to core mode.

- **Independent service task** in `--loop`: mapping refresh
  (`EXTERNAL_MAPPING_REFRESH_S`, default 1h) + OI/funding polling
  (`EXTERNAL_POLL_INTERVAL_S`, default 60s) run as their own asyncio
  task and never block the market/book loops. Sources poll in parallel
  with per-source failure isolation. `--once` builds the mapping itself
  before polling.
- **Bulk endpoints**: Bybit tickers and Binance premiumIndex are ONE
  request for the whole universe. Binance current OI has no documented
  bulk endpoint, so it stays one request per symbol, capped to the
  highest-turnover mapped symbols (`EXTERNAL_MAX_SYMBOLS`, default 100,
  0 = no cap) and paced by the resilience limiter.
- **Like-for-like prices**: quotes carry an explicit `price_type`
  (Bybit `last`, Binance `mark`); mapping/divergence compare against the
  matching LBank field, normalized as
  `ext_price / mult_ext * mult_lbank`.
- **Staleness**: rows older than `EXTERNAL_STALENESS_S` (default 90s) are
  stored flagged `quality='stale'` for audit, excluded from divergence,
  and never upgrade the mode to `core+external_OI`. Divergence windows
  also break on observation gaps larger than the staleness window.
- **Mapping**: power-of-ten prefixes of any size (`1000000MOG` -> `MOG`),
  exact-symbol match wins among multiplier candidates, coverage/unmapped
  reflect the latest mapping run per exchange. Category lists can be
  corrected via `CATEGORY_OVERRIDES="GAS=crypto,..."`.
- `report.py` opens the DB **read-only** (no schema, no migrations) and
  summarizes external rows by source/quality.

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
