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

# S4 backtest (offline replay of stored data; nothing executes):
.venv/bin/python backtest.py --db data/bot.db \
    --start 2026-12-01 --end 2026-12-20 \
    --out-json data/backtest.json \
    --equity-csv data/equity.csv --trades-csv data/trades.csv
.venv/bin/python backtest.py --help  # filters, assumptions, sensitivity

# Read-only dashboard (data health only; no trading controls, no live calls):
.venv/bin/pip install streamlit       # if missing
.venv/bin/streamlit run dashboard/app.py
```

## Decoupled collection loops (post-live-run redesign)

The 2.4h live run showed a single sequential cycle starved the marketData
cadence (~33s effective). The collector now runs two independent loops:

- **marketData loop**: one bulk request every `MARKET_INTERVAL_S` (10s) for all
  symbols — price/volume/funding refresh stays fast.
- **order-book loop (S2.2 two-tier scheduler)**: hot detector candidates
  (`HOT_BOOK_SYMBOLS`, default 3; ranked by turnover plus volume/price
  change) share `HOT_BOOK_BUDGET_SHARE` (default 50%) of the book budget
  (`BOOK_REQUEST_BUDGET_RPS`, default 0.9 req/s), while baseline symbols
  (`DEEP_BOOK_SYMBOLS`, default 20 by turnover) share the rest. At defaults
  hot cadence is ≈ **6.7s/symbol** and baseline ≈ **44.4s/symbol**, inside
  the same global 1 req/s limiter (market bulk call keeps ~0.1 req/s).
  Scheduling is deterministic weighted-fair (stride scheduling): long-run
  shares match the configured budget and no scheduled symbol starves.
- **symbol loop (S2.2)**: the instrument list refreshes every
  `SYMBOL_REFRESH_INTERVAL_S` (default 1h) through the resilience layer.
  Failures keep the previous universe and never stall market/book loops.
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

## Symbol history + book analytics (S2.2)

- **Append-only `symbol_history`**: every instrument metadata change
  (tick sizes, limits, leverage, `needSuspend`, category, contract
  multiplier, status when known), first appearance, disappearance, and
  reappearance appends one immutable row; unchanged refreshes append
  nothing. `lbank_symbols` remains the latest-known snapshot with
  `is_present` marking disappearances. Existing DBs are seeded from
  `lbank_symbols` with `quality='legacy_seed_unknown_start'` (metadata is
  real, its true start is unknown; nothing is deleted).
- **Point-in-time lookup**: `Storage.symbol_history_as_of(symbol, ts)` /
  `symbols_as_of(ts)` return the latest version with `valid_from<=ts`, so
  future backtests cannot look ahead or suffer survivorship bias from
  delisted symbols vanishing.
- **Book age/staleness**: scheduler status, dashboard, and `report.py`
  expose per-symbol tier, target cadence, last receive time, age, and an
  explicit stale flag (`BOOK_STALE_AFTER_S`, default 90s). Symbols with no
  recv-stamped valid book are stale with unknown age, never fresh.
- **Analytics helpers** (`data/book_analytics.py`): spread, spread bps,
  bid/ask/total depth, and imbalance computed only from valid
  recv-stamped books. This is data-layer readiness, not a signal engine.


## Shadow signal engine (S3)

The collector feeds recv-stamped market/book data (and fresh external OI
when enabled) into a **shadow, signal-only** engine (`strategy/`). It
logs to a separate `data/signals.db` (override with `SIGNALS_DB_PATH`;
disable with `SHADOW_ENABLE=false`). **Nothing executes** — there is no
order placement, and the `orders`/`fills` tables exist empty for the
later paper stage.

- **Dual hypotheses**: every pump/dump detector event logs BOTH a
  momentum and a fade signal. The edge is **unproven**; neither side is
  privileged, and vetoed/cost-rejected/losing signals are all kept.
- **No look-ahead**: decisions use only data with `recv_ts <=
  decision_ts`; legacy request-start rows are ignored. Entry is priced
  from the first snapshot AFTER the signal (long at ask / short at bid
  with a fresh book, else a pessimistic spread), never the trigger.
- **Features**: robust median/MAD z-scores (per-symbol, category
  fallback), turnover-delta proxy (there is no trade tape, so no
  CVD/aggressor claims), book spread/depth/imbalance/age with explicit
  staleness, largest-level wall proxy, funding, and fresh external OI
  interpreted only jointly with price/flow (never OI alone; external
  OI remains **not live-verified**).
- **Score, not probability**: `rule_score` is an uncalibrated 0..100
  ranking; `probability` stays NULL until calibration in S4+.
- **Cost gate + risk veto**: modeled taker fees (defaults maker
  0.02% / taker 0.06% are **unconfirmed for the account tier**),
  slippage, spread and funding must be covered by the target move.
  The risk manager can APPROVE/REDUCE/VETO with reason codes; sizing
  is risk%-of-equity over stop distance, leverage hard-capped at 3x,
  max 3 concurrent shadow positions, category concentration limits,
  daily loss / profit-target stops, duplicate prevention, and a
  `SHADOW_KILL_SWITCH` flag.
- **Outcomes**: shadow positions close on SL/TP/timeout (SL assumed
  first when one observation touches both), with PnL net of modeled
  fees/slippage/funding in a component ledger.
- **Replay**: `strategy.replay.replay_events` / `load_events` run
  stored recv-stamped rows through the identical engine path
  deterministically (the S4 backtest foundation).
- Dashboard page 6 and `report.py` show shadow signals, open shadow
  positions, per-hypothesis stats and risk vetoes, read-only.

## Backtest + calibration (S4)

`backtest.py` replays stored recv-stamped rows through the identical
S3 engine path, streaming from SQLite (read-only, no live requests,
nothing executes). **Until real data is collected this is
synthetic-validation only** — the machinery is tested on synthetic
fixtures, and any numbers from a tiny/short dataset are flagged, not
presented as evidence of edge.

- **No look-ahead**: decisions use `recv_ts` only. Legacy
  request-start rows are excluded by default; `--include-legacy-lag-ms`
  admits them only lagged conservatively, recorded as an assumption.
  Categories/metadata come from append-only `symbol_history` as-of
  each event, so delisted symbols still trade while present
  (survivorship-safe).
- **Honest metrics**, net of modeled fees/slippage/funding, all
  signals kept (vetoed/cost-rejected/losing included): net PnL,
  return, win rate, profit factor, max drawdown, daily-return Sharpe
  (sqrt(365), with sample-size caveat), fee/slippage/funding impact,
  expectancy and R-multiple distribution, per-hypothesis
  (momentum vs fade) / symbol / category / signal-type stats,
  veto/cost-reject counts, exposure/time-in-market, and an exportable
  equity curve (`--equity-csv`, `--trades-csv`, `--out-json`).
  Open positions at range end are mark-to-market separately, never
  counted as wins/losses.
- **Assumptions are labeled**: `--fee-mult`, `--slippage-mult`,
  `--funding-mult` scale modeled costs (fee tier still unconfirmed);
  `--sensitivity fee=0.5,1,2` reruns one-at-a-time variations.
  Selecting parameters on the test split is overfitting and the
  report says so.
- **Walk-forward**: train/validation/test splits by time with an
  embargo (`BACKTEST_EMBARGO_S`, default 1h = shadow timeout) so
  labels cannot leak; `--walk-forward-folds N` adds expanding-window
  folds. Sample sizes and tiny-sample flags
  (`BACKTEST_MIN_TRADES`, default 30) accompany every split.
- **Calibration**: Platt scaling and isotonic regression map
  `rule_score` to P(net win), fit on the train split only and
  evaluated on validation/test (Brier score vs raw score, reliability
  bins). Calibrated probabilities are stored in their own
  `calibrated_probabilities` table when `--signals-db` is given;
  raw `rule_score` is never overwritten.
- **Data-quality gate**: coverage, per-symbol gaps, stale/missing
  book fraction at market snapshots, legacy share, external-OI
  quality, and symbol-history/survivorship summary are reported with
  warnings before any metric is trusted.
- Dashboard shadow page and `report.py` show the latest stored
  backtest run read-only.

## Order-book resolution limit (read before using pump/dump signals)

At the mandated 1 req/s sequential pacing, S2.2 defaults refresh hot
symbols roughly every **~6.7 seconds** and baseline symbols every
**~44.4 seconds** (see decoupled loops above). Consequences:

- Order-book imbalance / wall detection **lags fast moves**; a pump that
  completes inside one cadence may never show a coherent book state.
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
  baseline-tier cadence (default ~44.4s; incremental checks use each
  symbol's actual tier cadence) — stored in `data_quality` and summarized in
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
summary, duplicate rate, invalid order-book rows, book age/cadence
distribution, symbol-history coverage); symbols (search/filter,
category, last price, 24h volume, funding rate + 4h/8h interval from
`positionFeeTime`); symbol detail (price chart + latest valid order-book
snapshot with depth chart, imbalance, spread/depth, and stale flag);
external reference status. All
order-book views use `is_valid=1` rows only, and external OI is labeled
"external reference — NOT LBank data" and shown as disabled/not live-verified.
