# LBANK_AI_BOT

Order-flow signal system for LBank USDT perpetual futures. **Signal-only by
default; paper trading is simulated-only and live trading does not
exist yet.**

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

# S4.1 aggregation + retention (offline; dry-run is the default):
.venv/bin/python retention.py aggregate --db data/bot.db  # incremental
.venv/bin/python retention.py retention --db data/bot.db \
    --signals-db data/signals.db            # dry-run: deletes nothing
.venv/bin/python retention.py retention --db data/bot.db \
    --signals-db data/signals.db --apply    # prune verified raw only
.venv/bin/python retention.py coverage --db data/bot.db --days 30

# ML layer (stage 6, offline; refuses to train on thin data):
.venv/bin/python ml.py build-dataset --signals-db data/signals.db
.venv/bin/python ml.py train --signals-db data/signals.db
.venv/bin/python ml.py evaluate --signals-db data/signals.db
.venv/bin/python ml.py predict-smoke --signals-db data/signals.db

# Paper trading (stage 7, simulated fills only; offline status/compare):
.venv/bin/python paper.py status --signals-db data/signals.db
.venv/bin/python paper.py compare --signals-db data/signals.db \
    --db data/bot.db --start 2026-12-01 --end 2026-12-20 --store
.venv/bin/python paper.py kill --signals-db data/signals.db --flatten
.venv/bin/python paper.py release-kill --signals-db data/signals.db
# Enable in collector with PAPER_ENABLE=true or TRADING_MODE=paper.

# Signal labeling factory (improvement Stage 1, offline; sources read-only,
# labels in their own DB, idempotent re-runs):
.venv/bin/python label.py run --signals-db data/signals.db \
    --bot-db data/bot.db --labels-db data/labels.db
.venv/bin/python label.py summary --labels-db data/labels.db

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
  admits one half-open probe. Stale-pool self-healing: bounded per-request
  timeouts (`HTTP_TIMEOUT_S`/`HTTP_CONNECT_TIMEOUT_S`), idle keep-alives
  expire (`HTTP_KEEPALIVE_EXPIRY_S`), and after
  `HTTP_CLIENT_RECYCLE_AFTER_FAILURES` (default 3) consecutive transport
  failures the HTTP client/pool is recreated in-process — live incidents
  showed a stale pool ReadTimeout-ing for minutes while the endpoint was
  healthy. Backoff sleeps release the sequential lock, so one loop's
  retries cannot stall the other.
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

## Continuous data: aggregation + tiered retention (S4.1)

Raw 10s market data for ~845 symbols is ~7.3M rows/day — several
hundred GB over 6 months if kept raw. S4.1 keeps the series
**continuous without gaps** by tiering instead:

- **Raw recv-stamped market/book rows**: kept `RETENTION_RAW_KEEP_DAYS`
  (default **30 days**), except **protected event windows**
  (`RETENTION_EVENT_PRE_MINUTES`=30 / `RETENTION_EVENT_POST_MINUTES`=60
  around every shadow signal / pump-dump detector event), which stay
  raw indefinitely so event microstructure is never lost.
- **Aggregates, kept indefinitely**: `market_bars_1m` / `market_bars_5m`
  (last+mark OHLC, volume/turnover deltas from the 24h fields with
  rolling-window resets counted and contributing 0 — a conservative
  lower bound — funding last/mean, sample/expected counts, gap flag,
  first/last recv ts), `book_agg_1m` (spread/depth/imbalance
  mean/min/max/last, stale fraction), and `ext_oi_agg_1m` (external
  reference only, fresh/stale split). The builder is incremental
  by default: a persisted per-layer watermark
  (`aggregation_watermarks`) means steady-state runs touch only new
  buckets plus a 2-bucket overlap, advance transactionally per
  5-minute chunk (a killed run resumes safely), and sleep
  `RETENTION_AGGREGATE_YIELD_S` (0.2s) between chunks under
  `nice 10` so the collector keeps CPU. Full-history rebuild is
  explicit only (`retention.py aggregate --full`); re-running a
  range never duplicates, and re-running after pruning never
  shrinks a complete bar.
- **Pruning is explicit and verified**: `retention.py retention` is
  **dry-run by default** (read-only, deletes nothing). `--apply`
  first builds aggregates, then deletes only raw buckets whose
  aggregate sample counts match the raw source counts exactly
  (`aggregation_coverage`). Unverified buckets, protected windows,
  and legacy request-start rows are always kept. Bytes/rows
  before/after are reported; **no automatic VACUUM** (freed pages are
  reused; `--vacuum` is an explicit opt-in). The collector itself
  never deletes data — the pre-S4.1 `ORDERBOOK_RETENTION_S` /
  `RETENTION_FULL_DAYS` settings are deprecated and ignored.
- **Storage estimate** (845 symbols, ~150–250 B/row incl. indexes):
  30 days raw market ≈ 220M rows ≈ 35–55 GB; 1m bars ≈ 1.2M
  rows/day ≈ 220M rows/6mo ≈ 35–55 GB; 5m bars ≈ 44M rows/6mo
  ≈ 7–11 GB; book aggregates are small (only scheduled symbols).
  Tiered total ≈ **80–120 GB for 6 months** at defaults, vs several
  hundred GB raw-only. To shrink further, lower
  `RETENTION_RAW_KEEP_DAYS` (14 days halves the raw layer) — the
  aggregate layers keep continuity either way. Measure with
  `retention.py coverage` (per-layer rows, per-day bucket coverage,
  worst per-symbol missing bars, storage by table); dashboard
  data-quality page and `report.py` show the same read-only.
- **Concurrency with the live collector**: aggregation is safe to run
  while the collector writes every ~10s. Each 5-minute chunk is
  read/computed under a WAL read snapshot (never blocks the writer),
  then written in short `BEGIN IMMEDIATE` transactions (bars, then
  coverage) with bounded lock retry/backoff (`data/sqlite_lock.py`);
  the collector's own writes likewise take the write lock up front
  and retry, and health/quality bookkeeping failures never kill a
  loop. (A deferred read-then-write transaction cannot upgrade its
  WAL snapshot once the other writer commits — that was the
  production "database is locked" failure.)
- **Backtest compatibility**: aggregates are analysis/ML features,
  **not ticks**. The S4 backtest still replays raw recv-stamped rows
  and warns when a requested range only has aggregates (raw pruned),
  instead of silently treating bars as snapshots.

## ML layer (stage 6)

A real ML model trained **only on this project's own shadow
signals**: decision-time feature snapshot -> closed outcome net of
modeled fees/slippage/funding. No external LLM/API. **Dependency
choice:** numpy/scikit-learn/LightGBM/XGBoost are not installed and
not required — logistic regression (baseline) and histogram
gradient-boosted trees are implemented in pure Python
(`strategy/ml.py`), so the pipeline runs anywhere the collector
does. Any future LightGBM/XGBoost option must beat these baselines
out-of-sample behind the same interface.

- **No leakage**: features are known at `decision_ts` only; the
  label becomes known at outcome close. Train/validation/test
  splits are by time with an embargo **and purging** — a train
  sample whose label overlaps the validation period is dropped
  (likewise validation vs test). Imputation/standardization/bin
  edges fit on train only; Platt/isotonic calibration fits on
  validation only; model selection uses validation, never test.
  Walk-forward folds reuse the S4 expanding-window protocol.
- **Selection bias, stated**: only signals that opened a shadow
  position have outcomes, so the model estimates
  P(net win | signal opened), conditioned on the cost gate + risk
  manager. Vetoed/cost-rejected signals are counted as unlabeled,
  never treated as losses.
- **Insufficient-data guard**: `ml.py train` refuses (exit 2, no
  model stored) below `ML_MIN_SAMPLES=500` labeled outcomes,
  `ML_MIN_DAYS=14` days of decision span, or
  `ML_MIN_CLASS_SAMPLES=100` examples of each class. Live
  collection has only just started, so until those minima are met
  this layer is **synthetic-validated only**.
- **Registry + shadow logging**: trained artifacts (params,
  feature schema `ml-features-v1` + hash, data range, sample
  counts, metrics, warnings) persist in `signals.db`
  (`ml_models`); predictions log to `ml_predictions` alongside
  `rule_score`. Shadow logging is **disabled by default**
  (`ML_ENABLE=false`) and, when enabled, never replaces the rule
  score, cost gate, or risk manager — it cannot veto, size, or
  gate a signal. A feature-schema mismatch refuses prediction.
- **Metrics**: AUC, log loss, Brier, precision/recall at
  thresholds, expectancy of ML-filtered signals vs rule-only
  baselines, per-hypothesis (momentum/fade) breakdown.
  `ml.py evaluate` scores only out-of-sample decisions
  (>= test split start, including later data as it accrues).
- Dashboard shadow page and `report.py` show the latest registry
  model, sample size, test AUC/Brier, and warnings read-only.

First meaningful training needs, at minimum, the guard defaults
above: **>=500 closed labeled shadow outcomes spanning >=14 days
with >=100 net wins and >=100 non-wins** — and even then the model
is only a candidate until `ml.py evaluate` confirms it on later
real data. Prefer 1,000+ outcomes over 30+ days before trusting
calibrated probabilities for any filtering decision.

## Paper trading (stage 7)

Simulated account/orders on top of approved shadow signals. Enable
with `PAPER_ENABLE=true` **or** `TRADING_MODE=paper` (paper also turns
on shadow logging, its signal source). **Live trading is blocked
outright**: `TRADING_MODE=live` or `LIVE_TRADING`/`LIVE_TRADING_ACK`
refuse startup, and the paper module contains no exchange/HTTP client
at all — it cannot send a network order.

- **Risk first**: only S3-approved signals reach paper; the paper
  account re-checks risk against its own equity/open positions
  (veto, leverage cap 3x, max 3 concurrent, category cap, daily
  loss/profit target, kill switch, available-cash margin cap that can
  only reduce size).
- **Simulated fills**: entry/exit priced from fresh book bid/ask when
  available, else last price with pessimistic spread, plus adverse
  slippage and taker fees. `PAPER_FILL_FRACTION<1` fills that fraction
  of the requested qty per quote (partial fills across quotes);
  pending entry remainders expire after `PAPER_ORDER_EXPIRY_S`.
  Order states: pending -> filled / partial / cancelled / rejected.
  Deterministic client order IDs make resubmission idempotent.
- **Honest ledger**: every order, fill, fee, funding accrual and PnL
  component persists in `signals.db` (`orders`, `fills`,
  `paper_positions`, `paper_accounts`, `pnl_ledger`, `paper_audit`).
  Cash/margin/equity accounting is explicit; slippage is embedded in
  fill prices and recorded per fill for attribution, never
  double-subtracted. SL/TP/timeout exits use SL-first ambiguity.
  Restarting the collector recovers account, open positions and
  pending orders from SQLite; config never silently resets an
  existing account.
- **Controls**: `PAPER_KILL_SWITCH` / `paper.py kill [--flatten]`
  blocks and cancels new entries and can flatten open paper positions
  (simulated exits fill on the next collected quote when no quote is
  supplied); every change is audited. Dashboard paper page is
  read-only: account, positions, orders/fills, PnL, latest stored
  comparison, and display-only risk/SL/TP config (edit via .env/CLI).
- **Paper vs backtest**: `paper.py compare` reports same-period
  metrics side by side (vs a fresh backtest replay with `--db`, or
  stored shadow positions without it), matched-trade fill/fee/
  funding/slippage differences, and missed/extra trades with reasons
  (partial fills, sizing, kill switch, rejection reasons).

**Caveat:** simulated fills are *modeled*, not exchange-verified.
They say nothing about real queue position, partial-fill probability,
latency, or the owner's actual fee tier. Paper PnL is an accounting
exercise until compared against real fills in a later stage.

## Execution preparation (stage 8, OFFLINE ONLY — live impossible)

Stage 8 builds the execution *interface and safety machinery* and
exercises it against a mock exchange and the stage-7 paper engine.
**There is no live order path.** The private LBank futures API
(orders, positions, SL/TP, clientOrderId, fills, testnet) is
**UNCONFIRMED** — no official documentation was found through
official routes. `strategy/execution.py:LBankPrivateAdapter` is a
disabled skeleton that raises `PrivateApiNotConfirmed` on any call
and contains no guessed endpoints/parameters/signing.

- **State machine**: order intents only from risk-approved signals;
  deterministic client order IDs (resubmit = idempotent replay, one
  venue order); unknown submit outcome -> query/reconcile, **never**
  blind resubmit; partial fills adjust the SL/TP bracket to exactly
  the filled qty; cancel of a remainder keeps the bracket on the
  filled part; cancel/replace cancels first; kill switch blocks new
  entries and cancels open remainders; pre-trade re-checks
  (fee/slippage vs expected move, capital, duplicates, concurrency,
  leverage cap, daily loss) run immediately before submit. Every
  action lands in the `execution_audit` ledger.
- **Adapters**: `MockExchange` (scriptable partial fills, timeouts,
  rejects) and `PaperAdapterBridge` (same state machine over stage-7
  simulated fills). Dashboard "Execution prep" page and `report.py`
  show gates state and audit counts read-only.
- **Multi-gate live enablement** (every gate defaults closed):
  `TRADING_MODE=live` + `LIVE_TRADING` + `LIVE_TRADING_ACK` + exact
  `EXECUTION_ACK_PHRASE` + small-capital cap
  (`EXECUTION_MAX_CAPITAL_USD` > 0 and <= ceiling, default $1,000) +
  trade-only key present in `.env` (presence boolean only; secret
  values are never read into settings or logged) +
  `EXECUTION_TRADE_ONLY_CONFIRMED` + `EXECUTION_FEE_TIER_CONFIRMED`
  + kill switch off + preflight + confirmed adapter. **Even with
  every config gate open, live submission still fails** on the
  code-level `PRIVATE_API_CONFIRMED = False` flag in
  `strategy/execution.py`, and `Settings.assert_safe_mode` refuses
  live mode at startup. Flipping that flag requires a reviewed code
  change after written LBank confirmation — it is not an env knob.

### Runbook: confirming the private API with LBank support

Do not guess endpoints. Get written answers (full list:
`SUPPORT_QUESTIONS` in `strategy/execution.py`, also shown on the
dashboard Execution prep page) covering: private futures API
existence/docs; auth/signing/IP allowlist; order placement
parameters, position mode, precision/minimums; clientOrderId
support + query-by-clientOrderId after timeout; native SL/TP
trigger source and bracket semantics; positions/balances/leverage;
fills + fee/funding history; private rate limits and error codes;
testnet; exact account fee tier; private WebSocket streams;
trade-only key permissions (withdrawals/transfers disabled).

### First-live checklist (future, separately approved)

1. Written support answers archived; adapter implemented against
   documented endpoints only, fixture-tested, schema-drift checks.
2. Testnet (if any) end-to-end: place/cancel/partial/SL/TP/reconcile
   after forced timeout; kill switch drill.
3. Trade-only key in `.env` (never in chat/git), IP allowlist if
   supported, withdrawal permission verified OFF.
4. All gates opened deliberately, capital cap at the smallest
   viable amount, one symbol, max 1 position for the first session.
5. Owner present for the first live session; manual confirmation
   before the first order; audit ledger reviewed after every fill;
   stop conditions (daily loss, unexpected fill/fee) agreed in
   advance.

## Signal labeling factory (improvement Stage 1)

Only risk-approved shadow positions ever produced closed outcomes, so
calibration/ML were starved (43 outcomes from ~70k signals) and the
sample was selection-biased by the 3-position cap and risk vetoes.
`strategy/labeling.py` + `label.py` label **every** signal — approved,
vetoed and cost-rejected — offline from collected data:

- Entry = first recv-stamped snapshot after the decision; horizons
  1/5/15/60 min, each with net return, MFE/MAE and a TP/SL/timeout
  outcome from the signal's own stop/target distances (SL-first).
- A data gap inside a horizon ⇒ `unknown` (reason counted, never
  interpolated); horizon not yet elapsed ⇒ `pending`, re-evaluated on
  the next run. Re-runs are idempotent; final labels are kept.
- Conservative depth-walking cost model: fills walk order-book levels
  (VWAP) when a fresh book exists; insufficient visible depth ⇒
  `unfilled`, never a forced fill. No fresh book ⇒ pessimistic
  half-spread fallback, flagged in `cost_quality`. Costs are stored
  decomposed: `net = gross − slippage_estimate − fee_paid −
  funding_paid` (fractions of entry notional; `--notional` sizes the
  depth walk). Fee rates remain the unconfirmed shadow defaults and
  book volumes are assumed base-asset quantities.
- Sources (`signals.db`, `bot.db`) are opened read-only; labels live
  in a separate `labels.db` (`signal_labels`, `label_runs`) and never
  overwrite signals, outcomes or paper tables. Losers are labeled and
  reported exactly like winners. Overlapping labels from clustered
  signals are **not** independent samples — see the planned
  baselines/block-bootstrap stage before drawing edge conclusions.
- ML-friendly columns (one row per signal-horizon): `category`,
  `liquidity_tier` (placeholder `unassigned` until the tiering stage),
  `feature_snapshot_hash` + `feature_schema_version` (stable reference
  to the decision-time snapshot; join `signals.features_json` by
  `signal_id`), direction-normalized `net/gross_return_bps`,
  `fee_bps`, `slippage_bps_cost`, `funding_bps`, `mfe_bps`, `mae_bps`,
  `r_multiple` (net / stop distance), `time_to_exit_s`,
  `time_to_tp_s`/`time_to_sl_s`, exit `outcome`, `gap_flag`,
  `unknown_flag`, pre-decision market context `btc_ret_15m_bps` /
  `btc_vol_60m_bps`, and `label_known_ts` (exit time; horizon end for
  unknown; NULL while pending) for purged/embargoed splits. The
  `ml_signal_labels` view exposes exactly these ML columns (no
  post-decision feature leakage); `label.py export --format csv`
  (parquet only if pyarrow happens to be installed) dumps it.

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
- Retention is S4.1 tiered aggregation (see above); the old
  `ORDERBOOK_RETENTION_S` / `RETENTION_FULL_DAYS` collector settings are
  deprecated and ignored — the collector never deletes data.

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

## Signal-family audit (improvement Stage 2)

`strategy/audit.py` + `audit.py` audit Stage 1 labels per
hypothesis/direction/horizon family: n labeled/unknown/pending/
unfilled, median/mean net bps, win rate, fee share, median
MFE/MAE and the 1/5/15/60-minute decay curve — losers, vetoed and
cost-rejected signals included. Each family also gets a time-shift
placebo percentile (labels replaced by random circular time-offset
labels from the same symbol/horizon/direction pool; a label-pool
approximation, not re-labeling at shifted times), a UTC-day block
bootstrap CI for median net, and a cost-only random-entry baseline
(gross = 0, net = minus modeled costs).

The last 20% of labels by decision time are holdout, reported
separately; acceptance criteria in `audit_criteria.json`
(pre-registered: n>=500 train labels, placebo percentile >=95,
bootstrap CI lower bound >0 bps, fee share <50%, median net above
cost baseline) are evaluated mechanically on the train split as
PASS/FAIL per family. Every run is appended to the `audit_variants`
registry (config + criteria hashes), which also counts holdout
inspections and warns on repeats, so variant fishing and selective
reporting stay visible. All randomness is seeded/deterministic;
labels are read read-only and the only writes are registry rows.

```bash
.venv/bin/python audit.py run --labels-db data/labels.db
.venv/bin/python audit.py registry --labels-db data/labels.db
.venv/bin/python audit.py criteria
```

## Liquidity tiers + signal clustering (improvement Stage 3)

`strategy/tiers.py` + `tiers.py` assign each symbol a deterministic
liquidity tier 1/2/3 over a stated window from median spread bps,
near-mid book depth (USD), 24h turnover, market gap rate and book
staleness (`book_agg_1m`/`market_bars_1m` aggregates when present,
raw snapshots otherwise; sources read read-only, writes only to
the tiers DB). Thresholds are absolute and stored with each run
(tier 1: spread <=5 bps, depth >=$50k, turnover >=$1M, gap rate
<=5%, stale <=20%; tier 2: <=20 bps, >=$5k, >=$100k, <=20%,
<=50%; else tier 3; no book data = tier 3, never dropped). This
is a prioritisation heuristic, not a validated edge claim;
aggregate depth is approximate USD (median base-qty depth x
median price).

Overlapping signals (same symbol + direction, chained gaps
<=15 min by default) are clustered into events with deterministic
ids `symbol|direction|start_ts`, first signal as representative,
stored as `signal_clusters` + `signal_cluster_map`. The Stage 2
audit can then bootstrap by event cluster instead of UTC day:
`audit.py run --labels-db data/labels.db --cluster-db data/tiers.db`
(default remains day blocks, backward compatible).

```bash
.venv/bin/python tiers.py compute --bot-db /tmp/bot-copy.db --out-db data/tiers.db --window-days 3
.venv/bin/python tiers.py cluster --signals-db data/signals.db --out-db data/tiers.db --window-min 15
.venv/bin/python tiers.py show --out-db data/tiers.db
```

## Microstructure features (micro-v1) + LBank field verification

`docs/lbank-field-verification.md` records offline repo evidence:
`fundingRate`/`positionFeeRate`/`positionFeeTime` are verified in real
`marketData` payloads; there is **no OI field** in LBank marketData and
no verified public trades stream / futures WebSocket (external claims
to the contrary are unverified). `oi_available=False` for LBank-native
data.

`strategy/microstructure.py` computes snapshot-approximation features
(`micro_v1_*`: Cont-style best/depth-weighted OFI, microprice deviation
bps, top1/top5 imbalance + change, wall persistence/erosion, spread
dynamics, normalized book delta) from consecutive order-book snapshots
at or before a decision timestamp only (lookahead-guarded). These are
**not CVD/aggressor flow**. Stale/gap/invalid books yield `None` plus
quality flags, never fabricated values.

## Gap effect, coverage + veto audit (improvement Stage 5)

`strategy/gaps.py` + `gaps.py` measure what data gaps do instead of
only deleting them. Coverage is reported per UTC day, liquidity tier
and horizon (labeled / gap-unknown / pending / unfilled rates, outcome
rate); with a bot.db *copy* carrying `market_bars_1m`/`book_agg_1m`
aggregates it adds real cadence estimate, aggregate gap-bar rate and
sample-weighted book valid fraction (`1 - stale_fraction`). Gap-adjacent
labels (gap-unknown, or a labeled horizon whose largest poll gap
exceeded 15s) are compared with non-gap labels on BTC-vol proxy,
slippage, direction mix and median net; a bias flag fires when gap
periods skew high-volatility, i.e. deleting them would bias the
retained sample calm. Inverse-propensity sample weights by vol bucket
(propensity = labeled / (labeled + gap-unknown), Hajek-normalised,
capped at 5) are stored in a separate `signal_sample_weights` table;
the default weight is exactly 1.0 and weights are opt-in analysis
aids, never applied silently. A synthetic gap-injection helper masks
intervals from a continuous series and reports mean/median shift.

Risk-manager vetoes are mapped from existing raw reason codes onto a
structured `VetoReason` enum (unknown codes -> `other`, raw preserved;
primary reason = triggering code, appended last by `risk.py`;
cost-rejected signals map to `cost_gate`). The counterfactual veto
audit joins Stage 1 labels of vetoed signals per reason (n, median net
bps, win rate, fee share of gross, per horizon). It assumes fills at
labeled modeled cost with no slot contention — an upper-bound
diagnostic. It changes no risk config; any cap change (e.g. max
concurrent 3 -> 5) stays replay-only and owner-approved. All sources
are read read-only; run on DB copies, never the live collector DBs.

```bash
.venv/bin/python gaps.py run --labels-db data/labels.db \
    --signals-db /tmp/signals-copy.db --tiers-db data/tiers.db \
    --bot-db /tmp/bot-copy.db --weights-db data/gaps.db
.venv/bin/python gaps.py veto --labels-db data/labels.db \
    --signals-db /tmp/signals-copy.db
```
