# Stage 0/1 Verification Report

Date: 2026-11-15 · Status: implemented, tests passing (39/39), **not yet
approved by owner**. Live trading: not implemented at all.

## What exists (Stage 0/1)

- Offline-tested client for the four **documented** LBank Futures public
  endpoints (`getTime`, `instrument`, `marketData`, `marketOrder`), typed
  models, SQLite WAL storage with `ext_*` tables for external reference data
  (always labeled "external reference — NOT LBank data").
- Sequential collector: 1 req/s pacing (configurable), backoff with jitter on
  403/429/5xx, circuit breaker (3 consecutive 403s → 5 min pause). Deep order
  book polling for top-N symbols by 24h turnover (default N=20, depth 10).
- External reference layer (Bybit primary, Binance secondary), official public
  endpoints only, pluggable `ExternalSource` interface, graceful degradation to
  `core` mode on any failure, staleness threshold (90s), schema-drift alert
  (`AdapterDriftError`).
- Symbol mapping: prefix/multiplier normalization (1000PEPE↔PEPE, 1MSHIB↔SHIB),
  per-unit price verification (default tolerance 5%), ambiguity → unmapped with
  logged reason, coverage % stored and reported.
- Divergence checker: 1% sustained 60s (configurable), events stored + logged.
- `report.py`: data-quality + mapping-coverage report from the stored DB.

## How to run

```bash
.venv/bin/python -m pytest tests/ -q      # offline tests (fixtures only)
.venv/bin/python main.py --once           # LIVE network (owner-authorized only)
.venv/bin/python report.py                # offline report from DB
```

## Measured facts (from owner-approved Stage 0 probes, Nov 15 2026)

- Public gateway allowlist: exactly 4 paths; any other `/cfd/openApi/v1/pub/*`
  name returns HTTP 403 (nginx). Verified live: `marketData` and `instrument`
  returned real data; 12 guessed endpoint names all 403.
- LBank Futures has NO public OI, kline, or trade-tape endpoints (frontend JS
  enumerated; its own API host `uuapi.lbank.com` returns "not open path" for
  kline/long-short-ratio without a session; frontend WS `uuws.lbank.com/ws/v3`
  requires a private token). **OI comes only from the external layer.**
- LBank rate-limit quota for the 4 pub endpoints: **NOT measured** (owner
  forbade live probing after Stage 0). Conservative defaults wired:
  1 req/s sequential + backoff + circuit breaker.
- `/pub/marketOrder` depth range (max useful depth value): **NOT measured**
  (forbidden). Default depth=10, configurable.
- Binance + Bybit: both geo-blocked from this machine (verified live: Binance
  "restricted location" error; Bybit CloudFront country block).

## Not live-verified (by design, per owner)

- Bybit/Binance adapters tested against recorded fixtures built from official
  docs (`data/external/fixtures/`, see `FIXTURES.md` for provenance). They will
  schema-check loudly (`AdapterDriftError`) if live shapes differ. First live
  verification must happen on the owner's VPS in an accessible region.

## Fixture-derived demo (offline end-to-end)

Running the collector against fixtures + mock transports produces a DB whose
report shows: mapping coverage bybit=50% (BTCUSDT mapped; 1000PEPEUSDT unmapped
= no_external_candidate), ext_oi/ext_funding rows labeled
"external reference — NOT LBank data", mode flips to `core+external_OI` only
when external data is fresh, and degrades to `core` on simulated 403s.

## Honest backtest implications

- No historical LBank order book / futures klines / OI exists anywhere: all
  backtest data must be self-collected from Stage 1 onward.
- External OI history: Bybit offers history back to symbol launch (paginated
  200 rows/call, intervalTime 5min..1d) — backfillable for mapped symbols;
  Binance openInterestHist covers only the latest 30 days (≤500 rows/call).
  Binance data.binance.vision archive (deeper OI history, non-commercial
  license) was skipped per owner decision.
- Liquidation history: WS-only on both exchanges; deferred (Stage 1b, off).

## Stage 1 additions (owner-requested, implemented offline)

- Gap detection per symbol with per-table expected intervals (market:
  GAP_MULTIPLIER x MARKET_INTERVAL_S = 3x5s; orderbook: GAP_MULTIPLIER x
  deep_book_symbols/request-rate = 3x~20s), stored in `data_quality`,
  summarized by report.py (worst 10 symbols, longest, cause split
  routine/downtime/error-overlap).
- Duplicate protection: UNIQUE(symbol, ts) indexes on
  lbank_market/lbank_orderbook/lbank_funding; rejected duplicates counted and
  rate-reported; defensive residual check in report.py.
- report.py now includes: DB path, measured rows/day + MiB/day per table
  (span >= 1h), uptime % (cycle heartbeats), failed cycles with timestamps
  and error types, gap summary, duplicate rate, snapshots per symbol with
  category tags (crypto/stock/commodity), disk estimate for the current
  cadence, retention proposal.
- Optional retention, both default OFF: ORDERBOOK_RETENTION_S (raw delete) and
  RETENTION_FULL_DAYS (downsample older data to last row per symbol-minute).
- Post-live-run redesign (2.4h / 270 cycles): collector loops are decoupled —
  marketData bulk poll every 5s in its own loop; order-book loop round-robins
  the top-N book symbols through the same global 1 req/s limiter (~25s/symbol
  cadence). README documents the book-confirmation lag for pump/dump signals.

## Open questions for the owner

0. **Order-book parsing bug (FIXED Nov 15 2026):** all 5823 stored order-book
   rows from the live run were empty (NULL best_bid/best_ask) because the
   `marketOrder` fixture was invented, not real. Root cause + fix: fixture
   replaced with the owner-provided REAL raw response (payload under "data",
   dict levels with string numbers, envelope `{error_code,msg,result,success}`);
   empty/crossed books are never stored (counted instead, book loop pauses
   after 5 consecutive); insert-time sanity check (bid>0, ask>0, bid<ask);
   legacy rows flagged `is_valid=0` (kept, never deleted, excluded from
   analysis). Real-response raws for instrument/marketData/getTime still
   needed to close the fixture audit (see fixtures/FIXTURES.md).
1. First live data run (`main.py --once`) needs your authorization; rate-limit
   calibration will be measured then (gently, per rules).
2. Confirm order-book depth parameter upper bound at that time (one-off check).
3. Mapping ambiguity rule currently treats multiple same-base external symbols
   as unmapped; acceptable, or prefer best-price-check-passing candidate?
4. `uuapi.lbank.com` kline/tape endpoints remain unexplored (needs browser
   session capture) — decide later whether UNOFFICIAL adapter is wanted.
