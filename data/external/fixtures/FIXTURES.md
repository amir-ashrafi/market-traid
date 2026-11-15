# Fixtures provenance

All tests run OFFLINE against these fixtures only. No live API calls.

## LBank (owner's gateway)

- `lbank_orderbook.json`: **REAL** raw `marketOrder` response (BTCUSDT,
  depth=10) provided by the owner on Nov 15 2026. The PREVIOUS content of
  this file was INVENTED (top-level `{asks, bids}` with numeric values, no
  `{"error_code", "msg", "result", "success"}` envelope) — that invented
  fixture made tests pass while the real parser failed in production
  (5823 NULL-best_bid rows). Lesson recorded: fixtures for live-parsed
  shapes must come from real responses, never hand-built ones.
- `lbank_market_data.json`: recorded during owner-approved Stage 0 probes;
  **corroborated by the 2.4h live run** (236,880 market rows parsed with
  real values). A fresh raw sample would still be welcome for the audit.
- `lbank_instrument.json`: recorded during Stage 0 probes per project notes,
  **but not corroborated by a live run** (parser never produced quality
  signals from it). Raw response needed to verify field mapping
  (esp. `priceLimitUpperValue/LowerValue` semantics, tick fields).
- `lbank_get_time.json`: recorded during Stage 0 probes; trivial envelope
  (parser returns the raw json). A raw sample welcome but low priority.

## External exchanges (NOT LIVE-VERIFIED)

- `bybit_*.json`, `binance_*.json`: representative response shapes built
  from the OFFICIAL API documentation (Bybit v5 market-data docs; Binance
  developers.binance.com derivatives docs). Both exchanges geo-blocked from
  this machine at build time. If live responses differ, adapters must raise
  AdapterDriftError (schema-drift health check).

## Raw responses needed from the owner (parser audit, 2026-11-15)

1. `GET /cfd/openApi/v1/pub/instrument?productGroup=SwapU` — full body.
2. `GET /cfd/openApi/v1/pub/marketData?productGroup=SwapU` — full body.
3. `GET /cfd/openApi/v1/pub/getTime` — full body.

(save each as a file, single gentle call each, no probing)
