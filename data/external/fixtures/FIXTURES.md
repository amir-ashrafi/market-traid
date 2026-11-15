# Fixtures provenance

All tests run OFFLINE against these recorded fixtures only. No live API calls.

- `lbank_market_data.json`, `lbank_instrument.json`, `lbank_orderbook.json`,
  `lbank_get_time.json`: REAL responses captured from
  `lbkperp.lbank.com/cfd/openApi/v1/pub/*` during the owner-approved Stage 0
  read-only probes (Nov 15 2026). Verified live.
- `bybit_*.json`, `binance_*.json`: representative response shapes built from
  the OFFICIAL API documentation (Bybit v5 market-data docs; Binance
  developers.binance.com derivatives docs). **NOT LIVE-VERIFIED** — both
  exchanges geo-blocked from this machine at build time. If live responses
  differ, adapters must raise AdapterDriftError (schema-drift health check).
