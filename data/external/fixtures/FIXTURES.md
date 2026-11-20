# Fixtures provenance

All tests run OFFLINE against these fixtures only. No live API calls.

## LBank (owner's gateway) — all four now REAL

Raw real responses were provided by the owner on Nov 15 2026 (`~/Desktop/raw`):
`getTime.json` complete; `instrument_head.json` and `marketData_head.json`
truncated to 3000 chars (invalid JSON tail). Fixtures below were rebuilt as
valid JSON from the first 2-3 COMPLETE symbol objects of those raw files.

- `lbank_get_time.json`: REAL complete response — `data` is a server
  timestamp in ms (`1794775782583`), not `{}` as the earlier invented fixture
  claimed. Parser returns the raw json (no field extraction yet).
- `lbank_instrument.json`: REAL excerpt, 3 complete objects (BTCUSDT, ETHUSDT,
  SNDKUSDT), real envelope. Replaces the earlier fixture whose second object
  (1000PEPEUSDT) was invented. VERIFIED semantics: number fields are mixed
  string/numeric (`priceTick` numeric, `minOrderVolume` string);
  `priceLimitUpperValue`/`priceLimitLowerValue` are FRACTIONS of the reference
  price (BTCUSDT 0.05 = +/-5%, SNDKUSDT 0.2 = +/-20%), NOT absolute prices.
- `lbank_market_data.json`: REAL excerpt, 3 complete objects (SPACE1USDT,
  BIANRENSHENGUSDT, CGPTUSDT), real envelope. VERIFIED semantics:
  `fundingRate` and `positionFeeRate` are BOTH present and equal (e.g.
  "0.00005"; "0" for tokenized stocks); `positionFeeTime` is the funding
  interval in seconds (14400 crypto, 28800 stocks). Values are strings;
  `lastTime`/`nextFeeTime`/`positionFeeTime` are numeric.
- `lbank_orderbook.json`: REAL raw `marketOrder` response (BTCUSDT, depth=10).
  The PREVIOUS content was INVENTED (top-level `{asks, bids}`, numeric values,
  no envelope) — root cause of 5823 NULL-best_bid rows in the first live run.

## External exchanges (NOT LIVE-VERIFIED)

- `bybit_*.json`, `binance_*.json`: representative response shapes built
  from the OFFICIAL API documentation (Bybit v5 market-data docs; Binance
  developers.binance.com derivatives docs). Both exchanges geo-blocked from
  this machine at build time. If live responses differ, adapters must raise
  AdapterDriftError (schema-drift health check).

## Remaining verification gap

`instrument` and `marketData` fixtures are now real excerpts but still
truncated-source samples; a full untruncated body would let us verify symbol
count and any rare-field variants. Not blocking: parsers are type-tolerant and
field-verified against the excerpts.
