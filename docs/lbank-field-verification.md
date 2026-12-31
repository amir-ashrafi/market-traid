# LBank field verification (offline, repo evidence only)

Date: 2026-12-30. Method: searched repo code, fixtures, docs and stored-DB
schema definitions. No live exchange requests were made and the live
collector DB was not read. Claims from external AI reviews (e.g. Grok:
"oi field in LBank ticker", "public trades stream / WebSocket depth")
are treated as **unverified** unless repo evidence below supports them.

## Verified in real recorded payloads (fixtures)

Source: `data/external/fixtures/lbank_market_data.json` — real excerpt of
`marketData` (3 complete symbol objects), provenance in
`data/external/fixtures/FIXTURES.md`.

Exact keys present in each marketData row:

`fundingRate, highestPrice, instrumentStatus, lastPrice, lastTime,
lowestPrice, markedPrice, nextFeeTime, openPrice, positionFeeRate,
positionFeeTime, symbol, turnover, underlyingPrice, volume`

- **Funding: VERIFIED.** `fundingRate` and `positionFeeRate` both present
  and equal (e.g. `"0.00005"`; `"0"` for tokenized stocks);
  `positionFeeTime` is the funding interval in seconds (14400 crypto,
  28800 stocks); `nextFeeTime` present. Stored in `lbank_market`
  (`funding_rate, next_fee_time_ms, fee_interval_s`) and `lbank_funding`.
- **Open interest: NOT PRESENT.** No `oi`, `openInterest`, or similar key
  exists in the real marketData rows, in `MarketSnapshot`
  (`data/models.py`), or in the `lbank_market` schema
  (`data/storage.py`). Grok's claim of an OI field in the LBank ticker is
  **unverified and contradicted by the recorded payload**. Code must keep
  `oi_available=False` for LBank-native data; OI exists only in the
  external reference layer (`ext_oi`, Bybit/Binance, labeled
  "external reference — NOT LBank data", not live-verified, geo-blocked).

Source: `data/external/fixtures/lbank_orderbook.json` — real raw
`marketOrder` response (BTCUSDT, depth=10). `data` keys: `asks, bids,
symbol` only. No trade/aggressor fields. Stored in `lbank_orderbook`
(best bid/ask, mid, imbalance, raw payload).

Source: `data/external/fixtures/lbank_instrument.json` — real excerpt;
keys include `priceTick, volumeTick, volumeMultiple, maxLeverage,
needSuspend, indexPrice`, price-limit fractions. No OI/trades fields.

## Endpoints: verified vs unverified

- Verified (AGENTS.md, owner-approved Stage 0 probes): futures REST base
  `https://lbkperp.lbank.com/`, only four public endpoints on the gateway
  allowlist — `getTime`, `instrument`, `marketData`, `marketOrder`;
  other `/cfd/openApi/v1/pub/*` paths return 403.
- **No public OI, kline, or trade-tape endpoint** (AGENTS.md verified
  facts). No trades fixture, parser, or schema exists in the repo.
- **Futures WebSocket: undocumented and gated** (AGENTS.md). No WS client,
  URL, or fixture exists in the repo. Grok's "public trades stream +
  WebSocket depth/ticker" suggestion is therefore **unverified**: do not
  build on it, do not probe for it without explicit owner authorization,
  and never label snapshot-derived features as CVD/aggressor flow.
- Funding-rate *history* endpoint: no repo evidence; only the current
  `fundingRate` in each marketData snapshot is verified. History is
  accumulated locally by the collector (`lbank_funding`).

## Consequences for features

- Snapshot-approx microstructure features (`strategy/microstructure.py`,
  `micro-v1`) are computed from consecutive `marketOrder` snapshots only
  and must be named/documented as approximations — not CVD, not
  aggressor-side flow, not OI.
- Any future claim of LBank-native OI/trades/WS requires new recorded
  payload evidence (fixture + provenance) before code may use it.
