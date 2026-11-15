# AGENTS.md

Project: **LBANK_AI_BOT** — order-flow trading system for LBank USDT perpetuals,
built stage-by-stage with explicit owner approval gates between stages.

## Hard safety rules (override everything else)

- **Never probe or stress-test live exchange APIs.** No live requests to LBank,
  Bybit or Binance unless the project owner explicitly authorizes them.
  Tests use recorded fixtures only. No loops, stress tests, or rate-limit
  probing against live endpoints.
- No VPN/proxy/geo-block circumvention of any kind. If an API is unreachable
  from the deployment region, degrade gracefully and log it.
- Trading mode defaults to signal-only. Live trading is disabled by default and
  requires an explicit config flag plus a manual confirmation step (Stage 6).
- Secrets only from `.env`; never hardcoded, never logged.

## Verified commands

- Python: 3.14 interpreter present; project targets 3.11+; virtualenv at `.venv/`.
- Create env: `python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'`
  (deps: `httpx`; dev deps: `pytest`).
- Run tests: `.venv/bin/python -m pytest tests/ -q` (all tests are offline,
  fixture-based).
- Run collector (LIVE network — only when owner authorizes):
  `.venv/bin/python main.py --once` (single cycle) or `--loop`.
- Data-quality + mapping-coverage report from stored DB:
  `.venv/bin/python report.py`.
- No linter/formatter config exists yet; nothing else is wired.

## Verified API facts (Stage 0 probes, owner-approved)

- LBank Futures REST base `https://lbkperp.lbank.com/`; only 4 public endpoints
  exist on the gateway (strict allowlist, all other `/cfd/openApi/v1/pub/*`
  paths return 403): `getTime`, `instrument`, `marketData`, `marketOrder`.
  `productGroup=SwapU` = USDT-margined perps.
- LBank Futures has **no** public OI, kline, or trade-tape endpoints; LBank
  futures WS is undocumented and gated. OI comes only from the optional
  external reference layer (Bybit primary, Binance secondary).
- Bybit v5 public `open-interest` supports history back to symbol launch
  (intervalTime 5min..1d, 200 rows/page). Binance `openInterestHist` covers
  only the latest 30 days. Liquidations are WS-only on both (deferred, Stage 1b).
- Both external exchanges geo-blocked from this machine — external adapters are
  **not live-verified**; they are tested against recorded fixtures and must
  degrade to core mode on any failure.
- External data is stored in `ext_*` tables, labeled
  "external reference — NOT LBank data" everywhere it appears.

## Conventions

- Unofficial/undocumented endpoints must be isolated behind adapter interfaces,
  marked `UNOFFICIAL` in code/logs, and have schema-drift health checks.
- Every signal records its mode (`core` vs `core+external_OI`); reports compare
  the two separately, net of fees and slippage. Never assume external OI helps.
- Rate-limit defaults (configurable in `config/settings.py`): 1 req/s
  sequential, backoff with jitter on 403/429/5xx, circuit breaker pauses 5 min
  after 3 consecutive 403s.
