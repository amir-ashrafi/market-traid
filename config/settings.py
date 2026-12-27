"""Central configuration. All values overridable via environment / .env.

Defaults are conservative per owner mandate:
1 req/s sequential, backoff with jitter on 403/429/5xx,
circuit breaker pauses 5 min after 3 consecutive 403s.

Invalid values fail loudly at startup (ValueError naming the key) instead
of silently falling back: a mistyped .env must never quietly change the
trading mode or disable a safety limit.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}
TRADING_MODES = ("signal_only", "paper", "live")


def _parse_env_value(raw: str) -> str:
    """Parse one .env value: inline comments are stripped for unquoted
    values (``true  # note`` -> ``true``); quoted values keep ``#`` and
    spaces verbatim (``"a # b"`` -> ``a # b``)."""
    value = raw.strip()
    if value[:1] in ("'", '"'):
        quote = value[0]
        end = value.find(quote, 1)
        if end != -1:
            return value[1:end]
        return value[1:]  # unterminated quote: take the rest literally
    # unquoted: a '#' preceded by whitespace (or at the start) opens a comment
    for i, ch in enumerate(value):
        if ch == "#" and (i == 0 or value[i - 1] in " \t"):
            return value[:i].rstrip()
    return value


def _load_env_file(path: Path) -> None:
    """Tiny .env loader (no third-party dependency). Does not override real env."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, _, value = line.partition("=")
        key = key.strip()
        if key:
            os.environ.setdefault(key, _parse_env_value(value))


_load_env_file(REPO_ROOT / ".env")


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default).strip()


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in _TRUE:
        return True
    if norm in _FALSE:
        return False
    raise ValueError(f"{key}={raw!r} is not a boolean (use true/false)")


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{key}={raw!r} is not a number") from None


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{key}={raw!r} is not an integer") from None


LBANK_REST_BASE = "https://lbkperp.lbank.com"
LBANK_PRODUCT_GROUP = "SwapU"
BYBIT_REST_BASE = "https://api.bybit.com"
BINANCE_FAPI_BASE = "https://fapi.binance.com"


@dataclass(frozen=True)
class Settings:
    # --- mode / safety ---
    trading_mode: str = field(default_factory=lambda: _env_str("TRADING_MODE", "signal_only"))
    live_trading: bool = field(default_factory=lambda: _env_bool("LIVE_TRADING", False))
    live_ack: bool = field(default_factory=lambda: _env_bool("LIVE_TRADING_ACK", False))

    # --- pacing / resilience (owner-mandated conservative defaults) ---
    min_request_interval_s: float = field(
        default_factory=lambda: _env_float("MIN_REQUEST_INTERVAL_S", 1.0)
    )
    backoff_base_s: float = field(default_factory=lambda: _env_float("BACKOFF_BASE_S", 2.0))
    backoff_max_s: float = field(default_factory=lambda: _env_float("BACKOFF_MAX_S", 300.0))
    backoff_jitter_frac: float = field(
        default_factory=lambda: _env_float("BACKOFF_JITTER_FRAC", 0.25)
    )
    circuit_breaker_threshold: int = field(
        default_factory=lambda: _env_int("CIRCUIT_BREAKER_THRESHOLD", 3)
    )
    circuit_breaker_pause_s: float = field(
        default_factory=lambda: _env_float("CIRCUIT_BREAKER_PAUSE_S", 300.0)
    )
    # retries after the first attempt for 403/429/5xx + transport errors;
    # the circuit breaker can still cut a retry sequence short.
    http_max_retries: int = field(
        default_factory=lambda: _env_int("HTTP_MAX_RETRIES", 3)
    )
    # Per-request bounds: a hung/stale connection must fail in seconds,
    # never stall a collector cycle for minutes. http_timeout_s bounds
    # read/write/pool phases and (plus connect) the whole attempt.
    http_timeout_s: float = field(
        default_factory=lambda: _env_float("HTTP_TIMEOUT_S", 10.0)
    )
    http_connect_timeout_s: float = field(
        default_factory=lambda: _env_float("HTTP_CONNECT_TIMEOUT_S", 5.0)
    )
    # Self-healing for stale keep-alive pools (observed live: every
    # request ReadTimeouts for minutes while the endpoint is healthy;
    # a process restart fixed it instantly). After this many consecutive
    # transport failures the HTTP client/pool is recreated in-process.
    # 0 disables recycling.
    http_client_recycle_after_failures: int = field(
        default_factory=lambda: _env_int(
            "HTTP_CLIENT_RECYCLE_AFTER_FAILURES", 3)
    )
    # Idle pooled connections older than this are dropped, so a silently
    # dead proxy/server keep-alive is not reused indefinitely.
    http_keepalive_expiry_s: float = field(
        default_factory=lambda: _env_float("HTTP_KEEPALIVE_EXPIRY_S", 30.0)
    )

    # --- external reference layer (Bybit primary, Binance secondary) ---
    external_enable: bool = field(default_factory=lambda: _env_bool("EXTERNAL_ENABLE", False))
    external_staleness_s: float = field(
        default_factory=lambda: _env_float("EXTERNAL_STALENESS_S", 90.0)
    )
    # S2.1 external service loop cadence. OI snapshots are polled on this
    # interval in --loop; the symbol mapping is rebuilt on the slower
    # refresh interval (and immediately when empty).
    external_poll_interval_s: float = field(
        default_factory=lambda: _env_float("EXTERNAL_POLL_INTERVAL_S", 60.0)
    )
    external_mapping_refresh_s: float = field(
        default_factory=lambda: _env_float("EXTERNAL_MAPPING_REFRESH_S", 3600.0)
    )
    # Cap external polling to the highest-turnover mapped symbols per
    # exchange (Binance current OI is one request per symbol, so polling
    # hundreds of symbols at 1 req/s would take many minutes). 0 = no cap.
    external_max_symbols: int = field(
        default_factory=lambda: _env_int("EXTERNAL_MAX_SYMBOLS", 100)
    )
    # Category overrides, e.g. CATEGORY_OVERRIDES="GAS=crypto,FOO=stock".
    # Applied by data/categories.py on top of the built-in lists.
    category_overrides: str = field(
        default_factory=lambda: _env_str("CATEGORY_OVERRIDES", "")
    )
    bybit_rate_limit_s: float = field(default_factory=lambda: _env_float("BYBIT_RATE_LIMIT_S", 1.0))
    binance_rate_limit_s: float = field(
        default_factory=lambda: _env_float("BINANCE_RATE_LIMIT_S", 1.0)
    )

    # --- symbol mapping / divergence ---
    mapping_price_tolerance: float = field(
        default_factory=lambda: _env_float("MAPPING_PRICE_TOLERANCE", 0.05)
    )
    divergence_threshold: float = field(
        default_factory=lambda: _env_float("DIVERGENCE_THRESHOLD", 0.01)
    )
    divergence_sustain_s: float = field(
        default_factory=lambda: _env_float("DIVERGENCE_SUSTAIN_S", 60.0)
    )

    # --- data collection ---
    # S2.2 two-tier book scheduler: DEEP_BOOK_SYMBOLS is the baseline tier
    # size; HOT_BOOK_SYMBOLS detector candidates share HOT_BOOK_BUDGET_SHARE
    # of BOOK_REQUEST_BUDGET_RPS, baseline symbols share the rest. Defaults:
    # 0.9 req/s books (leaving ~0.1 req/s for the 10s market bulk call in
    # the global 1 req/s budget), 3 hot at ~6.7s, 20 baseline at ~44.4s.
    deep_book_symbols: int = field(default_factory=lambda: _env_int("DEEP_BOOK_SYMBOLS", 20))
    hot_book_symbols: int = field(default_factory=lambda: _env_int("HOT_BOOK_SYMBOLS", 3))
    book_request_budget_rps: float = field(
        default_factory=lambda: _env_float("BOOK_REQUEST_BUDGET_RPS", 0.9))
    hot_book_budget_share: float = field(
        default_factory=lambda: _env_float("HOT_BOOK_BUDGET_SHARE", 0.5))
    # A recv-stamped book older than this is explicitly stale for
    # analytics/reporting. Default covers the ~44s baseline cadence.
    book_stale_after_s: float = field(
        default_factory=lambda: _env_float("BOOK_STALE_AFTER_S", 90.0))
    # Instrument universe refresh cadence during --loop (feeds the
    # append-only symbol_history). Failures keep the previous universe.
    symbol_refresh_interval_s: float = field(
        default_factory=lambda: _env_float("SYMBOL_REFRESH_INTERVAL_S", 3600.0))
    orderbook_depth: int = field(default_factory=lambda: _env_int("ORDERBOOK_DEPTH", 10))
    db_path: Path = field(default_factory=lambda: REPO_ROOT / "data" / "bot.db")

    # --- S3 shadow signal engine (signal-only; nothing executes) ---
    # The engine logs momentum AND fade hypotheses with modeled costs.
    # Edge is unproven and probability stays NULL until calibrated (S4+).
    shadow_enable: bool = field(
        default_factory=lambda: _env_bool("SHADOW_ENABLE", True))
    # Empty = signals.db next to the collector DB (data/signals.db).
    signals_db_path: str = field(
        default_factory=lambda: _env_str("SIGNALS_DB_PATH", ""))
    shadow_warmup_samples: int = field(
        default_factory=lambda: _env_int("SHADOW_WARMUP_SAMPLES", 30))
    shadow_window_samples: int = field(
        default_factory=lambda: _env_int("SHADOW_WINDOW_SAMPLES", 120))
    shadow_min_turnover_usd: float = field(
        default_factory=lambda: _env_float("SHADOW_MIN_TURNOVER_USD", 100_000.0))
    shadow_price_z_threshold: float = field(
        default_factory=lambda: _env_float("SHADOW_PRICE_Z_THRESHOLD", 3.0))
    shadow_volume_z_threshold: float = field(
        default_factory=lambda: _env_float("SHADOW_VOLUME_Z_THRESHOLD", 2.0))
    shadow_min_abs_return: float = field(
        default_factory=lambda: _env_float("SHADOW_MIN_ABS_RETURN", 0.003))
    shadow_max_gap_s: float = field(
        default_factory=lambda: _env_float("SHADOW_MAX_GAP_S", 45.0))
    shadow_cooldown_s: float = field(
        default_factory=lambda: _env_float("SHADOW_COOLDOWN_S", 300.0))
    shadow_timeout_s: float = field(
        default_factory=lambda: _env_float("SHADOW_TIMEOUT_S", 3600.0))
    shadow_equity_usd: float = field(
        default_factory=lambda: _env_float("SHADOW_EQUITY_USD", 10_000.0))
    shadow_risk_pct: float = field(
        default_factory=lambda: _env_float("SHADOW_RISK_PCT", 0.005))
    # Hard cap agreed with the owner: never above 3x until validated.
    shadow_max_leverage: float = field(
        default_factory=lambda: _env_float("SHADOW_MAX_LEVERAGE", 3.0))
    shadow_max_positions: int = field(
        default_factory=lambda: _env_int("SHADOW_MAX_POSITIONS", 3))
    shadow_max_category_positions: int = field(
        default_factory=lambda: _env_int("SHADOW_MAX_CATEGORY_POSITIONS", 2))
    shadow_daily_loss_pct: float = field(
        default_factory=lambda: _env_float("SHADOW_DAILY_LOSS_PCT", 0.02))
    shadow_profit_target_pct: float = field(
        default_factory=lambda: _env_float("SHADOW_PROFIT_TARGET_PCT", 0.03))
    shadow_kill_switch: bool = field(
        default_factory=lambda: _env_bool("SHADOW_KILL_SWITCH", False))
    shadow_stop_vol_mult: float = field(
        default_factory=lambda: _env_float("SHADOW_STOP_VOL_MULT", 2.0))
    shadow_min_stop_pct: float = field(
        default_factory=lambda: _env_float("SHADOW_MIN_STOP_PCT", 0.003))
    shadow_reward_risk: float = field(
        default_factory=lambda: _env_float("SHADOW_REWARD_RISK", 1.5))
    # Fee defaults are UNCONFIRMED for the owner's account tier; confirm
    # with LBank before trusting any net-PnL number.
    shadow_maker_fee_rate: float = field(
        default_factory=lambda: _env_float("SHADOW_MAKER_FEE_RATE", 0.0002))
    shadow_taker_fee_rate: float = field(
        default_factory=lambda: _env_float("SHADOW_TAKER_FEE_RATE", 0.0006))
    shadow_slippage_bps: float = field(
        default_factory=lambda: _env_float("SHADOW_SLIPPAGE_BPS", 2.0))
    shadow_pessimistic_spread_bps: float = field(
        default_factory=lambda: _env_float(
            "SHADOW_PESSIMISTIC_SPREAD_BPS", 10.0))
    shadow_cost_buffer_mult: float = field(
        default_factory=lambda: _env_float("SHADOW_COST_BUFFER_MULT", 1.5))
    # S4 sensitivity knob: scales modeled funding cost/credit. 1.0 is the
    # base assumption; backtest sensitivity runs vary it explicitly.
    shadow_funding_mult: float = field(
        default_factory=lambda: _env_float("SHADOW_FUNDING_MULT", 1.0))

    # --- S4 backtest / calibration (offline replay; nothing executes) ---
    # Conclusions below this many closed trades are flagged tiny-sample.
    backtest_min_trades: int = field(
        default_factory=lambda: _env_int("BACKTEST_MIN_TRADES", 30))
    # Embargo between walk-forward train/validation/test splits. Default
    # covers the 1h shadow timeout so labels cannot leak across splits.
    backtest_embargo_s: float = field(
        default_factory=lambda: _env_float("BACKTEST_EMBARGO_S", 3600.0))
    backtest_calibration_bins: int = field(
        default_factory=lambda: _env_int("BACKTEST_CALIBRATION_BINS", 10))

    # --- ML layer (stage 6; pure-Python models, no heavy deps) ---
    # Shadow probability logging only; NEVER replaces rule score,
    # cost gate, or risk manager. Disabled until a model is trained
    # on enough real labeled data and validated out-of-sample.
    ml_enable: bool = field(
        default_factory=lambda: _env_bool("ML_ENABLE", False))
    # Insufficient-data guard: training refuses below these minima
    # instead of producing a junk model from thin data.
    ml_min_samples: int = field(
        default_factory=lambda: _env_int("ML_MIN_SAMPLES", 500))
    ml_min_days: float = field(
        default_factory=lambda: _env_float("ML_MIN_DAYS", 14.0))
    ml_min_class_samples: int = field(
        default_factory=lambda: _env_int("ML_MIN_CLASS_SAMPLES", 100))
    ml_model_kind: str = field(
        default_factory=lambda: _env_str("ML_MODEL_KIND", "auto"))
    ml_calibration: str = field(
        default_factory=lambda: _env_str("ML_CALIBRATION", "platt"))
    ml_walk_forward_folds: int = field(
        default_factory=lambda: _env_int("ML_WALK_FORWARD_FOLDS", 3))
    ml_threshold: float = field(
        default_factory=lambda: _env_float("ML_THRESHOLD", 0.6))

    # --- Paper trading (stage 7; simulated fills only, no network) ---
    # Enabled by PAPER_ENABLE=true OR TRADING_MODE=paper. Paper orders
    # are local ledger entries priced from collected market/book data;
    # there is no live-order client in this codebase and live mode is
    # blocked outright until a later, separately approved stage.
    paper_enable: bool = field(
        default_factory=lambda: _env_bool("PAPER_ENABLE", False))
    paper_account_id: str = field(
        default_factory=lambda: _env_str("PAPER_ACCOUNT_ID", "paper-main"))
    paper_starting_equity_usd: float = field(
        default_factory=lambda: _env_float(
            "PAPER_STARTING_EQUITY_USD", 10_000.0))
    # Fraction of requested qty filled per quote attempt. 1.0 = full
    # simulated fill; <1.0 exercises partial fills across later quotes.
    paper_fill_fraction: float = field(
        default_factory=lambda: _env_float("PAPER_FILL_FRACTION", 1.0))
    # Pending entry remainder expires after this many seconds
    # (0 = never). A partially filled entry then becomes terminal
    # 'partial'; an unfilled entry becomes 'cancelled'.
    paper_order_expiry_s: float = field(
        default_factory=lambda: _env_float("PAPER_ORDER_EXPIRY_S", 300.0))
    paper_kill_switch: bool = field(
        default_factory=lambda: _env_bool("PAPER_KILL_SWITCH", False))
    paper_flatten_on_kill: bool = field(
        default_factory=lambda: _env_bool(
            "PAPER_FLATTEN_ON_KILL", False))

    # --- Execution preparation (stage 8; OFFLINE ONLY) ---
    # Multi-gate live enablement design; EVERY gate defaults closed.
    # Even with all config gates open, live submission stays
    # impossible: strategy/execution.py has a code-level
    # PRIVATE_API_CONFIRMED=False flag (private LBank futures API is
    # UNCONFIRMED) and assert_safe_mode refuses live mode outright.
    # Key presence is a boolean only — secret values are never read
    # into settings, logged, or displayed.
    execution_ack_phrase: str = field(
        default_factory=lambda: _env_str("EXECUTION_ACK_PHRASE", ""))
    execution_max_capital_usd: float = field(
        default_factory=lambda: _env_float(
            "EXECUTION_MAX_CAPITAL_USD", 0.0))
    # Hard ceiling for the "small capital" gate; the configured cap
    # must be > 0 and <= this ceiling to count as open.
    execution_capital_cap_ceiling_usd: float = field(
        default_factory=lambda: _env_float(
            "EXECUTION_CAPITAL_CAP_CEILING_USD", 1000.0))
    execution_key_present: bool = field(
        default_factory=lambda: bool(
            os.environ.get("LBANK_API_KEY", "").strip())
        and bool(os.environ.get("LBANK_API_SECRET", "").strip()))
    execution_trade_only_confirmed: bool = field(
        default_factory=lambda: _env_bool(
            "EXECUTION_TRADE_ONLY_CONFIRMED", False))
    execution_fee_tier_confirmed: bool = field(
        default_factory=lambda: _env_bool(
            "EXECUTION_FEE_TIER_CONFIRMED", False))
    execution_kill_switch: bool = field(
        default_factory=lambda: _env_bool(
            "EXECUTION_KILL_SWITCH", False))

    # --- data quality (Stage 1 additions) ---
    # Decoupled loops: marketData is ONE bulk request every market_interval_s;
    # order-book requests run through the SAME global limiter
    # (min_request_interval_s) under the two-tier scheduler above. The book
    # budget must leave room for the market bulk call inside the global
    # sequential rate (validated below when pacing is enabled).
    market_interval_s: float = field(
        default_factory=lambda: _env_float("MARKET_INTERVAL_S", 10.0)
    )
    gap_multiplier: int = field(default_factory=lambda: _env_int("GAP_MULTIPLIER", 3))
    # book loop pauses this long after 5 consecutive empty/invalid books
    book_pause_s: float = field(default_factory=lambda: _env_float("BOOK_PAUSE_S", 300.0))
    # DEPRECATED (pre-S4.1): these used to raw-delete/downsample in the
    # collector without verified aggregates. They are now ignored by the
    # collector (a warning is logged if set); use retention.py instead.
    orderbook_retention_s: float = field(
        default_factory=lambda: _env_float("ORDERBOOK_RETENTION_S", 0.0)
    )
    retention_full_days: float = field(
        default_factory=lambda: _env_float("RETENTION_FULL_DAYS", 0.0)
    )

    # --- S4.1 continuous-data retention + aggregation ---
    # Raw recv rows kept this many days (protected event windows exempt,
    # kept raw indefinitely); 1m/5m aggregates kept indefinitely.
    # Pruning is explicit via retention.py (dry-run default) and only
    # after verified aggregate coverage — never automatic/silent.
    retention_raw_keep_days: float = field(
        default_factory=lambda: _env_float("RETENTION_RAW_KEEP_DAYS", 30.0))
    retention_event_pre_minutes: float = field(
        default_factory=lambda: _env_float(
            "RETENTION_EVENT_PRE_MINUTES", 30.0))
    retention_event_post_minutes: float = field(
        default_factory=lambda: _env_float(
            "RETENTION_EVENT_POST_MINUTES", 60.0))
    # Market sample gap above this flags an aggregate bar as gapped.
    retention_gap_threshold_s: float = field(
        default_factory=lambda: _env_float(
            "RETENTION_GAP_THRESHOLD_S", 30.0))
    # Sleep between aggregation chunks (CPU-friendliness vs collector).
    retention_aggregate_yield_s: float = field(
        default_factory=lambda: _env_float(
            "RETENTION_AGGREGATE_YIELD_S", 0.2))

    def __post_init__(self) -> None:
        def check(cond: bool, msg: str) -> None:
            if not cond:
                raise ValueError(f"invalid settings: {msg}")

        check(self.trading_mode in TRADING_MODES,
              f"TRADING_MODE={self.trading_mode!r} not in {TRADING_MODES}")
        check(self.min_request_interval_s >= 0,
              "MIN_REQUEST_INTERVAL_S must be >= 0")
        check(self.backoff_base_s >= 0, "BACKOFF_BASE_S must be >= 0")
        check(self.backoff_max_s >= self.backoff_base_s,
              "BACKOFF_MAX_S must be >= BACKOFF_BASE_S")
        check(0.0 <= self.backoff_jitter_frac <= 1.0,
              "BACKOFF_JITTER_FRAC must be in [0, 1]")
        check(self.circuit_breaker_threshold >= 1,
              "CIRCUIT_BREAKER_THRESHOLD must be >= 1")
        check(self.circuit_breaker_pause_s >= 0,
              "CIRCUIT_BREAKER_PAUSE_S must be >= 0")
        check(0 <= self.http_max_retries <= 10,
              "HTTP_MAX_RETRIES must be in [0, 10]")
        check(0 < self.http_timeout_s <= 120,
              "HTTP_TIMEOUT_S must be in (0, 120]")
        check(0 < self.http_connect_timeout_s <= 60,
              "HTTP_CONNECT_TIMEOUT_S must be in (0, 60]")
        check(0 <= self.http_client_recycle_after_failures <= 100,
              "HTTP_CLIENT_RECYCLE_AFTER_FAILURES must be in [0, 100]")
        check(0 < self.http_keepalive_expiry_s <= 3600,
              "HTTP_KEEPALIVE_EXPIRY_S must be in (0, 3600]")
        check(self.external_staleness_s > 0, "EXTERNAL_STALENESS_S must be > 0")
        check(self.external_poll_interval_s > 0,
              "EXTERNAL_POLL_INTERVAL_S must be > 0")
        check(self.external_mapping_refresh_s > 0,
              "EXTERNAL_MAPPING_REFRESH_S must be > 0")
        check(self.external_max_symbols >= 0,
              "EXTERNAL_MAX_SYMBOLS must be >= 0 (0 = no cap)")
        for part in self.category_overrides.split(","):
            part = part.strip()
            if not part:
                continue
            base, sep, cat = part.partition("=")
            check(bool(sep) and bool(base.strip())
                  and cat.strip().lower() in ("crypto", "stock", "commodity"),
                  f"CATEGORY_OVERRIDES entry {part!r} must look like "
                  "BASE=crypto|stock|commodity")
        check(self.bybit_rate_limit_s >= 0, "BYBIT_RATE_LIMIT_S must be >= 0")
        check(self.binance_rate_limit_s >= 0, "BINANCE_RATE_LIMIT_S must be >= 0")
        check(0.0 < self.mapping_price_tolerance < 1.0,
              "MAPPING_PRICE_TOLERANCE must be in (0, 1)")
        check(self.divergence_threshold >= 0, "DIVERGENCE_THRESHOLD must be >= 0")
        check(self.divergence_sustain_s >= 0, "DIVERGENCE_SUSTAIN_S must be >= 0")
        check(self.deep_book_symbols >= 1, "DEEP_BOOK_SYMBOLS must be >= 1")
        check(self.hot_book_symbols >= 0,
              "HOT_BOOK_SYMBOLS must be >= 0 (0 disables the hot tier)")
        check(self.book_request_budget_rps > 0,
              "BOOK_REQUEST_BUDGET_RPS must be > 0")
        check(0.0 < self.hot_book_budget_share < 1.0,
              "HOT_BOOK_BUDGET_SHARE must be in (0, 1)")
        check(self.book_stale_after_s > 0, "BOOK_STALE_AFTER_S must be > 0")
        check(self.symbol_refresh_interval_s > 0,
              "SYMBOL_REFRESH_INTERVAL_S must be > 0")
        check(self.orderbook_depth >= 1, "ORDERBOOK_DEPTH must be >= 1")
        check(self.market_interval_s > 0, "MARKET_INTERVAL_S must be > 0")
        if self.min_request_interval_s > 0:
            global_rate = 1.0 / self.min_request_interval_s
            market_share = 1.0 / self.market_interval_s
            check(self.book_request_budget_rps + market_share
                  <= global_rate + 1e-9,
                  "BOOK_REQUEST_BUDGET_RPS + 1/MARKET_INTERVAL_S must fit "
                  "inside the global 1/MIN_REQUEST_INTERVAL_S request rate")
        check(self.gap_multiplier >= 1, "GAP_MULTIPLIER must be >= 1")
        check(self.book_pause_s >= 0, "BOOK_PAUSE_S must be >= 0")
        check(self.shadow_warmup_samples >= 5,
              "SHADOW_WARMUP_SAMPLES must be >= 5")
        check(self.shadow_window_samples >= self.shadow_warmup_samples,
              "SHADOW_WINDOW_SAMPLES must be >= SHADOW_WARMUP_SAMPLES")
        check(self.shadow_min_turnover_usd >= 0,
              "SHADOW_MIN_TURNOVER_USD must be >= 0")
        check(self.shadow_price_z_threshold > 0,
              "SHADOW_PRICE_Z_THRESHOLD must be > 0")
        check(self.shadow_volume_z_threshold >= 0,
              "SHADOW_VOLUME_Z_THRESHOLD must be >= 0")
        check(0 <= self.shadow_min_abs_return < 1,
              "SHADOW_MIN_ABS_RETURN must be in [0, 1)")
        check(self.shadow_max_gap_s > 0, "SHADOW_MAX_GAP_S must be > 0")
        check(self.shadow_cooldown_s >= 0, "SHADOW_COOLDOWN_S must be >= 0")
        check(self.shadow_timeout_s > 0, "SHADOW_TIMEOUT_S must be > 0")
        check(self.shadow_equity_usd > 0, "SHADOW_EQUITY_USD must be > 0")
        check(0 < self.shadow_risk_pct <= 0.05,
              "SHADOW_RISK_PCT must be in (0, 0.05]")
        check(0 < self.shadow_max_leverage <= 3.0,
              "SHADOW_MAX_LEVERAGE must be in (0, 3] (owner hard cap)")
        check(1 <= self.shadow_max_positions <= 3,
              "SHADOW_MAX_POSITIONS must be in [1, 3] (owner cap)")
        check(1 <= self.shadow_max_category_positions
              <= self.shadow_max_positions,
              "SHADOW_MAX_CATEGORY_POSITIONS must be in "
              "[1, SHADOW_MAX_POSITIONS]")
        check(0 <= self.shadow_daily_loss_pct < 1,
              "SHADOW_DAILY_LOSS_PCT must be in [0, 1)")
        check(0 <= self.shadow_profit_target_pct < 1,
              "SHADOW_PROFIT_TARGET_PCT must be in [0, 1)")
        check(self.shadow_stop_vol_mult > 0,
              "SHADOW_STOP_VOL_MULT must be > 0")
        check(0 < self.shadow_min_stop_pct < 1,
              "SHADOW_MIN_STOP_PCT must be in (0, 1)")
        check(self.shadow_reward_risk > 0, "SHADOW_REWARD_RISK must be > 0")
        check(0 <= self.shadow_maker_fee_rate < 0.1,
              "SHADOW_MAKER_FEE_RATE must be in [0, 0.1)")
        check(0 <= self.shadow_taker_fee_rate < 0.1,
              "SHADOW_TAKER_FEE_RATE must be in [0, 0.1)")
        check(self.shadow_slippage_bps >= 0,
              "SHADOW_SLIPPAGE_BPS must be >= 0")
        check(self.shadow_pessimistic_spread_bps >= 0,
              "SHADOW_PESSIMISTIC_SPREAD_BPS must be >= 0")
        check(self.shadow_cost_buffer_mult >= 1.0,
              "SHADOW_COST_BUFFER_MULT must be >= 1")
        check(self.shadow_funding_mult >= 0,
              "SHADOW_FUNDING_MULT must be >= 0")
        check(self.backtest_min_trades >= 1,
              "BACKTEST_MIN_TRADES must be >= 1")
        check(self.backtest_embargo_s >= 0,
              "BACKTEST_EMBARGO_S must be >= 0")
        check(2 <= self.backtest_calibration_bins <= 50,
              "BACKTEST_CALIBRATION_BINS must be in [2, 50]")
        check(self.ml_min_samples >= 10,
              "ML_MIN_SAMPLES must be >= 10")
        check(self.ml_min_days > 0, "ML_MIN_DAYS must be > 0")
        check(self.ml_min_class_samples >= 5,
              "ML_MIN_CLASS_SAMPLES must be >= 5")
        check(self.ml_model_kind in ("auto", "logistic", "gbm"),
              "ML_MODEL_KIND must be auto|logistic|gbm")
        check(self.ml_calibration in ("platt", "isotonic"),
              "ML_CALIBRATION must be platt|isotonic")
        check(0 <= self.ml_walk_forward_folds <= 20,
              "ML_WALK_FORWARD_FOLDS must be in [0, 20]")
        check(0.0 < self.ml_threshold < 1.0,
              "ML_THRESHOLD must be in (0, 1)")
        check(bool(self.paper_account_id.strip())
              and all(ch.isalnum() or ch in "-_"
                      for ch in self.paper_account_id),
              "PAPER_ACCOUNT_ID must be non-empty [A-Za-z0-9_-]")
        check(self.paper_starting_equity_usd > 0,
              "PAPER_STARTING_EQUITY_USD must be > 0")
        check(0.0 < self.paper_fill_fraction <= 1.0,
              "PAPER_FILL_FRACTION must be in (0, 1]")
        check(self.paper_order_expiry_s >= 0,
              "PAPER_ORDER_EXPIRY_S must be >= 0 (0 = never)")
        check(self.execution_max_capital_usd >= 0,
              "EXECUTION_MAX_CAPITAL_USD must be >= 0 (0 = gate closed)")
        check(0 < self.execution_capital_cap_ceiling_usd <= 100_000,
              "EXECUTION_CAPITAL_CAP_CEILING_USD must be in (0, 100000]")
        check(self.orderbook_retention_s >= 0, "ORDERBOOK_RETENTION_S must be >= 0")
        check(self.retention_full_days >= 0, "RETENTION_FULL_DAYS must be >= 0")
        check(0 < self.retention_raw_keep_days <= 3650,
              "RETENTION_RAW_KEEP_DAYS must be in (0, 3650]")
        check(0 <= self.retention_event_pre_minutes <= 10080,
              "RETENTION_EVENT_PRE_MINUTES must be in [0, 10080]")
        check(0 <= self.retention_event_post_minutes <= 10080,
              "RETENTION_EVENT_POST_MINUTES must be in [0, 10080]")
        check(self.retention_gap_threshold_s > 0,
              "RETENTION_GAP_THRESHOLD_S must be > 0")
        check(0 <= self.retention_aggregate_yield_s <= 60,
              "RETENTION_AGGREGATE_YIELD_S must be in [0, 60]")

    @property
    def paper_enabled(self) -> bool:
        """Paper stage is on via PAPER_ENABLE or TRADING_MODE=paper."""
        return bool(self.paper_enable or self.trading_mode == "paper")

    def assert_safe_mode(self) -> None:
        # Stage 8 is execution PREPARATION only (offline mock/paper
        # adapters). There is deliberately NO live-order client to
        # construct: live mode/flags are blocked outright, not
        # merely gated, until LBank confirms the private futures
        # API in writing and a separately reviewed change flips the
        # code-level PRIVATE_API_CONFIRMED flag.
        if self.trading_mode == "live" or self.live_trading \
                or self.live_ack:
            raise RuntimeError(
                "Live trading is blocked: private LBank futures API is "
                "UNCONFIRMED and no live execution exists (stage 8 is "
                "offline preparation only). Refusing to run "
                "with TRADING_MODE=live or LIVE_TRADING/LIVE_TRADING_ACK."
            )


def get_settings() -> Settings:
    return Settings()
