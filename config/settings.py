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
    orderbook_retention_s: float = field(
        default_factory=lambda: _env_float("ORDERBOOK_RETENTION_S", 0.0)
    )  # 0 = raw-delete retention OFF
    retention_full_days: float = field(
        default_factory=lambda: _env_float("RETENTION_FULL_DAYS", 0.0)
    )  # 0 = downsample retention OFF; >0: tables older than N days are
    # downsampled to the last row per (symbol, minute)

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
        check(self.orderbook_retention_s >= 0, "ORDERBOOK_RETENTION_S must be >= 0")
        check(self.retention_full_days >= 0, "RETENTION_FULL_DAYS must be >= 0")

    def assert_safe_mode(self) -> None:
        if self.trading_mode == "live" and not (self.live_trading and self.live_ack):
            raise RuntimeError(
                "Live trading requires LIVE_TRADING=true AND LIVE_TRADING_ACK=true "
                "(manual confirmation). Refusing to run in live mode."
            )


def get_settings() -> Settings:
    return Settings()
