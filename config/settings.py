"""Central configuration. All values overridable via environment / .env.

Defaults are conservative per owner mandate:
1 req/s sequential, backoff with jitter on 403/429/5xx,
circuit breaker pauses 5 min after 3 consecutive 403s.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(path: Path) -> None:
    """Tiny .env loader (no third-party dependency). Does not override real env."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_env_file(REPO_ROOT / ".env")


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except ValueError:
        return default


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

    # --- pacing (owner-mandated conservative defaults) ---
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

    # --- external reference layer (Bybit primary, Binance secondary) ---
    external_enable: bool = field(default_factory=lambda: _env_bool("EXTERNAL_ENABLE", False))
    external_staleness_s: float = field(
        default_factory=lambda: _env_float("EXTERNAL_STALENESS_S", 90.0)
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
    deep_book_symbols: int = field(default_factory=lambda: _env_int("DEEP_BOOK_SYMBOLS", 20))
    orderbook_depth: int = field(default_factory=lambda: _env_int("ORDERBOOK_DEPTH", 10))
    db_path: Path = field(default_factory=lambda: REPO_ROOT / "data" / "bot.db")

    # --- data quality (Stage 1 additions) ---
    # Decoupled loops: marketData is ONE bulk request every market_interval_s;
    # order-book requests run round-robin over top-N through the SAME global
    # limiter (min_request_interval_s), so books get
    # (1 - 1/(market_interval_s * rate)) of the budget and per-symbol cadence
    # is ~= deep_book_symbols / (rate - 1/market_interval_s).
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

    def assert_safe_mode(self) -> None:
        if self.trading_mode == "live" and not (self.live_trading and self.live_ack):
            raise RuntimeError(
                "Live trading requires LIVE_TRADING=true AND LIVE_TRADING_ACK=true "
                "(manual confirmation). Refusing to run in live mode."
            )


def get_settings() -> Settings:
    return Settings()
