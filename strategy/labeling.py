"""Offline signal labeling factory + depth-walking cost model (Stage 1
of the 2026-12-30 improvement plan; consensus of Claude/Gemini/Grok/
DeepSeek).

Why: only risk-approved signals that got a shadow position ever
produced a closed outcome (43 of ~70k signals after 3.2 days), so
calibration/ML were starved and the sample was selection-biased by the
3-position cap and risk vetoes. This module labels **every** shadow
signal — approved, vetoed and cost-rejected alike — offline, from the
already-collected market/order-book data, without touching the live
collector, ``signals``/``signal_outcomes`` or paper tables.

Rules (honest by construction):
- Entry is the first market snapshot received strictly after the
  signal's decision timestamp (no look-ahead; recv-stamped rows only).
- Each horizon (default 1/5/15/60 min) gets its own label row:
  net return, MFE/MAE and a TP/SL/timeout outcome using the signal's
  own stop/target distances, SL-first when one snapshot range touches
  both (same pessimistic rule as the shadow engine).
- A data gap inside the horizon makes the label ``unknown`` (reason
  counted), never interpolated. A horizon that has not fully elapsed
  in the dataset is ``pending`` — distinct from unknown.
- Costs are modeled conservatively and stored decomposed:
  ``net = gross - slippage_estimate - fee_paid - funding_paid``
  (all as fractions of entry notional). When a fresh order book is
  available the fill walks its depth levels (VWAP); insufficient
  visible depth means ``unfilled``, never a forced fill. Without a
  fresh book the fill falls back to a pessimistic half-spread and is
  flagged via ``cost_quality``.
- Losers, vetoed and cost-rejected signals are labeled and reported
  exactly like winners. Nothing is cherry-picked or overwritten:
  labels live in their own DB (``signal_labels``), keyed by
  (signal_id, horizon_min, label_version); re-runs are idempotent and
  only ``pending`` rows are re-evaluated.

Caveats: book level volumes are assumed to be base-asset quantities
(unverified units, same assumption as book analytics); fee rates are
the unconfirmed shadow defaults; funding is pro-rated from the entry
snapshot's rate; intra-snapshot path is unknown, so TP/SL detection
uses snapshot last prices only (no high/low exists in the data).
"""
from __future__ import annotations

import bisect
import hashlib
import json
import sqlite3
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

LABEL_VERSION = "label-v1"
DEFAULT_HORIZONS_MIN = (1, 5, 15, 60)

STATUS_LABELED = "labeled"
STATUS_UNKNOWN = "unknown"
STATUS_PENDING = "pending"
STATUS_UNFILLED = "unfilled"
_FINAL_STATUSES = (STATUS_LABELED, STATUS_UNKNOWN, STATUS_UNFILLED)


@dataclass
class LabelConfig:
    horizons_min: tuple[int, ...] = DEFAULT_HORIZONS_MIN
    # Notional used to size the depth walk. Labels are returns, so this
    # only affects how deep into the book the modeled fill walks.
    notional_usd: float = 1000.0
    taker_fee_rate: float = 0.0006       # unconfirmed shadow default
    slippage_bps: float = 2.0            # adverse, on top of book/spread
    pessimistic_spread_bps: float = 10.0  # fallback when no fresh book
    funding_mult: float = 1.0
    gap_threshold_s: float = 30.0        # market polls are ~10s
    exit_tolerance_s: float = 20.0       # last snapshot may lag horizon
    book_max_age_s: float = 90.0
    label_version: str = LABEL_VERSION

    def as_dict(self) -> dict:
        return {
            "horizons_min": list(self.horizons_min),
            "notional_usd": self.notional_usd,
            "taker_fee_rate": self.taker_fee_rate,
            "slippage_bps": self.slippage_bps,
            "pessimistic_spread_bps": self.pessimistic_spread_bps,
            "funding_mult": self.funding_mult,
            "gap_threshold_s": self.gap_threshold_s,
            "exit_tolerance_s": self.exit_tolerance_s,
            "book_max_age_s": self.book_max_age_s,
            "label_version": self.label_version,
        }

    def config_hash(self) -> str:
        blob = json.dumps(self.as_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


@dataclass(frozen=True)
class MarketPoint:
    ts_ms: int                       # recv_ts
    last_price: float
    funding_rate: Optional[float] = None
    fee_interval_s: Optional[float] = None


@dataclass(frozen=True)
class BookPoint:
    ts_ms: int                       # recv_ts
    bids: tuple[tuple[float, float], ...] = ()   # (price, volume)
    asks: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class Fill:
    vwap: Optional[float]            # None when unfilled
    filled_qty: float
    requested_qty: float
    unfilled: bool
    levels_used: int = 0
    best_price: Optional[float] = None


def walk_book(levels: Sequence[tuple[float, float]], side: str,
              qty: float) -> Fill:
    """Walk book depth for a market order of ``qty`` base units.

    ``side='buy'`` consumes asks ascending, ``side='sell'`` consumes
    bids descending. Insufficient visible depth returns
    ``unfilled=True`` with ``vwap=None`` — the fill is never forced
    beyond what the book showed.
    """
    if qty <= 0:
        return Fill(None, 0.0, qty, True)
    usable = [(p, v) for p, v in levels if p > 0 and v > 0]
    usable.sort(key=lambda lv: lv[0], reverse=(side == "sell"))
    remaining = qty
    cost = 0.0
    used = 0
    for price, volume in usable:
        take = min(volume, remaining)
        cost += take * price
        remaining -= take
        used += 1
        if remaining <= 1e-12:
            break
    filled = qty - remaining
    if remaining > 1e-12:
        return Fill(None, filled, qty, True, used,
                    usable[0][0] if usable else None)
    return Fill(cost / qty, filled, qty, False, used,
                usable[0][0] if usable else None)


def parse_book_payload(payload: Optional[str]) -> tuple[
        tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
    """Parse stored ``{"bids": [[price, volume, orders], ...]}``."""
    try:
        data = json.loads(payload or "{}")
    except (TypeError, ValueError):
        return (), ()

    def levels(side: object) -> tuple[tuple[float, float], ...]:
        out = []
        for lv in side if isinstance(side, list) else []:
            if isinstance(lv, (list, tuple)) and len(lv) >= 2:
                try:
                    price, volume = float(lv[0]), float(lv[1])
                except (TypeError, ValueError):
                    continue
                if price > 0 and volume > 0:
                    out.append((price, volume))
        return tuple(out)

    return levels(data.get("bids")), levels(data.get("asks"))


def feature_snapshot_ref(features_json: Optional[str]) -> tuple[str, str]:
    """(hash, schema_version) for a stored feature snapshot.

    Hash is over the exact stored JSON (stable reference); schema
    version is derived from the sorted key set, so a changed feature
    set is visible without a registry.
    """
    if not features_json:
        return "", "fs-none"
    digest = hashlib.sha256(features_json.encode()).hexdigest()
    try:
        keys = sorted(json.loads(features_json).keys())
    except (TypeError, ValueError, AttributeError):
        return digest, "fs-unparseable"
    schema = "fs-" + hashlib.sha256(
        ",".join(keys).encode()).hexdigest()[:12]
    return digest, schema


def btc_context(market: Sequence[MarketPoint], market_ts: Sequence[int],
                decision_ts: int) -> tuple[Optional[float],
                                            Optional[float]]:
    """BTC return (15m) and per-step vol (60m) in bps, pre-decision.

    Uses only snapshots received at/before ``decision_ts``.
    """
    idx = bisect.bisect_right(market_ts, decision_ts) - 1
    if idx < 1:
        return None, None
    last = market[idx]
    ret_bps = None
    j = bisect.bisect_right(market_ts, decision_ts - 900_000) - 1
    if j >= 0 and market[j].last_price > 0:
        ret_bps = (last.last_price / market[j].last_price - 1.0) * 10_000
    start = bisect.bisect_left(market_ts, decision_ts - 3_600_000)
    rets = [market[k].last_price / market[k - 1].last_price - 1.0
            for k in range(max(start, 1), idx + 1)
            if market[k - 1].last_price > 0]
    vol_bps = (statistics.pstdev(rets) * 10_000
               if len(rets) >= 10 else None)
    return ret_bps, vol_bps


@dataclass
class SignalLabel:
    signal_id: str
    symbol: str
    hypothesis: str
    direction: str
    signal_status: str
    horizon_min: int
    decision_ts: int
    status: str = STATUS_PENDING
    reason: str = ""
    entry_ts: Optional[int] = None
    entry_ref_price: Optional[float] = None
    entry_fill_price: Optional[float] = None
    exit_ts: Optional[int] = None
    exit_ref_price: Optional[float] = None
    exit_fill_price: Optional[float] = None
    outcome: Optional[str] = None     # take_profit|stop_loss|timeout
    gross_return: Optional[float] = None
    fee_paid: Optional[float] = None
    slippage_estimate: Optional[float] = None
    funding_paid: Optional[float] = None
    net_return: Optional[float] = None
    mfe: Optional[float] = None
    mae: Optional[float] = None
    cost_quality: Optional[str] = None  # book_depth|pessimistic_spread|mixed
    entry_unfilled: bool = False
    exit_unfilled: bool = False
    max_gap_s: Optional[float] = None
    label_version: str = LABEL_VERSION
    config_hash: str = ""
    labeled_ts: int = 0
    # --- ML-analysis-friendly fields (all direction-normalized) ---
    category: str = ""
    # Stable reference to the decision-time feature snapshot stored on
    # the signal row; join back to signals.features_json by signal_id.
    feature_snapshot_hash: str = ""
    feature_schema_version: str = ""
    liquidity_tier: str = "unassigned"  # placeholder; Stage 4 assigns
    net_return_bps: Optional[float] = None
    gross_return_bps: Optional[float] = None
    fee_bps: Optional[float] = None
    slippage_bps_cost: Optional[float] = None
    funding_bps: Optional[float] = None
    mfe_bps: Optional[float] = None
    mae_bps: Optional[float] = None
    r_multiple: Optional[float] = None  # net_return / stop_distance
    time_to_exit_s: Optional[float] = None
    time_to_tp_s: Optional[float] = None
    time_to_sl_s: Optional[float] = None
    gap_flag: bool = False
    unknown_flag: bool = False
    # When this label became knowable (exit ts; horizon end for
    # unknown; NULL while pending). Use for purged/embargoed splits —
    # never train on a label before this timestamp.
    label_known_ts: Optional[int] = None
    # Market context at decision time (from collected BTCUSDT series;
    # strictly pre-decision data, so no leakage).
    btc_ret_15m_bps: Optional[float] = None
    btc_vol_60m_bps: Optional[float] = None


def _fill_price(ref_price: float, direction: str, entering: bool,
                book: Optional[BookPoint], qty: float,
                config: LabelConfig) -> tuple[Optional[float], bool, str]:
    """Modeled fill price. Returns (price, unfilled, quality).

    Buy side = long entry / short exit; sell side = the opposite.
    Adverse slippage bps are applied on top of the book VWAP or the
    pessimistic half-spread fallback.
    """
    sign = 1.0 if direction == "long" else -1.0
    buying = (direction == "long") == entering
    slip = config.slippage_bps / 10_000.0
    adverse = 1.0 + slip if buying else 1.0 - slip
    if book is not None:
        levels = book.asks if buying else book.bids
        fill = walk_book(levels, "buy" if buying else "sell", qty)
        if fill.unfilled or fill.vwap is None:
            return None, True, "book_depth"
        return fill.vwap * adverse, False, "book_depth"
    half = config.pessimistic_spread_bps / 2.0 / 10_000.0
    raw = ref_price * (1.0 + half if buying else 1.0 - half)
    return raw * adverse, False, "pessimistic_spread"


def _book_at(books: Sequence[BookPoint], book_ts: Sequence[int],
             ts_ms: int, max_age_s: float) -> Optional[BookPoint]:
    """Latest book received at/before ``ts_ms`` within max age."""
    idx = bisect.bisect_right(book_ts, ts_ms) - 1
    if idx < 0:
        return None
    book = books[idx]
    if ts_ms - book.ts_ms > max_age_s * 1000:
        return None
    return book


def _finalize(lab: SignalLabel, stop_dist: Optional[float],
              gap_threshold_s: float) -> SignalLabel:
    """Derive ML-friendly fields (bps, R, times, flags, known-ts)."""
    def bps(value: Optional[float]) -> Optional[float]:
        return value * 10_000 if value is not None else None

    lab.net_return_bps = bps(lab.net_return)
    lab.gross_return_bps = bps(lab.gross_return)
    lab.fee_bps = bps(lab.fee_paid)
    lab.slippage_bps_cost = bps(lab.slippage_estimate)
    lab.funding_bps = bps(lab.funding_paid)
    lab.mfe_bps = bps(lab.mfe)
    lab.mae_bps = bps(lab.mae)
    if lab.net_return is not None and stop_dist:
        lab.r_multiple = lab.net_return / float(stop_dist)
    if lab.entry_ts is not None and lab.exit_ts is not None:
        lab.time_to_exit_s = (lab.exit_ts - lab.entry_ts) / 1000.0
        if lab.outcome == "take_profit":
            lab.time_to_tp_s = lab.time_to_exit_s
        elif lab.outcome == "stop_loss":
            lab.time_to_sl_s = lab.time_to_exit_s
    lab.gap_flag = lab.reason in ("gap_in_horizon", "entry_gap") or (
        lab.max_gap_s is not None and lab.max_gap_s > gap_threshold_s)
    lab.unknown_flag = lab.status == STATUS_UNKNOWN
    if lab.status in (STATUS_LABELED, STATUS_UNFILLED):
        lab.label_known_ts = lab.exit_ts
    elif lab.status == STATUS_UNKNOWN:
        base_ts = lab.entry_ts or lab.decision_ts
        lab.label_known_ts = base_ts + lab.horizon_min * 60_000
    else:
        lab.label_known_ts = None
    return lab


def label_signal(signal: dict, market: Sequence[MarketPoint],
                 market_ts: Sequence[int], books: Sequence[BookPoint],
                 book_ts: Sequence[int], dataset_end_ms: int,
                 config: LabelConfig,
                 context: Optional[tuple[Optional[float],
                                         Optional[float]]] = None
                 ) -> list[SignalLabel]:
    """Label one signal at every configured horizon.

    ``market``/``books`` are the symbol's recv-stamped series sorted by
    ts; ``dataset_end_ms`` is the newest market recv_ts in the whole
    dataset (decides pending vs unknown).
    """
    sign = 1.0 if signal["direction"] == "long" else -1.0
    decision_ts = int(signal["decision_ts"])
    feat_hash, feat_schema = feature_snapshot_ref(
        signal.get("features_json"))
    base = dict(signal_id=signal["signal_id"], symbol=signal["symbol"],
                hypothesis=signal.get("hypothesis") or "",
                direction=signal["direction"],
                signal_status=signal.get("status") or "",
                decision_ts=decision_ts,
                label_version=config.label_version,
                config_hash=config.config_hash(),
                labeled_ts=int(time.time() * 1000),
                category=signal.get("category") or "",
                feature_snapshot_hash=feat_hash,
                feature_schema_version=feat_schema,
                btc_ret_15m_bps=context[0] if context else None,
                btc_vol_60m_bps=context[1] if context else None)
    labels = [SignalLabel(horizon_min=h, **base)
              for h in config.horizons_min]

    entry_idx = bisect.bisect_right(market_ts, decision_ts)
    if entry_idx >= len(market):
        for lab in labels:
            if decision_ts + lab.horizon_min * 60_000 <= dataset_end_ms:
                lab.status, lab.reason = STATUS_UNKNOWN, "no_entry_snapshot"
            else:
                lab.status, lab.reason = STATUS_PENDING, "awaiting_entry"
        return [_finalize(l, signal.get('stop_distance_pct'),
                          config.gap_threshold_s) for l in labels]
    entry = market[entry_idx]
    if entry.last_price <= 0:
        for lab in labels:
            lab.status, lab.reason = STATUS_UNKNOWN, "bad_entry_price"
        return [_finalize(l, signal.get('stop_distance_pct'),
                          config.gap_threshold_s) for l in labels]
    entry_delay_s = (entry.ts_ms - decision_ts) / 1000.0
    if entry_delay_s > config.gap_threshold_s:
        for lab in labels:
            lab.entry_ts = entry.ts_ms
            lab.status, lab.reason = STATUS_UNKNOWN, "entry_gap"
            lab.max_gap_s = entry_delay_s
        return [_finalize(l, signal.get('stop_distance_pct'),
                          config.gap_threshold_s) for l in labels]

    qty = config.notional_usd / entry.last_price
    entry_book = _book_at(books, book_ts, entry.ts_ms,
                          config.book_max_age_s)
    entry_fill, entry_unfilled, entry_quality = _fill_price(
        entry.last_price, signal["direction"], True, entry_book, qty,
        config)
    stop_dist = signal.get("stop_distance_pct")
    target_dist = signal.get("target_distance_pct")
    stop_price = take_price = None
    if entry_fill is not None and stop_dist:
        stop_price = entry_fill * (1.0 - sign * float(stop_dist))
    if entry_fill is not None and target_dist:
        take_price = entry_fill * (1.0 + sign * float(target_dist))

    for lab in labels:
        lab.entry_ts = entry.ts_ms
        lab.entry_ref_price = entry.last_price
        lab.entry_fill_price = entry_fill
        lab.entry_unfilled = entry_unfilled
        horizon_end = entry.ts_ms + lab.horizon_min * 60_000
        end_idx = bisect.bisect_right(market_ts, horizon_end)
        path = market[entry_idx + 1:end_idx]

        # Walk the path once: gaps, MFE/MAE, first TP/SL touch.
        max_gap_s = 0.0
        prev_ts = entry.ts_ms
        mfe = mae = 0.0
        outcome = None
        exit_point: Optional[MarketPoint] = None
        exit_ref: Optional[float] = None
        gap_hit = False
        for point in path:
            gap_s = (point.ts_ms - prev_ts) / 1000.0
            max_gap_s = max(max_gap_s, gap_s)
            if gap_s > config.gap_threshold_s:
                gap_hit = True
                break
            prev_ts = point.ts_ms
            move = sign * (point.last_price - entry.last_price) \
                / entry.last_price
            mfe = max(mfe, move)
            mae = min(mae, move)
            # SL first: a snapshot at/through the stop closes as a
            # loss even if it also passed the target (path unknown).
            if stop_price is not None and sign * (
                    point.last_price - stop_price) <= 0:
                outcome, exit_point, exit_ref = \
                    "stop_loss", point, stop_price
                break
            if take_price is not None and sign * (
                    point.last_price - take_price) >= 0:
                outcome, exit_point, exit_ref = \
                    "take_profit", point, take_price
                break
        lab.max_gap_s = max_gap_s
        lab.mfe, lab.mae = mfe, mae

        if gap_hit:
            lab.status, lab.reason = STATUS_UNKNOWN, "gap_in_horizon"
            continue
        if outcome is None:
            # Timeout exit needs a snapshot near the horizon end.
            if not path or horizon_end - path[-1].ts_ms > \
                    config.exit_tolerance_s * 1000:
                if horizon_end <= dataset_end_ms:
                    lab.status = STATUS_UNKNOWN
                    lab.reason = "missing_exit_snapshot"
                else:
                    lab.status = STATUS_PENDING
                    lab.reason = "horizon_not_elapsed"
                continue
            outcome = "timeout"
            exit_point = path[-1]
            exit_ref = exit_point.last_price
        lab.outcome = outcome
        lab.exit_ts = exit_point.ts_ms
        lab.exit_ref_price = exit_ref

        if entry_unfilled or entry_fill is None:
            lab.status, lab.reason = STATUS_UNFILLED, "entry_unfilled"
            lab.cost_quality = entry_quality
            continue
        exit_book = _book_at(books, book_ts, exit_point.ts_ms,
                             config.book_max_age_s)
        exit_fill, exit_unfilled, exit_quality = _fill_price(
            exit_ref, signal["direction"], False, exit_book, qty, config)
        lab.exit_unfilled = exit_unfilled
        lab.cost_quality = entry_quality if entry_quality == exit_quality \
            else "mixed"
        if exit_unfilled or exit_fill is None:
            lab.status, lab.reason = STATUS_UNFILLED, "exit_unfilled"
            continue
        lab.exit_fill_price = exit_fill

        gross = sign * (exit_ref - entry.last_price) / entry.last_price
        slippage = (sign * (entry_fill - entry.last_price)
                    + sign * (exit_ref - exit_fill)) / entry.last_price
        fee = config.taker_fee_rate * (
            1.0 + exit_fill / entry_fill)
        interval = entry.fee_interval_s or 28_800.0
        held_frac = max(0.0, (exit_point.ts_ms - entry.ts_ms)
                        / 1000.0) / interval
        funding = sign * (entry.funding_rate or 0.0) \
            * config.funding_mult * held_frac
        lab.gross_return = gross
        lab.slippage_estimate = slippage
        lab.fee_paid = fee
        lab.funding_paid = funding
        lab.net_return = gross - slippage - fee - funding
        lab.status, lab.reason = STATUS_LABELED, outcome
    return [_finalize(l, signal.get('stop_distance_pct'),
                      config.gap_threshold_s) for l in labels]


# ---------------------------------------------------------------- DB layer

_LABELS_SCHEMA = """
CREATE TABLE IF NOT EXISTS signal_labels (
    signal_id TEXT, symbol TEXT, hypothesis TEXT, direction TEXT,
    signal_status TEXT, horizon_min INTEGER, decision_ts INTEGER,
    status TEXT, reason TEXT,
    entry_ts INTEGER, entry_ref_price REAL, entry_fill_price REAL,
    exit_ts INTEGER, exit_ref_price REAL, exit_fill_price REAL,
    outcome TEXT, gross_return REAL, fee_paid REAL,
    slippage_estimate REAL, funding_paid REAL, net_return REAL,
    mfe REAL, mae REAL, cost_quality TEXT,
    entry_unfilled INTEGER, exit_unfilled INTEGER, max_gap_s REAL,
    label_version TEXT, config_hash TEXT, labeled_ts INTEGER,
    category TEXT, feature_snapshot_hash TEXT,
    feature_schema_version TEXT, liquidity_tier TEXT,
    net_return_bps REAL, gross_return_bps REAL, fee_bps REAL,
    slippage_bps_cost REAL, funding_bps REAL, mfe_bps REAL,
    mae_bps REAL, r_multiple REAL, time_to_exit_s REAL,
    time_to_tp_s REAL, time_to_sl_s REAL, gap_flag INTEGER,
    unknown_flag INTEGER, label_known_ts INTEGER,
    btc_ret_15m_bps REAL, btc_vol_60m_bps REAL,
    PRIMARY KEY (signal_id, horizon_min, label_version)
);
CREATE INDEX IF NOT EXISTS idx_signal_labels_status
    ON signal_labels(status, horizon_min);
CREATE INDEX IF NOT EXISTS idx_signal_labels_symbol
    ON signal_labels(symbol, decision_ts);
CREATE TABLE IF NOT EXISTS label_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT, started_ts INTEGER,
    finished_ts INTEGER, config_json TEXT, config_hash TEXT,
    summary_json TEXT
);
"""

_LABEL_COLUMNS = (
    "signal_id", "symbol", "hypothesis", "direction", "signal_status",
    "horizon_min", "decision_ts", "status", "reason", "entry_ts",
    "entry_ref_price", "entry_fill_price", "exit_ts", "exit_ref_price",
    "exit_fill_price", "outcome", "gross_return", "fee_paid",
    "slippage_estimate", "funding_paid", "net_return", "mfe", "mae",
    "cost_quality", "entry_unfilled", "exit_unfilled", "max_gap_s",
    "label_version", "config_hash", "labeled_ts", "category",
    "feature_snapshot_hash", "feature_schema_version", "liquidity_tier",
    "net_return_bps", "gross_return_bps", "fee_bps",
    "slippage_bps_cost", "funding_bps", "mfe_bps", "mae_bps",
    "r_multiple", "time_to_exit_s", "time_to_tp_s", "time_to_sl_s",
    "gap_flag", "unknown_flag", "label_known_ts", "btc_ret_15m_bps",
    "btc_vol_60m_bps")

# One row per signal-horizon, ML-ready: identifiers + decision-time
# context + label. No post-decision feature columns; label_known_ts
# is included so purged splits can drop overlapping labels.
_ML_VIEW_COLUMNS = (
    "signal_id", "symbol", "category", "liquidity_tier", "hypothesis",
    "direction", "signal_status", "decision_ts", "horizon_min",
    "label_version", "feature_snapshot_hash", "feature_schema_version",
    "btc_ret_15m_bps", "btc_vol_60m_bps", "status", "reason",
    "outcome", "net_return_bps", "gross_return_bps", "fee_bps",
    "slippage_bps_cost", "funding_bps", "mfe_bps", "mae_bps",
    "r_multiple", "time_to_exit_s", "time_to_tp_s", "time_to_sl_s",
    "cost_quality", "entry_unfilled", "exit_unfilled", "gap_flag",
    "unknown_flag", "max_gap_s", "label_known_ts")

_COLUMN_TYPES = {"category": "TEXT", "feature_snapshot_hash": "TEXT",
                 "feature_schema_version": "TEXT",
                 "liquidity_tier": "TEXT", "gap_flag": "INTEGER",
                 "unknown_flag": "INTEGER", "label_known_ts": "INTEGER"}


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_LABELS_SCHEMA)
    existing = {r[1] for r in conn.execute(
        "PRAGMA table_info(signal_labels)")}
    for column in _LABEL_COLUMNS:
        if column not in existing:
            conn.execute(
                f"ALTER TABLE signal_labels ADD COLUMN {column} "
                f"{_COLUMN_TYPES.get(column, 'REAL')}")
    conn.execute("DROP VIEW IF EXISTS ml_signal_labels")
    conn.execute(
        "CREATE VIEW ml_signal_labels AS SELECT "
        + ",".join(_ML_VIEW_COLUMNS) + " FROM signal_labels")
    conn.commit()


def _open_readonly(path: Path | str) -> sqlite3.Connection:
    uri = f"file:{Path(path).resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only=ON")
    conn.row_factory = sqlite3.Row
    return conn


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return any(r[1] == column for r in
               conn.execute(f"PRAGMA table_info({table})"))


def run_labeling(signals_db: Path | str, bot_db: Path | str,
                 labels_db: Path | str, config: LabelConfig,
                 limit: Optional[int] = None, force: bool = False,
                 symbols: Optional[Iterable[str]] = None) -> dict:
    """Label all signals; sources opened read-only, labels separate.

    Idempotent: final labels (labeled/unknown/unfilled) for the same
    label_version are kept; pending rows are re-evaluated and replaced.
    ``force`` re-labels everything. Returns the run summary dict.
    """
    started = int(time.time() * 1000)
    sig_conn = _open_readonly(signals_db)
    bot_conn = _open_readonly(bot_db)
    Path(labels_db).parent.mkdir(parents=True, exist_ok=True)
    out = sqlite3.connect(str(labels_db))
    out.execute("PRAGMA journal_mode=WAL")
    _ensure_schema(out)
    try:
        dataset_end = bot_conn.execute(
            "SELECT MAX(recv_ts) FROM lbank_market "
            "WHERE ts_quality='recv'").fetchone()[0] or 0

        done: set[tuple[str, int]] = set()
        if not force:
            done = {(r[0], r[1]) for r in out.execute(
                "SELECT signal_id, horizon_min FROM signal_labels "
                "WHERE label_version=? AND status IN (?,?,?)",
                (config.label_version, *_FINAL_STATUSES))}

        query = ("SELECT signal_id, symbol, category, hypothesis, "
                 "direction, decision_ts, status, stop_distance_pct, "
                 "target_distance_pct, features_json FROM signals")
        params: list = []
        if symbols:
            marks = ",".join("?" * len(list(symbols)))
            query += f" WHERE symbol IN ({marks})"
            params = list(symbols)
        query += " ORDER BY symbol, decision_ts"
        if limit:
            query += " LIMIT ?"
            params.append(int(limit))
        signals = [dict(r) for r in sig_conn.execute(query, params)]

        by_symbol: dict[str, list[dict]] = {}
        for sig in signals:
            by_symbol.setdefault(sig["symbol"], []).append(sig)

        btc_market = [MarketPoint(int(r[0]), float(r[1]))
                      for r in bot_conn.execute(
                          "SELECT recv_ts, last_price FROM lbank_market "
                          "WHERE symbol='BTCUSDT' AND ts_quality='recv' "
                          "AND recv_ts IS NOT NULL AND last_price > 0 "
                          "ORDER BY recv_ts")]
        btc_ts = [p.ts_ms for p in btc_market]

        counts: dict[str, int] = {}
        written = skipped = 0
        insert_sql = (
            f"INSERT OR REPLACE INTO signal_labels "
            f"({','.join(_LABEL_COLUMNS)}) "
            f"VALUES ({','.join('?' * len(_LABEL_COLUMNS))})")
        batch: list[tuple] = []

        def flush() -> None:
            nonlocal batch
            if batch:
                out.executemany(insert_sql, batch)
                out.commit()
                batch = []

        for symbol, sigs in by_symbol.items():
            market = [MarketPoint(int(r[0]), float(r[1]), r[2], r[3])
                      for r in bot_conn.execute(
                          "SELECT recv_ts, last_price, funding_rate, "
                          "fee_interval_s FROM lbank_market "
                          "WHERE symbol=? AND ts_quality='recv' "
                          "AND recv_ts IS NOT NULL AND last_price > 0 "
                          "ORDER BY recv_ts", (symbol,))]
            market_ts = [p.ts_ms for p in market]
            books: list[BookPoint] = []
            if _has_column(bot_conn, "lbank_orderbook", "recv_ts"):
                for ts, payload in bot_conn.execute(
                        "SELECT recv_ts, payload FROM lbank_orderbook "
                        "WHERE symbol=? AND is_valid=1 "
                        "AND ts_quality='recv' AND recv_ts IS NOT NULL "
                        "ORDER BY recv_ts", (symbol,)):
                    bids, asks = parse_book_payload(payload)
                    if bids or asks:
                        books.append(BookPoint(int(ts), bids, asks))
            book_ts = [b.ts_ms for b in books]

            for sig in sigs:
                pending_horizons = [h for h in config.horizons_min
                                    if (sig["signal_id"], h) not in done]
                if not pending_horizons:
                    skipped += len(config.horizons_min)
                    continue
                sub = LabelConfig(
                    **{**config.as_dict(),
                       "horizons_min": tuple(pending_horizons)})
                context = btc_context(btc_market, btc_ts,
                                      int(sig["decision_ts"]))
                for lab in label_signal(sig, market, market_ts, books,
                                        book_ts, int(dataset_end), sub,
                                        context=context):
                    lab.config_hash = config.config_hash()
                    counts[lab.status] = counts.get(lab.status, 0) + 1
                    batch.append(tuple(
                        int(getattr(lab, c)) if c in
                        ("entry_unfilled", "exit_unfilled", "gap_flag",
                         "unknown_flag")
                        else getattr(lab, c) for c in _LABEL_COLUMNS))
                    written += 1
                skipped += len(config.horizons_min) - len(pending_horizons)
                if len(batch) >= 2000:
                    flush()
        flush()
        summary = summarize_labels(labels_db, config.label_version)
        summary.update({
            "run_written": written, "run_skipped_final": skipped,
            "run_status_counts": counts,
            "signals_seen": len(signals),
            "dataset_end_ms": int(dataset_end),
            "config": config.as_dict(),
            "config_hash": config.config_hash(),
        })
        out.execute(
            "INSERT INTO label_runs (started_ts, finished_ts, "
            "config_json, config_hash, summary_json) VALUES (?,?,?,?,?)",
            (started, int(time.time() * 1000),
             json.dumps(config.as_dict(), sort_keys=True),
             config.config_hash(),
             json.dumps(summary, sort_keys=True, default=str)))
        out.commit()
        return summary
    finally:
        sig_conn.close()
        bot_conn.close()
        out.close()


def summarize_labels(labels_db: Path | str,
                     label_version: str = LABEL_VERSION) -> dict:
    """Counts by status/reason/hypothesis + net stats (losers in)."""
    conn = _open_readonly(labels_db)
    try:
        def grouped(sql: str) -> dict:
            return {str(r[0]): r[1] for r in conn.execute(
                sql, (label_version,))}

        summary: dict = {
            "label_version": label_version,
            "total_labels": conn.execute(
                "SELECT COUNT(*) FROM signal_labels "
                "WHERE label_version=?", (label_version,)).fetchone()[0],
            "by_status": grouped(
                "SELECT status, COUNT(*) FROM signal_labels "
                "WHERE label_version=? GROUP BY status"),
            "by_reason": grouped(
                "SELECT reason, COUNT(*) FROM signal_labels "
                "WHERE label_version=? GROUP BY reason"),
            "by_signal_status": grouped(
                "SELECT signal_status, COUNT(*) FROM signal_labels "
                "WHERE label_version=? GROUP BY signal_status"),
            "by_cost_quality": grouped(
                "SELECT COALESCE(cost_quality,'none'), COUNT(*) "
                "FROM signal_labels WHERE label_version=? "
                "GROUP BY cost_quality"),
            "horizons": {},
        }
        for horizon, in conn.execute(
                "SELECT DISTINCT horizon_min FROM signal_labels "
                "WHERE label_version=? ORDER BY horizon_min",
                (label_version,)):
            rows = conn.execute(
                "SELECT net_return, gross_return, fee_paid, "
                "slippage_estimate, funding_paid, hypothesis, outcome "
                "FROM signal_labels WHERE label_version=? "
                "AND horizon_min=? AND status='labeled'",
                (label_version, horizon)).fetchall()
            nets = [r[0] for r in rows if r[0] is not None]
            entry: dict = {"labeled": len(rows)}
            if nets:
                wins = sum(1 for n in nets if n > 0)
                entry.update({
                    "median_net_return": statistics.median(nets),
                    "mean_net_return": statistics.fmean(nets),
                    "win_rate": wins / len(nets),
                    "median_gross_return": statistics.median(
                        [r[1] for r in rows]),
                    "median_fee_paid": statistics.median(
                        [r[2] for r in rows]),
                    "median_slippage_estimate": statistics.median(
                        [r[3] for r in rows]),
                    "median_funding_paid": statistics.median(
                        [r[4] for r in rows]),
                    "fee_share_of_gross_abs": (
                        sum(abs(r[2]) for r in rows)
                        / sum(abs(r[1]) for r in rows)
                        if sum(abs(r[1]) for r in rows) else None),
                    "by_hypothesis": {},
                    "by_outcome": {},
                })
                for hyp in sorted({r[5] for r in rows}):
                    sub = [r[0] for r in rows if r[5] == hyp]
                    entry["by_hypothesis"][hyp] = {
                        "n": len(sub),
                        "median_net_return": statistics.median(sub),
                        "win_rate": sum(1 for n in sub if n > 0) / len(sub),
                    }
                for outcome in sorted({r[6] for r in rows if r[6]}):
                    sub = [r[0] for r in rows if r[6] == outcome]
                    entry["by_outcome"][outcome] = {
                        "n": len(sub),
                        "median_net_return": statistics.median(sub),
                    }
            summary["horizons"][str(horizon)] = entry
        return summary
    finally:
        conn.close()


def export_labels(labels_db: Path | str, out_path: Path | str,
                  fmt: str = "csv",
                  label_version: str = LABEL_VERSION) -> dict:
    """Export ml_signal_labels (one row per signal-horizon).

    CSV always works (stdlib). Parquet is used only if pyarrow is
    already installed — it is not a project dependency.
    """
    conn = _open_readonly(labels_db)
    try:
        cursor = conn.execute(
            "SELECT * FROM ml_signal_labels WHERE label_version=? "
            "ORDER BY decision_ts, signal_id, horizon_min",
            (label_version,))
        columns = [d[0] for d in cursor.description]
        rows = cursor.fetchall()
    finally:
        conn.close()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "parquet export needs pyarrow (not installed); "
                "use --format csv") from exc
        table = pa.table({c: [r[i] for r in rows]
                          for i, c in enumerate(columns)})
        pq.write_table(table, out_path)
    elif fmt == "csv":
        import csv
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(columns)
            writer.writerows(rows)
    else:
        raise ValueError(f"unknown export format: {fmt}")
    return {"rows": len(rows), "columns": columns,
            "path": str(out_path), "format": fmt}
