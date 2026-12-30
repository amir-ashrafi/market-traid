"""Persistent shadow-signal store (separate signals.db, S3).

Every signal is kept — approved, vetoed, cost-rejected, winning and
losing. Nothing is cherry-picked or deleted. Stage 7 paper trading
writes simulated ``orders``/``fills``/``paper_positions`` here; fills
are modeled from collected quotes, never sent to an exchange. PnL
ledger components (gross, fees, funding) sum to net PnL; slippage is
embedded in entry/exit prices, never double-counted.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Optional

from data.sqlite_lock import (commit_with_retry, retry_locked,
                              rollback_quietly)
from strategy.models import (RiskDecision, ShadowPosition, SignalCandidate,
                             SignalOutcome)

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, started_ts INTEGER, mode TEXT,
    config_json TEXT, note TEXT
);
CREATE TABLE IF NOT EXISTS signals (
    signal_id TEXT PRIMARY KEY, run_id TEXT, symbol TEXT, category TEXT,
    hypothesis TEXT, direction TEXT, decision_ts INTEGER,
    reference_price REAL, stop_distance_pct REAL, target_distance_pct REAL,
    rule_score REAL, probability REAL, mode TEXT, status TEXT,
    cost_estimate_pct REAL, expected_move_pct REAL,
    reason_codes TEXT, features_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_signals_symbol_ts ON signals(symbol, decision_ts);
CREATE TABLE IF NOT EXISTS risk_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, signal_id TEXT, ts INTEGER,
    verdict TEXT, reason_codes TEXT, qty REAL, notional_usd REAL,
    leverage REAL, risk_usd REAL
);
CREATE TABLE IF NOT EXISTS shadow_positions (
    position_id TEXT PRIMARY KEY, signal_id TEXT, run_id TEXT,
    symbol TEXT, category TEXT, hypothesis TEXT, direction TEXT,
    entry_ts INTEGER, entry_price REAL, stop_loss REAL, take_profit REAL,
    qty REAL, notional_usd REAL, leverage REAL, status TEXT,
    exit_ts INTEGER, exit_price REAL, exit_reason TEXT,
    gross_pnl REAL, fees_usd REAL, funding_usd REAL, net_pnl REAL
);
CREATE INDEX IF NOT EXISTS idx_shadow_pos_status ON shadow_positions(status);
CREATE TABLE IF NOT EXISTS signal_outcomes (
    signal_id TEXT PRIMARY KEY, position_id TEXT, closed_ts INTEGER,
    exit_reason TEXT, exit_price REAL, net_pnl REAL, r_multiple REAL
);
CREATE TABLE IF NOT EXISTS pnl_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT, position_id TEXT, ts INTEGER,
    component TEXT, amount_usd REAL, note TEXT
);
-- Stage 7 paper orders/fills (simulated only). Extra paper columns
-- are added by _migrate_paper_schema so pre-paper signals.db files
-- upgrade in place without losing shadow history.
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY, signal_id TEXT, symbol TEXT, side TEXT,
    qty REAL, price REAL, status TEXT, created_ts INTEGER
);
CREATE TABLE IF NOT EXISTS fills (
    fill_id TEXT PRIMARY KEY, order_id TEXT, symbol TEXT, qty REAL,
    price REAL, fee_usd REAL, ts INTEGER
);
-- S4 backtest/calibration results. Calibrated probabilities live in
-- their own table and NEVER overwrite signals.rule_score/probability.
CREATE TABLE IF NOT EXISTS backtest_runs (
    run_id TEXT PRIMARY KEY, created_ts INTEGER, config_json TEXT,
    metrics_json TEXT, quality_json TEXT, note TEXT
);
CREATE TABLE IF NOT EXISTS calibration_models (
    model_id TEXT PRIMARY KEY, run_id TEXT, method TEXT,
    train_start_ts INTEGER, train_end_ts INTEGER,
    params_json TEXT, metrics_json TEXT
);
CREATE TABLE IF NOT EXISTS calibrated_probabilities (
    model_id TEXT, signal_id TEXT, probability REAL,
    PRIMARY KEY (model_id, signal_id)
);
-- ML layer (stage 6) model registry + shadow predictions. The ML
-- probability lives here, alongside rule_score; it never overwrites
-- signals.rule_score/probability and never gates a trade by itself.
CREATE TABLE IF NOT EXISTS ml_models (
    model_id TEXT PRIMARY KEY, created_ts INTEGER, kind TEXT,
    version TEXT, feature_schema_version TEXT,
    feature_schema_hash TEXT, artifact_json TEXT,
    metrics_json TEXT, metadata_json TEXT
);
CREATE TABLE IF NOT EXISTS ml_predictions (
    model_id TEXT, signal_id TEXT, ts INTEGER,
    probability REAL, rule_score REAL,
    PRIMARY KEY (model_id, signal_id)
);
CREATE INDEX IF NOT EXISTS idx_ml_predictions_signal
    ON ml_predictions(signal_id);
"""


_PAPER_COLUMNS: dict[str, dict[str, str]] = {
    "orders": {
        "account_id": "TEXT", "client_order_id": "TEXT",
        "position_id": "TEXT", "kind": "TEXT", "hypothesis": "TEXT",
        "category": "TEXT", "direction": "TEXT",
        "filled_qty": "REAL DEFAULT 0", "avg_fill_price": "REAL",
        "reference_price": "REAL", "reason": "TEXT",
        "updated_ts": "INTEGER", "last_attempt_ts": "INTEGER",
        "metadata_json": "TEXT",
    },
    "fills": {
        "account_id": "TEXT", "position_id": "TEXT", "side": "TEXT",
        "reference_price": "REAL", "slippage_usd": "REAL DEFAULT 0",
        "liquidity": "TEXT",
    },
    "pnl_ledger": {
        "account_id": "TEXT", "order_id": "TEXT", "fill_id": "TEXT",
    },
}

_PAPER_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_accounts (
    account_id TEXT PRIMARY KEY, starting_equity_usd REAL,
    cash_usd REAL, margin_usd REAL, realized_pnl_usd REAL,
    fees_usd REAL, funding_usd REAL, kill_switch INTEGER DEFAULT 0,
    created_ts INTEGER, updated_ts INTEGER, config_json TEXT
);
CREATE TABLE IF NOT EXISTS paper_positions (
    position_id TEXT PRIMARY KEY, account_id TEXT, signal_id TEXT,
    run_id TEXT, symbol TEXT, category TEXT, hypothesis TEXT,
    direction TEXT, decision_ts INTEGER, entry_ts INTEGER,
    entry_price REAL, stop_loss REAL, take_profit REAL,
    stop_distance_pct REAL, target_distance_pct REAL,
    requested_qty REAL, qty REAL, closed_qty REAL DEFAULT 0,
    notional_usd REAL, leverage REAL, margin_usd REAL DEFAULT 0,
    status TEXT, exit_ts INTEGER, exit_price REAL, exit_reason TEXT,
    gross_pnl REAL DEFAULT 0, fees_usd REAL DEFAULT 0,
    funding_usd REAL DEFAULT 0, net_pnl REAL DEFAULT 0,
    mark_price REAL, mark_ts INTEGER, unrealized_pnl REAL DEFAULT 0,
    funding_rate REAL, fee_interval_s INTEGER,
    last_funding_ts INTEGER, metadata_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_paper_pos_account_status
    ON paper_positions(account_id, status);
CREATE INDEX IF NOT EXISTS idx_paper_pos_signal
    ON paper_positions(signal_id);
CREATE TABLE IF NOT EXISTS paper_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, account_id TEXT, ts INTEGER,
    action TEXT, detail_json TEXT
);
CREATE TABLE IF NOT EXISTS execution_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, action TEXT,
    adapter TEXT, detail_json TEXT
);
CREATE TABLE IF NOT EXISTS paper_comparisons (
    comparison_id TEXT PRIMARY KEY, account_id TEXT, created_ts INTEGER,
    start_ms INTEGER, end_ms INTEGER, report_json TEXT
);
"""


def _migrate_paper_schema(conn: sqlite3.Connection) -> None:
    """Add stage-7 paper columns/tables to an existing signals.db.

    Idempotent and additive only: shadow signals/positions/ledger rows
    are never rewritten or deleted by this migration.
    """
    for table, columns in _PAPER_COLUMNS.items():
        existing = {row[1] for row in conn.execute(
            f"PRAGMA table_info({table})")}
        for name, decl in columns.items():
            if name not in existing:
                conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    conn.executescript(_PAPER_SCHEMA)
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_orders_client_order_id "
        "ON orders(client_order_id) WHERE client_order_id IS NOT NULL")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_orders_account_status "
        "ON orders(account_id, status)")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_fills_order ON fills(order_id)")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_pnl_ledger_account "
        "ON pnl_ledger(account_id, ts)")


class SignalsStore:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            # Bound WAL size so restart recovery stays fast (see
            # data/storage.py); collector checkpoints PASSIVE periodically.
            self.conn.execute("PRAGMA wal_autocheckpoint=256")
            self.conn.execute("PRAGMA journal_size_limit=16777216")
            self.conn.execute("PRAGMA cache_size=-32768")
        self.conn.execute("PRAGMA busy_timeout=5000")
        # Idempotent schema setup with lock retry: a collector restart
        # must not die if another process briefly holds the write lock.
        def _setup() -> None:
            try:
                self.conn.executescript(SCHEMA)
                _migrate_paper_schema(self.conn)
                self.conn.commit()
            except BaseException:
                rollback_quietly(self.conn)
                raise
        retry_locked(_setup, what="signals store schema")

    def _commit(self) -> None:
        commit_with_retry(self.conn, what="signals store")

    def checkpoint_passive(self) -> None:
        """Best-effort WAL checkpoint (see Storage.checkpoint_passive)."""
        if self.path == ":memory:":
            return
        try:
            self.conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        except Exception:  # noqa: BLE001 - checkpoint is housekeeping
            pass

    def close(self) -> None:
        self.conn.close()

    def start_run(self, run_id: str, mode: str, config: dict,
                  started_ts_ms: Optional[int] = None) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO runs VALUES (?,?,?,?,?)",
            (run_id, started_ts_ms or int(time.time() * 1000), mode,
             json.dumps(config, sort_keys=True),
             "shadow signal-only; edge unproven; probability uncalibrated"))
        self._commit()

    def save_signal(self, c: SignalCandidate) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO signals VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (c.signal_id, c.run_id, c.symbol, c.category, c.hypothesis,
             c.direction, c.decision_ts_ms, c.reference_price,
             c.stop_distance_pct, c.target_distance_pct, c.rule_score,
             c.probability, c.mode, c.status, c.cost_estimate_pct,
             c.expected_move_pct, json.dumps(list(c.reason_codes)),
             json.dumps(c.features.as_dict() if c.features else {},
                        sort_keys=True)))
        self._commit()

    def update_signal_status(self, signal_id: str, status: str) -> None:
        self.conn.execute("UPDATE signals SET status=? WHERE signal_id=?",
                          (status, signal_id))
        self._commit()

    def save_risk_decision(self, d: RiskDecision) -> None:
        self.conn.execute(
            "INSERT INTO risk_decisions "
            "(signal_id, ts, verdict, reason_codes, qty, notional_usd, "
            " leverage, risk_usd) VALUES (?,?,?,?,?,?,?,?)",
            (d.signal_id, d.decision_ts_ms, d.verdict,
             json.dumps(list(d.reason_codes)), d.qty, d.notional_usd,
             d.leverage, d.risk_usd))
        self._commit()

    def save_position(self, p: ShadowPosition) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO shadow_positions VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (p.position_id, p.signal_id, p.run_id, p.symbol, p.category,
             p.hypothesis, p.direction, p.entry_ts_ms, p.entry_price,
             p.stop_loss, p.take_profit, p.qty, p.notional_usd, p.leverage,
             p.status, p.exit_ts_ms, p.exit_price, p.exit_reason,
             p.gross_pnl, p.fees_usd, p.funding_usd, p.net_pnl))
        self._commit()

    def save_outcome(self, o: SignalOutcome, p: ShadowPosition) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO signal_outcomes VALUES "
                "(?,?,?,?,?,?,?)",
                (o.signal_id, o.position_id, o.closed_ts_ms, o.exit_reason,
                 o.exit_price, o.net_pnl, o.r_multiple))
            for component, amount in (
                    ("gross_pnl", p.gross_pnl),
                    ("fees", -p.fees_usd),
                    ("funding", -p.funding_usd)):
                self.conn.execute(
                    "INSERT INTO pnl_ledger "
                    "(position_id, ts, component, amount_usd, note) "
                    "VALUES (?,?,?,?,?)",
                    (p.position_id, o.closed_ts_ms, component, amount,
                     "modeled; slippage embedded in prices"))
        self.save_position(p)

    def realized_pnl_between(self, start_ms: int, end_ms: int) -> float:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(net_pnl),0) FROM signal_outcomes "
            "WHERE closed_ts>=? AND closed_ts<?",
            (start_ms, end_ms)).fetchone()
        return float(row[0])

    def save_backtest_result(self, run_id: str, config: dict,
                             metrics: dict, quality: dict,
                             note: str = "") -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO backtest_runs VALUES (?,?,?,?,?,?)",
            (run_id, int(time.time() * 1000),
             json.dumps(config, sort_keys=True, default=str),
             json.dumps(metrics, sort_keys=True, default=str),
             json.dumps(quality, sort_keys=True, default=str), note))
        self._commit()

    def save_calibration(self, model_id: str, run_id: str, method: str,
                         train_start_ts: Optional[int],
                         train_end_ts: Optional[int], params: dict,
                         metrics: dict,
                         probabilities: dict[str, float]) -> None:
        """Store a calibration model + per-signal probabilities in
        their own tables; raw rule_score is never overwritten."""
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO calibration_models "
                "VALUES (?,?,?,?,?,?,?)",
                (model_id, run_id, method, train_start_ts, train_end_ts,
                 json.dumps(params, sort_keys=True, default=str),
                 json.dumps(metrics, sort_keys=True, default=str)))
            self.conn.executemany(
                "INSERT OR REPLACE INTO calibrated_probabilities "
                "VALUES (?,?,?)",
                [(model_id, sid, float(prob))
                 for sid, prob in sorted(probabilities.items())])

    # ------------------------------------------------------------ ML (S6)
    def save_ml_model(self, artifact: dict) -> str:
        """Persist a trained ML artifact + metadata in the registry."""
        metadata = artifact.get("metadata", {})
        self.conn.execute(
            "INSERT OR REPLACE INTO ml_models VALUES "
            "(?,?,?,?,?,?,?,?,?)",
            (artifact["model_id"],
             int(metadata.get("created_ts_ms")
                 or time.time() * 1000),
             artifact.get("kind"), artifact.get("version"),
             artifact.get("feature_schema_version"),
             artifact.get("feature_schema_hash"),
             json.dumps(artifact, sort_keys=True, default=str),
             json.dumps(artifact.get("metrics", {}),
                        sort_keys=True, default=str),
             json.dumps(metadata, sort_keys=True, default=str)))
        self._commit()
        return str(artifact["model_id"])

    def latest_ml_model(self) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT artifact_json FROM ml_models "
            "ORDER BY created_ts DESC, model_id DESC LIMIT 1").fetchone()
        return json.loads(row[0]) if row else None

    def ml_model(self, model_id: str) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT artifact_json FROM ml_models WHERE model_id=?",
            (model_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def save_ml_prediction(self, model_id: str, signal_id: str,
                           ts_ms: int, probability: float,
                           rule_score: float) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO ml_predictions VALUES "
            "(?,?,?,?,?)",
            (model_id, signal_id, int(ts_ms), float(probability),
             float(rule_score)))
        self._commit()

    def ml_summary(self) -> dict:
        q = self.conn.execute
        latest = q(
            "SELECT model_id, created_ts, kind, version, "
            "feature_schema_version, metrics_json, metadata_json "
            "FROM ml_models ORDER BY created_ts DESC, model_id DESC "
            "LIMIT 1").fetchone()
        out: dict = {
            "models": q("SELECT COUNT(*) FROM ml_models").fetchone()[0],
            "predictions": q(
                "SELECT COUNT(*) FROM ml_predictions").fetchone()[0],
            "latest_model": None,
        }
        if latest is not None:
            out["latest_model"] = {
                "model_id": latest["model_id"],
                "created_ts": latest["created_ts"],
                "kind": latest["kind"],
                "version": latest["version"],
                "feature_schema_version":
                    latest["feature_schema_version"],
                "metrics": json.loads(latest["metrics_json"] or "{}"),
                "metadata": json.loads(latest["metadata_json"] or "{}"),
            }
        return out

    def save_execution_audit(self, entry: dict) -> None:
        """Stage-8 audit ledger (mock/paper adapters only)."""
        self.conn.execute(
            "INSERT INTO execution_audit (ts, action, adapter, "
            "detail_json) VALUES (?,?,?,?)",
            (int(entry.get("ts_ms") or 0), str(entry.get("action")),
             str(entry.get("adapter")), json.dumps(entry)))
        self._commit()

    def execution_audit_summary(self) -> dict:
        q = self.conn.execute
        by_action = {r["action"]: r["n"] for r in q(
            "SELECT action, COUNT(*) n FROM execution_audit "
            "GROUP BY action")}
        by_adapter = {r["adapter"]: r["n"] for r in q(
            "SELECT adapter, COUNT(*) n FROM execution_audit "
            "GROUP BY adapter")}
        return {"entries": sum(by_action.values()),
                "by_action": by_action, "by_adapter": by_adapter}

    def summary(self) -> dict:
        q = self.conn.execute
        out: dict = {
            "signals": q("SELECT COUNT(*) FROM signals").fetchone()[0],
            "open_positions": q(
                "SELECT COUNT(*) FROM shadow_positions "
                "WHERE status='open'").fetchone()[0],
            "closed_positions": q(
                "SELECT COUNT(*) FROM shadow_positions "
                "WHERE status='closed'").fetchone()[0],
            "net_pnl_usd": float(q(
                "SELECT COALESCE(SUM(net_pnl),0) FROM signal_outcomes"
            ).fetchone()[0]),
            "orders": q("SELECT COUNT(*) FROM orders").fetchone()[0],
            "fills": q("SELECT COUNT(*) FROM fills").fetchone()[0],
            "by_hypothesis": {},
            "risk_verdicts": {},
            "signal_status": {},
        }
        for r in q("SELECT hypothesis, COUNT(*) n, "
                   "COALESCE(SUM(o.net_pnl),0) pnl FROM signals s "
                   "LEFT JOIN signal_outcomes o "
                   "ON o.signal_id=s.signal_id GROUP BY hypothesis"):
            out["by_hypothesis"][r["hypothesis"]] = {
                "signals": r["n"], "net_pnl_usd": float(r["pnl"])}
        for r in q("SELECT verdict, COUNT(*) n FROM risk_decisions "
                   "GROUP BY verdict"):
            out["risk_verdicts"][r["verdict"]] = r["n"]
        for r in q("SELECT status, COUNT(*) n FROM signals GROUP BY status"):
            out["signal_status"][r["status"]] = r["n"]
        return out
