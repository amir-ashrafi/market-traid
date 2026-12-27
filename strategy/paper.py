"""Stage 7 paper trading: simulated fills, honest ledger, no network.

Paper positions come only from shadow signals the S3 risk manager
already approved; the paper account then re-checks risk against its
own equity/open positions (veto, leverage cap 3x, max 3 concurrent,
daily loss / profit target, kill switch) before creating a simulated
order. Fills are MODELED from collected market/book quotes with an
adverse slippage assumption and taker fees. They are not exchange
fills and prove nothing about real queue position, partial-fill
probability, or the owner's actual fee tier.

Accounting model (all USD, USDT-margined linear perps):
- ``cash_usd`` is available cash; ``margin_usd`` is reserved margin.
- Entry fill: cash -= margin_delta + fee; margin += margin_delta.
  Reserved margin uses the configured margin leverage (the 3x cap),
  while position ``leverage`` records effective notional/equity.
- Exit fill: cash += margin_release + gross_pnl - fee.
- Funding accrual: cash -= funding_cost (a credit when negative).
- ``realized_pnl_usd`` accumulates gross - fees - funding as each
  component happens, so equity = starting + realized + unrealized
  (less estimated exit fees in the account snapshot).
- Slippage is embedded in fill prices and also recorded per fill for
  attribution; it is never subtracted a second time.

There is deliberately no exchange client, socket, or HTTP import in
this module: paper mode cannot send a network order, and live mode is
refused in the constructor (see Settings.assert_safe_mode).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, field, replace
from typing import Iterable, Optional, Sequence

from config.settings import Settings
from data.book_analytics import analyze_orderbook
from data.models import MarketSnapshot, OrderBookSnapshot
from strategy.metrics import TradeRecord, compute_metrics
from strategy.models import (LONG, RiskDecision, ShadowPosition,
                             SignalCandidate)
from strategy.risk import RiskManager
from strategy.store import SignalsStore

log = logging.getLogger("paper")

EPS = 1e-12
TERMINAL_ORDER_STATUSES = ("filled", "partial", "cancelled", "rejected")


def _hash_id(prefix: str, *parts: object) -> str:
    digest = hashlib.sha256(
        "|".join(str(p) for p in parts).encode()).hexdigest()[:24]
    return f"{prefix}-{digest}"


@dataclass(frozen=True)
class PaperQuote:
    """One collected quote used to price simulated fills/marks."""
    symbol: str
    ts_ms: int
    last_price: float
    bid: Optional[float] = None
    ask: Optional[float] = None
    funding_rate: Optional[float] = None
    fee_interval_s: Optional[int] = None
    low: Optional[float] = None
    high: Optional[float] = None


@dataclass
class PaperAccount:
    account_id: str
    starting_equity_usd: float
    cash_usd: float
    margin_usd: float = 0.0
    realized_pnl_usd: float = 0.0
    fees_usd: float = 0.0
    funding_usd: float = 0.0
    kill_switch: bool = False
    created_ts_ms: int = 0
    updated_ts_ms: int = 0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class PaperOrder:
    order_id: str
    client_order_id: str
    account_id: str
    signal_id: str
    position_id: str
    symbol: str
    category: str
    hypothesis: str
    direction: str
    kind: str                      # entry | exit
    side: str                      # buy | sell
    qty: float                     # requested
    filled_qty: float = 0.0
    avg_fill_price: Optional[float] = None
    reference_price: Optional[float] = None
    status: str = "pending"        # pending|filled|partial|cancelled|rejected
    reason: str = ""
    created_ts_ms: int = 0
    updated_ts_ms: int = 0
    last_attempt_ts_ms: Optional[int] = None
    metadata: dict = field(default_factory=dict)

    @property
    def remaining_qty(self) -> float:
        return max(0.0, self.qty - self.filled_qty)

    def as_dict(self) -> dict:
        out = dict(self.__dict__)
        out["remaining_qty"] = self.remaining_qty
        return out


@dataclass
class PaperPosition:
    position_id: str
    account_id: str
    signal_id: str
    run_id: str
    symbol: str
    category: str
    hypothesis: str
    direction: str
    decision_ts_ms: int
    stop_distance_pct: float
    target_distance_pct: float
    requested_qty: float
    leverage: float
    status: str = "pending_entry"  # pending_entry|open|closed|cancelled
    entry_ts_ms: Optional[int] = None
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    qty: float = 0.0               # currently open qty
    closed_qty: float = 0.0
    notional_usd: float = 0.0      # open qty * avg entry
    margin_usd: float = 0.0
    exit_ts_ms: Optional[int] = None
    exit_price: Optional[float] = None   # qty-weighted exit fills
    exit_reason: Optional[str] = None
    gross_pnl: float = 0.0
    fees_usd: float = 0.0
    funding_usd: float = 0.0
    net_pnl: float = 0.0
    mark_price: Optional[float] = None
    mark_ts_ms: Optional[int] = None
    unrealized_pnl: float = 0.0
    funding_rate: Optional[float] = None
    fee_interval_s: Optional[int] = None
    last_funding_ts_ms: Optional[int] = None
    metadata: dict = field(default_factory=dict)

    @property
    def sign(self) -> float:
        return 1.0 if self.direction == LONG else -1.0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class PaperTradingEngine:
    """Simulated account/order engine persisted in signals.db.

    Restart recovery is simply constructing a new engine on the same
    store/account: account, open/partial positions and pending orders
    are reloaded from SQLite; deterministic client order IDs and
    per-order last-attempt timestamps make retries idempotent.
    """

    def __init__(self, settings: Settings, store: SignalsStore,
                 account_id: Optional[str] = None) -> None:
        settings.assert_safe_mode()
        if not settings.paper_enabled:
            raise RuntimeError(
                "paper trading disabled: set PAPER_ENABLE=true or "
                "TRADING_MODE=paper")
        self.s = settings
        self.store = store
        self.account_id = account_id or settings.paper_account_id
        self._books: dict[str, OrderBookSnapshot] = {}
        self.account = self._load_or_create_account()
        if settings.paper_kill_switch and not self.account.kill_switch:
            self.set_kill_switch(True, flatten=False,
                                 ts_ms=int(time.time() * 1000),
                                 source="settings")
        if settings.paper_flatten_on_kill and self.account.kill_switch:
            self.flatten(ts_ms=int(time.time() * 1000),
                         reason="kill_switch_settings")

    # ---------------------------------------------------------- account
    def _load_or_create_account(self) -> PaperAccount:
        row = self.store.conn.execute(
            "SELECT * FROM paper_accounts WHERE account_id=?",
            (self.account_id,)).fetchone()
        now = int(time.time() * 1000)
        if row is None:
            account = PaperAccount(
                account_id=self.account_id,
                starting_equity_usd=self.s.paper_starting_equity_usd,
                cash_usd=self.s.paper_starting_equity_usd,
                created_ts_ms=now, updated_ts_ms=now)
            with self.store.conn:
                self._save_account(account)
                self._audit(now, "account_created", {
                    "starting_equity_usd": account.starting_equity_usd,
                    "simulated_fills": True})
            return account
        account = PaperAccount(
            account_id=row["account_id"],
            starting_equity_usd=float(row["starting_equity_usd"]),
            cash_usd=float(row["cash_usd"]),
            margin_usd=float(row["margin_usd"] or 0.0),
            realized_pnl_usd=float(row["realized_pnl_usd"] or 0.0),
            fees_usd=float(row["fees_usd"] or 0.0),
            funding_usd=float(row["funding_usd"] or 0.0),
            kill_switch=bool(row["kill_switch"]),
            created_ts_ms=int(row["created_ts"] or now),
            updated_ts_ms=int(row["updated_ts"] or now))
        if abs(account.starting_equity_usd
               - self.s.paper_starting_equity_usd) > EPS:
            # Never silently reset a recovered account to new config.
            log.warning(
                "paper account %s recovered with starting equity %.2f; "
                "configured %.2f ignored (no reset)",
                self.account_id, account.starting_equity_usd,
                self.s.paper_starting_equity_usd)
        return account

    def _save_account(self, account: Optional[PaperAccount] = None) -> None:
        a = account or self.account
        self.store.conn.execute(
            "INSERT OR REPLACE INTO paper_accounts VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?)",
            (a.account_id, a.starting_equity_usd, a.cash_usd,
             a.margin_usd, a.realized_pnl_usd, a.fees_usd,
             a.funding_usd, int(a.kill_switch), a.created_ts_ms,
             a.updated_ts_ms,
             json.dumps({"simulated_fills": True,
                         "fill_fraction": self.s.paper_fill_fraction,
                         "taker_fee_rate_ASSUMPTION_unconfirmed_tier":
                             self.s.shadow_taker_fee_rate,
                         "slippage_bps_ASSUMPTION":
                             self.s.shadow_slippage_bps},
                        sort_keys=True)))

    def _audit(self, ts_ms: int, action: str, detail: dict) -> None:
        self.store.conn.execute(
            "INSERT INTO paper_audit (account_id, ts, action, detail_json) "
            "VALUES (?,?,?,?)",
            (self.account_id, int(ts_ms), action,
             json.dumps(detail, sort_keys=True, default=str)))

    def account_snapshot(self) -> dict:
        positions = self.positions(statuses=("open",))
        unrealized = sum(p.unrealized_pnl for p in positions)
        est_exit_fees = sum(
            p.qty * (p.mark_price or p.entry_price or 0.0)
            * self.s.shadow_taker_fee_rate for p in positions)
        equity = (self.account.cash_usd + self.account.margin_usd
                  + unrealized - est_exit_fees)
        return {
            **self.account.as_dict(),
            "unrealized_pnl_usd": unrealized,
            "estimated_exit_fees_usd": est_exit_fees,
            "equity_usd": equity,
            "open_positions": len(positions),
            "pending_orders": len(self.orders(statuses=("pending",))),
            "note": "simulated paper account; fills modeled, not "
                    "exchange-verified; fees/slippage are assumptions",
        }

    # ------------------------------------------------------ persistence
    def _save_order(self, o: PaperOrder) -> None:
        self.store.conn.execute(
            "INSERT OR REPLACE INTO orders "
            "(order_id, signal_id, symbol, side, qty, price, status, "
            " created_ts, account_id, client_order_id, position_id, kind, "
            " hypothesis, category, direction, filled_qty, "
            " avg_fill_price, reference_price, reason, updated_ts, "
            " last_attempt_ts, metadata_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (o.order_id, o.signal_id, o.symbol, o.side, o.qty,
             o.avg_fill_price, o.status, o.created_ts_ms, o.account_id,
             o.client_order_id, o.position_id, o.kind, o.hypothesis,
             o.category, o.direction, o.filled_qty, o.avg_fill_price,
             o.reference_price, o.reason, o.updated_ts_ms,
             o.last_attempt_ts_ms,
             json.dumps(o.metadata, sort_keys=True, default=str)))

    def _save_position(self, p: PaperPosition) -> None:
        self.store.conn.execute(
            "INSERT OR REPLACE INTO paper_positions VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,"
            "?,?,?,?,?,?,?)",
            (p.position_id, p.account_id, p.signal_id, p.run_id,
             p.symbol, p.category, p.hypothesis, p.direction,
             p.decision_ts_ms, p.entry_ts_ms, p.entry_price,
             p.stop_loss, p.take_profit, p.stop_distance_pct,
             p.target_distance_pct, p.requested_qty, p.qty,
             p.closed_qty, p.notional_usd, p.leverage, p.margin_usd,
             p.status, p.exit_ts_ms, p.exit_price, p.exit_reason,
             p.gross_pnl, p.fees_usd, p.funding_usd, p.net_pnl,
             p.mark_price, p.mark_ts_ms, p.unrealized_pnl,
             p.funding_rate, p.fee_interval_s, p.last_funding_ts_ms,
             json.dumps(p.metadata, sort_keys=True, default=str)))

    @staticmethod
    def _order_from_row(row) -> PaperOrder:
        return PaperOrder(
            order_id=row["order_id"],
            client_order_id=row["client_order_id"] or row["order_id"],
            account_id=row["account_id"] or "",
            signal_id=row["signal_id"] or "",
            position_id=row["position_id"] or "",
            symbol=row["symbol"] or "", category=row["category"] or "",
            hypothesis=row["hypothesis"] or "",
            direction=row["direction"] or "", kind=row["kind"] or "",
            side=row["side"] or "", qty=float(row["qty"] or 0.0),
            filled_qty=float(row["filled_qty"] or 0.0),
            avg_fill_price=row["avg_fill_price"],
            reference_price=row["reference_price"],
            status=row["status"] or "pending",
            reason=row["reason"] or "",
            created_ts_ms=int(row["created_ts"] or 0),
            updated_ts_ms=int(row["updated_ts"] or row["created_ts"] or 0),
            last_attempt_ts_ms=row["last_attempt_ts"],
            metadata=json.loads(row["metadata_json"] or "{}"))

    @staticmethod
    def _position_from_row(row) -> PaperPosition:
        return PaperPosition(
            position_id=row["position_id"], account_id=row["account_id"],
            signal_id=row["signal_id"], run_id=row["run_id"] or "",
            symbol=row["symbol"], category=row["category"] or "",
            hypothesis=row["hypothesis"] or "",
            direction=row["direction"],
            decision_ts_ms=int(row["decision_ts"] or 0),
            stop_distance_pct=float(row["stop_distance_pct"] or 0.0),
            target_distance_pct=float(row["target_distance_pct"] or 0.0),
            requested_qty=float(row["requested_qty"] or 0.0),
            leverage=float(row["leverage"] or 0.0),
            status=row["status"] or "pending_entry",
            entry_ts_ms=row["entry_ts"], entry_price=row["entry_price"],
            stop_loss=row["stop_loss"], take_profit=row["take_profit"],
            qty=float(row["qty"] or 0.0),
            closed_qty=float(row["closed_qty"] or 0.0),
            notional_usd=float(row["notional_usd"] or 0.0),
            margin_usd=float(row["margin_usd"] or 0.0),
            exit_ts_ms=row["exit_ts"], exit_price=row["exit_price"],
            exit_reason=row["exit_reason"],
            gross_pnl=float(row["gross_pnl"] or 0.0),
            fees_usd=float(row["fees_usd"] or 0.0),
            funding_usd=float(row["funding_usd"] or 0.0),
            net_pnl=float(row["net_pnl"] or 0.0),
            mark_price=row["mark_price"], mark_ts_ms=row["mark_ts"],
            unrealized_pnl=float(row["unrealized_pnl"] or 0.0),
            funding_rate=row["funding_rate"],
            fee_interval_s=row["fee_interval_s"],
            last_funding_ts_ms=row["last_funding_ts"],
            metadata=json.loads(row["metadata_json"] or "{}"))

    def orders(self, statuses: Optional[Iterable[str]] = None,
               symbol: Optional[str] = None) -> list[PaperOrder]:
        sql = "SELECT * FROM orders WHERE account_id=?"
        args: list[object] = [self.account_id]
        if statuses:
            vals = tuple(statuses)
            sql += f" AND status IN ({','.join('?' for _ in vals)})"
            args.extend(vals)
        if symbol:
            sql += " AND symbol=?"
            args.append(symbol)
        sql += " ORDER BY created_ts, order_id"
        return [self._order_from_row(r)
                for r in self.store.conn.execute(sql, args)]

    def positions(self, statuses: Optional[Iterable[str]] = None,
                  symbol: Optional[str] = None) -> list[PaperPosition]:
        sql = "SELECT * FROM paper_positions WHERE account_id=?"
        args: list[object] = [self.account_id]
        if statuses:
            vals = tuple(statuses)
            sql += f" AND status IN ({','.join('?' for _ in vals)})"
            args.extend(vals)
        if symbol:
            sql += " AND symbol=?"
            args.append(symbol)
        sql += " ORDER BY COALESCE(entry_ts, decision_ts), position_id"
        return [self._position_from_row(r)
                for r in self.store.conn.execute(sql, args)]

    def _order_by_client_id(self, client_order_id: str
                            ) -> Optional[PaperOrder]:
        row = self.store.conn.execute(
            "SELECT * FROM orders WHERE client_order_id=?",
            (client_order_id,)).fetchone()
        return self._order_from_row(row) if row else None

    def _position(self, position_id: str) -> Optional[PaperPosition]:
        row = self.store.conn.execute(
            "SELECT * FROM paper_positions WHERE position_id=?",
            (position_id,)).fetchone()
        return self._position_from_row(row) if row else None

    # ------------------------------------------------------------- input
    def on_book(self, snap: OrderBookSnapshot) -> None:
        if snap.ts_quality != "recv" or snap.recv_ts_ms is None:
            return
        old = self._books.get(snap.symbol)
        if old is None or (snap.recv_ts_ms or 0) >= (old.recv_ts_ms or 0):
            self._books[snap.symbol] = snap

    def quote_from_market(self, snap: MarketSnapshot) -> PaperQuote:
        bid = ask = None
        book = self._books.get(snap.symbol)
        ts = snap.recv_ts_ms or snap.ts_ms
        if book is not None and (book.recv_ts_ms or 0) <= ts:
            analytics = analyze_orderbook(
                book, ts, self.s.book_stale_after_s)
            if analytics is not None and not analytics.stale:
                bid, ask = analytics.best_bid, analytics.best_ask
        return PaperQuote(
            symbol=snap.symbol, ts_ms=ts,
            last_price=float(snap.last_price or 0.0), bid=bid, ask=ask,
            funding_rate=snap.funding_rate,
            fee_interval_s=snap.fee_interval_s)

    def on_market(self, snap: MarketSnapshot) -> list[dict]:
        if snap.ts_quality != "recv" or snap.recv_ts_ms is None \
                or not snap.last_price or snap.last_price <= 0:
            return []
        return self.process_quote(self.quote_from_market(snap))

    def on_market_batch(self, snaps: Iterable[MarketSnapshot]
                        ) -> list[dict]:
        out: list[dict] = []
        for snap in sorted(snaps, key=lambda x: x.symbol):
            out.extend(self.on_market(snap))
        return out

    # ------------------------------------------------------------ submit
    def _reference_price(self, direction: str, kind: str,
                         quote: PaperQuote) -> float:
        half = self.s.shadow_pessimistic_spread_bps / 2 / 10_000.0
        buy = (direction == LONG) == (kind == "entry")
        if buy:
            return quote.ask if quote.ask and quote.ask > 0 \
                else quote.last_price * (1 + half)
        return quote.bid if quote.bid and quote.bid > 0 \
            else quote.last_price * (1 - half)

    def _fill_price(self, side: str, reference: float) -> float:
        slip = self.s.shadow_slippage_bps / 10_000.0
        return reference * (1 + slip if side == "buy" else 1 - slip)

    def _daily_realized(self, ts_ms: int) -> float:
        day = ts_ms // 86_400_000
        row = self.store.conn.execute(
            "SELECT COALESCE(SUM(amount_usd),0) FROM pnl_ledger "
            "WHERE account_id=? AND ts>=? AND ts<?",
            (self.account_id, day * 86_400_000,
             (day + 1) * 86_400_000)).fetchone()
        return float(row[0])

    def submit_signal(self, candidate: SignalCandidate,
                      shadow_decision: RiskDecision,
                      snap: MarketSnapshot) -> PaperOrder:
        """Create the simulated entry order for an APPROVED shadow signal.

        Idempotent on (account, signal): resubmitting returns the
        existing order and never creates a second position.
        """
        quote = self.quote_from_market(snap)
        return self.submit_signal_quote(candidate, shadow_decision, quote)

    def submit_signal_quote(self, candidate: SignalCandidate,
                            shadow_decision: RiskDecision,
                            quote: PaperQuote) -> PaperOrder:
        client_id = _hash_id("paper-entry", self.account_id,
                             candidate.signal_id)
        existing = self._order_by_client_id(client_id)
        if existing is not None:
            return existing
        ts = quote.ts_ms
        position_id = _hash_id("paper-pos", self.account_id,
                               candidate.signal_id)
        side = "buy" if candidate.direction == LONG else "sell"
        reference = self._reference_price(
            candidate.direction, "entry", quote)
        entry_est = self._fill_price(side, reference)
        order = PaperOrder(
            order_id=client_id, client_order_id=client_id,
            account_id=self.account_id, signal_id=candidate.signal_id,
            position_id=position_id, symbol=candidate.symbol,
            category=candidate.category,
            hypothesis=candidate.hypothesis,
            direction=candidate.direction, kind="entry", side=side,
            qty=0.0, reference_price=reference, created_ts_ms=ts,
            updated_ts_ms=ts,
            metadata={"shadow_verdict": shadow_decision.verdict,
                      "shadow_qty": shadow_decision.qty,
                      "rule_score": candidate.rule_score,
                      "simulated": True})
        position = PaperPosition(
            position_id=position_id, account_id=self.account_id,
            signal_id=candidate.signal_id, run_id=candidate.run_id,
            symbol=candidate.symbol, category=candidate.category,
            hypothesis=candidate.hypothesis,
            direction=candidate.direction,
            decision_ts_ms=candidate.decision_ts_ms,
            stop_distance_pct=candidate.stop_distance_pct,
            target_distance_pct=candidate.target_distance_pct,
            requested_qty=0.0, leverage=0.0,
            funding_rate=quote.funding_rate,
            fee_interval_s=quote.fee_interval_s,
            metadata={"simulated": True})

        def reject(reason: str) -> PaperOrder:
            order.status = "rejected"
            order.reason = reason
            position.status = "cancelled"
            position.exit_reason = reason
            with self.store.conn:
                self._save_position(position)
                self._save_order(order)
                self._audit(ts, "paper_order_rejected", {
                    "signal_id": candidate.signal_id, "reason": reason})
            return order

        if shadow_decision.verdict == "VETO" \
                or candidate.status in ("vetoed", "rejected_cost"):
            return reject("shadow_not_approved")
        if self.account.kill_switch or self.s.shadow_kill_switch:
            return reject("kill_switch")
        if entry_est <= 0 or candidate.stop_distance_pct <= 0:
            return reject("invalid_entry_or_stop")

        open_positions = self.positions(statuses=("open",))
        pending_entries = [o for o in self.orders(statuses=("pending",))
                           if o.kind == "entry"]
        if any(p.symbol == candidate.symbol
               and p.hypothesis == candidate.hypothesis
               for p in open_positions) or any(
                   o.symbol == candidate.symbol
                   and o.hypothesis == candidate.hypothesis
                   for o in pending_entries):
            return reject("duplicate_paper_position")
        if len(open_positions) + len(pending_entries) \
                >= self.s.shadow_max_positions:
            return reject("max_concurrent_positions")
        same_cat = sum(1 for p in open_positions
                       if p.category == candidate.category) + sum(
                           1 for o in pending_entries
                           if o.category == candidate.category)
        if same_cat >= self.s.shadow_max_category_positions:
            return reject("category_concentration")

        equity = max(self.account_snapshot()["equity_usd"], EPS)
        risk_settings = replace(
            self.s, shadow_equity_usd=equity,
            shadow_kill_switch=False)
        shadow_like = [ShadowPosition(
            position_id=p.position_id, signal_id=p.signal_id,
            run_id=p.run_id, symbol=p.symbol, category=p.category,
            hypothesis=p.hypothesis, direction=p.direction,
            entry_ts_ms=p.entry_ts_ms or p.decision_ts_ms,
            entry_price=p.entry_price or entry_est,
            stop_loss=p.stop_loss or entry_est,
            take_profit=p.take_profit or entry_est,
            qty=p.qty, notional_usd=p.notional_usd,
            leverage=p.leverage) for p in open_positions]
        decision = RiskManager(risk_settings).evaluate(
            candidate, entry_est, shadow_like, [],
            self._daily_realized(ts), ts)
        order.metadata["paper_risk_verdict"] = decision.verdict
        order.metadata["paper_risk_reasons"] = list(decision.reason_codes)
        if decision.verdict == "VETO":
            return reject(",".join(decision.reason_codes) or "risk_veto")

        qty = decision.qty
        leverage = min(decision.leverage, self.s.shadow_max_leverage)
        if leverage <= 0:
            return reject("zero_leverage")
        # Margin is reserved at the configured margin leverage (cap),
        # not at effective notional/equity leverage. Available-cash
        # cap: reserved margin + entry fee must fit in cash. This can
        # only REDUCE size, never increase it.
        margin_leverage = self.s.shadow_max_leverage
        position.metadata["margin_leverage"] = margin_leverage
        unit_cash = entry_est / margin_leverage + \
            entry_est * self.s.shadow_taker_fee_rate
        affordable = self.account.cash_usd / unit_cash \
            if unit_cash > 0 else 0.0
        if affordable < qty:
            qty = affordable
            order.metadata["margin_reduced"] = True
        if qty <= EPS or qty * entry_est < 1.0:
            return reject("insufficient_paper_cash")
        order.qty = qty
        order.reason = ",".join(decision.reason_codes)
        position.requested_qty = qty
        position.leverage = qty * entry_est / equity
        sign = position.sign
        position.stop_loss = entry_est * (
            1 - sign * candidate.stop_distance_pct)
        position.take_profit = entry_est * (
            1 + sign * candidate.target_distance_pct)
        with self.store.conn:
            self._save_position(position)
            self._save_order(order)
            self._audit(ts, "paper_order_created", {
                "signal_id": candidate.signal_id, "qty": qty,
                "leverage": position.leverage,
                "risk_verdict": decision.verdict})
        log.info("paper order %s %s %s qty=%.8g lev=%.3f",
                 order.order_id, candidate.symbol, candidate.direction,
                 qty, position.leverage)
        return order

    # -------------------------------------------------------------- fills
    def _ledger(self, position_id: str, ts_ms: int, component: str,
                amount: float, order_id: Optional[str] = None,
                fill_id: Optional[str] = None, note: str = "") -> None:
        self.store.conn.execute(
            "INSERT INTO pnl_ledger "
            "(position_id, ts, component, amount_usd, note, account_id, "
            " order_id, fill_id) VALUES (?,?,?,?,?,?,?,?)",
            (position_id, int(ts_ms), component, float(amount),
             note or "paper simulated; slippage embedded in fill price",
             self.account_id, order_id, fill_id))

    def _attempt_fill(self, order: PaperOrder, quote: PaperQuote,
                      trigger_price: Optional[float] = None
                      ) -> Optional[dict]:
        """One simulated fill attempt; None when already attempted at
        this quote timestamp (duplicate-quote idempotency)."""
        if order.status != "pending":
            return None
        if order.last_attempt_ts_ms is not None \
                and quote.ts_ms <= order.last_attempt_ts_ms:
            return None
        position = self._position(order.position_id)
        if position is None:
            return None
        remaining = order.remaining_qty
        if remaining <= EPS:
            order.status = "filled"
            order.updated_ts_ms = quote.ts_ms
            with self.store.conn:
                self._save_order(order)
            return None
        if order.kind == "exit":
            remaining = min(remaining, position.qty)
            if remaining <= EPS:
                order.status = "filled"
                order.updated_ts_ms = quote.ts_ms
                with self.store.conn:
                    self._save_order(order)
                return None
        want = min(remaining,
                   max(order.qty * self.s.paper_fill_fraction, EPS))
        if self.s.paper_fill_fraction >= 1.0:
            want = remaining
        reference = trigger_price if (
            trigger_price is not None and order.filled_qty <= EPS) \
            else self._reference_price(order.direction, order.kind, quote)
        price = self._fill_price(order.side, reference)
        if price <= 0 or not math.isfinite(price):
            return None
        fee_rate = self.s.shadow_taker_fee_rate
        if order.kind == "entry":
            margin_leverage = float(
                position.metadata.get("margin_leverage")
                or self.s.shadow_max_leverage)
            unit_cash = price / max(margin_leverage, EPS) \
                + price * fee_rate
            affordable = self.account.cash_usd / unit_cash \
                if unit_cash > 0 else 0.0
            want = min(want, affordable)
            if want <= EPS:
                order.status = "partial" if order.filled_qty > EPS \
                    else "cancelled"
                order.reason = "insufficient_paper_cash"
                order.last_attempt_ts_ms = quote.ts_ms
                order.updated_ts_ms = quote.ts_ms
                if position.qty <= EPS:
                    position.status = "cancelled"
                    position.exit_reason = order.reason
                with self.store.conn:
                    self._save_order(order)
                    self._save_position(position)
                return None
        qty = want
        fee = qty * price * fee_rate
        slippage_usd = qty * abs(price - reference)
        seq = self.store.conn.execute(
            "SELECT COUNT(*) FROM fills WHERE order_id=?",
            (order.order_id,)).fetchone()[0] + 1
        fill_id = f"{order.order_id}-fill-{seq:04d}"
        gross = 0.0
        with self.store.conn:
            self.store.conn.execute(
                "INSERT INTO fills "
                "(fill_id, order_id, symbol, qty, price, fee_usd, ts, "
                " account_id, position_id, side, reference_price, "
                " slippage_usd, liquidity) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (fill_id, order.order_id, order.symbol, qty, price, fee,
                 quote.ts_ms, self.account_id, position.position_id,
                 order.side, reference, slippage_usd, "taker_simulated"))
            # order aggregates
            prev_filled = order.filled_qty
            order.filled_qty += qty
            order.avg_fill_price = (
                ((order.avg_fill_price or 0.0) * prev_filled
                 + price * qty) / order.filled_qty)
            order.last_attempt_ts_ms = quote.ts_ms
            order.updated_ts_ms = quote.ts_ms
            order.status = "filled" if order.remaining_qty <= EPS \
                else "pending"
            self.account.fees_usd += fee
            self.account.realized_pnl_usd -= fee
            self.account.updated_ts_ms = quote.ts_ms
            position.fees_usd += fee
            if order.kind == "entry":
                margin_leverage = float(
                    position.metadata.get("margin_leverage")
                    or self.s.shadow_max_leverage)
                margin_delta = qty * price / max(margin_leverage, EPS)
                self.account.cash_usd -= margin_delta + fee
                self.account.margin_usd += margin_delta
                prev_qty = position.qty
                position.entry_price = (
                    ((position.entry_price or 0.0) * prev_qty
                     + price * qty) / (prev_qty + qty))
                position.qty += qty
                position.margin_usd += margin_delta
                position.notional_usd = position.qty * position.entry_price
                if position.entry_ts_ms is None:
                    position.entry_ts_ms = quote.ts_ms
                    position.last_funding_ts_ms = quote.ts_ms
                sign = position.sign
                position.stop_loss = position.entry_price * (
                    1 - sign * position.stop_distance_pct)
                position.take_profit = position.entry_price * (
                    1 + sign * position.target_distance_pct)
                position.status = "open"
                position.funding_rate = quote.funding_rate
                position.fee_interval_s = quote.fee_interval_s \
                    or position.fee_interval_s
            else:
                assert position.entry_price is not None
                gross = position.sign * qty * (
                    price - position.entry_price)
                margin_release = position.margin_usd * (
                    qty / position.qty) if position.qty > EPS else 0.0
                self.account.cash_usd += margin_release + gross - fee
                self.account.margin_usd -= margin_release
                self.account.realized_pnl_usd += gross
                position.margin_usd -= margin_release
                prev_closed = position.closed_qty
                position.exit_price = (
                    ((position.exit_price or 0.0) * prev_closed
                     + price * qty) / (prev_closed + qty))
                position.closed_qty += qty
                position.qty -= qty
                position.gross_pnl += gross
                position.exit_ts_ms = quote.ts_ms
                position.exit_reason = order.reason or "exit"
                if position.qty <= EPS:
                    position.qty = 0.0
                    position.status = "closed"
                    position.notional_usd = 0.0
                    position.margin_usd = 0.0
                    position.unrealized_pnl = 0.0
                    # release any rounding dust back to cash
                    dust = self.account.margin_usd - sum(
                        p.margin_usd for p in self.positions(
                            statuses=("open",))
                        if p.position_id != position.position_id)
                    if abs(dust) > EPS and abs(dust) < 1e-6:
                        self.account.cash_usd += dust
                        self.account.margin_usd -= dust
                else:
                    position.notional_usd = position.qty * \
                        (position.entry_price or 0.0)
            position.net_pnl = (position.gross_pnl - position.fees_usd
                                - position.funding_usd)
            self._ledger(position.position_id, quote.ts_ms, "fees", -fee,
                         order.order_id, fill_id)
            if order.kind == "exit":
                self._ledger(position.position_id, quote.ts_ms,
                             "gross_pnl", gross, order.order_id, fill_id)
            self._save_order(order)
            self._save_position(position)
            self._save_account()
        return {"fill_id": fill_id, "order_id": order.order_id,
                "position_id": position.position_id, "kind": order.kind,
                "symbol": order.symbol, "qty": qty, "price": price,
                "reference_price": reference, "fee_usd": fee,
                "slippage_usd": slippage_usd, "gross_pnl": gross,
                "order_status": order.status, "ts_ms": quote.ts_ms}

    def _expire_entry(self, order: PaperOrder, ts_ms: int) -> bool:
        expiry = self.s.paper_order_expiry_s
        if expiry <= 0 or order.kind != "entry" \
                or order.status != "pending":
            return False
        if ts_ms - order.created_ts_ms < expiry * 1000:
            return False
        position = self._position(order.position_id)
        order.status = "partial" if order.filled_qty > EPS else "cancelled"
        order.reason = "entry_expired"
        order.updated_ts_ms = ts_ms
        with self.store.conn:
            self._save_order(order)
            if position is not None and position.qty <= EPS:
                position.status = "cancelled"
                position.exit_reason = "entry_expired"
                self._save_position(position)
            self._audit(ts_ms, "paper_order_expired", {
                "order_id": order.order_id, "status": order.status})
        return True

    def cancel_order(self, order_id: str, ts_ms: int,
                     reason: str = "cancelled") -> Optional[PaperOrder]:
        row = self.store.conn.execute(
            "SELECT * FROM orders WHERE order_id=? AND account_id=?",
            (order_id, self.account_id)).fetchone()
        if row is None:
            return None
        order = self._order_from_row(row)
        if order.status != "pending":
            return order
        order.status = "partial" if order.filled_qty > EPS else "cancelled"
        order.reason = reason
        order.updated_ts_ms = ts_ms
        position = self._position(order.position_id)
        with self.store.conn:
            self._save_order(order)
            if position is not None and order.kind == "entry" \
                    and position.qty <= EPS:
                position.status = "cancelled"
                position.exit_reason = reason
                self._save_position(position)
            self._audit(ts_ms, "paper_order_cancelled", {
                "order_id": order_id, "reason": reason})
        return order

    # ------------------------------------------------------- quote flow
    def _accrue_funding(self, position: PaperPosition,
                        quote: PaperQuote) -> None:
        if position.status != "open" or position.qty <= EPS:
            return
        last = position.last_funding_ts_ms
        if last is None:
            position.last_funding_ts_ms = quote.ts_ms
            with self.store.conn:
                self._save_position(position)
            return
        if quote.ts_ms <= last:
            return
        rate = quote.funding_rate if quote.funding_rate is not None \
            else position.funding_rate
        interval = quote.fee_interval_s or position.fee_interval_s \
            or 28_800
        position.last_funding_ts_ms = quote.ts_ms
        if quote.funding_rate is not None:
            position.funding_rate = quote.funding_rate
        if quote.fee_interval_s:
            position.fee_interval_s = quote.fee_interval_s
        if rate is None or interval <= 0:
            with self.store.conn:
                self._save_position(position)
            return
        held_frac = (quote.ts_ms - last) / 1000.0 / interval
        cost = (position.sign * rate * self.s.shadow_funding_mult
                * held_frac * position.notional_usd)
        if abs(cost) <= EPS:
            with self.store.conn:
                self._save_position(position)
            return
        with self.store.conn:
            self.account.cash_usd -= cost
            self.account.realized_pnl_usd -= cost
            self.account.funding_usd += cost
            self.account.updated_ts_ms = quote.ts_ms
            position.funding_usd += cost
            position.net_pnl = (position.gross_pnl - position.fees_usd
                                - position.funding_usd)
            self._ledger(position.position_id, quote.ts_ms, "funding",
                         -cost, note="paper simulated funding accrual")
            self._save_position(position)
            self._save_account()

    def _exit_trigger(self, position: PaperPosition, quote: PaperQuote
                      ) -> Optional[tuple[str, float]]:
        """(reason, raw trigger price); SL wins any SL/TP ambiguity."""
        if position.entry_ts_ms is None \
                or quote.ts_ms <= position.entry_ts_ms:
            return None
        lo = quote.low if quote.low is not None else quote.last_price
        hi = quote.high if quote.high is not None else quote.last_price
        assert position.stop_loss is not None
        assert position.take_profit is not None
        if position.direction == LONG:
            if lo <= position.stop_loss:
                return "stop_loss", position.stop_loss
            if hi >= position.take_profit:
                return "take_profit", position.take_profit
        else:
            if hi >= position.stop_loss:
                return "stop_loss", position.stop_loss
            if lo <= position.take_profit:
                return "take_profit", position.take_profit
        if quote.ts_ms - position.entry_ts_ms \
                >= self.s.shadow_timeout_s * 1000:
            return "timeout", quote.last_price
        return None

    def _create_exit_order(self, position: PaperPosition, ts_ms: int,
                           reason: str) -> PaperOrder:
        client_id = _hash_id("paper-exit", self.account_id,
                             position.position_id, reason)
        existing = self._order_by_client_id(client_id)
        if existing is not None and existing.status == "pending":
            return existing
        if existing is not None:
            # A prior exit for this reason finished but qty remains
            # (e.g. re-flatten): suffix by existing exit count.
            n = self.store.conn.execute(
                "SELECT COUNT(*) FROM orders WHERE position_id=? "
                "AND kind='exit'", (position.position_id,)).fetchone()[0]
            client_id = _hash_id("paper-exit", self.account_id,
                                 position.position_id, reason, n)
            existing = self._order_by_client_id(client_id)
            if existing is not None:
                return existing
        order = PaperOrder(
            order_id=client_id, client_order_id=client_id,
            account_id=self.account_id, signal_id=position.signal_id,
            position_id=position.position_id, symbol=position.symbol,
            category=position.category, hypothesis=position.hypothesis,
            direction=position.direction, kind="exit",
            side="sell" if position.direction == LONG else "buy",
            qty=position.qty, reason=reason, created_ts_ms=ts_ms,
            updated_ts_ms=ts_ms, metadata={"simulated": True})
        with self.store.conn:
            self._save_order(order)
            self._audit(ts_ms, "paper_exit_created", {
                "position_id": position.position_id, "reason": reason,
                "qty": position.qty})
        return order

    def process_quote(self, quote: PaperQuote) -> list[dict]:
        """Advance funding/marks/exits/entries for one symbol quote."""
        if quote.last_price <= 0:
            return []
        # Out-of-order quotes never reprice fills/marks. Equal-ts
        # quotes are allowed (an order may have been created from
        # that same quote); per-order attempt stamps stop duplicates.
        row = self.store.conn.execute(
            "SELECT MAX(ts) FROM ("
            " SELECT MAX(last_attempt_ts) ts FROM orders "
            "  WHERE account_id=? AND symbol=? "
            " UNION ALL SELECT MAX(mark_ts) FROM paper_positions "
            "  WHERE account_id=? AND symbol=?)",
            (self.account_id, quote.symbol, self.account_id,
             quote.symbol)).fetchone()
        if row and row[0] is not None and quote.ts_ms < int(row[0]):
            return []
        fills: list[dict] = []
        positions = self.positions(statuses=("open",), symbol=quote.symbol)
        for position in positions:
            self._accrue_funding(position, quote)
        # pending exits first (partial-exit continuation)
        pending = self.orders(statuses=("pending",), symbol=quote.symbol)
        for order in [o for o in pending if o.kind == "exit"]:
            fill = self._attempt_fill(order, quote)
            if fill:
                fills.append(fill)
        # trigger exits; cancel any unfilled entry remainder first
        for position in self.positions(statuses=("open",),
                                       symbol=quote.symbol):
            if any(o.kind == "exit" and o.position_id
                   == position.position_id
                   for o in self.orders(statuses=("pending",),
                                        symbol=quote.symbol)):
                continue
            trigger = self._exit_trigger(position, quote)
            if trigger is None:
                continue
            reason, raw = trigger
            for entry in self.orders(statuses=("pending",),
                                     symbol=quote.symbol):
                if entry.kind == "entry" \
                        and entry.position_id == position.position_id:
                    self.cancel_order(entry.order_id, quote.ts_ms,
                                      reason=f"exit_{reason}")
            order = self._create_exit_order(position, quote.ts_ms, reason)
            fill = self._attempt_fill(order, quote, trigger_price=raw)
            if fill:
                fills.append(fill)
        # entries (never while kill switch is on)
        for order in self.orders(statuses=("pending",),
                                 symbol=quote.symbol):
            if order.kind != "entry":
                continue
            if self.account.kill_switch:
                self.cancel_order(order.order_id, quote.ts_ms,
                                  reason="kill_switch")
                continue
            if self._expire_entry(order, quote.ts_ms):
                continue
            fill = self._attempt_fill(order, quote)
            if fill:
                fills.append(fill)
        # marks last, on the post-fill open set
        for position in self.positions(statuses=("open",),
                                       symbol=quote.symbol):
            if position.mark_ts_ms is not None \
                    and quote.ts_ms < position.mark_ts_ms:
                continue
            position.mark_price = quote.last_price
            position.mark_ts_ms = quote.ts_ms
            position.unrealized_pnl = position.sign * position.qty * (
                quote.last_price - (position.entry_price or 0.0))
            with self.store.conn:
                self._save_position(position)
        return fills

    # ------------------------------------------------------------ controls
    def set_kill_switch(self, enabled: bool, *, flatten: bool = False,
                        ts_ms: Optional[int] = None,
                        quotes: Optional[dict[str, PaperQuote]] = None,
                        source: str = "api") -> dict:
        """Kill switch: blocks/cancels new entries; optionally flattens.

        Flatten creates simulated exit orders immediately and fills
        them on supplied quotes; without quotes they fill on the next
        collected quote per symbol. Every change is audited.
        """
        ts = int(ts_ms or time.time() * 1000)
        self.account.kill_switch = bool(enabled)
        self.account.updated_ts_ms = ts
        with self.store.conn:
            self._save_account()
            self._audit(ts, "paper_kill_switch", {
                "enabled": bool(enabled), "flatten": bool(flatten),
                "source": source})
        cancelled = []
        if enabled:
            for order in self.orders(statuses=("pending",)):
                if order.kind == "entry":
                    self.cancel_order(order.order_id, ts,
                                      reason="kill_switch")
                    cancelled.append(order.order_id)
            if flatten:
                self.flatten(ts_ms=ts, reason="kill_switch",
                             quotes=quotes)
        return {"kill_switch": self.account.kill_switch,
                "cancelled_entries": cancelled,
                "account": self.account_snapshot()}

    def flatten(self, *, ts_ms: Optional[int] = None,
                reason: str = "kill_switch",
                quotes: Optional[dict[str, PaperQuote]] = None
                ) -> list[PaperOrder]:
        ts = int(ts_ms or time.time() * 1000)
        out = []
        for position in self.positions(statuses=("open",)):
            order = self._create_exit_order(position, ts, reason)
            out.append(order)
            if quotes and position.symbol in quotes:
                self._attempt_fill(order, quotes[position.symbol])
        with self.store.conn:
            self._audit(ts, "paper_flatten", {
                "reason": reason,
                "orders": [o.order_id for o in out]})
        return out


# ---------------------------------------------------------- comparison

def _trade_key(t: dict) -> tuple:
    return (t.get("symbol"), t.get("hypothesis"), t.get("direction"),
            t.get("decision_ts_ms") or t.get("entry_ts_ms"))


def _normalize_trade(t: object, slippage_bps: float = 0.0) -> dict:
    if isinstance(t, TradeRecord):
        return t.as_dict()
    if isinstance(t, ShadowPosition):
        assert t.exit_ts_ms is not None and t.exit_price is not None
        return {
            "position_id": t.position_id, "signal_id": t.signal_id,
            "symbol": t.symbol, "category": t.category,
            "hypothesis": t.hypothesis, "direction": t.direction,
            "decision_ts_ms": None, "entry_ts_ms": t.entry_ts_ms,
            "exit_ts_ms": t.exit_ts_ms, "entry_price": t.entry_price,
            "exit_price": t.exit_price, "exit_reason": t.exit_reason,
            "qty": t.qty, "notional_usd": t.notional_usd,
            "leverage": t.leverage, "gross_pnl": t.gross_pnl,
            "fees_usd": t.fees_usd, "funding_usd": t.funding_usd,
            "slippage_est_usd": (slippage_bps / 10_000.0) * (
                t.notional_usd + t.qty * t.exit_price),
            "net_pnl": t.net_pnl,
        }
    if isinstance(t, PaperPosition):
        return {
            "position_id": t.position_id, "signal_id": t.signal_id,
            "symbol": t.symbol, "category": t.category,
            "hypothesis": t.hypothesis, "direction": t.direction,
            "decision_ts_ms": t.decision_ts_ms,
            "entry_ts_ms": t.entry_ts_ms, "exit_ts_ms": t.exit_ts_ms,
            "entry_price": t.entry_price, "exit_price": t.exit_price,
            "exit_reason": t.exit_reason, "qty": t.closed_qty,
            "requested_qty": t.requested_qty,
            "notional_usd": t.closed_qty * (t.entry_price or 0.0),
            "leverage": t.leverage, "gross_pnl": t.gross_pnl,
            "fees_usd": t.fees_usd, "funding_usd": t.funding_usd,
            "slippage_est_usd": t.metadata.get("slippage_usd", 0.0),
            "net_pnl": t.net_pnl,
        }
    if isinstance(t, dict):
        return dict(t)
    raise TypeError(f"unsupported trade type {type(t).__name__}")


def _metrics_for(trades: list[dict], equity_usd: float,
                 start_ms: int, end_ms: int) -> dict:
    records = []
    for t in trades:
        records.append(TradeRecord(
            position_id=str(t.get("position_id") or ""),
            signal_id=str(t.get("signal_id") or ""),
            symbol=str(t.get("symbol") or ""),
            category=str(t.get("category") or ""),
            hypothesis=str(t.get("hypothesis") or ""),
            direction=str(t.get("direction") or ""),
            mode="paper" if t.get("_paper") else "backtest",
            rule_score=t.get("rule_score"),
            decision_ts_ms=t.get("decision_ts_ms"),
            entry_ts_ms=int(t.get("entry_ts_ms") or start_ms),
            exit_ts_ms=int(t.get("exit_ts_ms") or end_ms),
            entry_price=float(t.get("entry_price") or 0.0),
            exit_price=float(t.get("exit_price") or 0.0),
            exit_reason=str(t.get("exit_reason") or ""),
            qty=float(t.get("qty") or 0.0),
            notional_usd=float(t.get("notional_usd") or 0.0),
            leverage=float(t.get("leverage") or 0.0),
            gross_pnl=float(t.get("gross_pnl") or 0.0),
            fees_usd=float(t.get("fees_usd") or 0.0),
            funding_usd=float(t.get("funding_usd") or 0.0),
            slippage_est_usd=float(t.get("slippage_est_usd") or 0.0),
            net_pnl=float(t.get("net_pnl") or 0.0),
            r_multiple=t.get("r_multiple")))
    metrics = compute_metrics(
        records, equity_usd=equity_usd, start_ms=start_ms,
        end_ms=max(end_ms, start_ms + 1))
    keep = ("trades", "wins", "losses", "win_rate", "net_pnl_usd",
            "return_pct", "profit_factor", "expectancy_usd",
            "max_drawdown_usd", "max_drawdown_pct", "fees_usd",
            "funding_usd", "slippage_est_usd", "tiny_sample",
            "sample_note")
    return {k: metrics.get(k) for k in keep if k in metrics}


def compare_paper_backtest(
        paper_trades: Sequence[object],
        backtest_trades: Sequence[object], *,
        start_ms: int, end_ms: int, equity_usd: float,
        slippage_bps: float = 0.0,
        rejected_reasons: Optional[dict[tuple, str]] = None) -> dict:
    """Same-period paper vs backtest metrics + divergence reasons.

    Matching is by (symbol, hypothesis, direction, decision_ts) —
    signal IDs differ between live paper and replay runs, decision
    time does not. Only trades entered inside [start_ms, end_ms)
    count on either side.
    """
    def in_period(t: dict) -> bool:
        ts = t.get("entry_ts_ms")
        return ts is not None and start_ms <= int(ts) < end_ms

    paper = [dict(_normalize_trade(t, slippage_bps), _paper=True)
             for t in paper_trades]
    backtest = [_normalize_trade(t, slippage_bps)
                for t in backtest_trades]
    paper = [t for t in paper if in_period(t)]
    backtest = [t for t in backtest if in_period(t)]
    paper_by_key = {_trade_key(t): t for t in paper}
    backtest_by_key = {_trade_key(t): t for t in backtest}
    matched, missed, extra = [], [], []
    for key, bt in sorted(backtest_by_key.items(),
                          key=lambda kv: str(kv[0])):
        pt = paper_by_key.get(key)
        if pt is None:
            missed.append({
                "key": list(key), "backtest": bt,
                "reason": (rejected_reasons or {}).get(
                    key, "no_paper_trade_in_period")})
            continue
        reasons = []
        if abs(float(pt.get("qty") or 0)
               - float(bt.get("qty") or 0)) > EPS:
            reasons.append("partial_fill_or_size_difference")
        for field_name, code in (
                ("entry_price", "entry_fill_price_difference"),
                ("exit_price", "exit_fill_price_difference"),
                ("fees_usd", "fee_difference"),
                ("funding_usd", "funding_difference"),
                ("slippage_est_usd", "slippage_difference")):
            a, b = float(pt.get(field_name) or 0), \
                float(bt.get(field_name) or 0)
            if abs(a - b) > max(1e-9, abs(b) * 1e-9):
                reasons.append(code)
        if pt.get("exit_reason") != bt.get("exit_reason"):
            reasons.append("exit_reason_difference")
        if pt.get("exit_ts_ms") != bt.get("exit_ts_ms"):
            reasons.append("exit_timing_difference")
        matched.append({
            "key": list(key),
            "paper_net_pnl": pt.get("net_pnl"),
            "backtest_net_pnl": bt.get("net_pnl"),
            "net_pnl_diff": float(pt.get("net_pnl") or 0)
            - float(bt.get("net_pnl") or 0),
            "entry_price_diff": float(pt.get("entry_price") or 0)
            - float(bt.get("entry_price") or 0),
            "exit_price_diff": float(pt.get("exit_price") or 0)
            - float(bt.get("exit_price") or 0),
            "qty_diff": float(pt.get("qty") or 0)
            - float(bt.get("qty") or 0),
            "fees_diff": float(pt.get("fees_usd") or 0)
            - float(bt.get("fees_usd") or 0),
            "funding_diff": float(pt.get("funding_usd") or 0)
            - float(bt.get("funding_usd") or 0),
            "slippage_diff": float(pt.get("slippage_est_usd") or 0)
            - float(bt.get("slippage_est_usd") or 0),
            "reasons": reasons or ["identical_within_tolerance"],
        })
    for key, pt in sorted(paper_by_key.items(), key=lambda kv: str(kv[0])):
        if key not in backtest_by_key:
            extra.append({"key": list(key), "paper": pt,
                          "reason": "no_backtest_trade_in_period"})
    paper_metrics = _metrics_for(paper, equity_usd, start_ms, end_ms)
    backtest_metrics = _metrics_for(backtest, equity_usd, start_ms, end_ms)
    return {
        "period": {"start_ms": start_ms, "end_ms": end_ms},
        "paper": paper_metrics,
        "backtest": backtest_metrics,
        "net_pnl_diff_usd": float(paper_metrics.get("net_pnl_usd") or 0)
        - float(backtest_metrics.get("net_pnl_usd") or 0),
        "matched": matched,
        "missed_in_paper": missed,
        "extra_in_paper": extra,
        "note": "paper fills are simulated/modeled, not "
                "exchange-verified; divergence is expected from "
                "partial fills, account-state sizing, kill switch, "
                "and quote timing",
    }


def paper_trades_from_store(store: SignalsStore, account_id: str,
                            start_ms: int, end_ms: int) -> list[dict]:
    """Closed paper positions in period, with realized slippage."""
    rows = store.conn.execute(
        "SELECT p.*, COALESCE((SELECT SUM(f.slippage_usd) FROM fills f "
        "WHERE f.position_id=p.position_id),0) AS slippage_usd "
        "FROM paper_positions p WHERE p.account_id=? "
        "AND p.status='closed' AND p.entry_ts>=? AND p.entry_ts<? "
        "ORDER BY p.entry_ts, p.position_id",
        (account_id, start_ms, end_ms)).fetchall()
    out = []
    for row in rows:
        pos = PaperTradingEngine._position_from_row(row)
        trade = _normalize_trade(pos)
        trade["slippage_est_usd"] = float(row["slippage_usd"] or 0.0)
        out.append(trade)
    return out


def rejected_reasons_from_store(store: SignalsStore, account_id: str
                                ) -> dict[tuple, str]:
    """Map comparison keys to paper rejection/cancel reasons."""
    out: dict[tuple, str] = {}
    for row in store.conn.execute(
            "SELECT o.symbol, o.hypothesis, o.direction, o.reason, "
            "s.decision_ts FROM orders o "
            "LEFT JOIN signals s ON s.signal_id=o.signal_id "
            "WHERE o.account_id=? AND o.kind='entry' "
            "AND o.status IN ('rejected','cancelled','partial')",
            (account_id,)):
        key = (row["symbol"], row["hypothesis"], row["direction"],
               row["decision_ts"])
        out[key] = row["reason"] or "paper_order_not_filled"
    return out
