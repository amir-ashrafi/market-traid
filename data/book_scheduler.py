"""Deterministic two-tier order-book scheduling (S2.2).

The collector has one global sequential request budget. Market data uses
one bulk request per interval; order books get the remaining target budget
(default 0.9 req/s). Within that book budget, a small hot tier (detector
candidates) is polled faster than the baseline deep-book tier.

Scheduling uses stride scheduling: every symbol has a virtual "pass"
value and each selection advances it by ``1 / desired_requests_per_second``.
Always selecting the smallest pass gives deterministic weighted fairness:
long-run request shares match the configured tier shares, every scheduled
symbol is eventually selected (no starvation), and ties are broken by tier,
rank, then symbol name. This module only chooses symbols and tracks age;
HTTP pacing remains the shared resilience limiter's job.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

HOT = "hot"
BASELINE = "baseline"


@dataclass(frozen=True)
class BookScheduleStatus:
    """Per-symbol scheduling/age state for reports and future features."""

    symbol: str
    tier: str
    rank: int
    target_cadence_s: float
    last_attempt_ts_ms: Optional[int]
    last_recv_ts_ms: Optional[int]
    age_s: Optional[float]
    stale: bool
    attempts: int
    successes: int


@dataclass
class _Entry:
    symbol: str
    tier: str
    rank: int
    cadence_s: float
    pass_value: float
    last_attempt_ts_ms: Optional[int] = None
    last_recv_ts_ms: Optional[int] = None
    attempts: int = 0
    successes: int = 0


class TwoTierBookScheduler:
    """Weighted-fair hot/baseline order-book scheduler.

    ``budget_rps`` is the total target order-book request rate and
    ``hot_share`` is the fraction of that budget reserved for the hot tier
    when both tiers are non-empty. If only one tier has symbols it receives
    the whole budget. Example defaults (0.9 req/s, 50% hot, 3 hot,
    20 baseline): hot cadence ~= 6.7s/symbol, baseline ~= 44.4s/symbol.
    """

    def __init__(self, budget_rps: float = 0.9,
                 hot_share: float = 0.5) -> None:
        if budget_rps <= 0:
            raise ValueError("book budget_rps must be > 0")
        if not 0.0 < hot_share < 1.0:
            raise ValueError("book hot_share must be in (0, 1)")
        self.budget_rps = float(budget_rps)
        self.hot_share = float(hot_share)
        self._entries: dict[str, _Entry] = {}
        self._hot: list[str] = []
        self._baseline: list[str] = []

    @property
    def hot_symbols(self) -> list[str]:
        return list(self._hot)

    @property
    def baseline_symbols(self) -> list[str]:
        return list(self._baseline)

    @property
    def symbols(self) -> list[str]:
        return [*self._hot, *self._baseline]

    def __bool__(self) -> bool:
        return bool(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def tier_rates(self) -> dict[str, float]:
        """Total requests/second allocated to each non-empty tier."""
        if self._hot and self._baseline:
            return {
                HOT: self.budget_rps * self.hot_share,
                BASELINE: self.budget_rps * (1.0 - self.hot_share),
            }
        if self._hot:
            return {HOT: self.budget_rps}
        if self._baseline:
            return {BASELINE: self.budget_rps}
        return {}

    def cadence_s(self, symbol: str) -> Optional[float]:
        entry = self._entries.get(symbol)
        return entry.cadence_s if entry else None

    def tier_of(self, symbol: str) -> Optional[str]:
        entry = self._entries.get(symbol)
        return entry.tier if entry else None

    def update(self, hot: Iterable[str], baseline: Iterable[str]) -> None:
        """Replace tier membership, preserving fairness/age state for
        symbols that remain scheduled. Hot membership wins if a symbol is
        accidentally supplied in both tiers; duplicates are ignored."""
        hot_list = list(dict.fromkeys(hot))
        hot_set = set(hot_list)
        baseline_list = [s for s in dict.fromkeys(baseline)
                         if s not in hot_set]
        self._hot = hot_list
        self._baseline = baseline_list
        rates = self.tier_rates()
        counts = {HOT: len(hot_list), BASELINE: len(baseline_list)}
        frontier = min((e.pass_value for e in self._entries.values()),
                       default=0.0)
        new_entries: dict[str, _Entry] = {}
        for tier, symbols in ((HOT, hot_list), (BASELINE, baseline_list)):
            if not symbols:
                continue
            per_symbol_rate = rates[tier] / counts[tier]
            cadence = 1.0 / per_symbol_rate
            for rank, symbol in enumerate(symbols):
                old = self._entries.get(symbol)
                if old is not None:
                    # Keep the virtual pass and age history. A tier change
                    # changes only the future stride (cadence), so a newly
                    # hot symbol is accelerated without resetting fairness
                    # for every other symbol.
                    old.tier = tier
                    old.rank = rank
                    old.cadence_s = cadence
                    new_entries[symbol] = old
                else:
                    # Stagger new symbols across one cadence instead of
                    # making the whole tier due at the same instant.
                    offset = cadence * rank / max(len(symbols), 1)
                    new_entries[symbol] = _Entry(
                        symbol=symbol, tier=tier, rank=rank,
                        cadence_s=cadence, pass_value=frontier + offset)
        self._entries = new_entries

    def next_symbol(self) -> Optional[str]:
        """Select and advance the next symbol, or None when empty."""
        if not self._entries:
            return None
        entry = min(
            self._entries.values(),
            key=lambda e: (
                e.pass_value,
                0 if e.tier == HOT else 1,
                e.rank,
                e.symbol,
            ),
        )
        entry.pass_value += entry.cadence_s
        return entry.symbol

    def seed_last_recv(self, symbol: str, recv_ts_ms: Optional[int]) -> None:
        """Seed age state from stored recv-stamped books after a restart.
        Legacy/request-start rows must not be passed here."""
        entry = self._entries.get(symbol)
        if entry is not None and recv_ts_ms is not None:
            if entry.last_recv_ts_ms is None \
                    or recv_ts_ms > entry.last_recv_ts_ms:
                entry.last_recv_ts_ms = int(recv_ts_ms)

    def record_attempt(self, symbol: str, ts_ms: int,
                       recv_ts_ms: Optional[int] = None,
                       success: bool = False) -> None:
        entry = self._entries.get(symbol)
        if entry is None:
            return
        entry.attempts += 1
        entry.last_attempt_ts_ms = int(ts_ms)
        if success and recv_ts_ms is not None:
            entry.successes += 1
            if entry.last_recv_ts_ms is None \
                    or recv_ts_ms > entry.last_recv_ts_ms:
                entry.last_recv_ts_ms = int(recv_ts_ms)

    def status(self, now_ms: int,
               stale_after_s: float) -> list[BookScheduleStatus]:
        """Age/staleness for every scheduled symbol. A symbol with no
        recv-stamped valid book is explicitly stale with age=None; it is
        never silently treated as fresh."""
        out: list[BookScheduleStatus] = []
        for symbol in self.symbols:
            e = self._entries[symbol]
            age = None
            if e.last_recv_ts_ms is not None:
                age = max(0.0, (now_ms - e.last_recv_ts_ms) / 1000.0)
            out.append(BookScheduleStatus(
                symbol=symbol,
                tier=e.tier,
                rank=e.rank,
                target_cadence_s=e.cadence_s,
                last_attempt_ts_ms=e.last_attempt_ts_ms,
                last_recv_ts_ms=e.last_recv_ts_ms,
                age_s=age,
                stale=age is None or age > stale_after_s,
                attempts=e.attempts,
                successes=e.successes,
            ))
        return out
