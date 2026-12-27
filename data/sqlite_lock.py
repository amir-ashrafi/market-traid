"""Bounded retry helpers for SQLite write-lock contention.

The live collector writes bot.db every ~10s while retention aggregation
runs as a separate process against the same file. WAL allows one writer
at a time; ``busy_timeout`` alone was not enough in production:

- a deferred read-then-write transaction cannot upgrade its snapshot
  once another writer commits (SQLITE_BUSY_SNAPSHOT, surfaced as
  "database is locked" immediately, ignoring busy_timeout), and
- a writer holding the lock longer than busy_timeout makes the other
  side fail outright.

Rules enforced by callers using these helpers: acquire the write lock
up front with BEGIN IMMEDIATE (never read-then-upgrade), keep write
transactions short (compute outside them), and retry lock failures
with bounded backoff instead of dying.
"""
from __future__ import annotations

import logging
import random
import sqlite3
import time
from typing import Callable, TypeVar

log = logging.getLogger("sqlite_lock")

T = TypeVar("T")

DEFAULT_LOCK_MAX_WAIT_S = 30.0


def is_lock_error(exc: BaseException) -> bool:
    """True for SQLITE_BUSY / SQLITE_LOCKED style failures only."""
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    text = str(exc).lower()
    return "locked" in text or "busy" in text


def retry_locked(fn: Callable[[], T], *, what: str,
                 max_wait_s: float = DEFAULT_LOCK_MAX_WAIT_S,
                 initial_delay_s: float = 0.05,
                 max_delay_s: float = 2.0,
                 sleep: Callable[[float], None] = time.sleep) -> T:
    """Run ``fn`` retrying only lock errors, with exponential backoff
    and jitter, until ``max_wait_s`` of waiting has elapsed. The last
    lock error (or any non-lock error) propagates. ``fn`` must be safe
    to re-run after a lock failure (e.g. BEGIN IMMEDIATE, a commit, or
    an idempotent upsert batch inside its own transaction)."""
    deadline = time.monotonic() + max(0.0, max_wait_s)
    delay = initial_delay_s
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except BaseException as exc:
            if not is_lock_error(exc):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                log.error("%s: database still locked after %d attempts "
                          "(%.1fs budget): %s", what, attempt, max_wait_s,
                          exc)
                raise
            wait = min(delay * random.uniform(0.5, 1.5), remaining)
            log.warning("%s: database locked (attempt %d), retrying "
                        "in %.2fs", what, attempt, wait)
            sleep(wait)
            delay = min(delay * 2, max_delay_s)


def begin_immediate(conn: sqlite3.Connection, *, what: str,
                    max_wait_s: float = DEFAULT_LOCK_MAX_WAIT_S) -> None:
    """BEGIN IMMEDIATE with bounded lock retry. Caller must not already
    be in a transaction."""
    retry_locked(lambda: conn.execute("BEGIN IMMEDIATE"),
                 what=f"{what} BEGIN IMMEDIATE", max_wait_s=max_wait_s)


def commit_with_retry(conn: sqlite3.Connection, *, what: str,
                      max_wait_s: float = DEFAULT_LOCK_MAX_WAIT_S) -> None:
    retry_locked(conn.commit, what=f"{what} commit",
                 max_wait_s=max_wait_s)


def rollback_quietly(conn: sqlite3.Connection) -> None:
    try:
        conn.rollback()
    except sqlite3.Error:
        pass
