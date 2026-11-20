"""Session-scoped reporting tests (fixture data, offline).

Sessions split at gaps > 10 min; gaps/rows-per-day/growth use the LATEST
continuous session only; per-cycle coverage is measured from the DB.
"""
from __future__ import annotations

import report as report_module
from config.settings import Settings
from data.models import MarketSnapshot, SymbolInfo
from data.quality import detect_gaps, detect_sessions
from data.storage import Storage

MIN = 60_000


def snap(symbol: str, ts_ms: int, price: float = 100.0,
         turnover: float = 1.0) -> MarketSnapshot:
    return MarketSnapshot(
        symbol=symbol, ts_ms=ts_ms, last_price=price, marked_price=price,
        underlying_price=price, funding_rate=0.0001, next_fee_time_ms=None,
        fee_interval_s=14400, volume_24h=1.0, turnover_24h=turnover,
        open_24h=price, high_24h=price, low_24h=price,
        last_time_s=ts_ms // 1000, instrument_status="2")


def sym(name: str) -> SymbolInfo:
    return SymbolInfo(symbol=name, base=name.replace("USDT", ""), price_tick=0.01,
                      volume_tick=0.1, min_order_volume=1.0,
                      max_order_volume=100.0, min_order_cost=1.0,
                      max_leverage=20.0, price_limit_upper=0.05,
                      price_limit_lower=0.05)


# --------------------------------------------------------------- sessions ----

def test_detect_sessions_splits_at_10_minutes():
    s = Storage(":memory:")
    # session 1: 3 batches at 0/10s/20s; then 20 min later session 2
    s.save_market([snap("A", 0), snap("B", 0), snap("A", 10_000),
                   snap("B", 10_000), snap("A", 20_000), snap("B", 20_000),
                   snap("A", 1_220_000), snap("B", 1_220_000),
                   snap("A", 1_230_000)])
    sessions = detect_sessions(s.conn, "lbank_market", gap_s=600)
    assert len(sessions) == 2
    first, latest = sessions
    assert (first.start_ms, first.end_ms) == (0, 20_000)
    assert first.batches == 3 and first.rows == 6 and first.symbols == 2
    assert first.duration_s == 20.0
    assert latest.start_ms == 1_220_000 and latest.end_ms == 1_230_000
    assert latest.batches == 2 and latest.rows == 3 and latest.symbols == 2
    assert latest.avg_cycle_s == 10.0
    s.close()


def test_detect_sessions_single_batch_and_empty():
    s = Storage(":memory:")
    assert detect_sessions(s.conn, "lbank_market") == []
    s.save_market([snap("A", 5_000)])
    sessions = detect_sessions(s.conn, "lbank_market")
    assert len(sessions) == 1 and sessions[0].duration_s == 0
    assert sessions[0].avg_cycle_s == 0
    s.close()


def test_detect_sessions_exactly_10_minutes_not_split():
    s = Storage(":memory:")
    s.save_market([snap("A", 0), snap("A", 600_000), snap("A", 1_200_000)])
    assert len(detect_sessions(s.conn, "lbank_market", gap_s=600)) == 1
    s.close()


# ------------------------------------------------------------- gap bounds ----

def test_detect_gaps_respects_session_window():
    s = Storage(":memory:")
    s.save_market([snap("A", 0), snap("A", 10_000),          # session 1
                   snap("A", 1_000_000),                     # session 2 start
                   snap("A", 1_040_000)])                    # 40s in-session gap
    # unbounded: sees the 990s inter-session gap + 40s gap
    unbounded = detect_gaps(s.conn, "lbank_market", 10.0, 3)
    assert len(unbounded) == 2
    # latest-session window only: just the 40s gap
    scoped = detect_gaps(s.conn, "lbank_market", 10.0, 3,
                         since_ms=1_000_000, until_ms=1_040_000)
    assert len(scoped) == 1 and scoped[0].gap_s == 40.0
    s.close()


# ----------------------------------------------------------------- report ----

def _gap_db(tmp_path):
    p = tmp_path / "sessions.db"
    s = Storage(p)
    s.save_symbols([sym("AUSDT"), sym("BUSDT"), sym("CUSDT"), sym("DUSDT")])
    # session 1 (earlier): A, B, C
    s.save_market([snap("AUSDT", 0), snap("BUSDT", 0), snap("CUSDT", 0),
                   snap("AUSDT", 10_000), snap("BUSDT", 10_000),
                   snap("CUSDT", 10_000)])
    # session 2 (latest, 20 min later): A, B only; A has a 40s gap
    base = 1_220_000
    for t in (0, 10_000, 20_000, 30_000, 40_000):
        s.save_market([snap("AUSDT", base + t), snap("BUSDT", base + t)])
    # remove A from the middle batches to create an in-session 40s gap
    s.conn.execute("DELETE FROM lbank_market WHERE symbol='AUSDT' AND ts IN (?,?,?)",
                   (base + 10_000, base + 20_000, base + 30_000))
    s.conn.execute("DELETE FROM lbank_funding WHERE symbol='AUSDT' AND ts IN (?,?,?)",
                   (base + 10_000, base + 20_000, base + 30_000))
    s.conn.commit()
    s.close()
    return p


def test_report_sessions_and_latest_session_gaps(tmp_path):
    db = _gap_db(tmp_path)
    text = report_module.report(db, settings=Settings())
    assert "Collection sessions" in text
    assert "#1:" in text and "#2:" in text and "<-- LATEST" in text
    assert "downtime between sessions" in text
    # latest-session gap: A 40s; the 20-min inter-session gap must NOT appear
    assert "longest: AUSDT 40s" in text
    assert "1180" not in text  # inter-session gap (1180s) excluded
    # per-cycle coverage: 4 listed, C dropped, D never returned
    assert "2 in the latest batch; 4 instruments listed; 3 distinct" in text
    assert "1 never returned since collection began, 1 appeared earlier" in text
    assert "CUSDT (last" in text
    # B appears every cycle; A misses 2 -> exactly 1 short symbol
    assert "1 symbol(s) have fewer rows than the session's 5 batches" in text


def test_report_rows_per_day_uses_latest_session(tmp_path):
    p = tmp_path / "rate.db"
    s = Storage(p)
    # 7 batches x 2 symbols over exactly 1h (10-min spacing) -> 14 rows/h
    for i in range(7):
        t = i * 600_000
        s.save_market([snap("A", t), snap("B", t)])
    s.close()
    text = report_module.report(p, settings=Settings())
    assert "Latest continuous session" in text
    assert "lbank_market: 14 rows in session, 336 rows/day" in text
    assert "whole-DB average" in text  # span >= 1h
    s.close()


def test_report_marks_short_span_as_rough(tmp_path):
    p = tmp_path / "short.db"
    s = Storage(p)
    s.save_market([snap("A", 0), snap("A", 10_000), snap("A", 20_000)])
    s.close()
    text = report_module.report(p, settings=Settings())
    assert "(span < 1h: rough)" in text
    assert "whole-DB average" not in text
