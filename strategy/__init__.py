"""S3 shadow signal engine + S4 backtest (signal-only; nothing executes)."""
from strategy.backtest import (BacktestConfig, BacktestResult,
                               run_backtest_db, run_backtest_events)
from strategy.calibration import fit_isotonic, fit_platt
from strategy.engine import ShadowSignalEngine
from strategy.replay import load_events, replay_events
from strategy.risk import RiskManager
from strategy.store import SignalsStore

__all__ = ["ShadowSignalEngine", "RiskManager", "SignalsStore",
           "load_events", "replay_events", "BacktestConfig",
           "BacktestResult", "run_backtest_db", "run_backtest_events",
           "fit_platt", "fit_isotonic"]
