"""S3 shadow + S4 backtest + ML + stage-7 paper + stage-8 execution
preparation (offline mock/paper only; live execution does not exist)."""
from strategy.backtest import (BacktestConfig, BacktestResult,
                               run_backtest_db, run_backtest_events)
from strategy.calibration import fit_isotonic, fit_platt
from strategy.engine import ShadowSignalEngine
from strategy.ml import (InsufficientDataError, MLConfig, MLPredictor,
                         build_dataset_from_db, train_pipeline)
from strategy.execution import (ExecutionEngine, MockExchange,
                                evaluate_live_gates)
from strategy.paper import (PaperQuote, PaperTradingEngine,
                            compare_paper_backtest)
from strategy.replay import load_events, replay_events
from strategy.risk import RiskManager
from strategy.store import SignalsStore

__all__ = ["ShadowSignalEngine", "RiskManager", "SignalsStore",
           "load_events", "replay_events", "BacktestConfig",
           "BacktestResult", "run_backtest_db", "run_backtest_events",
           "fit_platt", "fit_isotonic", "MLConfig", "MLPredictor",
           "InsufficientDataError", "build_dataset_from_db",
           "train_pipeline", "PaperQuote", "PaperTradingEngine",
           "compare_paper_backtest", "ExecutionEngine",
           "MockExchange", "evaluate_live_gates"]
