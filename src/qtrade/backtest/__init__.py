"""回测引擎。"""
from typing import TYPE_CHECKING, Any

from qtrade.backtest.metrics import compute_metrics

if TYPE_CHECKING:
    from qtrade.backtest.engine import BacktestEngine, BacktestResult

__all__ = ["BacktestEngine", "BacktestResult", "compute_metrics"]


def __getattr__(name: str) -> Any:
    """Pure research imports must not initialize the execution stack."""
    if name in {"BacktestEngine", "BacktestResult"}:
        from qtrade.backtest import engine

        return getattr(engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
