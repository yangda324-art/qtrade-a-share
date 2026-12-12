"""风控引擎：硬规则、可否决任意 Agent 决策。"""
from typing import TYPE_CHECKING, Any

from qtrade.risk.policies import RiskPolicies, load_risk_policies

if TYPE_CHECKING:
    from qtrade.risk.engine import RiskDecision, RiskEngine

__all__ = ["RiskEngine", "RiskDecision", "RiskPolicies", "load_risk_policies"]


def __getattr__(name: str) -> Any:
    """Board-rule imports alone do not start execution logging."""
    if name in {"RiskEngine", "RiskDecision"}:
        from qtrade.risk import engine

        return getattr(engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
