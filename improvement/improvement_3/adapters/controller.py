"""Independent fixed and future frozen budget-controller adapters."""
from __future__ import annotations

from typing import Protocol

from ..agent.actions import BUDGET_GRID
from ..agent.budget import BudgetManager
from ..agent.fallback import EngineError
from ..agent.state import FeatureBundle, QueryContext


class BudgetController(Protocol):
    def choose(self, context: QueryContext, features: FeatureBundle, allowance: BudgetManager) -> int:
        """Propose K without spending or tuning parameters."""


class FixedBudgetController:
    """A real fixed budget, independent of any learned candidate selector."""
    def __init__(self, k: int = 20) -> None:
        if type(k) is not int or k not in BUDGET_GRID:
            raise ValueError("Unsupported K")
        self.k = k

    def choose(self, context: QueryContext, features: FeatureBundle, allowance: BudgetManager) -> int:
        return self.k


class FrozenBudgetController:
    """Opt-in seam for an already verified real FrozenArtifact, never an OOF table."""
    def __init__(self, artifact: object) -> None:
        from improvement.improvement_2.cross_domain.scripts.run_cross_domain import FrozenArtifact
        if not isinstance(artifact, FrozenArtifact) or artifact.metadata["kind"] != "adaptive_controller":
            raise EngineError("CONTROLLER_UNAVAILABLE")
        self.artifact = artifact

    def choose(self, context: QueryContext, features: FeatureBundle, allowance: BudgetManager) -> int:
        if features.degraded or features.query_pool_schema != "ct2.4-p2-a1-v1":
            raise EngineError("CONTROLLER_UNAVAILABLE")
        return self.artifact.budget(features.query_pool)
