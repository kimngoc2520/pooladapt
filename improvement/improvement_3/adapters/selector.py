"""Exact original-pool selection; no fabricated learned capability."""
from __future__ import annotations

import math
from typing import Any, Protocol

from src.pooladapt.selector import select_rrf_prefix
from ..agent.actions import BUDGET_GRID
from ..agent.fallback import EngineError
from ..agent.state import FeatureBundle, QueryContext


def validate_selection(ids: list[str], pool: list[dict[str, Any]], k: int, *, require_grid: bool = True) -> None:
    """Reject partial, foreign or duplicate IDs before any CE budget spend."""
    if (type(k) is not int or not 1 <= k <= 100 or (require_grid and k not in BUDGET_GRID) or len(ids) != k or len(set(ids)) != k
            or any(type(x) is not str for x in ids) or not set(ids) <= {row['id'] for row in pool}):
        raise EngineError("INVALID_SELECTION")


class CandidateSelector(Protocol):
    def select(self, context: QueryContext, pool: list[dict[str, Any]], features: FeatureBundle, k: int) -> list[str]:
        """Return exactly K original document IDs."""


class FixedPrefixSelector:
    """Use the existing real RRF-prefix selection function."""
    def select(self, context: QueryContext, pool: list[dict[str, Any]], features: FeatureBundle, k: int) -> list[str]:
        try:
            ids = [row['id'] for row in select_rrf_prefix(pool, k)]
        except (ValueError, KeyError) as error:
            raise EngineError("INVALID_SELECTION") from error
        validate_selection(ids, pool, k)
        return ids


class LearnedCandidateSelector:
    """Future verified-artifact adapter; construction does not train or load mocks."""
    def __init__(self, artifact: object) -> None:
        from improvement.improvement_2.cross_domain.scripts.run_cross_domain import FrozenArtifact
        if not isinstance(artifact, FrozenArtifact) or artifact.metadata['kind'] != 'candidate_scorer':
            raise EngineError("SELECTOR_UNAVAILABLE")
        self.artifact = artifact

    def select(self, context: QueryContext, pool: list[dict[str, Any]], features: FeatureBundle, k: int) -> list[str]:
        if features.degraded or len(features.candidates) != len(pool):
            raise EngineError("INVALID_SELECTION")
        response = self.artifact.score(context.request_id, features.candidates)
        if response.query_id != context.request_id or response.document_ids != [row['id'] for row in pool]:
            raise EngineError("INVALID_SELECTION")
        if len(response.scores) != len(pool) or not all(math.isfinite(x) for x in response.scores):
            raise EngineError("INVALID_SELECTION")
        order = sorted(range(len(pool)), key=lambda i: (-response.scores[i], pool[i]['rank'], pool[i]['id']))
        ids = [pool[i]['id'] for i in order[:k]]
        validate_selection(ids, pool, k)
        return ids
