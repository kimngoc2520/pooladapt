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


class FrozenAnchorSelector:
    """Request-local adapter to the immutable F5 implementation; no encoding.

    The provider returns already verified corpus vectors in requested ID order.
    Prepare once on the complete RRF pool; never recompute anchors on a remainder.
    """
    version = 'f5-anchor-equal-weight-forced-v1'

    def __init__(self, vector_provider: Any) -> None:
        self.vector_provider = vector_provider
        self.ordered: tuple[str, ...] = ()
        self.request_id: str | None = None
        self.telemetry: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_dense(cls, dense: Any) -> FrozenAnchorSelector:
        """Reference a preloaded dense cache, with no model initialization."""
        vectors = getattr(dense, '_document_embeddings', None)
        ids = getattr(dense, 'document_ids', None)
        if vectors is None or ids is None or len(ids) != len(set(ids)):
            raise EngineError('SELECTOR_UNAVAILABLE')
        index = {doc: i for i, doc in enumerate(ids)}
        return cls(lambda requested: vectors[[index[doc] for doc in requested]])

    def prepare(self, context: QueryContext, pool: list[dict[str, Any]]) -> None:
        """Use exact F5 float64 re-normalization and full cosine matrix."""
        import numpy as np
        from improvement.pooladapt_router.src.cache_adapter import Candidate
        from improvement.pooladapt_router.src.strategies import order
        if not pool:
            raise EngineError('INVALID_SELECTION')
        candidates = [Candidate(row['id'], row['rank'], row['rrf_score'],
                                row.get('bm25_rank'), row.get('dense_rank')) for row in pool]
        vectors = np.asarray(self.vector_provider([row.doc_id for row in candidates]), dtype=np.float64)
        if (vectors.shape != (len(pool), 384) or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-4)):
            raise EngineError('INVALID_SELECTION')
        vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        similarity = np.clip(vectors @ vectors.T, 0, 1)
        self.ordered = tuple(order(candidates, 'anchor', similarity))
        # Observability only: reuse the same matrix and canonical normalization.
        # Selection itself remains exclusively the canonical order() above.
        from src.baselines.pace_ef import normalize_rrf_scores
        anchors = []
        for field in ('bm25_rank', 'dense_rank'):
            available = [i for i, row in enumerate(candidates) if getattr(row, field) is not None]
            index = min(available, key=lambda i: (getattr(candidates[i], field), candidates[i].rrf_rank, candidates[i].doc_id)) if available else 0
            if index not in anchors:
                anchors.append(index)
        mean_similarity = similarity[:, anchors].mean(axis=1)
        rho = normalize_rrf_scores([row.rrf_score for row in candidates])
        self.telemetry = {row.doc_id: {'anchor_similarity': float(mean_similarity[i]),
                                      'selector_score': float(.5*rho[i]+.5*mean_similarity[i]),
                                      'selector_identity': self.version, 'mandatory_anchor': i in anchors}
                          for i, row in enumerate(candidates)}
        self.request_id = context.request_id

    def select(self, context: QueryContext, pool: list[dict[str, Any]], features: FeatureBundle, k: int) -> list[str]:
        """Take the next K eligible IDs from the once-prepared nested order."""
        if self.request_id != context.request_id:
            raise EngineError('INVALID_SELECTION')
        eligible = {row['id'] for row in pool}
        ids = [doc for doc in self.ordered if doc in eligible][:k]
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
