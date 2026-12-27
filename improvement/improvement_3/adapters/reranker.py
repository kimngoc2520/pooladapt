"""Existing CE inference with conservative ledgers and owned in-memory caching."""
from __future__ import annotations

import math
import copy
import threading
from collections.abc import Mapping
from typing import Any

from src.reranking.cross_encoder import CrossEncoderReranker
from ..agent.budget import BudgetManager
from ..agent.fallback import EngineError
from ..agent.state import QueryContext, digest
from .selector import validate_selection


def tiered_ranking(pool: list[dict[str, Any]], scores: Mapping[str, float]) -> list[dict[str, Any]]:
    """Order compatible CE-scored rows first, then untouched original RRF rows."""
    scored = [dict(x, reranker_score=float(scores[x['id']])) for x in pool if x['id'] in scores]
    if not all(math.isfinite(x['reranker_score']) for x in scored):
        raise EngineError("RERANK_FAILED")
    scored.sort(key=lambda x: (-x['reranker_score'], x['rank'], x['id']))
    return scored + [dict(x) for x in pool if x['id'] not in scores]


class CrossEncoderAdapter:
    """Serialize cache probe/admission/dispatch; never write a scientific cache.

    Namespace must bind corpus content, weights, tokenizer and preprocessing.
    Optional shared scores are a caller-provided read-only Mapping, not a SQLite
    constructor. Misses live only in this adapter's owned memory.
    """
    def __init__(self, reranker: CrossEncoderReranker, namespace: dict[str, Any],
                 shared_scores: Mapping[str, float] | None = None) -> None:
        required = {'corpus_sha256', 'model_id', 'model_revision', 'weights_sha256', 'preprocessing'}
        if not required <= namespace.keys():
            raise ValueError("Complete CE namespace identity required")
        if getattr(reranker, '_model', None) is None:
            raise EngineError('RESOURCE_UNAVAILABLE')  # Never trigger implicit model construction/download.
        self.namespace_id = digest(namespace)
        self.identity = copy.deepcopy(namespace)
        self.reranker = reranker
        self.shared = shared_scores if shared_scores is not None else {}
        self._owned: dict[str, float] = {}
        self._lock = threading.Lock()

    def pair_key(self, query: str, row: dict[str, Any]) -> str:
        """Use exact query and actual CE document text, not external query ID."""
        return digest({'namespace': self.namespace_id, 'query': query, 'id': row['id'],
                       'document': CrossEncoderReranker._document_text(row)})

    def required_attempts(self, context: QueryContext, rows: list[dict[str, Any]], *, timeout: float = 0) -> int:
        """Read-only cache preview; score() still performs authoritative admission."""
        if not self._lock.acquire(timeout=timeout):raise EngineError('DEADLINE_EXCEEDED')
        try:
            values=[self._owned.get(self.pair_key(context.active_query,row),self.shared.get(self.pair_key(context.active_query,row))) for row in rows]
            if any(v is not None and not math.isfinite(float(v)) for v in values):
                raise EngineError('CACHE_INTEGRITY_ERROR')
            return sum(v is None for v in values)
        finally:
            self._lock.release()

    def score(self, context: QueryContext, selected_ids: list[str], pool: list[dict[str, Any]],
              allowance: BudgetManager, *, outcomes: dict[str, str] | None = None) -> dict[str, float]:
        """Charge before dispatch, validate atomically, discard late/partial output."""
        # A full fallback can have e.g. 90 previously unscored pairs, not grid K.
        validate_selection(selected_ids, pool, len(selected_ids), require_grid=False)
        by_id = {x['id']: x for x in pool}
        selected = [by_id[x] for x in selected_ids]
        if not self._lock.acquire(timeout=allowance.remaining_seconds()):
            raise EngineError("DEADLINE_EXCEEDED")
        try:
            allowance.check_deadline()
            keys = [self.pair_key(context.active_query, x) for x in selected]
            found = [self._owned.get(key, self.shared.get(key)) for key in keys]
            if any(x is not None and not math.isfinite(float(x)) for x in found):
                raise EngineError("CACHE_INTEGRITY_ERROR")
            missing = [x for x, value in zip(selected, found) if value is None]
            allowance.admit_pairs(keys, len(missing))
            scores: dict[str, float] = {}
            if missing:
                try:
                    ranked = self.reranker.rerank(context.active_query, missing, top_k=len(missing))
                    if len(ranked) != len(missing) or len({x['id'] for x in ranked}) != len(missing):
                        raise ValueError("Misaligned scores")
                    scores = {x['id']: float(x['reranker_score']) for x in ranked}
                    if set(scores) != {x['id'] for x in missing} or not all(math.isfinite(x) for x in scores.values()):
                        raise ValueError("Invalid scores")
                except Exception as error:
                    allowance.finish_pairs(len(missing), success=False)
                    raise EngineError("RERANK_FAILED") from error
                allowance.finish_pairs(len(missing), success=True)
            allowance.check_deadline()  # Synchronous calls may finish late; never publish their output.
            if outcomes is not None:
                outcomes.update({row['id']: 'hit' if value is not None else 'miss'
                                 for row, value in zip(selected, found)})
            for key, row, value in zip(keys, selected, found):
                if value is None:
                    self._owned[key] = scores[row['id']]
            return {row['id']: float(value if value is not None else scores[row['id']])
                    for row, value in zip(selected, found)}
        finally:
            self._lock.release()
