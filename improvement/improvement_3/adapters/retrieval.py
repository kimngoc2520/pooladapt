"""Preloaded hybrid retrieval; no dataset loading, model downloads or indexing."""
from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any, Protocol

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.rrf import fuse_ranked_lists
from ..agent.fallback import EngineError
from ..agent.state import FeatureBundle, QueryContext, RetrievalResult


class Retriever(Protocol):
    def retrieve(self, context: QueryContext) -> RetrievalResult:
        """Return the current pool and schema-aligned pre-CE features."""


def validate_result(result: RetrievalResult, request_id: str) -> None:
    """Validate pool and candidate alignment without requiring 100 synthetic rows."""
    pool = result.pool
    if len(pool) > 100 or any(type(x.get('id')) is not str or not x['id'] for x in pool):
        raise EngineError("INVALID_SELECTION")
    if len({x['id'] for x in pool}) != len(pool):
        raise EngineError("INVALID_SELECTION")
    if any(type(x.get('rank')) is not int or x['rank'] != i + 1
           or not math.isfinite(float(x.get('rrf_score', float('nan')))) for i, x in enumerate(pool)):
        raise EngineError("INVALID_SELECTION")
    if result.features.candidate_schema != 'candidate-eight-v1':
        raise EngineError("INVALID_SELECTION")
    rows = result.features.candidates
    if len(rows) != len(pool) or [x.get('doc_id') for x in rows] != [x['id'] for x in pool]:
        raise EngineError("INVALID_SELECTION")
    required = {'bm25_rank', 'bm25_score', 'dense_rank', 'dense_score', 'rrf_rank', 'rrf_score', 'local_rrf_margin', 'rank_displacement'}
    if any(not required <= row.keys() or row.get('query_id') != request_id for row in rows):
        raise EngineError("INVALID_SELECTION")
    for row in rows:
        if any(value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                     or not math.isfinite(value)) for key, value in row.items() if key in required):
            raise EngineError('INVALID_SELECTION')
    if result.features.query_pool_schema not in (None, 'ct2.4-p2-a1-v1'):
        raise EngineError('INVALID_SELECTION')
    if any(any(token in key.lower() for token in ('qrel', 'relevance', 'oracle', 'label', 'm_star'))
           for row in pool for key in row):
        raise EngineError("INVALID_SELECTION")


class HybridRetriever:
    """Reuse preloaded BM25/dense, RRF and the existing cross-domain features.

    The caller must hydrate dense from a verified read-only cache when reusing
    corpus embeddings. This adapter never constructs DenseRetriever/BM25Retriever.
    """
    def __init__(self, corpus: Mapping[str, dict[str, Any]], bm25: BM25Retriever, dense: DenseRetriever) -> None:
        if list(corpus) != bm25.document_ids or list(corpus) != dense.document_ids:
            raise EngineError('CACHE_INTEGRITY_ERROR')
        self.corpus, self.bm25, self.dense = corpus, bm25, dense

    def retrieve(self, context: QueryContext) -> RetrievalResult:
        from improvement.improvement_2.cross_domain.scripts.run_cross_domain import candidate_features, a1_features
        started = time.perf_counter()
        sparse = self.bm25.retrieve(context.active_query, 100)
        sparse_done = time.perf_counter()
        model = getattr(self.dense, '_model', None)
        before_embedding = getattr(model, 'totals', {}).get('latency_ms', 0)
        neural = self.dense.retrieve(context.active_query, 100)
        dense_done = time.perf_counter()
        self.last_timings = {'bm25': (sparse_done-started)*1000, 'dense': (dense_done-sparse_done)*1000}
        totals = getattr(model, 'totals', {})
        if 'latency_ms' in totals:
            self.last_timings['query_embedding'] = totals['latency_ms']-before_embedding
        pool = []
        bm, de = {x['id']: x for x in sparse}, {x['id']: x for x in neural}
        for row in fuse_ranked_lists({'bm25': sparse, 'dense': neural}, top_n=100, k=60):
            item = dict(self.corpus[row['id']], **row)
            for name, source in (('bm25', bm), ('dense', de)):
                item[name+'_rank'] = source.get(row['id'], {}).get('rank')
                item[name+'_score'] = source.get(row['id'], {}).get('score')
            pool.append(item)
        self.last_timings['fusion'] = (time.perf_counter()-dense_done)*1000
        bundle = FeatureBundle(candidates=candidate_features(context.request_id, pool), degraded=len(pool) != 100)
        if len(pool) == 100:
            from pathlib import Path
            import json
            schema = Path(__file__).resolve().parents[2] / 'improvement_2/configs/query_level_schema.yaml'
            names = json.loads(schema.read_text())['feature_columns']
            bundle.query_pool = a1_features(context.active_query, pool, sparse, neural, self.corpus, self.bm25, names)
            bundle.query_pool_schema = 'ct2.4-p2-a1-v1'
        result = RetrievalResult(pool, bundle)
        validate_result(result, context.request_id)
        return result


class CachedPoolRetriever:
    """Return verified saved pool/features without query text or retrieval."""
    def __init__(self,pool: list[dict],overlap: float):self.pool,self.overlap=pool,overlap
    def retrieve(self,context: Any) -> RetrievalResult:
        fields=('bm25_rank','bm25_score','dense_rank','dense_score','rrf_score','local_rrf_margin','rank_displacement')
        candidates=[{'query_id':context.request_id,'doc_id':row['id'],'rrf_rank':row['rank'],
                     **{k:row[k] for k in fields}} for row in self.pool]
        return RetrievalResult(self.pool,FeatureBundle(query_pool={'top20_overlap':self.overlap},
            query_pool_schema='ct2.4-p2-a1-v1',candidates=candidates))
