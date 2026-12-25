"""Clearly labeled invented retrieval/model fixtures; never trained artifacts."""
from __future__ import annotations

from typing import Any

from src.reranking.cross_encoder import CrossEncoderReranker
from improvement.improvement_2.cross_domain.scripts.run_cross_domain import candidate_features
from ..adapters.reranker import CrossEncoderAdapter
from ..agent.orchestrator import AgentEngine
from ..agent.state import EvidenceAssessment, FeatureBundle, QueryContext, RetrievalResult


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class SyntheticRetriever:
    is_test_double = True

    def __init__(self, n: int = 100, *, distinct: bool = True, fail: bool = False,
                 clock: FakeClock | None = None, duration: float = 0) -> None:
        self.n, self.distinct, self.fail = n, distinct, fail
        self.clock, self.duration = clock, duration
        self.calls: list[str] = []

    def retrieve(self, context: QueryContext) -> RetrievalResult:
        self.calls.append(context.active_query)
        if self.clock:
            self.clock.now += self.duration
        if self.fail:
            raise RuntimeError('secret-provider-exception-must-not-be-logged')
        order = list(range(self.n))
        if self.distinct and context.active_query.startswith('beta'):
            order.reverse()
        if self.distinct and context.active_query.startswith('gamma'):
            order = order[1:] + order[:1]
        pool = [{'id': f'synthetic-doc-{i:03}', 'text': 'alpha beta gamma private-document-body-fixture',
                 'rank': rank, 'rrf_score': 1/(60+rank), 'bm25_rank': rank, 'bm25_score': 1.,
                 'dense_rank': rank, 'dense_score': .5} for rank, i in enumerate(order, 1)]
        return RetrievalResult(pool, FeatureBundle(candidates=candidate_features(context.request_id, pool), degraded=True))


class SyntheticCE:
    is_test_double = True
    device = 'cpu'

    def __init__(self, *, fail: bool = False, partial: bool = False, clock: FakeClock | None = None, duration: float = 0) -> None:
        self.fail, self.partial, self.clock, self.duration = fail, partial, clock, duration
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls.append(pairs)
        if self.clock:
            self.clock.now += self.duration
        if self.fail:
            raise RuntimeError('secret-provider-exception-must-not-be-logged')
        return [-100.] * (1 if self.partial else len(pairs))


class SyntheticEvidence:
    is_test_double = True

    def __init__(self, sufficient: bool = True, *, after_rewrite: bool = False) -> None:
        self.sufficient, self.after_rewrite = sufficient, after_rewrite

    def assess(self, context: QueryContext, ranking: list[dict[str, Any]], features: FeatureBundle) -> EvidenceAssessment:
        good = bool(ranking) and self.sufficient and (not self.after_rewrite or context.active_query.startswith('beta'))
        return EvidenceAssessment('SUFFICIENT' if good else 'INSUFFICIENT',
                                  'EVIDENCE_SUFFICIENT' if good else 'EVIDENCE_INSUFFICIENT',
                                  tuple(x['id'] for x in ranking[:10]) if good else (), 'synthetic-fixture-not-trained')


def adapter(model: SyntheticCE | None = None, shared: Any = None) -> CrossEncoderAdapter:
    return CrossEncoderAdapter(CrossEncoderReranker(model=model or SyntheticCE()),
                               {'corpus_sha256': '1'*64, 'model_id': 'synthetic-fixture-not-trained',
                                'model_revision': 'synthetic', 'weights_sha256': '2'*64,
                                'preprocessing': {'text': 'original_text', 'max_length': 512}}, shared)


def engine(**kwargs: Any) -> AgentEngine:
    return AgentEngine(kwargs.pop('retriever', SyntheticRetriever()), kwargs.pop('reranker', adapter()),
                       evaluator=kwargs.pop('evaluator', SyntheticEvidence()), record_kind='mock', **kwargs)


def studio_registry() -> Any:
    """Explicit local Demo factory using existing arithmetic fixtures, no models.

    The real API, canonical Anchor selector, ledger, traces and SQLite store are
    exercised. Invented vectors/scores are never benchmark or physical latency.
    """
    from types import SimpleNamespace
    import numpy as np
    from ..api.dependencies import CorpusResources, ResourceRegistry
    retriever = SyntheticRetriever()
    vectors = np.random.default_rng(5401).normal(size=(100, 384))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    retriever.dense = SimpleNamespace(document_ids=[f'synthetic-doc-{i:03}' for i in range(100)],
                                      _document_embeddings=vectors)
    return ResourceRegistry(corpora={'demo': CorpusResources(retriever, adapter(), record_kind='mock')})
