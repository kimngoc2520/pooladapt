"""Synthetic incremental-selection tests; no benchmark outcomes or learned model."""
from dataclasses import replace

import pytest

from ..agent.state import EngineConfig, EvidenceAssessment
from ..agent.policy import ApprovedReformulations
from .fixtures import SyntheticEvidence, SyntheticRetriever, adapter, engine


class AfterPairs:
    is_test_double = True

    def __init__(self, count: int) -> None:
        self.count = count

    def assess(self, context, ranking, features):
        scored = [row for row in ranking if 'reranker_score' in row]
        good = len(scored) >= self.count
        return EvidenceAssessment('SUFFICIENT' if good else 'INSUFFICIENT',
                                  'EVIDENCE_SUFFICIENT' if good else 'EVIDENCE_INSUFFICIENT',
                                  tuple(row['id'] for row in scored[:10]) if good else (), 'synthetic-after-pairs')


def settings(**changes):
    return replace(EngineConfig(fixed_k=10, incremental_enabled=True), **changes)


def test_incremental_same_pool_observe_merge_and_stop():
    retriever = SyntheticRetriever(); ce = adapter()
    result = engine(retriever=retriever, reranker=ce, evaluator=AfterPairs(30), config=settings()).run('alpha', 'S3')
    assert result.status == 'evidence_only'
    assert retriever.calls == ['alpha']
    assert result.usage['selection_rounds'] == 3
    assert result.usage['logical_spent'] == result.usage['unique_pairs'] == result.usage['ce_attempts_dispatched'] == 30
    selected = [doc for row in result.selection_history for doc in row['document_ids']]
    assert len(set(selected)) == len(selected) == 30
    assert [row['reason'] for row in result.selection_history] == ['PREFIX_SELECTED', 'MORE_CANDIDATES', 'MORE_CANDIDATES']
    assert all('reranker_score' in row for row in result.candidates[:30])
    assert all('reranker_score' not in row for row in result.candidates[30:])


@pytest.mark.parametrize('limits,reason,spent', [
    ({'selection_rounds': 2}, 'SELECTION_ROUND_LIMIT', 20),
    ({'logical_ce_pairs': 20}, 'LOGICAL_BUDGET_EXHAUSTED', 20),
    ({'logical_ce_pairs': 25}, 'NO_ADMISSIBLE_K', 20),
    ({'ce_attempt_pairs': 10}, 'CE_BUDGET_EXHAUSTED', 10),
    ({'policy_actions': 2}, 'ACTION_LIMIT', 10),
])
def test_incremental_cumulative_limits(limits, reason, spent):
    result = engine(evaluator=AfterPairs(100), config=settings(**limits)).run('alpha', 'S3')
    assert result.reason == reason and result.usage['logical_spent'] == spent
    assert result.usage['ce_attempts_dispatched'] <= result.usage['ce_attempt_limit']


def test_full_fallback_only_remaining_and_permitted_budget():
    ce = adapter()
    result = engine(reranker=ce, evaluator=AfterPairs(100), config=settings(full_fallback_enabled=True)).run('alpha', 'S3')
    assert result.status == 'evidence_only' and result.usage['logical_spent'] == 100
    assert [len(call) for call in ce.reranker._model.calls] == [10, 90]
    assert result.selection_history[-1]['reason'] == 'FULL_FALLBACK'
    assert len(set(d for r in result.selection_history for d in r['document_ids'])) == 100
    denied = engine(evaluator=AfterPairs(100), config=settings(full_fallback_enabled=True, logical_ce_pairs=20)).run('alpha', 'S3')
    assert denied.usage['logical_spent'] == 20
    assert all(r['action'] != 'FULL_RERANK' for r in denied.selection_history)


def test_incremental_warm_cache_no_encoder_calls():
    ce = adapter()
    engine(reranker=ce, evaluator=AfterPairs(30), config=settings()).run('alpha', 'S3')
    calls = len(ce.reranker._model.calls)
    again = engine(reranker=ce, evaluator=AfterPairs(30), config=settings(ce_attempt_pairs=0)).run('alpha', 'S3')
    assert again.status == 'evidence_only' and again.usage['cache_hits'] == 30
    assert again.usage['ce_attempts_dispatched'] == 0 and len(ce.reranker._model.calls) == calls


def test_selector_receives_remaining_aligned_original_features():
    class ReverseSelector:
        is_test_double = True
        def select(self, context, pool, features, k):
            assert [row['id'] for row in pool] == [row['doc_id'] for row in features.candidates]
            return [row['id'] for row in reversed(pool)][:k]
    result = engine(selector=ReverseSelector(), evaluator=AfterPairs(20), config=settings()).run('alpha', 'S3')
    assert result.status == 'evidence_only'
    assert result.selection_history[0]['document_ids'][0] == 'synthetic-doc-099'
    assert result.selection_history[1]['document_ids'][0] == 'synthetic-doc-089'


def test_exhaustion_then_rewrite_resets_scores_not_cumulative_ledger():
    retriever = SyntheticRetriever(n=10); ce = adapter()
    result = engine(retriever=retriever, reranker=ce, evaluator=SyntheticEvidence(False),
                    reformulations=ApprovedReformulations({'alpha': 'beta'}),
                    config=settings(retry_enabled=True, selection_rounds=3)).run('alpha', 'S3')
    assert retriever.calls == ['alpha', 'beta']
    assert result.usage['unique_pairs'] == result.usage['ce_attempts_dispatched'] == 20
    assert result.usage['cache_hits'] == 0


def test_exhausted_pool_abstains_without_duplicate_selection():
    result = engine(retriever=SyntheticRetriever(n=10), evaluator=AfterPairs(20), config=settings()).run('alpha', 'S3')
    assert result.reason == 'POOL_EXHAUSTED' and result.usage['logical_spent'] == 10


def test_static_strategy_does_not_increment_even_when_enabled():
    result = engine(evaluator=AfterPairs(20), config=settings()).run('alpha', 'S0')
    assert result.status == 'abstained' and result.usage['selection_rounds'] == 1
