"""Focused synthetic contract tests, not benchmark quality experiments."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from src.reranking.cross_encoder import CrossEncoderReranker

import pytest

from ..adapters.controller import FixedBudgetController, FrozenBudgetController
from ..adapters.generator import UnavailableAnswerGenerator
from ..adapters.reranker import CrossEncoderAdapter, tiered_ranking
from ..adapters.selector import FixedPrefixSelector, LearnedCandidateSelector
from ..agent.actions import Action
from ..agent.budget import BudgetManager
from ..agent.evidence import ObservableEvidenceEvaluator
from ..agent.fallback import EngineError
from ..agent.orchestrator import AgentEngine
from ..agent.policy import ApprovedReformulations
from ..agent.state import EngineConfig, QueryContext
from ..monitoring.trace import JsonlTraceStore, MemoryTraceStore, validate_trace
from .fixtures import FakeClock, SyntheticCE, SyntheticEvidence, SyntheticRetriever, adapter, engine


def actions(result: object) -> list[str]:
    return [x['action'] for x in result.trace['events'] if x['phase'] == 'admitted']


@pytest.mark.parametrize('k', [10, 20, 30, 50, 100])
def test_real_fixed_prefix_exact_k(k: int) -> None:
    context = QueryContext('req', 'alpha', 'alpha')
    result = SyntheticRetriever().retrieve(context)
    assert FixedPrefixSelector().select(context, result.pool, result.features, k) == [x['id'] for x in result.pool[:k]]


def test_tiered_ranking_never_compares_ce_with_rrf() -> None:
    pool = SyntheticRetriever().retrieve(QueryContext('req', 'alpha', 'alpha')).pool
    ranked = tiered_ranking(pool, {x['id']: -100 for x in pool[:20]})
    assert [x['id'] for x in ranked] == [x['id'] for x in pool]
    assert all('reranker_score' not in x for x in ranked[20:])


@pytest.mark.parametrize('strategy', ['S0', 'S3'])
def test_initial_prefix_and_evidence_only(strategy: str) -> None:
    result = engine().run('alpha', strategy)
    assert result.status == 'evidence_only' and result.answer is None
    assert len(result.evidence) == 10
    assert result.usage['logical_spent'] == result.usage['ce_attempts_dispatched'] == 20
    assert result.usage['successful_pairs'] == 20
    assert Action.PREFIX_RERANK.value in actions(result)
    assert validate_trace(result.trace)


def test_zero_budget_never_calls_ce() -> None:
    model = SyntheticCE()
    result = engine(reranker=adapter(model), config=EngineConfig(logical_ce_pairs=0, ce_attempt_pairs=0)).run('alpha', 'S3')
    assert result.status == 'abstained' and result.reason == 'LOGICAL_BUDGET_EXHAUSTED'
    assert not model.calls and result.usage['logical_spent'] == 0


def test_explicit_supported_skip_can_spend_zero() -> None:
    model = SyntheticCE()
    result = engine(reranker=adapter(model), config=EngineConfig(logical_ce_pairs=0, ce_attempt_pairs=0, skip_enabled=True)).run('alpha', 'S3')
    assert result.status == 'evidence_only' and not model.calls
    assert Action.SKIP_RERANK.value in actions(result) or any(x['action'] == Action.SKIP_RERANK.value for x in result.trace['events'])


def test_full_requires_full_pool_and_budget() -> None:
    model = SyntheticCE()
    assert engine(reranker=adapter(model)).run('alpha', 'S1').usage['logical_spent'] == 100
    assert len(model.calls[0]) == 100
    denied = engine(config=EngineConfig(logical_ce_pairs=99)).run('alpha', 'S1')
    assert denied.reason == 'LOGICAL_BUDGET_EXHAUSTED' and denied.usage['ce_attempts_dispatched'] == 0


@pytest.mark.parametrize('which,reason', [('logical_ce_pairs', 'LOGICAL_BUDGET_EXHAUSTED'), ('ce_attempt_pairs', 'CE_BUDGET_EXHAUSTED')])
def test_cumulative_budget_across_retrievals(which: str, reason: str) -> None:
    config = replace(EngineConfig(retry_enabled=True), **{which: 30})
    model = SyntheticCE()
    result = engine(reranker=adapter(model), config=config, evaluator=SyntheticEvidence(False),
                    reformulations=ApprovedReformulations({'alpha': 'beta'})).run('alpha', 'S3')
    assert result.reason == reason
    assert result.usage['retrieval_iterations'] == 2
    assert result.usage['logical_spent'] == result.usage['ce_attempts_dispatched'] == 20
    assert len(model.calls) == 1


def test_duplicate_cache_accounting() -> None:
    model = SyntheticCE(); ce = adapter(model)
    context = QueryContext('req', 'alpha', 'alpha')
    pool = SyntheticRetriever().retrieve(context).pool
    budget = BudgetManager(EngineConfig())
    ids = [x['id'] for x in pool[:20]]
    assert ce.score(context, ids, pool, budget) == ce.score(context, ids, pool, budget)
    assert budget.logical == 40 and len(budget.unique) == budget.attempts == budget.successful == budget.cache_hits == 20
    assert len(model.calls) == 1


def test_cross_request_cache_and_zero_new_attempt_budget() -> None:
    ce = adapter()
    engine(reranker=ce).run('alpha')
    result = engine(reranker=ce, config=EngineConfig(ce_attempt_pairs=0)).run('alpha')
    assert result.status == 'evidence_only' and result.usage['cache_hits'] == 20
    assert result.usage['ce_attempts_dispatched'] == 0


def test_query_reformulation_changes_pair_identity_even_same_ids() -> None:
    ce = adapter(); budget = BudgetManager(EngineConfig())
    context = QueryContext('req', 'alpha', 'alpha')
    pool = SyntheticRetriever().retrieve(context).pool
    ids = [x['id'] for x in pool[:20]]
    ce.score(context, ids, pool, budget)
    ce.score(QueryContext('req', 'alpha', 'beta'), ids, pool, budget)
    assert len(budget.unique) == budget.attempts == 40 and budget.cache_hits == 0


def test_read_only_shared_cache_hit_and_namespace_isolation() -> None:
    context = QueryContext('req', 'alpha', 'alpha')
    pool = SyntheticRetriever().retrieve(context).pool
    ce = adapter()
    shared = MappingProxyType({ce.pair_key('alpha', row): -3. for row in pool[:20]})
    hit = adapter(shared=shared)
    budget = BudgetManager(EngineConfig(ce_attempt_pairs=0))
    scores = hit.score(context, [x['id'] for x in pool[:20]], pool, budget)
    assert len(scores) == budget.cache_hits == 20 and budget.attempts == 0
    changed = dict(pool[0], text='changed document content')
    assert ce.pair_key('alpha', pool[0]) != ce.pair_key('alpha', changed)
    with pytest.raises(EngineError):
        hit.score(QueryContext('req', 'alpha', 'beta'), [x['id'] for x in pool[:20]], pool, budget)


def test_nonfinite_shared_cache_is_rejected_without_spend() -> None:
    context = QueryContext('req', 'alpha', 'alpha')
    pool = SyntheticRetriever().retrieve(context).pool
    ce = adapter()
    bad = adapter(shared=MappingProxyType({ce.pair_key('alpha', pool[0]): float('nan')}))
    budget = BudgetManager(EngineConfig())
    with pytest.raises(EngineError, match='CACHE_INTEGRITY_ERROR'):
        bad.score(context, [x['id'] for x in pool[:20]], pool, budget)
    assert budget.attempts == budget.logical == 0


@pytest.mark.parametrize('changes', [{'fail': True}, {'partial': True}])
def test_failed_and_partial_inference_conservatively_accounted(changes: dict) -> None:
    ce = adapter(SyntheticCE(**changes))
    result = engine(reranker=ce).run('alpha')
    assert result.reason == 'RERANK_FAILED' and not result.evidence
    assert result.usage['ce_attempts_dispatched'] == result.usage['uncertain_pairs'] == 20
    assert result.usage['successful_pairs'] == 0 and not ce._owned


def test_inference_admission_is_atomic_across_threads() -> None:
    model = SyntheticCE(); ce = adapter(model); budget = BudgetManager(EngineConfig(logical_ce_pairs=20))
    pool = SyntheticRetriever().retrieve(QueryContext('req', 'alpha', 'alpha')).pool
    ids = [x['id'] for x in pool[:20]]
    def invoke(query: str) -> str:
        try:
            ce.score(QueryContext('req', query, query), ids, pool, budget)
            return 'ok'
        except EngineError as error:
            return error.code
    with ThreadPoolExecutor(max_workers=2) as workers:
        outcomes = list(workers.map(invoke, ['alpha', 'beta']))
    assert sorted(outcomes) == ['LOGICAL_BUDGET_EXHAUSTED', 'ok']
    assert budget.attempts == 20 and len(model.calls) == 1


def test_max_iterations_and_no_unbounded_retry() -> None:
    retriever = SyntheticRetriever()
    result = engine(retriever=retriever, config=EngineConfig(retry_enabled=True, retrieval_iterations=2),
                    evaluator=SyntheticEvidence(False), reformulations=ApprovedReformulations({'alpha': 'beta', 'beta': 'gamma'})).run('alpha', 'S3')
    assert result.reason == 'ITERATION_LIMIT' and retriever.calls == ['alpha', 'beta']
    assert result.usage['retrieval_iterations'] == 2 and result.usage['logical_spent'] == 40


@pytest.mark.parametrize('rewrite,distinct,calls', [('alpha', True, 1), ('alpha ', True, 1), ('beta', False, 2)])
def test_no_progress_retry_stops(rewrite: str, distinct: bool, calls: int) -> None:
    retriever = SyntheticRetriever(distinct=distinct)
    result = engine(retriever=retriever, config=EngineConfig(retry_enabled=True), evaluator=SyntheticEvidence(False),
                    reformulations=ApprovedReformulations({'alpha': rewrite})).run('alpha', 'S3')
    assert result.reason == 'NO_RETRIEVAL_PROGRESS' and len(retriever.calls) == calls
    assert result.usage['logical_spent'] == 20


def test_static_does_not_retry_but_agentic_can() -> None:
    kwargs = dict(config=EngineConfig(retry_enabled=True), evaluator=SyntheticEvidence(after_rewrite=True),
                  reformulations=ApprovedReformulations({'alpha': 'beta'}))
    static = engine(**kwargs).run('alpha', 'S0')
    agentic = engine(**kwargs).run('alpha', 'S3')
    assert static.status == 'abstained' and static.usage['retrieval_iterations'] == 1
    assert agentic.status == 'evidence_only' and agentic.usage['retrieval_iterations'] == 2


@pytest.mark.parametrize('stage', ['retrieval', 'reranker'])
def test_cooperative_deadline_discards_late_result(stage: str) -> None:
    clock = FakeClock()
    retriever = SyntheticRetriever(clock=clock, duration=1 if stage == 'retrieval' else 0)
    ce = adapter(SyntheticCE(clock=clock, duration=1 if stage == 'reranker' else 0))
    result = engine(retriever=retriever, reranker=ce, config=EngineConfig(duration_ms=50), clock=clock).run('alpha')
    assert result.status == 'timed_out' and result.reason == 'DEADLINE_EXCEEDED' and not result.evidence
    assert not ce._owned
    assert result.usage['ce_attempts_dispatched'] == (20 if stage == 'reranker' else 0)


def test_event_stage_latency_is_measured_or_unavailable_not_default_zero() -> None:
    clock = FakeClock()
    result = engine(retriever=SyntheticRetriever(clock=clock, duration=.01),
                    reranker=adapter(SyntheticCE(clock=clock, duration=.02)), clock=clock).run('alpha')
    events = result.trace['events']
    retrieval = next(x for x in events if x['action'] == 'INITIAL_RETRIEVAL' and x['state_after'] == 'ASSESSING')
    rerank = next(x for x in events if x['action'] == 'PREFIX_RERANK' and x['state_after'] == 'ASSESSING')
    assert retrieval['stage_latency']['value'] == pytest.approx(10)
    assert rerank['stage_latency']['value'] == pytest.approx(20)
    assert events[0]['stage_latency']['value'] is None
    assert events[0]['stage_latency']['status'] == 'unavailable'


def test_action_limit_before_ce() -> None:
    result = engine(config=EngineConfig(policy_actions=1)).run('alpha')
    assert result.reason == 'ACTION_LIMIT' and result.usage['ce_attempts_dispatched'] == 0


@pytest.mark.parametrize('count', [0, 5])
def test_empty_and_too_short_pools(count: int) -> None:
    result = engine(retriever=SyntheticRetriever(count)).run('alpha')
    assert result.status == 'abstained' and result.reason == 'SHORT_POOL'


@pytest.mark.parametrize('strategy', ['S2', 'S4'])
def test_missing_learned_artifact_is_not_prefix_substitution(strategy: str) -> None:
    retriever = SyntheticRetriever()
    result = engine(retriever=retriever).run('alpha', strategy)
    assert result.reason == 'SELECTOR_UNAVAILABLE' and not retriever.calls
    assert result.trace['effective_strategy_id'] is None


@pytest.mark.parametrize('adapter_class', [LearnedCandidateSelector, FrozenBudgetController])
def test_mock_is_not_a_frozen_deployment_model(adapter_class: type) -> None:
    with pytest.raises(EngineError):
        adapter_class(object())


@pytest.mark.parametrize('kind', ['duplicate', 'foreign', 'missing'])
def test_invalid_selection_before_inference(kind: str) -> None:
    class InvalidSelector:
        is_test_double = True
        def select(self, context: object, pool: list, features: object, k: int) -> list:
            return ['outside']*k if kind == 'duplicate' else (['outside']+[x['id'] for x in pool[:k-1]] if kind == 'foreign' else [])
    result = engine(selector=InvalidSelector()).run('alpha')
    assert result.reason == 'INVALID_SELECTION' and result.usage['ce_attempts_dispatched'] == 0


def test_invalid_features_and_retrieval_failure() -> None:
    class MissingFeatures(SyntheticRetriever):
        def retrieve(self, context: QueryContext) -> object:
            result = super().retrieve(context)
            result.features.candidates[0].pop('rrf_score')
            return result
    assert engine(retriever=MissingFeatures()).run('alpha').reason == 'INVALID_SELECTION'
    failure = engine(retriever=SyntheticRetriever(fail=True)).run('alpha')
    assert failure.reason == 'PROVIDER_FAILED'
    assert 'secret-provider' not in json.dumps(failure.trace)


def test_selector_cannot_mutate_original_pool() -> None:
    class MutatingSelector:
        is_test_double = True
        def select(self, context: object, pool: object, features: object, k: int) -> list:
            pool[0]['id'] = 'foreign-id'
            return [x['id'] for x in pool[:k]]
    result = engine(selector=MutatingSelector()).run('alpha')
    assert result.reason == 'INVALID_SELECTION' and result.usage['ce_attempts_dispatched'] == 0


def test_preloaded_ce_required_no_implicit_model_download() -> None:
    with pytest.raises(EngineError, match='RESOURCE_UNAVAILABLE'):
        CrossEncoderAdapter(CrossEncoderReranker(), adapter().identity)


def test_config_identity_includes_evidence_settings() -> None:
    a = engine(evaluator=ObservableEvidenceEvaluator(minimum_coverage=.5))
    b = engine(evaluator=ObservableEvidenceEvaluator(minimum_coverage=1.0))
    assert a.config_hash != b.config_hash


def test_insufficient_and_unapproved_evidence_abstain() -> None:
    assert engine(evaluator=SyntheticEvidence(False)).run('alpha').status == 'abstained'
    unknown = engine(evaluator=ObservableEvidenceEvaluator()).run('alpha')
    assert unknown.status == 'abstained'
    assert any(x['evidence']['status'] == 'UNKNOWN' for x in unknown.trace['events'])


def test_configurable_real_observable_rule_is_not_probability() -> None:
    result = engine(evaluator=ObservableEvidenceEvaluator(minimum_coverage=1.0)).run('alpha')
    assert result.status == 'evidence_only'
    assert 'probability' not in result.trace['events'][-1]['evidence']


def test_unavailable_generator_never_fabricates_answer() -> None:
    with pytest.raises(EngineError):
        UnavailableAnswerGenerator().generate(QueryContext('req', 'alpha', 'alpha'), [], object())
    assert engine().run('alpha').answer is None


def test_trace_completeness_privacy_and_jsonl(tmp_path: Path) -> None:
    store = JsonlTraceStore(tmp_path/'owned')
    result = engine(store=store).run('alpha confidential-query')
    assert validate_trace(result.trace)
    text = next((tmp_path/'owned').glob('*.jsonl')).read_text()
    for forbidden in ['confidential-query', 'private-document-body-fixture', 'synthetic-doc-000', 'secret-provider-exception']:
        assert forbidden not in text
    request = result.trace['request_id']
    assert store.get(request, request) == result.trace
    assert JsonlTraceStore(tmp_path/'owned').get(request, request) == result.trace
    with pytest.raises(PermissionError):
        store.get(request, 'wrong-request')
    invalid = json.loads(json.dumps(result.trace))
    invalid['events'][0]['sequence'] = 2
    with pytest.raises(ValueError):
        validate_trace(invalid)
    invalid = json.loads(json.dumps(result.trace))
    invalid['final_budget']['logical_spent'] += 1
    with pytest.raises(ValueError):
        validate_trace(invalid)


def test_trace_append_sequence_and_idempotency() -> None:
    store = MemoryTraceStore()
    store.append('req', 0, {'sequence': 0, 'event_id': 'fixture'})
    store.append('req', 0, {'sequence': 0, 'event_id': 'fixture'})
    with pytest.raises(EngineError):
        store.append('req', 2, {'sequence': 2})
    assert len(store.events['req']) == 1


def test_trace_write_failure_is_not_durable_success() -> None:
    class BrokenStore(MemoryTraceStore):
        def save(self, trace: dict) -> None:
            raise OSError('secret disk path')
    result = engine(store=BrokenStore()).run('alpha')
    assert result.status == 'failed' and result.reason == 'TRACE_WRITE_FAILED'
    assert result.trace['trace_complete'] is False and result.trace['outcome'] == 'failed'
    assert validate_trace(result.trace)


def test_shared_trace_directory_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        JsonlTraceStore(tmp_path/'shared'/'owned', shared_roots=(tmp_path/'shared',))


def test_measured_trace_rejects_known_test_double() -> None:
    with pytest.raises(ValueError):
        AgentEngine(SyntheticRetriever(), adapter(), record_kind='measured')


def test_preserved_ag1_requires_explicit_cooperative_opt_in() -> None:
    path = Path(__file__).resolve().parents[1]/'configs/agentic_config.yaml'
    with pytest.raises(EngineError):
        EngineConfig.from_ag1(path)
    assert EngineConfig.from_ag1(path, allow_cooperative_deadlines=True).fixed_k == 20
    with pytest.raises(EngineError):
        EngineConfig(deadline_mode='hard')
