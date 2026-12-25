"""Bounded execution: static/full, opt-in same-pool expansion and retrieval retry.

The core never loads benchmark data, calls external LLMs or claims hard cancellation.
"""
from __future__ import annotations

import copy
import secrets
import time
from dataclasses import asdict
from typing import Any, Callable
from types import MappingProxyType

from src.retrieval.bm25 import tokenize
from ..adapters.controller import BudgetController, FixedBudgetController
from ..adapters.retrieval import Retriever, validate_result
from ..adapters.reranker import CrossEncoderAdapter, tiered_ranking
from ..adapters.selector import CandidateSelector, FixedPrefixSelector, FrozenAnchorSelector, LearnedCandidateSelector, validate_selection
from ..monitoring.trace import MemoryTraceStore, TraceSession
from .actions import Action, BUDGET_GRID, Phase, RERANK_ACTIONS, TERMINAL
from .budget import BudgetManager
from .evidence import EvidenceEvaluator, ObservableEvidenceEvaluator
from .fallback import EngineError, terminal_for
from .policy import ApprovedReformulations, DeterministicPolicy
from .state import AgentResult, AgentState, EngineConfig, EvidenceAssessment, FeatureBundle, QueryContext, digest


class AgentEngine:
    """Dependency-injected state machine with real default fixed-prefix selection."""

    def __init__(self, retriever: Retriever, reranker: CrossEncoderAdapter, *,
                 config: EngineConfig | None = None, controller: BudgetController | None = None,
                 selector: CandidateSelector | None = None, evaluator: EvidenceEvaluator | None = None,
                 reformulations: ApprovedReformulations | None = None, store: MemoryTraceStore | None = None,
                 clock: Callable[[], float] = time.perf_counter, record_kind: str = 'measured',
                 models: dict[str, Any] | None = None, corpus_sha256: str | None = None,
                 capture_inspection: bool = False) -> None:
        self.config = config or EngineConfig()
        self.capture_inspection = capture_inspection
        self.retriever, self.reranker = retriever, reranker
        self.controller = controller or FixedBudgetController(self.config.fixed_k)
        self.selector = selector or FixedPrefixSelector()
        self.evaluator = evaluator or ObservableEvidenceEvaluator()
        self.policy = DeterministicPolicy(self.config, reformulations)
        self.store, self.clock = store or MemoryTraceStore(), clock
        if record_kind not in {'measured', 'illustrative', 'mock'}:
            raise ValueError('Invalid trace provenance')
        components = [retriever, selector, evaluator, getattr(reranker.reranker, '_model', None)]
        if record_kind == 'measured' and any(getattr(x, 'is_test_double', False) for x in components):
            raise ValueError('Known test doubles must be labeled mock/illustrative')
        self.record_kind, self._hmac_key = record_kind, secrets.token_bytes(32)
        self.corpus_sha = corpus_sha256 or reranker.identity['corpus_sha256']
        model = lambda name: {'model_id': name, 'revision': None, 'weights_sha256': None,
                              'identity_status': 'unavailable', 'feature_schema_id': None}
        self.models = copy.deepcopy(models or {'dense': model('unavailable'), 'cross_encoder': model('unavailable'),
                                              'budget_controller': None, 'candidate_selector': None, 'generator': None})
        if models is None:
            self.models['cross_encoder'].update(model_id=reranker.identity['model_id'], revision=reranker.identity['model_revision'],
                                                 weights_sha256=reranker.identity['weights_sha256'], identity_status='config_declared')
            self.models['budget_controller'] = {**model(type(self.controller).__name__), 'identity_status': 'config_declared'}
            self.models['candidate_selector'] = {**model(type(self.selector).__name__), 'identity_status': 'config_declared'}
        evidence_settings = asdict(self.evaluator) if type(self.evaluator) is ObservableEvidenceEvaluator else {'version': type(self.evaluator).__name__}
        self.config_hash = digest({'config': asdict(self.config), 'implementation': 'AG3 working tree on 13a24d1',
                                   'selector': type(self.selector).__name__, 'controller': type(self.controller).__name__,
                                   'evidence': evidence_settings, 'ce_namespace': reranker.namespace_id})

    def run(self, query: str, strategy: str = 'S0') -> AgentResult:
        """Run without benchmark data or generation; raw input is not traced."""
        if type(query) is not str or not query.strip() or len(query) > 4096:
            raise ValueError('Invalid query')
        if strategy not in ('S0', 'S1', 'S2', 'S3', 'S4', 'AUTO', 'AUTO_STABILITY', 'ANCHOR', 'PREFIX_AGENTIC', 'POOLADAPT_AGENTIC'):
            raise ValueError('Unknown strategy')
        state = AgentState(QueryContext(secrets.token_hex(16), query, query))
        auto = None
        if strategy in ('AUTO','AUTO_STABILITY','PREFIX_AGENTIC','POOLADAPT_AGENTIC'):
            from .auto import AutoStoppingPolicy, load_policy
            auto = AutoStoppingPolicy(load_policy(),stability_only=strategy!='AUTO')
        selector = self.selector
        models = copy.deepcopy(self.models)
        config_hash = self.config_hash
        if strategy in ('ANCHOR', 'POOLADAPT_AGENTIC'):
            import hashlib
            from pathlib import Path
            from improvement.pooladapt_router.src import strategies as canonical
            source_sha = hashlib.sha256(Path(canonical.__file__).read_bytes()).hexdigest()
            models['candidate_selector'] = {
                'model_id': FrozenAnchorSelector.version, 'revision': source_sha,
                'weights_sha256': None, 'identity_status': 'config_declared',
                'feature_schema_id': 'pre-ce-five-fields+dense384-float64-renormalized'}
            config_hash = digest({'base': config_hash, 'f6_anchor_source_sha256': source_sha,
                                  'selector_version': FrozenAnchorSelector.version})
        budget = BudgetManager(self.config, self.clock)
        trace = TraceSession(state, budget, self.store, self.record_kind, self._hmac_key,
                             digest({'base':config_hash,'auto_policy':auto.identity,'mode':strategy}) if auto is not None else config_hash,
                             models, self.corpus_sha, strategy)
        from ..monitoring.inspection import InspectionRecorder
        inspection = InspectionRecorder(state, trace, self.reranker.namespace_id) if self.capture_inspection else None

        def timed(stage: str, function: Callable[[], Any]) -> Any:
            start = self.clock()
            try:
                budget.check_deadline()
                result = function()
                budget.check_deadline()
                return result
            finally:
                state.stage_latencies[stage] = state.stage_latencies.get(stage, 0) + max(0, self.clock() - start)

        def transition(target: Phase, action: Action | None, reason: str, before: dict[str, Any], **kwargs: Any) -> None:
            if state.phase in TERMINAL:
                raise RuntimeError('Terminal state is absorbing')
            previous = state.phase.value
            state.phase = target
            trace.emit(previous, action.value if action else None, reason, before, **kwargs)
            if inspection is not None:
                inspection.capture()

        def assess() -> None:
            before = budget.snapshot()
            stage_before = state.stage_latencies.get('evidence', 0)
            try:
                state.evidence = timed('evidence', lambda: self.evaluator.assess(state.context, copy.deepcopy(state.ranking), copy.deepcopy(state.features)))
                if (state.evidence.status not in ('SUFFICIENT', 'INSUFFICIENT', 'CONFLICTING', 'UNKNOWN')
                        or not set(state.evidence.document_ids) <= {x['id'] for x in state.pool}):
                    raise EngineError('INVALID_SELECTION')
                expected_reason = {'SUFFICIENT': 'EVIDENCE_SUFFICIENT', 'INSUFFICIENT': 'EVIDENCE_INSUFFICIENT',
                                   'CONFLICTING': 'EVIDENCE_CONFLICTING', 'UNKNOWN': 'EVIDENCE_UNKNOWN'}[state.evidence.status]
                if state.evidence.reason != expected_reason:
                    raise EngineError('EVIDENCE_UNKNOWN')
            except EngineError:
                raise
            except Exception as error:
                raise EngineError('EVIDENCE_UNKNOWN') from error
            transition(Phase.DECIDING, None, state.evidence.reason, before, phase='internal',
                       elapsed=state.stage_latencies.get('evidence', 0) - stage_before)

        def retrieve(action: Action, text: str) -> None:
            nonlocal selector
            before = budget.snapshot()
            if not text.strip() or digest(text) in state.seen_queries:
                raise EngineError('NO_RETRIEVAL_PROGRESS')
            if action == Action.RETRIEVE_AGAIN and tokenize(text) == tokenize(state.context.active_query):
                raise EngineError('NO_RETRIEVAL_PROGRESS')
            budget.begin_action(retrieval=True)
            state.history.append((action.value, 'INITIAL_QUERY' if action == Action.INITIAL_RETRIEVAL else 'RETRIEVAL_REWRITE'))
            state.context = QueryContext(state.context.request_id, query, text)
            state.pool, state.ranking, state.scores = [], [], {}
            state.features, state.evidence = FeatureBundle(), EvidenceAssessment()
            state.reranked = state.skipped = False
            transition(Phase.RETRIEVING, action, 'INITIAL_QUERY' if action == Action.INITIAL_RETRIEVAL else 'RETRIEVAL_REWRITE', before, phase='admitted')
            stage_before = state.stage_latencies.get('retrieval', 0)
            try:
                result = timed('retrieval', lambda: self.retriever.retrieve(state.context))
                validate_result(result, state.context.request_id)
            except EngineError:
                raise
            except Exception as error:
                raise EngineError('PROVIDER_FAILED') from error
            pool_key = digest([x['id'] for x in result.pool])
            if pool_key in state.seen_pools:
                raise EngineError('NO_RETRIEVAL_PROGRESS')
            state.seen_queries.add(digest(text))
            state.seen_pools.add(pool_key)
            state.pool, state.features = result.pool, result.features
            if strategy in ('ANCHOR', 'POOLADAPT_AGENTIC'):
                if not isinstance(selector, FrozenAnchorSelector):
                    selector = FrozenAnchorSelector.from_dense(getattr(self.retriever, 'dense', None))
                timed('selector', lambda: selector.prepare(state.context, state.pool))
                for row in state.pool:
                    row['_selector_telemetry'] = selector.telemetry.get(row['id'], {})
                state.selection_order = selector.ordered
            state.ranking = tiered_ranking(state.pool, {})
            transition(Phase.ASSESSING, action, 'SHORT_POOL' if len(state.pool) < 100 else 'INITIAL_QUERY', before,
                       elapsed=state.stage_latencies.get('retrieval', 0) - stage_before)
            assess()

        outcome, reason = 'abstained', 'ABSTAIN_NO_SUPPORT'
        try:
            if strategy in ('S2', 'S4') and not isinstance(self.selector, LearnedCandidateSelector):
                raise EngineError('SELECTOR_UNAVAILABLE')
            retrieve(Action.INITIAL_RETRIEVAL, query)
            while True:
                budget.check_deadline()
                if auto is not None:
                    proposal,decision=timed('policy',lambda:auto.decide(state,budget,self.reranker))
                    decision['mode'] = strategy
                    state.auto_decisions.append(decision)
                else:
                    proposal = timed('policy', lambda: self.policy.decide(state, strategy, budget))
                if proposal.action == Action.RETRIEVE_AGAIN:
                    if strategy not in ('S3', 'S4') or not self.config.retry_enabled or not proposal.query:
                        raise EngineError('NO_RETRIEVAL_PROGRESS')
                    retrieve(proposal.action, proposal.query)
                    continue
                before = budget.snapshot()
                budget.begin_action()
                state.history.append((proposal.action.value, proposal.reason))
                if proposal.action in RERANK_ACTIONS:
                    incremental = auto is not None or self.config.incremental_enabled and strategy in ('S3', 'S4')
                    if incremental and state.selection_rounds >= self.config.selection_rounds:
                        raise EngineError('SELECTION_ROUND_LIMIT')
                    eligible = [row for row in state.pool if not incremental or row['id'] not in state.scores]
                    selection_features = copy.deepcopy(state.features)
                    eligible_ids = {row['id'] for row in eligible}
                    selection_features.candidates = [row for row in selection_features.candidates if row['doc_id'] in eligible_ids]
                    if proposal.action == Action.FULL_RERANK:
                        if len(state.pool) != 100:
                            raise EngineError('SHORT_POOL')
                        k = len(eligible)
                    else:
                        try:
                            k = 10 if auto is not None else self.controller.choose(state.context, copy.deepcopy(state.features), budget)
                        except EngineError:
                            raise
                        except Exception as error:
                            raise EngineError('CONTROLLER_UNAVAILABLE') from error
                    if type(k) is not int or (proposal.action != Action.FULL_RERANK and k not in BUDGET_GRID):
                        raise EngineError('INVALID_SELECTION')
                    if incremental and proposal.action != Action.FULL_RERANK:
                        limit = min(k, len(eligible), self.config.logical_ce_pairs - budget.logical)
                        choices = [n for n in BUDGET_GRID if n <= limit]
                        if not choices:
                            raise EngineError('NO_ADMISSIBLE_K')
                        k = max(choices)
                    if len(state.pool) < k:
                        raise EngineError('SHORT_POOL')
                    if proposal.action == Action.SELECTIVE_RERANK and not isinstance(self.selector, LearnedCandidateSelector):
                        raise EngineError('SELECTOR_UNAVAILABLE')
                    try:
                        def select_ids() -> list[str]:
                            protected = tuple(MappingProxyType(copy.deepcopy(row)) for row in eligible)
                            return selector.select(state.context, protected, copy.deepcopy(selection_features), k)
                        # FULL uses all remaining eligible rows, independently of the selector.
                        ids = timed('selector', lambda: [x['id'] for x in eligible]) if proposal.action == Action.FULL_RERANK else timed('selector', select_ids)
                        validate_selection(ids, eligible, k, require_grid=proposal.action != Action.FULL_RERANK)
                    except EngineError:
                        raise
                    except Exception as error:
                        raise EngineError('INVALID_SELECTION') from error
                    state.selection_rounds += 1
                    state.selection_history.append({'round': state.selection_rounds, 'action': proposal.action.value,
                                                    'reason': proposal.reason, 'document_ids': ids})
                    transition(Phase.RERANKING, proposal.action, proposal.reason, before, selected=ids, k=k, phase='admitted')
                    stage_before = state.stage_latencies.get('reranker', 0)
                    scored = timed('reranker', lambda: self.reranker.score(
                        state.context, ids, state.pool, budget,
                        **({'outcomes': inspection.outcomes} if inspection is not None else {})))
                    state.scores.update(scored)
                    state.ranking = tiered_ranking(state.pool, state.scores)
                    state.reranked = True
                    transition(Phase.ASSESSING, proposal.action, proposal.reason, before, selected=ids, k=k,
                               elapsed=state.stage_latencies.get('reranker', 0) - stage_before)
                    assess()
                elif proposal.action == Action.SKIP_RERANK:
                    if not self.config.skip_enabled or state.evidence.status != 'SUFFICIENT' or state.skipped:
                        raise EngineError('ABSTAIN_NO_SUPPORT')
                    state.skipped = True
                    transition(Phase.ASSESSING, proposal.action, proposal.reason, before)
                    assess()
                elif proposal.action == Action.GENERATE_ANSWER:
                    if state.evidence.status != 'SUFFICIENT':
                        raise EngineError('ABSTAIN_NO_SUPPORT')
                    # AG2 never calls a provider. A supported evidence-only result is explicit.
                    transition(Phase.GENERATING, proposal.action, proposal.reason, before, phase='admitted')
                    outcome, reason = 'completed', 'EVIDENCE_SUFFICIENT'
                    break
                elif proposal.action == Action.ABSTAIN:
                    outcome, reason = 'abstained', proposal.reason
                    break
                else:
                    raise EngineError('INVALID_SELECTION')
        except EngineError as error:
            from ..monitoring.trace import trace_schema
            codes = trace_schema('ag5.4b-trace-v1' if auto is not None else 'ag3-trace-v1')['$defs']['reason']['enum']
            reason = error.code if error.code in codes else 'PROVIDER_FAILED'
            if budget.remaining_seconds() == 0:
                reason = 'DEADLINE_EXCEEDED'
            outcome = terminal_for(reason)
        except Exception:
            reason, outcome = 'RESOURCE_UNAVAILABLE', 'failed'
        state.reranked_pair_keys = set(budget.unique)
        state.termination_reason = reason
        transition({'completed': Phase.COMPLETED, 'abstained': Phase.ABSTAINED, 'failed': Phase.FAILED,
                    'timed_out': Phase.TIMED_OUT}[outcome], Action.ABSTAIN if outcome != 'completed' else None,
                   reason, budget.snapshot(), terminal=True, error=outcome in ('failed', 'timed_out'))
        payload = trace.finish(outcome)
        if payload['outcome'] == 'failed':
            outcome, reason = 'failed', payload['termination_reason']
        return AgentResult('evidence_only' if outcome == 'completed' else outcome, reason,
                           state.ranking[:self.config.context_top_k] if outcome == 'completed' or auto is not None and outcome=='abstained' or outcome=='abstained' and state.evidence.signals.get('generation_eligible') else [], payload,
                           usage={**budget.snapshot(), 'cache_hits': budget.cache_hits,
                                  'selection_rounds': state.selection_rounds,
                                  'stage_latency_ms': {key: value * 1000 for key, value in state.stage_latencies.items()}},
                           assessment=state.evidence,
                           candidates=[{key: row[key] for key in ('id', 'rank', 'rrf_score', 'reranker_score') if key in row}
                                       for row in state.ranking], selection_history=state.selection_history,
                           inspection=inspection.finish(payload) if inspection is not None else None,
                           candidate_previews=[{'document_id': trace.ref(row['id']), 'source_id': row['id'],
                                                'title': str(row.get('title', ''))[:300],
                                                'text': str(row.get('text', ''))[:1200]}
                                               for row in state.pool] if self.capture_inspection else [])
