"""Local synchronous service with nonblocking admission and measured accounting."""
from __future__ import annotations

import secrets
import threading
import time
from dataclasses import asdict
from typing import Any

from .dependencies import ResourceRegistry, ServiceLimits
from .schemas import QueryRequest, QueryResponse
from ..agent.orchestrator import AgentEngine
from ..agent.state import EngineConfig, QueryContext
from ..monitoring.metrics import COUNTERS, LATENCIES, EXTRA_LATENCIES
from ..monitoring.storage import SQLiteTraceStore
from ..adapters.generation_contract import GenerationAccounting


class ServiceError(Exception):
    """Canonical HTTP failure without exception text, paths or input echo."""
    def __init__(self, status: int, code: str) -> None:
        self.status, self.code = status, code


class RemainingTime:
    def __init__(self, deadline: float, *, clock: Any = time.monotonic) -> None:
        # Existing callers pass monotonic absolute deadlines; clock epochs differ
        # on Python 3.11 Windows. Live service explicitly uses its QPC clock.
        self.deadline, self.clock = deadline, clock

    def remaining_seconds(self) -> float:
        return max(0.0, self.deadline-self.clock())


class QueryService:
    """Single-flight across ALL registered corpora, including their GPU resources.

    Excess work is rejected, never queued in a hidden model backlog. This is a
    single-process development policy, not a cross-worker distributed limiter.
    """
    def __init__(self, registry: ResourceRegistry, store: SQLiteTraceStore, limits: ServiceLimits | None = None) -> None:
        self.registry, self.store, self.limits = registry, store, limits or ServiceLimits()
        self.slots = registry.admission
        self.rejections: dict[str, int] = {}
        self.lock = threading.Lock()

    def reject(self, status: int, code: str) -> None:
        with self.lock:
            self.rejections[code] = self.rejections.get(code, 0)+1
        raise ServiceError(status, code)

    def generation_available(self, resource: Any) -> bool:
        """Expose server/adapter readiness without calling the provider transport."""
        generator = resource.generator
        return bool(self.limits.external_generation_authorized and generator is not None
                    and (not getattr(generator, 'is_test_double', False) or resource.record_kind == 'mock')
                    and getattr(generator, 'available', lambda: True)())

    def execute(self, request: QueryRequest) -> QueryResponse:
        """Apply caps before compute; reuse models/cache, never call external by default."""
        started = time.perf_counter()
        from datetime import datetime, timezone
        created_at = datetime.now(timezone.utc).isoformat()
        if request.corpus_id not in self.registry.corpora:
            self.reject(409, 'CORPUS_UNAVAILABLE')
        if request.strategy_id in ('S2', 'S4'):
            self.reject(409, 'SELECTOR_UNAVAILABLE')
        for name, value in request.limits.model_dump().items():
            if name in request.limits.model_fields_set and value > getattr(self.limits, name):
                self.reject(422, 'SERVER_LIMIT_EXCEEDED')
        if request.allow_fallback and not self.limits.full_fallback_enabled:
            self.reject(409, 'FALLBACK_DISABLED')
        if (request.strategy_id.startswith('AUTO') or request.strategy_id in ('PREFIX_AGENTIC','POOLADAPT_AGENTIC')) and request.allow_fallback:
            self.reject(409, 'AUTO_FALLBACK_DISABLED')
        resource = self.registry.corpora[request.corpus_id]
        if request.strategy_id in ('ANCHOR','POOLADAPT_AGENTIC') and not self._anchor_ready(resource):
            self.reject(409, 'SELECTOR_UNAVAILABLE')
        if request.strategy_id in ('PREFIX_AGENTIC','POOLADAPT_AGENTIC') and request.allow_fallback:
            self.reject(409, 'AUTO_FALLBACK_DISABLED')
        if request.generation_mode == 'answer':
            if not self.generation_available(resource):
                self.reject(409, 'GENERATION_UNAVAILABLE')
            if getattr(resource.generator, 'is_test_double', False) and resource.record_kind != 'mock':
                self.reject(409, 'INVALID_PROVENANCE')
        if not self.slots.acquire(blocking=False):
            self.reject(503, 'ADMISSION_LIMIT')
        try:
            return self._execute_admitted(request, resource, started, created_at)
        except ServiceError:
            raise
        except Exception:
            self.reject(503, 'RESOURCE_UNAVAILABLE')
        finally:
            # A synchronous call keeps its slot even after a client disconnect
            # or cooperative deadline; no new work overlaps late inference.
            self.slots.release()

    def _execute_admitted(self, request: QueryRequest, resource: Any, started: float, created_at: str) -> QueryResponse:
        limits = request.limits.model_copy(update={name: getattr(self.limits, name)
            for name in type(request.limits).model_fields if name not in request.limits.model_fields_set})
        deadline = started + limits.duration_ms/1000
        remaining_ms = max(.001, (deadline-time.perf_counter())*1000)
        config = EngineConfig(fixed_k=(request.fixed_k or self.limits.fixed_k) if request.strategy_id in ('S0','ANCHOR') else 10 if (request.strategy_id.startswith('AUTO') or request.strategy_id in ('PREFIX_AGENTIC','POOLADAPT_AGENTIC')) else self.limits.fixed_k, logical_ce_pairs=limits.logical_ce_pairs,
                              ce_attempt_pairs=limits.ce_attempt_pairs, retrieval_iterations=1 if (request.strategy_id.startswith('AUTO') or request.strategy_id in ('PREFIX_AGENTIC','POOLADAPT_AGENTIC')) else limits.retrieval_iterations,
                              selection_rounds=limits.selection_rounds, duration_ms=remaining_ms,
                              policy_actions=self.limits.policy_actions, incremental_enabled=True,
                              retry_enabled=resource.reformulations is not None and not (request.strategy_id.startswith('AUTO') or request.strategy_id in ('PREFIX_AGENTIC','POOLADAPT_AGENTIC')),
                              full_fallback_enabled=request.allow_fallback and self.limits.full_fallback_enabled)
        engine = AgentEngine(resource.retriever, resource.reranker, evaluator=resource.evaluator,
                             config=config, store=self.store, record_kind=resource.record_kind, models=resource.models,
                             reformulations=resource.reformulations, capture_inspection=True)
        result = engine.run(request.query, request.strategy_id)
        request_id = result.trace['request_id']
        if not result.trace['trace_complete']:
            raise ServiceError(503, 'TRACE_WRITE_FAILED')
        status, reason = result.status, result.reason
        # Provider/invalid infrastructure failures are HTTP errors, not planned
        # evidence abstention. Preserve the original engine trace verbatim.
        if reason in ('PROVIDER_FAILED', 'RERANK_FAILED', 'RESOURCE_UNAVAILABLE', 'INVALID_SELECTION', 'CACHE_INTEGRITY_ERROR'):
            status = 'failed'
        answer, citations = None, []
        generation = {'status': 'not_requested', 'provider': None, 'model_id': None,
                      'input_tokens': None, 'output_tokens': None, 'error_code': None}
        generation['citation_spans'] = []
        generation['citation_validation'] = 'not_requested'
        latency = {name: result.usage['stage_latency_ms'].get(name) for name in LATENCIES}
        latency.update({name: result.usage['stage_latency_ms'].get(name) for name in EXTRA_LATENCIES})
        latency.update(getattr(resource.retriever, 'last_timings', {}))
        latency['initialization'] = getattr(resource, 'initialization_ms', None)
        calls = 0
        accounting = GenerationAccounting(synthetic=resource.record_kind == 'mock').model_dump()
        eligible = (result.assessment.assessor_version == 'live-hybrid-evidence-v2'
                    and result.assessment.signals.get('generation_eligible') is True)
        if (status == 'evidence_only' or status == 'abstained' and eligible) and request.generation_mode == 'answer':
            # Frozen gates require SUFFICIENT; live v2 UNKNOWN permits only a
            # bounded answerability check on explicitly eligible CE-scored IDs.
            supported = set(result.assessment.document_ids)
            evidence = [row for row in result.evidence if row['id'] in supported]
            if getattr(resource.generator, 'bounded_live_evidence', False):
                evidence = [dict(row, text=row['text'][:1200]) for row in evidence[:3]]
            if not evidence:
                status, reason = 'abstained', 'EVIDENCE_INSUFFICIENT'
            else:
                before = time.perf_counter()
                try:
                    generated = resource.generator.generate(QueryContext(request_id, request.query, request.query), evidence, RemainingTime(deadline, clock=time.perf_counter))
                    calls = int(generated.dispatched)
                    if generated.accounting is not None:
                        accounting = GenerationAccounting.model_validate(generated.accounting).model_dump()
                    else:
                        # Legacy owner-injected implementations cannot establish provider receipt.
                        accounting = GenerationAccounting(invocation_attempts=calls,
                            uncertain_invocations=calls, failed_invocations=int(calls and generated.status != 'answered'),
                            input_tokens=generated.input_tokens, output_tokens=generated.output_tokens,
                            latency_ms=generated.latency_ms, cost_status='unavailable' if calls else 'not_dispatched',
                            synthetic=resource.record_kind == 'mock').model_dump()
                    generation = {'status': generated.status, 'provider': generated.provider, 'model_id': generated.model_id,
                                  'input_tokens': generated.input_tokens, 'output_tokens': generated.output_tokens,
                                  'error_code': generated.error_code}
                    if generated.status == 'abstained' and generated.error_code in ('EVIDENCE_INSUFFICIENT','EVIDENCE_CONFLICTING'):
                        status, reason = 'abstained', generated.error_code
                        generation['citation_validation'] = 'not_requested'
                    elif generated.status != 'answered':
                        status, reason = ('timed_out' if generated.error_code == 'DEADLINE_EXCEEDED' else 'failed'), generated.error_code or 'PROVIDER_FAILED'
                    elif (not isinstance(generated.answer, str) or not generated.answer.strip()
                          or not generated.citation_document_ids or not set(generated.citation_document_ids) <= supported):
                        status, reason = 'failed', 'UNSUPPORTED_CITATION'
                    elif time.perf_counter() >= deadline:
                        status, reason = 'timed_out', 'DEADLINE_EXCEEDED'
                    else:
                        status, reason = 'answered', 'ANSWER_COMPLETE'
                        answer, citations = generated.answer, list(generated.citation_document_ids)
                        generation['citation_spans'] = list(generated.citation_spans)
                        generation['citation_validation'] = 'validated_exact_quotes' if generated.citation_spans else 'validated_membership'
                except Exception:
                    calls = 1  # Unknown dispatch after entering an arbitrary owner generator.
                    accounting = GenerationAccounting(invocation_attempts=1, uncertain_invocations=1,
                        failed_invocations=1, cost_status='unavailable', synthetic=resource.record_kind == 'mock').model_dump()
                    status, reason = 'failed', 'PROVIDER_FAILED'
                    generation['status'], generation['error_code'] = 'error', reason
                latency['generation'] = (time.perf_counter()-before)*1000
        elif status == 'evidence_only':
            generation['status'] = 'evidence_only'
        accounting['citation_status'] = generation.get('citation_validation', 'rejected' if calls else 'not_requested')
        if calls and status not in ('answered','abstained'):
            accounting['citation_status'] = 'rejected'
        if result.assessment.assessor_version == 'live-hybrid-evidence-v2':
            signals=result.assessment.signals
            accounting.update({key:signals[key] for key in ('generation_eligible','lexical_coverage',
                'supporting_documents','max_ce_logit','max_dense_cosine','evidence_reason')})
            accounting.update(evidence_policy=result.assessment.assessor_version,evidence_verdict=result.assessment.status,
                answer_support_status=('extractive_quotes_only' if accounting.get('answer_form')=='extractive' else 'provider_reports_supported') if status=='answered' else
                'provider_reports_conflicting' if calls and reason=='EVIDENCE_CONFLICTING' else
                'provider_reports_insufficient' if calls and status=='abstained' else 'not_assessed')
        generation['accounting'] = accounting
        latency['end_to_end'] = (time.perf_counter()-started)*1000
        used = {name: result.usage.get(name, 0) for name in COUNTERS}
        used['llm_calls'] = calls
        # Full fallback means an executed FULL_FALLBACK action. Abstention is
        # counted separately; AG2's broad fallback_used field remains untouched.
        fallback = any(row['reason'] == 'FULL_FALLBACK' for row in result.selection_history)
        observation = {'record_kind': resource.record_kind, 'status': status, 'strategy': request.strategy_id,
                       'retry': used['retrieval_iterations'] > 1, 'fallback': fallback, 'usage': used,
                       'latency_ms': latency, 'budget_utilization': used['logical_spent']/limits.logical_ce_pairs if limits.logical_ce_pairs else None,
                       'input_tokens': generation['input_tokens'], 'output_tokens': generation['output_tokens'],
                       'generation_status': generation['status']}
        try:
            self.store.save_generation(request_id, accounting)
            self.store.finish(request_id, observation)
            from collections import Counter
            actions = Counter(event['action'] for event in result.trace['events']
                              if event['phase'] == 'admitted' and event['action'] is not None)
            self.store.save_metadata(request_id, {
                'request_id': request_id, 'trace_id': request_id, 'created_at': created_at,
                'requested_strategy_id': request.strategy_id,
                'effective_strategy_id': result.trace['effective_strategy_id'], 'status': status,
                'logical_limit': limits.logical_ce_pairs, 'ce_attempt_limit': limits.ce_attempt_pairs,
                'logical_spent': used['logical_spent'], 'ce_attempts_dispatched': used['ce_attempts_dispatched'],
                'cache_hits': used['cache_hits'], 'latency_ms': latency['end_to_end'],
                'termination_reason': reason, 'record_kind': resource.record_kind, 'action_counts': dict(actions),
                'budget_violation': used['logical_spent'] > limits.logical_ce_pairs or used['ce_attempts_dispatched'] > limits.ce_attempt_pairs,
                'cache_regime': ('unknown' if not used['logical_spent'] else 'no_reuse' if not used['cache_hits']
                                 else 'all_reused' if not used['ce_attempts_dispatched'] else 'mixed'),
                'execution_regime': getattr(resource, 'execution_regime', 'unknown'),
                **({'auto_policy_sha256': result.trace['auto_decisions'][0]['policy_sha256'],
                    'auto_policy_version': result.trace['auto_decisions'][0]['policy_version']}
                   if result.trace.get('auto_decisions') else {}),
            }, result.inspection)
        except Exception:
            raise ServiceError(503, 'TRACE_WRITE_FAILED') from None
        from ..monitoring.compute_cost import estimate_compute
        response = QueryResponse(request_id=request_id, trace_id=request_id, status=status, answer=answer,
                                 citations=citations, evidence=result.evidence, candidates=result.candidates,
                                 selection_rounds=result.selection_history, requested_strategy_id=request.strategy_id,
                                 effective_strategy_id=result.trace['effective_strategy_id'],
                                 actions=[{'action': event['action'], 'reason_codes': event['reason_codes']}
                                          for event in result.trace['events'] if event['phase'] == 'admitted'],
                                 usage={**result.usage, 'llm_calls': calls, 'input_tokens': generation['input_tokens'],
                                        'output_tokens': generation['output_tokens'], 'monetary_cost': None},
                                 latency_ms=latency, evidence_assessment=asdict(result.assessment),
                                 termination_reason=reason, fallback_used=fallback, generation=generation,
                                 models=result.trace['models'], config_sha256=result.trace['config_sha256'], record_kind=resource.record_kind,
                                 auto_decisions=result.trace.get('auto_decisions',[]),
                                 candidate_previews=result.candidate_previews,
                                 compute_accounting=estimate_compute(latency['end_to_end'],resource.compute_rates))
        return response

    def strategies(self) -> dict[str, Any]:
        ready = bool(self.registry.corpora)
        from ..agent.auto import load_policy
        try:load_policy();auto_ready=True
        except (OSError,ValueError):auto_ready=False
        result = {'schema_version': 'ag3-strategies-v1', 'server_limits': asdict(self.limits),
                'research_decision': {'improvement_2c': 'CLOSED_WITH_INCONCLUSIVE_FINDINGS',
                                      'learned_selector': 'NOT_ACCEPTED', 'ag5_2': 'NOT_AUTHORIZED'},
                'entries': [{'id': name, 'active': ready and name not in ('S2', 'S4') and (not name.startswith('AUTO') or auto_ready),
                             'budget_mode': 'autonomous_stopping' if name.startswith('AUTO') else 'fixed', 'selector_id': 'prefix' if name != 'S1' else 'full',
                             'experimental': name in ('S3', 'S4','AUTO','AUTO_STABILITY'),
                             'available': ready and name not in ('S2','S4') and (not name.startswith('AUTO') or auto_ready),
                             'research_only': False, 'historical': name in ('S3','AUTO','AUTO_STABILITY'),
                             'unavailable': not ready or name in ('S2','S4') or name.startswith('AUTO') and not auto_ready,
                             'unavailable_reason': 'SELECTOR_UNAVAILABLE' if name in ('S2','S4') else 'CORPUS_OR_POLICY_UNAVAILABLE' if not ready or name.startswith('AUTO') and not auto_ready else None,
                             'unavailable_reasons': ['SELECTOR_UNAVAILABLE'] if name in ('S2', 'S4') else
                                ['AUTO_THRESHOLD_UNAVAILABLE'] if name.startswith('AUTO') and not auto_ready else ([] if ready else ['CORPUS_UNAVAILABLE']),
                             'conditions': ['100-document pool and sufficient cumulative budgets'] if name == 'S1' else []}
                            for name in ('S0', 'S1', 'S2', 'S3', 'S4', 'AUTO', 'AUTO_STABILITY')] + self._f6_strategies(ready, auto_ready),
                'research_baselines': [
                    {'id':'PACE_EF','available':False,'experimental':True,'research_only':True,'historical':True,'unavailable':True,'unavailable_reason':'OFFLINE_AGGREGATES_ONLY; no live lexical adapter'},
                    {'id':'SAGE_ADAPTED','available':False,'experimental':True,'research_only':True,'historical':False,'unavailable':True,'unavailable_reason':'AWAITING_CALIBRATION: compatible physical CE profile and accepted policy/SLO operating point missing'}]}
        self._strategy_metadata(result)
        return result

    def _strategy_metadata(self, result: dict[str, Any]) -> None:
        """Add F7 metadata without extending query enums or changing live defaults."""
        from .experiments import f6_catalog
        aggregates = f6_catalog()
        definitions = {
            'S0': ('Fixed Prefix-K', 'RRF prefix', 'fixed', [10, 20, 50], 'prefix_'),
            'S1': ('Full Reranking', 'entire RRF pool', 'full pool', [100], 'full_'),
            'ANCHOR': ('Anchor Selection', 'frozen F5 forced BM25/Dense anchors plus static cosine score', 'fixed', [10, 20, 50], 'anchor_'),
            'PREFIX_AGENTIC': ('Prefix Agentic', 'RRF prefix', 'stability-only blocks of 10', [20, 50, 100], 'prefix_agentic_'),
            'POOLADAPT_AGENTIC': ('PoolAdapt Agentic', 'frozen F5 Anchor ordering', 'stability-only blocks of 10', [20, 50, 100], 'anchor_agentic_'),
            'PACE_EF': ('PACE-adapted (PACE-EF)', 'greedy BM25 lexical maximum evidence coverage', 'fixed prefix of complete PACE-EF ordering', [10, 20, 50], 'pace_'),
            'SAGE_ADAPTED': ('SAGE-adapted', 'RRF prefix', 'historical calibrated logits with explicit SLO feasibility mask', [10, 20, 30, 50, 100], None),
        }
        playground = ('S0', 'S1', 'ANCHOR', 'POOLADAPT_AGENTIC')
        dashboard = ('S0', 'S1', 'PACE_EF', 'SAGE_ADAPTED', 'ANCHOR', 'PREFIX_AGENTIC', 'POOLADAPT_AGENTIC')
        result['surfaces'] = {'playground': list(playground), 'research_dashboard': list(dashboard)}
        for row in result['entries'] + result['research_baselines']:
            name = row['id']
            label, mechanism, budget, budgets, prefix = definitions.get(name,
                (name + ' (historical)', row.get('selector_id', 'historical selector'),
                 row.get('budget_mode', 'historical'), [10, 20, 50], None))
            matches = [r for r in aggregates if prefix and r['method'] in
                       {prefix + str(k) for k in budgets}]
            needs_anchor = name in ('ANCHOR', 'POOLADAPT_AGENTIC')
            live_datasets = sorted(k for k, resource in self.registry.corpora.items()
                                   if not needs_anchor or self._anchor_ready(resource)) if row['available'] else []
            resources = ['registered corpus', 'retriever', 'cross-encoder']
            if needs_anchor:
                resources.append('compatible pinned preloaded document vectors')
            if name == 'PACE_EF':
                resources = ['verified F6 aggregates; live requires query tokens, corpus IDF/avgdl and BM25 term factors']
            if name == 'SAGE_ADAPTED':
                resources = ['accepted policy provenance and feature schema', 'explicit latency SLO and reserve',
                             'physical warm-model cold-CE-cache latency profile for the exact runtime',
                             'elapsed/deadline telemetry including queue and remaining pair budgets']
            row.update(display_name=label, strategy_id=name, selection_mechanism=mechanism,
                       budget_mechanism=budget, supported_budgets=budgets,
                       supported_datasets=live_datasets if not row['research_only'] else sorted({r['dataset'] for r in matches}),
                       target_datasets=['scifact', 'fiqa'], required_resources=resources,
                       live_executable=row['available'], offline_results_available=bool(matches),
                       experimental_status='awaiting_calibration' if name == 'SAGE_ADAPTED' else
                           'offline_benchmark' if row['research_only'] else
                           'historical' if row['historical'] else 'experimental' if row['experimental'] else 'maintained',
                       research_provenance={'report':'results/improvement_3/f6/report_vi.md',
                                            'aggregate_ids':[r['id'] for r in matches],
                                            'scope':'exploratory; no physical GPU latency validation'},
                       availability={'live': row['available'], 'offline_benchmark': bool(matches),
                                     'fixture_adapter': name == 'SAGE_ADAPTED'},
                       surfaces=[s for s, ids in result['surfaces'].items() if name in ids])


    @staticmethod
    def _anchor_ready(resource: Any) -> bool:
        """Require existing compatible vectors and a verified pinned encoder identity."""
        dense = getattr(resource.retriever, 'dense', None)
        vectors = getattr(dense, '_document_embeddings', None)
        ids = getattr(dense, 'document_ids', None)
        if vectors is None or ids is None or getattr(vectors, 'shape', None) != (len(ids), 384):
            return False
        if resource.record_kind == 'mock':
            return True
        model = (resource.models or {}).get('dense') or {}
        return (model.get('identity_status') == 'verified_loaded'
                and model.get('revision') == '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
                and model.get('model_id') == 'sentence-transformers/all-MiniLM-L6-v2')

    def _f6_strategies(self, ready: bool, auto_ready: bool) -> list[dict[str, Any]]:
        anchor_ready = any(self._anchor_ready(x) for x in self.registry.corpora.values())
        rows = []
        for name in ('ANCHOR','PREFIX_AGENTIC','POOLADAPT_AGENTIC'):
            available = ready and (name == 'ANCHOR' or auto_ready) and (name == 'PREFIX_AGENTIC' or anchor_ready)
            reasons = [] if available else ['SELECTOR_UNAVAILABLE' if ready and not anchor_ready and name != 'PREFIX_AGENTIC' else 'CORPUS_OR_POLICY_UNAVAILABLE']
            rows.append(dict(id=name, active=available, available=available, experimental=True, research_only=False, historical=False, unavailable=not available, unavailable_reason='; '.join(reasons) or None, unavailable_reasons=reasons, budget_mode='fixed' if name=='ANCHOR' else 'autonomous_stopping', selector_id='prefix' if name=='PREFIX_AGENTIC' else 'f5_anchor', conditions=['Experimental F6; cached compatible document vectors required; K=10/20/50' if name=='ANCHOR' else 'Frozen Stability-only 10-document blocks; UNKNOWN never authorizes generation']))
        return rows
