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
from ..monitoring.metrics import COUNTERS, LATENCIES
from ..monitoring.storage import SQLiteTraceStore


class ServiceError(Exception):
    """Canonical HTTP failure without exception text, paths or input echo."""
    def __init__(self, status: int, code: str) -> None:
        self.status, self.code = status, code


class RemainingTime:
    def __init__(self, deadline: float) -> None:
        self.deadline = deadline

    def remaining_seconds(self) -> float:
        return max(0.0, self.deadline-time.monotonic())


class QueryService:
    """Single-flight across ALL registered corpora, including their GPU resources.

    Excess work is rejected, never queued in a hidden model backlog. This is a
    single-process development policy, not a cross-worker distributed limiter.
    """
    def __init__(self, registry: ResourceRegistry, store: SQLiteTraceStore, limits: ServiceLimits | None = None) -> None:
        self.registry, self.store, self.limits = registry, store, limits or ServiceLimits()
        self.slots = threading.BoundedSemaphore(1)
        self.rejections: dict[str, int] = {}
        self.lock = threading.Lock()

    def reject(self, status: int, code: str) -> None:
        with self.lock:
            self.rejections[code] = self.rejections.get(code, 0)+1
        raise ServiceError(status, code)

    def execute(self, request: QueryRequest) -> QueryResponse:
        """Apply caps before compute; reuse models/cache, never call external by default."""
        started = time.monotonic()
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
        resource = self.registry.corpora[request.corpus_id]
        if request.generation_mode == 'answer':
            if not self.limits.external_generation_authorized or resource.generator is None:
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
        remaining_ms = max(.001, (deadline-time.monotonic())*1000)
        config = EngineConfig(fixed_k=self.limits.fixed_k, logical_ce_pairs=limits.logical_ce_pairs,
                              ce_attempt_pairs=limits.ce_attempt_pairs, retrieval_iterations=limits.retrieval_iterations,
                              selection_rounds=limits.selection_rounds, duration_ms=remaining_ms,
                              policy_actions=self.limits.policy_actions, incremental_enabled=True,
                              retry_enabled=resource.reformulations is not None,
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
        latency = {name: result.usage['stage_latency_ms'].get(name) for name in LATENCIES}
        calls = 0
        if status == 'evidence_only' and request.generation_mode == 'answer':
            # Engine completed only after an explicit sufficient-evidence verdict.
            # Pass the verdict's supported IDs, not arbitrary unscored tail rows.
            supported = set(result.assessment.document_ids)
            evidence = [row for row in result.evidence if row['id'] in supported]
            if not evidence:
                status, reason = 'abstained', 'EVIDENCE_INSUFFICIENT'
            else:
                before = time.monotonic()
                try:
                    generated = resource.generator.generate(QueryContext(request_id, request.query, request.query), evidence, RemainingTime(deadline))
                    calls = int(generated.dispatched)
                    generation = {'status': generated.status, 'provider': generated.provider, 'model_id': generated.model_id,
                                  'input_tokens': generated.input_tokens, 'output_tokens': generated.output_tokens,
                                  'error_code': generated.error_code}
                    if generated.status != 'answered':
                        status, reason = ('timed_out' if generated.error_code == 'DEADLINE_EXCEEDED' else 'failed'), generated.error_code or 'PROVIDER_FAILED'
                    elif (not isinstance(generated.answer, str) or not generated.answer.strip()
                          or not generated.citation_document_ids or not set(generated.citation_document_ids) <= supported):
                        status, reason = 'failed', 'UNSUPPORTED_CITATION'
                    elif time.monotonic() >= deadline:
                        status, reason = 'timed_out', 'DEADLINE_EXCEEDED'
                    else:
                        status, reason = 'answered', 'ANSWER_COMPLETE'
                        answer, citations = generated.answer, list(generated.citation_document_ids)
                except Exception:
                    status, reason = 'failed', 'PROVIDER_FAILED'
                    generation['status'], generation['error_code'] = 'error', reason
                latency['generation'] = (time.monotonic()-before)*1000
        elif status == 'evidence_only':
            generation['status'] = 'evidence_only'
        latency['end_to_end'] = (time.monotonic()-started)*1000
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
                'execution_regime': 'unknown',
            }, result.inspection)
        except Exception:
            raise ServiceError(503, 'TRACE_WRITE_FAILED') from None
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
                                 models=result.trace['models'], config_sha256=result.trace['config_sha256'], record_kind=resource.record_kind)
        return response

    def strategies(self) -> dict[str, Any]:
        ready = bool(self.registry.corpora)
        return {'schema_version': 'ag3-strategies-v1', 'server_limits': asdict(self.limits),
                'entries': [{'id': name, 'active': ready and name not in ('S2', 'S4'),
                             'budget_mode': 'fixed', 'selector_id': 'prefix' if name != 'S1' else 'full',
                             'experimental': name in ('S3', 'S4'),
                             'unavailable_reasons': ['SELECTOR_UNAVAILABLE'] if name in ('S2', 'S4') else ([] if ready else ['CORPUS_UNAVAILABLE']),
                             'conditions': ['100-document pool and sufficient cumulative budgets'] if name == 'S1' else []}
                            for name in ('S0', 'S1', 'S2', 'S3', 'S4')]}
