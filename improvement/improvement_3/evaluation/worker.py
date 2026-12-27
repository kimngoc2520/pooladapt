"""Owner-injected retrieval-only benchmark worker; no model construction."""
from __future__ import annotations

from dataclasses import replace
import time
from typing import Any

from ..adapters.reranker import CrossEncoderAdapter
from ..agent.evidence import ObservableEvidenceEvaluator
from ..agent.orchestrator import AgentEngine
from ..agent.state import EngineConfig
from ..agent.state import digest


class EngineWorker:
    """Share verified read-only models; isolate CE pair caches per trial/arm.

    Caller must hold the same single-owner admission gate as normal queries.
    No historical research CE cache is consulted, even for warm trials.
    """
    def __init__(self, resource: Any, config: dict[str, Any], *, capture_trace: bool = False) -> None:
        from .protocol import proposal
        from .final_protocol import configuration
        if config != proposal() and config != configuration():
            raise ValueError('FROZEN_POLICY_MISMATCH')
        self.resource, self.config = resource, config
        self.capture_trace = capture_trace

    def execute(self, query: str, arm: dict[str, Any], cache: str, *, matched_k: int | None = None) -> dict[str, Any]:
        """Run one measured request; warm seed work is separately returned."""
        c = self.config
        reranker = CrossEncoderAdapter(self.resource.reranker.reranker, self.resource.reranker.identity)
        config = EngineConfig(**{key: c[key] for key in (
            'fixed_k', 'retrieval_iterations', 'selection_rounds', 'policy_actions', 'duration_ms',
            'context_top_k', 'retry_enabled', 'skip_enabled', 'full_fallback_enabled')},
            logical_ce_pairs=arm['cap'], ce_attempt_pairs=arm['cap'], incremental_enabled=True)
        if 'fixed_k' in arm:
            config = replace(config, fixed_k=arm['fixed_k'])
        if arm['replay']:
            if matched_k not in (10,20,30,50,100):
                raise ValueError('MATCHED_REPLAY_UNAVAILABLE')
            config = replace(config, fixed_k=matched_k)
        def run() -> Any:
            return AgentEngine(self.resource.retriever, reranker, config=config,
                evaluator=ObservableEvidenceEvaluator(minimum_coverage=None),
                record_kind=self.resource.record_kind, models=self.resource.models,
                capture_inspection=True).run(query, arm['strategy'])
        seed_usage = None
        if cache == 'warm':
            seed_result = run()
            seed_usage = seed_result.usage
            if not seed_result.trace['trace_complete'] or seed_result.reason in ('RERANK_FAILED','DEADLINE_EXCEEDED','RESOURCE_UNAVAILABLE'):
                return {'status':'failed', 'reason':'WARM_SEED_FAILED', 'ranking':[],
                    'usage':None, 'latency_ms':{}, 'engine_elapsed_ms':None,
                    'trace_complete':False,
                    'seed_usage':seed_usage, 'generation_calls':0}
        started = time.monotonic()
        result = run()
        elapsed = (time.monotonic()-started)*1000
        # Full terminal ranking is exposed only to this isolated evaluator.
        ranking = [row['id'] for row in result.candidates]
        value = {'status': result.status, 'reason': result.reason, 'ranking': ranking,
                'usage': {k:v for k,v in result.usage.items() if k!='stage_latency_ms'},
                'latency_ms': result.usage['stage_latency_ms'],
                'engine_elapsed_ms': elapsed, 'trace_complete': result.trace['trace_complete'],
                'trace_sha256':digest(result.trace), 'trace_budget':result.trace['final_budget'],
                'seed_usage': seed_usage, 'generation_calls': 0}
        if c.get('version')=='ag5.5-closure-proposal-v1':
            value.update(pool_order=[r['id'] for r in sorted(result.candidates,key=lambda r:r['rank'])],
                ce_scores={r['id']:r['reranker_score'] for r in result.candidates if 'reranker_score' in r},
                auto_decisions=result.trace.get('auto_decisions',[]))
            if self.capture_trace:value['engine_trace']=result.trace
        return value
