"""Finite observed aggregates with denominators; unlabeled quality is unavailable."""
from __future__ import annotations

import math
from collections import Counter
from typing import Any
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import time

LATENCIES = ('retrieval', 'selector', 'reranker', 'generation', 'end_to_end')
EXTRA_LATENCIES = ('initialization', 'query_embedding', 'bm25', 'dense', 'fusion', 'policy', 'evidence')
COUNTERS = ('logical_spent', 'unique_pairs', 'ce_attempts_dispatched', 'successful_pairs', 'uncertain_pairs',
            'cache_hits', 'selection_rounds', 'retrieval_iterations', 'llm_calls')


class InferenceMeasurement:
    """Opt-in calibration collector; no model import, CUDA initialization or IO.

    CUDA callers inject torch.cuda.synchronize and memory_allocated (or peak
    counters reset outside measured scopes). Durations include host overhead.
    Query embedding is nested in retrieval: do not sum overlapping stages.
    Missing measurements remain null, never inferred from cached CE timing.
    """
    STAGES = ('cold_initialization', 'retrieval', 'query_embedding', 'selection',
              'cross_encoder', 'agent_policy', 'backend_execution', 'network',
              'frontend_request', 'end_to_end')

    def __init__(self, *, identity: dict[str, str], model_state: str, ce_cache_state: str,
                 synchronize: Callable[[], None] | None = None,
                 gpu_memory: Callable[[], int] | None = None,
                 clock_ns: Callable[[], int] = time.perf_counter_ns) -> None:
        if model_state not in ('cold', 'warm') or ce_cache_state not in ('cold', 'warm', 'replay'):
            raise ValueError('INVALID_MEASUREMENT_STATE')
        if not identity or not all(type(v) is str and v for v in identity.values()):
            raise ValueError('MISSING_MEASUREMENT_IDENTITY')
        if 'cuda' in identity.get('device', '').lower() and (synchronize is None or gpu_memory is None):
            raise ValueError('CUDA_SYNCHRONIZATION_AND_MEMORY_REQUIRED')
        self.identity = dict(identity)
        self.model_state, self.ce_cache_state = model_state, ce_cache_state
        self.synchronize, self.gpu_memory, self.clock_ns = synchronize, gpu_memory, clock_ns
        self.stages: dict[str, float] = {}
        self.failed: set[str] = set()

    @contextmanager
    def stage(self, name: str, *, cuda: bool = False) -> Iterator[None]:
        """Time a stage with QPC/perf_counter_ns; synchronize both CUDA boundaries."""
        if name not in self.STAGES or name in self.stages:
            raise ValueError('INVALID_OR_REPEATED_MEASUREMENT_STAGE')
        if cuda and self.synchronize is None:
            raise ValueError('CUDA_SYNCHRONIZATION_REQUIRED')
        if name == 'cross_encoder' and 'cuda' in self.identity.get('device', '').lower() and not cuda:
            raise ValueError('CUDA_SYNCHRONIZATION_REQUIRED')
        if cuda:
            self.synchronize()
        started = self.clock_ns()
        try:
            yield
        except BaseException:
            self.failed.add(name)
            raise
        finally:
            if cuda:
                self.synchronize()
            self.stages[name] = (self.clock_ns() - started) / 1_000_000

    def snapshot(self, *, logical_pairs: int, unique_pairs: int, attempted_pairs: int,
                 cache_hits: int, deadline_ms: float) -> dict[str, Any]:
        """Export only telemetry with explicit missing values and provenance."""
        if (any(type(v) is not int or v < 0 for v in (logical_pairs, unique_pairs, attempted_pairs, cache_hits))
                or unique_pairs > logical_pairs or cache_hits > logical_pairs
                or type(deadline_ms) not in (int, float) or not math.isfinite(deadline_ms) or deadline_ms <= 0):
            raise ValueError('INVALID_MEASUREMENT_TELEMETRY')
        elapsed = self.stages.get('end_to_end')
        memory = self.gpu_memory() if self.gpu_memory else None
        if memory is not None and (type(memory) is not int or memory < 0):
            raise ValueError('INVALID_GPU_MEMORY')
        return {'schema_version': 'f7-calibration-v1', 'identity': self.identity,
                'timer': 'perf_counter_ns', 'timer_resolution_seconds': time.get_clock_info('perf_counter').resolution,
                'model_state': self.model_state, 'ce_cache_state': self.ce_cache_state,
                'latency_ms': {name: self.stages.get(name) for name in self.STAGES},
                'failed_stages': sorted(self.failed), 'gpu_memory_bytes': memory,
                'logical_pairs': logical_pairs, 'unique_pairs': unique_pairs,
                'attempted_pairs': attempted_pairs, 'cache_hits': cache_hits,
                'deadline_violation': elapsed > deadline_ms if elapsed is not None else None,
                'physical_ce_profile_eligible': self.ce_cache_state == 'cold' and self.model_state == 'warm'
                    and attempted_pairs > 0 and cache_hits == 0 and not self.failed
                    and 'cross_encoder' in self.stages}


def validate_observation(row: dict[str, Any]) -> None:
    """Forbid content and arbitrary metadata at the durable metrics boundary."""
    def require(condition: bool) -> None:
        if not condition:
            raise ValueError('Invalid privacy-filtered service observation')
    require(set(row) == {'record_kind', 'status', 'strategy', 'retry', 'fallback', 'usage', 'latency_ms', 'budget_utilization',
                         'input_tokens', 'output_tokens', 'generation_status'})
    require(row['record_kind'] in ('mock', 'measured', 'illustrative'))
    require(row['status'] in ('evidence_only', 'answered', 'abstained', 'failed', 'timed_out'))
    require(row['strategy'] in ('S0', 'S1', 'S2', 'S3', 'S4','AUTO','AUTO_STABILITY','ANCHOR','PREFIX_AGENTIC','POOLADAPT_AGENTIC'))
    require(type(row['retry']) is bool and type(row['fallback']) is bool)
    require(set(row['usage']) == set(COUNTERS))
    require(all(type(value) is int and value >= 0 for value in row['usage'].values()))
    require(set(LATENCIES) <= set(row['latency_ms']) <= set(LATENCIES+EXTRA_LATENCIES))
    require(all(value is None or (type(value) in (int, float) and math.isfinite(value) and value >= 0)
                for value in (*row['latency_ms'].values(), row['budget_utilization'])))
    require(row['budget_utilization'] is None or row['budget_utilization'] <= 1)
    require(all(value is None or (type(value) is int and value >= 0) for value in (row['input_tokens'], row['output_tokens'])))
    require(row['generation_status'] in ('evidence_only', 'answered', 'abstained', 'error', 'not_requested'))


def aggregate(rows: list[dict[str, Any]], *, strategy: str | None = None, record_kind: str = 'measured') -> dict[str, Any]:
    """Separate mock/real populations and include sample/missing counts for quantiles."""
    selected = [row for row in rows if row['record_kind'] == record_kind and (strategy is None or row['strategy'] == strategy)]
    count = len(selected)
    def distribution(name: str) -> dict[str, Any]:
        values = sorted(row['latency_ms'].get(name) for row in selected if row['latency_ms'].get(name) is not None)
        def quantile(p: float) -> float | None:
            if not values:
                return None
            index = (len(values)-1)*p; low = int(index); high = min(low+1, len(values)-1)
            return values[low] + (values[high]-values[low])*(index-low)
        return {'n': len(values), 'missing': count-len(values), 'p50': quantile(.5), 'p95': quantile(.95), 'mean': sum(values)/len(values) if values else None}
    return {'population': {'n': count, 'record_kind': record_kind, 'strategy_id': strategy, 'window': 'last 10000 persisted service observations'},
            'strategy_distribution': dict(Counter(row['strategy'] for row in selected)),
            'status_counts': dict(Counter(row['status'] for row in selected)),
            'usage_totals': {name: sum(row['usage'][name] for row in selected) for name in COUNTERS},
            'latency_ms': {name: distribution(name) for name in LATENCIES+EXTRA_LATENCIES},
            'rates': {name: {'numerator': sum(bool(predicate(row)) for row in selected), 'denominator': count,
                             'value': sum(bool(predicate(row)) for row in selected)/count if count else None}
                      for name, predicate in {'retry': lambda row: row['retry'], 'fallback': lambda row: row['fallback'],
                                              'error': lambda row: row['status'] in ('failed', 'timed_out'),
                                              'abstention': lambda row: row['status'] == 'abstained'}.items()},
            'budget_utilization': {'n': sum(row['budget_utilization'] is not None for row in selected),
                                   'mean': (sum(row['budget_utilization'] for row in selected if row['budget_utilization'] is not None)
                                            / sum(row['budget_utilization'] is not None for row in selected))
                                   if any(row['budget_utilization'] is not None for row in selected) else None},
            'retrieval_quality': {'status': 'unavailable', 'reason': 'unlabeled live requests; no benchmark evaluation'},
            'monetary_cost': None,
            'latency_scope': 'service admission through engine persistence and generation; excludes final metrics commit, response serialization and transport'}
