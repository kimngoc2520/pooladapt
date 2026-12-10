"""Finite observed aggregates with denominators; unlabeled quality is unavailable."""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

LATENCIES = ('retrieval', 'selector', 'reranker', 'generation', 'end_to_end')
COUNTERS = ('logical_spent', 'unique_pairs', 'ce_attempts_dispatched', 'successful_pairs', 'uncertain_pairs',
            'cache_hits', 'selection_rounds', 'retrieval_iterations', 'llm_calls')


def validate_observation(row: dict[str, Any]) -> None:
    """Forbid content and arbitrary metadata at the durable metrics boundary."""
    def require(condition: bool) -> None:
        if not condition:
            raise ValueError('Invalid privacy-filtered service observation')
    require(set(row) == {'record_kind', 'status', 'strategy', 'retry', 'fallback', 'usage', 'latency_ms', 'budget_utilization',
                         'input_tokens', 'output_tokens', 'generation_status'})
    require(row['record_kind'] in ('mock', 'measured', 'illustrative'))
    require(row['status'] in ('evidence_only', 'answered', 'abstained', 'failed', 'timed_out'))
    require(row['strategy'] in ('S0', 'S1', 'S2', 'S3', 'S4'))
    require(type(row['retry']) is bool and type(row['fallback']) is bool)
    require(set(row['usage']) == set(COUNTERS))
    require(all(type(value) is int and value >= 0 for value in row['usage'].values()))
    require(set(row['latency_ms']) == set(LATENCIES))
    require(all(value is None or (type(value) in (int, float) and math.isfinite(value) and value >= 0)
                for value in (*row['latency_ms'].values(), row['budget_utilization'])))
    require(row['budget_utilization'] is None or row['budget_utilization'] <= 1)
    require(all(value is None or (type(value) is int and value >= 0) for value in (row['input_tokens'], row['output_tokens'])))
    require(row['generation_status'] in ('evidence_only', 'answered', 'error', 'not_requested'))


def aggregate(rows: list[dict[str, Any]], *, strategy: str | None = None, record_kind: str = 'measured') -> dict[str, Any]:
    """Separate mock/real populations and include sample/missing counts for quantiles."""
    selected = [row for row in rows if row['record_kind'] == record_kind and (strategy is None or row['strategy'] == strategy)]
    count = len(selected)
    def distribution(name: str) -> dict[str, Any]:
        values = sorted(row['latency_ms'][name] for row in selected if row['latency_ms'][name] is not None)
        def quantile(p: float) -> float | None:
            if not values:
                return None
            index = (len(values)-1)*p; low = int(index); high = min(low+1, len(values)-1)
            return values[low] + (values[high]-values[low])*(index-low)
        return {'n': len(values), 'missing': count-len(values), 'p50': quantile(.5), 'p95': quantile(.95)}
    return {'population': {'n': count, 'record_kind': record_kind, 'strategy_id': strategy, 'window': 'last 10000 persisted service observations'},
            'strategy_distribution': dict(Counter(row['strategy'] for row in selected)),
            'status_counts': dict(Counter(row['status'] for row in selected)),
            'usage_totals': {name: sum(row['usage'][name] for row in selected) for name in COUNTERS},
            'latency_ms': {name: distribution(name) for name in LATENCIES},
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
