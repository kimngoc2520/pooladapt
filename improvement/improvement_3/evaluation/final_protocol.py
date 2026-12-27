"""Closure proposal: frozen policies, independent baselines, exploratory AUTO.

No input discovery, model construction, TEST release or cloud action on import.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Literal
from pydantic import Field
from .protocol import sha
from .schema import Trial

CONFIG = Path(__file__).resolve().parents[1]/'configs/ag5_5_execution.json'


def configuration() -> dict[str, Any]:
    """Validate immutable predecessors before exposing the execution proposal."""
    value = json.loads(CONFIG.read_text())
    for name, expected in value['frozen_artifacts'].items():
        if sha(CONFIG.parent/name) != expected:
            raise ValueError('FROZEN_RESEARCH_ARTIFACT_CHANGED')
    return value


def arms(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Fifteen measured arms; matched-L is analysis, never another model call."""
    return ([dict(id=f'S0-{k}', strategy='S0', cap=k, fixed_k=k, replay=False)
             for k in config['fixed_prefix_grid']]
            + [dict(id='S1-100', strategy='S1', cap=100, replay=False)]
            + [dict(id=f'{s}-{cap}', strategy=s, cap=cap, replay=False)
               for cap in config['equal_caps'] for s in ('S3','AUTO_STABILITY','AUTO')])


class FinalTrial(Trial):
    """Separate schema identity; v1 persisted records retain their old contract."""
    schema_version: Literal['ag5.5-trial-v1'] = 'ag5.5-trial-v1'
    arm: str = Field(pattern=r'^(S0-(10|20|30|50|100)|S1-100|(S3|AUTO|AUTO_STABILITY)-(20|50|100))$')
    pool_order: list[str] = Field(default_factory=list,max_length=100)
    ce_scores: dict[str,float] = Field(default_factory=dict)
    auto_decisions: list[dict[str,Any]] = Field(default_factory=list)
    engine_trace: dict[str,Any] | None = None


def workload(scifact: int, fiqa: int, *, overhead_usd: float) -> dict[str, Any]:
    """Exact counts for owner-attested cohort sizes; conservative reservations.

    Counts are supplied by the custodian, never inferred by opening locked TEST.
    Continuations require a new reservation and are excluded from this envelope.
    """
    if (type(scifact) is not int or type(fiqa) is not int or scifact < 0 or fiqa < 0
        or not math.isfinite(overhead_usd) or overhead_usd < 0):
        raise ValueError('INVALID_WORKLOAD')
    q = scifact+fiqa
    batches = math.ceil(scifact/10)+math.ceil(fiqa/10)
    return dict(scifact_queries=scifact, fiqa_queries=fiqa, measured_trials=30*q,
        warm_seeds=15*q, total_engine_executions=45*q, batches_minimum=batches,
        maximum_successful_schedule_ce_attempts=1640*q+10*batches,
        maximum_measured_logical_pairs=1640*q, query_embeddings=45*q+batches,
        initialization_ce_pairs_max=10*batches,
        benchmark_reservation_usd=.25*batches, lifecycle_reservation_usd=.15,
        approved_overhead_reservation_usd=overhead_usd,
        total_planning_reservation_usd=.25*batches+.15+overhead_usd,
        actual_billed_usd=None, continuation_budget_included=False,
        test_release='LOCKED_UNTIL_EXPLICIT_APPROVAL')


def main() -> None:
    """Produce an offline plan using counts only, without opening cohort files."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scifact-queries', type=int, required=True)
    parser.add_argument('--fiqa-queries', type=int, default=0)
    parser.add_argument('--overhead-usd', type=float, required=True)
    args=parser.parse_args()
    configuration()
    print(json.dumps(dict(protocol_sha256=sha(CONFIG), **workload(
        args.scifact_queries,args.fiqa_queries,overhead_usd=args.overhead_usd)),indent=2))


if __name__=='__main__':main()
