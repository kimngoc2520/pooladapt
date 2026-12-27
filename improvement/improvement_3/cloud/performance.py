"""F7.5 bounded physical timing pilot; no training, qrels or score replay.

Frozen design: each dataset has 20 calibration and five disjoint held-out
queries, each measured at every K; five separate warmups per dataset.
Order is seeded independently of outcomes. Stage SLO includes cache probing,
durable CE reservation and production adapter execution, excluding retrieval,
HTTP, initialization and final telemetry persistence. This is not browser E2E.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from ..adapters.reranker import CrossEncoderAdapter
from ..agent.budget import BudgetManager
from ..agent.state import EngineConfig, QueryContext
from src.baselines.sage_slo import BUDGET_GRID

SEED = 20261227
SLOS_MS = (250, 500, 1000)
RESERVE_MS = 25


def lease(owner: Any) -> None:
    """Reserve a whole bounded GPU-owner lease, including cold/idle margins.

    One lease debits 1200 seconds before work. Dispatch stops after 780 owner
    seconds, leaving 180 request seconds plus 180 startup and 60 idle seconds.
    A restart debits another lease; unused/uncertain reservations stay consumed.
    """
    if not owner.campaign_lease:
        owner.live_budget.reserve('gpu_seconds', 1200)
        owner.campaign_lease = True
    if time.perf_counter()-owner.started >= 780:
        raise ValueError('F75_OWNER_LEASE_EXPIRED')


def summary(values: list[float]) -> dict[str, Any]:
    """Describe a finite sample; suppress poorly supported P99 estimates."""
    if not values or not all(np.isfinite(values)):
        raise ValueError('INVALID_PHYSICAL_TIMING')
    return dict(n=len(values), mean=float(np.mean(values)), p50=float(np.percentile(values, 50)),
        p90=float(np.percentile(values, 90)), p95=float(np.percentile(values, 95)),
        p99=float(np.percentile(values, 99)) if len(values) >= 100 else None,
        std=float(np.std(values, ddof=1)) if len(values) > 1 else None)


def runtime_identity(owner: Any, dataset: str) -> dict[str, str]:
    """Bind a profile to exact production source, models and numerical settings."""
    import torch
    model = owner.registry.corpora[dataset].reranker.identity
    return dict(hardware=torch.cuda.get_device_name(0), model_id=model['model_id'],
        model_revision=model['model_revision'], weights_sha256=model['weights_sha256'],
        preprocessing=json.dumps(model['preprocessing'], sort_keys=True), batch_size='8',
        concurrency='1', dataset=dataset, source_revision=os.environ['POOLADAPT_SOURCE_SHA256'],
        platform='modal-main', runtime=json.dumps({p: importlib.metadata.version(p) for p in
            ('torch', 'transformers', 'sentence-transformers', 'numpy')}, sort_keys=True),
        precision='float32-tf32-disabled', execution_path='CrossEncoderAdapter.score/BoundedGPU',
        cache_condition='fresh-isolated-adapter-per-trial', cuda=str(torch.version.cuda),
        timing_instrumentation='delegating-tokenizer-and-CUDA-forward-hooks')


def collect_profile(owner: Any, rows: list[dict] | None = None) -> dict[str, Any]:
    """Summarize physical samples only; no fabricated learned-policy results."""
    if rows is None:
        path = owner.runtime/'f75_timings.jsonl.gz'
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle]
    datasets = {}
    for dataset in ('scifact', 'fiqa'):
        selected = [r for r in rows if r['dataset'] == dataset]
        if not selected:
            continue
        points = {}
        for k in BUDGET_GRID:
            train = [r for r in selected if r['k'] == k and r['role'] == 'calibration']
            heldout = [r for r in selected if r['k'] == k and r['role'] == 'held_out']
            points[str(k)] = {'calibration': summary([r['stage_ms'] for r in train]) if train else None,
                'physical_predict': summary([r['predict_ms'] for r in train]) if train else None,
                'held_out': summary([r['stage_ms'] for r in heldout]) if heldout else None}
        valid = all(p['calibration'] and p['calibration']['n'] == 20 for p in points.values())
        monotonic = valid and all(points[str(a)]['calibration']['p95'] <= points[str(b)]['calibration']['p95']
                                  for a,b in zip(BUDGET_GRID, BUDGET_GRID[1:]))
        validation = {}
        for slo in SLOS_MS:
            feasible = [k for k in BUDGET_GRID if valid and points[str(k)]['calibration']['p95']+RESERVE_MS <= slo]
            # Feasibility ceiling only. It is NOT a substitute SAGE preference.
            k = max(feasible, default=0)
            held = [r for r in selected if r['role'] == 'held_out' and r['k'] == k]
            validation[str(slo)] = dict(feasibility_ceiling_k=k, held_out_n=len(held),
                attainment=sum(r['stage_ms']+RESERVE_MS <= slo for r in held)/len(held) if held else None,
                prediction_mae_ms=float(np.mean([abs(r['stage_ms']-points[str(k)]['calibration']['p95']) for r in held])) if held else None,
                decision_reason='LATENCY_ONLY_CEILING_NOT_SAGE_POLICY' if k else 'NO_FEASIBLE_BUDGET')
        datasets[dataset] = dict(identity=selected[0]['identity'], points=points,
            complete_calibration=bool(valid), monotonic_p95=bool(monotonic), scenarios=validation,
            status='Insufficient Validation', reason='COMPATIBLE_FITTED_SAGE_POLICY_UNAVAILABLE')
    return dict(schema_version='f75-pilot-v1', source_revision=os.environ.get('POOLADAPT_SOURCE_SHA256'),
        status='Insufficient Validation', datasets=datasets, slo_scope='reranking stage incl durable CE reservation; excludes retrieval/transport/init',
        reserve_ms=RESERVE_MS, primary_slo_ms=500, seed=SEED,
        raw_samples=len(rows), physical_pairs=sum(r['attempted'] for r in rows),
        limitations=['Five held-out queries per K cannot establish a production tail guarantee.',
                    'No fitted compatible SAGE preference checkpoint; no new training authorized.',
                    'No SAGE quality point or seven-method winner is inferred from latency feasibility.'])


def calibrate(owner: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Measure one frozen query at all five K, sequentially with durable debits."""
    if set(payload) != {'dataset', 'index', 'query', 'runtime_sha256'}:
        raise ValueError('F75_INPUT_INVALID')
    dataset, index, query = payload['dataset'], payload['index'], payload['query']
    if (dataset not in ('scifact', 'fiqa') or type(index) is not int or not -1 <= index < 25
            or type(query) is not str or not 0 < len(query) <= 8000
            or payload['runtime_sha256'] != os.environ.get('POOLADAPT_SOURCE_SHA256')):
        raise ValueError('F75_INPUT_INVALID')
    neon = getattr(owner.live_approval, 'get', lambda *a:None)('campaign_kind') == 'f76'
    approval = owner.live_approval if neon else owner.live_budget.approval
    expected = approval['calibration_inputs'][dataset][max(index,0)]
    if hashlib.sha256(query.encode()).hexdigest() != expected:
        raise ValueError('F75_INPUT_NOT_FROZEN')
    if not neon:
        lease(owner)
    if dataset not in owner.registry.corpora:
        if not neon:
            owner.live_budget.reserve('initializations')
        owner.ready(dataset)
    resource = owner.registry.corpora[dataset]
    identity = runtime_identity(owner, dataset)
    context = QueryContext('f75-physical', query, query)
    retrieval_started = time.perf_counter_ns()
    pool = resource.retriever.retrieve(context).pool
    retrieval_ms = (time.perf_counter_ns()-retrieval_started)/1e6
    order = list(BUDGET_GRID)
    random.Random(f'{SEED}:{dataset}:{index}').shuffle(order)
    gpu = owner.models.models[1]
    group_started = time.perf_counter()
    new_rows = []
    for k in order:
        if not neon:
            lease(owner)
        if time.perf_counter()-group_started > 100:
            raise ValueError('F75_GROUP_DEADLINE')
        dispatch_id = hashlib.sha256(f'{dataset}:{index}:{k}'.encode()).hexdigest()[:32]
        if not neon:
            owner.live_budget.reserve('queries', dispatch_id=dispatch_id)
        adapter = CrossEncoderAdapter(resource.reranker.reranker, resource.reranker.identity)
        allowance = BudgetManager(EngineConfig(logical_ce_pairs=k, ce_attempt_pairs=k, duration_ms=120000))
        before = dict(gpu.totals)
        gpu.events.clear()  # Diagnostic ring only; cumulative counters stay intact.
        reservation_before = sum(r['latency_ms'] for r in gpu.reservation_events)
        started = time.perf_counter_ns()
        gpu.profile_stages = True
        try:
            adapter.score(context, [r['id'] for r in pool[:k]], pool, allowance)
        finally:
            gpu.profile_stages = False
        stage_ms = (time.perf_counter_ns()-started)/1e6
        attempted = gpu.totals['attempted']-before['attempted']
        if attempted != k or allowance.cache_hits or allowance.successful != k:
            raise ValueError('F75_PHYSICAL_TIMING_CONTRACT')
        row = dict(dataset=dataset, sample=index, role='warmup' if index < 0 else 'calibration' if index < 20 else 'held_out',
            k=k, attempted=attempted, effective_batch_sizes=[min(8,k-start) for start in range(0,k,8)],
            stage_ms=stage_ms, predict_ms=gpu.totals['latency_ms']-before['latency_ms'],
            reservation_ms=sum(r['latency_ms'] for r in gpu.reservation_events)-reservation_before,
            retrieval_ms=retrieval_ms, cache_hits=0, identity=identity)
        row.update(tokenization_ms=sum(e.get('tokenization_ms',0) for e in gpu.events),
            token_lengths=[n for e in gpu.events for n in e.get('token_lengths',[])],
            gpu_forward_ms=sum(e.get('gpu_forward_ms',0) for e in gpu.events),
            cpu_to_gpu_ms=None, gpu_to_cpu_ms=None,
            profiling='delegating-tokenizer-and-CUDA-forward-hooks; transfer subspans unavailable')
        # Persist evidence per completed trial; uncertain reservations remain in SQLite.
        if not neon:
            with gzip.open(owner.runtime/'f75_timings.jsonl.gz', 'at', encoding='utf-8') as handle:
                handle.write(json.dumps(row, allow_nan=False)+'\n')
        new_rows.append(row)
    if neon:
        return {'schema_version':'f76-calibration-group-v1','completed':len(new_rows),
                'physical_pairs':sum(r['attempted'] for r in new_rows),'rows':new_rows}
    result = collect_profile(owner)
    owner.persist('f75_profile', result)
    return {'completed': len(new_rows), 'physical_pairs': sum(r['attempted'] for r in new_rows),
            'profile': result, 'owner_id': owner.owner_id}
