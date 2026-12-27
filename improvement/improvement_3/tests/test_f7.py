"""F7 fixture-only SLO, registry and timing contracts; no inference or data access."""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
import time

import pytest

from ..adapters.sage import LatencyProfile, SageSLOAdapter, SLOConfig
from ..monitoring.metrics import InferenceMeasurement
from src.baselines.sage_slo import BUDGET_GRID, select_budget
from src.baselines.pace_ef import evidence_frontload, select_prefix


IDENTITY = dict(hardware='fixture-T4', model_revision='fixture-sha', preprocessing='fixture-256',
                batch_size='16', concurrency='1', dataset='synthetic', source_revision='fixture', platform='fixture-modal',
                runtime='fixture-python-torch-cuda', precision='float32', model_id='fixture-model')


def profile() -> LatencyProfile:
    """Synthetic monotonic latency points; never admit to real execution."""
    return LatencyProfile(IDENTITY, {k: float(k) for k in BUDGET_GRID},
                          {k: 20 for k in BUDGET_GRID}, 'SYNTHETIC_FIXTURE', synthetic=True)


def decide(*, fixture=True, latency=None, config=None, **changes):
    adapter = SageSLOAdapter(config or SLOConfig(100, 10), latency or profile(), IDENTITY,
                             fixture_mode=fixture)
    args = dict(logits=[0, 1, 2, 3, 4], elapsed_ms=20., deadline_remaining_ms=80.,
                logical_remaining=100, attempts_remaining=100, pool_size=100)
    args.update(changes)
    return adapter.decide(**args)


def test_policy_mask_ties_budget_and_prefix_parity():
    assert select_budget([0] * 5) == 10
    d = decide()
    assert (d.budget, d.reason, d.feasible_budgets) == (50, 'POLICY_FEASIBILITY_MASKED', (10, 20, 30, 50))
    assert decide(logits=[0] * 5).budget == 10
    assert decide(attempts_remaining=20).budget == 20
    assert decide(logical_remaining=10).budget == 10
    assert decide(pool_size=5).reason == 'NO_FEASIBLE_BUDGET'
    assert decide(attempts_remaining=0).budget == 0
    pool = [dict(id=str(i), rank=i + 1) for i in range(100)]
    assert SageSLOAdapter.select(pool, d) == pool[:50]
    with pytest.raises(ValueError):
        SageSLOAdapter.select(list(reversed(pool)), d)


@pytest.mark.parametrize('changes,reason', [
    ({'elapsed_ms': 100}, 'DEADLINE_EXCEEDED'),
    ({'deadline_remaining_ms': 0}, 'DEADLINE_EXCEEDED'),
    ({'elapsed_ms': None}, 'INVALID_OR_MISSING_TELEMETRY'),
    ({'elapsed_ms': float('nan')}, 'INVALID_OR_MISSING_TELEMETRY'),
    ({'deadline_remaining_ms': -1}, 'INVALID_OR_MISSING_TELEMETRY'),
    ({'elapsed_ms': True}, 'INVALID_OR_MISSING_TELEMETRY'),
    ({'logits': [0, 0, float('inf'), 0, 0]}, 'INVALID_POLICY_OUTPUT'),
    ({'logits': []}, 'INVALID_POLICY_OUTPUT'),
    ({'logits': None}, 'POLICY_UNAVAILABLE'),
    ({'attempts_remaining': True}, 'INVALID_BUDGET_TELEMETRY'),
    ({'deadline_remaining_ms': 19}, 'NO_FEASIBLE_BUDGET'),
])
def test_fail_closed(changes, reason):
    result = decide(**changes)
    assert result.budget == 0 and result.reason == reason
    assert SageSLOAdapter.select([], result) == []


def test_profile_compatibility_no_cpu_kaggle_modal_or_cache_replay_mix():
    assert decide(fixture=False).reason == 'LATENCY_PROFILE_INCOMPATIBLE'
    for p in (replace(profile(), identity={**IDENTITY, 'hardware': 'CPU'}),
              replace(profile(), identity={**IDENTITY, 'platform': 'fixture-kaggle'}),
              replace(profile(), timing_kind='ce_cache_replay'),
              replace(profile(), samples={k: 1 for k in BUDGET_GRID}),
              replace(profile(), ce_p95_ms={10: 5.}),
              replace(profile(), ce_p95_ms={k: float('nan') for k in BUDGET_GRID})):
        assert decide(latency=p).reason == 'LATENCY_PROFILE_INCOMPATIBLE'
    adapter = SageSLOAdapter(SLOConfig(100, 10), None, IDENTITY)
    assert adapter.decide([0] * 5, elapsed_ms=0, deadline_remaining_ms=100,
                          logical_remaining=100, attempts_remaining=100, pool_size=100).reason == 'LATENCY_PROFILE_MISSING'
    assert decide(elapsed_ms=80, deadline_remaining_ms=20).budget == 10  # equality is feasible
    assert decide(config=SLOConfig(200, 0), elapsed_ms=0, deadline_remaining_ms=200).reason == 'POLICY_FEASIBLE'


@pytest.mark.parametrize('slo,reserve,temp', [(0, 0, 1), (100, -1, 1), (100, 0, 0), (float('nan'), 0, 1)])
def test_explicit_slo_validation(slo, reserve, temp):
    with pytest.raises(ValueError):
        SLOConfig(slo, reserve, temp)


def test_pace_coverage_order_budget_and_input_order_independence():
    rows = [dict(id='a', original_rank=1, rho=1., term_contributions={'x': 1}),
            dict(id='b', original_rank=2, rho=1., term_contributions={'x': 2}),
            dict(id='c', original_rank=3, rho=1., term_contributions={'y': 3})]
    result = evidence_frontload(rows, {'x': 1., 'y': 1.})
    assert [r['id'] for r in result] == ['c', 'b', 'a']
    assert result == evidence_frontload(list(reversed(rows)), {'x': 1., 'y': 1.})
    assert [r['marginal_contribution'] for r in result] == [3., 2., 0.]
    for k in range(4):
        assert len(select_prefix(result, k)) == k
    with pytest.raises(ValueError):
        select_prefix(result, 4)


def test_high_resolution_and_cuda_boundary_measurements():
    ticks = iter([0, 123456, 200000, 320000])
    calls = []
    m = InferenceMeasurement(identity={'device': 'cuda:0'}, model_state='warm', ce_cache_state='cold',
                             synchronize=lambda: calls.append('sync'), gpu_memory=lambda: 42,
                             clock_ns=lambda: next(ticks))
    with m.stage('cross_encoder', cuda=True):
        pass
    with m.stage('end_to_end'):
        pass
    snap = m.snapshot(logical_pairs=10, unique_pairs=10, attempted_pairs=10, cache_hits=0, deadline_ms=.1)
    assert calls == ['sync', 'sync']
    assert snap['latency_ms']['cross_encoder'] == .123456
    assert snap['latency_ms']['retrieval'] is None
    assert snap['deadline_violation'] and snap['gpu_memory_bytes'] == 42
    assert snap['physical_ce_profile_eligible']
    assert time.get_clock_info('perf_counter').monotonic
    assert time.get_clock_info('perf_counter').resolution < .001
    with pytest.raises(ValueError):
        InferenceMeasurement(identity={'device': 'cuda:0'}, model_state='warm', ce_cache_state='cold')
    for cache in ('warm', 'replay'):
        obj = InferenceMeasurement(identity={'device': 'cpu'}, model_state='warm', ce_cache_state=cache)
        assert not obj.snapshot(logical_pairs=10, unique_pairs=10, attempted_pairs=0, cache_hits=10,
                                deadline_ms=100)['physical_ce_profile_eligible']


def test_deadline_clocks_keep_their_own_epoch():
    from ..api.service import RemainingTime
    # Python 3.11 Windows monotonic and perf_counter have different origins.
    legacy = RemainingTime(time.monotonic() + 10)
    assert 0 < legacy.remaining_seconds() <= 10
    explicit = RemainingTime(105, clock=lambda: 100.)
    assert explicit.remaining_seconds() == 5
    explicit.deadline = 99
    assert explicit.remaining_seconds() == 0


def test_sage_observations_never_replace_missing_physical_measurements():
    adapter = SageSLOAdapter(SLOConfig(100,10), profile(), IDENTITY, fixture_mode=True)
    decision = decide()
    missing = adapter.record(decision, ce_allowance=50)
    assert missing['predicted_latency_ms'] == 50
    assert missing['observed_latency_ms'] is None and missing['slo_violation'] is None
    measured = adapter.record(decision, ce_allowance=50, observed_ms=71, actual_pairs=51)
    assert measured['slo_violation'] and measured['budget_violation']
    fallback = adapter.record(decide(attempts_remaining=0), ce_allowance=0, observed_ms=0, actual_pairs=0)
    assert fallback['slo_violation'] is None and fallback['fallback_reason']=='NO_FEASIBLE_BUDGET'


def test_f75_quantiles_do_not_invent_tail_precision():
    from ..cloud.performance import summary
    assert summary([1.,2.,3.])['p99'] is None
    assert summary(list(map(float,range(100))))['p99'] is not None
    with pytest.raises(ValueError):summary([float('nan')])


def test_registry_schema_dashboard_and_frozen_aggregate_compatibility(tmp_path):
    from fastapi.testclient import TestClient
    from .test_api import app_for, resources, post
    from ..api.experiments import f6_catalog
    with TestClient(app_for(tmp_path, resources())) as client:
        data = client.get('/strategies').json()
        assert data['surfaces']['playground'] == ['S0', 'S1', 'ANCHOR', 'POOLADAPT_AGENTIC']
        assert len(data['surfaces']['research_dashboard']) == 7
        required = {'display_name', 'strategy_id', 'selection_mechanism', 'budget_mechanism',
                    'availability', 'experimental_status', 'supported_budgets', 'supported_datasets',
                    'required_resources', 'unavailable_reason', 'research_provenance'}
        for row in data['entries'] + data['research_baselines']:
            assert required <= row.keys()
        pace, sage = data['research_baselines']
        assert pace['display_name'] == 'PACE-adapted (PACE-EF)' and not pace['live_executable']
        assert not sage['available'] and sage['experimental_status'] == 'awaiting_calibration'
        assert post(client, strategy_id='SAGE_ADAPTED').status_code == 422
        assert post(client, strategy_id='PACE_EF').status_code == 422
    rows = f6_catalog()
    assert rows and all(r['cost']['end_to_end_ms'] is None for r in rows)
    assert all(r['display_name'] == 'PACE-adapted (PACE-EF)' for r in rows if r['method'].startswith('pace_'))


def test_modal_import_closure_and_startup_syntax():
    root = Path(__file__).resolve().parents[3]
    tree = ast.parse((root / 'improvement/improvement_3/cloud/modal_app.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'source_files')
    env = {'Path': Path}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'packaging', 'exec'), env)
    paths = env['source_files'](root)
    for name in ('src/baselines/sage_slo.py', 'improvement/improvement_3/adapters/sage.py',
                 'improvement/pooladapt_router/src/strategies.py', 'improvement/pooladapt_router/src/io.py'):
        assert root / name in paths
    for path in paths:
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8-sig'))


def test_dashboard_paired_evidence_sanitized_and_protocol_families():
    from ..api.experiments import statistical_evidence, f6_catalog
    rows = statistical_evidence()
    assert rows
    assert {r['family_size'] for r in rows if r['protocol'] == 'F6' and r['family'] == 'primary'} == {12}
    assert {r['family_size'] for r in rows if r['protocol'] == 'F5' and r['family'] == 'primary'} == {4}
    assert all(not any(t in key for t in ('query_id', 'qrels', 'text', 'credential')) for row in rows for key in row)
    assert all(r['ci95_low'] <= r['ci95_high'] and 0 <= r['holm_p'] <= 1 for r in rows)
    assert len(f6_catalog()) == 40


def test_dashboard_corrupt_statistics_fail_closed(monkeypatch):
    from ..api.experiments import statistical_evidence
    original = Path.read_bytes
    def corrupt(path):
        if path.as_posix().endswith('f6/statistical_results.csv'):
            return b'corrupt'
        return original(path)
    monkeypatch.setattr(Path, 'read_bytes', corrupt)
    rows = statistical_evidence()
    assert not any(r['protocol'] == 'F6' for r in rows)
    assert any(r['protocol'] == 'F5' for r in rows)


def test_opt_in_studio_fixture_factory_has_no_neural_models():
    from .fixtures import studio_registry
    registry = studio_registry()
    assert set(registry.corpora) == {'demo'}
    resource = registry.corpora['demo']
    assert resource.record_kind == 'mock' and resource.generator is None
    assert resource.retriever.is_test_double
    assert resource.reranker.reranker._model.is_test_double
