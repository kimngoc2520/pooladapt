"""Synthetic-only launch safeguards and requested result aggregation."""
from __future__ import annotations
from datetime import datetime,timezone
import json
from pathlib import Path
import pytest
from ..cloud.redeploy import target
from ..evaluation import reservations
from ..evaluation.final_protocol import CONFIG,FinalTrial
from ..evaluation.protocol import sha
from ..evaluation.final_analysis import aggregate_final


def test_modal_json_contract_and_idle_writer():
    rows=[dict(app_id='ap-fixture',description='pooladapt-api',state='deployed',tasks='0')]
    target(rows,'ap-fixture')
    for replacement in (dict(tasks='1'),dict(app_id='ap-other'),dict(description='ai-tutor-api')):
        with pytest.raises(ValueError,match='EXPECTED_IDLE'):target([rows[0]|replacement],'ap-fixture')


def receipts(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> tuple[dict,Path]:
    monkeypatch.setattr(reservations,'LEDGER_ROOT',tmp_path/'runtime')
    common=dict(approved=True,owner='fixture-owner',approved_at=datetime.now(timezone.utc).isoformat(),
        workspace='mth1805',environment='main',app='pooladapt-api',dataset='scifact',
        protocol_sha256=sha(CONFIG),source_sha256='fixture-source',resource_sha256='fixture-resource',
        billing_enabled=True,available_credit_usd=20,cohort_manifest_sha256='c'*64)
    budget=tmp_path/'budget.json';budget.write_text(json.dumps(common|dict(
        max_cumulative_reservation_usd=1,cohort_query_count=10,planned_batch_count=1,verified_overhead_usd=.1)))
    action=common|dict(cumulative_budget_receipt=str(budget),max_estimated_usd=.25)
    path=tmp_path/'action.json';path.write_text(json.dumps(action))
    return action,path


def test_cumulative_reservations_persist_unknown_work_and_prevent_repeat(tmp_path,monkeypatch):
    action,path=receipts(tmp_path,monkeypatch)
    row=reservations.reserve(action,path,'benchmark')
    assert row['cumulative_reserved_usd']=='0.25'
    with pytest.raises(ValueError,match='ALREADY_RESERVED'):reservations.reserve(action,path,'benchmark')
    for i in range(3):
        path=tmp_path/f'action-{i}.json';path.write_text(json.dumps(action|dict(owner_note=str(i))))
        reservations.reserve(action,path,'benchmark')
    path=tmp_path/'too-much.json';path.write_text(json.dumps(action|dict(owner_note='over-limit')))
    with pytest.raises(ValueError,match='CUMULATIVE_RESERVATION_LIMIT'):reservations.reserve(action,path,'benchmark')
    assert len((tmp_path/'runtime/scifact-reservations.jsonl').read_text().splitlines())==4


def test_full_cohort_estimate_over_ten_rejected_before_any_ledger(tmp_path,monkeypatch):
    action,path=receipts(tmp_path,monkeypatch)
    budget=Path(action['cumulative_budget_receipt']);value=json.loads(budget.read_text())
    value.update(max_cumulative_reservation_usd=10,cohort_query_count=400,planned_batch_count=40)
    budget.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='CUMULATIVE_BUDGET_APPROVAL'):reservations.reserve(action,path,'benchmark')
    assert not (tmp_path/'runtime').exists()


def test_uncertain_admission_lock_requires_reconciliation(tmp_path,monkeypatch):
    action,path=receipts(tmp_path,monkeypatch)
    folder=tmp_path/'runtime';folder.mkdir();(folder/'scifact-reservation.lock').write_text('uncertain')
    with pytest.raises(FileExistsError):reservations.reserve(action,path,'benchmark')


def test_frontier_and_strict_stopping_are_descriptive():
    base=dict(dataset='synthetic',split='synthetic',query_id='authored',cache='cold',status='abstained',
        reason='AUTO_STABLE_RANKING',trace_complete=True,ranking=['doc'])
    def trial(arm: str,cap: int,spent: int) -> FinalTrial:
        usage=dict(logical_spent=spent,unique_pairs=spent,ce_attempts_dispatched=spent,successful_pairs=spent,
            uncertain_pairs=0,cache_hits=0,selection_rounds=spent//10,retrieval_iterations=1,policy_actions=4)
        return FinalTrial(**base,arm=arm,cap=cap,usage=usage)
    result=aggregate_final([trial('S0-20',20,20),trial('AUTO-50',50,30)],{'authored':{'doc':1}})
    point=next(p for p in result['quality_cost_frontier'] if p['arm']=='AUTO-50')
    assert point['dominated_by']==['S0-20'] and point['is_frontier'] is False
    stop=next(p for p in result['stopping_depth_and_budget'] if p['arm']=='AUTO-50')
    assert stop['strict_before_cap_stable_stop_rate']==1 and stop['depth_counts']=={'30':1}
    assert stop['logical_budget_utilization']['mean']==.6


def test_live_cuda_requires_actual_guarded_success():
    from ..cloud.live_validate import verify_cuda
    gpu=dict(available=True,model_devices=['cuda:0'],inference_totals={'cross_encoder':{'successful':20}},
        events=[dict(kind='cross_encoder',successful=8,device='cuda:0')])
    verify_cuda(gpu)
    with pytest.raises(ValueError,match='NOT_VERIFIED'):verify_cuda(gpu|dict(events=[]))
    with pytest.raises(ValueError,match='NOT_VERIFIED'):verify_cuda(gpu|dict(model_devices=['cpu']))


def test_live_pool_branch_uses_frozen_threshold_without_retuning():
    from ..cloud.live_validate import verify_decisions
    from ..agent.auto import load_policy
    d=dict(top20_jaccard=0,threshold=load_policy()['threshold'],mode='AUTO',required_stable_transitions=2,
        observed_stable_transitions=0,stop_reason='AUTO_LOGICAL_LIMIT')
    verify_decisions({'auto_decisions':[d]},{'auto_decisions':[d]},'AUTO')
    with pytest.raises(ValueError,match='POOL_FEATURE'):
        verify_decisions({'auto_decisions':[d|dict(required_stable_transitions=1)]},{'auto_decisions':[d]},'AUTO')
