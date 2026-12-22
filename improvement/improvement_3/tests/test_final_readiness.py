"""Closure fixtures: no research cohorts, network, real models or billing calls."""
from __future__ import annotations
import json
from datetime import datetime,timezone
import pytest
from ..evaluation.final_protocol import configuration, arms, FinalTrial, workload
from ..evaluation.final_analysis import aggregate_final
from ..evaluation.runner import run_batch
from ..evaluation.worker import EngineWorker
from ..evaluation.final_launch import prepare
from ..cloud.redeploy import prepare as prepare_deploy
from ..cloud.live_validate import prepare as prepare_live
from .test_api import resources


def test_frozen_policy_and_counts():
    c=configuration()
    assert c['policy_development']=='CLOSED_NO_FURTHER_TUNING'
    assert len(arms(c))==15 and not any(a['replay'] for a in arms(c))
    assert c['auto_analysis_role'].startswith('EXPLORATORY')
    counts=workload(11,0,overhead_usd=.2)
    assert counts['measured_trials']==330 and counts['warm_seeds']==165
    assert counts['maximum_successful_schedule_ce_attempts']==18060
    assert counts['total_planning_reservation_usd']==pytest.approx(.85)
    assert counts['actual_billed_usd'] is None
    with pytest.raises(ValueError):workload(-1,0,overhead_usd=0)


def test_final_worker_prefix_and_warm_accounting():
    worker=EngineWorker(resources(),configuration())
    arm=next(a for a in arms(configuration()) if a['id']=='S0-30')
    result=worker.execute('alpha authored fixture',arm,'warm')
    assert result['usage']['logical_spent']==30
    assert result['usage']['ce_attempts_dispatched']==0
    assert result['seed_usage']['ce_attempts_dispatched']==30
    assert result['generation_calls']==0


def test_final_schedule_resume_and_aggregation(tmp_path):
    worker=EngineWorker(resources(),configuration())
    args=dict(dataset='synthetic',split='synthetic',identity={'source':'authored_fixture'},final_protocol=True)
    cases=[dict(query_id='authored',query='alpha authored fixture')]
    rows=run_batch(cases,worker,tmp_path,**args)
    assert len(rows)==30 and all(isinstance(r,FinalTrial) for r in rows)
    assert sum(bool(r.seed_usage) for r in rows)==15
    assert all(r.usage['logical_spent']<=r.cap and r.usage['ce_attempts_dispatched']<=r.cap for r in rows)
    before=(tmp_path/'trials.jsonl').read_bytes()
    assert len(run_batch(cases,worker,tmp_path,**args))==30
    assert (tmp_path/'trials.jsonl').read_bytes()==before
    result=aggregate_final(rows,{'authored':{'synthetic-doc-000':1.}})
    assert result['technical_feasibility']==dict(generation_calls=0,incomplete_traces=0,budget_violations=0)
    assert len(result['exploratory_auto_contrasts'])==12
    assert all(r['exploratory'] for r in result['exploratory_auto_contrasts'])
    assert len(result['matched_realized_prefix_checks'])==18
    assert all(r['same_top10'] and r['new_model_calls']==0 for r in result['matched_realized_prefix_checks'])
    from ..evaluation.final_protocol import CONFIG
    from ..evaluation.protocol import sha
    from ..evaluation.final_merge import merge
    output=tmp_path/'batch-result.json'
    manifest=dict(protocol_sha256=sha(CONFIG),source_sha256='s',resource_sha256='r',dataset='synthetic',split='synthetic')
    # Merge authorization uses a research-shaped receipt over authored fixture rows.
    real_rows=[r.model_copy(update={'dataset':'scifact','split':'development'}) for r in rows]
    metrics=aggregate_final(real_rows,{'authored':{'synthetic-doc-000':1.}})
    manifest.update(dataset='scifact',split='development')
    output.write_text(json.dumps(dict(execution=dict(manifest=manifest,trials=[r.model_dump() for r in real_rows]),aggregate=metrics)))
    receipt=tmp_path/'merge.json';receipt.write_text(json.dumps(dict(approved=True,owner='fixture-owner',
        **manifest,expected_query_ids=['authored'],outputs={str(output):sha(output)})))
    assert merge(receipt)['status']=='COMPLETE'
    output.write_text('{}')
    with pytest.raises(ValueError,match='HASH_CHANGED'):merge(receipt)


def test_unknown_dispatch_is_not_retried(tmp_path):
    class Interrupted:
        def execute(self,*args,**kwargs):raise KeyboardInterrupt()
    args=dict(dataset='synthetic',split='synthetic',identity={},final_protocol=True)
    cases=[dict(query_id='authored',query='authored fixture')]
    with pytest.raises(KeyboardInterrupt):run_batch(cases,Interrupted(),tmp_path,**args)
    with pytest.raises(ValueError,match='UNCERTAIN_TRIAL'):
        run_batch(cases,Interrupted(),tmp_path,**args)


@pytest.mark.parametrize('gate',[prepare,prepare_deploy,prepare_live])
def test_release_denied_before_any_input_access(tmp_path,gate):
    receipt=tmp_path/'unapproved.json';receipt.write_text('{}')
    with pytest.raises(ValueError,match='APPROVAL_REQUIRED'):gate(receipt)


def test_v1_cannot_parse_final_arm():
    from ..evaluation.schema import Trial
    fields=dict(query_id='fixture',dataset='synthetic',split='synthetic',arm='AUTO-50',
        cache='cold',cap=50,status='abstained',reason='fixture')
    assert FinalTrial(**fields).schema_version=='ag5.5-trial-v1'
    with pytest.raises(ValueError):Trial(**fields)


def test_exact_final_receipt_and_separate_fiqa_gate(tmp_path,monkeypatch):
    from ..evaluation import final_launch
    from ..evaluation.final_protocol import CONFIG
    from ..evaluation.protocol import sha,estimate
    from ..cloud.modal_app import MANIFEST_SHA256
    monkeypatch.setattr(final_launch,'source_identity',lambda:'fixture-source')
    cohort=tmp_path/'authored.json';cohort.write_text(json.dumps(dict(
        cases=[dict(query_id='authored',query='independently authored fixture')],qrels={'authored':{'doc':1}})))
    receipt=tmp_path/'receipt.json'
    value=dict(approved=True,owner='fixture-owner',approved_at=datetime.now(timezone.utc).isoformat(),
        workspace='mth1805',environment='main',app='pooladapt-api',protocol_sha256=sha(CONFIG),
        source_sha256='fixture-source',resource_sha256=MANIFEST_SHA256,dataset='scifact',split='development',
        scientific_protocol_approved=True,auto_exploratory_only=True,external_generation=False,
        billing_enabled=True,max_queries=1,max_seconds=1200,max_estimated_usd=.25,
        verified_rate_usd_per_second=estimate(1),available_credit_usd=1,
        input_path=str(cohort.resolve()),input_sha256=sha(cohort),query_ids=['authored'],cohort_manifest_sha256='c'*64)
    receipt.write_text(json.dumps(value))
    assert final_launch.prepare(receipt)[1]['cases'][0]['query_id']=='authored'
    cohort.unlink();value['dataset']='fiqa';receipt.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='APPROVAL_REQUIRED'):final_launch.prepare(receipt)
