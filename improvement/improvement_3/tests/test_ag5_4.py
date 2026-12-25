"""AG5.4 synthetic-only lifecycle, evaluation, governance and recovery checks."""
from __future__ import annotations
import json
from types import SimpleNamespace
import pytest

from ..evaluation.protocol import CONFIG, authorize, proposal, sha, estimate
from ..evaluation.worker import EngineWorker
from ..evaluation.runner import run_batch
from ..evaluation.aggregate import aggregate, paired, holm, quality, distribution
from ..evaluation.schema import Trial
from ..cloud.runtime import CloudOwner
from ..api.dependencies import ResourceRegistry
from ..agent.evidence import ObservableEvidenceEvaluator
from .test_api import resources


def test_engine_worker_ranking_budget_and_warm_isolation():
    resource=resources()
    worker=EngineWorker(resource,proposal())
    arm={'id':'S3-50','strategy':'S3','cap':50,'replay':False}
    cold=worker.execute('alpha synthetic',arm,'cold')
    warm=worker.execute('alpha synthetic',arm,'warm')
    assert cold['status']=='abstained'  # Frozen UNKNOWN assessor, no oracle.
    assert cold['usage']['logical_spent']==50
    assert cold['usage']['ce_attempts_dispatched']==50
    assert warm['usage']['logical_spent']==50 and warm['usage']['ce_attempts_dispatched']==0
    assert warm['usage']['cache_hits']==50
    assert warm['seed_usage']['ce_attempts_dispatched']==50
    assert len(cold['ranking'])==100 and cold['ranking']==warm['ranking']
    assert not resource.reranker._owned  # Owner/demo cache is not benchmark input.
    assert cold['generation_calls']==0 and cold['trace_complete']
    assert cold['trace_budget']['logical_spent']==cold['usage']['logical_spent']
    assert cold['trace_budget']['ce_attempts_dispatched']==cold['usage']['ce_attempts_dispatched']
    with pytest.raises(ValueError,match='FROZEN_POLICY'):
        EngineWorker(resource,proposal()|{'fixed_k':20})


def test_batch_fixture_and_resume(tmp_path):
    cases=[{'query_id':'demo','query':'alpha synthetic'}]
    worker=EngineWorker(resources(),proposal())
    rows=run_batch(cases,worker,tmp_path,dataset='synthetic',split='synthetic',identity={'source':'fixture'})
    assert len(rows)==20 and all(r.matched is True for r in rows if 'replay' in r.arm)
    size=(tmp_path/'trials.jsonl').stat().st_size
    again=run_batch(cases,worker,tmp_path,dataset='synthetic',split='synthetic',identity={'source':'fixture'})
    assert len(again)==20 and (tmp_path/'trials.jsonl').stat().st_size==size
    assert 'alpha synthetic' not in (tmp_path/'trials.jsonl').read_text()
    with pytest.raises(ValueError,match='IDENTITY'):
        run_batch(cases,worker,tmp_path,dataset='synthetic',split='synthetic',identity={'source':'changed'})
    qrels={'demo':{'synthetic-doc-000':1.}}
    result=aggregate(rows,qrels)
    assert len(result['groups'])==20
    assert all(c['n']==0 for c in result['primary_cold_contrasts'])


def test_unknown_dispatch_cannot_be_retried(tmp_path):
    class Interrupt:
        def execute(self,*args,**kwargs):raise KeyboardInterrupt()
    cases=[{'query_id':'demo','query':'alpha synthetic'}]
    with pytest.raises(KeyboardInterrupt):run_batch(cases,Interrupt(),tmp_path,dataset='synthetic',split='synthetic',identity={})
    with pytest.raises(ValueError,match='UNCERTAIN_TRIAL'):
        run_batch(cases,Interrupt(),tmp_path,dataset='synthetic',split='synthetic',identity={})


def test_missing_qrels_zero_rankings_quantiles_and_multiple_comparisons():
    assert quality([],{'relevant':1})=={'ndcg10':0,'recall10':0,'mrr10':0}
    assert quality(['relevant'],{'relevant':1})['ndcg10']==1
    with pytest.raises(ValueError):quality(['x'],{})
    assert distribution([1,3,None])=={'n':2,'missing':1,'mean':2.,'p50':2.,'p95':2.9}
    assert holm([.01,.04,.03])==[.03,.06,.06]
    assert holm([.01,None])==[.02,None]
    p=paired([.5,.5,.5],draws=100,seed=1)
    assert p['ci95']==[.5,.5] and p==paired([.5,.5,.5],draws=100,seed=1)
    with pytest.raises(ValueError,match='DUPLICATE'):
        Trial(query_id='x',dataset='synthetic',split='synthetic',arm='S0-20',cache='cold',cap=20,status='abstained',reason='fixture',ranking=['x','x'])


def test_release_denied_before_input_open(tmp_path):
    receipt=tmp_path/'receipt.json';receipt.write_text('{}')
    with pytest.raises(ValueError,match='OWNER_RELEASE_REQUIRED'):
        authorize(receipt,tmp_path/'nonexistent-frozen-input',split='TEST',dataset='scifact',source_sha256='s',resource_sha256='r')
    assert estimate(1260)<.25 and proposal()['external_generation'] is False


def test_release_exact_fixture_identity_and_test_gate(tmp_path):
    source=tmp_path/'authored_fixture.json';source.write_text('synthetic fixture only')
    receipt=tmp_path/'release.json'
    value={'approved':True,'owner':'fictional-fixture-owner','approved_at':'2026-12-14T00:00:00+00:00',
        'protocol_sha256':sha(CONFIG),'source_sha256':'s','resource_sha256':'r',
        'input_path':str(source.resolve()),'input_sha256':sha(source),'dataset':'scifact','split':'TEST',
        'external_generation':False,'max_queries':1,'max_seconds':600,'max_estimated_usd':.25}
    receipt.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='OWNER_RELEASE'):
        authorize(receipt,source,split='TEST',dataset='scifact',source_sha256='s',resource_sha256='r')
    value['frozen_test_release']=True;receipt.write_text(json.dumps(value))
    assert authorize(receipt,source,split='TEST',dataset='scifact',source_sha256='s',resource_sha256='r')==value
    source.write_text('changed synthetic fixture')
    with pytest.raises(ValueError,match='COHORT_HASH'):
        authorize(receipt,source,split='TEST',dataset='scifact',source_sha256='s',resource_sha256='r')


def test_six_primary_contrasts_and_failure_denominators():
    rows=[];qrels={'demo':{'good':1.}}
    usage={'logical_spent':10,'ce_attempts_dispatched':10,'cache_hits':0,'retrieval_iterations':1,
        'selection_rounds':1,'policy_actions':4,'unique_pairs':10,'successful_pairs':10,'uncertain_pairs':0}
    for dataset in ('scifact','fiqa'):
        for cap in (20,50,100):
            for strategy in ('S0','S3'):
                rows.append(Trial(query_id='demo',dataset=dataset,split='synthetic',arm=f'{strategy}-{cap}',
                    cache='cold',cap=cap,status='failed' if strategy=='S0' else 'abstained',reason='synthetic',
                    ranking=[] if strategy=='S0' else ['good'],usage=usage,trace_complete=True))
    result=aggregate(rows,qrels)
    assert all(c['n']==1 and c['difference']==1 and c['p_holm'] is not None for c in result['primary_cold_contrasts'])
    assert all(g['rates']['error']==1 for g in result['groups'] if g['arm'].startswith('S0'))
    assert all(g['budget_violations']=={'n':1,'missing':0,'count':0} for g in result['groups'])


def test_warm_seed_failure_preserves_known_attempts():
    from .fixtures import adapter,SyntheticCE
    worker=EngineWorker(resources(reranker=adapter(SyntheticCE(fail=True))),proposal())
    result=worker.execute('alpha synthetic',{'strategy':'S0','cap':20,'replay':False},'warm')
    assert result['reason']=='WARM_SEED_FAILED' and result['usage'] is None
    assert result['seed_usage']['ce_attempts_dispatched']==10
    assert result['seed_usage']['uncertain_pairs']==10


def test_prebuild_billing_gate_precedes_input_access(tmp_path,monkeypatch):
    from datetime import datetime,timezone
    import sys
    from ..evaluation import launch
    monkeypatch.setitem(sys.modules,'improvement.improvement_3.cloud.modal_app',SimpleNamespace(MANIFEST_SHA256='r'))
    monkeypatch.setattr(launch,'source_identity',lambda:'s')
    path=tmp_path/'receipt.json'
    base={'input_path':str(tmp_path/'nonexistent-query-file'),'approved_at':datetime.now(timezone.utc).isoformat(),
        'workspace':'mth1805','environment':'main','app':'pooladapt-api','billing_enabled':True,
        'available_credit_usd':1,'max_estimated_usd':.25,'max_seconds':1200,'verified_rate_usd_per_second':.001}
    for change in ({},{'verified_rate_usd_per_second':float('nan')},{'environment':'production'},
                   {'approved_at':'2020-01-01T00:00:00+00:00'}):
        path.write_text(json.dumps(base|change))
        with pytest.raises(ValueError,match='BILLING_AND_COMPUTE'):
            launch.prepare(path)


def test_partial_batch_is_incomplete_without_paired_inference():
    row=Trial(query_id='demo',dataset='scifact',split='synthetic',arm='S0-20',cache='cold',cap=20,
        status='abstained',reason='synthetic',ranking=[])
    result=aggregate([row],{'demo':{'good':1.}})
    contrast=result['primary_cold_contrasts'][0]
    assert contrast['incomplete_paired_cohort'] and contrast['p'] is None


def test_approved_batch_merge_checks_hashes_and_skips_exact_resume_duplicates(tmp_path):
    from ..evaluation.merge import combine
    row=Trial(query_id='demo',dataset='scifact',split='development',arm='S0-20',cache='cold',cap=20,
        status='abstained',reason='fixture')
    result={'execution':{'manifest':{'protocol_sha256':sha(CONFIG),'source_sha256':'s','resource_sha256':'r',
        'dataset':'scifact','split':'development'},'trials':[row.model_dump()]},
        'aggregate':aggregate([row],{'demo':{'good':1.}})}
    path=tmp_path/'synthetic-batch.json';path.write_text(json.dumps(result))
    approval={'approved':True,'owner':'fixture-owner','protocol_sha256':sha(CONFIG),
        'source_sha256':'s','resource_sha256':'r','dataset':'scifact','split':'development',
        'expected_query_ids':['demo'],'files':[{'path':str(path),'sha256':sha(path)}]*2}
    merged=combine(approval)
    assert merged['status']=='INCOMPLETE' and merged['completed_trials']==1 and merged['assigned_trials']==20
    path.write_text('{}')
    with pytest.raises(ValueError,match='RESULT_HASH'):combine(approval)


def fake_owner(tmp_path, *, fail=False):
    owner=CloudOwner.__new__(CloudOwner)
    owner.specs={'scifact':None,'fiqa':None};owner.registry=ResourceRegistry()
    owner.measurements={};owner.active=None;owner.live_budget=None;owner.live_approval=None
    for dataset in owner.specs:
        owner.registry.registrations[dataset]=SimpleNamespace(state='registered',reason=None,resource=None,
            readiness=lambda:{'state':'registered'})
    owner.persist=lambda *args:None
    owner.evidence=lambda:{}
    def initialize(dataset,**kwargs):
        if owner.active:
            old=owner.registry.registrations[owner.active];old.state='registered';old.resource=None;old.reason='EVICTED_SEQUENTIAL_OWNER'
            owner.registry.corpora.pop(owner.active,None)
        factory=owner.registry.registrations[dataset]
        factory.resource=resources();factory.state='initialized';owner.active=dataset
        if fail:factory.resource.retriever.fail=True
        owner.measurements[dataset]={}
    owner.initialize=initialize
    return owner


def test_lifecycle_cold_switch_idempotence_and_failure(tmp_path):
    owner=fake_owner(tmp_path)
    owner.ready('fiqa')  # No need to rerun the historical SciFact qualification.
    assert set(owner.registry.corpora)=={'fiqa'}
    owner.ready('scifact')
    assert set(owner.registry.corpora)=={'scifact'}
    before=len(owner.registry.corpora['scifact'].retriever.calls)
    owner.ready('scifact')
    assert len(owner.registry.corpora['scifact'].retriever.calls)==before
    owner.ready('fiqa')
    assert set(owner.registry.corpora)=={'fiqa'}  # Fresh admission after eviction.
    failed=fake_owner(tmp_path,fail=True)
    with pytest.raises(RuntimeError):failed.ready('scifact')
    assert not failed.registry.corpora and failed.registry.registrations['scifact'].state=='unavailable'
    with pytest.raises(ValueError,match='ALREADY_ATTEMPTED'):failed.ready('scifact')
    with pytest.raises(ValueError,match='UNKNOWN'):failed.ready('other')
