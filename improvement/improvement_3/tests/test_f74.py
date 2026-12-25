"""F7.4 offline safety and compatibility; synthetic content, no providers or models."""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from ..cloud.preflight import LiveBudget, live_approval
from ..monitoring.storage import SQLiteTraceStore
from ..agent.evidence import LiveEvidenceEvaluator, ObservableEvidenceEvaluator
from ..agent.state import FeatureBundle, QueryContext
from ..adapters import groq
from ..api.service import RemainingTime
from .test_groq import native
from .test_api import app_for, post


def approval() -> dict:
    now = datetime.now(timezone.utc)
    return dict(approved=True, workspace='mth1805', environment='main', app='pooladapt-api',
        expected_app_id='ap-qisH1aGRACwUoReHFU2bHm', authorization_id='a'*32,
        approved_at=now.isoformat(), expires_at=(now+timedelta(minutes=45)).isoformat(),
        source_sha256='b'*64, resource_sha256='c'*64, evidence_policy='live-exact-coverage-v1',
        billing_verified=True, available_credit_usd=1.0, estimated_total_usd=0.8)


def test_live_scope_requires_fresh_target_hashes_and_verified_billing(monkeypatch):
    monkeypatch.delenv('POOLADAPT_LIVE_APPROVAL_JSON', raising=False)
    assert live_approval() is None
    monkeypatch.setenv('POOLADAPT_SOURCE_SHA256','b'*64)
    monkeypatch.setenv('POOLADAPT_RESOURCE_MANIFEST_SHA256','c'*64)
    good=approval()
    for change in ({'environment':'production'}, {'workspace':'other'}, {'source_sha256':'d'*64},
                   {'estimated_total_usd':1}, {'available_credit_usd':0.1}, {'billing_verified':False},
                   {'available_credit_usd':float('nan')}, {'expected_app_id':'other'}, {'evidence_policy':'invented'},
                   {'expires_at':'2020-01-01T00:00:00+00:00'}):
        monkeypatch.setenv('POOLADAPT_LIVE_APPROVAL_JSON',json.dumps(good|change))
        with pytest.raises(ValueError): live_approval()
    monkeypatch.setenv('POOLADAPT_LIVE_APPROVAL_JSON',json.dumps(good))
    assert live_approval()==good


def test_durable_caps_deduplication_and_restart(tmp_path):
    path=tmp_path/'runtime.sqlite3';SQLiteTraceStore(path);commits=[]
    budget=LiveBudget(path,approval(),lambda:commits.append(True))
    budget.reserve('queries',dispatch_id='d'*32)
    restarted=LiveBudget(path,budget.approval,lambda:commits.append(True))
    with pytest.raises(ValueError,match='DUPLICATE'):restarted.reserve('queries',dispatch_id='d'*32)
    restarted.reserve('queries',11)
    with pytest.raises(ValueError,match='EXHAUSTED'):budget.reserve('queries')
    for name,limit in [('ce_pairs',600),('generation',6),('initializations',4)]:
        budget.reserve(name,limit)
        with pytest.raises(ValueError,match='EXHAUSTED'):restarted.reserve(name)
    assert len(commits)==5
    with sqlite3.connect(path) as db:
        db.execute("UPDATE f74_allowance SET value=? WHERE name='started_at'",(time.time()-1801,))
    with pytest.raises(ValueError,match='EXHAUSTED'):budget.reserve('queries')


def test_reservation_commit_failure_prevents_gpu_dispatch(tmp_path):
    from .test_modal_cloud import fake_model, torch_fixture
    from ..cloud.gpu import BoundedGPU
    path=tmp_path/'runtime.sqlite3';SQLiteTraceStore(path)
    def failed():raise RuntimeError('FICTIONAL_COMMIT_FAILURE')
    budget=LiveBudget(path,approval(),failed)
    model=fake_model();gpu=BoundedGPU(model,'cross_encoder',torch_fixture())
    gpu.before_dispatch=lambda count:budget.reserve('ce_pairs',count)
    with pytest.raises(RuntimeError,match='COMMIT'):gpu.predict([('1','fictional')])
    assert not model.calls and not gpu.events


def test_experimental_gate_only_uses_bounded_scored_text_and_preserves_frozen_default():
    context=QueryContext('r','amber flowers','amber flowers');features=FeatureBundle()
    row={'id':'note','text':'Amber flowers need water.','reranker_score':-2.0}
    assert ObservableEvidenceEvaluator().assess(context,[row],features).status=='UNKNOWN'
    evaluator=LiveEvidenceEvaluator()
    assert evaluator.assess(context,[row],features).status=='SUFFICIENT'
    for change in ({'reranker_score':None},{'reranker_score':float('nan')},{'text':'nothing relevant'},
                   {'text':'x'*1200+' amber flowers'}):
        assert evaluator.assess(context,[row|change],features).status=='INSUFFICIENT'


@pytest.mark.parametrize('quoted',[True,False])
def test_live_groq_uses_existing_adapter_exact_quotes_and_new_durable_reservation(tmp_path,monkeypatch,quoted):
    monkeypatch.setenv(groq.KEY_ENV,'FICTIONAL_OFFLINE_SENTINEL')
    reservations=[];requests=[]
    def handler(request):
        body=json.loads(request.content);requests.append(body);raw=native(body)
        if quoted:
            content=json.loads(raw['choices'][0]['message']['content'])
            content['citation_spans']=[dict(document_id='note',quote='Amber flowers')]
            raw['choices'][0]['message']['content']=json.dumps(content)
        return httpx.Response(200,json=raw)
    cfg=groq.GroqConfig(enabled=True,limits_acknowledged=True,authorization_id='f7_4_live',
        require_quotes=True,ledger_path=tmp_path/'must-not-exist.json')
    generator=groq.create_groq_generator(config=cfg,http_transport=httpx.MockTransport(handler),reserve=reservations.append)
    result=generator.generate(QueryContext('r','amber flowers','amber flowers'),
        [{'id':'note','text':'Amber flowers need water and sunlight.'}],RemainingTime(time.monotonic()+60))
    assert len(requests)==len(reservations)==1 and not cfg.ledger_path.exists()
    assert requests[0]['reasoning_effort']=='low' and requests[0]['max_completion_tokens']==1024
    if quoted:
        assert result.status=='answered'
        assert result.citation_spans==({'document_id':'note','quote':'Amber flowers','start':0,'end':13},)
    else:
        assert result.status=='error' and result.answer is None and not result.citation_spans


def test_live_transport_without_reservation_is_rejected():
    cfg=groq.GroqConfig(enabled=True,limits_acknowledged=True,authorization_id='f7_4_live',require_quotes=True)
    with pytest.raises(ValueError,match='DURABLE_ALLOWANCE'):groq.create_groq_generator(config=cfg)


def test_previews_transient_timings_persist_numeric_only(tmp_path):
    with TestClient(app_for(tmp_path)) as client:
        result=post(client).json();identity=result['request_id']
        assert result['candidate_previews'] and 'text' in result['candidate_previews'][0]
        trace=client.get('/trace/'+identity).json()
        assert 'policy' in trace['service']['latency_ms']
        assert 'candidate_previews' not in trace
        assert trace['generation_accounting']['citation_status']=='not_requested'
    assert b'private-document-body-fixture' not in (tmp_path/'traces.sqlite3').read_bytes()


def test_cloud_query_body_cache_deduplication_and_durable_admission(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace
    from ..cloud import runtime
    from .test_research_resources import fixture
    from .test_api import resources
    spec,_,_=fixture(tmp_path/'source')
    monkeypatch.setattr(runtime,'cloud_specs',lambda path:{'scifact':spec})
    monkeypatch.setitem(sys.modules,'fcntl',SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *a:None))
    app=runtime.create_cloud_app(tmp_path/'source',tmp_path/'runtime',lambda:None)
    with TestClient(app) as client:
        body=dict(query='Synthetic amber flowers',corpus_id='scifact',strategy_id='S0',fixed_k=10,client_request_id='e'*32)
        assert client.post('/query',json=body).status_code==403
        owner=app.state.cloud_owner
        owner.live_budget=LiveBudget(tmp_path/'runtime/traces.sqlite3',approval(),lambda:None)
        owner.registry.corpora['scifact']=resources()
        result=client.post('/query',json=body)
        assert result.status_code==200,result.text
        assert result.json()['usage']['ce_attempts_dispatched']==10
        assert client.post('/query',json=body).status_code==409
        assert client.post('/cloud/validate/scifact').status_code==403
        with sqlite3.connect(tmp_path/'runtime/traces.sqlite3') as db:
            assert db.execute("SELECT value FROM f74_allowance WHERE name='queries'").fetchone()==(1.0,)


def test_manual_daily_safeguards_are_independent_from_automated_limits(tmp_path,monkeypatch):
    from ..cloud.preflight import UserBudget,user_limits
    path=tmp_path/'owned.sqlite3';SQLiteTraceStore(path)
    config=user_limits();manual=UserBudget(path,lambda:None,config)
    manual.reserve('queries',13)  # Normal use is not stopped at the automated 12-query cap.
    automated=LiveBudget(path,approval(),lambda:None)
    automated.reserve('queries',12)
    with pytest.raises(ValueError):automated.reserve('queries')
    manual.reserve_estimate(seconds=1260)
    restarted=UserBudget(path,lambda:None,config)
    with pytest.raises(ValueError):restarted.reserve_estimate(seconds=100000)
    monkeypatch.setenv('POOLADAPT_USER_LIMITS_JSON',json.dumps(config|{'estimated_usd':-1}))
    with pytest.raises(ValueError):user_limits()


def test_expired_validation_scope_does_not_expire_owner_playground(monkeypatch,tmp_path):
    from datetime import timedelta
    now=datetime.now(timezone.utc)
    old=approval()|{'approved_at':(now-timedelta(hours=2)).isoformat(),
        'expires_at':(now-timedelta(hours=1,minutes=5)).isoformat()}
    monkeypatch.setenv('POOLADAPT_SOURCE_SHA256','b'*64)
    monkeypatch.setenv('POOLADAPT_RESOURCE_MANIFEST_SHA256','c'*64)
    monkeypatch.setenv('POOLADAPT_LIVE_APPROVAL_JSON',json.dumps(old))
    with pytest.raises(ValueError):live_approval()
    monkeypatch.setenv('POOLADAPT_NORMAL_OPERATION','1')
    assert live_approval()==old
    path=tmp_path/'owned.sqlite3';SQLiteTraceStore(path)
    with pytest.raises(ValueError,match='EXPIRED'):LiveBudget(path,old,lambda:None).reserve('queries')


def test_normal_and_validation_http_admission_use_separate_durable_counters(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace
    from ..cloud import runtime,preflight
    from .test_research_resources import fixture
    from .test_api import resources
    spec,_,_=fixture(tmp_path/'source')
    monkeypatch.setattr(runtime,'cloud_specs',lambda path:{'scifact':spec})
    monkeypatch.setattr(preflight,'live_approval',approval)
    monkeypatch.setenv('POOLADAPT_NORMAL_OPERATION','1')
    monkeypatch.setitem(sys.modules,'fcntl',SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *a:None))
    app=runtime.create_cloud_app(tmp_path/'source',tmp_path/'runtime',lambda:None)
    with TestClient(app) as client:
        owner=app.state.cloud_owner;owner.registry.corpora['scifact']=resources()
        body=dict(query='Synthetic amber flowers',corpus_id='scifact',strategy_id='S0',fixed_k=10,client_request_id='e'*32)
        assert client.post('/query',json=body).status_code==200
        assert client.post('/query',json=body|{'client_request_id':'f'*32},headers={'x-pooladapt-validation':'1'}).status_code==200
        with sqlite3.connect(tmp_path/'runtime/traces.sqlite3') as db:
            queries=db.execute("SELECT approval,value FROM f74_allowance WHERE name='queries'").fetchall()
        assert sorted(v for _,v in queries)==[1.0,1.0]
        assert any(key.startswith('user-') for key,_ in queries)
