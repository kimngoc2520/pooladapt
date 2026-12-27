"""Gemini REST contract with mock HTTP only; no provider answers or credentials."""
from __future__ import annotations

import json
import time
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from ..adapters.gemini import BASE, KEY_ENV, MODEL, GeminiConfig, SmokeLedger, create_gemini_generator
from ..agent.state import QueryContext
from ..api.dependencies import ServiceLimits
from ..api.service import RemainingTime
from .fixtures import SyntheticEvidence
from .test_api import app_for, resources


def native_response(body: dict) -> dict:
    """Generate a mock Gemini response, never a real provider measurement."""
    content=json.loads(body['contents'][0]['parts'][0]['text'])
    answer={'answer':'SYNTHETIC MOCK: amber flowers need water.',
        'citation_document_ids':[content['evidence'][0]['id']],
        'request_id':content['request_id'],'context_id':content['context_id']}
    return {'modelVersion':MODEL,'usageMetadata':{'promptTokenCount':100,'candidatesTokenCount':30,
        'thoughtsTokenCount':20,'totalTokenCount':150,'cachedContentTokenCount':0},
        'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps(answer)}]}}]}


def configured(tmp_path, monkeypatch, transform=None, status=200, error=None, preflight=100):
    monkeypatch.setenv(KEY_ENV,'OFFLINE_AUTH_SENTINEL_NOT_A_REAL_CREDENTIAL')
    seen=[]
    def handler(request):
        body=json.loads(request.content);seen.append((request.url.path,body))
        assert request.headers['x-goog-api-key']=='OFFLINE_AUTH_SENTINEL_NOT_A_REAL_CREDENTIAL'
        if error:
            raise error('OFFLINE_EXCEPTION_SENTINEL')
        if request.url.path.endswith(':countTokens'):
            assert body['generateContentRequest']['model']=='models/'+MODEL
            return httpx.Response(200,json={'totalTokens':preflight})
        if status!=200:
            return httpx.Response(status,text='OFFLINE_EXCEPTION_SENTINEL')
        raw=native_response(body)
        if transform:
            raw=transform(raw)
        return httpx.Response(200,json=raw)
    config=GeminiConfig(enabled=True,limits_acknowledged=True,ledger_path=tmp_path/'ledger.json')
    gen=create_gemini_generator(config=config,http_transport=httpx.MockTransport(handler))
    gen.is_test_double=True
    return gen,seen,config


def execute(gen):
    return gen.generate(QueryContext('fictional-r','What do amber flowers need?','same'),
        [{'id':'fictional-note','text':'Amber flowers need water.'}],RemainingTime(time.monotonic()+90))


def test_native_grounding_usage_thinking_and_exact_request_count(tmp_path,monkeypatch):
    gen,seen,config=configured(tmp_path,monkeypatch)
    result=execute(gen);account=result.accounting
    assert result.status=='answered' and len(seen)==2
    assert result.output_tokens==50 and account['answer_output_tokens']==30 and account['thinking_tokens']==20
    assert account['total_tokens']==150 and account['model_version']==MODEL
    assert account['monetary_cost']=='0.0002625'
    assert account['output_tokens_basis']=='answer_plus_thinking'
    assert account['counting_attempts']==1 and account['invocation_attempts']==1
    counted=seen[0][1]['generateContentRequest']; generated=seen[1][1]
    assert {k:v for k,v in counted.items() if k!='model'}==generated
    assert generated['tools']==[] and generated['generationConfig']['maxOutputTokens']==1024
    assert generated['generationConfig']['thinkingConfig']=={'thinkingLevel':'LOW','includeThoughts':False}
    assert 'googleSearch' not in json.dumps(generated) and BASE.endswith(MODEL)
    assert json.loads(config.ledger_path.read_text())['reserved_generation_usd']=='0.00609'


@pytest.mark.parametrize('kind,code', [('json','INVALID_GENERATION'),('citation','UNSUPPORTED_CITATION'),
    ('span','INVALID_CITATION_SPAN'),('blocked','PROVIDER_SAFETY_BLOCKED'),('truncated','TOKEN_LIMIT'),
    ('model','MODEL_IDENTITY_MISMATCH'),('missing_usage','GEMINI_USAGE_UNAVAILABLE'),
    ('inconsistent_usage','GEMINI_USAGE_UNAVAILABLE'),('tool','UNEXPECTED_PROVIDER_TOOL')])
def test_rejected_native_outputs_preserve_safe_accounting(tmp_path,monkeypatch,kind,code):
    def change(raw):
        if kind=='json':raw['candidates'][0]['content']['parts'][0]['text']='invalid JSON'
        elif kind in ('citation','span'):
            content=json.loads(raw['candidates'][0]['content']['parts'][0]['text'])
            if kind=='citation':content['citation_document_ids']=['foreign']
            else:content['citation_spans']=[{'document_id':'fictional-note','start':0,'end':999,'quote':'fabricated'}]
            raw['candidates'][0]['content']['parts'][0]['text']=json.dumps(content)
        elif kind=='blocked':raw['promptFeedback']={'blockReason':'SAFETY'};raw['candidates']=[]
        elif kind=='truncated':raw['candidates'][0]['finishReason']='MAX_TOKENS'
        elif kind=='model':raw['modelVersion']='some-other-model'
        elif kind=='missing_usage':raw.pop('usageMetadata')
        elif kind=='inconsistent_usage':raw['usageMetadata']['totalTokenCount']=149
        elif kind=='tool':raw['usageMetadata']['toolUsePromptTokenCount']=5
        return raw
    gen,seen,_=configured(tmp_path,monkeypatch,transform=change)
    result=execute(gen)
    assert result.error_code==code and result.answer is None and len(seen)==2
    if kind!='missing_usage':assert result.input_tokens==100
    else:assert result.accounting['monetary_cost'] is None
    if kind=='inconsistent_usage':assert result.accounting['monetary_cost'] is None


@pytest.mark.parametrize('status,code',[(401,'PROVIDER_AUTHENTICATION_FAILED'),(403,'PROVIDER_AUTHENTICATION_FAILED'),
                                    (429,'PROVIDER_RATE_LIMITED'),(503,'PROVIDER_FAILED')])
def test_http_failures_no_retry_and_no_error_body(tmp_path,monkeypatch,status,code):
    gen,seen,config=configured(tmp_path,monkeypatch,status=status)
    result=execute(gen)
    assert result.error_code==code and result.accounting['invocation_attempts']==1
    assert result.accounting['successful_provider_responses']==0 and len(seen)==2
    assert result.accounting['monetary_cost'] is None
    assert 'OFFLINE_EXCEPTION_SENTINEL' not in str(result)
    execute(gen);assert len(seen)==2  # The persistent ledger halts further requests.


def test_preflight_timeout_no_generation_dispatch(tmp_path,monkeypatch):
    gen,seen,_=configured(tmp_path,monkeypatch,error=httpx.ReadTimeout)
    result=execute(gen)
    assert result.error_code=='DEADLINE_EXCEEDED' and not result.dispatched
    assert len(seen)==1 and result.accounting['counting_attempts']==1


@pytest.mark.parametrize('count',[3001,None,True,-1])
def test_input_count_fail_closed(tmp_path,monkeypatch,count):
    gen,seen,_=configured(tmp_path,monkeypatch,preflight=count)
    result=execute(gen)
    assert result.error_code=='GENERATION_INPUT_LIMIT' and not result.dispatched and len(seen)==1


def test_missing_thinking_derived_without_double_count(tmp_path,monkeypatch):
    def change(raw):
        del raw['usageMetadata']['thoughtsTokenCount'];return raw
    gen,_,_=configured(tmp_path,monkeypatch,transform=change)
    result=execute(gen)
    assert result.status=='answered' and result.output_tokens==50
    assert result.accounting['thinking_tokens'] is None
    assert result.accounting['output_tokens_basis']=='total_minus_prompt'


def test_persistent_maximum_one_generation_attempt(tmp_path,monkeypatch):
    gen,seen,config=configured(tmp_path,monkeypatch)
    assert execute(gen).status=='answered'
    assert execute(gen).status=='error' and len(seen)==2
    ledger=json.loads(config.ledger_path.read_text())
    assert ledger['generation_attempts']==ledger['counting_attempts']==1
    assert ledger['reserved_generation_usd']=='0.00609' and ledger['counting_cost'] is None


def test_disabled_and_missing_credential_do_not_touch_http(tmp_path,monkeypatch):
    config=GeminiConfig(ledger_path=tmp_path/'unused.json')
    def forbidden(request):raise AssertionError('No provider allowed')
    gen=create_gemini_generator(config=config,http_transport=httpx.MockTransport(forbidden))
    assert not execute(gen).dispatched and not config.ledger_path.exists()
    monkeypatch.delenv(KEY_ENV,raising=False)
    gen=create_gemini_generator(config=replace(config,enabled=True,limits_acknowledged=True),http_transport=httpx.MockTransport(forbidden))
    assert not gen.available() and not execute(gen).dispatched
    monkeypatch.setenv(KEY_ENV,'OFFLINE_AUTH_SENTINEL_NOT_A_REAL_CREDENTIAL')
    assert gen.available()
    gen.authorized=False
    assert not gen.available() and not execute(gen).dispatched


@pytest.mark.parametrize('mode,insufficient',[('answer',False),('evidence_only',False),('answer',True)])
def test_fastapi_compatibility_and_ce_unchanged(tmp_path,monkeypatch,mode,insufficient):
    gen,seen,_=configured(tmp_path,monkeypatch)
    resource=resources(generator=gen,evaluator=SyntheticEvidence(not insufficient))
    with TestClient(app_for(tmp_path,resource,ServiceLimits(external_generation_authorized=True))) as client:
        response=client.post('/query',json={'query':'Fictional garden question','generation_mode':mode})
        data=response.json()
        expected='abstained' if insufficient else 'answered' if mode=='answer' else 'evidence_only'
        assert data['status']==expected
        assert len(seen)==(2 if expected=='answered' else 0)
        assert data['usage']['logical_spent']==data['usage']['ce_attempts_dispatched']
        trace=json.dumps(client.get('/trace/'+data['request_id']).json())
        assert 'OFFLINE_AUTH_SENTINEL' not in trace and 'Fictional garden question' not in trace
        assert 'OFFLINE_EXCEPTION_SENTINEL' not in trace


def test_corrupt_ledger_is_not_reset(tmp_path):
    path=tmp_path/'ledger.json';path.write_text('{"unrelated":true}')
    with pytest.raises(ValueError):SmokeLedger(path).reserve('generation','.00609')
    assert json.loads(path.read_text())=={'unrelated':True}


def test_prepared_smoke_entire_api_flow_with_mock_http_only(tmp_path,monkeypatch):
    from . import gemini_smoke as smoke
    monkeypatch.setattr(smoke,'OUT',tmp_path)
    monkeypatch.setenv(KEY_ENV,'OFFLINE_AUTH_SENTINEL_NOT_A_REAL_CREDENTIAL')
    monkeypatch.setenv('POOLADAPT_GEMINI_ENABLED','1')
    monkeypatch.setenv('POOLADAPT_GEMINI_LIMITS_ACKNOWLEDGED','1')
    seen=[]
    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200,json={'totalTokens':100} if request.url.path.endswith(':countTokens')
                              else native_response(json.loads(request.content)))
    def factory(**kwargs):
        return create_gemini_generator(config=replace(kwargs['config'],ledger_path=tmp_path/'smoke_ledger.json'),
                                      http_transport=httpx.MockTransport(handler))
    monkeypatch.setattr(smoke,'create_gemini_generator',factory)
    (tmp_path/'approval_request.json').write_text(json.dumps(smoke.prepare()))
    assert smoke.execute()==0 and len(seen)==2
    artifact=json.loads((tmp_path/'real_provider_smoke.json').read_text())
    assert artifact['evidence_only']['usage']['llm_calls']==artifact['abstained']['usage']['llm_calls']==0
    assert artifact['answer']['usage']['cache_hits']==20
    assert artifact['ledger']['generation_attempts']==1
