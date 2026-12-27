"""Groq adapter, selection and full smoke tests with mocked HTTP only."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace

import httpx
import pytest

from ..adapters import groq
from ..adapters.generation_contract import GenerationAccounting
from ..agent.state import QueryContext
from ..api.service import RemainingTime


def native(body):
    content = json.loads(body['messages'][1]['content'])
    answer = {'answer':'SYNTHETIC MOCK: amber flowers need water and sunlight.',
              'citation_document_ids':[content['evidence'][0]['id']],
              'request_id':content['request_id'],'context_id':content['context_id'],'citation_spans':[]}
    return {'model':groq.MODEL,'choices':[{'finish_reason':'stop','message':{'content':json.dumps(answer)}}],
            'usage':{'prompt_tokens':100,'completion_tokens':50,'total_tokens':150,
                     'completion_tokens_details':{'reasoning_tokens':20},'prompt_tokens_details':{'cached_tokens':0}}}


def configured(tmp_path,monkeypatch,change=None,status=200,error=None):
    monkeypatch.setenv(groq.KEY_ENV,'OFFLINE_GROQ_SENTINEL')
    seen=[]
    def handler(request):
        body=json.loads(request.content);seen.append(body)
        assert request.headers['authorization']=='Bearer OFFLINE_GROQ_SENTINEL'
        if error:raise error('DO_NOT_COPY_ERROR_BODY')
        if status!=200:return httpx.Response(status,text='DO_NOT_COPY_ERROR_BODY')
        raw=native(body)
        if change:change(raw)
        return httpx.Response(200,json=raw)
    cfg=groq.GroqConfig(enabled=True,limits_acknowledged=True,ledger_path=tmp_path/'ledger.json')
    gen=groq.create_groq_generator(config=cfg,http_transport=httpx.MockTransport(handler))
    return gen,seen,cfg


def generate(gen):
    return gen.generate(QueryContext('fictional-r','Garden question','Garden question'),
                        [{'id':'note','text':'Amber flowers need water and sunlight.'}],RemainingTime(time.monotonic()+180))


def test_strict_schema_native_usage_and_cost_not_double_counted(tmp_path,monkeypatch):
    gen,seen,cfg=configured(tmp_path,monkeypatch)
    result=generate(gen);a=result.accounting
    assert result.status=='answered' and len(seen)==1 and result.output_tokens==50
    assert a['thinking_tokens']==20 and a['answer_output_tokens']==30
    assert a['total_tokens']==150 and a['output_tokens_basis']=='provider_completion'
    assert a['monetary_cost']=='0.000035' and a['counting_attempts']==0
    GenerationAccounting.model_validate(a)
    body=seen[0];assert body['model']==groq.MODEL and body['reasoning_effort']=='low'
    assert body['include_reasoning'] is False and 'reasoning_format' not in body
    assert body['tools']==[] and body['tool_choice']=='none' and body['service_tier']=='on_demand'
    schema=body['response_format']['json_schema'];assert schema['strict'] is True
    def closed(obj):
        if obj.get('type')=='object':
            assert obj['additionalProperties'] is False and set(obj['required'])==set(obj['properties'])
            for value in obj['properties'].values():closed(value)
        if obj.get('type')=='array':closed(obj['items'])
    closed(schema['schema'])
    assert json.loads(cfg.ledger_path.read_text())['reserved_generation_usd']=='0.00087864'
    assert generate(gen).status=='error' and len(seen)==1


@pytest.mark.parametrize('kind,code',[
    ('json','INVALID_GENERATION'),('citation','UNSUPPORTED_CITATION'),('span','INVALID_CITATION_SPAN'),
    ('echo','CITATION_CONTEXT_MISMATCH'),('model','MODEL_IDENTITY_MISMATCH'),('tool','UNEXPECTED_PROVIDER_TOOL'),
    ('length','TOKEN_LIMIT'),('refusal','PROVIDER_SAFETY_BLOCKED'),('usage','INVALID_GENERATION'),
    ('inconsistent','INVALID_GENERATION'),('thoughts','INVALID_GENERATION')])
def test_rejection_preserves_usage_and_evidence_safety(tmp_path,monkeypatch,kind,code):
    def change(raw):
        message=raw['choices'][0]['message']
        if kind in ('citation','span','echo'):
            value=json.loads(message['content'])
            if kind=='citation':value['citation_document_ids']=['absent']
            elif kind=='span':value['citation_spans']=[{'document_id':'note','start':0,'end':999,'quote':'invented'}]
            else:value['context_id']='wrong'
            message['content']=json.dumps(value)
        elif kind=='json':message['content']='bad json'
        elif kind=='model':raw['model']='different/model'
        elif kind=='tool':message['tool_calls']=[{'function':{'name':'search'}}]
        elif kind=='length':raw['choices'][0]['finish_reason']='length'
        elif kind=='refusal':message['refusal']='DO_NOT_COPY_ERROR_BODY'
        elif kind=='usage':raw.pop('usage')
        elif kind=='inconsistent':raw['usage']['total_tokens']=149
        elif kind=='thoughts':raw['usage']['completion_tokens_details']['reasoning_tokens']=51
    gen,seen,_=configured(tmp_path,monkeypatch,change=change)
    result=generate(gen);assert result.error_code==code and result.answer is None and len(seen)==1
    if kind in ('usage','inconsistent','model','thoughts'):assert result.accounting['monetary_cost'] is None
    if kind!='usage':assert result.input_tokens==100
    assert 'DO_NOT_COPY_ERROR_BODY' not in str(result)


@pytest.mark.parametrize('status,code',[(401,'PROVIDER_AUTHENTICATION_FAILED'),(403,'PROVIDER_AUTHENTICATION_FAILED'),
                                    (429,'PROVIDER_RATE_LIMITED'),(503,'PROVIDER_FAILED')])
def test_http_failure_never_retries_or_copies_body(tmp_path,monkeypatch,status,code):
    gen,seen,_=configured(tmp_path,monkeypatch,status=status)
    result=generate(gen);assert result.error_code==code and len(seen)==1
    assert result.accounting['monetary_cost'] is None and 'DO_NOT_COPY_ERROR_BODY' not in str(result)
    generate(gen);assert len(seen)==1


def test_timeout_unknown_charge_and_no_retry(tmp_path,monkeypatch):
    gen,seen,_=configured(tmp_path,monkeypatch,error=httpx.ReadTimeout)
    result=generate(gen)
    assert result.error_code=='DEADLINE_EXCEEDED' and result.accounting['uncertain_invocations']==1
    assert result.accounting['monetary_cost'] is None
    generate(gen);assert len(seen)==1


def test_disabled_missing_key_oversized_payload_no_dispatch(tmp_path,monkeypatch):
    gen,seen,cfg=configured(tmp_path,monkeypatch)
    monkeypatch.delenv(groq.KEY_ENV)
    assert not generate(gen).dispatched and not cfg.ledger_path.exists()
    monkeypatch.setenv(groq.KEY_ENV,'OFFLINE_GROQ_SENTINEL')
    gen.authorized=False;assert not generate(gen).dispatched
    gen=groq.create_groq_generator(config=replace(cfg,max_request_bytes=10),http_transport=gen.transport.http_transport)
    assert generate(gen).error_code=='GENERATION_INPUT_LIMIT' and not cfg.ledger_path.exists() and not seen


def test_missing_reasoning_breakdown_is_unknown_not_zero(tmp_path,monkeypatch):
    gen,_,_=configured(tmp_path,monkeypatch,change=lambda raw:raw['usage'].pop('completion_tokens_details'))
    result=generate(gen);assert result.output_tokens==50 and result.accounting['thinking_tokens'] is None
    assert result.accounting['answer_output_tokens'] is None


def test_reservation_ceiling_rejects_without_creating_allowance(tmp_path):
    path=tmp_path/'unused.json'
    with pytest.raises(ValueError):groq.GroqLedger(path).reserve('0.050001')
    assert not path.exists()


@pytest.mark.parametrize('field,value',[('model','other/model'),('review_valid_through','2020-01-01')])
def test_tariff_identity_and_expiry_fail_closed(tmp_path,monkeypatch,field,value):
    rates=json.loads(groq.PRICING_PATH.read_text());rates[field]=value
    path=tmp_path/'wrong_tariff.json';path.write_text(json.dumps(rates))
    monkeypatch.setattr(groq,'PRICING_PATH',path)
    with pytest.raises(ValueError):groq.create_groq_generator()


def test_provider_selection_is_disabled_by_default_and_never_fails_over(monkeypatch):
    from ..adapters.provider_factory import selected_provider,generation_enabled,create_selected_generator
    for key in ('POOLADAPT_GENERATION_PROVIDER','POOLADAPT_GENERATION_ENABLED','POOLADAPT_GROQ_ENABLED',
                'POOLADAPT_GEMINI_ENABLED','POOLADAPT_GROQ_LIMITS_ACKNOWLEDGED',groq.KEY_ENV):
        monkeypatch.delenv(key,raising=False)
    assert selected_provider()=='groq' and not generation_enabled() and create_selected_generator() is None
    monkeypatch.setenv('POOLADAPT_GEMINI_API_KEY','OFFLINE_GEMINI_SENTINEL')
    monkeypatch.setenv('POOLADAPT_GEMINI_ENABLED','1')
    assert create_selected_generator() is None
    monkeypatch.setenv('POOLADAPT_GROQ_ENABLED','1');monkeypatch.setenv('POOLADAPT_GROQ_LIMITS_ACKNOWLEDGED','1')
    generator=create_selected_generator();assert generator.provider=='groq' and not generator.available()
    monkeypatch.setenv('POOLADAPT_GENERATION_PROVIDER','gemini')
    assert create_selected_generator().provider=='google-gemini-developer-api'
    monkeypatch.setenv('POOLADAPT_GENERATION_PROVIDER','unknown')
    with pytest.raises(ValueError):create_selected_generator()


def test_entire_fictional_smoke_api_trace_sqlite_and_budget_accounting(tmp_path,monkeypatch):
    import sqlite3
    from . import groq_smoke as smoke
    monkeypatch.setattr(smoke,'OUT',tmp_path)
    monkeypatch.setenv(groq.KEY_ENV,'OFFLINE_GROQ_SENTINEL')
    monkeypatch.setenv('POOLADAPT_GROQ_ENABLED','1');monkeypatch.setenv('POOLADAPT_GROQ_LIMITS_ACKNOWLEDGED','1')
    seen=[]
    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200,json=native(json.loads(request.content)))
    monkeypatch.setattr(smoke,'create_groq_generator',lambda **kw:groq.create_groq_generator(
        config=kw['config'],http_transport=httpx.MockTransport(handler)))
    path=tmp_path/'approval_request.json';path.write_text(json.dumps(smoke.prepare()))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert smoke.execute(digest)==0 and len(seen)==1
    artifact=json.loads((tmp_path/'real_provider_smoke.json').read_text());a=artifact['answer'];t=artifact['trace']
    assert a['usage']['cache_hits']==a['usage']['logical_spent']==20 and a['usage']['ce_attempts_dispatched']==0
    assert artifact['evidence_only']['usage']['llm_calls']==artifact['abstained']['usage']['llm_calls']==0
    assert a['generation']['accounting']==t['generation_accounting']
    with sqlite3.connect(tmp_path/'owned_smoke/traces.sqlite3') as db:
        stored=json.loads(db.execute('select accounting from ag5_generation where id=?',(a['request_id'],)).fetchone()[0])
        assert stored==t['generation_accounting']
    with pytest.raises(ValueError):smoke.execute(digest)
    assert len(seen)==1
