"""Offline quote resolution and the separate recovery scope; never provider I/O."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import replace

import httpx
import pytest

from ..adapters import groq
from ..adapters.generation_contract import build_grounded_request, validate_citations
from ..agent.state import QueryContext
from .test_groq import configured, generate, native


def payload(text: str = 'Amber flowers need water and sunlight.') -> dict:
    """Build real request-bound evidence, including a fresh context nonce."""
    return build_grounded_request(QueryContext('fictional','Question','Question'),
        [{'id':'note','text':text}],model_id=groq.MODEL,max_output_tokens=1024,answer_language=None)


def content(request: dict, spans: list | None = None) -> dict:
    """Build a model-authored answer with valid invocation echoes."""
    result = {'answer':'Fictional answer','citation_document_ids':['note'],
              'request_id':request['request_id'],'context_id':request['context_id']}
    if spans is not None:
        result['citation_spans'] = spans
    return result


@pytest.mark.parametrize('text,quote',[
    ('Amber flowers need water and sunlight.','water and sunlight'),
    ('🌼 café: nước và ánh sáng.','nước và ánh sáng'),
    ('e\u0301 and 🌼 flowers','🌼 flowers'),
    ('before\r\nquoted\nafter','quoted\n'),
])
def test_unique_exact_quote_resolves_python_half_open_offsets(text,quote):
    request=payload(text);diagnostics={}
    result=groq.resolve_quote_spans(content(request,[{'document_id':'note','quote':quote}]),request,diagnostics)
    span=result['citation_spans'][0]
    assert span=={'document_id':'note','quote':quote,'start':text.index(quote),'end':text.index(quote)+len(quote)}
    assert text[span['start']:span['end']]==quote
    validate_citations(result,request,require_context_echo=True)
    assert diagnostics['status']=='resolved' and diagnostics['match_count_capped']==1


@pytest.mark.parametrize('spans',[None,[]])
def test_missing_optional_spans_and_empty_wire_array_preserve_id_validation(spans):
    request=payload();result=groq.resolve_quote_spans(content(request,spans),request)
    assert 'citation_spans' not in result
    validate_citations(result,request,require_context_echo=True)


@pytest.mark.parametrize('text,quote,reason',[
    ('water water','water','quote_ambiguous'),
    ('aaa','aa','quote_ambiguous'),  # overlapping matches are still ambiguous
    ('water','Water','quote_missing'),
    ('café','cafe\u0301','quote_missing'),  # never normalize Unicode
    ('water\r\nsun','water\nsun','quote_missing'),
    ('truncated water','water and sunlight','quote_missing'),
    ('water','fabricated evidence','quote_missing'),
    ('water','','empty_or_invalid_quote'),
])
def test_missing_ambiguous_or_normalized_quotes_fail_closed(text,quote,reason):
    request=payload(text);details={}
    with pytest.raises(ValueError,match='INVALID_CITATION_SPAN'):
        groq.resolve_quote_spans(content(request,[{'document_id':'note','quote':quote}]),request,details)
    assert details['status']=='rejected' and details['reason']==reason
    assert set(details)<= {'status','span_count','span_index','match_count_capped','reason','error_code'}
    assert 'quote' not in details and 'document_id' not in details


@pytest.mark.parametrize('field,value,code',[
    ('citation_document_ids',['invented'],'UNSUPPORTED_CITATION'),
    ('citation_document_ids',['note','note'],'UNSUPPORTED_CITATION'),
    ('citation_document_ids',[],'UNSUPPORTED_CITATION'),
    ('request_id','replayed','CITATION_CONTEXT_MISMATCH'),
    ('context_id','replayed','CITATION_CONTEXT_MISMATCH'),
])
def test_fabricated_ids_duplicates_and_replayed_binding_rejected(field,value,code):
    request=payload();response=content(request);response[field]=value
    with pytest.raises(ValueError,match=code):groq.resolve_quote_spans(response,request)


def test_span_for_uncited_document_rejected():
    request=payload();request['evidence'].append({'id':'other','text':'water'})
    with pytest.raises(ValueError,match='INVALID_CITATION_SPAN'):
        groq.resolve_quote_spans(content(request,[{'document_id':'other','quote':'water'}]),request)


def test_same_quote_in_different_document_is_not_ambiguous_with_explicit_id():
    request=payload('water');request['evidence'].append({'id':'other','text':'water'})
    result=groq.resolve_quote_spans(content(request,[{'document_id':'note','quote':'water'}]),request)
    assert result['citation_spans'][0]['document_id']=='note'


def test_model_generated_offsets_are_not_trusted_or_silently_fixed():
    request=payload()
    for start,end in ((0,999),(19,23),(19,24)):
        with pytest.raises(ValueError,match='INVALID_CITATION_SPAN'):
            groq.resolve_quote_spans(content(request,[{'document_id':'note','quote':'water','start':start,'end':end}]),request)
    # Existing generic contract still accepts correct half-open offsets only.
    response=content(request,[{'document_id':'note','quote':'water','start':19,'end':24}])
    validate_citations(response,request,require_context_echo=True)
    response['citation_spans'][0]['end']=23
    with pytest.raises(ValueError,match='INVALID_CITATION_SPAN'):
        validate_citations(response,request,require_context_echo=True)


def test_prompt_schema_and_native_parser_keep_wire_and_internal_contracts_separate():
    request=payload();body=groq.serialize_request(request)
    span=body['response_format']['json_schema']['schema']['properties']['citation_spans']['items']
    assert set(span['properties'])==set(span['required'])=={'document_id','quote'}
    assert span['additionalProperties'] is False
    assert 'zero-based half-open' not in body['messages'][0]['content']
    assert 'Do not calculate or return character offsets' in body['messages'][0]['content']
    raw=native(body);value=json.loads(raw['choices'][0]['message']['content'])
    value['citation_spans']=[{'document_id':'note','quote':'water'}]
    raw['choices'][0]['message']['content']=json.dumps(value)
    parsed=groq.normalize_response(raw,request)
    validate_citations(parsed,request,require_context_echo=True)
    assert parsed['output_tokens']==50 and parsed['thinking_tokens']==20


def test_rejected_quote_keeps_usage_cost_and_sanitized_failure_reason(tmp_path,monkeypatch):
    def change(raw):
        message=raw['choices'][0]['message'];value=json.loads(message['content'])
        value['citation_spans']=[{'document_id':'note','quote':'PRIVATE_SENTINEL_NONEXISTENT'}]
        message['content']=json.dumps(value)
    gen,seen,cfg=configured(tmp_path,monkeypatch,change=change)
    gen=groq.create_groq_generator(
        config=replace(cfg,authorization_id='groq_citation_recovery_1',citation_diagnostics=True),
        http_transport=gen.transport.http_transport)
    result=generate(gen)
    assert result.error_code=='INVALID_CITATION_SPAN' and result.answer is None
    assert result.accounting['successful_provider_responses']==1 and result.accounting['valid_answers']==0
    assert result.accounting['input_tokens']==100 and result.accounting['monetary_cost']=='0.000035'
    details=gen.transport.diagnostics['citation_resolution']
    assert details['reason']=='quote_missing' and details['match_count_capped']==0
    assert 'PRIVATE_SENTINEL' not in json.dumps(details) and len(seen)==1


def test_fresh_recovery_scope_full_mock_api_persistence_and_consumed_ledger(tmp_path,monkeypatch):
    from . import groq_citation_recovery_smoke as recovery
    from . import groq_smoke as smoke
    monkeypatch.setattr(recovery,'OUT',tmp_path)
    for key in (groq.KEY_ENV,'POOLADAPT_GROQ_ENABLED','POOLADAPT_GROQ_LIMITS_ACKNOWLEDGED'):
        monkeypatch.setenv(key,'OFFLINE_SENTINEL' if key==groq.KEY_ENV else '1')
    seen=[]
    def handler(request):
        seen.append(request.url.path);raw=native(json.loads(request.content))
        message=raw['choices'][0]['message'];value=json.loads(message['content'])
        value['citation_spans']=[{'document_id':value['citation_document_ids'][0],'quote':'water and sunlight'}]
        message['content']=json.dumps(value)
        return httpx.Response(200,json=raw)
    monkeypatch.setattr(smoke,'create_groq_generator',lambda **kw:groq.create_groq_generator(
        config=kw['config'],http_transport=httpx.MockTransport(handler)))
    path=tmp_path/'approval_request.json';path.write_text(json.dumps(recovery.prepare()))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert recovery.execute(digest)==0
    saved=json.loads((tmp_path/'real_provider_smoke.json').read_text())
    assert saved['ledger']['authorization']=='groq_citation_recovery_1'
    assert saved['answer']['generation']['accounting']==saved['trace']['generation_accounting']
    assert saved['transport_diagnostics']['citation_resolution']['status']=='resolved'
    assert saved['answer']['usage']['ce_attempts_dispatched']==0
    assert saved['answer']['usage']['logical_spent']==saved['answer']['usage']['cache_hits']==20
    with sqlite3.connect(tmp_path/'owned_smoke/traces.sqlite3') as db:
        stored=json.loads(db.execute('select accounting from ag5_generation where id=?',
                                    (saved['answer']['request_id'],)).fetchone()[0])
        engine,service=map(json.loads,db.execute('select trace,summary from requests where id=?',
                                               (saved['answer']['request_id'],)).fetchone())
    assert stored==saved['trace']['generation_accounting']
    assert engine==saved['trace']['engine_trace'] and service==saved['trace']['service']
    with pytest.raises(ValueError):recovery.execute(digest)
    assert len(seen)==1
