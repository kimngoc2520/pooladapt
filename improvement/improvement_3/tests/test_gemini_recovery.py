"""Targeted timeout diagnosis and recovery tests; all HTTP is mocked."""
from __future__ import annotations

import json
import time
from dataclasses import replace

import httpx
import pytest

from ..adapters.gemini import GeminiConfig, create_gemini_generator
from ..api.service import RemainingTime
from ..agent.state import QueryContext
from .test_gemini import configured, execute, native_response


def test_count_success_survives_generation_read_timeout(tmp_path, monkeypatch):
    gen, _, config = configured(tmp_path, monkeypatch)
    seen = []
    def handler(request):
        seen.append(request.url.path)
        if request.url.path.endswith(':countTokens'):
            return httpx.Response(200, json={'totalTokens':321})
        raise httpx.ReadTimeout('SENSITIVE_EXCEPTION_BODY')
    gen.transport.http_transport = httpx.MockTransport(handler)
    result = execute(gen)
    assert result.error_code == 'DEADLINE_EXCEEDED' and result.dispatched
    assert result.accounting['preflight_input_tokens'] == 321
    assert result.input_tokens is None and result.output_tokens is None
    assert result.accounting['monetary_cost'] is None
    diag = gen.transport.diagnostics
    assert diag['counting_http_status'] == 200 and diag['generation_http_status'] is None
    assert diag['failure_origin'] == 'http_client_timeout' and diag['failure_stage'] == 'generation'
    assert 'SENSITIVE' not in str(diag)
    assert json.loads(config.ledger_path.read_text())['halted']
    execute(gen)
    assert len(seen) == 2


def test_provider_http_504_is_distinct_from_local_timeout(tmp_path, monkeypatch):
    gen, seen, _ = configured(tmp_path, monkeypatch, status=504)
    result = execute(gen)
    assert result.error_code == 'PROVIDER_FAILED' and len(seen) == 2
    assert gen.transport.diagnostics['failure_origin'] == 'provider_http'
    assert gen.transport.diagnostics['generation_http_status'] == 504


def test_preflight_timeout_is_distinct_and_never_generates(tmp_path, monkeypatch):
    gen, seen, _ = configured(tmp_path, monkeypatch, error=httpx.ConnectTimeout)
    result = execute(gen)
    assert not result.dispatched and len(seen) == 1
    assert gen.transport.diagnostics['failure_stage'] == 'counting'
    assert gen.transport.diagnostics['counting_http_status'] is None
    assert result.accounting['preflight_input_tokens'] is None


@pytest.mark.parametrize('seconds', [0, 120.001, float('inf'), float('nan')])
def test_recovery_timeout_bounds(seconds):
    with pytest.raises(ValueError):
        GeminiConfig(timeout_seconds=seconds)


def test_recovery_api_flow_deadlines_and_separate_allowance(tmp_path, monkeypatch):
    from . import gemini_recovery_smoke as recovery
    from . import gemini_smoke as smoke
    original = tmp_path/'original';original.mkdir()
    ledger = {'schema_version':'ag5-gemini-smoke-v1','counting_attempts':1,
              'generation_attempts':1,'reserved_generation_usd':'0.00609',
              'counting_cost':None,'halted':True}
    for name, data in [('smoke_ledger.json',ledger),('real_provider_smoke.json',{'status':'timed_out'}),
                       ('approval_request.json',smoke.prepare())]:
        (original/name).write_text(json.dumps(data))
    old = {p:p.read_bytes() for p in original.iterdir()}
    output = original/'recovery_1';output.mkdir()
    monkeypatch.setattr(recovery,'ORIGINAL',original)
    monkeypatch.setattr(recovery,'OUT',output)
    approved = recovery.prepare()
    assert approved['generation_body'] == smoke.prepare()['generation_body']
    assert approved['scope']['generation_attempts_max'] == approved['scope']['counting_calls_max'] == 1
    (output/'approval_request.json').write_text(json.dumps(approved))
    monkeypatch.setenv('POOLADAPT_GEMINI_API_KEY','OFFLINE_AUTH_SENTINEL_NOT_A_REAL_CREDENTIAL')
    monkeypatch.setenv('POOLADAPT_GEMINI_ENABLED','1')
    monkeypatch.setenv('POOLADAPT_GEMINI_LIMITS_ACKNOWLEDGED','1')
    requests = []
    def handler(request):
        requests.append(request)
        assert 0 < request.extensions['timeout']['read'] <= 120
        return httpx.Response(200,json={'totalTokens':100} if request.url.path.endswith(':countTokens')
                              else native_response(json.loads(request.content)))
    def factory(**kwargs):
        assert kwargs['config'].timeout_seconds == 120
        return create_gemini_generator(config=kwargs['config'],http_transport=httpx.MockTransport(handler))
    monkeypatch.setattr(smoke,'create_gemini_generator',factory)
    assert recovery.execute() == 0 and len(requests) == 2
    artifact = json.loads((output/'real_provider_smoke.json').read_text())
    assert artifact['transport_diagnostics']['counting_http_status'] == 200
    assert artifact['transport_diagnostics']['preflight_input_tokens'] == 100
    assert artifact['answer']['usage']['remaining_duration_ms'] > 120000
    assert artifact['answer']['usage']['cache_hits'] == 20
    assert all(p.read_bytes() == value for p,value in old.items())


def test_recovery_wrapper_accepts_response_after_old_sixty_second_limit(tmp_path, monkeypatch):
    gen, _, config = configured(tmp_path, monkeypatch)
    gen = create_gemini_generator(config=replace(config,timeout_seconds=120),
                                  http_transport=gen.transport.http_transport)
    gen.config = replace(gen.config,timeout_seconds=130)
    # Controlled clock advance, no wall-clock sleep or external call.
    now = [time.monotonic()]
    monkeypatch.setattr(time,'monotonic',lambda:now[0])
    original = gen.transport._post
    def delayed(suffix,body,timeout):
        if suffix == ':generateContent':
            now[0] += 75
        return original(suffix,body,timeout)
    gen.transport._post = delayed
    result = gen.generate(QueryContext('fictional-r','garden question','garden question'),
                          [{'id':'fictional-note','text':'Amber flowers need water.'}],
                          RemainingTime(now[0]+180))
    assert result.status == 'answered' and result.latency_ms == 75000
