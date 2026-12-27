"""AG3 API tests with explicitly synthetic resources and no external providers."""
from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from ..adapters.generation_provider import ConfigurableAnswerGenerator
from ..api.app import create_app
from ..api.dependencies import CorpusResources, ResourceRegistry, ServiceLimits
from ..api.schemas import QueryResponse
from ..monitoring.storage import SQLiteTraceStore
from .fixtures import SyntheticCE, SyntheticEvidence, SyntheticRetriever, adapter
from .test_incremental import AfterPairs


def resources(**changes):
    data = dict(retriever=SyntheticRetriever(), reranker=adapter(), evaluator=AfterPairs(30), record_kind='mock')
    return CorpusResources(**(data | changes))


def app_for(tmp_path, resource=None, limits=None):
    resource = resource or resources()
    return create_app(lambda: ResourceRegistry({'local': resource}), storage_path=tmp_path/'traces.sqlite3', limits=limits)


def post(client, **changes):
    return client.post('/query', json={'query': 'alpha private-user-question', **changes})


def generator(callback=None, **changes):
    def transport(payload, timeout):
        return {'answer': 'Synthetic cited answer for interface testing.',
                'request_id': payload['request_id'], 'context_id': payload['context_id'],
                'citation_document_ids': [payload['evidence'][0]['id']], 'input_tokens': 15, 'output_tokens': 7}
    return ConfigurableAnswerGenerator(callback or transport, provider='synthetic-provider', model_id='synthetic-generator',
                                       authorized=True, is_test_double=True, **changes)


def test_api_incremental_evidence_response_schema_and_trace(tmp_path):
    with TestClient(app_for(tmp_path)) as client:
        response = post(client)
        assert response.status_code == 200, response.text
        data = response.json(); QueryResponse.model_validate(data)
        assert data['status'] == 'evidence_only' and data['answer'] is None
        assert len(data['selection_rounds']) == 3 and data['usage']['logical_spent'] == 30
        assert data['latency_ms']['retrieval'] >= 0
        assert data['latency_ms']['generation'] is None
        trace = client.get('/trace/'+data['request_id']).json()
        assert trace['engine_trace']['schema_version'] == 'ag3-trace-v1'
        text = json.dumps(trace)
        for forbidden in ('private-user-question', 'private-document-body-fixture', 'synthetic-doc-000'):
            assert forbidden not in text
        assert trace['service']['usage']['selection_rounds'] == 3
        assert client.get('/trace/'+'0'*32).status_code == 404
        assert client.get('/trace/invalid-id').status_code == 404
    assert b'private-user-question' not in (tmp_path/'traces.sqlite3').read_bytes()


@pytest.mark.parametrize('body', [
    {'query': ''}, {'query': '   '}, {'query': 'x'*4097}, {'query': 17}, {'query': 'alpha', 'unknown': 1},
    {'query': 'alpha', 'strategy_id': 'BAD'}, {'query': 'alpha', 'generation_mode': 'unknown'},
    {'query': 'alpha', 'limits': {'logical_ce_pairs': -1}},
    {'query': 'alpha', 'limits': {'selection_rounds': 0}},
    {'query': 'alpha', 'limits': {'logical_ce_pairs': True}},
    {'query': 'alpha', 'limits': {'ce_attempt_pairs': 101}},
    {'query': 'alpha', 'limits': {'duration_ms': 30001}},
])
def test_invalid_inputs_and_server_caps(tmp_path, body):
    resource = resources()
    with TestClient(app_for(tmp_path, resource)) as client:
        assert client.post('/query', json=body).status_code == 422
        assert not resource.retriever.calls


@pytest.mark.parametrize('strategy', ['S2', 'S4'])
def test_unavailable_learned_strategies_explicit(tmp_path, strategy):
    with TestClient(app_for(tmp_path)) as client:
        assert post(client, strategy_id=strategy).status_code == 409
        entries = client.get('/strategies').json()['entries']
        assert not next(row for row in entries if row['id'] == strategy)['active']


def test_static_full_and_incremental_available(tmp_path):
    with TestClient(app_for(tmp_path)) as client:
        entries = client.get('/strategies').json()['entries']
        assert {row['id'] for row in entries if row['active']} == {'S0', 'S1', 'S3','AUTO','AUTO_STABILITY','PREFIX_AGENTIC'}
        assert all(row['experimental'] for row in entries if row['id'].startswith('AUTO'))
        assert post(client, strategy_id='S1').json()['usage']['logical_spent'] == 100
        assert post(client, corpus_id='missing').status_code == 409
        assert post(client, allow_fallback=True).status_code == 409


def test_zero_budget_insufficient_and_no_generation(tmp_path):
    calls = []
    def transport(*args):
        calls.append(args)
        raise AssertionError('Must not generate on insufficient evidence')
    limits = ServiceLimits(external_generation_authorized=True)
    with TestClient(app_for(tmp_path, resources(evaluator=SyntheticEvidence(False), generator=generator(transport)), limits)) as client:
        response = post(client, generation_mode='answer', limits={'logical_ce_pairs': 0, 'ce_attempt_pairs': 0})
        assert response.status_code == 200 and response.json()['status'] == 'abstained'
        assert response.json()['usage']['llm_calls'] == 0 and not calls


def test_generation_disabled_without_owner_authorization(tmp_path):
    with TestClient(app_for(tmp_path, resources(generator=generator()))) as client:
        assert post(client, generation_mode='answer').status_code == 409


def test_synthetic_generator_citations_and_content_not_persisted(tmp_path):
    with TestClient(app_for(tmp_path, resources(generator=generator()), ServiceLimits(external_generation_authorized=True))) as client:
        data = post(client, generation_mode='answer').json()
        assert data['status'] == 'answered' and data['termination_reason'] == 'ANSWER_COMPLETE'
        assert set(data['citations']) <= {row['id'] for row in data['evidence']}
        assert data['usage']['input_tokens'] == 15 and data['usage']['output_tokens'] == 7
        trace = client.get('/trace/'+data['trace_id']).json()
        assert data['answer'] not in json.dumps(trace)
        assert trace['service']['generation_status'] == 'answered'
        # Internal engine completed evidence; the service envelope records answer generation.
        assert trace['engine_trace']['final_budget']['llm_calls'] == 0


@pytest.mark.parametrize('kind,code', [('failure', 'PROVIDER_FAILED'), ('citation', 'UNSUPPORTED_CITATION'),
                                        ('timeout', 'DEADLINE_EXCEEDED'), ('tokens', 'INVALID_GENERATION')])
def test_safe_provider_failures(tmp_path, kind, code):
    def transport(payload, timeout):
        if kind == 'failure':
            raise RuntimeError('private-provider-secret')
        if kind == 'timeout':
            raise TimeoutError('private-provider-secret')
        return {'answer': 'Synthetic answer', 'citation_document_ids': ['foreign'] if kind == 'citation' else [payload['evidence'][0]['id']],
                'request_id': payload['request_id'], 'context_id': payload['context_id'],
                'input_tokens': -1 if kind == 'tokens' else None}
    with TestClient(app_for(tmp_path, resources(generator=generator(transport)), ServiceLimits(external_generation_authorized=True))) as client:
        response = post(client, generation_mode='answer')
        assert response.status_code == (504 if kind == 'timeout' else 503), response.text
        assert response.json()['answer'] is None and response.json()['termination_reason'] == code
        assert 'private-provider-secret' not in response.text


def test_resource_lifespan_reuse_cache_and_restart_persistence(tmp_path):
    resource = resources(); loads = []
    def factory():
        loads.append(1)
        return ResourceRegistry({'local': resource})
    app = create_app(factory, storage_path=tmp_path/'traces.sqlite3')
    with TestClient(app) as client:
        first = post(client).json()
        second = post(client).json()
        assert loads == [1] and len(resource.retriever.calls) == 2
        assert first['usage']['ce_attempts_dispatched'] == 30
        assert second['usage']['cache_hits'] == 30 and second['usage']['ce_attempts_dispatched'] == 0
        assert len(resource.reranker.reranker._model.calls) == 3
    with TestClient(create_app(storage_path=tmp_path/'traces.sqlite3')) as client:
        assert client.get('/trace/'+first['request_id']).status_code == 200
        assert not client.get('/health').json()['readiness']


def test_nonblocking_single_flight_admission(tmp_path):
    entered, release = threading.Event(), threading.Event()
    class BlockingRetriever(SyntheticRetriever):
        def retrieve(self, context):
            entered.set()
            assert release.wait(10)
            return super().retrieve(context)
    with TestClient(app_for(tmp_path, resources(retriever=BlockingRetriever()))) as client:
        with ThreadPoolExecutor(max_workers=1) as workers:
            pending = workers.submit(post, client)
            try:
                assert entered.wait(10)
                assert post(client).status_code == 503
            finally:
                release.set()
            assert pending.result().status_code == 200
        assert post(client).status_code == 200  # slot released


def test_metrics_actual_counts_separate_mock_population(tmp_path):
    with TestClient(app_for(tmp_path)) as client:
        empty = client.get('/metrics').json()
        assert empty['population']['n'] == 0 and empty['latency_ms']['retrieval']['p50'] is None
        post(client); post(client)
        assert client.get('/metrics').json()['population']['n'] == 0
        metrics = client.get('/metrics?record_kind=mock').json()
        assert metrics['population']['n'] == 2 and metrics['strategy_distribution'] == {'S3': 2}
        assert metrics['usage_totals']['logical_spent'] == 60
        assert metrics['usage_totals']['ce_attempts_dispatched'] == metrics['usage_totals']['cache_hits'] == 30
        assert metrics['latency_ms']['retrieval']['n'] == 2 and metrics['latency_ms']['generation']['n'] == 0
        assert metrics['latency_ms']['generation']['missing'] == 2
        assert metrics['retrieval_quality']['status'] == 'unavailable' and metrics['monetary_cost'] is None
        assert client.get('/metrics?strategy_id=BAD').status_code == 422


def test_health_failures_and_local_boundary(tmp_path):
    with TestClient(create_app(storage_path=tmp_path/'empty.sqlite3')) as client:
        assert client.get('/health').json()['liveness']
        assert not client.get('/health').json()['readiness']
        assert post(client).status_code == 409
        assert client.get('/health', headers={'origin': 'https://external.example'}).status_code == 403
        assert client.get('/health', headers={'host': 'external.example'}).status_code == 400
        assert client.post('/query', content=b'x'*33000).status_code == 413
    with TestClient(app_for(tmp_path, resources(retriever=SyntheticRetriever(fail=True)))) as client:
        response = post(client)
        assert response.status_code == 503 and response.json()['status'] == 'failed'
        assert 'secret-provider-exception' not in response.text


def test_sqlite_foreign_database_protection_and_metrics_whitelist(tmp_path):
    foreign = tmp_path/'foreign.sqlite3'
    with sqlite3.connect(foreign) as db:
        db.execute('CREATE TABLE unrelated(value TEXT)')
    before = foreign.read_bytes()
    with pytest.raises(sqlite3.OperationalError):
        SQLiteTraceStore(foreign)
    assert foreign.read_bytes() == before
    with pytest.raises(ValueError):
        SQLiteTraceStore(tmp_path/'shared'/'trace.sqlite3', shared_roots=(tmp_path/'shared',))
    store = SQLiteTraceStore(tmp_path/'owned.sqlite3')
    with pytest.raises(ValueError):
        store.finish('x', {'raw_query': 'sensitive'})


def test_owner_lower_caps_are_defaults_and_request_can_only_reduce(tmp_path):
    with TestClient(app_for(tmp_path, limits=ServiceLimits(logical_ce_pairs=20, ce_attempt_pairs=20, selection_rounds=2))) as client:
        data = post(client).json()
        assert data['usage']['logical_spent'] == 20 and data['usage']['logical_limit'] == 20
        assert post(client, limits={'logical_ce_pairs': 30}).status_code == 422


def test_api_full_fallback_and_retry_have_distinct_actions(tmp_path):
    from ..agent.policy import ApprovedReformulations
    with TestClient(app_for(tmp_path, resources(evaluator=AfterPairs(100)), ServiceLimits(full_fallback_enabled=True))) as client:
        data = post(client, allow_fallback=True).json()
        assert data['usage']['logical_spent'] == 100 and data['fallback_used']
        assert [len(row['document_ids']) for row in data['selection_rounds']] == [10, 90]
    with TestClient(create_app(lambda: ResourceRegistry({'local': resources(retriever=SyntheticRetriever(n=10),
                             evaluator=SyntheticEvidence(False), reformulations=ApprovedReformulations({'alpha': 'beta'}))}),
                             storage_path=tmp_path/'retry.sqlite3')) as client:
        data = client.post('/query', json={'query': 'alpha'}).json()
        assert data['usage']['retrieval_iterations'] == 2
        assert any(action['action'] == 'RETRIEVE_AGAIN' for action in data['actions'])


def test_cooperative_late_retrieval_does_not_dispatch_ce(tmp_path):
    import time
    class LateRetriever(SyntheticRetriever):
        def retrieve(self, context):
            time.sleep(.02)
            return super().retrieve(context)
    resource = resources(retriever=LateRetriever())
    with TestClient(app_for(tmp_path, resource)) as client:
        data = post(client, limits={'duration_ms': 1}).json()
        assert data['status'] == 'timed_out' and data['usage']['ce_attempts_dispatched'] == 0
