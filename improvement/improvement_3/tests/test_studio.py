"""AG4 extension tests use labeled synthetic transports only, never benchmarks."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from .fixtures import SyntheticRetriever, adapter
from ..agent.evidence import ObservableEvidenceEvaluator
from ..agent.state import EvidenceAssessment
from ..agent.policy import ApprovedReformulations
from ..api.app import create_app
from ..api.dependencies import CorpusResources, ResourceRegistry, ServiceLimits
from ..api.experiments import pareto
from ..api.inspection_schema import validate_inspection


class AfterTwenty:
    is_test_double = True

    def assess(self, context, ranking, features):
        scored = [r for r in ranking if 'reranker_score' in r]
        good = len(scored) >= 20
        return EvidenceAssessment('SUFFICIENT' if good else 'INSUFFICIENT',
                                  'EVIDENCE_SUFFICIENT' if good else 'EVIDENCE_INSUFFICIENT',
                                  tuple(r['id'] for r in scored[:10]) if good else (), 'synthetic-ag4-gate')


def client_at(tmp_path: Path, *, size: int = 100, evaluator=None, reformulations=None, limits=None):
    resources = CorpusResources(SyntheticRetriever(size), adapter(), evaluator=evaluator or AfterTwenty(),
                                record_kind='mock', reformulations=reformulations)
    return TestClient(create_app(lambda: ResourceRegistry({'local': resources}),
                      storage_path=tmp_path/'studio.sqlite3', limits=limits)), resources


def test_snapshot_rounds_cache_and_privacy(tmp_path):
    client, resource = client_at(tmp_path)
    with client:
        first = client.post('/query', json={'query': 'alpha'}).json()
        assert first['usage']['selection_rounds'] == 2
        sidecar = client.get('/inspection/'+first['request_id']).json()
        validate_inspection(sidecar)
        pool = sidecar['pools'][0]
        assert len(pool['candidates']) == 100
        assert [r['round'] for r in pool['rounds']] == [1, 2]
        assert len(set(sum([r['selected_document_ids'] for r in pool['rounds']], []))) == 20
        assert sum(r['ce_score'] is not None for r in pool['rounds'][-1]['ranking']) == 20
        assert len([r for r in pool['rounds'][-1]['ranking'] if r['score_status'] == 'unselected']) == 80
        blob = json.dumps(sidecar)
        for private in ('private-document-body', 'synthetic-doc-', 'alpha', 'original_query', 'answer'):
            assert private not in blob
        calls = len(resource.retriever.calls)
        client.get('/inspection/'+first['request_id'])
        client.get('/trace/'+first['request_id'])
        assert len(resource.retriever.calls) == calls
        warm = client.post('/query', json={'query': 'alpha'}).json()
        assert warm['usage']['cache_hits'] == 20 and warm['usage']['ce_attempts_dispatched'] == 0
        last = client.get('/inspection/'+warm['request_id']).json()['pools'][0]['rounds'][-1]['ranking']
        assert sum(r['cache_status'] == 'hit' for r in last) == 20
        assert pool['candidates'][0]['document_id'] != client.get('/inspection/'+warm['request_id']).json()['pools'][0]['candidates'][0]['document_id']


def test_history_filters_metrics_and_pagination(tmp_path):
    client, _ = client_at(tmp_path)
    with client:
        ids = [client.post('/query', json={'query': 'alpha', 'strategy_id': s}).json()['request_id'] for s in ('S0', 'S3', 'S3')]
        page = client.get('/requests?limit=1').json()
        assert page['items'][0]['request_id'] == ids[-1]
        next_ = client.get('/requests', params={'limit': 1, 'cursor': page['next_cursor']}).json()
        assert next_['items'][0]['request_id'] == ids[-2]
        assert len(client.get('/requests?strategy_id=S0&budget=100').json()['items']) == 1
        assert len(client.get('/requests', params={'request_id': ids[0]}).json()['items']) == 1
        assert client.get('/requests?cursor=bad').status_code == 422
        assert client.get('/requests?limit=101').status_code == 422
        assert client.get('/requests?from_time=2099-01-01T00:00:00Z').json()['items'] == []
        metrics = client.get('/metrics?record_kind=mock').json()
        assert metrics['population']['n'] == 3
        assert metrics['extensions']['budget_violations'] == {'n': 3, 'count': 0, 'missing': 0}
        assert metrics['extensions']['action_counts']['PREFIX_RERANK'] == 5
        assert sum(b['n'] for b in metrics['extensions']['time_buckets']) == 3
        assert metrics['extensions']['execution_regime'] == 'unknown'
        assert client.get('/metrics').json()['population']['n'] == 0
        from ..api.experiments import f6_catalog
        assert client.get('/experiments').json()['items'] == f6_catalog()
        assert client.get('/experiments/arbitrary').status_code == 404


def test_two_query_contexts_and_short_pool(tmp_path):
    client, _ = client_at(tmp_path, evaluator=ObservableEvidenceEvaluator(),
                          reformulations=ApprovedReformulations({'alpha': 'beta'}),
                          limits=ServiceLimits(logical_ce_pairs=200, ce_attempt_pairs=200, selection_rounds=20))
    with client:
        result = client.post('/query', json={'query': 'alpha'}).json()
        assert result['usage']['retrieval_iterations'] == 2
        sidecar = client.get('/inspection/'+result['request_id']).json()
        assert len(sidecar['pools']) == 2
        assert sidecar['pools'][0]['score_context_id'] != sidecar['pools'][1]['score_context_id']
        assert [p['retrieval_iteration'] for p in sidecar['pools']] == [1, 2]
    short, _ = client_at(tmp_path/'short', size=7)
    with short:
        result = short.post('/query', json={'query': 'alpha'}).json()
        assert len(short.get('/inspection/'+result['request_id']).json()['pools'][0]['candidates']) == 7


def test_full_fallback_and_sidecar_rejection(tmp_path):
    client, _ = client_at(tmp_path, limits=ServiceLimits(full_fallback_enabled=True))
    with client:
        result = client.post('/query', json={'query': 'alpha', 'allow_fallback': True}).json()
        assert result['fallback_used'] and result['usage']['logical_spent'] == 100
        snapshot = client.get('/inspection/'+result['request_id']).json()
        assert [len(r['selected_document_ids']) for r in snapshot['pools'][0]['rounds']] == [10, 90]
        snapshot['pools'][0]['candidates'][0]['text'] = 'must never persist'
        with pytest.raises(ValueError):
            validate_inspection(snapshot)


def test_pareto_direction_ties_and_invalid_values():
    assert pareto([{'quality': .7, 'cost': 10}, {'quality': .8, 'cost': 10},
                   {'quality': .8, 'cost': 10}, {'quality': .9, 'cost': 20}]) == [False, True, True, True]
    with pytest.raises(ValueError):
        pareto([{'quality': float('nan'), 'cost': 1}])


def test_failed_scores_and_legacy_snapshot_state(tmp_path):
    from .fixtures import SyntheticCE
    resources = CorpusResources(SyntheticRetriever(), adapter(SyntheticCE(fail=True)),
                                evaluator=AfterTwenty(), record_kind='mock')
    app = create_app(lambda: ResourceRegistry({'local': resources}), storage_path=tmp_path/'failed.sqlite3')
    with TestClient(app) as client:
        response = client.post('/query', json={'query': 'alpha'})
        assert response.status_code == 503
        data = response.json()
        assert data['usage']['uncertain_pairs'] == 10
        saved = client.get('/inspection/'+data['request_id']).json()
        rows = saved['pools'][0]['rounds'][0]['ranking']
        assert all(row['ce_score'] is None for row in rows)
        assert sum(row['score_status'] == 'unavailable' for row in rows) == 10
        import sqlite3
        with sqlite3.connect(app.state.service.store.path) as db:
            db.execute('DELETE FROM ag4_metadata')
        old = client.get('/inspection/'+data['request_id']).json()
        assert old['pools'] == [] and old['availability_reasons'] == ['SNAPSHOT_NOT_RECORDED_OR_EXPIRED']
        assert client.get('/metrics?record_kind=mock').json()['extensions']['budget_violations'] == {'n': 0, 'count': None, 'missing': 1}
