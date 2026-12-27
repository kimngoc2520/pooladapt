"""F6 controlled integration contracts; synthetic, offline and model-free."""
from __future__ import annotations
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from ..adapters.selector import FrozenAnchorSelector, FixedPrefixSelector
from ..agent.orchestrator import AgentEngine
from ..agent.fallback import EngineError
from ..agent.state import EngineConfig, QueryContext, FeatureBundle
from ..monitoring.trace import validate_trace
from .fixtures import SyntheticRetriever, adapter
from improvement.pooladapt_router.src.cache_adapter import Candidate
from improvement.pooladapt_router.src.strategies import order, select


def fixture(n=100):
    pool=SyntheticRetriever(n).retrieve(QueryContext('a','alpha','alpha')).pool
    vectors=np.random.default_rng(5401).normal(size=(n,384))
    vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
    mapping={r['id']:v for r,v in zip(pool,vectors)}
    return pool,mapping


def selector(mapping):return FrozenAnchorSelector(lambda ids:np.array([mapping[d] for d in ids]))


@pytest.mark.parametrize('variant',['normal','distinct_anchor','same_anchor','no_source','constant','ties'])
def test_exact_canonical_parity_nested_and_ties(variant):
    pool,mapping=fixture(); context=QueryContext('a','alpha','alpha')
    if variant=='distinct_anchor':pool[0]['dense_rank'],pool[1]['dense_rank']=2,1
    if variant=='same_anchor':pool[0]['dense_rank']=1
    if variant=='no_source':
        for r in pool:r['bm25_rank']=r['dense_rank']=None
    if variant=='constant':
        for r in pool:r['rrf_score']=1.
    if variant=='ties':
        mapping={d:np.eye(1,384,0)[0] for d in mapping}
    obj=selector(mapping);obj.prepare(context,pool)
    v=np.array([mapping[r['id']] for r in pool],dtype=np.float64);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
    expected=order([Candidate(r['id'],r['rank'],r['rrf_score'],r['bm25_rank'],r['dense_rank']) for r in pool],'anchor',np.clip(v@v.T,0,1))
    assert list(obj.ordered)==expected
    for k in (10,20,50):assert obj.select(context,pool,FeatureBundle(),k)==expected[:k]
    remainder=[r for r in pool if r['id'] not in expected[:10]]
    assert obj.select(context,remainder,FeatureBundle(),10)==expected[10:20]
    # Canonical API truncates to K even below distinct anchor count; no invented rule.
    assert select(expected,1)==expected[:1]


@pytest.mark.parametrize('variant',['empty','duplicate','missing_vector','nan','zero','wrong_dimension','short'])
def test_incompatible_inputs_fail_closed(variant):
    pool,mapping=fixture(5 if variant=='short' else 100);ctx=QueryContext('a','a','a')
    if variant=='empty':pool=[]
    if variant=='duplicate':pool[1]['id']=pool[0]['id']
    if variant=='missing_vector':mapping.pop(pool[0]['id'])
    if variant=='nan':mapping[pool[0]['id']][0]=np.nan
    if variant=='zero':mapping[pool[0]['id']][:]=0
    if variant=='wrong_dimension':mapping={d:np.ones(3) for d in mapping}
    with pytest.raises((ValueError,KeyError,EngineError)):
        obj=selector(mapping);obj.prepare(ctx,pool);obj.select(ctx,pool,FeatureBundle(),10)


def test_engine_alias_parity_trace_no_generation_or_duplicate_dispatch():
    pool,mapping=fixture()
    for strategy in ('ANCHOR','POOLADAPT_AGENTIC','PREFIX_AGENTIC'):
        obj=selector(mapping)
        result=AgentEngine(SyntheticRetriever(),adapter(),selector=obj if strategy!='PREFIX_AGENTIC' else None,
            config=EngineConfig(fixed_k=20,selection_rounds=10,policy_actions=24),record_kind='mock',capture_inspection=True).run('alpha',strategy)
        assert result.trace['trace_complete'] and validate_trace(result.trace)
        assert result.status=='abstained' and result.answer is None and result.assessment.status=='UNKNOWN'
        assert result.usage['logical_spent']==20 and result.usage['ce_attempts_dispatched']==20
        chosen=sum([r['document_ids'] for r in result.selection_history],[])
        assert len(chosen)==len(set(chosen))==20
        if strategy!='PREFIX_AGENTIC':assert chosen==list(obj.ordered[:20])
    a=AgentEngine(SyntheticRetriever(),adapter(),record_kind='mock').run('alpha','AUTO_STABILITY')
    b=AgentEngine(SyntheticRetriever(),adapter(),record_kind='mock').run('alpha','PREFIX_AGENTIC')
    assert a.selection_history==b.selection_history and a.candidates==b.candidates


@pytest.mark.parametrize('logical,physical',[(0,100),(5,100),(10,100),(20,100),(100,0),(100,5),(100,10)])
def test_both_budgets_and_unavailable_resources(logical,physical):
    pool,mapping=fixture()
    result=AgentEngine(SyntheticRetriever(),adapter(),selector=selector(mapping),record_kind='mock',
        config=EngineConfig(logical_ce_pairs=logical,ce_attempt_pairs=physical)).run('alpha','POOLADAPT_AGENTIC')
    assert result.usage['logical_spent']<=logical and result.usage['ce_attempts_dispatched']<=physical
    assert result.trace['trace_complete']


def test_score_reuse_repeated_request_and_resource_failure():
    pool,mapping=fixture(); cache=adapter()
    for attempt in (100,0):
        result=AgentEngine(SyntheticRetriever(),cache,selector=selector(mapping),record_kind='mock',
            config=EngineConfig(ce_attempt_pairs=attempt)).run('alpha','POOLADAPT_AGENTIC')
        assert result.usage['logical_spent']==20
        assert result.usage['ce_attempts_dispatched']==(20 if attempt else 0)
        assert result.usage['cache_hits']==(0 if attempt else 20)
    result=AgentEngine(SyntheticRetriever(),adapter(),record_kind='mock').run('alpha','ANCHOR')
    assert result.reason=='SELECTOR_UNAVAILABLE' and not result.usage['logical_spent']


def test_packaged_canonical_source_allowlist_without_importing_modal():
    root=Path(__file__).resolve().parents[3]
    tree=ast.parse((root/'improvement/improvement_3/cloud/modal_app.py').read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='source_files')
    module=ast.Module(body=[function],type_ignores=[]);env={'Path':Path}
    exec(compile(module,'packaging','exec'),env)
    paths=env['source_files'](root)
    assert all(p.is_file() for p in paths)
    assert root/'improvement/pooladapt_router/src/strategies.py' in paths
    assert root/'improvement/pooladapt_router/src/io.py' in paths


def test_config_frozen_before_results():
    root=Path(__file__).resolve().parents[3]
    config=json.loads((root/'results/improvement_3/f6/config.json').read_text())
    assert config['primary_family']['size']==12 and config['secondary_family']['size']==18
    assert config['statistics']['noninferiority_margin'] is None


def test_sequential_score_revelation_guards_future_reads():
    from ..evaluation.f6 import HistoricalScores
    pool,mapping=fixture()
    for r in pool:r.update(local_rrf_margin=None,rank_displacement=None)
    cache=HistoricalScores({r['id']:0. for r in pool},pool,'alpha')
    with pytest.raises(AssertionError,match='FUTURE_CE_SCORE_LEAK'):
        cache.shared.get(cache.pair_key('alpha',pool[0]))
    from ..adapters.retrieval import CachedPoolRetriever
    result=AgentEngine(CachedPoolRetriever(pool,.5),cache,record_kind='illustrative',config=EngineConfig(ce_attempt_pairs=0)).run('alpha','PREFIX_AGENTIC')
    assert result.usage['logical_spent']==20 and result.usage['ce_attempts_dispatched']==0
    assert len(set(cache.reads))==20 and result.usage['cache_hits']==20


def test_api_f6_endpoints_contracts_and_evidence(tmp_path):
    from fastapi.testclient import TestClient
    from .test_api import app_for,resources,post
    pool,mapping=fixture()
    from ..agent.evidence import ObservableEvidenceEvaluator
    resource=resources(retriever=SyntheticRetriever(),evaluator=ObservableEvidenceEvaluator())
    resource.retriever.dense=SimpleNamespace(document_ids=[r['id'] for r in pool],_document_embeddings=np.array([mapping[r['id']] for r in pool]))
    with TestClient(app_for(tmp_path,resource)) as client:
        entries=client.get('/strategies').json()['entries']
        assert all(next(r for r in entries if r['id']==name)['active'] for name in ('ANCHOR','PREFIX_AGENTIC','POOLADAPT_AGENTIC'))
        assert all(not next(r for r in entries if r['id']==name)['active'] for name in ('S2','S4'))
        for name in ('ANCHOR','PREFIX_AGENTIC','POOLADAPT_AGENTIC'):
            response=post(client,strategy_id=name)
            assert response.status_code==200,response.text
            result=response.json();assert result['status']=='abstained' and result['usage']['llm_calls']==0
            if name!='PREFIX_AGENTIC':assert result['models']['candidate_selector']['model_id']==FrozenAnchorSelector.version
            for path in ('health','metrics?strategy_id='+name+'&record_kind=mock','trace/'+result['request_id'],'inspection/'+result['request_id'],'requests?strategy_id='+name):
                assert client.get('/'+path).status_code==200,path
        for name in ('S0','ANCHOR'):
            response=post(client,strategy_id=name,fixed_k=20)
            assert response.status_code==200 and response.json()['usage']['logical_spent']==20
        assert post(client,strategy_id='AUTO',fixed_k=20).status_code==422
        assert post(client,strategy_id='POOLADAPT_AGENTIC',fixed_k=20).status_code==422


def test_statistical_helper_reproducible_and_holm():
    from improvement.pooladapt_router.fiqa.f5_analysis import paired
    from improvement.pooladapt_router.src.router_statistics import holm
    x=np.array([.1,0.,-.01,.05,0.])
    assert paired(x)==paired(x)
    assert np.allclose(holm([.001,.03,.4]),[.003,.06,.4])


def test_archive_interoperability_and_pre_consolidation_source():
    import zipfile,hashlib
    root=Path(__file__).resolve().parents[3]
    with zipfile.ZipFile(root/'results/improvement_3/f6/provenance_sources.zip') as z:
        assert z.testzip() is None
        data=z.read('improvement/improvement_3/evaluation/auto_replay.py')
        assert hashlib.sha256(data).hexdigest() in z.read('RESTORE.txt').decode()
        assert 'class ReplayRetriever' in data.decode()


@pytest.mark.parametrize('failure', [None, 'tampered', 'existing', 'traversal'])
def test_maintenance_history_verifies_before_restoring(tmp_path, monkeypatch, failure):
    import hashlib
    import zipfile
    from ..tools import f6_maintenance
    monkeypatch.setattr(f6_maintenance, 'ROOT', tmp_path)
    name = 'results/improvement_3/ag5/old_report.md'
    if failure == 'traversal':
        name = 'results/improvement_3/ag5/../outside.md'
    payload = b'unique historical negative finding'
    manifest = {'format': 'pooladapt-maintenance-history-v1', 'archived': {
        name: {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}}}
    archive = tmp_path/'results/improvement_3/archive/ag5_history.zip'
    archive.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive, 'x') as handle:
        handle.writestr('cleanup_manifest.json', json.dumps(manifest))
        handle.writestr(name, b'tampered' if failure == 'tampered' else payload)
    target = tmp_path/name
    if failure == 'existing':
        target.parent.mkdir(parents=True)
        target.write_bytes(b'preserve this newer work')
    if failure:
        with pytest.raises(ValueError):
            f6_maintenance.history(restore=True)
        if failure == 'existing':
            assert target.read_bytes() == b'preserve this newer work'
        else:
            assert not target.exists()
    else:
        assert f6_maintenance.history() == {'verified_members': 1, 'restored': 0}
        assert not target.exists()
        assert f6_maintenance.history(restore=True) == {'verified_members': 1, 'restored': 1}
        assert target.read_bytes() == payload
        assert f6_maintenance.history(restore=True) == {'verified_members': 1, 'restored': 0}


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('failure', [None, 'changed_archive', 'existing'])
def test_recover_transport_members_without_running_research(tmp_path, monkeypatch, nested, failure):
    import hashlib
    import io
    import zipfile
    from ..tools import f6_maintenance as maintenance
    monkeypatch.setattr(maintenance, 'ROOT', tmp_path)
    payload = b'opaque fictional checkpoint bytes'
    source = tmp_path/'results/improvement_3/retained.bin'
    source.parent.mkdir(parents=True)
    if nested:
        part = io.BytesIO()
        with zipfile.ZipFile(part, 'w') as handle:
            handle.writestr('checkpoint.txt', payload)
    with zipfile.ZipFile(source, 'w') as handle:
        handle.writestr('parts/batch.bin' if nested else 'checkpoint.txt', part.getvalue() if nested else payload)
    target = 'results/improvement_3/old/checkpoint.txt'
    item = {'archive': source.relative_to(tmp_path).as_posix(),
            'archive_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'member': 'checkpoint.txt', 'group': 'fixture', 'bytes': len(payload),
            'sha256': hashlib.sha256(payload).hexdigest()}
    if nested:
        item['part'] = 'parts/batch.bin'
    archive = tmp_path/'results/improvement_3/archive/ag5_history.zip'
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, 'w') as handle:
        handle.writestr('cleanup_manifest.json', json.dumps({'recoverable': {target: item}}))
    if failure == 'changed_archive':
        source.write_bytes(b'corrupt transport')
    if failure == 'existing':
        (tmp_path/target).parent.mkdir()
        (tmp_path/target).write_bytes(b'preserve newer work')
    if failure:
        with pytest.raises(ValueError):
            maintenance.recover(group='fixture', restore=True)
        if failure == 'existing':
            assert (tmp_path/target).read_bytes() == b'preserve newer work'
        else:
            assert not (tmp_path/target).exists()
    else:
        assert maintenance.recover(group='fixture') == {'verified_members': 1, 'missing': 1, 'restored': 0}
        assert not (tmp_path/target).exists()
        assert maintenance.recover(group='fixture', restore=True)['restored'] == 1
        assert (tmp_path/target).read_bytes() == payload
        assert maintenance.recover(group='fixture', restore=True)['restored'] == 0
