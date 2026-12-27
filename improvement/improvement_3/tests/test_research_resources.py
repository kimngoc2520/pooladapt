"""AG5.3A authored corpus/cache fixtures only; no real models or evaluation data."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict,replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ..api.app import create_app
from ..api.dependencies import ResourceRegistry
from ..api.research_inventory import ce_namespace_only
from ..api.research_resources import (NORMALIZATION,TEXT_CONSTRUCTION,ResearchSpec,ResourceError,
    corpus_only,file_hash,identity,scifact_factory,fiqa_factory,verified_inputs)
from ..api.research_resources import create_research_registry
from .test_api import resources


@pytest.mark.parametrize('revision_key', ['revision', 'local_snapshot_directory_revision'])
@pytest.mark.parametrize('weights', [
    {'model.safetensors': 'safe', 'pytorch_model.bin': 'bin'},
    {'pytorch_model.bin': 'bin'},
])
def test_loaded_model_reference_preserves_both_identity_contracts(revision_key, weights):
    from ..api.local_resources import loaded_model_reference
    model = {'model_id': 'fictional/model', revision_key: 'pinned', 'files': weights}
    assert loaded_model_reference(model) == {
        'model_id': 'fictional/model', 'revision': 'pinned',
        'weights_sha256': weights.get('model.safetensors', 'bin'),
        'identity_status': 'verified_loaded', 'feature_schema_id': None,
    }
    assert model == {'model_id': 'fictional/model', revision_key: 'pinned', 'files': weights}


def fixture(tmp_path: Path, dataset: str = 'scifact'):
    """Create tiny pinned corpus/model/cache files; fake weights are never loaded."""
    corpus=tmp_path/'data'/dataset/'corpus.jsonl';corpus.parent.mkdir(parents=True)
    corpus.write_text('\n'.join(json.dumps({'_id':f'n{i}','title':'Invented','text':text})
        for i,text in enumerate(('Amber flowers need water.','')))+'\n',encoding='utf-8')
    info,ids,_=corpus_only(corpus)
    models=[]
    for name in ('dense','ce'):
        directory=tmp_path/'models'/name;directory.mkdir(parents=True)
        (directory/'model.safetensors').write_bytes(b'FIXTURE_NOT_REAL_WEIGHTS')
        models.append({'model_id':'fictional/'+name,'local_snapshot':str(directory),
                       'revision':name,'files':{'model.safetensors':file_hash(directory/'model.safetensors')}})
    cache=tmp_path/'cache';cache.mkdir()
    vectors=np.zeros((2,384),dtype=np.float32);vectors[:,0]=1
    np.save(cache/'embeddings.npy',vectors)
    (cache/'document_ids.json').write_text(json.dumps(ids))
    contract={'dataset':dataset,'corpus_sha256':info['sha256'],'document_order_sha256':info['document_order_sha256'],
        'rows':2,'dtype':'float32','max_seq_length':256,'text_construction':TEXT_CONSTRUCTION,'normalization':NORMALIZATION,
        'model':{'model_id':models[0]['model_id'],'local_snapshot_directory_revision':'dense','files':models[0]['files']}}
    metadata={'contract':contract,'status':'COMPLETE','completed_rows':2,'shape':[2,384],
        'embedding_sha256':file_hash(cache/'embeddings.npy'),'document_ids_sha256':file_hash(cache/'document_ids.json')}
    (cache/'metadata.json').write_text(json.dumps(metadata))
    spec=ResearchSpec(dataset,tmp_path,corpus,info['sha256'],info['document_order_sha256'],2,cache,
        models[0],models[1],tuple(Path(m['local_snapshot']) for m in models),minimum_runtime_free_bytes=0)
    bm25=SimpleNamespace(document_ids=ids)
    bm25_contract={'corpus_sha256':spec.corpus_sha256,'document_order_sha256':spec.document_order_sha256,
        'engine':'rank_bm25.BM25Okapi','tokenizer':'lowercase \\w+','text_construction':TEXT_CONSTRUCTION,
        'k1':1.5,'b':0.75,'epsilon':0.25}
    return spec,bm25,bm25_contract


@pytest.mark.parametrize('dataset',['scifact','fiqa'])
def test_corpus_only_cache_and_factory_lifecycle(tmp_path,dataset):
    spec,bm25,contract=fixture(tmp_path,dataset);calls=[]
    # Forbidden sibling files cannot be parsed and must never be opened.
    (spec.corpus_path.parent/'queries.jsonl').write_bytes(b'FORBIDDEN_QUERY')
    (spec.corpus_path.parent/'qrels').mkdir()
    (spec.corpus_path.parent/'qrels/test.tsv').write_bytes(b'FORBIDDEN_TEST')
    before={p:file_hash(p) for p in tmp_path.rglob('*') if p.is_file()}
    def loader(current,corpus,index,vectors):
        calls.append(1)
        assert list(corpus)==['n0','n1'] and corpus['n1']['text']==''
        assert not vectors.flags.writeable and index is bm25
        return resources()
    factory=(scifact_factory if dataset=='scifact' else fiqa_factory)(
        spec,bm25=bm25,bm25_contract=contract,model_loader=loader)
    registry=ResourceRegistry();registry.register(dataset,factory)
    assert not calls and not registry.corpora
    assert registry.resource_readiness()[dataset]['state']=='registered'
    assert registry.initialize(dataset) is registry.initialize(dataset) and len(calls)==1
    assert factory.readiness()['initialized'] and not factory.readiness()['operational']
    assert not registry.activate(dataset,lambda _:False) and not registry.corpora
    assert registry.activate(dataset,lambda _:True)
    assert factory.readiness()['operational'] and dataset in registry.corpora
    assert all(file_hash(p)==digest for p,digest in before.items())
    registry.close();assert not registry.corpora and factory.resource is None


@pytest.mark.parametrize('change,code',[
    ('ids','DENSE_IDS_OR_COMPLETENESS_INCOMPATIBLE'),('partial','DENSE_IDS_OR_COMPLETENESS_INCOMPATIBLE'),
    ('dataset','DENSE_CONTRACT_INCOMPATIBLE'),('normalization','DENSE_CONTRACT_INCOMPATIBLE'),
    ('preprocessing','DENSE_CONTRACT_INCOMPATIBLE'),('revision','DENSE_MODEL_INCOMPATIBLE'),
    ('hash','DENSE_FILE_HASH_INCOMPATIBLE'),('shape','DENSE_LAYOUT_INCOMPATIBLE'),
    ('dtype','DENSE_LAYOUT_INCOMPATIBLE'),('nonfinite','DENSE_NORMALIZATION_INCOMPATIBLE'),
    ('norm','DENSE_NORMALIZATION_INCOMPATIBLE'),('weights','MODEL_FILE_INCOMPATIBLE'),
])
def test_incompatible_inputs_fail_closed(tmp_path,change,code):
    spec,_,_=fixture(tmp_path);cache=spec.dense_cache;m=json.loads((cache/'metadata.json').read_text())
    if change=='ids':(cache/'document_ids.json').write_text(json.dumps(['n1','n0']))
    elif change=='partial':m['status']='INCOMPLETE'
    elif change=='dataset':m['contract']['dataset']='fiqa'
    elif change=='normalization':m['contract']['normalization']='unknown'
    elif change=='preprocessing':m['contract']['text_construction']='stripped'
    elif change=='revision':m['contract']['model']['local_snapshot_directory_revision']='foreign'
    elif change=='hash':m['embedding_sha256']='0'*64
    elif change=='weights':(Path(spec.dense_model['local_snapshot'])/'model.safetensors').write_bytes(b'wrong')
    else:
        values=np.load(cache/'embeddings.npy').copy()
        if change=='shape':values=values[:,:2]
        elif change=='dtype':values=values.astype(np.float64)
        elif change=='nonfinite':values[0,0]=np.nan
        elif change=='norm':values[0,0]=2
        np.save(cache/'embeddings.npy',values);m['embedding_sha256']=file_hash(cache/'embeddings.npy')
    (cache/'metadata.json').write_text(json.dumps(m))
    with pytest.raises(ResourceError,match=code):verified_inputs(spec)


def test_missing_inputs_no_repair_or_implicit_model_loader(tmp_path):
    spec,_,_=fixture(tmp_path);factory=scifact_factory(spec)
    with pytest.raises(ResourceError,match='BM25_RESOURCE_UNAVAILABLE'):factory.initialize()
    assert factory.state=='unavailable'
    with pytest.raises(ResourceError,match='BM25_RESOURCE_UNAVAILABLE'):factory.initialize()
    with pytest.raises(ResourceError,match='DENSE_CACHE_UNAVAILABLE'):verified_inputs(replace(spec,dense_cache=None))
    (spec.dense_cache/'embeddings.npy').unlink()
    with pytest.raises(ResourceError,match='DENSE_CACHE_UNAVAILABLE'):verified_inputs(spec)
    assert not (spec.dense_cache/'embeddings.npy').exists()


def test_corpus_identity_ids_schema_and_query_paths_rejected(tmp_path):
    spec,_,_=fixture(tmp_path)
    with pytest.raises(ResourceError,match='CORPUS_IDENTITY_INCOMPATIBLE'):
        verified_inputs(replace(spec,corpus_sha256='0'*64))
    with pytest.raises(ResourceError,match='CORPUS_PATH_NOT_APPROVED'):
        replace(spec,corpus_path=spec.corpus_path.parent/'queries.jsonl')
    with pytest.raises(ResourceError,match='RESOURCE_PATH_OUTSIDE_APPROVED_ROOT'):
        replace(spec,corpus_path=tmp_path.parent/'another-worktree/data/scifact/corpus.jsonl')
    spec.corpus_path.write_text('{"_id":"a","text":"x"}\n{"_id":"a","text":"y"}\n')
    with pytest.raises(ResourceError,match='CORPUS_SCHEMA_OR_IDS_INVALID'):corpus_only(spec.corpus_path)


def test_wrong_factory_and_bm25_identity_rejected(tmp_path):
    spec,bm25,contract=fixture(tmp_path)
    with pytest.raises(ResourceError,match='WRONG_CORPUS_FACTORY'):fiqa_factory(spec)
    factory=scifact_factory(spec,bm25=bm25,bm25_contract={},model_loader=lambda *args:resources())
    with pytest.raises(ResourceError,match='BM25_CONTRACT_INCOMPATIBLE'):factory.initialize()
    bm25.document_ids.reverse()
    factory=scifact_factory(spec,bm25=bm25,bm25_contract=contract,model_loader=lambda *args:resources())
    with pytest.raises(ResourceError,match='BM25_CORPUS_ORDER_INCOMPATIBLE'):factory.initialize()


def test_no_model_load_without_explicit_owner_callback(tmp_path):
    spec,bm25,contract=fixture(tmp_path)
    with pytest.raises(ResourceError,match='MODEL_LOADING_NOT_AUTHORIZED'):
        scifact_factory(spec,bm25=bm25,bm25_contract=contract).initialize()


def test_low_memory_rejected_before_loading_models(tmp_path,monkeypatch):
    from ..api import research_resources as module
    spec,bm25,contract=fixture(tmp_path);calls=[]
    monkeypatch.setattr(module,'available_memory_bytes',lambda:0)
    factory=scifact_factory(replace(spec,minimum_runtime_free_bytes=1),bm25=bm25,
        bm25_contract=contract,model_loader=lambda *args:calls.append(1))
    with pytest.raises(ResourceError,match='RESOURCE_MEMORY_UNAVAILABLE'):factory.initialize()
    assert not calls


def test_single_flight_covers_initialization_and_queries(tmp_path):
    spec,bm25,contract=fixture(tmp_path);registry=ResourceRegistry()
    registry.register('scifact',scifact_factory(spec,bm25=bm25,bm25_contract=contract,model_loader=lambda *args:resources()))
    registry.admission.acquire()
    try:
        with pytest.raises(ValueError,match='ADMISSION_LIMIT'):registry.initialize('scifact')
    finally:registry.admission.release()
    registry.initialize('scifact');registry.activate('scifact',lambda _:True)
    with TestClient(create_app(lambda:registry,storage_path=tmp_path/'owned/traces.sqlite3')) as client:
        registry.admission.acquire()
        try:
            response=client.post('/query',json={'query':'Authored fixture question','corpus_id':'scifact'})
            assert response.status_code==503 and response.json()['detail']=='ADMISSION_LIMIT'
        finally:registry.admission.release()


def test_health_and_strategy_admission_without_initialization(tmp_path):
    spec,_,_=fixture(tmp_path);factory=scifact_factory(spec);registry=ResourceRegistry();registry.register('scifact',factory)
    with TestClient(create_app(lambda:registry,storage_path=tmp_path/'owned/traces.sqlite3')) as client:
        health=client.get('/health').json();assert health['registered_corpora']==['scifact'] and not health['readiness']
        assert health['resource_readiness']['scifact']['state']=='registered'
        assert 'BM25_RESOURCE_UNAVAILABLE' in health['resource_readiness']['scifact']['reason_codes']
        assert all(not row['active'] for row in client.get('/strategies').json()['entries'])
        assert client.post('/query',json={'query':'Authored fixture question','corpus_id':'scifact'}).status_code==409
        assert factory.state=='registered' and factory.resource is None


def test_operational_s0_s1_s3_only_and_shared_store_protection(tmp_path):
    spec,bm25,contract=fixture(tmp_path);registry=ResourceRegistry()
    registry.register('scifact',scifact_factory(spec,bm25=bm25,bm25_contract=contract,model_loader=lambda *args:resources()))
    registry.initialize('scifact');registry.activate('scifact',lambda _:True)
    with TestClient(create_app(lambda:registry,storage_path=tmp_path/'owned/trace.sqlite3')) as client:
        entries=client.get('/strategies').json()['entries']
        assert [x['id'] for x in entries if x['active']]==['S0','S1','S3','AUTO','AUTO_STABILITY','PREFIX_AGENTIC']
        response=client.post('/query',json={'query':'Authored fixture question','corpus_id':'scifact','strategy_id':'S2'})
        assert response.status_code==409 and response.json()['detail']=='SELECTOR_UNAVAILABLE'
    registry=ResourceRegistry();registry.register('scifact',scifact_factory(spec))
    with pytest.raises(ValueError):
        with TestClient(create_app(lambda:registry,storage_path=spec.dense_cache/'owned.sqlite3')):pass
    assert not (spec.dense_cache/'owned.sqlite3').exists()


def test_ce_metadata_only_and_malicious_view_denied(tmp_path):
    path=tmp_path/'cache.sqlite3'
    with sqlite3.connect(path) as c:
        c.execute('CREATE TABLE metadata (id INTEGER PRIMARY KEY,value TEXT)')
        c.execute('INSERT INTO metadata VALUES (1,?)',(json.dumps({'dataset':'fiqa','scope':'fixture'}),))
        c.execute('CREATE TABLE scores (id INTEGER,value TEXT)')
        c.execute('INSERT INTO scores VALUES (1,?)',('FORBIDDEN_EVALUATION_SCORE',))
    before=file_hash(path)
    assert ce_namespace_only(path)=={'dataset':'fiqa','scope':'fixture'} and file_hash(path)==before
    with sqlite3.connect(path) as c:
        c.execute('DROP TABLE metadata');c.execute('CREATE VIEW metadata AS SELECT id,value FROM scores')
    with pytest.raises(sqlite3.DatabaseError):ce_namespace_only(path)


def test_registration_config_is_lazy_and_workspace_scoped(tmp_path):
    spec,_,_=fixture(tmp_path);entry=asdict(spec);entry.pop('workspace')
    entry.update(corpus_path=str(spec.corpus_path),dense_cache=str(spec.dense_cache),
                 model_roots=[str(p) for p in spec.model_roots])
    config=tmp_path/'registry.json';config.write_text(json.dumps({'workspace':str(tmp_path),'corpora':[entry]}))
    registry=create_research_registry(config,expected_workspace=tmp_path)
    assert not registry.corpora and registry.resource_readiness()['scifact']['state']=='registered'
    entry['corpus_path']=str(tmp_path.parent/'another-worktree/data/scifact/corpus.jsonl')
    config.write_text(json.dumps({'workspace':str(tmp_path),'corpora':[entry]}))
    with pytest.raises(ResourceError,match='RESOURCE_PATH_OUTSIDE_APPROVED_ROOT'):
        create_research_registry(config,expected_workspace=tmp_path)
    config.write_text(json.dumps({'workspace':str(tmp_path.parent/'another-worktree'),'corpora':[]}))
    with pytest.raises(ResourceError,match='REGISTRY_WORKSPACE_INCOMPATIBLE'):
        create_research_registry(config,expected_workspace=tmp_path)
