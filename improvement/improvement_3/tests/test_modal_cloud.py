"""Lightweight cloud boundaries; no SDK network, actual model or corpus loading."""
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ..cloud.gpu import BoundedGPU
from ..cloud import preflight
from ..cloud.transfer import safe_target, verify


def fake_model(*, fail=False, device='cuda:0'):
    calls=[]
    def predict(batch, **kwargs):
        calls.append(list(batch))
        if fail:
            raise RuntimeError('FICTIONAL_OOM')
        return np.array([float(pair[0]) for pair in batch])
    return SimpleNamespace(device=device, parameters=lambda: iter([]), predict=predict,
        encode=lambda values, **kwargs: np.ones((len(values),384),dtype=np.float32), calls=calls)


def torch_fixture():
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, synchronize=lambda: None),
                           inference_mode=nullcontext)


def test_gpu_pre_dispatch_splitting_preserves_pair_order_and_actual_attempts():
    model=fake_model(); gpu=BoundedGPU(model,'cross_encoder',torch_fixture(),batch_size=3)
    values=gpu.predict([(str(i),'fictional') for i in range(8)])
    assert list(values)==list(range(8))
    assert [len(c) for c in model.calls]==[3,3,2]
    assert sum(e['attempted'] for e in gpu.events)==8
    assert sum(e['successful'] for e in gpu.events)==8
    assert all(not e['retry'] for e in gpu.events)


def test_gpu_failure_is_uncertain_without_retry_or_cpu_fallback():
    model=fake_model(fail=True); gpu=BoundedGPU(model,'cross_encoder',torch_fixture(),batch_size=2)
    with pytest.raises(RuntimeError,match='GPU_INFERENCE_FAILED'):
        gpu.predict([('1','fictional')]*5)
    assert len(model.calls)==1
    assert gpu.events[0]['uncertain']==2 and gpu.events[0]['successful']==0
    with pytest.raises(ValueError,match='CUDA_REQUIRED'):
        BoundedGPU(fake_model(device='cpu'),'cross_encoder',torch_fixture())


def test_embedding_wrapper_rejects_corpus_generation():
    gpu=BoundedGPU(fake_model(),'embedding',torch_fixture())
    assert gpu.encode(['independently authored demo']).shape==(1,384)
    with pytest.raises(ValueError,match='QUERY_ONLY_EMBEDDING'):
        gpu.encode(['one','two'])


@pytest.mark.parametrize('member',['../secret','/secret','C:/secret',r'data\secret'])
def test_transfer_rejects_unapproved_path_syntax(member):
    with pytest.raises(ValueError):
        safe_target(member)


def test_transfer_checks_hashes_and_exact_member_set(tmp_path):
    import hashlib
    data=b'fictional corpus only';(tmp_path/'corpus.jsonl').write_bytes(data)
    manifest={'format':'pooladapt-modal-resources-v1','files':{'corpus.jsonl':{
        'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}}}
    (tmp_path/'transfer_manifest.json').write_text(json.dumps(manifest))
    assert verify(tmp_path)==manifest
    (tmp_path/'queries.jsonl').write_text('FICTIONAL_UNAPPROVED_MEMBER')
    with pytest.raises(ValueError,match='TRANSFER_MEMBER_SET_INVALID'):
        verify(tmp_path)
    (tmp_path/'queries.jsonl').unlink()
    (tmp_path/'corpus.jsonl').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='TRANSFER_HASH_FAILED'):
        verify(tmp_path)


def test_billing_gate_missing_stale_wrong_target_and_low_balance(tmp_path,monkeypatch):
    path=tmp_path/'billing.json';monkeypatch.setattr(preflight,'RECEIPT',path)
    with pytest.raises(ValueError,match='BILLING_CREDITS'):
        preflight.require_billing_receipt()
    good={'app':'pooladapt-api','environment':'main','workspace':'mth1805','billing_available':True,
          'available_credit_usd':2,'estimated_total_usd':0.5,'verified_at':datetime.now(timezone.utc).isoformat()}
    for change in ({'available_credit_usd':1},{'environment':'production'},{'app':'ai-tutor'},
                   {'estimated_total_usd':2.1},{'verified_at':'2020-01-01T00:00:00+00:00'}):
        path.write_text(json.dumps({**good,**change}))
        with pytest.raises(ValueError):preflight.require_billing_receipt()
    path.write_text(json.dumps(good));assert preflight.require_billing_receipt()==good


def test_strategy_closure_metadata_and_local_host_boundary(tmp_path):
    from fastapi.testclient import TestClient
    from ..api.app import create_app
    with TestClient(create_app(storage_path=tmp_path/'traces.sqlite3')) as client:
        s=client.get('/strategies').json()
        assert s['research_decision']['ag5_2']=='NOT_AUTHORIZED'
        assert all(not row['active'] for row in s['entries'] if row['id'] in ('S2','S4'))
        assert client.get('/health',headers={'host':'evil.invalid'}).status_code==400


def test_cloud_boundary_commits_dispatch_without_query_content(tmp_path,monkeypatch):
    import sys
    from fastapi.testclient import TestClient
    from ..cloud import runtime
    from .test_research_resources import fixture
    spec,_,_=fixture(tmp_path/'source')
    monkeypatch.setattr(runtime,'cloud_specs',lambda path:{'scifact':spec})
    monkeypatch.setitem(sys.modules,'fcntl',SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *args:None))
    commits=[]
    app=runtime.create_cloud_app(tmp_path/'source',tmp_path/'runtime',lambda:commits.append(1))
    with TestClient(app) as client:
        assert client.get('/health').json()['readiness'] is False
        owner=app.state.cloud_owner
        assert client.post('/cloud/initialize/scifact').status_code==403
        owner.live_budget=SimpleNamespace(reserve=lambda *args, **kwargs:None)
        monkeypatch.setattr(owner,'ready',lambda dataset: (_ for _ in ()).throw(ValueError('FICTIONAL_FAILURE')))
        response=client.post('/cloud/ready/scifact')
        assert response.status_code==503
        assert response.json()['detail']=='CLOUD_INITIALIZATION_UNAVAILABLE'
        ledger=(tmp_path/'runtime/dispatch.jsonl').read_text()
        assert 'attempt_started' in ledger and 'attempt_completed' in ledger
        assert 'FICTIONAL_FAILURE' not in ledger
        assert len(commits)>=2


def test_live_receipt_image_configuration_precedes_deferred_source_mounts():
    """Regression: Modal rejects image build steps after deferred add_local_file.

    Inspect the live receipt branch as well as the default deployment path;
    no image build, network, Secret lookup or GPU is performed.
    """
    import ast
    from pathlib import Path
    source=Path(__file__).parents[1]/'cloud/modal_app.py'
    tree=ast.parse(source.read_text())
    receipt=next(i for i,node in enumerate(tree.body) if isinstance(node,ast.If)
        and 'POOLADAPT_LIVE_APPROVAL_JSON' in ast.unparse(node.test))
    mounts=next(i for i,node in enumerate(tree.body) if isinstance(node,ast.For)
        and 'image.add_local_file' in ast.unparse(node))
    assert receipt<mounts, 'Approved receipt adds an image.env build step; mounts must be last'
