"""Offline synthetic contract tests; no real corpus/TEST queries, models or GPU."""
from __future__ import annotations
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import zipfile
import pytest
from ..kaggle.portable import raw,sha,write,unpack,approval
from ..kaggle.package import release,zip_files,sources
from ..kaggle.notebook import notebook
from ..kaggle.runtime import export,restore
from ..kaggle.results import records,studio_candidate
from ..evaluation.runner import run_batch
from ..evaluation.worker import EngineWorker
from ..evaluation.final_protocol import configuration
from ..evaluation.final_analysis import aggregate_final
from .test_api import resources


def manifest() -> dict:
    return dict(protocol_sha256=sha(Path('improvement/improvement_3/configs/ag5_5_execution.json')),
        amendment_sha256='a'*64,cohort_manifest_sha256='c'*64,source_identity='s'*64,
        models={},files={'resources/registration.json':dict(sha256='r'*64,bytes=0)})


def receipt(m: dict,action: str) -> dict:
    return dict(approved=True,owner='synthetic-fixture-owner',approved_at=datetime.now(timezone.utc).isoformat(),
        platform='kaggle',dataset='scifact',split='TEST',protocol_approved=True,platform_amendment_approved=True,
        **{k:m[k] for k in ('protocol_sha256','amendment_sha256','cohort_manifest_sha256','source_identity')},
        input_manifest_sha256=hashlib.sha256(raw(m)).hexdigest(),external_generation=False,fiqa_authorized=False,
        action=action,private_dataset=True,private_notebook=True,internet_disabled=True,frozen_test_release=True,
        query_transfer_authorized=True,kaggle_gpu_execution_authorized=True,batch_indices=[0],max_session_seconds=600,
        local_qrels_evaluation_authorized=True)


def test_gate_refuses_transfer_before_any_protected_source_read(tmp_path):
    m=tmp_path/'manifest.json';r=tmp_path/'unapproved.json';write(m,manifest());write(r,{})
    with pytest.raises(ValueError,match='APPROVAL_REQUIRED'):release(m,r,tmp_path/'not-created')
    assert not (tmp_path/'not-created').exists()


def test_owner_receipts_are_fresh_and_action_specific():
    m=manifest();r=receipt(m,'gpu_session');approval(r,m,'gpu_session')
    for change in (dict(private_dataset=False),dict(protocol_approved=False),dict(frozen_test_release=False),
                   dict(approved_at=(datetime.now(timezone.utc)-timedelta(hours=2)).isoformat()),dict(batch_indices=[0,0])):
        with pytest.raises(ValueError,match='APPROVAL_REQUIRED'):approval(r|change,m,'gpu_session')
    with pytest.raises(ValueError):approval(r,m,'private_transfer')


def test_zip_exact_hashes_and_traversal_rejection(tmp_path):
    source=tmp_path/'file';source.write_bytes(b'authored fixture')
    m=dict(files={'safe.txt':dict(bytes=source.stat().st_size,sha256=sha(source))})
    archive=tmp_path/'bundle.zip';zip_files(archive,{'safe.txt':source},m,'input_manifest.json')
    unpack(archive,tmp_path/'ok',sha(archive),'input_manifest.json')
    with pytest.raises(ValueError,match='SHA256'):unpack(archive,tmp_path/'bad','0'*64,'input_manifest.json')
    other=tmp_path/'traversal.zip'
    with zipfile.ZipFile(other,'w') as z:
        z.writestr('../escape',b'x');z.writestr('input_manifest.json',raw(dict(files={'../escape':dict(bytes=1,sha256=hashlib.sha256(b'x').hexdigest())})))
    with pytest.raises(ValueError,match='UNSAFE'):unpack(other,tmp_path/'escape',sha(other),'input_manifest.json')


def test_checkpoint_resume_export_import_and_trace_accounting(tmp_path,monkeypatch):
    m=manifest();checkpoint=tmp_path/'checkpoint'
    local=tmp_path/'local';cohort=local/'cohort'
    ids=['authored']+[f'fixture-{i:03d}' for i in range(299)]
    write(cohort/'eligible_query_ids.json',ids)
    m['eligible_ids_sha256']=sha(cohort/'eligible_query_ids.json')
    identity={k:m[k] for k in ('protocol_sha256','amendment_sha256','cohort_manifest_sha256','source_identity')}
    identity['input_manifest_sha256']=hashlib.sha256(raw(m)).hexdigest()
    identity['cases_sha256']='e'*64
    write(checkpoint/'checkpoint_identity.json',identity)
    write(checkpoint/('session-'+'a'*64+'.started.json'),{})
    write(checkpoint/('session-'+'a'*64+'.completed.json'),dict(status='CLEAN_CHECKPOINT'))
    resource=resources();worker=EngineWorker(resource,configuration(),capture_trace=True)
    cases=[dict(query_id='authored',query='alpha authored synthetic question')]
    batch_identity=dict(platform='kaggle',checkpoint_identity_sha256=hashlib.sha256(raw(identity)).hexdigest(),
        source_sha256=m['source_identity'],resource_sha256='r'*64,input_sha256=hashlib.sha256(raw(cases)).hexdigest())
    rows=run_batch(cases,worker,checkpoint/'batch-00',dataset='scifact',split='TEST',identity=batch_identity,final_protocol=True)
    assert len(rows)==30 and all(r.engine_trace is not None for r in rows)
    ledger=checkpoint/'batch-00/trials.jsonl';before=ledger.read_bytes()
    run_batch(cases,worker,checkpoint/'batch-00',dataset='scifact',split='TEST',identity=batch_identity,final_protocol=True)
    assert ledger.read_bytes()==before
    archive=tmp_path/'output.zip';export(checkpoint,archive)
    restored=tmp_path/'restored';restore(archive,restored,sha(archive),m)
    assert (restored/'batch-00/trials.jsonl').read_bytes()==before
    docs={f'synthetic-doc-{i:03d}' for i in range(100)}
    compact,metrics,matched=records(restored,m,['authored'],docs,{'authored':{'synthetic-doc-000':1.}})
    assert len(compact)==30 and all(r.engine_trace is None and r.ranking==[] for r in compact)
    assert len(matched)==18 and all(r['same_top10'] for r in matched)
    aggregate=aggregate_final(compact,None,quality_records=metrics)
    candidate=studio_candidate(aggregate,m,'f'*64,dict(gpu='Tesla T4'))
    serialized=json.dumps(candidate)
    assert 'authored synthetic question' not in serialized and 'synthetic-doc-' not in serialized
    assert 'authored' not in serialized and candidate['no_query_or_document_ids'] is True
    assert all(r['provenance']['approval_status']=='pending_owner_review' for r in candidate['items'])
    # Exercise the public importer/evaluator end to end using ONLY authored qrels.
    from ..kaggle import package as package_module
    from ..kaggle.results import import_results
    import psutil
    from types import SimpleNamespace
    qrels=local/'data/scifact/qrels/test.tsv';qrels.parent.mkdir(parents=True)
    qrels.write_text('query-id\tcorpus-id\tscore\nauthored\tsynthetic-doc-000\t1\n')
    write(local/'results/improvement_3/ag5/resources/scifact_dense_gpu_v1/document_ids.json',sorted(docs))
    write(cohort/'cohort_manifest.json',dict(source_sha256={'data/scifact/qrels/test.tsv':sha(qrels)}))
    # Bind the fixture cohort, then rebind the fixture output identities exactly.
    m['cohort_manifest_sha256']=sha(cohort/'cohort_manifest.json')
    identity['cohort_manifest_sha256']=m['cohort_manifest_sha256']
    identity['input_manifest_sha256']=hashlib.sha256(raw(m)).hexdigest()
    (restored/'checkpoint_identity.json').write_bytes(raw(identity))
    meta=read_meta=json.loads((restored/'batch-00/manifest.json').read_text())
    meta['checkpoint_identity_sha256']=hashlib.sha256(raw(identity)).hexdigest()
    (restored/'batch-00/manifest.json').write_bytes(raw(meta))
    import_archive=tmp_path/'import.zip';export(restored,import_archive)
    local_manifest=tmp_path/'local_manifest.json';write(local_manifest,m)
    approved=receipt(m,'local_evaluation')|dict(cases_sha256='e'*64,output_archive_sha256=sha(import_archive))
    approved_path=tmp_path/'local_evaluation.receipt.json';write(approved_path,approved)
    monkeypatch.setattr(package_module,'ROOT',local);monkeypatch.setattr(package_module,'COHORT',cohort)
    monkeypatch.setattr(psutil,'virtual_memory',lambda:SimpleNamespace(available=2*1024**3))
    result=import_results(import_archive,import_archive.with_suffix('.sha256.json'),local_manifest,approved_path,tmp_path/'evaluated')
    assert result['status']=='INCOMPLETE' and result['completed_trials']==30
    assert not result['studio_candidate_created']
    # Tampered usage cannot pass the trace/usage integrity contract.
    events=[json.loads(line) for line in ledger.read_text().splitlines()]
    next(e for e in events if e['state']=='completed')['trial']['usage']['logical_spent']+=1
    ledger.write_text(''.join(json.dumps(e)+'\n' for e in events))
    # Use the original identity-bound manifest for the separate tampering check.
    original=m|dict(cohort_manifest_sha256='c'*64)
    with pytest.raises(ValueError,match='USAGE_MISMATCH'):records(checkpoint,original,['authored'],docs)


def test_unknown_dispatch_still_blocks_existing_runner(tmp_path):
    class Interrupted:
        def execute(self,*args,**kwargs):raise KeyboardInterrupt()
    args=dict(dataset='synthetic',split='synthetic',identity={},final_protocol=True)
    with pytest.raises(KeyboardInterrupt):run_batch([dict(query_id='fixture',query='synthetic')],Interrupted(),tmp_path,**args)
    with pytest.raises(ValueError,match='UNCERTAIN_TRIAL'):run_batch([dict(query_id='fixture',query='synthetic')],Interrupted(),tmp_path,**args)


def test_package_source_allowlist_and_notebook_compile():
    found=sources()
    assert found and all(p.suffix=='.py' and 'tests' not in p.parts for p in found)
    assert not any(p.name in ('modal_app.py','runtime.py') and p.parent.name=='cloud' for p in found)
    nb=notebook('a'*64,'b'*64)
    for cell in nb['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),'<notebook>','exec');assert cell['outputs']==[]
