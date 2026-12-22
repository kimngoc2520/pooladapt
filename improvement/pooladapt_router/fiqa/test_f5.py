"""Synthetic F5 isolation, ranking, freeze, statistics and transport regression."""
from __future__ import annotations

from dataclasses import fields, replace
import hashlib
import inspect
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from improvement.pooladapt_router.fiqa import f5 as c
from improvement.pooladapt_router.fiqa import f5_analysis as a
from improvement.pooladapt_router.fiqa import f5_kaggle as k
from improvement.pooladapt_router.fiqa.common import read, sha


def pool(n: int = 100) -> list[c.Candidate]:
    return [c.Candidate(str(i),i+1,2/(61+i),i+1,i+1) for i in range(n)]


@pytest.mark.parametrize('budget',[10,20,50])
@pytest.mark.parametrize('variant',list(c.ABLATIONS)+['anchor','coverage','random','prefix'])
def test_deterministic_unique_exact_budget(budget: int, variant: str) -> None:
    p=pool();sim=np.eye(100);x=c.selections(p,sim,query_id='synthetic');y=c.selections(p,sim,query_id='synthetic')
    assert x==y
    for selected in x[f'{variant}_{budget}']:
        assert len(selected)==len(set(selected))==budget and set(selected)<={v.doc_id for v in p}


def test_pre_ce_schema_and_no_leakage() -> None:
    assert {f.name for f in fields(c.Candidate)}=={'doc_id','rrf_rank','rrf_score','bm25_rank','dense_rank'}
    assert set(inspect.signature(c.selections).parameters)=={'pool','sim','pace','query_id'}
    with pytest.raises((ValueError,TypeError,AttributeError)):
        c.selections([dict(ce_score=2,qrels={'x':1})],np.eye(1))
    with pytest.raises(TypeError):c.selections(pool(),np.eye(100),qrels={})


def test_rank_ties_selected_only_and_missing_ce() -> None:
    assert c.reconstruct(['a','b','c'],['c','a'],{'a':1,'c':1})==['a','c']
    with pytest.raises(ValueError):c.reconstruct(['a','b'],['b'],{'a':3})
    with pytest.raises(ValueError):c.reconstruct(['a'],['a','a'],{'a':1})
    with pytest.raises(ValueError):c.reconstruct(['a'],['a'],{'a':float('nan')})


def test_metric_linear_gain_and_unjudged() -> None:
    x=c.metrics(['unjudged','r'],{'r':1,'zero':0})
    assert x==pytest.approx([1/np.log2(3),1,.5])
    assert c.metrics(['r'],{'r':2,'other':1})[0]==pytest.approx(2/(2+1/np.log2(3)))


def test_anchors_missing_duplicate_and_no_forcing() -> None:
    p=pool(5);p=[replace(v,bm25_rank=None,dense_rank=None) for v in p]
    assert c.anchor_indices(p)==[0]
    p=[replace(v,bm25_rank=(1 if i==3 else i+2),dense_rank=(1 if i==4 else i+2)) for i,v in enumerate(p)]
    assert c.anchor_indices(p)==[3,4]
    assert c.order(p,'anchor',np.zeros((5,5)))[:2]==['3','4']
    assert c.ablate(p,np.zeros((5,5)),'no_forced_anchors')[:2]==['0','1']


def test_ablation_removes_only_named_term() -> None:
    p=pool(5);sim=np.ones((5,5))
    assert c.ablate(p,sim,'no_similarity')==c.order(p,'prefix')
    assert c.ablate(p,sim,'no_rrf')==c.order(p,'prefix')
    assert c.ablate(p,sim,'no_forced_anchors')==c.order(p,'anchor',sim)
    with pytest.raises(ValueError):c.ablate(p,sim,'nonexistent_diversity')


def test_frozen_fiqa_policy_equivalence() -> None:
    from improvement.pooladapt_router.fiqa import frozen_core as f
    p=pool();p[3]=replace(p[3],dense_rank=1);sim=np.random.default_rng(13).uniform(-1,1,(100,100))
    fp=[f.Candidate(x.doc_id,x.rrf_rank,x.rrf_score,x.bm25_rank,x.dense_rank) for x in p]
    for policy in ('prefix','anchor','coverage'):assert c.order(p,policy,sim)==f.order(fp,policy,sim)


def test_lexical_stats_exact_rank_bm25() -> None:
    from rank_bm25 import BM25Okapi
    corpus={str(i):dict(title='',text=s) for i,s in enumerate(['all apple apple','all pear','all cherry'])}
    adapted=a.lexical_statistics(corpus)._index
    exact=BM25Okapi([a.tokenize(' '+d['text']) for d in corpus.values()])
    assert adapted.idf==exact.idf and adapted.avgdl==exact.avgdl


def test_paired_stats_and_partial_holm() -> None:
    zero=a.paired(np.zeros(8));positive=a.paired(np.ones(8))
    assert zero['raw_p']==1 and zero['ci95_low']==zero['ci95_high']==0
    assert positive['difference']==positive['ci95_low']==positive['ci95_high']==1
    assert positive['raw_p']>=1/10001 and positive['wins']==8
    assert a.holm([.01,.02,1,1])==pytest.approx([.04,.06,1,1])


def test_resume_completed_and_uncertain_work(tmp_path: Path) -> None:
    path=tmp_path/'state.sqlite3';s=k.Store(path,'contract')
    assert s.get('q')['scores']==[]
    s.put('q','inflight',{'kind':'ce','count':8});s.complete_call('q','scores',[1.]*8);s.db.close()
    s=k.Store(path,'contract');assert s.get('q')['scores']==[1.]*8
    s.put('q','inflight',{'kind':'ce','count':8});s.db.close()
    with pytest.raises(ValueError,match='Uncertain'):k.Store(path,'contract')
    with pytest.raises(ValueError,match='contract'):k.Store(path,'different')


def test_freeze_and_notebook_syntax() -> None:
    m=c.check_freeze();assert m['protocol']['statistics']['primary_family_size']==4
    notebook=read(c.OUT/'kaggle/f5_dev_cache.ipynb')
    for cell in notebook['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),'F5-notebook','exec')
    scope=read(c.OUT/'kaggle/input_upload/scope_manifest.json')
    assert scope['queries']==500 and scope['limits']['ce_pairs']==50000 and scope['limits']['corpus_encodings']==0
    for name,row in scope['inputs'].items():assert sha(c.OUT/'kaggle/input_upload'/name)==row['sha256']


def test_freeze_rejects_modified_protocol(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    changed=tmp_path/'protocol.md';changed.write_text('modified protocol',encoding='utf-8')
    monkeypatch.setattr(c,'DOC',changed)
    with pytest.raises(ValueError,match='Protocol document changed'):c.check_freeze()


def test_notebook_bootstrap_extracts_verified_code_only(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise bootstrap on real archives, ending at the local-inference guard."""
    notebook=read(c.OUT/'kaggle/f5_dev_cache.ipynb')
    code=''.join(notebook['cells'][1]['source'])
    folder=c.OUT/'kaggle/input_upload';work=tmp_path/'bootstrap'
    code=code.replace("Path('/kaggle/input')",'Path('+repr(folder.as_posix())+')')
    code=code.replace("Path('/kaggle/working/f5')",'Path('+repr(work.as_posix())+')')
    # Keep uploaded-code imports confined to this test's interpreter paths.
    import sys
    monkeypatch.setattr(sys,'path',list(sys.path))
    with pytest.raises(ValueError,match='Native Kaggle only'):exec(compile(code,'verified-bootstrap','exec'),{})
    assert (work/'input/f5_kaggle.py').is_file()
    assert not (work/'resources/resource/models').exists()


def test_import_checksum_and_scope_rejected(tmp_path: Path) -> None:
    path=tmp_path/'wrong.zip';path.write_bytes(b'not a zip')
    with pytest.raises(ValueError,match='SHA'):k.import_output(path,'0'*64,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_streaming_import_full_synthetic_cohort(tmp_path: Path) -> None:
    scope=read(c.OUT/'kaggle/input_upload/scope_manifest.json');m=c.check_freeze()
    documents=read(c.ROOT/'results/cross_domain/fiqa_cache_complete/cache/document_ids.json')[:100]
    rows=[]
    for q in scope['query_ids']:
        # Equal source ranks require the usual score-descending order; document
        # IDs only break equal RRF scores, absent in this synthetic fixture.
        p=[dict(id=documents[i],rrf_score=x.rrf_score,bm25_rank=x.bm25_rank,dense_rank=x.dense_rank) for i,x in enumerate(pool())]
        rows.append(json.dumps(dict(query_id=q,embedding=[1.]+[0.]*383,pool=p,scores=[0.]*100,inflight=None))+'\n')
    payload=''.join(rows).encode();meta=dict(format='pooladapt-f5-dev-cache-v1',dataset='fiqa',split='DEV',complete=True,
        protocol_sha256=m['protocol_sha256'],contract_sha256=scope['contract_sha256'],documents_encoded=0,qrels_included=False,query_text_included=False,files={'cache.jsonl':dict(sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload))})
    path=tmp_path/'valid.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('cache.jsonl',payload);z.writestr('manifest.json',json.dumps(meta))
    receipt=k.import_output(path,sha(path),tmp_path/'imported')
    assert receipt['queries']==500 and receipt['ce_pairs']==50000


def test_local_gpu_execution_prohibited(tmp_path: Path) -> None:
    with pytest.raises(ValueError,match='Native Kaggle'):k.run(tmp_path,tmp_path/'run')
