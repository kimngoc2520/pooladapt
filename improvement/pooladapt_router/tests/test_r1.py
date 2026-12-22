"""Synthetic checks for data isolation, replay semantics and observed Oracles."""
from __future__ import annotations
import csv
import inspect
from dataclasses import fields, replace
from pathlib import Path
import numpy as np
import pytest

from improvement.pooladapt_router.src import cache_adapter as ca
from improvement.pooladapt_router.src import strategies as st
from improvement.pooladapt_router.src.rewards import reward,soft_targets
from improvement.pooladapt_router.src.oracle import winners,matched_cost,bootstrap
from improvement.pooladapt_router.src.replay import reconstruct,evaluate


def pool(n: int = 100) -> list[ca.Candidate]:
    """Create a valid deterministic RRF pool."""
    return [ca.Candidate(f'd{i:03}',i,2/(60+i),i,i) for i in range(1,n+1)]


def save(path: Path, data: list[dict]) -> None:
    """Serialize synthetic CSV fixtures."""
    with path.open('w',newline='',encoding='utf-8') as handle:
        w=csv.DictWriter(handle,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)


def test_schema_and_leakage_boundary() -> None:
    assert {f.name for f in fields(ca.Candidate)}=={'doc_id','rrf_rank','rrf_score','bm25_rank','dense_rank'}
    assert set(inspect.signature(st.order).parameters)=={'pool','policy','similarity'}
    with pytest.raises(ValueError):
        st.order([{'ce_score':1,'qrels':{'d':1}}],'prefix')
    with pytest.raises(TypeError):
        st.order(pool(),'prefix',qrels={})


@pytest.mark.parametrize('defect',['duplicate','rank','score','source_rank'])
def test_pool_alignment_rejected(defect: str) -> None:
    p=pool()
    if defect=='duplicate': p[1]=replace(p[1],doc_id=p[0].doc_id)
    if defect=='rank': p[1]=replace(p[1],rrf_rank=8)
    if defect=='score': p[1]=replace(p[1],rrf_score=float('nan'))
    if defect=='source_rank': p[1]=replace(p[1],dense_rank=1)
    with pytest.raises(ValueError): ca.validate_pool(p)


def test_rrf_and_prefix_behavior() -> None:
    p=pool(); ca.validate_pool(p)
    assert st.order(p,'prefix')==[c.doc_id for c in p]
    assert st.select(st.order(p,'prefix'),20)==[c.doc_id for c in p[:20]]


@pytest.mark.parametrize('policy',['anchor','coverage'])
@pytest.mark.parametrize('k',[10,20,50])
def test_exact_unique_budget_and_reproducibility(policy: str,k: int) -> None:
    p=pool(); sim=np.eye(100)
    a=st.select(st.order(p,policy,sim),k)
    assert len(a)==len(set(a))==k
    assert a==st.select(st.order(p,policy,sim),k)


def test_anchor_forces_source_best_candidates() -> None:
    p=pool(5)
    p=[replace(c,bm25_rank=(1 if i==3 else i+2),dense_rank=(1 if i==4 else i+2)) for i,c in enumerate(p)]
    ordered=st.order(p,'anchor',np.ones((5,5)))
    assert ordered[:2]==[p[3].doc_id,p[4].doc_id]


def test_coverage_complementary_facets_and_ties() -> None:
    p=pool(4)
    sim=np.array([[1,1,0,0],[1,1,0,0],[0,0,1,1],[0,0,1,1]],dtype=float)
    ordered=st.order(p,'coverage',sim)
    assert ordered[:2]==[p[0].doc_id,p[2].doc_id]
    assert st.order(p,'coverage',np.zeros((4,4)))==[c.doc_id for c in p]


def test_signed_dense_handling_and_missing_vectors() -> None:
    p=pool(4); sim=-np.ones((4,4))
    assert st.order(p,'coverage',sim)==[c.doc_id for c in p]
    with pytest.raises(ValueError): st.order(p,'coverage',None)
    with pytest.raises(ValueError): st.order(p,'anchor',np.full((4,4),np.nan))


def test_budget_and_unique_validation() -> None:
    for k in (-1,101,1.5):
        with pytest.raises(ValueError): st.select([c.doc_id for c in pool()],k)
    with pytest.raises(ValueError): st.select(['x','x'],1)


def test_skip_does_not_access_ce() -> None:
    class Deny(dict):
        def __getitem__(self,key: object) -> None: raise AssertionError('CE accessed')
    p=pool()
    assert st.select(st.order(p,'skip'),0)==[]
    assert reconstruct(p,[],Deny())==[c.doc_id for c in p]


def test_selected_only_ranking_and_metric_semantics() -> None:
    p=pool(4); selected=[p[2].doc_id,p[0].doc_id]
    assert reconstruct(p,selected,{p[0].doc_id:2,p[2].doc_id:2})==[p[0].doc_id,p[2].doc_id]
    m=evaluate(['unjudged','r'],{'r':1,'explicit_zero':0})
    assert m['ndcg_at_10']==pytest.approx(1/np.log2(3))
    assert m['recall_at_10']==1 and m['mrr_at_10']==.5


def ce_rows() -> list[dict]:
    return [dict(query_id='train',doc_id=c.doc_id,split='TRAIN',rrf_rank=c.rrf_rank,ce_score=1/c.rrf_rank) for c in pool()]


def test_ce_cache_reuse_and_validation_filter(tmp_path: Path) -> None:
    path=tmp_path/'ce.csv'; data=ce_rows()
    data.append(dict(query_id='validation',doc_id='hidden',split='VALIDATION',rrf_rank='corrupt',ce_score='do not parse'))
    save(path,data); scores=ca.load_ce(['train'],{'train':pool()},path)
    assert len(scores['train'])==100 and scores['train']['d001']==1


@pytest.mark.parametrize('defect',['missing','duplicate','nonfinite','doc_mismatch','wrong_split'])
def test_corrupt_ce_rejected(tmp_path: Path,defect: str) -> None:
    data=ce_rows()
    if defect=='missing': data.pop()
    if defect=='duplicate': data.append(data[0])
    if defect=='nonfinite': data[0]['ce_score']='nan'
    if defect=='doc_mismatch': data[0]['doc_id']='wrong'
    if defect=='wrong_split': data[0]['split']='VALIDATION'
    path=tmp_path/'ce.csv'; save(path,data)
    with pytest.raises(ValueError): ca.load_ce(['train'],{'train':pool()},path)


def test_missing_ce_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError): ca.load_ce(['train'],{'train':pool()},tmp_path/'missing.csv')


def test_qrels_foreign_split_rejected(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    path=tmp_path/'qrels.tsv'
    path.write_text('query-id\tcorpus-id\tscore\nvalidation\td\t1\n',encoding='utf-8')
    monkeypatch.setitem(ca.PATHS,'train_qrels',path)
    with pytest.raises(ValueError): ca.load_qrels(['train'])


def test_reward_softmax_mask_and_nonpositive_rows() -> None:
    q=np.array([[.8,.8,.9],[0,0,0.]])
    c=np.array([0,.1,.5]); r=reward(q,c,.1)
    assert r[0].tolist()==pytest.approx([.8,.79,.85])
    mask=c*100<=10; targets=soft_targets(r,mask)
    assert np.all(targets[:,2]==0) and np.allclose(targets.sum(axis=1),1)
    assert len(targets)==2 and targets[1,0]>targets[1,1]>0
    assert np.allclose(soft_targets(r+10000,mask),targets)
    with pytest.raises(ValueError): soft_targets(r,np.zeros(3,dtype=bool))


def test_oracle_lower_cost_then_action_ties() -> None:
    r=np.array([[.5,.5,.5],[.2,.9,1.]])
    c=np.array([.2,0,.1]); mask=np.array([True,True,False])
    assert winners(r,c,mask).tolist()==[1,1]
    assert winners(np.ones((1,3)),np.zeros(3),np.ones(3,dtype=bool)).tolist()==[0]


def test_fractional_matched_cost_bound() -> None:
    q=np.array([[0.,1],[0.,1]])
    result=matched_cost(q,np.array([0.,1.]),np.ones(2,dtype=bool),.25)
    assert result['quality']==pytest.approx(.25) and result['mean_pairs']==pytest.approx(25)


def test_bootstrap_refits_static_with_paired_queries() -> None:
    # Two equally good static actions; each query has a different winner.
    q=np.zeros((2,10)); q[:,1]=[1,0]; q[:,4]=[0,1]
    c=np.array([0,.1,.2,.5,.1,.2,.5,.1,.2,.5])
    cfg={'bootstrap':{'seed':1,'resamples':10000},'budget_caps':[10],'lambda_grid':[0]}
    a=bootstrap(q,c,cfg); b=bootstrap(q,c,cfg)
    assert a==b
    same=next(r for r in a if r['comparison']=='same_budget' and r['budget']==10)
    assert same['point']==.5 and same['ci95_low']==0 and same['ci95_high']==.5


def test_no_inference_import_or_mixed_query_path() -> None:
    from improvement.pooladapt_router.src import resource_inventory
    assert all(p.name!='queries.jsonl' and 'test' not in p.name.lower() for p in ca.PATHS.values())
    source=inspect.getsource(st)
    assert 'sentence_transformers' not in source and 'torch' not in source
    assert 'qrels' not in inspect.signature(resource_inventory.inventory).parameters
