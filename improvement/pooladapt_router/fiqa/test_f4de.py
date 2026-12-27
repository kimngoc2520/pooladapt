"""Synthetic functional and leakage tests for the compact semantic campaign."""
from __future__ import annotations
import builtins
import pickle
import numpy as np
import pytest
from sklearn.linear_model import Ridge
from improvement.pooladapt_router.fiqa.f4de import (
    PreCEArchive,FusionPreprocessor,strategy_features,unit_vectors,sample_weights,
    weighted_ce,svd_path,feature_layout,configurations,config_key,S_NAMES,COSTS)
from improvement.pooladapt_router.src.router_models import FoldPreprocessor,decisions
from improvement.pooladapt_router.src.rewards import soft_targets
from improvement.pooladapt_router.src.router_statistics import recovery,holm


def fixture_pool() -> tuple:
    rng=np.random.default_rng(5401);vectors=unit_vectors(rng.normal(size=(100,12)))
    pool=[dict(id=str(i),rank=i+1,rrf_score=1/(61+i),bm25_rank=i+1,dense_rank=100-i,
               bm25_score=float(100-i),dense_score=float(i)/100) for i in range(100)]
    selected={'A0':[]}
    for a in range(1,10):
        k=int(COSTS[a]);start=0 if a<=3 else 5 if a<=6 else 10
        selected[f'A{a}']=[str(i) for i in range(start,start+k)]
    return vectors[0],vectors,{'pool':pool},selected,{'alpha','beta'},[{'alpha'} if i%2 else {'beta'} for i in range(100)],{'alpha':2.,'beta':1.}


def test_recovered_query_contract_rejects_zero() -> None:
    with pytest.raises(ValueError):unit_vectors(np.zeros(384))


def test_cosine_and_normalization() -> None:
    v=unit_vectors(np.array([[3.,4.],[0.,2.]]));assert np.allclose(np.linalg.norm(v,axis=1),1)
    assert np.isclose(v[0]@v[1],.8)


def test_pre_ce_reader_denies_outcome_and_qrel_paths() -> None:
    reader=object.__new__(PreCEArchive)
    for path in ['ce/q00000.json','outcomes/q00000.json','train_qrels.tsv','pre_ce/../ce/a.json']:
        with pytest.raises(ValueError):reader.get(path)


def test_feature_api_has_no_file_or_target_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    args=fixture_pool()
    def denied(*args: object,**kwargs: object) -> None:raise AssertionError('Feature extraction attempted file access')
    monkeypatch.setattr(builtins,'open',denied)
    a,c=strategy_features(*args);assert a.shape==(10,23) and c.shape==(39,)


def test_skip_has_no_fabricated_selected_candidates() -> None:
    a,_=strategy_features(*fixture_pool());assert np.isnan(a[0]).all()


def test_pairwise_excludes_self_and_matches_direct_calculation() -> None:
    args=fixture_pool();a,_=strategy_features(*args);v=args[1][:10]
    pair=(v@v.T)[np.triu_indices(10,1)]
    assert np.allclose(a[1,6:9],[pair.mean(),pair.max(),pair.std()])


def test_selection_semantics_and_overlap() -> None:
    args=fixture_pool();a,c=strategy_features(*args)
    assert np.isclose(c[0],5/15) and np.isclose(c[1],0) and np.isclose(c[2],5/15)
    assert np.isclose(a[4,S_NAMES.index('outside_prefix_fraction')],.5)
    assert np.isclose(a[1,0],np.mean(args[1][:10]@args[0]))


def test_missing_rank_is_explicit_not_zero_score() -> None:
    args=fixture_pool()
    for r in args[2]['pool'][:10]:r['bm25_rank']=None;r['bm25_score']=None
    a,_=strategy_features(*args)
    assert a[1,S_NAMES.index('bm25_present_fraction')]==0 and np.isnan(a[1,S_NAMES.index('bm25_score_mean_observed')]) and np.isnan(a[1,S_NAMES.index('joint_rank_correlation')])


def test_query_lexical_coverage_normalized() -> None:
    a,_=strategy_features(*fixture_pool());assert a[1,20]==1 and a[1,21]==1 and a[1,22]==0


def test_foreign_or_duplicate_selection_rejected() -> None:
    args=fixture_pool();args[3]['A1']=['0']*10
    with pytest.raises(ValueError):strategy_features(*args)


def test_f4_preprocessor_exact_when_only_original16() -> None:
    x=np.random.default_rng(1).normal(size=(90,16));x[0,0]=np.nan;tr=np.arange(60)
    a=FusionPreprocessor().fit([('statistics',x)],tr);b=FoldPreprocessor().fit(x[tr])
    assert np.array_equal(a.transform([('statistics',x)],np.arange(90)),b.transform(x))


def test_feature_block_energy_balanced() -> None:
    x=np.random.default_rng(2).normal(size=(120,384));p=FusionPreprocessor().fit([('semantic',x)],np.arange(100))
    z=p.transform([('semantic',x)],np.arange(100));assert np.isclose(np.mean(np.sum(z*z,axis=1)),16)


def test_fold_local_pca_and_preprocessing_ignore_heldout_changes() -> None:
    x=np.random.default_rng(3).normal(size=(110,80));tr=np.arange(80)
    p=FusionPreprocessor().fit([('pca',x)],tr);before=p.transform([('pca',x)],tr)
    x[80:]=1e6;other=FusionPreprocessor().fit([('pca',x)],tr)
    assert np.array_equal(before,other.transform([('pca',x)],tr))
    assert p.states[0][1].n_components_==64 and np.array_equal(p.training_indices_,tr)


def test_shared_svd_ridge_matches_historical_solver() -> None:
    rng=np.random.default_rng(4);x=rng.normal(size=(100,30));y=rng.normal(size=(100,10));val=rng.normal(size=(20,30))
    preds,state=svd_path(x,y,val)
    for alpha,pred in zip([.1,1,10,100,1000],preds):
        ref=Ridge(alpha=alpha,solver='svd').fit(x,y).predict(val)
        assert np.allclose(pred,ref,rtol=0,atol=1e-12)
    assert np.array_equal(state['coefs'][0],pickle.loads(pickle.dumps(state))['coefs'][0])


def test_action_space_specific_informative_masks() -> None:
    q=np.zeros((3,10));q[0,2]=1;q[1,4]=.2
    assert sample_weights(q,[1,4,7],0,'E2').tolist()==[0,1,0]
    assert sample_weights(q,[2,5,8],0,'E2').tolist()==[1,0,0]
    assert sample_weights(q,list(range(10)),.05,'E2').tolist()==[1,1,0]


def test_original_style_sample_mask_excludes_zero_optimal_skip() -> None:
    q=np.zeros((3,10));q[1,0]=.1;q[2,4]=.01
    w=sample_weights(q,list(range(10)),.05,'E1')
    assert w.tolist()==[0,1,1] and sample_weights(q,list(range(10)),.05,'E3').tolist()==[1,3,3]


def test_empty_mask_and_weight_normalization() -> None:
    import torch
    z=torch.tensor([[1.,2.],[3.,4.]],requires_grad=True);target=torch.full((2,2),.5);mask=torch.ones(2,dtype=torch.bool)
    empty=weighted_ce(z,target,mask,torch.zeros(2));assert float(empty.detach())==0;empty.backward();assert torch.isfinite(z.grad).all()
    a=weighted_ce(z,target,mask,torch.tensor([1.,3.]));b=weighted_ce(z,target,mask,torch.tensor([2.,6.]));assert torch.equal(a,b)


def test_soft_target_and_budget_contract() -> None:
    r=np.array([[-2.,-1.,-3.],[0,0,0.]]);p=soft_targets(r,np.array([True,False,True]));assert np.allclose(p.sum(axis=1),1) and (p[:,1]==0).all()
    chosen=decisions(np.ones((5,10)),list(range(10)),COSTS,10,.05);assert (chosen==0).all()


def test_compact_configurations_and_fusion_dimensions() -> None:
    d=dict(original=np.zeros((4,16)),query_embeddings=np.ones((4,384)),strategy_features=np.zeros((4,246)),strategy_fusion_columns=np.array([i for i in range(246) if i not in [207,208,209]]))
    dims={c:sum(64 if n=='pca' else x.shape[1] for n,x in feature_layout(c,d)) for c in [f'D{i}' for i in range(10)]}
    assert list(dims.values())==[16,384,400,80,396,246,259,630,643,323]
    specs=configurations();assert len(specs)==125 and len({config_key(s) for s in specs})==125
    assert sum(s['features']=='D0' for s in specs)==18


def test_recovery_negative_and_statistical_adjustment() -> None:
    assert recovery(.2,.3,.4)<0 and recovery(.2,.3,.3) is None
    assert np.allclose(holm([.01,.02,.9]),[.03,.04,.9])


def test_mlp_e0_matches_existing_network_and_ignores_outer_labels() -> None:
    from improvement.pooladapt_router.fiqa.f4de import train_mlp,CASES,grouped_assignment,SoftRouter
    rng=np.random.default_rng(11);x=rng.normal(size=(100,16));q=rng.uniform(size=(100,10));groups=np.array([f'g{i}' for i in range(100)])
    tr=np.arange(80);ho=np.arange(80,100);blocks=[('statistics',x)]
    pred,meta=train_mlp(blocks,q,groups,tr,ho,CASES['a10'],'E0',5401)
    assignment=grouped_assignment(groups[tr].tolist(),3,5401)
    ref=SoftRouter(5401).fit(x[tr],q[tr][:,[1,4,7]],np.ones(3,bool),np.flatnonzero(assignment!=0),np.flatnonzero(assignment==0))
    assert meta['selected_epoch']==ref.selected_epoch_ and np.allclose(pred,ref.predict(x[ho]),atol=1e-6,rtol=0)
    q[ho]=1e6;again,_=train_mlp(blocks,q,groups,tr,ho,CASES['a10'],'E0',5401)
    assert np.array_equal(pred,again)


def test_temporary_resume_is_bound_to_protocol_and_feature_hashes(tmp_path: object,monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path
    import json
    from improvement.pooladapt_router.fiqa import f4de as c
    root=Path(str(tmp_path));out=root/'output';out.mkdir();monkeypatch.setattr(c,'OUT',out)
    manifest=dict(source_hashes={'source':'a'},input_hashes={'input':'b'},feature_artifact_sha256='c',frozen_protocol_sha256='d')
    (out/'manifest.json').write_text(json.dumps(manifest));pred=np.array([[.1,.2]])
    c.record_trial(root,'synthetic',0,pred,{'status':'SUCCESS'})
    saved,meta=c.previous_trial(root,'synthetic',0);assert np.array_equal(saved,pred) and meta['seed']==5401
    manifest['frozen_protocol_sha256']='changed';(out/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError):c.previous_trial(root,'synthetic',0)


def test_float32_cached_pca_serialization_roundtrip() -> None:
    rng=np.random.default_rng(41);x=rng.normal(size=(120,80)).astype(np.float32);blocks=[('pca',x)]
    prep=FusionPreprocessor().fit(blocks,np.arange(90));restored=pickle.loads(pickle.dumps(prep))
    assert prep.states[0][1].components_.dtype==np.float64
    assert np.allclose(prep.transform(blocks,np.arange(90,120)),restored.transform(blocks,np.arange(90,120)),rtol=0,atol=1e-12)


def test_analysis_argmax_masks_inactive_mlp_outputs() -> None:
    from improvement.pooladapt_router.fiqa.f4de_report import eligible_decisions
    from improvement.pooladapt_router.fiqa.f4de import CASES
    logits=np.full((4,10),1e6);logits[:,[0,4,5,6]]=-1;logits[:,5]=2
    assert np.array_equal(eligible_decisions(logits,list(range(10)),CASES['b_anchor'],'routing_logit'),np.repeat(5,4))
