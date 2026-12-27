"""Synthetic isolation, nested preprocessing, model, reward and statistics tests."""
from __future__ import annotations
import inspect
from pathlib import Path
import numpy as np
import pytest
import joblib
from improvement.pooladapt_router.src import features as f
from improvement.pooladapt_router.src.router_models import FoldPreprocessor,QualityRegressor,decisions
from improvement.pooladapt_router.src.soft_router import SoftRouter,soft_cross_entropy,masked_distribution
from improvement.pooladapt_router.src.training import grouped_assignment,target_vector,predict_model,select_alpha
from improvement.pooladapt_router.src.oof_evaluation import read_predictions,training_static
from improvement.pooladapt_router.src.router_statistics import recovery,cost_mixture,holm,paired_statistics
from improvement.pooladapt_router.src.io import rows


@pytest.mark.parametrize('name',['query_id','doc_id','qrels','ce_score','ndcg_at_10','reward','oracle','best_action'])
def test_leakage_allowlist(name: str) -> None:
    with pytest.raises(ValueError): f.validate_schema(f.Q+[name])


def test_train_filter_missing_and_duplicate_features(tmp_path: Path) -> None:
    path=tmp_path/'features.csv'; path.write_text('query_id,query_length\n1,3\nvalidation,do_not_parse\n',encoding='utf-8')
    assert f.aligned_table(path,['1'],['query_length'])=={'1':{'query_length':'3'}}
    with pytest.raises(ValueError): f.aligned_table(path,['2'],['query_length'])
    with pytest.raises(ValueError): f.aligned_table(path,['1'],['missing'])
    path.write_text('query_id,query_length\n1,3\n1,4\n',encoding='utf-8')
    with pytest.raises(ValueError): f.aligned_table(path,['1'],['query_length'])


def test_group_consistency_and_disjoint_folds() -> None:
    ids=[str(i) for i in range(30)]+['1','2']
    a=grouped_assignment(ids,5,5401); b=grouped_assignment(ids,5,5401)
    assert np.array_equal(a,b) and a[1]==a[-2] and a[2]==a[-1]
    for fold in range(5):
        assert not set(np.array(ids)[a==fold])&set(np.array(ids)[a!=fold])


def test_fold_local_preprocessing_and_missingness() -> None:
    train=np.array([[1.,np.nan],[3.,np.nan]])
    prep=FoldPreprocessor().fit(train)
    assert prep.n_samples_seen_==2 and prep.median_.tolist()==[2.,0.]
    assert np.allclose(prep.transform(train),[[-1,0],[1,0]])
    state=prep.mean_.copy(); prep.transform(np.array([[9999.,3.]]))
    assert np.array_equal(prep.mean_,state)


def test_feature_only_inference_and_ridge_reload(tmp_path: Path) -> None:
    assert list(inspect.signature(QualityRegressor.predict).parameters)==['self','x']
    x=np.arange(24,dtype=float).reshape(12,2); y=np.column_stack([x[:,0]/24,x[:,1]/24])
    model=QualityRegressor(1.).fit(x[:8],y[:8]); pred=model.predict(x[8:])
    assert model.preprocessor.n_samples_seen_==8
    path=tmp_path/'model.joblib'; joblib.dump(model,path)
    assert np.array_equal(joblib.load(path).predict(x[8:]),pred)
    assert np.array_equal(QualityRegressor(1.).fit(x[:8],y[:8]).predict(x[8:]),pred)


def test_reward_mask_cost_and_tie_decisions() -> None:
    scores=np.array([[.5,.5,.5],[.4,.9,.8]])
    costs=np.array([0.,10.,50.])
    assert decisions(scores,[0,1,2],costs,10,0).tolist()==[0,1]
    assert decisions(np.ones((1,3)),[0,1,2],costs,50,.1).tolist()==[0]
    assert decisions(np.array([[0.,0.,1.]]),[0,1,2],costs,10,0).tolist()==[0]
    # A conditioned logit model must not be penalized twice.
    assert decisions(np.array([[0.,.001,0.]]),[0,1,2],costs,50,100,'routing_logit').tolist()==[1]


def test_zero_gain_anchor_reference() -> None:
    q=np.zeros((4,10)); q[:,4]=.7; q[:,1]=.6; q[:,7]=.8
    target=target_vector(q,[1,4,7],True)
    assert target.shape==(4,2) and np.allclose(target,[[-.1,.1]]*4)
    class Fake:
        def predict(self,x: np.ndarray) -> np.ndarray: return np.zeros((len(x),2))
    scores=predict_model(Fake(),np.zeros((4,2)),True)
    assert np.array_equal(scores[:,1],np.zeros(4))
    assert decisions(scores,[1,4,7],f.COSTS,10,0,'relative_gain').tolist()==[1]*4


def test_masked_soft_targets_and_cross_entropy() -> None:
    import torch
    reward=np.array([[-10.,-10.,99.],[0.,0.,0.]])
    mask=np.array([True,True,False]); target=masked_distribution(reward,mask)
    assert np.allclose(target,[[.5,.5,0],[.5,.5,0]])
    logits=torch.zeros((2,3),requires_grad=True); loss=soft_cross_entropy(logits,torch.tensor(target),torch.tensor(mask))
    assert float(loss.detach())==pytest.approx(np.log(2))
    loss.backward(); assert torch.isfinite(logits.grad).all() and np.all(logits.grad[:,2].numpy()==0)


def test_soft_model_determinism_earlystop_and_serialization(tmp_path: Path) -> None:
    x=np.arange(36,dtype=float).reshape(12,3)/36
    rewards=np.tile([.1,.9,.2],(12,1)); mask=np.ones(3,dtype=bool)
    a=SoftRouter(5401,max_epochs=4).fit(x,rewards,mask,np.arange(8),np.arange(8,12))
    b=SoftRouter(5401,max_epochs=4).fit(x,rewards,mask,np.arange(8),np.arange(8,12))
    assert np.array_equal(a.predict(x),b.predict(x)) and 1<=a.selected_epoch_<=4
    assert a.preprocessor.n_samples_seen_==12
    path=tmp_path/'soft'; a.save(path); restored=SoftRouter.load(path)
    assert np.array_equal(restored.predict(x),a.predict(x))
    assert not np.array_equal(a._targets(rewards,mask),SoftRouter(hard_labels=True)._targets(rewards,mask))


def test_inner_tuning_has_valid_training_units() -> None:
    rng=np.random.default_rng(1); x=rng.normal(size=(18,3)); q=np.tile(np.arange(10)/10,(18,1))
    config={'seed':5401,'inner_cv':{'alpha_grid':[.1,1,10]}}
    selected,search=select_alpha(x,q,[str(i) for i in range(18)],[1,4,7],'r2a',0,False,config)
    assert selected==10 and sum(r['selected'] for r in search)==1


def test_training_static_never_uses_heldout_quality() -> None:
    outer=np.arange(10)%5; q=np.zeros((10,10)); q[:,1]=1
    baseline=training_static(q,outer,[1,4,7],10,0)
    q[outer==0,4]=100
    altered=training_static(q,outer,[1,4,7],10,0)
    assert np.all(baseline[outer==0]==altered[outer==0])


def test_oof_completeness_duplicates_and_fold_alignment(tmp_path: Path) -> None:
    path=tmp_path/'oof.csv'; header='query_id,fold,action_id,score_kind,score,model\n'
    path.write_text(header+'1,0,A1,quality,0.5,M\n2,1,A1,quality,0.8,M\n',encoding='utf-8')
    value,actions,_,_=read_predictions(path,['1','2'],np.array([0,1]))
    assert actions==[1] and value.shape==(2,1)
    with pytest.raises(ValueError): read_predictions(path,['1','2'],np.array([1,0]))
    path.write_text(header+'1,0,A1,quality,0.5,M\n1,0,A1,quality,0.8,M\n',encoding='utf-8')
    with pytest.raises(ValueError): read_predictions(path,['1','2'],np.array([0,1]))


def test_oracle_regret_recovery_and_equal_quality() -> None:
    assert recovery(.6,.7,.8)==pytest.approx(-1)
    assert recovery(.7,.7,.8)==0 and recovery(.7,.7,.7) is None
    q=np.tile([.5,.5,.5],(4,1)); decision=decisions(q,[1,4,7],f.COSTS,10,0)
    assert decision.tolist()==[1]*4
    assert np.mean(q.max(axis=1)-q[:,0])==0


@pytest.mark.parametrize('cost',[0,2.5,10,15,20,35,50])
def test_cost_matched_reference(cost: float) -> None:
    left,right,p=cost_mixture(cost)
    assert 0<=p<=1 and (1-p)*left+p*right==pytest.approx(cost)


def test_paired_statistics_holm_and_reproducibility() -> None:
    assert holm([.01,.04,.03,.2])==pytest.approx([.04,.09,.09,.2])
    comparisons=[dict(id=f'C{i+1}',phase='r2a' if i<2 else 'r2b',metric='ndcg_at_10' if i<2 else 'reward',
        method='a',baseline='b',difference=np.ones(12)*(1 if i==0 else 0 if i==1 else -1 if i==2 else .01),primary=True) for i in range(4)]
    a=paired_statistics(comparisons,5401,1000); b=paired_statistics(comparisons,5401,1000)
    assert a==b and a[0]['ci95_low']==pytest.approx(1) and a[0]['ci95_high']==pytest.approx(1)
    assert a[1]['raw_p']==1 and a[2]['difference']==-1
    assert all(0<=r['raw_p']<=r['holm_p']<=1 for r in a)


def test_input_paths_do_not_require_labels_or_inference() -> None:
    source=inspect.getsource(f.load_features)
    assert 'load_ce(' not in source and 'load_qrels(' not in source and 'embeddings(' not in source
    assert 'ndcg' not in source and 'reward' not in source
    for schema in f.SCHEMAS.values(): f.validate_schema(schema)
