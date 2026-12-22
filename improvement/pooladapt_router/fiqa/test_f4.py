"""Synthetic F4 regression checks; no forbidden data or model inference."""
from __future__ import annotations
import numpy as np
import pytest
from improvement.pooladapt_router.fiqa.f4_common import nested_indices,score_layout,route,CASES,MODEL_SPECS,COSTS
from improvement.pooladapt_router.fiqa.f4_train import targets,select_alpha
from improvement.pooladapt_router.src.router_models import QualityRegressor,FoldPreprocessor
from improvement.pooladapt_router.src.training import grouped_assignment,predict_model


def test_grouped_nested_subsets_common_heldout() -> None:
    groups=['same','same']+[f'group{i}' for i in range(18)];outer=grouped_assignment(groups,5,5401)
    assert outer[0]==outer[1]
    for fold in range(5):
        train=np.flatnonzero(outer!=fold);held=set(np.flatnonzero(outer==fold));sets=nested_indices(train,[3,7,-1],5401,groups)
        previous=set()
        for rows in sets.values():
            assert previous<=set(rows)<=set(train) and not set(rows)&held;previous=set(rows)
            assert (0 in rows)==(1 in rows)


@pytest.mark.parametrize('case_id',['a10','a20'])
def test_gain_ridge_matches_absolute_at_same_regularization(case_id: str) -> None:
    rng=np.random.default_rng(5);x=rng.normal(size=(73,16));x[0,2]=np.nan;q=rng.random((73,10));case=CASES[case_id];acts=case['actions']
    absolute=QualityRegressor(10.).fit(x,q[:,acts]);gain=QualityRegressor(10.).fit(x,targets(q,case,acts,True))
    a=absolute.predict(x);g=predict_model(gain,x,True)
    assert np.allclose(a-a[:,[1]],g,atol=1e-12)
    assert np.array_equal(route(a,acts,case,'quality'),route(g,acts,case,'relative_gain'))


def test_family_mask_and_logit_semantics() -> None:
    case=CASES['b_anchor'];acts,mask,kind=score_layout(case,MODEL_SPECS['M4_SOFT']);pred=np.zeros((3,10));pred[:,acts.index(7)]=100
    chosen=route(pred,acts,case,kind)
    assert set(chosen)<=set(case['actions']) and np.all(COSTS[chosen]<=50)
    pred[:,acts.index(4)]=1
    assert np.all(route(pred,acts,case,kind)==4)


def test_preprocessing_is_fit_only_on_supplied_training_rows() -> None:
    train=np.array([[1.,np.nan],[3.,8.]]);held=np.array([[1000.,2.]])
    prep=FoldPreprocessor().fit(train);before=prep.mean_.copy();prep.transform(held)
    assert np.array_equal(prep.mean_,before) and np.allclose(prep.mean_,[2.,8.])


def test_alpha_inner_cv_excludes_held_data_and_obeys_budget() -> None:
    rng=np.random.default_rng(5401);x=rng.normal(size=(25,4));q=rng.random((25,10));groups=[str(i) for i in range(25)]
    alpha,rows,calls=select_alpha(x,q,groups,CASES['a20'],[2,5,8],5401)
    assert alpha in [.1,1,10,100,1000] and calls==15 and sum(r['selected'] for r in rows)==1


def test_lightgbm_cpu_fit_and_checkpoint(tmp_path) -> None:
    import joblib
    rng=np.random.default_rng(2);x=rng.normal(size=(60,4));y=np.column_stack([x[:,0],x[:,1]])
    model=QualityRegressor(family='lightgbm').fit(x,y);path=tmp_path/'model.joblib';joblib.dump(model,path)
    assert np.array_equal(model.predict(x),joblib.load(path).predict(x))
    assert all(m.n_jobs==1 for m in model.model)


def test_fold_static_ignores_heldout_outcomes() -> None:
    from improvement.pooladapt_router.fiqa.f4_analysis import fold_static
    q=np.zeros((20,10));q[:,4]=.4;q[:,1]=.3;folds=np.arange(20)%5
    before=fold_static(q,folds,[1,4,7],0.)
    q[folds==0,1]=1.
    after=fold_static(q,folds,[1,4,7],0.)
    assert np.array_equal(before[folds==0],after[folds==0])


def test_summary_cost_reward_recovery_and_mask() -> None:
    from improvement.pooladapt_router.fiqa.f4_analysis import summarize
    q=np.tile(np.linspace(.1,.6,10),(20,1));metrics=np.repeat(q[:,:,None],3,axis=2);metrics=np.concatenate([metrics,np.zeros((20,1,3))],axis=1)
    d=dict(ids=[str(i) for i in range(20)],q=q,metrics=metrics,outer=np.arange(20)%5)
    chosen=np.full(20,4);row,arrays=summarize(d,chosen,CASES['b_joint'],50,.05,'fixture')
    assert row['mean_ce_pairs']==10 and row['budget_violation_rate']==0
    assert row['mean_reward']==pytest.approx(q[0,4]-.005)
    assert row['oracle_regret']>=0
    with pytest.raises(ValueError):summarize(d,np.full(20,5),CASES['b_joint'],10,.05,'invalid')
