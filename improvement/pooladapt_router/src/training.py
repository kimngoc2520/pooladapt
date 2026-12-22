"""Frozen grouped outer folds, nested Ridge selection and experimental checkpoints."""
from __future__ import annotations
import importlib.util
import random
import time
from typing import Any
import joblib
import numpy as np
from . import r2_io as io
from .features import SCHEMAS,COSTS
from .router_models import QualityRegressor,decisions

LEGACY_FOLDS=io.ROOT/'improvement/improvement_2/results/legacy_run/feature_ablation/folds.csv'


def folds(ids: list[str],seed: int = 5401) -> tuple[np.ndarray,str]:
    """Reuse a compatible declaration; keep labels for one query together."""
    declaration={}; keep=set(ids)
    if LEGACY_FOLDS.is_file():
        for r in io.rows(LEGACY_FOLDS):
            if r['query_id'] in keep and r['configuration']=='full' and r['repeat']=='0':
                io.require(r['query_id'] not in declaration,'Duplicate historical fold declaration')
                declaration[r['query_id']]=int(r['fold'])
        if set(declaration)==keep and set(declaration.values())==set(range(5)):
            return np.array([declaration[q] for q in ids]),str(LEGACY_FOLDS.relative_to(io.ROOT))+'; full/repeat0/TRAIN only'
    return grouped_assignment(ids,5,seed),'seed5401 shuffle/modulo5; no compatible existing declaration'


def grouped_assignment(ids: list[str],n_folds: int,seed: int) -> np.ndarray:
    """Assign repeated identities consistently; no outcomes or features used."""
    unique=sorted(set(ids),key=lambda q:int(q) if q.isnumeric() else q)
    random.Random(seed).shuffle(unique); mapping={q:i%n_folds for i,q in enumerate(unique)}
    return np.array([mapping[q] for q in ids])


def target_vector(quality: np.ndarray,actions: list[int],gain: bool) -> np.ndarray:
    """Return raw qualities or the two relative gains with exact Anchor reference."""
    return quality[:,[1,7]]-quality[:,[4]] if gain else quality[:,actions]


def predict_model(model: Any,x: np.ndarray,gain: bool) -> np.ndarray:
    """Insert the zero reference without mislabeling gains as absolute quality."""
    result=model.predict(x)
    return np.column_stack([result[:,0],np.zeros(len(result)),result[:,1]]) if gain else result


def select_alpha(x: np.ndarray,quality: np.ndarray,ids: list[str],actions: list[int],phase: str,fold: int,
                 gain: bool,config: dict[str,Any]) -> tuple[float,list[dict[str,Any]]]:
    """Tune routed outcome only on grouped inner held-out folds."""
    assignment=grouped_assignment(ids,3,config['seed']+fold); results=[]
    cap=10 if phase=='r2a' else 50; penalty=0 if phase=='r2a' else .05
    targets=target_vector(quality,actions,gain)
    for alpha in config['inner_cv']['alpha_grid']:
        predicted=np.empty((len(x),len(actions)))
        for inner in range(3):
            tr=assignment!=inner; va=assignment==inner
            model=QualityRegressor(alpha).fit(x[tr],targets[tr])
            predicted[va]=predict_model(model,x[va],gain)
        chosen=decisions(predicted,actions,COSTS,cap,penalty,'relative_gain' if gain else 'quality')
        score=float(np.mean(quality[np.arange(len(quality)),chosen]-penalty*COSTS[chosen]/100))
        results.append(dict(alpha=alpha,inner_routed_objective=score,inner_folds=3))
    best=max(r['inner_routed_objective'] for r in results)
    selected=max(r['alpha'] for r in results if r['inner_routed_objective']>=best-1e-12)
    for r in results: r['selected']=r['alpha']==selected
    return selected,results


def train_campaign(ids: list[str],x: np.ndarray,quality: np.ndarray,outer: np.ndarray,
                   config: dict[str,Any]) -> tuple[list[dict[str,Any]],list[dict[str,Any]],list[dict[str,Any]]]:
    """Sequential nested OOF fitting; never train a final all-647 model."""
    summary=[]; hyper=[]; runtime=[]
    for phase in ('r2a','r2b'):
        for family in ('joint','budget_only') if phase=='r2b' else ('selection',):
            actions=([1,4,7] if phase=='r2a' else list(range(4)) if family=='budget_only' else list(range(10)))
            actions=sorted(actions,key=lambda a:(COSTS[a],a))
            for spec in config['models']:
                if spec.get('phase',phase)!=phase:
                    continue
                model_id=spec['id']; kind=spec['family']
                if kind=='lightgbm' and importlib.util.find_spec('lightgbm') is None:
                    summary.append(dict(phase=phase,family=family,model=model_id,fold=-1,status='BLOCKED_DEPENDENCY_LIGHTGBM',train_queries=0,heldout_queries=0,selected_alpha='',selected_epoch='',fit_seconds=0))
                    continue
                names=SCHEMAS[spec['features']]; columns=[SCHEMAS['FULL'].index(n) for n in names]
                features=x[:,columns]; gain=kind=='gain_ridge'; score_kind='relative_gain' if gain else 'routing_logit' if 'mlp' in kind else 'quality'
                prediction=np.full((len(ids),len(actions)),np.nan); fold_rows=[]
                for fold in range(5):
                    tr=np.flatnonzero(outer!=fold); held=np.flatnonzero(outer==fold)
                    io.require(not set(tr)&set(held) and len(tr)+len(held)==len(ids),'Outer split')
                    start=time.perf_counter(); alpha=''; epoch=''; seed=config['seed']+fold
                    if 'mlp' in kind:
                        from .soft_router import SoftRouter
                        assignment=grouped_assignment([ids[i] for i in tr],3,seed)
                        fit=np.flatnonzero(assignment!=0); stop=np.flatnonzero(assignment==0)
                        penalty=0 if phase=='r2a' else .05
                        target=quality[tr][:,actions]-penalty*COSTS[actions]/100
                        model=SoftRouter(seed,kind=='hard_mlp',config['mlp']['max_epochs']).fit(features[tr],target,np.ones(len(actions),dtype=bool),fit,stop)
                        epoch=model.selected_epoch_
                        hyper.extend(dict(phase=phase,family=family,model=model_id,fold=fold,alpha='',inner_routed_objective='',inner_folds=3,
                                          selected=r['epoch']==epoch,epoch=r['epoch'],inner_train_loss=r['inner_train_loss'],inner_stop_loss=r['inner_stop_loss']) for r in model.history_)
                    else:
                        if kind in {'ridge','gain_ridge'}:
                            alpha,search=select_alpha(features[tr],quality[tr],[ids[i] for i in tr],actions,phase,fold,gain,config)
                            hyper.extend(dict(phase=phase,family=family,model=model_id,fold=fold,**r,epoch='',inner_train_loss='',inner_stop_loss='') for r in search)
                        model=QualityRegressor(alpha or 1.,'lightgbm' if kind=='lightgbm' else 'ridge',seed).fit(features[tr],target_vector(quality[tr],actions,gain))
                    fit_seconds=time.perf_counter()-start
                    start=time.perf_counter(); predicted=predict_model(model,features[held],gain)
                    infer_seconds=time.perf_counter()-start
                    prediction[held]=predicted
                    directory=io.OUT/'models'/phase/family/model_id; directory.mkdir(parents=True,exist_ok=True)
                    checkpoint=directory/f'fold_{fold}'
                    if 'mlp' in kind:
                        model.save(checkpoint); reloaded=SoftRouter.load(checkpoint)
                    else:
                        joblib.dump(model,str(checkpoint)+'.joblib'); reloaded=joblib.load(str(checkpoint)+'.joblib')
                    io.require(np.array_equal(predict_model(reloaded,features[held],gain),predicted),'Checkpoint reload prediction mismatch')
                    io.write_json(directory/f'fold_{fold}_metadata.json',dict(research_only=True,registered=False,phase=phase,family=family,
                        model=model_id,feature_names=names,action_indices=actions,score_kind=score_kind,seed=seed,
                        train_query_ids=[ids[i] for i in tr],heldout_query_ids=[ids[i] for i in held],
                        selected_alpha=alpha,selected_epoch=epoch,preprocessing_fit_queries=len(tr),
                        inference_condition='cap50 lambda0.05 only' if phase=='r2b' and 'mlp' in kind else 'quality model, frozen sensitivity grid'))
                    for h,i in enumerate(held):
                        for j,a in enumerate(actions):
                            fold_rows.append(dict(query_id=ids[i],fold=fold,phase=phase,family=family,model=model_id,
                                feature_schema=spec['features'],action_id=f'A{a}',score_kind=score_kind,
                                predicted_quality=float(predicted[h,j]) if score_kind=='quality' else '',
                                predicted_gain=float(predicted[h,j]) if gain else '',
                                routing_logit=float(predicted[h,j]) if score_kind=='routing_logit' else '',
                                score=float(predicted[h,j])))
                    summary.append(dict(phase=phase,family=family,model=model_id,fold=fold,status='TRAINED_RESEARCH_ONLY',
                        train_queries=len(tr),heldout_queries=len(held),selected_alpha=alpha,selected_epoch=epoch,fit_seconds=fit_seconds))
                    runtime.append(dict(phase=phase,family=family,model=model_id,fold=fold,fit_seconds=fit_seconds,
                        heldout_predict_seconds=infer_seconds,heldout_queries=len(held),predict_ms_per_query=1000*infer_seconds/len(held),
                        timing='batch amortized CPU; features already assembled; not CE latency'))
                    print(f'{phase}/{family}/{model_id} fold{fold}: fit {fit_seconds:.2f}s',flush=True)
                io.require(np.isfinite(prediction).all() and len(fold_rows)==len(ids)*len(actions),'Incomplete OOF predictions')
                io.write_csv(io.OUT/phase/'predictions'/f'{family}_{model_id}.csv',fold_rows)
                io.write_csv(io.OUT/'shared/hyperparameter_selection.csv',hyper)
                io.write_csv(io.OUT/'shared/training_summary.csv',summary)
                io.write_csv(io.OUT/'shared/runtime_summary.csv',runtime)
    return summary,hyper,runtime
