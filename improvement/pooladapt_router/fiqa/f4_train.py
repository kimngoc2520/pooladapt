"""Sequential, resumable F4A/F4B/F4C training on compact TRAIN-only matrices."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import json
import time
import threading
import traceback
import warnings
import numpy as np
import joblib
import psutil
from threadpoolctl import threadpool_limits
from improvement.pooladapt_router.fiqa.f4_common import *
from improvement.pooladapt_router.src.soft_router import SoftRouter


class MemoryMonitor:
    """Sample actual process RSS every 100 ms; distinguish it from host RAM."""
    def __init__(self) -> None:
        self.peak=0;self.stop_event=threading.Event();self.process=psutil.Process()
        self.thread=threading.Thread(target=self._sample,daemon=True)
    def _sample(self) -> None:
        while not self.stop_event.wait(.1):self.peak=max(self.peak,self.process.memory_info().rss)
    def __enter__(self) -> MemoryMonitor:
        self.peak=self.process.memory_info().rss;self.thread.start();return self
    def __exit__(self,*args: object) -> None:
        self.peak=max(self.peak,self.process.memory_info().rss);self.stop_event.set();self.thread.join()


def targets(q: np.ndarray,case: dict,acts: list[int],gain: bool) -> np.ndarray:
    """Keep observed outcomes strictly in supervision, never in model inputs."""
    if gain:return q[:,[case['actions'][0],case['actions'][2]]]-q[:,[case['anchor']]]
    return q[:,acts]


def select_alpha(x: np.ndarray,q: np.ndarray,groups: list[str],case: dict,acts: list[int],seed: int) -> tuple[float,list[dict],int]:
    """Three-fold grouped inner CV; choose routed objective with frozen alpha ties."""
    assignment=grouped_assignment(groups,3,seed);rows=[]
    for alpha in [.1,1,10,100,1000]:
        pred=np.full((len(x),len(acts)),np.nan)
        for fold in range(3):
            tr=assignment!=fold;va=~tr
            require(not set(g for i,g in enumerate(groups) if tr[i])&set(g for i,g in enumerate(groups) if va[i]),'Inner group leakage')
            pred[va]=QualityRegressor(alpha=alpha).fit(x[tr],q[tr][:,acts]).predict(x[va])
        chosen=route(pred,acts,case,'quality');value=float(np.mean(q[np.arange(len(q)),chosen]-case['penalty']*COSTS[chosen]/100))
        rows.append(dict(alpha=alpha,inner_routed_objective=value,inner_folds=3))
    maximum=max(r['inner_routed_objective'] for r in rows);selected=max(r['alpha'] for r in rows if r['inner_routed_objective']>=maximum-1e-12)
    for row in rows:row['selected']=row['alpha']==selected
    return selected,rows,15


def fit_trial(d: dict,stage: str,case_id: str,model_id: str,train: list[int],held: list[int],tag: str,seed: int,linked_alpha: float | None=None) -> dict:
    """Persist one verified model/prediction bundle; compatible completed fits resume."""
    case=CASES[case_id];spec=MODEL_SPECS[model_id];acts,mask,score_kind=score_layout(case,spec)
    directory=OUT/'models'/stage/case_id/model_id/tag;directory.mkdir(parents=True,exist_ok=True)
    require(not set(train)&set(held),'Trial train/held leakage')
    require(not {d['groups'][i] for i in train}&{d['groups'][i] for i in held},'Trial group leakage')
    binding=dict(protocol_sha256=sha(OUT/'shared/protocol_freeze.json'),train_query_order_sha256=identity([d['ids'][i] for i in train]),held_query_order_sha256=identity([d['ids'][i] for i in held]),model=model_id,case=case_id,seed=seed,linked_alpha=linked_alpha)
    signature=identity(binding);receipt=directory/'complete.json'
    if receipt.exists():
        old=read(receipt);require(old['signature']==signature,'Incompatible existing checkpoint')
        for name,digest in old['files'].items():require(sha(directory/name)==digest,'Checkpoint bytes changed')
        return old
    names=SCHEMAS[spec['features']];validate_schema(names);cols=[SCHEMAS['FULL'].index(name) for name in names]
    tr=np.asarray(train);ho=np.asarray(held,dtype=int);x=d['x'][:,cols];q=d['q'];kind=spec['kind'];gain=kind.startswith('gain_')
    start=time.perf_counter();inner=[];alpha=None;epoch=None;fit_calls=0;selection_calls=0
    try:
        with MemoryMonitor() as memory,threadpool_limits(limits=1):
            if 'mlp' in kind:
                assignment=grouped_assignment([d['groups'][i] for i in tr],3,seed)
                reward=q[tr][:,acts]-case['penalty']*COSTS[acts]/100
                model=SoftRouter(seed,kind=='hard_mlp',160).fit(x[tr],reward,mask,np.flatnonzero(assignment!=0),np.flatnonzero(assignment==0))
                epoch=model.selected_epoch_;inner=model.history_;fit_calls=2
            else:
                if kind=='ridge':alpha,inner,selection_calls=select_alpha(x[tr],q[tr],[d['groups'][i] for i in tr],case,acts,seed)
                elif kind=='gain_ridge':require(linked_alpha is not None,'Gain Ridge requires matched absolute alpha');alpha=linked_alpha
                model=QualityRegressor(alpha=alpha or 1.,family='lightgbm' if 'lightgbm' in kind else 'ridge',seed=seed).fit(x[tr],targets(q[tr],case,acts,gain))
                fit_calls=selection_calls+(len(model.model) if isinstance(model.model,list) else 1)
            fit_seconds=time.perf_counter()-start
            predict_start=time.perf_counter();pred=predict_model(model,x[ho],gain) if len(held) else np.empty((0,len(acts)));predict_seconds=time.perf_counter()-predict_start
            if 'mlp' in kind:model.save(directory/'model');restored=SoftRouter.load(directory/'model')
            else:joblib.dump(model,directory/'model.joblib');restored=joblib.load(directory/'model.joblib')
            probe=x[ho] if len(ho) else x[tr[:min(32,len(tr))]]
            expected=predict_model(model,probe,gain);actual=predict_model(restored,probe,gain)
            require(np.array_equal(expected,actual),'Checkpoint reload parity')
            require(pred.shape==(len(held),len(acts)) and np.isfinite(pred).all(),'OOF shape/numeric')
            np.save(directory/'predictions.npy',pred,allow_pickle=False)
            if hasattr(model,'model') and isinstance(model.model,list):
                np.save(directory/'feature_importances.npy',np.array([m.feature_importances_ for m in model.model]),allow_pickle=False)
        metadata=dict(**binding,signature=signature,status='SUCCESS',research_only=True,validation_status='NOT_VALIDATED',deployable=False,phase=case['phase'],family=case['family'],feature_schema=spec['features'],feature_names=names,actions=acts,feasibility_mask=mask.tolist(),score_kind=score_kind,training_indices=train,held_indices=held,training_size=len(train),heldout_size=len(held),informative_training_queries=int((np.ptp(q[tr][:,case['actions']],axis=1)>1e-12).sum()),selected_alpha=alpha,selected_epoch=epoch,inner_search=inner,inner_selection_fit_calls=selection_calls,estimator_fit_calls=fit_calls,fit_seconds=fit_seconds,predict_seconds=predict_seconds,predict_ms_per_query=1000*predict_seconds/len(held) if held else None,peak_process_rss_bytes=memory.peak,preprocessing='existing R2 fold-training median/scale only; MLP inner stopping preprocessing fit only on inner fit',reload_prediction_parity=True,dependency_versions=read(OUT/'shared/environment_versions.json')['packages'],frozen_source_hashes=read(OUT/'shared/protocol_freeze.json')['source_hashes'],lightgbm_config=protocol()['lightgbm'] if 'lightgbm' in kind else None)
        write_json(directory/'metadata.json',metadata)
        files={path.name:sha(path) for path in directory.iterdir() if path.is_file() and path.name not in ('complete.json','failure.json')}
        result=dict(signature=signature,status='SUCCESS',directory=directory.relative_to(OUT).as_posix(),files=files,model=model_id,case=case_id,stage=stage,tag=tag,training_size=len(train),heldout_size=len(held),selected_alpha=alpha,selected_epoch=epoch,estimator_fit_calls=fit_calls,fit_seconds=fit_seconds,predict_seconds=predict_seconds,peak_process_rss_bytes=memory.peak,seed=seed,actions=acts,score_kind=score_kind)
        write_json(receipt,result)
        print(f'{stage}/{case_id}/{model_id}/{tag}: train={len(train)} fit={fit_seconds:.2f}s',flush=True)
        return result
    except Exception:
        write_json(directory/'failure.json',dict(binding=binding,traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-start));raise


def prediction_from_trial(trial: dict) -> np.ndarray:
    """Load one compact, checksum-bound prediction matrix."""
    return np.load(OUT/trial['directory']/'predictions.npy',allow_pickle=False)


def assemble_oof(trials: list[dict],n: int,path: Path) -> None:
    """Verify exactly one outer prediction per query before publishing aggregate."""
    require(len(trials)==5,'Five outer trials required');acts=trials[0]['actions'];pred=np.full((n,len(acts)),np.nan);seen=np.zeros(n,dtype=int)
    for trial in trials:
        meta=read(OUT/trial['directory']/'metadata.json');ix=np.array(meta['held_indices']);pred[ix]=prediction_from_trial(trial);seen[ix]+=1
    require((seen==1).all() and np.isfinite(pred).all(),'OOF incomplete/duplicate')
    path.parent.mkdir(parents=True,exist_ok=True);np.save(path,pred,allow_pickle=False)


def train() -> None:
    """Run all main, paired learning-curve and exact-size preparation trials."""
    started=time.perf_counter();d=prepare();n=len(d['ids']);all_trials=[];aliases=[]
    with MemoryMonitor() as campaign_memory,threadpool_limits(limits=1):
        for case_id,case in CASES.items():
            for model_id,spec in MODEL_SPECS.items():
                if case['phase']=='f4b' and spec['kind'].startswith('gain_'):continue
                trials=[]
                for fold in range(5):
                    train_ix=np.flatnonzero(d['outer']!=fold).tolist();held=np.flatnonzero(d['outer']==fold).tolist();alpha=None
                    if spec['kind']=='gain_ridge':alpha=read(OUT/'models/main'/case_id/'M2_FULL'/f'fold{fold}'/'metadata.json')['selected_alpha']
                    trial=fit_trial(d,'main',case_id,model_id,train_ix,held,f'fold{fold}',5401+fold,alpha);trials.append(trial);all_trials.append(trial)
                assemble_oof(trials,n,OUT/case['phase']/'predictions'/f'{case_id}_{model_id}.npy')
            write_json(OUT/'shared/training_progress.json',dict(stage='main',case=case_id,completed_trial_count=len(all_trials),elapsed_seconds=time.perf_counter()-started))
        local=read(OUT/'f4c/fold_local_subsets.json')['subsets']
        for case_id in ('a10','a20','b_joint'):
            for model_id in CURVE_MODELS:
                for seed in (5401,5402,5403):
                    for size in ('647','1500','3000','max'):
                        trials=[]
                        for fold in range(5):
                            train_ix=local[str(fold)][str(seed)][size];held=np.flatnonzero(d['outer']==fold).tolist()
                            if size=='max' and (model_id!='M4_SOFT' or seed==5401):
                                trial=read(OUT/'models/main'/case_id/model_id/f'fold{fold}'/'complete.json');aliases.append(dict(stage='curve',case=case_id,model=model_id,seed=seed,size=size,fold=fold,alias_of=trial['directory']))
                            else:
                                fit_seed=seed+fold if model_id=='M4_SOFT' else 5401+fold
                                trial=fit_trial(d,'curve',case_id,model_id,train_ix,held,f'seed{seed}_n{size}_fold{fold}',fit_seed);all_trials.append(trial)
                            trials.append(trial)
                        assemble_oof(trials,n,OUT/'f4c/predictions'/f'{case_id}_{model_id}_seed{seed}_n{size}.npy')
                write_json(OUT/'shared/training_progress.json',dict(stage='curve',case=case_id,model=model_id,completed_trial_count=len(all_trials),elapsed_seconds=time.perf_counter()-started))
        subsets=read(F1/'learning_curve_subsets.json');index={q:i for i,q in enumerate(d['ids'])};exact=[]
        for case_id in ('a10','a20','b_joint'):
            for model_id in CURVE_MODELS:
                shared_full=None
                for seed in (5401,5402,5403):
                    for size in (647,1500,3000,5500):
                        selected=subsets[str(seed)][str(size)]['query_ids'];train_ix=sorted(index[q] for q in selected)
                        if size==5500 and model_id!='M4_SOFT' and shared_full is not None:
                            trial=shared_full;aliases.append(dict(stage='exact',case=case_id,model=model_id,seed=seed,size=size,alias_of=trial['directory']))
                        else:
                            trial=fit_trial(d,'exact',case_id,model_id,train_ix,[],f'seed{seed}_n{size}',seed if model_id=='M4_SOFT' else 5401);all_trials.append(trial)
                            if size==5500 and model_id!='M4_SOFT':shared_full=trial
                        exact.append(dict(case=case_id,model=model_id,subset_seed=seed,requested_size=size,actual_size=len(train_ix),cohort_sha256=identity([d['ids'][i] for i in train_ix]),directory=trial['directory'],status='RESEARCH_ONLY NOT_VALIDATED NOT_DEPLOYABLE',evaluated=False))
                write_json(OUT/'shared/training_progress.json',dict(stage='exact',case=case_id,model=model_id,completed_trial_count=len(all_trials),elapsed_seconds=time.perf_counter()-started))
        elapsed=time.perf_counter()-started
    unique={trial['directory']:trial for trial in all_trials}
    write_json(OUT/'f4c/exact_size_checkpoint_manifest.json',dict(checkpoints=exact,original_subsets_sha256=sha(F1/'learning_curve_subsets.json'),no_dev_access=True,no_in_sample_generalization_scores=True))
    write_json(OUT/'f4c/f5_evaluation_readiness.json',dict(status='PREPARED_NOT_EVALUATED',common_future_cohort='500 FiQA DEV queries; access not authorized in F4',checkpoints=len(exact),independent_protocol_required=True,production_activation=False))
    write_json(OUT/'models/model_inventory.json',dict(trials=list(unique.values()),aliases=aliases,exact_bundles=len(exact),research_only=True))
    write_json(OUT/'shared/campaign_runtime.json',dict(elapsed_seconds=elapsed,peak_process_rss_sampled_bytes=campaign_memory.peak,rss_sample_period_seconds=.1,unique_saved_model_trials=len(unique),estimator_fit_calls=sum(t['estimator_fit_calls'] for t in unique.values()),cpu_threads=1,cpu_only=True,includes_environment_and_input_preparation=True,includes_reporting=False))
    print('F4 TRAINING COMPLETE '+json.dumps(read(OUT/'shared/campaign_runtime.json')),flush=True)


if __name__=='__main__':
    warnings.filterwarnings('ignore',message='X does not have valid feature names')
    train()
