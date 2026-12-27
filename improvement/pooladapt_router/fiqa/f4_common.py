"""TRAIN-only F4 contracts, compact data access and isolated research I/O."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import csv
import json
import platform
import random
import subprocess
import hashlib
import time
import importlib.metadata
import numpy as np
from improvement.pooladapt_router.fiqa.common import read,sha,identity,atomic,require,csv_rows,csv_write
from improvement.pooladapt_router.src.features import SCHEMAS,COSTS,validate_schema
from improvement.pooladapt_router.src.training import grouped_assignment,predict_model
from improvement.pooladapt_router.src.router_models import QualityRegressor,decisions
from improvement.pooladapt_router.src.oracle import winners

OUT=ROOT/'results/pooladapt_router/fiqa/f4'
F3=ROOT/'results/pooladapt_router/fiqa/f2_f3'
F1=ROOT/'results/pooladapt_router/fiqa/f1'
IMP=F3/'imports/run_v1'
MODEL_SPECS={
 'M1_QUERY':dict(kind='ridge',features='QUERY'),
 'M2_FULL':dict(kind='ridge',features='FULL'),
 'M2P_POOL':dict(kind='ridge',features='POOL'),
 'M2D_NO_DIVERSITY':dict(kind='ridge',features='FULL_NO_DIVERSITY'),
 'M3_QUERY':dict(kind='lightgbm',features='QUERY'),
 'M3_FULL':dict(kind='lightgbm',features='FULL'),
 'M3_POOL':dict(kind='lightgbm',features='POOL'),
 'M4_SOFT':dict(kind='soft_mlp',features='FULL'),
 'M5_HARD':dict(kind='hard_mlp',features='FULL'),
 'M6_GAIN_RIDGE':dict(kind='gain_ridge',features='FULL'),
 'M6_GAIN_LGB':dict(kind='gain_lightgbm',features='FULL')}
CURVE_MODELS=['M1_QUERY','M2_FULL','M3_QUERY','M3_FULL','M4_SOFT']
CASES={
 'a10':dict(phase='f4a',family='selection',cap=10,penalty=0.,actions=[1,4,7],anchor=4),
 'a20':dict(phase='f4a',family='selection',cap=20,penalty=0.,actions=[2,5,8],anchor=5),
 'b_prefix':dict(phase='f4b',family='prefix',cap=50,penalty=.05,actions=[0,1,2,3],anchor=5),
 'b_anchor':dict(phase='f4b',family='anchor',cap=50,penalty=.05,actions=[0,4,5,6],anchor=5),
 'b_coverage':dict(phase='f4b',family='coverage',cap=50,penalty=.05,actions=[0,7,8,9],anchor=5),
 'b_joint':dict(phase='f4b',family='joint',cap=50,penalty=.05,actions=list(range(10)),anchor=5)}


def write_json(path: Path,value: object) -> None:
    """Write only owned F4 outputs."""
    require(path.resolve().is_relative_to(OUT.resolve()),'F4 output escaped root');atomic(path,value)


def write_csv(path: Path,rows: list[dict]) -> None:
    """Publish a nonempty, small derived research table."""
    require(path.resolve().is_relative_to(OUT.resolve()),'F4 CSV escaped root');csv_write(path,rows)


def git(*args: str) -> str:
    """Inspect Git without refreshing its index."""
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def load_data() -> dict:
    """Verify compact F3 matrices and TRAIN contracts; never open CE/DEV/TEST."""
    manifest=read(F3/'manifest.json'); receipt=read(IMP/'import_receipt.json'); cohort=read(F1/'train_cohort_manifest.json')
    require(manifest['status']==receipt['status']=='COMPLETE' and cohort['split']=='TRAIN','Verified TRAIN input required')
    paths=['analysis/quality_matrix.npy','analysis/feature_matrix.npy','analysis/cost_vector.npy','analysis/cost_matrix.npy','analysis/full100_quality.npy','analysis/query_order.json','analysis/action_definitions.json','analysis/action_outcomes.csv','analysis/full100_references.csv']
    checks={}
    for name in paths:
        actual=sha(IMP/name);require(actual==manifest['files']['imports/run_v1/'+name]['sha256'],'F3 input SHA '+name);checks[name]=actual
    ids=read(IMP/'analysis/query_order.json'); require(ids==cohort['query_order'] and len(set(ids))==5500,'Query order')
    x=np.load(IMP/'analysis/feature_matrix.npy',allow_pickle=False);q=np.load(IMP/'analysis/quality_matrix.npy',allow_pickle=False)
    metrics=np.load(F3/'analysis/verified_quality_metrics.npy',allow_pickle=False)
    require(sha(F3/'analysis/verified_quality_metrics.npy')==manifest['files']['analysis/verified_quality_metrics.npy']['sha256'],'Verified metric SHA')
    require(x.shape==(5500,16) and q.shape==(5500,10) and metrics.shape==(5500,11,3),'Matrix shapes')
    require(not np.isinf(x).any() and np.isfinite(q).all() and np.isfinite(metrics).all() and np.allclose(metrics[:,:10,0],q,rtol=0,atol=1e-12),'Numeric/alignment contract')
    config=read(F1/'final_upload_v1/execution_config.json');require(config['feature_schemas']==SCHEMAS,'Feature order')
    definitions=read(IMP/'analysis/action_definitions.json');require([a['id'] for a in definitions]==[f'A{i}' for i in range(10)]+['REF_FULL'],'Frozen actions')
    require(np.array_equal(np.load(IMP/'analysis/cost_vector.npy')*100,COSTS),'Logical costs')
    for j,row in enumerate(csv_rows(IMP/'analysis/action_outcomes.csv')):
        i,a=divmod(j,10);require(row['query_id']==ids[i] and row['action']==f'A{a}' and abs(float(row['ndcg'])-q[i,a])<1e-12,'Outcome row alignment')
    require(j+1==55000,'Outcome row count')
    for j,row in enumerate(csv_rows(IMP/'analysis/full100_references.csv')):
        require(row['query_id']==ids[j] and abs(float(row['ndcg'])-metrics[j,10,0])<1e-12,'Reference alignment')
    require(j+1==5500,'Reference count')
    texts=read(F1/'prepared_train/train_queries.json');require([r['query_id'] for r in texts]==ids,'TRAIN query IDs')
    groups=[hashlib.sha256(' '.join(r['query'].lower().split()).encode()).hexdigest() for r in texts]
    outer=grouped_assignment(groups,5,5401)
    return dict(ids=ids,x=x,q=q,metrics=metrics,groups=groups,outer=outer,input_hashes=checks,definitions=definitions)


def nested_indices(indices: np.ndarray,sizes: list[int],seed: int,groups: list[str]) -> dict[str,list[int]]:
    """Outcome-independent nested whole-group prefixes inside one outer TRAIN fold."""
    buckets={}
    for i in indices: buckets.setdefault(groups[int(i)],[]).append(int(i))
    ordered=sorted(buckets);random.Random(seed).shuffle(ordered)
    result={};chosen=[];position=0
    for size in sizes:
        target=len(indices) if size==-1 else min(size,len(indices))
        while len(chosen)<target and position<len(ordered):chosen.extend(buckets[ordered[position]]);position+=1
        result['max' if size==-1 else str(size)]=sorted(chosen)
    return result


def score_layout(case: dict,spec: dict) -> tuple[list[int],np.ndarray,str]:
    """Sort hard-label columns by cost/action and distinguish logits from quality."""
    acts=list(range(10)) if 'mlp' in spec['kind'] and case['phase']=='f4b' else case['actions']
    acts=sorted(acts,key=lambda a:(COSTS[a],a)); mask=np.isin(acts,case['actions'])
    kind='routing_logit' if 'mlp' in spec['kind'] else 'relative_gain' if spec['kind'].startswith('gain_') else 'quality'
    return acts,mask,kind


def route(pred: np.ndarray,acts: list[int],case: dict,kind: str,cap: int | None=None,penalty: float | None=None) -> np.ndarray:
    """Use the historical decision implementation with an explicit family mask."""
    keep=[j for j,a in enumerate(acts) if a in case['actions']]
    return decisions(pred[:,keep],[acts[j] for j in keep],COSTS,case['cap'] if cap is None else cap,case['penalty'] if penalty is None else penalty,kind)


def protocol() -> dict:
    """Return the complete prespecified F4 design before any actual model fit."""
    return dict(version='F4-v1',research_questions=['Does pool information improve routing beyond strong Anchor?','Does more within-domain training improve paired held-out outcomes?'],scope='EXPLORATORY_TRAIN_ONLY; aggregate outcomes previously inspected',seed=5401,seeds=[5401,5402,5403],outer_folds=5,inner_folds=3,grouping='SHA256 normalized TRAIN query text; query identities retained together; no duplicates found in actual cohort',feature_schemas=SCHEMAS,models=MODEL_SPECS,cases=CASES,alpha_grid=[.1,1,10,100,1000],alpha_ties='largest alpha within 1e-12 of best inner routed objective',ridge='existing R2 FoldPreprocessor + Ridge(solver=svd)',lightgbm=dict(version='4.6.0',n_estimators=80,max_depth=2,num_leaves=4,min_child_samples=30,learning_rate=.04,reg_lambda=2.,reg_alpha=.1,n_jobs=1,deterministic=True,force_col_wise=True,search='single fixed R2 configuration; no outcome-based grid expansion'),mlp=dict(architecture=[32,16],dropout=.1,optimizer='AdamW',lr=.003,weight_decay=.01,max_epochs=160,patience=20,temperature=.1,selection='existing R2 inner-stop loss then refit all training rows',joint_outputs=10,masked=True,sensitivity='Only matching primary cap50 lambda0.05; no posthoc logit cost adjustments'),gain_models='F4A only; gain Ridge reuses matched absolute FULL alpha to test linear equivalence; gain LGB fixed independent action regressors',budgets=[10,20,50],lambda_grid=[0,.01,.025,.05,.1],tie_breaking='exact predicted utility ties: smaller K then frozen action ID',primary_comparisons=[dict(id='C1',case='a10',left='M2_FULL',right='Anchor10',metric='ndcg'),dict(id='C2',case='a20',left='M2_FULL',right='Anchor20',metric='ndcg'),dict(id='C3',case='a10',left='M2_FULL',right='M1_QUERY',metric='ndcg'),dict(id='C4',case='b_joint',left='M2_FULL',right='b_prefix/M2_FULL',metric='reward'),dict(id='C5',case='b_joint',left='M2_FULL',right='b_anchor/M2_FULL',metric='reward'),dict(id='C6',case='b_joint',left='M2_FULL',right='FoldBestStatic',metric='reward'),dict(id='C7',case='curve/a10',left='max/M2_FULL',right='647/M2_FULL',metric='ndcg'),dict(id='C8',case='curve/b_joint',left='max/M2_FULL',right='647/M2_FULL',metric='reward')],statistics=dict(bootstrap=10000,randomizations=10000,seed=5401,ci=.95,alpha=.05,primary_family='Holm across C1-C8',secondary_family='Holm across prespecified F4A secondary method-vs-Anchor contrasts and F4B secondary joint-vs-AnchorBudget contrasts, reported separately',unit='query; repeated-seed outcome differences averaged within query before inference',limitation='conditional on saved OOF fits; overlapping training folds; exploratory'),curve=dict(models=CURVE_MODELS,cases=['a10','a20','b_joint'],sizes=[647,1500,3000,'max_outer_train'],seeds=[5401,5402,5403],evaluation='identical outer held-out cohort per fold/size/seed; all 5500 get paired OOF',hyperparameters='nested tuning using only each selected subset',deduplication='max reuses main deterministic fits and seed5401 MLP; other MLP seeds refit; exact5500 deterministic fits deduplicated, MLP repetitions retained'),exact_size=dict(sizes=[647,1500,3000,5500],seeds=[5401,5402,5403],models=CURVE_MODELS,cases=['a10','a20','b_joint'],evaluation='NONE; RESEARCH_ONLY NOT_VALIDATED NOT_DEPLOYABLE'),advancement=dict(f4a='primary gain>=0.005; positive CI lower bound; Holm p<0.05; no leakage/budget violations',f4b='positive primary reward evidence against BOTH training-fold best static and Anchor-only Budget FULL Ridge; Holm p<0.05; no budget violations; disclose quality/cost',f4c='C7/C8 paired improvements assessed separately, no causal cross-domain claim',secondary='candidate only for newly frozen independent validation; never automatic production promotion'),missingness='keep all 5500; fold-training medians, all-missing->0; fold-training standardization; no target filtering',failure='persist failed trial with traceback; do not silently drop; complete independent trials; no retroactive tuning')


def prepare() -> dict:
    """Snapshot preservation, validate environment and freeze immutable F4 inputs."""
    d=load_data()
    for folder in ('shared','f4a','f4b','f4c','diagnostics','comparison','models','figures','reports'): (OUT/folder).mkdir(parents=True,exist_ok=True)
    baseline=OUT/'shared/preservation_baseline.json'
    if not baseline.exists():
        roots=[ROOT/'results/pooladapt_router/r1',ROOT/'results/pooladapt_router/r2',F1]
        files=[p for base in roots for p in base.rglob('*') if p.is_file()]
        files += [p for base in [F3/'analysis',F3/'comparison',F3/'verification',F3/'reports',F3/'kaggle_output'] for p in base.rglob('*') if p.is_file()]
        files += [F3/'manifest.json',IMP/'manifest.json',IMP/'import_receipt.json']
        # Preserve existing tracked changes and all prior research source bytes.
        changed=[ROOT/name for name in git('diff','--name-only').splitlines() if (ROOT/name).is_file()]
        files += changed+[p for p in (ROOT/'improvement/pooladapt_router').rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('f4') and p.suffix in ('.py','.json','.yaml','.md')]
        write_json(baseline,dict(files={p.relative_to(ROOT).as_posix():sha(p) for p in set(files)},head=git('rev-parse','HEAD'),branch=git('branch','--show-current'),index_sha256=sha(ROOT/'.git/index'),git_status=git('status','--porcelain=v1')))
    import lightgbm,torch,psutil,joblib
    from threadpoolctl import threadpool_limits,threadpool_info
    rng=np.random.default_rng(5401);xx=rng.normal(size=(80,4));yy=xx[:,0]-.5*xx[:,1]
    with threadpool_limits(limits=1):
        model=lightgbm.LGBMRegressor(n_estimators=10,max_depth=2,num_leaves=4,min_child_samples=5,n_jobs=1,verbosity=-1,random_state=5401).fit(xx,yy)
        pred=model.predict(xx);require(pred.shape==(80,) and np.isfinite(pred).all() and np.std(pred)>0,'LightGBM synthetic fit')
    env=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),cpu_execution_only=True,cpu_count=psutil.cpu_count(),host_ram_bytes=psutil.virtual_memory().total,threads=1,packages={name:importlib.metadata.version(name) for name in ['numpy','scipy','scikit-learn','lightgbm','torch','matplotlib','pandas','joblib','threadpoolctl','psutil']},torch_cuda_version=torch.version.cuda,lightgbm_synthetic_fit='PASS',lightgbm_source='official lightgbm-4.6.0-py3-none-win_amd64.whl from https://pypi.org/simple; installed only in .f4-env',dependency_reuse='Read-only .pth references to existing .task-report-env and .venv; no existing packages modified')
    write_json(OUT/'shared/environment_versions.json',env)
    write_json(OUT/'shared/input_manifest.json',dict(dataset='fiqa',split='TRAIN',query_count=len(d['ids']),query_order_sha256=identity(d['ids']),feature_matrix_shape=list(d['x'].shape),quality_matrix_shape=list(d['q'].shape),input_hashes=d['input_hashes'],metrics_sha256=sha(F3/'analysis/verified_quality_metrics.npy'),f3_manifest_sha256=sha(F3/'manifest.json'),ce_provenance=read(F3/'verification/completeness_report.json')['ce_provenance'],forbidden_inputs='No CE scores, labels, outcomes, IDs or Oracle data in predictors; targets remain separate',duplicate_text_groups=len(d['ids'])-len(set(d['groups']))))
    write_json(OUT/'shared/feature_contract.json',dict(schemas=SCHEMAS,definitions=read(F1/'feature_compatibility_report.json'),missing_counts=dict(zip(SCHEMAS['FULL'],np.isnan(d['x']).sum(axis=0).tolist())),normalization='training-fold-only R2 FoldPreprocessor'))
    write_csv(OUT/'shared/fold_assignments.csv',[dict(query_id=q,group_sha256=d['groups'][i],outer_fold=int(d['outer'][i])) for i,q in enumerate(d['ids'])])
    local={}
    for fold in range(5):
        tr=np.flatnonzero(d['outer']!=fold);held=np.flatnonzero(d['outer']==fold)
        local[str(fold)]={str(seed):nested_indices(tr,[647,1500,3000,-1],seed,d['groups']) for seed in (5401,5402,5403)}
        require(not set(d['groups'][i] for i in tr)&set(d['groups'][i] for i in held),'Outer group leakage')
    write_json(OUT/'f4c/fold_local_subsets.json',dict(unit='zero-based F4 TRAIN query-order indices',subsets=local,held_out_cohort='common five-fold assignment, 5500 total; all nested sets subset of outer training'))
    original=read(F1/'learning_curve_subsets.json');require(original==read(IMP/'learning_curve_subsets.json'),'Original nested manifests')
    write_json(OUT/'shared/training_subset_manifest.json',dict(original_sha256=sha(F1/'learning_curve_subsets.json'),original_subsets=original,derived_fold_local_sha256=sha(OUT/'f4c/fold_local_subsets.json')))
    p=protocol();p['input_manifest_sha256']=sha(OUT/'shared/input_manifest.json');p['source_hashes']={path.relative_to(ROOT).as_posix():sha(path) for path in [Path(__file__),Path(__file__).with_name('f4_train.py')]};p['reused_source_hashes']={str(path.relative_to(ROOT)):sha(path) for path in (ROOT/'improvement/pooladapt_router/src').glob('*.py')}
    frozen=OUT/'shared/protocol_freeze.json'
    if frozen.exists():require(read(frozen)==p,'Frozen protocol/source/input changed; use a separately reviewed version')
    else:write_json(frozen,p)
    print('F4 frozen; LightGBM synthetic fit PASS; compact TRAIN inputs verified',flush=True)
    return d
