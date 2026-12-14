"""Frozen pilot runtime, strict TRAIN feature I/O and label-free selection."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[3]
SHARED=Path(r'D:\NAM 4\pooladapt')
BASE=ROOT/'improvement/improvement_2C'
OUT=ROOT/'results/improvement_2C'
DEPS=ROOT/'.pilot-deps'
SHARED_LIBS=SHARED/'.venv/Lib/site-packages'
sys.path.insert(0,str(SHARED_LIBS))
sys.path.insert(0,str(DEPS))
sys.path.insert(0,str(ROOT))
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='2'
os.environ['MPLCONFIGDIR']=str(OUT/'2c_4/.mplconfig')
import numpy as np
from common import Telemetry, fingerprint, require, read_csv, write_csv, write_json, metrics, historical
CONFIG_PATH=BASE/'configs/2c_pilot_config.yaml'
PROTOCOL_PATH=BASE/'docs/2c_training_protocol.md'
CONFIG=json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
CANDIDATE=CONFIG['candidate_features']
FULL=CANDIDATE+CONFIG['pool_features']+CONFIG['relative_features']
SCHEMAS={'M0':['rrf_rank'],'M1':FULL,'M2':CANDIDATE,'M3':FULL}
FEATURE_PATH=SHARED/'results/phase2/01_candidate_logging/candidate_features.csv'
POOL_PATH=SHARED/'results/phase2/01_candidate_logging/pool_features.csv'
IDS_PATH=SHARED/'data/scifact/splits/train_query_ids.txt'
LABEL_PATH=OUT/'2c_1/train/utility_labels.csv'


def sha(path: Path) -> str:
    """Hash without interpreting artifact outcomes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_freeze() -> dict[str,Any]:
    """Fail closed if pre-training protocol/config or historical artifacts change."""
    freeze=json.loads((OUT/'2c_3/pilot_protocol_freeze.json').read_text(encoding='utf-8'))
    require(sha(CONFIG_PATH)==freeze['config']['sha256'] and sha(PROTOCOL_PATH)==freeze['protocol']['sha256'],'Pilot freeze changed')
    for record in freeze['historical_artifacts']:
        require(sha(Path(record['path']))==record['sha256'],'Historical artifact changed: '+record['path'])
    return freeze


def train_ids() -> list[str]:
    """Read only the verified TRAIN membership list."""
    ids=IDS_PATH.read_text(encoding='utf-8-sig').split()
    require(len(ids)==647 and len(set(ids))==647,'Invalid TRAIN membership')
    return sorted(ids,key=int)


def stream_train(path: Path, ids: set[str], query_field: str='query_id', delimiter: str=',') -> list[dict[str,str]]:
    """Filter by TRAIN ID before retaining or numerically inspecting other fields."""
    with path.open(encoding='utf-8-sig',newline='') as handle:
        return [r for r in csv.DictReader(handle,delimiter=delimiter) if r[query_field] in ids]


def group_folds(ids: list[str]) -> dict[str,int]:
    """Assign complete queries deterministically, with no access to outcomes."""
    shuffled=sorted(ids,key=int)
    random.Random(CONFIG['seed']).shuffle(shuffled)
    return {q:i%CONFIG['folds'] for i,q in enumerate(shuffled)}


def number(value: str) -> float:
    """Keep absent pre-reranking values missing until fold-local preprocessing."""
    result=float(value) if value!='' else float('nan')
    require(not math.isinf(result),'Infinite feature')
    return result


def query_features(pool: list[dict[str,str]], context: dict[str,str]) -> np.ndarray:
    """Build all 80 candidate feature vectors using only one original query pool."""
    require(len(pool)==100 and [int(r['rrf_rank']) for r in pool]==list(range(1,101)),'Invalid original pool ranks')
    require(len({r['doc_id'] for r in pool})==100,'Duplicate pool IDs')
    numeric=[{f:number(r[f]) for f in CANDIDATE if f!='signed_rank_displacement'} for r in pool]
    score_stats={}
    for field in ('bm25_score','dense_score','rrf_score'):
        values=np.asarray([r[field] for r in numeric],dtype=float)
        available=values[np.isfinite(values)]
        require(len(available)>0,'No available score values: '+field)
        score_stats[field]=(available,float(available.mean()),float(available.std()))
    result=[]
    for i in range(20,100):
        r=numeric[i].copy()
        br,dr=r['bm25_rank'],r['dense_rank']
        r['signed_rank_displacement']=br-dr if math.isfinite(br) and math.isfinite(dr) else float('nan')
        for f in CONFIG['pool_features']: r[f]=number(context[f])
        r['local_rrf_margin']=number(pool[i]['local_rrf_margin'])
        for field,(available,mean,std) in score_stats.items():
            value=r[field]
            r[field+'_pool_z']=(value-mean)/std if math.isfinite(value) and std>0 else 0. if math.isfinite(value) else float('nan')
            r[field+'_pool_percentile']=float((np.count_nonzero(available<value)+.5*np.count_nonzero(available==value))/len(available)) if math.isfinite(value) else float('nan')
        result.append([r[f] for f in FULL])
    return np.asarray(result,dtype=float)


def load_features() -> tuple[np.ndarray,list[dict[str,Any]],dict[str,list[dict[str,str]]],dict[str,float],dict[str,Any]]:
    """Audit pre-CE artifacts and construct predictors without opening labels or CE."""
    ids=train_ids(); allowed=set(ids)
    verification=json.loads((OUT/'2c_0/artifact_verification.json').read_text(encoding='utf-8'))
    for name,path in [('candidate_features',FEATURE_PATH),('pool_features',POOL_PATH),('train_query_ids',IDS_PATH)]:
        require(sha(path)==verification['hashes'][name]['raw_sha256'],'Input fingerprint changed: '+name)
    rows=stream_train(FEATURE_PATH,allowed)
    pool_rows=stream_train(POOL_PATH,allowed)
    contexts={r['query_id']:r for r in pool_rows}
    require(len(pool_rows)==647 and set(contexts)==allowed,'TRAIN pool-context alignment failure')
    pools={q:[] for q in ids}
    for r in rows:
        pools[r['query_id']].append(r)
        for f in ('bm25_rank','dense_rank','bm25_score','dense_score','rrf_rank','rrf_score','rank_displacement','local_rrf_margin'):
            if r[f]!='': require(math.isfinite(float(r[f])), 'Nonfinite logged feature: '+f)
        for source in ('bm25','dense'):
            require((r[source+'_rank']=='')==(r[source+'_score']==''),'Source rank/score missingness mismatch')
    matrices=[]; metadata=[]; overhead={}
    for q in ids:
        pool=sorted(pools[q],key=lambda r:int(r['rrf_rank'])); pools[q]=pool
        require(len(pool)==100,'Incorrect TRAIN pool size')
        for i,r in enumerate(pool):
            expected=sum(1/(60+int(r[f])) for f in ('bm25_rank','dense_rank') if r[f])
            require(abs(float(r['rrf_score'])-expected)<=1e-12,'RRF score mismatch')
            if i<99: require(abs(float(r['local_rrf_margin'])-(float(r['rrf_score'])-float(pool[i+1]['rrf_score'])))<=1e-12,'Local margin mismatch')
            else: require(r['local_rrf_margin']=='','Terminal margin not missing')
            br,dr=r['bm25_rank'],r['dense_rank']
            require((r['rank_displacement']=='' if not(br and dr) else abs(float(r['rank_displacement'])-abs(int(br)-int(dr)))<=1e-12),'Displacement mismatch')
        for f in CONFIG['pool_features']:
            if contexts[q][f]!='': require(math.isfinite(float(contexts[q][f])),'Nonfinite logged pool feature')
        start=time.perf_counter()
        matrix=query_features(pool,contexts[q])
        overhead[q]=(time.perf_counter()-start)*1000
        matrices.append(matrix)
        metadata.extend(dict(query_id=q,candidate_id=r['doc_id'],original_rrf_rank=int(r['rrf_rank'])) for r in pool[20:])
    X=np.vstack(matrices)
    require(X.shape==(51760,len(FULL)) and not np.isinf(X).any(),'Invalid feature matrix')
    fields=[]
    for i,f in enumerate(FULL):
        values=X[:,i]; finite=values[np.isfinite(values)]
        kind='candidate' if f in CANDIDATE else 'pool' if f in CONFIG['pool_features'] else 'relative'
        fields.append(dict(feature=f,level=kind,eligible_rows=len(values),missing=int(np.isnan(values).sum()),
            missing_percent=float(np.isnan(values).mean()*100),minimum=float(finite.min()) if len(finite) else None,
            maximum=float(finite.max()) if len(finite) else None,
            source='logged pre-CE field' if f not in ('signed_rank_displacement',) and not f.endswith(('_pool_z','_pool_percentile')) else 'deterministic within-query derivation'))
    audit={'status':'PASSED','eligible_candidates':51760,'queries':647,'fields':fields,
        'model_raw_schemas':SCHEMAS,'definitions':str(PROTOCOL_PATH),
        'predictor_exclusions':['ce_score','qrels','utility','utility_sign','oracle_choice','query_id','doc_id','candidate_id','baseline_ndcg_at_10'],
        'features_constructed_before_label_load':True,'preprocessing_fit_scope':'training folds only',
        'pool_statistics_scope':'same query original 100 candidates, available values only, no CE/qrels',
        'provenance_limitations':['Logged feature generator commit unavailable; formulas and fingerprints checked.',
                                  'Cache remains OBSERVED_ONLY; feature source is pre-CE.'],
        'validation_outcomes_accessed':False,'test_accessed':False}
    return X,metadata,pools,overhead,audit


def load_targets(metadata: list[dict[str,Any]]) -> np.ndarray:
    """Read signed TRAIN targets after predictor construction and align exactly."""
    manifest=json.loads((OUT/'2c_1/train/utility_label_manifest.json').read_text(encoding='utf-8'))
    require(sha(LABEL_PATH)==manifest['labels']['raw_sha256'],'TRAIN label hash mismatch')
    rows=read_csv(LABEL_PATH)
    targets={}
    for r in rows:
        key=(r['query_id'],r['candidate_id'])
        require(r['split']=='TRAIN' and key not in targets and int(r['budget_k'])==20,'Invalid TRAIN label mapping')
        require(math.isfinite(float(r['utility'])),'Nonfinite target')
        targets[key]=float(r['utility'])
    keys=[(r['query_id'],r['candidate_id']) for r in metadata]
    require(len(targets)==len(keys)==51760 and set(targets)==set(keys),'Target-feature coverage mismatch')
    return np.asarray([targets[key] for key in keys],dtype=float)


class FoldPreprocessor:
    """Small explicit median imputer/scaler fit only on training rows."""
    def __init__(self,scale: bool=False,indicators: bool=True) -> None:
        self.scale=scale; self.indicators=indicators

    def fit(self,X: np.ndarray) -> FoldPreprocessor:
        """Fit one fold without any validation-query statistics."""
        self.median=np.asarray([float(np.median(c[np.isfinite(c)])) if np.isfinite(c).any() else 0. for c in X.T])
        transformed=self._impute(X)
        self.mean=transformed.mean(axis=0) if self.scale else np.zeros(transformed.shape[1])
        sd=transformed.std(axis=0) if self.scale else np.ones(transformed.shape[1])
        self.sd=np.where(sd>0,sd,1.)
        return self

    def _impute(self,X: np.ndarray) -> np.ndarray:
        missing=~np.isfinite(X)
        values=np.where(missing,self.median,X)
        return np.hstack([values,missing.astype(float)]) if self.indicators else values

    def transform(self,X: np.ndarray) -> np.ndarray:
        """Apply saved training statistics without mutating state."""
        return (self._impute(X)-self.mean)/self.sd

    def state(self) -> dict[str,Any]:
        """Serialize fitted preprocessing for exact fold reproduction."""
        return dict(scale=self.scale,indicators=self.indicators,median=self.median.tolist(),mean=self.mean.tolist(),sd=self.sd.tolist())


def choose_candidate(candidate_ids: list[str],ranks: list[int],predictions: np.ndarray) -> str | None:
    """Select label/CE-free by max prediction, lower RRF rank tie; threshold zero."""
    require(len(candidate_ids)==len(ranks)==len(predictions)==80,'Selector requires 80 eligible candidates')
    require(len(set(candidate_ids))==80 and sorted(ranks)==list(range(21,101)),'Invalid selector candidate mapping')
    require(np.isfinite(predictions).all(),'Nonfinite predictions')
    index=min(range(80),key=lambda i:(-float(predictions[i]),ranks[i]))
    return candidate_ids[index] if float(predictions[index])>0. else None


def logical_subset(pool: list[dict[str,Any]],selected: str | None) -> list[dict[str,Any]]:
    """Preserve original ranks1-19 and exactly 20 distinct logical CE pairs."""
    require(len(pool)==100 and [int(r['rrf_rank']) for r in pool]==list(range(1,101)),'Invalid evaluator pool')
    if selected is None: subset=pool[:20]
    else:
        matches=[r for r in pool[20:] if r['doc_id']==selected]
        require(len(matches)==1,'Selection outside rank21-100')
        subset=pool[:19]+matches
    require(len(subset)==20 and len({r['doc_id'] for r in subset})==20,'Budget or ID failure')
    return subset


def source_manifest(stage: str,resources: dict[str,Any],inputs: list[Path]) -> None:
    """Fingerprint pilot-only outputs and exact sources without changing old stages."""
    directory=OUT/stage
    files=[p for p in sorted(directory.rglob('*')) if p.is_file() and p.name!='manifest.json' and '.mplconfig' not in p.parts]
    write_json(directory/'manifest.json',{'stage':stage,'resources':resources,'config':fingerprint(CONFIG_PATH),
        'protocol':fingerprint(PROTOCOL_PATH),'sources':[fingerprint(BASE/'scripts'/name) for name in ('pilot_core.py','train_pilot.py','evaluate_pilot.py','run_bounded_pilot.py')],
        'tests':fingerprint(BASE/'tests/test_pilot.py'),'inputs':[fingerprint(p) for p in inputs],
        'outputs':[fingerprint(p) for p in files], 'validation_outcomes_accessed':False,'test_accessed':False})
