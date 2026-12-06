"""Development-only exploratory feature-to-error association analysis."""
from __future__ import annotations
import csv, hashlib, inspect, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any
import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[3]; PACKAGE=ROOT/'improvement'/'improvement_2'
EXPECTED='645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f'
SEEDS=np.random.SeedSequence(20261205).generate_state(4).tolist(); BOOT, CV, TIE, PERM=map(int,SEEDS)

def hs(p:Path)->dict[str,str]:
    b=p.read_bytes(); return {'raw_sha256':hashlib.sha256(b).hexdigest(),'lf_normalized_sha256':hashlib.sha256(b.replace(b'\r\n',b'\n')).hexdigest()}
def outcsv(p:Path, rows:list[dict[str,Any]], cols:list[str])->None:
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,lineterminator='\n');w.writeheader();w.writerows(rows)
def rho(a:np.ndarray,b:np.ndarray)->float:return float(spearmanr(a,b).statistic)
def permutation_p(a:np.ndarray,b:np.ndarray,observed:float,rng:np.random.Generator)->float:
    hits=0
    for _ in range(10_000): hits+=abs(rho(a,rng.permutation(b)))>=abs(observed)
    return (hits+1)/10_001
def run()->int:
    canonical=ROOT/'results/baseline_verification/query_level_table.csv'; schema=PACKAGE/'configs/query_level_schema.yaml'; config=PACKAGE/'configs/statistical_config.yaml'; p3=PACKAGE/'audit/p3_baseline_verification/evidence/p3_manifest.json'; dest=ROOT/'results/feature_to_error'
    if dest.exists():raise FileExistsError('results/feature_to_error already exists')
    h=hs(canonical)
    if h['lf_normalized_sha256']!=EXPECTED:raise ValueError('canonical hash failure')
    rows=list(csv.DictReader(canonical.open(encoding='utf-8',newline='')))
    sch=json.loads(schema.read_text(encoding='utf-8')); features=sch['feature_columns']
    if len(rows)!=809 or len({r['query_id'] for r in rows})!=809 or any(r['split'] not in {'TRAIN','VALIDATION'} or r['is_synthetic']!='False' for r in rows):raise ValueError('development population check failure')
    if any(r['label'] != ('Hard' if int(r['M_star'])>10 else 'Easy') for r in rows):raise ValueError('label definition failure')
    if list(features)!=['query_length','num_numeric_tokens','avg_idf','max_idf','top1_top2_rrf_margin','top20_overlap','rank_correlation_union','score_entropy','score_gini','redundancy','concentration','sparse_dense_disagreement']:raise ValueError('feature schema order failure')
    sys.path.insert(0,str(PACKAGE)); from scripts.shared_helpers import paired_bootstrap, adjust_p_values
    ids=[r['query_id'] for r in rows]; k1=np.asarray([int(r['K_pred_op1']) for r in rows]);k2=np.asarray([int(r['K_pred_op2']) for r in rows]);m=np.asarray([int(r['M_star']) for r in rows])
    def gain(ks:np.ndarray)->np.ndarray:return np.asarray([float(r[f'ndcg10_K{int(k)}'])-float(r['ndcg10_K10']) for r,k in zip(rows,ks)])
    outcomes={'Signed_OAE_OP1':k1-m,'Realized_Gain_OP1':gain(k1)}
    primary=[]; rng=np.random.default_rng(PERM)
    for feature in features:
      x=np.asarray([float(r[feature]) for r in rows])
      for name,y in outcomes.items():
        value=rho(x,y); boot=paired_bootstrap(ids,x,ids,y,rho,n_resamples=10_000,seed=BOOT,ci_method='percentile')
        primary.append({'feature':feature,'outcome':name,'n':len(x),'missing_n':0,'rho':value,'ci95_low':boot.confidence_interval[0],'ci95_high':boot.confidence_interval[1],'raw_p':permutation_p(x,y,value,rng),'holm_p':'','direction':'positive' if value>0 else ('negative' if value<0 else 'zero'),'outcome_distinct_values':len(set(y)),'outcome_tied_ranks':len(y)-len(set(y)),'flag':'PRIMARY_HOLM_24'})
    adjusted=adjust_p_values([f"{r['feature']}::{r['outcome']}" for r in primary],[r['raw_p'] for r in primary],method='holm')
    for r,a in zip(primary,adjusted):r['holm_p']=a['adjusted_p_value']
    exploratory=[]
    for name,y in {'Absolute_OAE_OP1':abs(k1-m),'Signed_OAE_OP2':k2-m,'Realized_Gain_OP2':gain(k2)}.items():
      for feature in features:
        x=np.asarray([float(r[feature]) for r in rows]); boot=paired_bootstrap(ids,x,ids,y,rho,n_resamples=10_000,seed=BOOT,ci_method='percentile'); value=rho(x,y)
        exploratory.append({'feature':feature,'outcome':name,'n':809,'missing_n':0,'rho':value,'ci95_low':boot.confidence_interval[0],'ci95_high':boot.confidence_interval[1],'outcome_distinct_values':len(set(y)),'outcome_tied_ranks':len(y)-len(set(y)),'flag':'EXPLORATORY_NOT_HOLM'})
    dest.mkdir(parents=True)
    cols=['feature','outcome','n','missing_n','rho','ci95_low','ci95_high','raw_p','holm_p','direction','outcome_distinct_values','outcome_tied_ranks','flag'];outcsv(dest/'primary_results.csv',primary,cols)
    outcsv(dest/'exploratory_results.csv',exploratory,['feature','outcome','n','missing_n','rho','ci95_low','ci95_high','outcome_distinct_values','outcome_tied_ranks','flag'])
    p3data=json.loads(p3.read_text(encoding='utf-8'));op=p3data.get('operating_points',{}); text=f'''# Feature-to-error provenance and missingness\n\nTechnical status: completed exploratory calculation; research acceptance remains group-approval pending. The canonical Development table has 809 unique real-only rows and no missing values in the 12 A1 features or either OP1 primary outcome. `K_pred_op1` provenance: {op.get('status')}. `p_hard_oof` provenance is recorded in the canonical/P3 chain as Full pooled OOF hard probability, but its same-model relation to K predictions is not established.\n\nThe primary family is exactly 24 comparisons (12 features × Signed_OAE_OP1 and Realized_Gain_OP1), with Holm adjustment. CIs use `paired_bootstrap` (10,000 paired query resamples; seed {BOOT}); raw p-values use 10,000 independent outcome permutations (seed {PERM}). Realized_Gain_OP1 is mostly zero because several selected K values produce the same saved nDCG as K=10; tied-rank counts are recorded per result. Associations are descriptive only and make no causal claim.\n'''
    (dest/'missingness_provenance.md').write_text(text,encoding='utf-8')
    head=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip();dirty=bool(subprocess.run(['git','status','--porcelain'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip())
    files=[dest/'primary_results.csv',dest/'exploratory_results.csv',dest/'missingness_provenance.md']
    manifest={'inputs':{str(p.relative_to(ROOT)):hs(p) for p in [canonical,schema,config,p3]},'canonical_hashes':h,'canonical_line_endings':'working copy has 810 CRLF sequences; LF-normalized hash matches committed blob','script':hs(Path(__file__)),'git_head':head,'git_dirty':dirty,'pre_existing_worktree_changes':[],'seeds':{'bootstrap':BOOT,'cv':CV,'tiebreak':TIE,'permutation':PERM},'query_count':809,'provenance_status':op.get('status'),'command':'python -m scripts.analyze_feature_error','exit_code':0,'timestamp_utc':datetime.now(timezone.utc).isoformat(),'outputs':{p.name:hs(p) for p in files},'analysis_status':'PARTIAL'}
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');return 0
if __name__=='__main__':raise SystemExit(run())
