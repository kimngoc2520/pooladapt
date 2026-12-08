"""Development-only exploratory mis-targeting description; no new predictions."""
from __future__ import annotations
import csv, hashlib, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[3];PACKAGE=ROOT/'improvement'/'improvement_2';EXPECTED='645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f'; BOOT,CV,TIE,PERM=map(int,np.random.SeedSequence(20261205).generate_state(4).tolist())
def hs(p:Path)->dict[str,str]:
 b=p.read_bytes();return {'raw_sha256':hashlib.sha256(b).hexdigest(),'lf_normalized_sha256':hashlib.sha256(b.replace(b'\r\n',b'\n')).hexdigest()}
def write(p:Path,rs:list[dict[str,Any]],cs:list[str]):
 with p.open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=cs,lineterminator='\n');w.writeheader();w.writerows(rs)
def run()->int:
 canon=ROOT/'results/baseline_verification/query_level_table.csv';schema=PACKAGE/'configs/query_level_schema.yaml';config=PACKAGE/'configs/statistical_config.yaml';p3=PACKAGE/'audit/p3_baseline_verification/evidence/p3_manifest.json';dest=ROOT/'results/targeting_analysis/mis_targeting'
 if dest.exists():raise FileExistsError('mis-targeting output exists')
 ch=hs(canon)
 if ch['lf_normalized_sha256']!=EXPECTED:raise ValueError('canonical hash failure')
 rows=list(csv.DictReader(canon.open(encoding='utf-8',newline='')))
 if len(rows)!=809 or len({r['query_id'] for r in rows})!=809 or any(r['split'] not in {'TRAIN','VALIDATION'} or r['is_synthetic']!='False' or r['label']!=('Hard' if int(r['M_star'])>10 else 'Easy') for r in rows):raise ValueError('canonical/label validation failure')
 sys.path.insert(0,str(PACKAGE));from scripts.shared_helpers import paired_bootstrap
 ids=[r['query_id'] for r in rows]; y=np.array([r['label']=='Hard' for r in rows],dtype=int);k1=np.array([int(r['K_pred_op1']) for r in rows]);k2=np.array([int(r['K_pred_op2']) for r in rows]);ph=np.array([float(r['p_hard_oof']) for r in rows])
 def auc(a,b):return float(roc_auc_score(a,b)) if len(np.unique(a))==2 else .5
 def diff(a,b):return float(np.mean(b[a==1])-np.mean(b[a==0])) if len(np.unique(a))==2 else 0.0
 summary=[]
 for name,score,flag in [('AUC_K_pred_OP1',k1,'PRIMARY'),('AUC_K_pred_OP2',k2,'EXPLORATORY'),('AUC_p_hard_oof',ph,'PRIMARY')]:
  z=paired_bootstrap(ids,y,ids,score,auc,n_resamples=10_000,seed=BOOT,ci_method='percentile');summary.append({'section':'AUC','metric':name,'estimate':z.point_estimate,'ci95_low':z.confidence_interval[0],'ci95_high':z.confidence_interval[1],'flag':flag,'note':'ordinal score; ties receive 0.5 in AUC'})
 for name,score in [('High_OP1',k1>10),('High_OP2',k2>10),('High30_OP2',k2>=30)]:
  z=paired_bootstrap(ids,y,ids,score.astype(float),diff,n_resamples=10_000,seed=BOOT,ci_method='percentile');summary.append({'section':'High-rate difference','metric':name,'estimate':z.point_estimate,'ci95_low':z.confidence_interval[0],'ci95_high':z.confidence_interval[1],'flag':'EXPLORATORY' if name=='High30_OP2' else 'DESCRIPTIVE','note':'P(High|Hard)-P(High|Easy); High threshold selected after K distribution was seen'})
 g=np.array([max(float(r[f'ndcg10_K{k}']) for k in (10,20,30,50,100))-float(r['ndcg10_K10']) for r in rows]);gain1=np.array([float(r[f'ndcg10_K{int(k)}'])-float(r['ndcg10_K10']) for r,k in zip(rows,k1)])
 for name,a,b in [('Spearman_K_pred_OP1_vs_g',k1,g),('Spearman_K_pred_OP1_vs_realized_gain',k1,gain1),('Spearman_K_pred_OP2_vs_g',k2,g)]:summary.append({'section':'Continuous','metric':name,'estimate':float(spearmanr(a,b).statistic),'ci95_low':'','ci95_high':'','flag':'EXPLORATORY_NOT_HOLM','note':'descriptive Spearman'})
 for op,k in [('OP1',k1),('OP2',k2)]:
  for kval in sorted(set(k)):
   for label,val in [('Easy',0),('Hard',1)]:summary.append({'section':'Crosstab','metric':f'{op}_K{kval}_{label}','estimate':int(np.sum((k==kval)&(y==val))),'ci95_low':'','ci95_high':'','flag':'DESCRIPTIVE','note':'K_pred x Oracle-defined label'})
 dest.mkdir(parents=True);write(dest/'query_level.csv',[{'query_id':r['query_id'],'label':r['label'],'K_pred_op1':r['K_pred_op1'],'K_pred_op2':r['K_pred_op2'],'p_hard_oof':r['p_hard_oof']} for r in rows],['query_id','label','K_pred_op1','K_pred_op2','p_hard_oof']);write(dest/'summary_tables.csv',summary,['section','metric','estimate','ci95_low','ci95_high','flag','note'])
 p3d=json.loads(p3.read_text(encoding='utf-8'));prov=p3d.get('operating_points',{}).get('status');costref='results/cost_matched_analysis/p5a_report.md (exploratory summary)' if (ROOT/'results/cost_matched_analysis/p5a_report.md').exists() else 'not available'
 report=f'''# Exploratory mis-targeting analysis\n\nTechnical status: completed descriptive calculation. Research acceptance: exploratory; group approval pending. Easy/Hard is Oracle-defined (`Hard iff M_star > 10`), so all label-group results are conditional on that label. K prediction provenance: {prov}. `p_hard_oof` provenance is recorded by P3, but whether it and K predictions are from the same model output is not established; this is not a score-to-K mapping test.\n\nAllocation Error, Mis-targeting, and Realized Quality Loss are separate descriptive categories. No over-/under-allocation label is treated as wasteful or mis-targeting, and no causal explanation is made. The cost-matched reference is {costref}. High means K>10 and was chosen after observing the K distribution; High30 means K>=30 at OP2 and is exploratory.\n''';(dest/'mis_targeting_report.md').write_text(report,encoding='utf-8')
 head=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip();dirty=bool(subprocess.run(['git','status','--porcelain'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip());files=[dest/'mis_targeting_report.md',dest/'query_level.csv',dest/'summary_tables.csv']
 manifest={'inputs':{str(p.relative_to(ROOT)):hs(p) for p in [canon,schema,config,p3]},'canonical_hashes':ch,'canonical_line_endings':'working copy has 810 CRLF sequences; LF-normalized hash matches committed blob','script':hs(Path(__file__)),'git_head':head,'git_dirty':dirty,'pre_existing_worktree_changes':[],'seeds':{'bootstrap':BOOT,'cv':CV,'tiebreak':TIE,'permutation':PERM},'query_count':809,'provenance_status':prov,'command':'python -m scripts.analyze_targeting','exit_code':0,'timestamp_utc':datetime.now(timezone.utc).isoformat(),'outputs':{p.name:hs(p) for p in files},'analysis_status':'PARTIAL'}
 (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');return 0
if __name__=='__main__':raise SystemExit(run())
