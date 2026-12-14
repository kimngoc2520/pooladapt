"""2C.5 read-only evidence consolidation. Never imports or runs experiment modules."""
from __future__ import annotations
import ast,csv,hashlib,json,math,re,statistics,subprocess
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
from typing import Any
ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'improvement/improvement_2C';R=ROOT/'results/improvement_2C';D=R/'2c_5';F=BASE/'docs/final';SHARED=Path(r'D:\NAM 4\pooladapt')


def require(ok: bool,message: str) -> None:
    """Fail on inconsistent evidence without changing it."""
    if not ok:raise ValueError(message)


def read_json(path: Path) -> Any:
    """Read explicitly selected metadata; never open held-out outcome files."""
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path: Path) -> list[dict[str,str]]:
    """Read eligible saved TRAIN results without rerunning their producers."""
    require('/2c_1/validation/' not in path.as_posix(),'VALIDATION outcome read forbidden')
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def sha(path: Path) -> str:
    """Hash eligible bytes only; isolated VALIDATION tables stay unopened."""
    require('/2c_1/validation/' not in path.as_posix(),'VALIDATION hash read forbidden')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path,value: Any) -> None:
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def save_csv(path: Path,rows: list[dict[str,Any]]) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def rel(path: Path) -> str:
    try:return path.relative_to(ROOT).as_posix()
    except ValueError:return 'SHARED_ROOT/'+path.relative_to(SHARED).as_posix()


def records(value: Any):
    """Walk existing fingerprint metadata, never paths from unrelated worktrees."""
    if isinstance(value,dict):
        if 'path' in value and ('raw_sha256' in value or 'sha256' in value):yield value
        for child in value.values():yield from records(child)
    elif isinstance(value,list):
        for child in value:yield from records(child)


def collect() -> dict[str,Any]:
    """Verify existing evidence and derive documentation-only counts and tables."""
    D.mkdir(parents=True,exist_ok=True);F.mkdir(parents=True,exist_ok=True)
    branch=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'branch','--show-current'],cwd=ROOT,text=True).strip()
    require(branch=='mth/improvement_2C','Wrong branch')
    existing=[p for stage in ('2c_0','2c_1','2c_2','2c_3','2c_4','2c_4b') for p in sorted((R/stage).rglob('*')) if p.is_file() and '.mplconfig' not in p.parts]
    existing += [p for sub in ('configs','scripts','tests','docs') for p in sorted((BASE/sub).glob('*')) if p.is_file() and not p.name.startswith(('consolidate_','closure_'))]
    existing += [BASE/'README.md',BASE/'README_pilot.md']
    registry={};metadata_paths=[p for p in existing if p.suffix=='.json' and '/2c_1/validation/' not in p.as_posix()]
    for path in metadata_paths:
        for rec in records(read_json(path)):
            q=Path(rec['path']);digest=rec.get('raw_sha256',rec.get('sha256'))
            if str(q).startswith(str(ROOT)) and digest:registry[str(q)]=digest
    checks=[];snapshot=[]
    for path in existing:
        isolated='/2c_1/validation/' in path.as_posix()
        digest=registry.get(str(path)) if isolated else sha(path)
        expected=registry.get(str(path));status='METADATA_ONLY_ISOLATED_VALIDATION' if isolated else 'HASH_MATCH' if expected==digest else 'OBSERVED_HASH_NO_REGISTERED_REFERENCE' if expected is None else 'MISMATCH'
        checks.append(dict(path=rel(path),status=status,sha256=digest,bytes=path.stat().st_size,registered_sha256=expected))
        require(status!='MISMATCH','Historical fingerprint mismatch: '+str(path))
        snapshot.append({'path':str(path),'sha256':digest,'metadata_only':isolated,'bytes':path.stat().st_size})
    # Keep the original README before its explicitly authorized navigation update.
    (F/'historical_readme_pre_2c5.md').write_bytes((BASE/'README.md').read_bytes())
    save_json(D/'preservation_snapshot.json',snapshot)
    j=lambda stage,name:read_json(R/stage/name)
    c=lambda stage,name:read_csv(R/stage/name)
    b={'config':read_json(BASE/'configs/2c_pilot_config.yaml'),'feas_config':read_json(BASE/'configs/2c_config.yaml'),'weighted_config':read_json(BASE/'configs/2c_weighted_config.yaml'),
       'artifact_verification':j('2c_0','artifact_verification.json'),'label_validation':j('2c_1','utility_label_validation.json'),
       'feasibility':j('2c_2','feasibility_decision.json'),'distribution':c('2c_2','utility_distribution.csv'),
       'supervision':c('2c_2','supervision_analysis.csv'),'supervision_summary':j('2c_2','supervision_summary.json'),
       'preliminary_features':c('2c_2','feature_diagnostics.csv'),'feature_audit':j('2c_3','feature_schema_leakage_audit.json'),
       'standard':c('2c_4','matched_budget_comparison.csv'),'weighted':c('2c_4b','model_comparison.csv'),
       'standard_decision':j('2c_4','pilot_decision.json'),'weighted_decision':j('2c_4b','final_decision.json'),
       'standard_prediction':c('2c_4','utility_prediction_diagnostics.csv'),'weighted_prediction':c('2c_4b','prediction_diagnostics.csv'),
       'standard_overhead':c('2c_4','selector_overhead_and_sparsity.csv'),'weighted_overhead':c('2c_4b','selector_overhead.csv'),
       'standard_fit':c('2c_3','training_runtime.csv'),'weighted_fit':c('2c_4b','training_folds.csv'),
       'transitions':c('2c_4b','swap_transition_analysis.csv'),'environment':j('2c_3','environment.json'),
       'resources_early':j('2c_2','runtime.json'),'resources_standard':j('2c_4','runtime_memory.json'),'resources_weighted':j('2c_4b','runtime_memory.json'),
       'early_validation':j('2c_2','final_validation.json'),'standard_validation':j('2c_4','final_validation.json'),'weighted_validation':j('2c_4b','final_validation.json'),
       'fold_counts':dict(Counter(r['fold'] for r in c('2c_3','fold_assignments.csv'))),'branch':branch}
    labels=c('2c_1','train/utility_labels.csv');require(len(labels)==51760,'TRAIN label count')
    byq=defaultdict(list);pairs=set();signs=Counter()
    for row in labels:
        key=(row['query_id'],row['candidate_id']);require(key not in pairs and row['split']=='TRAIN' and int(row['budget_k'])==20,'Invalid TRAIN label mapping')
        pairs.add(key);byq[key[0]].append(row);u=float(row['utility'])
        require(math.isfinite(u) and abs(u-float(row['swapped_ndcg_at_10'])+float(row['baseline_ndcg_at_10']))<=1e-12,'Label arithmetic')
        sign='positive' if u>1e-12 else 'negative' if u<-1e-12 else 'zero';require(sign==row['utility_sign'],'Utility sign mismatch');signs[sign]+=1
    require(len(byq)==647 and signs=={'positive':965,'negative':576,'zero':50219},'TRAIN sign/query coverage')
    require(all(sorted(int(r['original_rrf_rank']) for r in rs)==list(range(21,101)) for rs in byq.values()),'Candidate rank coverage')
    audits=c('2c_1','train/top10_supervision_audit.csv');qa={r['query_id']:r for r in audits}
    b['train_qrel_totals']={'known_positive_pairs':sum(int(r['known_positives_in_qrels']) for r in qa.values()),'pool_positive_pairs':sum(int(r['known_positives_in_pool']) for r in qa.values())}
    b['label_schema']=list(labels[0]);b['query_utility_groups']={'positive_opportunity':sum(any(float(r['utility'])>1e-12 for r in rs) for rs in byq.values()),
        'harm_opportunity':sum(any(float(r['utility'])<-1e-12 for r in rs) for rs in byq.values()),'all_zero':sum(all(abs(float(r['utility']))<=1e-12 for r in rs) for rs in byq.values())}
    b['tests_recorded']={'2C.0-2C.2':b['early_validation'].get('focused_tests',b['early_validation'].get('tests')),'2C.3-2C.4':j('2c_3','focused_test_results.json')['tests_run'],'2C.4B':j('2c_4b','focused_tests.json')['tests']}
    # Check saved OOF coverage/alignment only; no prediction/inference is executed.
    oof=c('2c_3','oof_predictions.csv');woof=c('2c_4b','oof_predictions.csv')
    for table,names in [(oof,['M0','M1','M2','M3']),(woof,['W-M2','W-M3'])]:
        require(len(table)==len(pairs) and {(r['query_id'],r['candidate_id']) for r in table}==pairs,'OOF coverage')
        for r in table:
            require(all(math.isfinite(float(r[n+'_prediction'])) for n in names),'Nonfinite OOF')
    require(all((a['query_id'],a['candidate_id'],a['fold'],a['utility_target'])==(z['query_id'],z['candidate_id'],z['fold'],z['utility_target']) for a,z in zip(oof,woof)),'Weighted/unweighted OOF alignment')
    prim=[]
    for phase,table in [('2C.4',c('2c_4','primary_comparisons.csv')),('2C.4B',c('2c_4b','statistical_comparisons.csv'))]:
        for row in table:prim.append(dict(phase=phase,**{k:row[k] for k in ('method_a','method_b','metric','mean_difference','ci95_low','ci95_high','permutation_p','holm_adjusted_p','improved_queries','harmed_queries','unchanged_queries')},population='TRAIN647',resamples=10000))
    require(len(prim)==5,'Registered comparison count');b['primary']=prim;save_csv(D/'statistical_comparisons.csv',prim)
    consolidated=[]
    for r in b['standard']+[x for x in b['weighted'] if x['method'].startswith('W-')]:
        if r['method'].startswith('RandomMatched_'):continue
        weighted=r['method'].startswith('W-');method=r['method'];swap=float(r['swap_rate']);is_full=method=='FullRerank100'
        cost=int(r.get('logical_ce_pairs',r.get('logical_ce_pairs_per_query',20)))
        precision=r.get('positive_selection_precision',r.get('positive_utility_selection_precision',''))
        consolidated.append(dict(method=method,phase='2C.4B' if weighted else '2C.4',population='TRAIN647',queries=647,
            ndcg_at_10=float(r['ndcg_at_10']),recall_at_10=float(r['recall_at_10']),mrr_at_10=float(r['mrr_at_10']),logical_ce_pairs=cost,rerank_ratio=cost/100,
            swap_count=None if is_full else round(swap*647),swap_rate=None if is_full else swap,positive_precision=float(precision) if precision else None,
            improved_queries=int(r['improved_queries']),harmed_queries=int(r['harmed_queries']),unchanged_queries=int(r['unchanged_queries']),
            mean_realized_utility=float(r['ndcg_at_10'])-float(b['feasibility']['fixed_prefix_20_ndcg_at_10']),
            source='results/improvement_2C/'+('2c_4b/model_comparison.csv' if weighted else '2c_4/matched_budget_comparison.csv')))
    b['consolidated']=consolidated;save_csv(D/'consolidated_results.csv',consolidated)
    # Traceable illustrative TRAIN cases selected by fixed documentary categories, no tuning.
    cases=[];oldfail=c('2c_4','failure_analysis.csv');newfail=c('2c_4b','failure_analysis.csv')
    choices=[('M3 improved',oldfail,lambda r:r['model']=='M3' and r['outcome']=='improved','2c_4/failure_analysis.csv'),
        ('M3 harmed',oldfail,lambda r:r['model']=='M3' and r['outcome']=='harmed','2c_4/failure_analysis.csv'),
        ('M3 missed opportunity',oldfail,lambda r:r['model']=='M3' and r['opportunity_missed']=='True','2c_4/failure_analysis.csv'),
        ('W-M3 added neutral swap',newfail,lambda r:r['model']=='W-M3' and r['transition']=='added_swap' and r['zero_utility_swap']=='True','2c_4b/failure_analysis.csv'),
        ('W-M3 improved vs M3',newfail,lambda r:r['model']=='W-M3' and float(r['change_vs_original'])>1e-12,'2c_4b/failure_analysis.csv'),
        ('W-M3 harmed vs M3',newfail,lambda r:r['model']=='W-M3' and float(r['change_vs_original'])<-1e-12,'2c_4b/failure_analysis.csv')]
    for title,table,predicate,source in choices:
        eligible=[(i+2,r) for i,r in enumerate(table) if predicate(r)]
        if eligible:
            line,row=min(eligible,key=lambda item:int(item[1]['query_id']));q=row['query_id'];cid=row['selected_candidate_id']
            label=next((r for r in byq[q] if r['candidate_id']==cid),None)
            cases.append({'case':title,'csv_line':line,'source':'results/improvement_2C/'+source,'row':row,'label_row':label})
    b['cases']=cases
    model_files=[]
    for stage in ('2c_3','2c_4b'):
        for p in sorted((R/stage/'fold_models').glob('*')):
            text=p.read_text(encoding='utf-8-sig')
            model_files.append(dict(path=rel(p),phase=stage,model=p.stem.split('_fold')[0],format=p.suffix[1:],bytes=p.stat().st_size,trees=text.count('\nTree=') if p.suffix=='.txt' else None,sha256=sha(p)))
    b['model_files']=model_files
    text=(R/'2c_3/fold_models/M3_fold0.txt').read_text(encoding='utf-8-sig')
    b['effective_lightgbm_parameters']={m.group(1):m.group(2) for m in re.finditer(r'^\[([^:]+): ?(.*)\]$',text,re.M)}
    b['source_test_names']={p.name:[n.name for n in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))) if isinstance(n,ast.FunctionDef) and n.name.startswith('test_')] for p in (BASE/'tests').glob('*.py')}
    b['integrity']={'status':'PASSED_WITH_ISOLATION_AND_PROVENANCE_LIMITATIONS','eligible_historical_files_hashed':sum(not r['metadata_only'] for r in snapshot),
        'validation_files_metadata_only':sum(r['metadata_only'] for r in snapshot),'fingerprint_mismatches_before_README_update':0,'checks':checks,
        'TRAIN_label_checks':51760,'OOF_rows_per_phase':51760,'registered_primary_comparisons':5,'new_experiments_executed':False,'tests_rerun':False,
        'authorized_README_change_pending':True,'VALIDATION_contents_inspected':False,'TEST_accessed':False,'Improvement3_accessed':False}
    save_json(D/'integrity_verification.json',b['integrity']);save_json(D/'evidence_bundle.json',b)
    save_csv(D/'model_file_inventory.csv',model_files)
    # Small evidence copies in the durable source package, independent of ignored results.
    save_csv(F/'verified_results.csv',consolidated);save_csv(F/'registered_comparisons.csv',prim)
    print(json.dumps({'status':b['integrity']['status'],'models_serialized':len(model_files),'labels_checked':51760,'historical_files':len(snapshot),'TRAIN_qrels':b['train_qrel_totals'],'tests_recorded':b['tests_recorded']}))
    return b

if __name__=='__main__':collect()
