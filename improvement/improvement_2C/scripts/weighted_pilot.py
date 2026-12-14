"""Single frozen 2C.4B run: objective sample weights are the only model change."""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime,timezone
import importlib.metadata
import io
import unittest
from pilot_core import *
D=OUT/'2c_4b'
os.environ['MPLCONFIGDIR']=str(D/'.mplconfig')
from evaluate_pilot import quality,holm,category
from threadpoolctl import threadpool_limits
WC_PATH=BASE/'configs/2c_weighted_config.yaml';WP_PATH=BASE/'docs/2c_weighted_protocol.md'
WC=json.loads(WC_PATH.read_text(encoding='utf-8'));MODELS=WC['models']
METRICS=('ndcg_at_10','recall_at_10','mrr_at_10')


def sample_weights(y: np.ndarray) -> np.ndarray:
    """Keep every target; weight either nonzero sign fivefold using original tolerance."""
    require(np.isfinite(y).all(),'Nonfinite target')
    return np.where(abs(y)<=WC['zero_tolerance'],1.,5.)


def weighted_fit(model: Any,X: np.ndarray,y: np.ndarray) -> Any:
    """Pass sample weights only to the training objective without changing samples."""
    model.fit(X,y,sample_weight=sample_weights(y))
    return model


def verify_history() -> dict[str,Any]:
    """Verify frozen protocol and all prior files without inspecting held-out outcomes."""
    freeze=json.loads((D/'protocol_freeze.json').read_text(encoding='utf-8'))
    for r in [freeze['config'],freeze['protocol'],freeze['parent_config']]+freeze['historical_artifacts']:
        require(sha(Path(r['path']))==r['raw_sha256'],'Historical/freeze mismatch: '+r['path'])
    for stage in ('2c_3','2c_4'):
        manifest=json.loads((OUT/stage/'manifest.json').read_text(encoding='utf-8'))
        for r in manifest['sources']+[manifest['tests']]+manifest['inputs']+manifest['outputs']:
            require(fingerprint(Path(r['path']))==r,'Prior manifest mismatch: '+r['path'])
    return freeze


def train_weighted(X: np.ndarray,metadata: list[dict[str,Any]],y: np.ndarray,feature_ms: dict[str,float]) -> tuple[list[dict[str,Any]],list[dict[str,Any]],list[dict[str,Any]]]:
    """Train only W-M2/W-M3 in exactly the previous five query-grouped folds."""
    import lightgbm as lgb
    previous=json.loads((OUT/'2c_3/environment.json').read_text(encoding='utf-8'))
    for name,version in previous['versions'].items():require(importlib.metadata.version(name)==version,'Package version changed: '+name)
    require(fingerprint(Path(previous['lightgbm_binary']['path']))==previous['lightgbm_binary'],'LightGBM binary changed')
    folds=group_folds(train_ids())
    require(folds=={r['query_id']:int(r['fold']) for r in read_csv(OUT/'2c_3/fold_assignments.csv')},'Fold mismatch')
    rowq=np.asarray([r['query_id'] for r in metadata]);fold_array=np.asarray([folds[q] for q in rowq])
    old_oof=read_csv(OUT/'2c_3/oof_predictions.csv');require(len(old_oof)==len(y)==51760,'OOF count failure')
    for i,(r,meta) in enumerate(zip(old_oof,metadata)):
        require(r['query_id']==meta['query_id'] and r['candidate_id']==meta['candidate_id'] and int(r['fold'])==folds[meta['query_id']] and float(r['utility_target'])==y[i],'Original OOF alignment/target failure')
    output=[dict(**r,fold=folds[r['query_id']],utility_target=float(y[i])) for i,r in enumerate(metadata)]
    timings=[];decisions=[];fits=[];audits=[]
    with threadpool_limits(limits=2):
        for name,original in MODELS.items():
            schema=SCHEMAS[original];raw=X[:,[FULL.index(f) for f in schema]]
            predictions=np.full(len(y),np.nan);seen=np.zeros(len(y),int)
            for fold in range(5):
                train=fold_array!=fold;held=fold_array==fold
                require(not(set(rowq[train])&set(rowq[held])),'Query leakage')
                start=time.perf_counter();pre=FoldPreprocessor(scale=False,indicators=True).fit(raw[train])
                old=json.loads((OUT/'2c_3/fold_models'/f'{original}_fold{fold}.json').read_text(encoding='utf-8'))
                require(old['raw_schema']==schema and pre.state()==old['preprocessor'],'Preprocessing differs from original fold')
                model=weighted_fit(lgb.LGBMRegressor(**CONFIG['lightgbm']),pre.transform(raw[train]),y[train])
                elapsed=time.perf_counter()-start
                model.booster_.predict(pre.transform(raw[np.flatnonzero(train)[:80]]),num_threads=2)
                model_dir=D/'fold_models';model_dir.mkdir(exist_ok=True)
                model.booster_.save_model(str(model_dir/f'{name}_fold{fold}.txt'))
                write_json(model_dir/f'{name}_fold{fold}.json',{'raw_schema':schema,'preprocessor':pre.state(),'original_model':original,'weights':WC['weights'],'fold':fold})
                weights=sample_weights(y[train])
                fits.append(dict(model=name,fold=fold,train_candidates=int(train.sum()),heldout_candidates=int(held.sum()),
                    weight1_count=int((weights==1).sum()),weight5_count=int((weights==5).sum()),total_weight=float(weights.sum()),fit_preprocess_seconds=elapsed))
                audits.append(dict(model=name,fold=fold,query_overlap=0,preprocessor_exact_original_match=True,all_samples_retained=True,objective_weighting_only=True))
                for q in sorted(set(rowq[held]),key=int):
                    ix=np.flatnonzero(rowq==q);cid=[metadata[i]['candidate_id'] for i in ix];ranks=[metadata[i]['original_rrf_rank'] for i in ix]
                    start=time.perf_counter();pred=np.asarray(model.booster_.predict(pre.transform(raw[ix]),num_threads=2))
                    choice=choose_candidate(cid,ranks,pred);ms=(time.perf_counter()-start)*1000
                    predictions[ix]=pred;seen[ix]+=1
                    decisions.append(dict(model=name,query_id=q,fold=fold,selected_candidate_id=choice or '',maximum_predicted_utility=float(pred.max()),logical_ce_pairs=20))
                    timings.append(dict(model=name,query_id=q,fold=fold,selector_only_ms=ms,full_schema_feature_ms=feature_ms[q],combined_ms=ms+feature_ms[q]))
                print(f'{name} fold{fold}: fit {elapsed:.3f}s',flush=True)
            require(np.all(seen==1) and np.isfinite(predictions).all(),'OOF coverage/finite failure')
            for row,pred in zip(output,predictions):row[name+'_prediction']=float(pred)
    write_csv(D/'oof_predictions.csv',output);write_csv(D/'selection_decisions.csv',decisions)
    write_csv(D/'selector_timings.csv',timings);write_csv(D/'training_folds.csv',fits)
    write_json(D/'training_integrity.json',{'status':'PASSED','new_configurations':2,'new_fold_fits':10,'eligible_candidates':51760,
        'signed_target_counts':{'positive':int((y>1e-12).sum()),'negative':int((y<-1e-12).sum()),'zero':int((abs(y)<=1e-12).sum())},
        'sample_weights':WC['weights'],'oof_predictions_per_candidate_per_model':1,'folds':audits,
        'hyperparameters':CONFIG['lightgbm'],'schemas':{n:SCHEMAS[m] for n,m in MODELS.items()},'selection_accesses_CE_or_true_utility':False})
    return output,decisions,timings


def evaluate_weighted(oof: list[dict[str,Any]],decisions: list[dict[str,Any]],timings: list[dict[str,Any]]) -> dict[str,Any]:
    """Use cached scores only after weighted selection and reuse old OOF references."""
    ids=train_ids();allowed=set(ids);folds=group_folds(ids)
    methods=['FixedPrefix20','RandomSingleSwap','M2','M3','W-M2','W-M3','OracleSingleSwap'];result=[]
    for r in read_csv(OUT/'2c_4/per_query_evaluation.csv'):
        if r['method'] in methods:
            result.append(dict(method=r['method'],query_id=r['query_id'],fold=int(r['fold']),**{m:float(r[m]) for m in METRICS},
                delta_ndcg_vs_prefix20=float(r['delta_ndcg_vs_prefix20']),logical_ce_pairs=int(r['logical_ce_pairs']),swapped=float(r['swapped']),
                positive_selection_probability=float(r['positive_selection_probability']),selected_candidate_id=r['selected_candidate_id']))
    lookup={(r['method'],r['query_id']):r for r in result};require(len(lookup)==len(result)==647*5,'Reference coverage failure')
    dm={(r['model'],r['query_id']):r for r in decisions};require(len(dm)==1294,'Decision coverage failure')
    pred_by=defaultdict(list)
    for r in oof:pred_by[r['query_id']].append(r)
    for q,rs in pred_by.items():
        for name in MODELS:
            choice=choose_candidate([r['candidate_id'] for r in rs],[r['original_rrf_rank'] for r in rs],np.asarray([r[name+'_prediction'] for r in rs]))
            require((choice or '')==dm[name,q]['selected_candidate_id'],'Selection policy mismatch')
    ver=json.loads((OUT/'2c_0/artifact_verification.json').read_text(encoding='utf-8'))
    ce_path=SHARED/'improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv';qr_path=SHARED/'data/scifact/qrels/train_split.tsv'
    for name,p in [('ce_scores_cache',ce_path),('train_qrels',qr_path)]:require(sha(p)==ver['hashes'][name]['raw_sha256'],'Evaluation input changed')
    pools={q:[] for q in ids};seen=set()
    for r in stream_train(ce_path,allowed):
        key=(r['query_id'],r['doc_id']);require(key not in seen and r['split']=='TRAIN' and math.isfinite(float(r['ce_score'])),'CE mapping failure')
        seen.add(key);pools[r['query_id']].append(r)
    require(len(seen)==64700,'CE coverage failure');qrels={q:{} for q in ids}
    for r in stream_train(qr_path,allowed,'query-id','\t'):
        require(float(r['score'])>0 and r['corpus-id'] not in qrels[r['query-id']],'Qrel failure')
        qrels[r['query-id']][r['corpus-id']]=float(r['score'])
    failures=[];mask_random=[];start=time.perf_counter()
    for q in ids:
        pool=sorted(pools[q],key=lambda r:int(r['rrf_rank']))
        require([r['doc_id'] for r in pool[20:]]==[r['candidate_id'] for r in pred_by[q]],'OOF/cache alignment mismatch')
        baseline=quality(logical_subset(pool,None),qrels[q]);b=lookup['FixedPrefix20',q]
        require(all(abs(baseline[m]-b[m])<=1e-12 for m in METRICS),'Baseline parity failure')
        true={r['candidate_id']:r['utility_target'] for r in pred_by[q]}
        for name,original in MODELS.items():
            chosen=dm[name,q]['selected_candidate_id'];values=quality(logical_subset(pool,chosen or None),qrels[q]);delta=values['ndcg_at_10']-baseline['ndcg_at_10']
            require(abs(delta-(true[chosen] if chosen else 0.))<=1e-12,'Chosen utility mismatch')
            r=dict(method=name,query_id=q,fold=folds[q],**values,delta_ndcg_vs_prefix20=delta,logical_ce_pairs=20,swapped=float(bool(chosen)),positive_selection_probability=float(bool(chosen) and delta>1e-12),selected_candidate_id=chosen)
            result.append(r);lookup[name,q]=r;old=lookup[original,q];oracle=lookup['OracleSingleSwap',q]['delta_ndcg_vs_prefix20']
            failures.append(dict(model=name,query_id=q,selected_candidate_id=chosen,original_selected_candidate_id=old['selected_candidate_id'],
                realized_utility=delta,original_realized_utility=old['delta_ndcg_vs_prefix20'],change_vs_original=delta-old['delta_ndcg_vs_prefix20'],oracle_gain=oracle,
                missed_opportunity=oracle>1e-12 and delta<=1e-12,swapped=bool(chosen),zero_utility_swap=bool(chosen) and abs(delta)<=1e-12,
                all_zero_utility_query=all(abs(v)<=1e-12 for v in true.values()),selected_judgment='RELEVANT' if chosen in qrels[q] else 'UNJUDGED' if chosen else 'NO_SWAP',
                transition='added_swap' if chosen and not old['selected_candidate_id'] else 'ceased_swap' if not chosen and old['selected_candidate_id'] else 'changed_candidate' if chosen!=old['selected_candidate_id'] else 'same_decision'))
            random=lookup['RandomSingleSwap',q] if chosen else b
            mask_random.append(dict(model=name,query_id=q,swapped=bool(chosen),expected_ndcg_at_10=random['ndcg_at_10'],expected_positive_selection_probability=lookup['RandomSingleSwap',q]['positive_selection_probability'] if chosen else 0.))
    cached_seconds=time.perf_counter()-start
    write_csv(D/'per_query_results.csv',result);write_csv(D/'failure_analysis.csv',failures);write_csv(D/'random_swap_mask_diagnostics.csv',mask_random)
    require(len(result)==647*7 and all(r['logical_ce_pairs']==20 for r in result),'Method count/budget failure')
    return analyze(result,oof,timings,failures,cached_seconds)


def analyze(result: list[dict[str,Any]],oof: list[dict[str,Any]],timings: list[dict[str,Any]],failures: list[dict[str,Any]],cached_seconds: float) -> dict[str,Any]:
    """Apply exactly the frozen three-test family; describe sparsity and swap transitions."""
    methods=['FixedPrefix20','RandomSingleSwap','M2','M3','W-M2','W-M3','OracleSingleSwap']
    grouped={m:sorted([r for r in result if r['method']==m],key=lambda r:int(r['query_id'])) for m in methods}
    seeds=np.random.SeedSequence(CONFIG['seed']).spawn(2)
    indices=np.random.default_rng(seeds[0]).integers(0,647,size=(10000,647),dtype=np.int16)
    signs=np.random.default_rng(seeds[1]).integers(0,2,size=(10000,647),dtype=np.int8)*2-1
    def paired(a: str,b: str,metric: str,pvalue: bool=False) -> dict[str,Any]:
        delta=np.asarray([r[metric] for r in grouped[a]])-np.asarray([r[metric] for r in grouped[b]])
        low,high=np.quantile(delta[indices].mean(axis=1),[.025,.975]);mean=float(delta.mean())
        p=(1+int(np.count_nonzero(abs((signs*delta).mean(axis=1))>=abs(mean)-1e-15)))/10001 if pvalue else None
        return dict(method_a=a,method_b=b,metric=metric,mean_difference=mean,ci95_low=float(low),ci95_high=float(high),permutation_p=p,
            improved_queries=int((delta>1e-12).sum()),harmed_queries=int((delta<-1e-12).sum()),unchanged_queries=int((abs(delta)<=1e-12).sum()))
    primary=[paired(a,b,'ndcg_at_10',True) for a,b in WC['primary_family']]
    for r,p in zip(primary,holm([r['permutation_p'] for r in primary])):r['holm_adjusted_p']=p
    write_csv(D/'statistical_comparisons.csv',primary)
    secondary=[paired(m,'FixedPrefix20',metric) for m in methods if m!='FixedPrefix20' for metric in METRICS]
    secondary += [paired('W-M2','M2',m) for m in METRICS]
    secondary += [paired(a,b,m) for a,b in WC['primary_family'][1:] for m in METRICS[1:]]
    write_csv(D/'secondary_paired_differences.csv',secondary)
    summary=[]
    for name,rs in grouped.items():
        swaps=sum(r['swapped'] for r in rs);delta=np.asarray([r['delta_ndcg_vs_prefix20'] for r in rs])
        # Random query signs/precisions concern the exact stochastic expectation, not a realized choice.
        summary.append(dict(method=name,**{m:float(np.mean([r[m] for r in rs])) for m in METRICS},logical_ce_pairs=20,
            swap_rate=swaps/647,positive_selection_precision=sum(r['positive_selection_probability'] for r in rs)/swaps if swaps else None,
            improved_queries=int((delta>1e-12).sum()),harmed_queries=int((delta<-1e-12).sum()),unchanged_queries=int((abs(delta)<=1e-12).sum()),
            mean_realized_utility=float(delta.mean()),mean_utility_per_swap=float(delta.sum()/swaps) if swaps else None,
            zero_utility_swaps=sum(r['swapped']>0 and abs(r['delta_ndcg_vs_prefix20'])<=1e-12 for r in rs)))
    write_csv(D/'model_comparison.csv',summary)
    old_oof=read_csv(OUT/'2c_3/oof_predictions.csv');y=np.asarray([r['utility_target'] for r in oof]);diagnostics=[]
    for name,rs in [('M2',old_oof),('M3',old_oof),('W-M2',oof),('W-M3',oof)]:
        pred=np.asarray([float(r[name+'_prediction']) for r in rs])
        for group,mask in [('all',np.ones(len(y),bool)),('positive',y>1e-12),('negative',y<-1e-12),('zero',abs(y)<=1e-12)]:
            target=y[mask];p=pred[mask]
            diagnostics.append(dict(model=name,true_sign=group,count=int(mask.sum()),mae=float(np.mean(abs(p-target))),zero_predictor_mae=float(np.mean(abs(target))),
                prediction_mean=float(p.mean()),prediction_std=float(p.std()),prediction_q05=float(np.quantile(p,.05)),prediction_q95=float(np.quantile(p,.95)),positive_prediction_rate=float((p>0).mean())))
    write_csv(D/'prediction_diagnostics.csv',diagnostics)
    transitions=[]
    for name in MODELS:
        fr=[r for r in failures if r['model']==name]
        for transition in ('added_swap','ceased_swap','changed_candidate','same_decision'):
            rs=[r for r in fr if r['transition']==transition]
            transitions.append(dict(model=name,transition=transition,queries=len(rs),improved_vs_original=sum(r['change_vs_original']>1e-12 for r in rs),
                harmed_vs_original=sum(r['change_vs_original']<-1e-12 for r in rs),unchanged_vs_original=sum(abs(r['change_vs_original'])<=1e-12 for r in rs),
                zero_utility_swaps=sum(r['zero_utility_swap'] for r in rs),mean_delta_vs_original=float(np.mean([r['change_vs_original'] for r in rs])) if rs else None))
    write_csv(D/'swap_transition_analysis.csv',transitions)
    overhead=[]
    for name in MODELS:
        rs=[r for r in timings if r['model']==name];select=np.asarray([r['selector_only_ms'] for r in rs]);combo=np.asarray([r['combined_ms'] for r in rs])
        overhead.append(dict(model=name,selector_only_mean_ms=float(select.mean()),selector_only_p50_ms=float(np.median(select)),selector_only_p95_ms=float(np.quantile(select,.95)),
            combined_full_schema_mean_ms=float(combo.mean()),combined_full_schema_p95_ms=float(np.quantile(combo,.95))))
    write_csv(D/'selector_overhead.csv',overhead)
    baseline,weighting,pool=primary
    label=category(baseline['mean_difference'],baseline['ci95_low'],baseline['ci95_high'],baseline['holm_adjusted_p'])
    if label=='NEGATIVE_RESULT':label='DEGRADATION'
    weight_supported=weighting['holm_adjusted_p']<.05 and weighting['ci95_low']>0
    pool_supported=pool['holm_adjusted_p']<.05 and pool['ci95_low']>0
    advance=label=='MEANINGFUL_POSITIVE_IMPROVEMENT' and weight_supported and pool_supported
    decision=dict(decision=label,sufficient_evidence_to_advance=advance,weighting_quality_benefit_supported=weight_supported,pool_aware_benefit_supported=pool_supported,
        primary_comparisons=primary,delta_min=.005,primary_family_size=3,exploratory_post_2C4=True,validation_evaluated=False,
        recommendation='RECOMMEND_SEPARATELY_AUTHORIZED_INDEPENDENT_EVALUATION' if advance else 'INSUFFICIENT_EVIDENCE_TO_ADVANCE',
        new_configurations=2,new_fold_fits=10,CE_provenance='OBSERVED_ONLY',stopped_at='2C.4B')
    write_json(D/'final_decision.json',decision)
    return dict(decision=decision,summary=summary,primary=primary,secondary=secondary,diagnostics=diagnostics,transitions=transitions,overhead=overhead,cached_seconds=cached_seconds,failures=failures)


def main() -> int:
    """Verify, test and freeze implementation before exactly ten new weighted fold fits."""
    telemetry=Telemetry();freeze=verify_history()
    require(not(D/'oof_predictions.csv').exists() and not(D/'implementation_freeze.json').exists(),'Refusing an unregistered repeat experiment')
    branch=__import__('subprocess').check_output(['git','-c','safe.directory=D:/NAM 4/pooladapt-2c','branch','--show-current'],cwd=ROOT,text=True).strip()
    require(branch=='mth/improvement_2C','Wrong branch')
    buffer=io.StringIO();suite=unittest.defaultTestLoader.discover(str(BASE/'tests'),pattern='test_weighted_pilot.py')
    tests=unittest.TextTestRunner(stream=buffer,verbosity=2).run(suite);print(buffer.getvalue(),flush=True)
    write_json(D/'focused_tests.json',{'passed':tests.wasSuccessful(),'tests':tests.testsRun,'output':buffer.getvalue()})
    require(tests.wasSuccessful(),'Focused tests failed')
    sources=[BASE/'scripts/weighted_pilot.py',BASE/'scripts/weighted_reporting.py',BASE/'tests/test_weighted_pilot.py']
    write_json(D/'implementation_freeze.json',{'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'weighted_outcomes_observed':False,'sources':[fingerprint(p) for p in sources],
        'config':fingerprint(WC_PATH),'protocol':fingerprint(WP_PATH),'prior_config':fingerprint(CONFIG_PATH)})
    X,metadata,pools,feature_ms,audit=load_features();write_json(D/'feature_leakage_audit.json',audit)
    y=load_targets(metadata);require(len(y)==51760 and int((abs(y)>1e-12).sum())==1541,'Target scope mismatch')
    start=time.perf_counter();oof,decisions,timings=train_weighted(X,metadata,y,feature_ms);train_seconds=time.perf_counter()-start
    data=evaluate_weighted(oof,decisions,timings);resources=telemetry.finish()
    write_json(D/'runtime_memory.json',{'resources':resources,'training_phase_seconds':train_seconds,'cached_evaluation_seconds':data['cached_seconds'],'actual_CE_latency':'NOT_MEASURED'})
    from weighted_reporting import plot_and_report
    plot_and_report(data,resources,train_seconds)
    verify_history()
    implementation=json.loads((D/'implementation_freeze.json').read_text(encoding='utf-8'))
    for r in implementation['sources']:require(fingerprint(Path(r['path']))==r,'Post-fit code mutation')
    write_json(D/'integrity_checks.json',{'status':'PASSED','historical_files_unchanged':len(freeze['historical_artifacts']),'queries':647,'candidates':51760,
        'OOF_predictions_per_candidate_per_model':1,'new_configurations':2,'new_fold_fits':10,'selection_budget':20,'duplicate_selected_ids':0,
        'unchanged_original_preprocessing':True,'all_samples_targets_retained':True,'primary_family_size':3,'validation_evaluated':False,'TEST_accessed':False,
        'dependencies_installed':False,'parallel_Improvement3_accessed':False,'stopped_at':'2C.4B'})
    inputs=[FEATURE_PATH,POOL_PATH,IDS_PATH,LABEL_PATH,OUT/'2c_3/oof_predictions.csv',OUT/'2c_4/per_query_evaluation.csv',OUT/'2c_3/manifest.json',OUT/'2c_4/manifest.json']
    write_json(D/'manifest.json',{'resources':resources,'config':fingerprint(WC_PATH),'protocol':fingerprint(WP_PATH),
        'sources':[fingerprint(p) for p in sources],'reused_sources':[fingerprint(BASE/'scripts'/n) for n in ('pilot_core.py','evaluate_pilot.py','common.py')],
        'inputs':[fingerprint(p) for p in inputs],'outputs':[fingerprint(p) for p in sorted(D.rglob('*')) if p.is_file() and p.name!='manifest.json' and '.mplconfig' not in p.parts],
        'versions':{n:importlib.metadata.version(n) for n in ('numpy','scipy','scikit-learn','lightgbm','matplotlib')},'stopped_at':'2C.4B'})
    print(json.dumps(data['decision'],indent=2),flush=True)
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        write_json(D/'failure.json',{'decision':'PROTOCOL_OR_ARTIFACT_FAILURE','blocker':str(exc)})
        raise
