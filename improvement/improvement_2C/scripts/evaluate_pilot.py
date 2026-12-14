"""Evaluate frozen grouped OOF policies on TRAIN only using cached CE scores."""
from __future__ import annotations
from collections import defaultdict
import json
import math
import time
from typing import Any
from pilot_core import *

METRICS=('ndcg_at_10','recall_at_10','mrr_at_10')


def quality(pool: list[dict[str,Any]],qrels: dict[str,float]) -> dict[str,float]:
    """Reconstruct ranking after selection with the existing metric conventions."""
    ids=[r['doc_id'] for r in historical.ce_sort_pool(pool)[:10]]
    return dict(ndcg_at_10=metrics.ndcg_at_k(ids,qrels,10),recall_at_10=metrics.recall_at_k(ids,qrels,10),mrr_at_10=metrics.mrr_at_k(ids,qrels,10))


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down correction preserving the registered comparison order."""
    order=np.argsort(pvalues); result=[0.]*len(pvalues); previous=0.
    for rank,index in enumerate(order):
        previous=max(previous,min(1.,(len(pvalues)-rank)*pvalues[index]))
        result[index]=previous
    return result


def category(mean: float,lower: float,upper: float,adjusted_p: float) -> str:
    """Apply only the frozen M3-Prefix20 practical decision categories."""
    if adjusted_p<.05 and lower>CONFIG['delta_min']: return 'MEANINGFUL_POSITIVE_IMPROVEMENT'
    if adjusted_p<.05 and lower>0:
        return 'POSITIVE_BUT_PRACTICALLY_SMALL' if mean<CONFIG['delta_min'] else 'POSITIVE_PRACTICAL_MAGNITUDE_UNCERTAIN'
    if adjusted_p<.05 and upper<0: return 'NEGATIVE_RESULT'
    return 'INCONCLUSIVE_EVIDENCE'


def main() -> int:
    """Reconstruct all policy/reference rankings and report paired exploratory evidence."""
    telemetry=Telemetry(); check_freeze()
    directory=OUT/'2c_4'; directory.mkdir(parents=True,exist_ok=True)
    stage3=OUT/'2c_3'
    training_manifest=json.loads((stage3/'manifest.json').read_text(encoding='utf-8'))
    require(training_manifest['config']==fingerprint(CONFIG_PATH),'Training config mismatch')
    for record in training_manifest['outputs']:
        require(fingerprint(Path(record['path']))==record,'Training output changed: '+record['path'])
    oof=read_csv(stage3/'oof_predictions.csv')
    decisions=read_csv(stage3/'selection_decisions.csv')
    require(len(oof)==51760 and len(decisions)==647*4,'OOF/decision count failure')
    ids=train_ids(); allowed=set(ids); folds=group_folds(ids)
    predictions={q:[] for q in ids}
    for r in oof:
        require(r['query_id'] in allowed and int(r['fold'])==folds[r['query_id']],'OOF grouping failure')
        predictions[r['query_id']].append(r)
    decision_map={(r['model'],r['query_id']):r for r in decisions}
    require(len(decision_map)==len(decisions),'Duplicate decisions')
    # Recheck label-free choices from prediction columns before opening CE/qrels.
    for q in ids:
        rs=sorted(predictions[q],key=lambda r:int(r['original_rrf_rank'])); predictions[q]=rs
        for name in SCHEMAS:
            choice=choose_candidate([r['candidate_id'] for r in rs],[int(r['original_rrf_rank']) for r in rs],np.asarray([float(r[name+'_prediction']) for r in rs]))
            require((choice or '')==decision_map[(name,q)]['selected_candidate_id'],'Selection did not follow frozen predictions')
    verification=json.loads((OUT/'2c_0/artifact_verification.json').read_text(encoding='utf-8'))
    ce_path=SHARED/'improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv'
    qrel_path=SHARED/'data/scifact/qrels/train_split.tsv'
    for name,path in [('ce_scores_cache',ce_path),('train_qrels',qrel_path)]:
        require(sha(path)==verification['hashes'][name]['raw_sha256'],'Evaluation input fingerprint changed: '+name)
    ce=stream_train(ce_path,allowed)
    pools={q:[] for q in ids}; seen=set()
    for r in ce:
        key=(r['query_id'],r['doc_id'])
        require(r['split']=='TRAIN' and key not in seen and math.isfinite(float(r['ce_score'])),'Invalid TRAIN CE mapping')
        seen.add(key); pools[r['query_id']].append(r)
    require(len(ce)==64700,'TRAIN CE scope mismatch')
    qrels={q:{} for q in ids}
    for r in stream_train(qrel_path,allowed,'query-id','\t'):
        q,d=r['query-id'],r['corpus-id']
        require(d not in qrels[q] and float(r['score'])>0,'Invalid/duplicate TRAIN qrel')
        qrels[q][d]=float(r['score'])
    label_rows=read_csv(LABEL_PATH)
    baselines={}; label_map={}
    for r in label_rows:
        baselines[r['query_id']]=float(r['baseline_ndcg_at_10'])
        label_map[(r['query_id'],r['candidate_id'])]=float(r['utility'])
    timing_rows=read_csv(stage3/'selector_timings.csv')
    timings={(r['model'],r['query_id']):float(r['combined_selector_ms']) for r in timing_rows}
    per_query=[]; failures=[]; eval_start=time.perf_counter()
    for q in ids:
        pool=sorted(pools[q],key=lambda r:int(r['rrf_rank'])); pools[q]=pool
        require([int(r['rrf_rank']) for r in pool]==list(range(1,101)) and len({r['doc_id'] for r in pool})==100,'Invalid evaluator pool')
        require([r['doc_id'] for r in pool[20:]]==[r['candidate_id'] for r in predictions[q]],'CE and OOF candidate alignment mismatch')
        baseline=quality(logical_subset(pool,None),qrels[q])
        require(abs(baseline['ndcg_at_10']-baselines[q])<=1e-12,'Frozen baseline parity failure')
        swaps=[]
        for candidate in pool[20:]:
            result=quality(logical_subset(pool,candidate['doc_id']),qrels[q])
            require(abs(result['ndcg_at_10']-baseline['ndcg_at_10']-label_map[(q,candidate['doc_id'])])<=1e-12,'Frozen utility parity failure')
            swaps.append(result)
        utilities=[r['ndcg_at_10']-baseline['ndcg_at_10'] for r in swaps]
        best=min(range(80),key=lambda i:(-utilities[i],i))
        oracle=swaps[best] if utilities[best]>1e-12 else baseline
        random_quality={m:float(np.mean([r[m] for r in swaps])) for m in METRICS}
        positive_fraction=float(np.mean(np.asarray(utilities)>1e-12))
        def add(name: str,values: dict[str,float],swapped: bool|float,positive_probability: float,selected: str='',expected: bool=False,pairs: int=20,overhead: float=0.) -> None:
            per_query.append(dict(method=name,query_id=q,fold=folds[q],**values,delta_ndcg_vs_prefix20=values['ndcg_at_10']-baseline['ndcg_at_10'],
                logical_ce_pairs=pairs,swapped=float(swapped),positive_selection_probability=positive_probability,selected_candidate_id=selected,
                expected_stochastic_policy=expected,selector_ms=overhead))
        add('FixedPrefix20',baseline,False,0.)
        add('RandomSingleSwap',random_quality,True,positive_fraction,expected=True)
        add('OracleSingleSwap',oracle,utilities[best]>1e-12,float(utilities[best]>1e-12),pool[best+20]['doc_id'] if utilities[best]>1e-12 else '')
        add('FullRerank100',quality(pool,qrels[q]),False,0.,pairs=100)
        for name in SCHEMAS:
            decision=decision_map[(name,q)]; chosen=decision['selected_candidate_id']
            index=next((i for i,r in enumerate(pool[20:]) if r['doc_id']==chosen),None) if chosen else None
            value=swaps[index] if index is not None else baseline
            delta=value['ndcg_at_10']-baseline['ndcg_at_10']
            add(name,value,bool(chosen),float(bool(chosen) and delta>1e-12),chosen,overhead=timings[(name,q)])
            add('RandomMatched_'+name,random_quality if chosen else baseline,bool(chosen),positive_fraction if chosen else 0.,expected=True)
            opportunity=max(0.,max(utilities))
            failures.append(dict(model=name,query_id=q,fold=folds[q],selected_candidate_id=chosen,
                chosen_true_utility=delta,maximum_predicted_utility=float(decision['maximum_predicted_utility']),oracle_gain=opportunity,
                has_positive_opportunity=opportunity>1e-12,all_zero_candidates=all(abs(v)<=1e-12 for v in utilities),
                outcome='improved' if delta>1e-12 else 'harmed' if delta<-1e-12 else 'unchanged',
                opportunity_missed=opportunity>1e-12 and delta<=1e-12,
                selected_judgment='RELEVANT' if chosen in qrels[q] else 'UNJUDGED' if chosen else 'NO_SWAP',
                removed_judgment='RELEVANT' if pool[19]['doc_id'] in qrels[q] else 'UNJUDGED'))
    cached_evaluation_seconds=time.perf_counter()-eval_start
    write_csv(directory/'per_query_evaluation.csv',per_query)
    write_csv(directory/'failure_analysis.csv',failures)
    method_order=['FixedPrefix20','RandomSingleSwap','M0','M1','M2','M3','RandomMatched_M0','RandomMatched_M1','RandomMatched_M2','RandomMatched_M3','OracleSingleSwap','FullRerank100']
    grouped={name:sorted([r for r in per_query if r['method']==name],key=lambda r:int(r['query_id'])) for name in method_order}
    require(all(len(rs)==647 for rs in grouped.values()),'Evaluation query coverage failure')
    # Shared paired query-index and sign draws for every registered comparison/metric.
    seeds=np.random.SeedSequence(CONFIG['seed']).spawn(2)
    boot=np.random.default_rng(seeds[0]).integers(0,len(ids),size=(CONFIG['bootstrap_resamples'],len(ids)),dtype=np.int16)
    signs=np.random.default_rng(seeds[1]).integers(0,2,size=(CONFIG['permutation_resamples'],len(ids)),dtype=np.int8)*2-1
    def paired(a: str,b: str,metric: str,with_p: bool=False) -> dict[str,Any]:
        delta=np.asarray([r[metric] for r in grouped[a]])-np.asarray([r[metric] for r in grouped[b]])
        resamples=delta[boot].mean(axis=1)
        low,high=np.quantile(resamples,[.025,.975])
        observed=float(delta.mean())
        p=(1+int(np.count_nonzero(abs((signs*delta).mean(axis=1))>=abs(observed)-1e-15)))/(len(signs)+1) if with_p else None
        return dict(method_a=a,method_b=b,metric=metric,mean_difference=observed,ci95_low=float(low),ci95_high=float(high),
            permutation_p=p,improved_queries=int((delta>1e-12).sum()),harmed_queries=int((delta<-1e-12).sum()),unchanged_queries=int((abs(delta)<=1e-12).sum()))
    comparisons=[paired(a,b,'ndcg_at_10',True) for a,b in CONFIG['primary_family']]
    for row,p in zip(comparisons,holm([r['permutation_p'] for r in comparisons])):
        row['holm_adjusted_p']=p
        row['family']='two registered primary nDCG comparisons'
    write_csv(directory/'primary_comparisons.csv',comparisons)
    secondary=[paired(name,'FixedPrefix20',metric) for name in method_order if name!='FixedPrefix20' for metric in METRICS]
    for metric in METRICS[1:]: secondary.append(paired('M3','M2',metric))
    write_csv(directory/'paired_differences.csv',secondary)
    summary=[]
    for name,rs in grouped.items():
        swaps=sum(r['swapped'] for r in rs)
        summary.append(dict(method=name,queries=len(rs),**{m:float(np.mean([r[m] for r in rs])) for m in METRICS},
            logical_ce_pairs_per_query=rs[0]['logical_ce_pairs'],cost_matched_to_prefix20=rs[0]['logical_ce_pairs']==20,
            swap_rate=swaps/len(rs),positive_utility_selection_precision=sum(r['positive_selection_probability'] for r in rs)/swaps if swaps else None,
            improved_queries=sum(r['delta_ndcg_vs_prefix20']>1e-12 for r in rs),harmed_queries=sum(r['delta_ndcg_vs_prefix20']<-1e-12 for r in rs),
            unchanged_queries=sum(abs(r['delta_ndcg_vs_prefix20'])<=1e-12 for r in rs),selector_mean_ms=float(np.mean([r['selector_ms'] for r in rs]))))
    write_csv(directory/'matched_budget_comparison.csv',summary)
    write_csv(directory/'feature_ablation_results.csv',[dict(**r,raw_feature_count=len(SCHEMAS[r['method']]),feature_scope=CONFIG['models'][r['method']]) for r in summary if r['method'] in SCHEMAS])
    diagnostics=[]; y=np.asarray([float(r['utility_target']) for r in oof])
    for name in SCHEMAS:
        pred=np.asarray([float(r[name+'_prediction']) for r in oof])
        for group,mask in [('all',np.ones(len(y),dtype=bool)),('positive',y>1e-12),('negative',y<-1e-12),('zero',abs(y)<=1e-12)]:
            values=pred[mask]; true=y[mask]
            diagnostics.append(dict(model=name,true_utility_group=group,count=int(mask.sum()),
                mae=float(np.mean(abs(values-true))),rmse=float(np.sqrt(np.mean((values-true)**2))),
                zero_predictor_mae=float(np.mean(abs(true))),mean_prediction=float(values.mean()),std_prediction=float(values.std()),
                positive_prediction_rate=float(np.mean(values>0)),true_mean=float(true.mean()),prediction_q05=float(np.quantile(values,.05)),prediction_q95=float(np.quantile(values,.95))))
    write_csv(directory/'utility_prediction_diagnostics.csv',diagnostics)
    timing_summary=[]
    for name in SCHEMAS:
        ts=[r for r in timing_rows if r['model']==name]
        select=np.asarray([float(r['selector_transform_predict_decide_ms']) for r in ts]); combined=np.asarray([float(r['combined_selector_ms']) for r in ts])
        fs=[r for r in failures if r['model']==name]
        timing_summary.append(dict(model=name,selector_only_mean_ms=float(select.mean()),selector_only_p50_ms=float(np.median(select)),
            selector_only_p95_ms=float(np.quantile(select,.95)),with_feature_construction_mean_ms=float(combined.mean()),with_features_p50_ms=float(np.median(combined)),
            with_features_p95_ms=float(np.quantile(combined,.95)),positive_opportunity_queries=sum(r['has_positive_opportunity'] for r in fs),
            missed_opportunity_queries=sum(r['opportunity_missed'] for r in fs),all_zero_utility_queries=sum(r['all_zero_candidates'] for r in fs)))
    write_csv(directory/'selector_overhead_and_sparsity.csv',timing_summary)
    for fold in range(5):
        require(len({r['query_id'] for r in per_query if r['method']=='M3' and r['fold']==fold}) in (129,130),'Invalid fold size')
    primary,pool_comparison=comparisons
    decision=category(primary['mean_difference'],primary['ci95_low'],primary['ci95_high'],primary['holm_adjusted_p'])
    pool_supported=pool_comparison['holm_adjusted_p']<.05 and pool_comparison['ci95_low']>0
    accepted=decision=='MEANINGFUL_POSITIVE_IMPROVEMENT' and pool_supported
    result=dict(decision=decision,pool_aware_contribution_supported=pool_supported,
        recommendation='RECOMMEND_SEPARATELY_AUTHORIZED_VALIDATION_OF_FROZEN_M3' if accepted else 'DO_NOT_ADVANCE_AS_ACCEPTED_POOL_AWARE_POLICY',
        primary_comparisons=comparisons,delta_min=.005,exploratory=True,validation_evaluated=False,
        CE_provenance='OBSERVED_ONLY',regression_error_is_selection_evidence=False,training_configs=4,folds=5,
        inference_threshold=0.,new_CE_inference_pairs=0,logical_budget_all_selected_subsets=20,
        full_rerank_reference_pairs=100,stopped_at='2C.4')
    write_json(directory/'pilot_decision.json',result)
    # Standalone scientific plot, not an app artifact. All points/intervals use actual computed results.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5.8),gridspec_kw={'width_ratios':[1,1.25]})
    main_names=['FixedPrefix20','RandomSingleSwap','M0','M1','M2','M3','OracleSingleSwap','FullRerank100']
    sm={r['method']:r for r in summary}; styles=['o','v','s','D','^','*','P','X']
    for name,marker in zip(main_names,styles):
        r=sm[name]
        axes[0].scatter(r['logical_ce_pairs_per_query'],r['ndcg_at_10'],marker=marker,s=85 if name=='M3' else 45,
            color='#176b87' if name=='M3' else '#777777',label=f"{name}: {r['ndcg_at_10']:.4f}",zorder=4 if name=='M3' else 2)
    axes[0].set(xlabel='Logical CE pairs / query',ylabel='Mean nDCG@10',title='TRAIN OOF quality and logical cost',xticks=[20,100],xlim=(10,110))
    axes[0].legend(fontsize=8,loc='best',frameon=False)
    forest_names=['M0','M1','M2','M3','RandomSingleSwap','RandomMatched_M3','OracleSingleSwap','FullRerank100']
    lookup={r['method_a']:r for r in secondary if r['metric']=='ndcg_at_10' and r['method_b']=='FixedPrefix20'}
    for i,name in enumerate(forest_names):
        r=lookup[name]; mean=r['mean_difference']
        axes[1].errorbar(mean,i,xerr=[[mean-r['ci95_low']],[r['ci95_high']-mean]],fmt='o',capsize=3,color='#176b87' if name=='M3' else '#777777')
    axes[1].axvline(0,color='black',linewidth=.8); axes[1].axvline(.005,color='#176b87',linestyle='--',linewidth=1,label='Proposed meaningful gain .005')
    axes[1].set(yticks=range(len(forest_names)),yticklabels=forest_names,xlabel='Paired mean delta nDCG@10 vs Prefix-20',ylabel='Policy / reference',title='Marginal 95% paired query-bootstrap CIs')
    axes[1].invert_yaxis(); axes[1].legend(fontsize=8,frameon=False,loc='best')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False); ax.grid(axis='x',alpha=.15)
    fig.suptitle('PoolAdapt 2C bounded pilot: 647 TRAIN queries; five grouped folds',fontsize=12)
    fig.text(.02,.02,'Source: frozen TRAIN artifacts + cached CE scores. 10,000 query resamples. Full Rerank costs 100 pairs; all others 20.\nOracle is not deployable. Random is exact uniform expectation. Logical pairs do not measure CE latency.',fontsize=8)
    fig.tight_layout(rect=(0,.07,1,.94)); fig.savefig(directory/'quality_cost.png',dpi=180); plt.close(fig)
    resources=telemetry.finish()
    training_resources=training_manifest['resources']
    runtime={'training':training_resources,'evaluation':resources,'cached_ranking_and_metric_evaluation_seconds':cached_evaluation_seconds,
        'actual_CE_inference_latency':'NOT_MEASURED_NO_NEW_INFERENCE','selector_timing':'per-query held-out transform+predict+decision; warm-up on training fold; construction timed separately',
        'bootstrap_rng':'numpy.default_rng(SeedSequence(20261205).spawn(2)[0]); shared query indices',
        'permutation_rng':'second SeedSequence child; shared query sign flips'}
    write_json(directory/'runtime_memory.json',runtime)
    report=build_report(result,summary,diagnostics,timing_summary,runtime)
    (directory/'pilot_report_en.md').write_text(report,encoding='utf-8')
    vi=f'''# Tóm tắt pilot học utility 2C.3-2C.4

Kết luận: **{decision}**. Chỉ dùng 647 truy vấn TRAIN, 51.760 nhãn có dấu; 5 fold tách theo truy vấn, đúng một dự đoán ngoài fold cho mỗi ứng viên và mỗi mô hình. Giữ toàn bộ 97,02% nhãn bằng không. M0/M2/M3 dùng cùng tham số LightGBM; M0 chỉ dùng hạng RRF, M2 chỉ dùng đặc trưng ứng viên, M3 thêm đặc trưng nhóm và tương đối trong nhóm. M1 là Ridge. Tiền xử lý chỉ được khớp trên phần huấn luyện của từng fold.

M3: nDCG@10={sm['M3']['ndcg_at_10']:.6f}; Prefix-20={sm['FixedPrefix20']['ndcg_at_10']:.6f}. Chênh lệch M3-Prefix20={primary['mean_difference']:+.6f}, CI 95% [{primary['ci95_low']:+.6f}, {primary['ci95_high']:+.6f}], p điều chỉnh Holm={primary['holm_adjusted_p']:.6f}. M3-M2={pool_comparison['mean_difference']:+.6f}, CI [{pool_comparison['ci95_low']:+.6f}, {pool_comparison['ci95_high']:+.6f}], p Holm={pool_comparison['holm_adjusted_p']:.6f}. Ngưỡng thực tiễn đã đóng băng là 0,005. Bằng chứng đóng góp của đặc trưng nhóm: {pool_supported}.

M3 thay ứng viên ở {100*sm['M3']['swap_rate']:.2f}% truy vấn; độ chính xác chọn utility dương khi thay là {sm['M3']['positive_utility_selection_precision']}. Sai số hồi quy thấp không chứng minh chọn ứng viên hiệu quả; phân bố nhãn bằng không làm MAE tổng thể dễ gây hiểu nhầm. Qrels không đầy đủ, UNJUDGED không phải nhãn âm, nguồn gốc CE vẫn là OBSERVED_ONLY. Oracle không triển khai được. Mọi tập được chọn có đúng 20 cặp CE logic; Full Rerank dùng 100 cặp nên không cùng chi phí. Không đo độ trễ suy luận CE mới.

Khuyến nghị: {result['recommendation']}. Kết quả CV chỉ mang tính thăm dò, chưa chứng minh khái quát hóa. Không đánh giá VALIDATION hoặc TEST; không tinh chỉnh cấu hình theo kết quả, không huấn luyện lại trên toàn bộ TRAIN, không sửa 2A/2B/3, không commit/push/merge hoặc tích hợp. Chỉ cân nhắc đánh giá VALIDATION độc lập sau khi chính sách được đóng băng và chủ nghiên cứu cho phép riêng. Dừng ở 2C.4.
'''
    (directory/'pilot_report_vi.md').write_text(vi,encoding='utf-8')
    write_json(directory/'evaluation_integrity.json',{'status':'PASSED','TRAIN_queries':647,'eligible_candidates':51760,
        'OOF_predictions_per_candidate_per_model':1,'baseline_queries_matched':647,'utility_checks':51760,
        'exact_selected_budget':20,'duplicate_selected_ids':0,'query_fold_leakage':0,
        'CE_or_true_utility_in_selector':False,'validation_outcomes_accessed':False,'frozen_TEST_accessed':False})
    source_manifest('2c_4',resources,[stage3/'manifest.json',stage3/'oof_predictions.csv',stage3/'selection_decisions.csv',LABEL_PATH,ce_path,qrel_path,IDS_PATH])
    print(json.dumps(result,indent=2))
    return 0


def build_report(result: dict[str,Any],summary: list[dict[str,Any]],diagnostics: list[dict[str,Any]],timings: list[dict[str,Any]],runtime: dict[str,Any]) -> str:
    """Create an evidence-linked English research report without changing the frozen policy."""
    lines=['# PoolAdapt 2C.3-2C.4 bounded TRAIN-only pilot',
        '',f"Decision: **{result['decision']}**. Recommendation: **{result['recommendation']}**.",
        '', '## Protocol and provenance',
        'Four fixed models, grouped 5-fold CV on 647 TRAIN queries and 51,760 signed utility labels. M0 is rank-only LightGBM; M1 Ridge uses all 23 raw features; M2 LightGBM uses 8 candidate features; M3 adds existing pool and deterministic within-pool features (23 raw total). M0/M2/M3 share identical LightGBM 4.6.0 parameters. Missing-value medians, missing flags and Ridge scaling are fit within training folds only. Exactly one OOF prediction per candidate per model. No target weighting, resampling, zero-label filtering, early stopping, search, final full-TRAIN refit, or VALIDATION/TEST evaluation.',
        'The feature audit was persisted before targets were loaded. Predictor schema excludes CE, qrels, targets, IDs, judgments and oracle outcomes. Original sparse/dense/RRF scores and ranks are pre-CE; derived percentiles/z scores use only each query pool. Source hashes, definitions and missingness are recorded in ../2c_3/feature_schema_leakage_audit.json. All original 2C.0-2C.2 artifacts are preserved. CE provenance stays OBSERVED_ONLY; historical feature generator commit and baseline activation/truncation provenance remain incomplete.',
        'K=20 and the pilot gate were selected using earlier Development evidence. All results remain exploratory. Positive-only qrels produce proxy supervision: UNJUDGED is not an explicit negative. No external generalization or complete-relevance guarantee is established.',
        '', '## Actual quality, cost and selection outcomes']
    for r in summary:
        precision='undefined (no swaps)' if r['positive_utility_selection_precision'] is None else f"{100*r['positive_utility_selection_precision']:.2f}%"
        lines.append(f"- {r['method']}: nDCG@10={r['ndcg_at_10']:.6f}, Recall@10={r['recall_at_10']:.6f}, MRR@10={r['mrr_at_10']:.6f}; {r['logical_ce_pairs_per_query']} logical pairs/query; swap rate={100*r['swap_rate']:.2f}%; positive selection precision={precision}; improved/harmed/unchanged={r['improved_queries']}/{r['harmed_queries']}/{r['unchanged_queries']}.")
    lines+=['', 'All chosen subsets preserve original C1-C19 and exactly 20 unique selected candidates. Selector uses max predicted utility >0, original RRF rank for ties, no CE/true utility. Evaluator uses the existing CE tie-break and linear-gain nDCG after selection. RandomSingleSwap is the exact uniform expectation across 80 swaps; RandomMatched_M* applies that expectation on exactly the queries the corresponding learned policy swaps. Their query outcomes and precisions are expected stochastic values, not realized document choices. Oracle uses qrels/true utility and is not deployable. Full Rerank is unmatched at 100 logical pairs.',
        '', '## Registered paired comparisons and decision']
    for r in result['primary_comparisons']:
        lines.append(f"- {r['method_a']} vs {r['method_b']}: delta nDCG={r['mean_difference']:+.9f}, marginal 95% CI [{r['ci95_low']:+.9f}, {r['ci95_high']:+.9f}], two-sided sign-flip p={r['permutation_p']:.6f}, Holm p={r['holm_adjusted_p']:.6f}; improved/harmed/unchanged={r['improved_queries']}/{r['harmed_queries']}/{r['unchanged_queries']}.")
    lines+=['The pre-registered family contains exactly these two primary nDCG tests. Bootstrap/sign-flip use 10,000 paired query draws with root seed 20261205. All secondary metric CIs are marginal; only the registered p-value family is Holm-adjusted. Bootstrap conditions on fixed OOF fits and does not refit models, so it omits training/refitting uncertainty and overlapping-fold dependence. The proposed practical threshold remains 0.005. A significant positive point estimate alone is insufficient for meaningful acceptance: the lower CI must exceed 0.005, and M3 must also show positive pool contribution vs M2.',
        f"Pool-aware contribution supported: {result['pool_aware_contribution_supported']}. No model, features or threshold was changed after outcomes. Feature ablation results compare prespecified M0/M2/M3 with identical tree settings and M1 as a fixed linear reference, not an optimized search.",
        '', '## Sparsity, prediction error and failures',
        'Targets are 965 positive, 576 negative, 50,219 zero (97.0228%). A zero predictor is a strong MAE reference but never swaps. Aggregate regression accuracy is dominated by zero targets and cannot establish effective candidate selection. Report signed-target-group MAE and compare actual query quality/precision; no class resampling or label dropping was used. All-zero-utility queries may still attract swaps without measured quality change. Only 37 queries have any observed positive opportunity, limiting query-level support and interpretation.']
    for r in diagnostics:
        if r['true_utility_group']=='all':
            groups={s['true_utility_group']:s for s in diagnostics if s['model']==r['model']}
            lines.append(f"- {r['model']}: overall MAE={r['mae']:.6f} vs zero-predictor MAE={r['zero_predictor_mae']:.6f}; positive/negative/zero target MAE={groups['positive']['mae']:.6f}/{groups['negative']['mae']:.6f}/{groups['zero']['mae']:.6f}.")
    for r in timings:
        lines.append(f"- {r['model']}: missed {r['missed_opportunity_queries']}/{r['positive_opportunity_queries']} positive-opportunity queries; all-zero queries={r['all_zero_utility_queries']}. Selector-only mean/P50/P95={r['selector_only_mean_ms']:.3f}/{r['selector_only_p50_ms']:.3f}/{r['selector_only_p95_ms']:.3f} ms; including timed feature construction, mean/P50/P95={r['with_feature_construction_mean_ms']:.3f}/{r['with_features_p50_ms']:.3f}/{r['with_features_p95_ms']:.3f} ms.")
    lines+=['Candidate-level associations and prediction errors are dependent within queries; no independent-candidate inference is claimed. failure_analysis.csv records missed opportunities, harms, zero-target queries and selected/removed judgment status using evaluation-only qrels. UNJUDGED swaps can alter judged-positive ordering; this is not evidence that unjudged documents are actually irrelevant.',
        '', '## Runtime, reproducibility and next step']
    for stage,key in [('2C.3','training'),('2C.4','evaluation')]:
        r=runtime[key]; peak=r['peak_sampled_rss_bytes']
        lines.append(f"- {stage}: wall={r['wall_seconds']:.3f} s, CPU={r['cpu_seconds']:.3f} s, peak sampled RSS={peak/1024**2:.2f} MiB.")
    lines += [f"Cached ranking/metric evaluation: {runtime['cached_ranking_and_metric_evaluation_seconds']:.3f} s; separate from selector timings and training. No actual CE inference latency was measured. Logical pair cost does not prove latency speedup. Timings include per-query held-out preprocessing/prediction/argmax, warmed on a training query; logged feature I/O/retrieval extraction and interpreter/package startup are excluded. Feature-construction timings are measured separately and added for combined overhead. RSS is sampled at 10 ms and excludes interpreter startup; runtime measurements cover this bounded run, not code authoring or dependency installation.",
        'Artifacts: ../2c_3/ holds frozen protocol, environment/dependency versions, schemas/leakage audits, fold assignments/models/preprocessing, OOF predictions, selection decisions and raw timings. This directory holds per_query_evaluation.csv, matched_budget_comparison.csv, feature_ablation_results.csv, primary_comparisons.csv, paired_differences.csv, utility_prediction_diagnostics.csv, selector_overhead_and_sparsity.csv, failure_analysis.csv, runtime_memory.json, pilot_decision.json and quality_cost.png. Manifests record exact code/config/input/output hashes. Fold models are research artifacts; no final full-TRAIN model was fitted.',
        'Recommendation: '+result['recommendation']+'. Preserve the actual negative/inconclusive/positive result as classified; do not expand the model/feature search or change threshold on these observations. Independent VALIDATION evaluation requires a frozen policy and separate authorization. No VALIDATION outcome or frozen TEST access occurred, no old artifacts/shared caches/2A/2B/3 were modified, no commit/push/merge or AG5.2 integration occurred. STOP at 2C.4.',
        '', 'API reference: [official LightGBM regressor](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html). Numerical behavior is governed by the recorded installed version, not the moving documentation version.']
    return '\n\n'.join(lines)+'\n'

if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (OSError,ValueError,KeyError,TypeError) as exc:
        write_json(OUT/'2c_4/pilot_decision.json',{'decision':'PROTOCOL_OR_ARTIFACT_FAILURE','blocker':str(exc)})
        raise
