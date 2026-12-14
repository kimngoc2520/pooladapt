"""TRAIN-only bounded feasibility analysis; never open VALIDATION utility outcomes."""
from __future__ import annotations
from collections import Counter, defaultdict
import json
import math
import random
import statistics
from typing import Any
from common import *


def decision_gate(lower: float, upper: float, positive_queries: int, n: int) -> str:
    """Apply the frozen practical threshold and query support screen."""
    if upper < CONFIG['delta_min']:
        return 'NO_GO_INSUFFICIENT_HEADROOM'
    support=max(CONFIG['minimum_positive_queries'],math.ceil(CONFIG['minimum_positive_query_fraction']*n))
    if lower > CONFIG['delta_min'] and positive_queries>=support:
        return 'GO_FOR_BOUNDED_TRAINING_PILOT'
    return 'REVIEW_INCONCLUSIVE'


def bootstrap(gains: list[float]) -> tuple[float,float]:
    """Paired query bootstrap of oracle minus baseline, retaining query dependence."""
    rng=random.Random(CONFIG['seed_root'])
    n=len(gains)
    resamples=[sum(gains[rng.randrange(n)] for _ in range(n))/n for _ in range(CONFIG['bootstrap_resamples'])]
    return quantile(resamples,.025),quantile(resamples,.975)


def main() -> int:
    """Analyze only TRAIN labels/audits using the pre-registered protocol."""
    telemetry=Telemetry()
    directory=OUT/'2c_2'
    label_path=OUT/'2c_1/train/utility_labels.csv'
    audit_path=OUT/'2c_1/train/top10_supervision_audit.csv'
    label_manifest_path=OUT/'2c_1/train/utility_label_manifest.json'
    manifest=json.loads(label_manifest_path.read_text(encoding='utf-8'))
    freeze=json.loads((OUT/'2c_0/protocol_freeze.json').read_text(encoding='utf-8'))
    require(freeze['config']==fingerprint(CONFIG_PATH) and freeze['protocol']==fingerprint(BASE/'docs/2c_research_protocol.md'),'Frozen protocol changed')
    require(manifest['split']=='TRAIN' and manifest['config']==fingerprint(CONFIG_PATH),'TRAIN label config mismatch')
    require(manifest['labels']==fingerprint(label_path) and manifest['audit']==fingerprint(audit_path),'TRAIN output hash mismatch')
    raw=read_csv(label_path)
    audits=read_csv(audit_path)
    rows=[]
    byq=defaultdict(list)
    for r in raw:
        require(r['split']=='TRAIN' and int(r['budget_k'])==20,'Non-TRAIN or wrong-budget label')
        for f in ('utility','baseline_ndcg_at_10','swapped_ndcg_at_10'): r[f]=float(r[f])
        r['original_rrf_rank']=int(r['original_rrf_rank'])
        require(signed(r['utility'])==r['utility_sign'] and abs(r['utility']-r['swapped_ndcg_at_10']+r['baseline_ndcg_at_10'])<=TOL,'Invalid utility')
        rows.append(r); byq[r['query_id']].append(r)
    require(len(rows)==51760 and len(byq)==647,'TRAIN coverage failure')
    for q,rs in byq.items():
        require(len(rs)==80 and len({r['candidate_id'] for r in rs})==80 and sorted(r['original_rrf_rank'] for r in rs)==list(range(21,101)),'TRAIN query candidate coverage failure')
        require(len({r['baseline_ndcg_at_10'] for r in rs})==1,'Query baseline inconsistent')
    require(len(audits)==len(rows) and {(r['query_id'],r['candidate_id']) for r in audits}=={(r['query_id'],r['candidate_id']) for r in rows},'Audit alignment failure')
    train_ids_path=SHARED/'data/scifact/splits/train_query_ids.txt'
    require(set(byq)==set(train_ids_path.read_text(encoding='utf-8-sig').split()),'TRAIN membership mismatch')
    distribution=[]
    groups=defaultdict(list)
    groups[('all','TRAIN')]=rows
    for r in rows:
        rank=r['original_rrf_rank']
        band='21-40' if rank<=40 else '41-60' if rank<=60 else '61-80' if rank<=80 else '81-100'
        groups[('rrf_rank_band',band)].append(r)
        groups[('candidate_judgment',r['candidate_judgment_status'])].append(r)
        groups[('removed_judgment',r['removed_candidate_judgment_status'])].append(r)
    for (kind,name),rs in groups.items():
        counts=Counter(r['utility_sign'] for r in rs)
        distribution.append(dict(group_type=kind,group=name,**summary([r['utility'] for r in rs]),
            positive=counts['positive'],negative=counts['negative'],zero=counts['zero'],
            positive_percent=100*counts['positive']/len(rs),negative_percent=100*counts['negative']/len(rs),zero_percent=100*counts['zero']/len(rs)))
    write_csv(directory/'utility_distribution.csv',distribution)
    oracle=[]
    for q in sorted(byq,key=int):
        rs=byq[q]
        baseline=rs[0]['baseline_ndcg_at_10']
        best=max(rs,key=lambda r:(r['utility'],-r['original_rrf_rank']))
        gain=max(0.,best['utility'])
        counts=Counter(r['utility_sign'] for r in rs)
        oracle.append(dict(query_id=q,split='TRAIN',fixed_prefix_20_ndcg_at_10=baseline,
            oracle_single_swap_ndcg_at_10=baseline+gain,oracle_gain=gain,
            positive_candidates=counts['positive'],negative_candidates=counts['negative'],zero_candidates=counts['zero'],
            best_candidate_id=best['candidate_id'] if gain>TOL else '',
            best_candidate_rrf_rank=best['original_rrf_rank'] if gain>TOL else '',
            minimum_utility=min(r['utility'] for r in rs),mean_utility=statistics.mean(r['utility'] for r in rs),
            median_utility=statistics.median(r['utility'] for r in rs)))
    write_csv(directory/'oracle_headroom.csv',oracle)
    gains=[r['oracle_gain'] for r in oracle]
    lower,upper=bootstrap(gains)
    n=len(oracle)
    positive=sum(r['positive_candidates']>0 for r in oracle)
    harmful=sum(r['negative_candidates']>0 for r in oracle)
    counts=Counter(r['utility_sign'] for r in rows)
    decision=decision_gate(lower,upper,positive,n)
    result=dict(decision=decision,decision_split='TRAIN',queries=n,labels=len(rows),
        delta_min=CONFIG['delta_min'],threshold_status='New proposed screening threshold; frozen before utility outcomes',
        fixed_prefix_20_ndcg_at_10=statistics.mean(r['fixed_prefix_20_ndcg_at_10'] for r in oracle),
        oracle_single_swap_ndcg_at_10=statistics.mean(r['oracle_single_swap_ndcg_at_10'] for r in oracle),
        mean_oracle_gain=statistics.mean(gains),paired_bootstrap_ci95=[lower,upper],
        bootstrap_resamples=CONFIG['bootstrap_resamples'],seed_root=CONFIG['seed_root'],
        queries_with_positive_utility=positive,queries_without_improvement=n-positive,
        queries_with_harm_opportunities=harmful,queries_with_both=sum(r['positive_candidates']>0 and r['negative_candidates']>0 for r in oracle),
        minimum_positive_queries_for_go=max(CONFIG['minimum_positive_queries'],math.ceil(CONFIG['minimum_positive_query_fraction']*n)),
        utility_sign_counts=dict(counts),oracle_is_deployable=False,learnability_established=False,
        validation_utility_outcomes_accessed=False,ce_cache_status='OBSERVED_ONLY')
    result['explanation']=(f'TRAIN oracle mean gain {result["mean_oracle_gain"]:.9f}, 95% CI [{lower:.9f}, {upper:.9f}], '
        f'practical threshold {CONFIG["delta_min"]}; {positive}/{n} queries have observed improvement. '
        'Apply the frozen CI/support screen. This is restricted qrels oracle headroom, not attainable learned-selector quality.')
    write_json(directory/'feasibility_decision.json',result)
    supervision=[]
    for sign in ('all','positive','negative','zero'):
        selected=audits if sign=='all' else [r for r in audits if r['utility_sign']==sign]
        if not selected: continue
        total=lambda field:sum(int(r[field]) for r in selected)
        supervision.append(dict(group=sign,swap_count=len(selected),
            baseline_top10_slots=10*len(selected),baseline_judged_slots=total('baseline_top10_judged'),
            swapped_top10_slots=10*len(selected),swapped_judged_slots=total('swapped_top10_judged'),
            changed_membership_count=total('membership_changed_count'),changed_membership_judged=total('affected_membership_judged'),
            changed_position_count=total('position_changed_count'),changed_position_judged=total('affected_positions_judged'),
            relevant_entering=total('relevant_entering'),relevant_leaving=total('relevant_leaving'),
            swaps_changing_relevant_positions=sum(int(r['relevant_position_changes'])>0 for r in selected)))
    write_csv(directory/'supervision_analysis.csv',supervision)
    query_audits={r['query_id']:r for r in audits}
    zero_qrels=sum(int(r['known_positives_in_qrels'])==0 for r in query_audits.values())
    zero_pool=sum(int(r['known_positives_in_pool'])==0 for r in query_audits.values())
    nonzero=[r for r in audits if r['utility_sign']!='zero']
    require(all(int(r['relevant_position_changes'])>0 for r in nonzero),'Nonzero gain without judged-relevant position change')
    supervision_summary=dict(queries_zero_known_positive_qrels=zero_qrels,queries_zero_known_positive_in_pool=zero_pool,
        nonzero_swaps=len(nonzero),nonzero_swaps_with_judged_relevant_position_change=len(nonzero),
        coverage_denominator='Repeated query-swap top-10 slots / changed membership or position IDs per swap, not unique corpus documents',
        limitations='UNJUDGED is not explicit negative. Utility is proxy supervision under incomplete positive-only qrels.')
    write_json(directory/'supervision_summary.json',supervision_summary)
    feature_path=SHARED/'results/phase2/01_candidate_logging/candidate_features.csv'
    pool_path=SHARED/'results/phase2/01_candidate_logging/pool_features.csv'
    for name,path in [('candidate_features',feature_path),('pool_features',pool_path),('train_query_ids',train_ids_path)]:
        require(fingerprint(path)['raw_sha256']==manifest['inputs'][name]['raw_sha256'],'Feature or membership input changed')
    feature_rows={(r['query_id'],r['doc_id']):r for r in read_csv(feature_path) if r['query_id'] in byq}
    diagnostics=[]
    for feature in CONFIG['candidate_features']:
        for sign in ('positive','negative','zero'):
            group=[r for r in rows if r['utility_sign']==sign]
            if not group: continue
            values=[float(feature_rows[(r['query_id'],r['candidate_id'])][feature]) for r in group
                    if feature_rows[(r['query_id'],r['candidate_id'])][feature]!='']
            if values:
                diagnostics.append(dict(level='candidate',feature=feature,group=sign,total=len(group),missing=len(group)-len(values),**summary(values)))
    pool_rows={r['query_id']:r for r in read_csv(pool_path) if r['query_id'] in byq}
    require(set(pool_rows)==set(byq),'Pool diagnostic coverage failure')
    for feature in CONFIG['pool_features']:
        for opportunity in (True,False):
            qs=[r['query_id'] for r in oracle if (r['oracle_gain']>TOL)==opportunity]
            values=[float(pool_rows[q][feature]) for q in qs if pool_rows[q][feature]!='']
            if values:
                diagnostics.append(dict(level='pool',feature=feature,group='positive_oracle_opportunity' if opportunity else 'no_oracle_opportunity',
                    total=len(qs),missing=len(qs)-len(values),**summary(values)))
    write_csv(directory/'feature_diagnostics.csv',diagnostics)
    write_json(directory/'inference_feature_schema.json',{'candidate':CONFIG['candidate_features'],'pool':CONFIG['pool_features'],
        'forbidden':['ce_score','qrels','utility','utility_sign','judgment_status','oracle_choice','baseline_ndcg_at_10','swapped_ndcg_at_10'],
        'candidate_relative_to_pool':'Not introduced; future work','budget_k':20})
    resources=telemetry.finish()
    stage_resources={stage:json.loads((OUT/stage/'manifest.json').read_text(encoding='utf-8'))['resources'] for stage in ('2c_0','2c_1')}
    stage_resources['2c_2']=resources
    write_json(directory/'runtime.json',stage_resources)
    distribution_all=distribution[0]
    candidate_rank=[r for r in diagnostics if r['feature']=='rrf_rank']
    report=f'''# PoolAdapt Improvement 2C: feasibility report

Decision: **{decision}**. Scope: 2C.0-2C.2 only. No training or 2C.3 was performed.

## Research objective and method
Assess whether offline signed single-swap utility provides enough observed headroom to justify future bounded selector research. N=100, K=20; preserve original RRF ranks 1-19 and independently replace original rank 20 with each rank 21-100 candidate. Every comparison represents exactly 20 logical CE pairs. CE cached raw scores determine selected-subset order with original RRF/document tie breaks. Existing linear-gain nDCG@10 is reused. Query oracle may retain the original prefix. This exploratory design was selected after prior Development inspection; it preserves the historical 2A/2B decisions.

## Verified inputs and provenance
2C.0 verified 809 Development queries, TRAIN=647 and VALIDATION=162, 80,900 unique candidate/cache pairs, 875 RELEVANT, 80,025 UNJUDGED and zero explicit NON_RELEVANT. Hashes, revisions, metadata, split alignment, retained sparse/dense source ranks, RRF scores/margins and finite scores passed. All 809 reconstructed Prefix-20 top-10 lists exactly match the saved baseline. Development mean baseline nDCG@10=0.7123967538743238 (reference approximately 0.7124).

The former cs1_stage1_ce_scores.csv is now cs1_cross_encoder_cache_scores.csv, with documented rename lineage. Model: cross-encoder/ms-marco-MiniLM-L-6-v2, recorded model/tokenizer revision 233902d25c440f23af6f7d6e94d2946bac0bee0a. Historical baseline revision was unpinned; activation/max-length provenance is incomplete. Cache remains OBSERVED_ONLY: matching historical fingerprints and ranking parity do not establish independently verified training supervision. Feature generation source commit is unavailable. Original full sparse/dense lists beyond retained pool candidates were not regenerated. Full paths/raw and LF hashes, metadata and limitations are in ../2c_0/artifact_verification.json and manifests. Imported metric/ranking code resolves to the new 2C worktree. No frozen TEST files were accessed; isolation relies on locked Development membership.

## Label counts and TRAIN distribution
Generated 64,720 labels: 51,760 TRAIN and 12,960 VALIDATION, 80/query. Split outputs are physically separate under ../2c_1/. VALIDATION utility outcomes were not analyzed or used in decisions; integrity parity and count verification are separate from utility feasibility.

TRAIN positive: {counts['positive']} ({100*counts['positive']/len(rows):.6f}%), negative: {counts['negative']} ({100*counts['negative']/len(rows):.6f}%), zero: {counts['zero']} ({100*counts['zero']/len(rows):.6f}%). Mean signed utility {distribution_all['mean']:.9f}, median {distribution_all['median']:.9f}, population SD {distribution_all['std_population']:.9f}. Quantiles (1%,5%,25%,75%,95%,99%): {', '.join(str(distribution_all[k]) for k in ('q01','q05','q25','q75','q95','q99'))}. Full sign/quantile summaries by RRF rank bands and judgment statuses are in utility_distribution.csv; query distributions and gain/harm counts are in oracle_headroom.csv.

## Oracle headroom and frozen decision
TRAIN Prefix-20 quality: {result['fixed_prefix_20_ndcg_at_10']:.9f}; restricted oracle quality: {result['oracle_single_swap_ndcg_at_10']:.9f}; mean gain: {result['mean_oracle_gain']:.9f}; paired 95% bootstrap CI: [{lower:.9f}, {upper:.9f}]. The bootstrap uses 10,000 paired query resamples, root seed 20261205, numeric query order and percentile interpolation. New proposed delta_min=0.005 and support rule were frozen before utility computation, unchanged thereafter.

Queries with improvement: {positive}/{n}; no observed improvement: {n-positive}/{n}; at least one harmful swap: {harmful}/{n}; both gain and harm opportunities: {result['queries_with_both']}/{n}. Frozen GO support minimum: {result['minimum_positive_queries_for_go']} positive queries. {result['explanation']}

This oracle is non-deployable, optimistic, restricted to a single original rank-20 replacement and observed qrels. It says nothing about whether available features can identify beneficial swaps. A NO-GO is specific to this protocol and threshold, not all utility learning or candidate selection.

## Supervision limitations
These are proxy utility labels under incomplete qrels. UNJUDGED documents receive metric gain zero but are not explicit negative judgments. Judgment-conditioned counts and signed utilities are in utility_distribution.csv. All {len(nonzero)} nonzero TRAIN swaps change the membership or position of at least one judged relevant document; inserting or removing an UNJUDGED document can still change known-positive positions. TRAIN queries with no known positives in their qrels: {zero_qrels}; queries with none in their pool: {zero_pool}.

supervision_analysis.csv records judged slots in original/swapped top 10 and coverage of membership/position changes, separately by utility sign. Counts represent repeated query-swap instances rather than unique documents. Positive-only qrels cannot tell whether unjudged entrants or displaced documents are truly non-relevant, so the measured oracle is neither complete relevance utility nor a deployable quality guarantee.

## Bounded feature diagnostics
Fixed candidate whitelist: {', '.join(CONFIG['candidate_features'])}; fixed pool whitelist: {', '.join(CONFIG['pool_features'])}. feature_diagnostics.csv reports missingness, moments and quantiles by utility sign, using original RRF rank as the reference, and query-level pool descriptions by oracle opportunity. RRF rank means by utility sign: {', '.join(r['group']+'='+format(r['mean'],'.3f') for r in candidate_rank)}. These are descriptive associations only; candidate observations within a query are dependent, and pool diagnostic sample sizes equal query counts. No feature search, threshold tuning, fitting or learnability claim. No new relative-to-pool feature is introduced; future inference schema is an explicit allowlist separate from supervision.

## Validation and resources
Eight synthetic unittest cases cover positive/negative/zero utility, ties, score failures, invalid candidate mappings, exact budget, independent swaps, numerical gain convention, and judgment semantics. Real-data checks cover all expected pairs, CSV numerical roundtrip, arithmetic, rank mapping and unchanged source pools. See ../2c_1/utility_label_validation.json and ../2c_0/artifact_verification.json.

Measured process resources (excluding interpreter startup; sampled RSS is not exact OS high-water mark):
'''
    for stage,res in stage_resources.items():
        rss=f"{res['peak_sampled_rss_bytes']/1024**2:.2f} MiB" if res['peak_sampled_rss_bytes'] else 'unavailable'
        report+=f"- {stage}: wall {res['wall_seconds']:.3f} s, CPU {res['cpu_seconds']:.3f} s, peak sampled RSS {rss}.\n"
    report+='''
Resource measurements use the shared existing report Python environment and psutil; no dependency was installed. No new CE inference or reranker latency was measured; logical pair cost is not end-to-end latency. Exact source/config/input/output hashes are in manifest.json; runtime.json contains per-stage measurements. The new worktree uses the already checked-out branch via git worktree add --force; neither checkout was switched. Original workspace and Improvement 3 were left untouched.

## Recommended next step
'''
    if decision=='NO_GO_INSUFFICIENT_HEADROOM':
        next_step='Archive this bounded negative result. Do not train a selector for the registered rank-20 single-swap objective. Any different objective or policy requires a separate prospective protocol; do not tune budgets, features or swap rules on these results to rescue GO.'
    elif decision=='GO_FOR_BOUNDED_TRAINING_PILOT':
        next_step='Consider a separately specified bounded pilot with provenance review and independent held-out evaluation. Do not train in this task; observed oracle support does not establish learnability.'
    else:
        next_step='Review sparse support, statistical uncertainty and supervision provenance before proposing a separately specified experiment. Do not train or change this frozen protocol to rescue GO.'
    report+=next_step+'\n'
    judged_candidates=sum(r['candidate_judgment_status']=='RELEVANT' for r in rows)
    positive_unjudged=sum(r['utility_sign']=='positive' and r['candidate_judgment_status']=='UNJUDGED' for r in rows)
    all_coverage=supervision[0]
    report+='\n## Observed judgment coverage detail\n'
    report+=(f'Among TRAIN insertion candidates, {judged_candidates}/{len(rows)} are RELEVANT and {len(rows)-judged_candidates}/{len(rows)} are UNJUDGED. '
             f'{positive_unjudged}/{counts["positive"]} positive labels insert an UNJUDGED candidate; this is consistent with gains through removing/reordering distractors rather than only adding known positives. '
             f'All nonzero metric changes involve known-positive positions. Baseline top-10 judged-slot coverage is '
             f'{all_coverage["baseline_judged_slots"]}/{all_coverage["baseline_top10_slots"]} '
             f'({100*all_coverage["baseline_judged_slots"]/all_coverage["baseline_top10_slots"]:.3f}%); swapped coverage is '
             f'{all_coverage["swapped_judged_slots"]}/{all_coverage["swapped_top10_slots"]} '
             f'({100*all_coverage["swapped_judged_slots"]/all_coverage["swapped_top10_slots"]:.3f}%). '
             f'Judged coverage among membership changes is {all_coverage["changed_membership_judged"]}/{all_coverage["changed_membership_count"]}, '
             f'and among changed positions {all_coverage["changed_position_judged"]}/{all_coverage["changed_position_count"]}. '
             'Low judgment coverage limits the real-relevance interpretation of this GO screen.\n')
    (directory/'feasibility_report.md').write_text(report,encoding='utf-8')
    english=f'''# English research summary

{decision}. SciFact Development, N=100/K=20, 80 independent replacements of original RRF rank 20 per query, cached CE scores only. Verified 809 queries/80,900 pairs; generated 64,720 proxy utility labels (51,760 TRAIN, 12,960 isolated VALIDATION). TRAIN positive/negative/zero labels: {counts['positive']}/{counts['negative']}/{counts['zero']}. TRAIN Prefix-20={result['fixed_prefix_20_ndcg_at_10']:.6f}, restricted oracle={result['oracle_single_swap_ndcg_at_10']:.6f}; gain={result['mean_oracle_gain']:.6f}, paired 95% CI [{lower:.6f},{upper:.6f}], versus frozen proposed threshold 0.005. {positive}/647 queries have observed improvement. Positive-only qrels make these proxy labels; UNJUDGED is not non-relevant. Oracle headroom does not establish feature learnability. CE provenance remains OBSERVED_ONLY. No TEST access, inference, training or prior-improvement modification. {next_step}
'''
    vietnamese=f'''# Tóm tắt nghiên cứu tiếng Việt

Kết luận: {decision}. SciFact Development, N=100/K=20; mỗi truy vấn thử 80 phép thay thế độc lập ứng viên RRF hạng 20, chỉ dùng điểm CE đã lưu. Đã xác minh 809 truy vấn/80.900 cặp và tạo 64.720 nhãn utility (51.760 TRAIN, 12.960 VALIDATION được lưu tách riêng). Số nhãn TRAIN dương/âm/bằng không: {counts['positive']}/{counts['negative']}/{counts['zero']}. nDCG@10 TRAIN của Prefix-20={result['fixed_prefix_20_ndcg_at_10']:.6f}, oracle giới hạn={result['oracle_single_swap_ndcg_at_10']:.6f}; mức tăng={result['mean_oracle_gain']:.6f}, khoảng tin cậy bootstrap cặp đôi 95% [{lower:.6f},{upper:.6f}], so với ngưỡng đề xuất đã đóng băng 0,005. {positive}/647 truy vấn có cơ hội cải thiện quan sát được. Qrels chỉ có nhãn dương; UNJUDGED không phải nhãn âm. Utility là giám sát đại diện dưới qrels chưa đầy đủ; oracle không chứng minh mô hình có thể học được. Nguồn gốc cache CE vẫn là OBSERVED_ONLY. Không dùng kết quả utility VALIDATION để ra quyết định; không truy cập TEST, không suy luận CE mới, không huấn luyện, không sửa 2A/2B/3. Dừng tại 2C.2; lưu kết quả và chỉ xem xét nghiên cứu tiếp theo với giao thức riêng, không điều chỉnh giao thức này để đạt GO.
'''
    (directory/'research_summary_en.md').write_text(english,encoding='utf-8')
    (directory/'research_summary_vi.md').write_text(vietnamese,encoding='utf-8')
    stage_manifest('2c_2',telemetry,[label_path,audit_path,label_manifest_path,feature_path,pool_path,train_ids_path,OUT/'2c_0/protocol_freeze.json'])
    print(json.dumps(result,indent=2))
    return 0

if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (OSError,ValueError,KeyError,TypeError) as exc:
        write_json(OUT/'2c_2/feasibility_decision.json',{'decision':'BLOCKED_ARTIFACT_INTEGRITY','blocker':str(exc)})
        raise
