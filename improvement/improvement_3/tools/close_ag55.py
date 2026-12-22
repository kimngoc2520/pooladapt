"""Close AG5.5 from imported saved results; standard library, no reevaluation."""
from __future__ import annotations
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any

ROOT=Path(__file__).resolve().parents[3]
AG=ROOT/'results/improvement_3/ag5'
IMPORTED=AG/'ag5_5bc_cpu_import_v1'
SCI=AG/'ag5_5a_scifact_evaluation'
FIQA=IMPORTED/'ag5_5b_fiqa_evaluation'
CROSS=IMPORTED/'ag5_5c_cross_domain'
OUT=AG/'ag5_5_closure'


def sha(path: Path) -> str:
    """Hash without holding an archive or ledger in memory."""
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def read(path: Path) -> Any:
    """Bound metadata reads; raw benchmark files are never opened."""
    if path.stat().st_size>16*1024**2:raise ValueError('CLOSURE_METADATA_LIMIT')
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path: Path,value: dict) -> None:
    """Create new closure evidence without replacing imported/verified results."""
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')


def csv_rows(path: Path) -> list[dict]:
    """Read small aggregate CSV only; query-level CSV is handled separately."""
    if path.stat().st_size>1024**2:raise ValueError('AGGREGATE_TABLE_LIMIT')
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def coverage(path: Path,ids: list[str]) -> dict:
    """Check exact trial keys using one 30-bit mask per query, streaming rows."""
    arms=[f'S0-{k}' for k in (10,20,30,50,100)]+['S1-100']+[f'{s}-{k}' for k in (20,50,100) for s in ('S3','AUTO_STABILITY','AUTO')]
    bits={(cache,arm):i for i,(cache,arm) in enumerate((c,a) for c in ('cold','warm') for a in arms)}
    masks=dict.fromkeys(ids,0);seeds=Counter();statuses=Counter();totals=Counter();n=0;incomplete=0
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            q=r['query_id'];key=(r['cache'],r['arm'])
            if q not in masks or key not in bits:raise ValueError('OUT_OF_COHORT_STORED_ROW')
            bit=1<<bits[key]
            if masks[q]&bit:raise ValueError('DUPLICATE_STORED_TRIAL')
            masks[q]|=bit;n+=1;statuses[r['status']]+=1;incomplete+=r['trace_complete']!='True'
            for metric in ('ndcg10','recall10','mrr10'):
                value=float(r[metric]);assert math.isfinite(value) and 0<=value<=1
            for name in ('logical_spent','ce_attempts_dispatched','cache_hits'):
                totals[name]+=int(float(r[name]))
            if r['cache']=='warm':
                assert r['seed_actual_pairs']!='' and r['seed_logical_pairs']!=''
                seeds[q]+=1;totals['seed_actual_pairs']+=int(float(r['seed_actual_pairs']))
            else:assert r['seed_actual_pairs']=='' and r['seed_logical_pairs']==''
    assert all(mask==(1<<30)-1 for mask in masks.values()) and all(seeds[q]==15 for q in ids)
    return dict(queries=len(ids),measured_trials=n,warm_seeds=sum(seeds.values()),statuses=dict(statuses),
        incomplete_traces=incomplete,totals=dict(totals),unique_keys=True,
        method='CSV streamed with 30-bit mask/query; stored metrics inspected, never recomputed')


def main() -> None:
    """Verify identity/coverage once and write numerical closure and inventories."""
    OUT.mkdir(exist_ok=False)
    base=AG/'ag5_5bc_cpu_kaggle'
    download=base/'output'
    # The standalone streaming importer has already verified/extracted all 57 files.
    # Bind its manifest and independently supplied standalone copy to the same bytes.
    assert sha(download/'ag55bc_cpu_deliverables.manifest.json')==sha(IMPORTED/'deliverables_manifest.json')
    source=read(IMPORTED/'deliverables_manifest.json');trusted=read(base/'ag55bc_cpu_evaluation.sha256.json')
    assert source['cpu_package_manifest_sha256']==trusted['cpu_evaluation_manifest_sha256']
    provenance=read(CROSS/'studio_sanitized/provenance.json')
    assert sha(SCI/'local_evaluation.private.json')==provenance['scifact_evaluation_sha256']
    assert sha(FIQA/'frozen_evaluation/local_evaluation.private.json')==provenance['fiqa_evaluation_sha256']
    assert sha(CROSS/'joint_frozen_statistics.json')==provenance['joint_statistics_sha256']
    config=ROOT/'improvement/improvement_3/configs/ag5_5_execution.json'
    assert sha(config)==provenance['protocol_sha256']
    frozen=read(config)
    for name,expected in frozen['frozen_artifacts'].items():assert sha(config.parent/name)==expected
    sciman=read(SCI/'deliverables_manifest.json')
    for name,record in sciman['files'].items():assert sha(SCI/name)==record['sha256']
    sci_ids=read(AG/'ag5_5_final/custodian_metadata_v1/eligible_query_ids.json')
    fiqa_ids=read(AG/'ag5_5_fiqa_kaggle/cohort_v1/eligible_query_ids.json')
    cov={name:coverage(folder/'query_level_results.private.csv',ids) for name,folder,ids in [('scifact',SCI,sci_ids),('fiqa',FIQA,fiqa_ids)]}
    for name,folder in [('scifact',SCI),('fiqa',FIQA)]:
        account=read(folder/'coverage_and_accounting.json')
        assert cov[name]['measured_trials']==account['measured_trials'] and cov[name]['warm_seeds']==account['warm_seeds']
        for key in ('logical_spent','ce_attempts_dispatched','cache_hits'):assert cov[name]['totals'][key]==account['measured'][key]
        assert cov[name]['totals']['seed_actual_pairs']==account['warm_seed_usage']['ce_attempts_dispatched']
    cp=read(FIQA/'checkpoint_verification.json')
    batches={name.split('/')[0] for name in cp['files'] if name.startswith('batch-')}
    assert batches=={f'batch-{i:02d}' for i in range(65)}
    expected=read(base/'cpu_evaluation_manifest.json')
    assert cp['archive_sha256']==expected['benchmark_archive_sha256']
    studio=read(CROSS/'studio_sanitized/studio_aggregate_candidate.json')
    assert sha(CROSS/'studio_sanitized/provenance.json')==studio['provenance_manifest_sha256']
    assert len(studio['items'])==len({x['id'] for x in studio['items']})==60
    assert Counter((i['dataset'],i['sample_count']) for i in studio['items'])=={('scifact',300):30,('fiqa',648):30}
    def inspect(value):
        if isinstance(value,dict):
            for k,v in value.items():
                assert k not in {'query','query_id','query_ids','qrels','ranking','engine_trace','pool_order','ce_scores'}
                inspect(v)
        elif isinstance(value,list):
            for v in value:inspect(v)
        elif isinstance(value,float):assert math.isfinite(value)
    inspect(studio)
    assert all(x['provenance']['approval_status']=='pending_owner_review' for x in studio['items'])
    inventory=[]
    for stage,folder in [('AG5.5A',SCI),('AG5.5B',FIQA),('AG5.5C',CROSS)]:
        for lang in ('en','vi'):
            filename=('cross_domain_report_' if stage=='AG5.5C' else 'evaluation_report_')+lang+'.md'
            p=folder/filename;assert len(p.read_text(encoding='utf-8'))>500
            inventory.append(dict(stage=stage,kind='report',language=lang,path=str(p.relative_to(ROOT)),sha256=sha(p)))
        if stage!='AG5.5C':
            expected_n=300 if stage=='AG5.5A' else 648
            assert all(int(r['n'])==expected_n and int(r['missing'])==0 for r in csv_rows(folder/'stage_latency.csv'))
        figs=list((folder/'figures').glob('*'))
        assert len([p for p in figs if p.suffix=='.png'])>=3 and len([p for p in figs if p.suffix=='.svg'])>=3
        inventory += [dict(stage=stage,kind='figure',path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in figs]
        inventory += [dict(stage=stage,kind='table',path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in folder.glob('*.csv')]
    receipt=dict(status='AG5.5A_B_C_COMPLETE_VERIFIED',imported_files=57,imported_uncompressed_bytes=59337095,
        downloaded_archive_sha256=sha(download/'ag55bc_cpu_deliverables.zip'),cpu_package_manifest_sha256=source['cpu_package_manifest_sha256'],
        protocol_sha256=provenance['protocol_sha256'],coverage=cov,fiqa_batches=65,studio_points=60,
        scipy_or_numpy_imported=False,evaluation_rerun=False,qrels_read=False,new_model_calls=0,
        scifact_files_unchanged=True,raw_benchmark_loaded=False,ag56_executed=False,modal_called=False,
        studio_status='VERIFIED_CANDIDATES_PENDING_OWNER_CATALOG_APPROVAL_AND_SCHEMA_MAPPING')
    save(OUT/'import_and_closure_verification.json',receipt)
    save(OUT/'artifact_inventory.json',dict(artifacts=inventory,studio_candidate=str((CROSS/'studio_sanitized/studio_aggregate_candidate.json').relative_to(ROOT))))
    shutil.copyfile(CROSS/'aggregate_operating_points.csv',OUT/'combined_operating_points.csv')
    stats=read(CROSS/'joint_frozen_statistics.json')
    p=csv_rows(CROSS/'aggregate_operating_points.csv')
    for row in p:
        for key in list(row):
            if key not in ('dataset','cache','arm'):row[key]=float(row[key])
    pts={(r['dataset'],r['cache'],r['arm']):r for r in p}
    frontier=csv_rows(CROSS/'pareto_frontiers.csv')
    conclusion=dict(status='COMPLETE',total_queries=948,total_measured_trials=28440,total_warm_seeds=14220,
        pool_feature_contrasts=[r for r in stats['exploratory_auto_contrasts'] if ':AUTO_STABILITY-' in r['id']],
        logical_cold_frontier=[r for r in frontier if r['cache']=='cold' and r['population']=='all_arms' and r['cost_axis']=='logical_pairs' and r['is_frontier']=='True'],
        pool_feature_effectiveness='NO_HOLM_SIGNIFICANT_NDCG_BENEFIT_IN_EITHER_DOMAIN; MORE_LOGICAL_WORK_AT_CAPS_50_100',
        system_feasibility='BOUNDING_TRACE_ACCOUNTING_AND_CACHE_REUSE_DEMONSTRATED_ON_KAGGLE',
        rq6_scope='Partial evidence: retrieval/orchestration only, no answer generation or live Modal validation',
        actual_ce_attempts_including_seeds=1376640,actual_generation_calls=0)
    save(OUT/'research_findings.json',conclusion)
    write_reports(pts,stats,receipt)
    print(json.dumps(dict(status=receipt['status'],coverage={k:{x:v[x] for x in ('queries','measured_trials','warm_seeds')} for k,v in cov.items()},
        output=str(OUT),studio_points=60),indent=2))


def write_reports(p: dict,stats: dict,receipt: dict) -> None:
    """Present saved statistics and descriptive arithmetic, without new tests."""
    chosen=['S0-10','S0-20','S0-30','S0-50','S1-100','S3-50','S3-100','AUTO_STABILITY-50','AUTO_STABILITY-100','AUTO-50','AUTO-100']
    sections=[]
    for dataset in ('scifact','fiqa'):
        lines=[f'## {dataset}: quality and logical cost',
            '| Operating point | nDCG@10 | Recall@10 | MRR@10 | Logical CE/query | Reduction vs full |',
            '|---|---:|---:|---:|---:|---:|']
        for arm in chosen:
            r=p[dataset,'cold',arm]
            lines.append(f"| {arm} | {r['ndcg10']:.6f} | {r['recall10']:.6f} | {r['mrr10']:.6f} | {r['logical_pairs']:.3f} | {r['pair_reduction']:.2%} |")
        sections.append('\n\n'.join([lines[0],'\n'.join(lines[1:])]))
    contrasts=['| Dataset/cap | Pool-aware − stability nDCG | Pointwise 95% CI | Raw p | Holm p (12 slots) | Extra pairs/query |',
        '|---|---:|---|---:|---:|---:|']
    for r in stats['exploratory_auto_contrasts']:
        if ':AUTO_STABILITY-' not in r['id']:continue
        dataset,auto,ref,_=r['id'].split(':');extra=p[dataset,'cold',auto]['logical_pairs']-p[dataset,'cold',ref]['logical_pairs']
        contrasts.append(f"| {dataset}/{auto.rsplit('-',1)[1]} | {r['difference']:+.6f} | [{r['ci95'][0]:+.6f}, {r['ci95'][1]:+.6f}] | {r['p']:.6f} | {r['p_holm_exploratory']:.6f} | {extra:+.3f} |")
    latency=['| Dataset/arm | Cold engine P50/P95 (ms) | Warm engine P50/P95 (ms) |', '|---|---:|---:|']
    for dataset in ('scifact','fiqa'):
        for arm in ('S0-20','S0-30','S0-50','S1-100','S3-100','AUTO_STABILITY-50','AUTO-50','AUTO-100'):
            c=p[dataset,'cold',arm];w=p[dataset,'warm',arm]
            latency.append(f"| {dataset}/{arm} | {c['engine_p50_ms']:.2f}/{c['engine_p95_ms']:.2f} | {w['engine_p50_ms']:.2f}/{w['engine_p95_ms']:.2f} |")
    en='''# AG5.5 consolidated research closure

Date: 16 December 2026, Asia/Saigon. Status: **AG5.5A, AG5.5B and AG5.5C COMPLETE, imported and verified**. AG5.6 is planned only; no implementation, deployment, model/API call or scenario run was performed in this closure.

## Outcome and scope

Candidate-pool awareness did **not demonstrate a Holm-significant nDCG benefit** against stability-only in either domain. It increased work at both caps. The engineering system successfully enforced bounded prefix work, retained traces and reused pair caches; those successes do not establish policy effectiveness, semantic evidence sufficiency or answer quality.

The existing streaming importer accepted 57 files (59,337,095 uncompressed bytes). SciFact has 300 eligible queries, 9,000 measured trials and 4,500 seeds; FiQA has 648 queries, 19,440 measured trials, 9,720 seeds and 65 batches. Combined: 948 queries, 28,440 measured trials, 14,220 seeds. A 30-bit mask per query verifies every stored arm/cache key once. No raw benchmark was loaded, no qrels were read and no relevance metric, bootstrap, randomization test, retrieval or CE inference was rerun locally. Original SciFact hashes remain unchanged.

All quality values below are assigned-population macro means. Cold and warm have identical saved quality and stopping depth. Cold actual CE attempts equal logical pairs; warm measured actual CE attempts are zero, with separately paid seed work. All 15 arms × two cache regimes are available in `combined_operating_points.csv`; tables below omit redundant cap-20 and full-prefix aliases for readability.

'''+ '\n\n'.join(sections)+'''

## Descriptive Pareto findings

For nDCG versus logical CE work, SciFact's all-arm frontier consists of S0-10 (0.674001 at 10 pairs) and AUTO_STABILITY-50 (0.679873 at 42.867 pairs). Pool-aware caps 50 and 100 are both dominated by stability-only cap 50. Within fixed prefixes alone, S0-10 and S0-50 are frontier points.

FiQA's frontier has S0-10 (0.352753/10), the tied depth-20 methods (S0-20, S3-20, AUTO-20 and AUTO_STABILITY-20: 0.375707/20), and S0-30 (0.376528/30). S0-30 has the highest observed nDCG, **not a predeclared selected winner**. Both AUTO variants at caps 50/100 are dominated by S0-20 and S0-30 on this axis. Pool-aware cap 50 trades slightly higher quality for more work than stability-only cap 50, so neither dominates the other pairwise on FiQA; cheaper fixed prefixes dominate both. Full reranking is not a quality oracle. FiQA S0-50 has higher Recall@10 than S0-30 (0.452861 versus 0.449528), so a nDCG frontier is not a claim of dominance on every endpoint.

Cold logical and actual-pair frontiers coincide. In warm measured repeats, every arm has zero newly dispatched CE pairs: the physical-pair frontier collapses to the highest-quality point per dataset (SciFact stability-50; FiQA S0-30). This excludes seed and logical costs and must not be marketed as cost-free inference. Frontier flags concern saved point estimates, not statistical dominance or a production-policy recommendation.

## Candidate-pool ablation and frozen statistical evidence

'''+ '\n'.join(contrasts)+'''

Frozen primary S3−S0 equal-cap nDCG differences are exactly zero for all six contrasts, with CI [0,0], raw and Holm p=1. These are equal-cap prefix comparisons at caps 20/50/100, not evidence that orchestration cannot ever help. S3 exhausted its cap under the UNKNOWN assessor and supplied no early-stop savings. It incurred latency overhead: S3-100 cold P50 is 940.27 versus 712.82 ms for full single-pass reranking on SciFact, and 1191.97 versus 998.50 ms on FiQA.

All twelve frozen exploratory AUTO contrasts have Holm p≥0.187181, including AUTO versus S3 and S0-20. No nDCG superiority claim survives α=.05. The separately documented eight-slot family also yields no rejection (minimum adjusted p=0.124788). The frozen evaluator's twelve-slot family and the document's eight-slot mapping are kept separate; neither is silently substituted. SciFact cap-100's negative pointwise CI is evidence of an unadjusted loss, but its Holm p=0.187181 is not an adjusted rejection. Failure to reject does not establish equivalence, noninferiority or quality preservation.

The frozen methods used 10,000 query-paired bootstrap resamples and two-sided sign randomization draws, seed 5401, +1 p correction. CIs are pointwise, not simultaneous. Randomization assumes within-query exchangeability/symmetric differences, not merely randomized execution order. Recall/MRR, latency, physical cost, warm results and all-grid AUTO–prefix comparisons are secondary descriptive endpoints. Saved secondary p-values are not new confirmatory tests.

Pool-aware extra-work pointwise CIs versus stability-only are strictly positive: SciFact +1.700 [1.200,2.200] at cap 50 and +11.167 [9.367,13.000] at cap 100; FiQA +3.179 [2.762,3.627] and +17.870 [16.512,19.259]. These are secondary cost summaries. Their clear work increase does not turn non-significant quality changes into a benefit.

## Pool overlap and stopping behavior

The unchanged threshold is Jaccard 0.17647058823529413, derived from SciFact TRAIN. High overlap requires one stable transition; low overlap requires two. High-overlap queries show identical pool-aware/stability-only results and costs: 150/300 on SciFact, 132/648 on FiQA. In the low-overlap subset (150 SciFact, 516 FiQA), pool-aware extra pairs are +3.400/+22.333 on SciFact and +3.992/+22.442 on FiQA at caps 50/100. Corresponding nDCG deltas are −0.002103/−0.008608 and +0.001583/−0.000250. These strata are descriptive, not separate corrected discoveries. FiQA has substantially more low-overlap queries (79.63% versus 50.00%), helping explain the higher workload of this fixed overlap-conditioned rule without establishing a causal domain effect.

On FiQA, pool-aware cap 50 stops strictly before cap for 94/648 queries (14.51%), versus stability-only 249/648 (38.43%). At cap 100 these counts are 547/648 (84.41%) versus 646/648 (99.69%). Pool-aware reaches depth 100 for 101 queries, compared with two for stability-only. Cap 20 supplies no possible pre-cap savings. Counts of decision events, stop reasons and full depth distributions are preserved in the imported CSVs; event counts are not query counts. Stability is not semantic sufficiency.

## Work, cache and latency accounting

Across SciFact's measured requests, logical work is 428,600 pairs, physical attempts 214,300 and hits 214,300; seeds add 214,300 physical attempts. FiQA has 948,040 logical measured pairs, 474,020 physical attempts and 474,020 hits; seeds add 474,020 physical attempts. Total campaign physical CE work including seeds is **1,376,640 pairs**, with zero uncertain pairs. Measured cold/warm quality and depth differences are zero in both datasets. Warm repeats have 100% pair-cache reuse; warm seed, retrieval, embedding and orchestration are not free.

Against 100-pair full reranking, pool-aware caps 50/100 save 55.43%/40.97% logical pairs on SciFact and 52.02%/31.70% on FiQA. Stability-only saves 57.13%/52.13% and 55.20%/49.57%, respectively. These percentages apply to cold physical work as well; warm measured physical work is zero for every arm. Against the **same cap-50 fixed baseline**, pool-aware saves only 10.87% on SciFact and 4.04% on FiQA, while cold P50 is slower than fixed-50. Pair savings do not imply end-to-end latency savings.

'''+ '\n'.join(latency)+'''

Stage-level retrieval, reranker, selector, policy and evidence n/missing/P50/P95 are available in each dataset's stage table; all recorded stage populations have complete observation counts. As an example, FiQA cold pool-aware-100 stage medians are retrieval 397.12 ms, CE adapter 344.32 ms, selector 16.84 ms, policy 3.70 ms and evidence 27.39 ms; stage timings can overlap and their sum is not an end-to-end estimate. Cached full reranking still has FiQA warm P50 456.33 ms, showing substantial non-CE work.

All these timings are **Kaggle Tesla T4 FP32 engine/stage timings**, excluding initialization, seeds, persistence, serialization and network. They are neither CPU-evaluation nor Modal/HTTP client latency. Cold-then-warm order is fixed, so cache comparisons are descriptive. CPU-only postprocessing took 989.54 seconds (16.49 minutes), peak process RSS 302,419,968 bytes (288.41 MiB); that is postprocessing, not per-query inference performance. Invoice charges and allocated GPU wall time remain unknown. $0 cash figures are free-quota estimates, not reconciled bills, and no Modal rates are applied to Kaggle measurements.

## Feasibility, limits and RQ6

There are zero measured execution errors, incomplete traces, duplicate/unknown dispatches, deadline overruns, uncertain CE pairs or reported budget violations. FiQA budget categories are fully observed over 19,440 requests; SciFact over 9,000. **All 28,440 measured requests abstained**, with zero LLM generation calls, because `minimum_coverage=null` leaves usable evidence UNKNOWN. Retrieval rankings remain evaluable, but this is not evidence that all queries lack support. It proves neither calibrated abstention nor answer correctness, citation entailment, user utility or production readiness.

RQ6 asks whether candidate-level selective reranking can be integrated into Agentic Hybrid RAG to control cost, latency and output quality in practical use. The study supplies positive **bounded retrieval/orchestration, trace/accounting and cache feasibility** evidence on Kaggle. It supplies no demonstrated added value from this pool-aware stopping feature, no learned arbitrary candidate-subset selection result, and no end-to-end answer or live Modal evidence. S2/S4 remain unavailable. The full research contribution and practical-scenario portion of RQ6 therefore remain open; the benchmark milestone can close honestly with negative/inconclusive policy findings.

Unchanged SciFact-developed policies executed on FiQA without target fitting, demonstrating execution transfer. Quality means across domains are descriptive independent populations, not paired observations. They do not establish a generalization advantage. This closure does not select new thresholds or deploy TEST-best K values.

FiQA provenance remains limited: current query/qrel bytes were owner-frozen, but no earlier historical query/qrel lock or original download archive independently authenticates upstream bytes. Matching 648 queries alone is not authentication. Historical corpus/cache byte identities are verified. CPU and GPU evaluation software identities are recorded separately, and CPU/GPU score parity is not established by saved-score reconstruction.

## Artifacts and readiness

Original SciFact: `../ag5_5a_scifact_evaluation/`. Imported FiQA: `../ag5_5bc_cpu_import_v1/ag5_5b_fiqa_evaluation/`. Imported cross-domain: `../ag5_5bc_cpu_import_v1/ag5_5c_cross_domain/`. Both languages are present for each stage. SciFact has four PNG/SVG figure pairs; FiQA and cross-domain each have three. Query-level tables, all operating points, frozen and secondary statistics, ablation, cache, stopping and budget tables are present. Two representative plots were visually inspected and are readable; this closure does not modify imported figures.

The combined `studio_sanitized/` candidate has 60 unique points, correct dataset/cohort identities, finite values, no raw queries, query/document IDs, qrels, rankings or traces, and a hash-bound mandatory FiQA provenance manifest. It is **ready as a verified integration input**, not automatically admitted. AG5.8 still needs owner catalog review and schema/metric/cohort mapping, including preserving the FiQA limitation and separate cold/warm costs. Candidate approval flags remain pending.

AG5.6 is **ready for implementation planning/design**, not live execution or policy promotion. The companion plan specifies an isolated authored corpus, a distinct evidence assessor, citation-bearing answers, trace/cost UI extensions, backend packaging and bounded live validation. No AG5.6 code, backend update, deployment or external call was executed here. No commits or pushes occurred.

'''
    (OUT/'ag5_5_closure_report.md').write_text(en,encoding='utf-8')
    vi='''# Kết thúc nghiên cứu AG5.5 — SciFact, FiQA và liên miền

Ngày 16/12/2026. **AG5.5A/B/C hoàn tất, đã nhập và xác minh**. Không chạy lại đánh giá, truy xuất, CE, mô hình hoặc API; không sửa kết quả SciFact. AG5.6 chỉ được lập kế hoạch.

Đã nhập 57 tệp bằng bộ kiểm tra streaming (59.337.095 byte giải nén). SciFact: 300 truy vấn, 9.000 lượt đo, 4.500 seed. FiQA: 648 truy vấn, 19.440 lượt đo, 9.720 seed, 65 batch. Tổng: 948 truy vấn, 28.440 lượt đo, 14.220 seed. Kiểm tra từng khóa arm/cache bằng mặt nạ 30 bit/truy vấn, không nạp benchmark vào RAM và không đọc qrels.

## Kết quả thực tế

- SciFact: S0-10 có nDCG/Recall/MRR 0,674001/0,805889/0,637868 tại 10 cặp. Stability-only-50 đạt 0,679873/0,831389/0,639581 tại 42,867 cặp. Đây là hai điểm Pareto theo nDCG–cặp logic trên toàn bộ cấu hình. Pool-aware-50 đạt nDCG 0,678822 tại 44,567 cặp; Pool-aware-100 đạt 0,675124 tại 59,033 cặp, đều bị stability-50 trội theo trung bình mô tả.
- FiQA: S0-20 đạt 0,375707/0,448098/0,449533 tại 20 cặp; S0-30 đạt 0,376528/0,449528/0,450280 tại 30 cặp. Đường Pareto gồm S0-10, các phương pháp hòa ở độ sâu 20 và S0-30. S0-30 có nDCG cao nhất quan sát được, không phải cấu hình chiến thắng đã xác định trước. S0-50 có Recall cao hơn (0,452861), nên đường Pareto nDCG không đại diện mọi chỉ số.
- Pool-aware FiQA cap 50/100 đạt nDCG 0,373712/0,371436 tại 47,978/68,302 cặp; bị các prefix rẻ hơn trội theo nDCG–chi phí. Full reranking đạt nDCG 0,370510 tại 100 cặp; nhiều ứng viên hơn không bảo đảm chất lượng tốt hơn.
- S3 và S0 cùng cap 20/50/100 có chênh lệch nDCG bằng 0 ở cả hai miền, CI [0,0], p Holm=1. S3 hết ngân sách và tăng chi phí điều phối; điều này không chứng minh agentic workflow luôn vô ích.

So với Stability-only, Pool-aware tăng 1,700/11,167 cặp trên SciFact và 3,179/17,870 cặp trên FiQA ở cap 50/100. Chênh lệch nDCG tương ứng là −0,001052/−0,004304 và +0,001261/−0,000199. **Không có lợi ích nDCG có ý nghĩa sau Holm**: p nhỏ nhất trong họ AUTO 12 vị trí là 0,187181; trong ánh xạ tài liệu tám vị trí là 0,124788. CI từng so sánh SciFact cap 100 nằm dưới 0, nhưng không vượt ngưỡng sau hiệu chỉnh. Không bác bỏ khác biệt không đồng nghĩa tương đương, không thua kém hoặc bảo toàn chất lượng. Bootstrap/hoán dấu dùng 10.000 lần, seed 5401; không tính lại ở máy cục bộ.

Ngưỡng Jaccard 0,17647058823529413 từ SciFact TRAIN giữ nguyên. Có 150/300 truy vấn overlap thấp trên SciFact và 516/648 trên FiQA (79,63%); ở overlap cao, hai chính sách có cùng chất lượng và chi phí. FiQA cap 100: Pool-aware dừng trước cap ở 547/648 truy vấn (84,41%), Stability-only ở 646/648 (99,69%); số truy vấn chạm 100 lần lượt là 101 và 2. Ổn định thứ hạng không đồng nghĩa đủ bằng chứng.

## Chi phí, độ trễ và tính khả thi

Pool-aware giảm cặp so với full100 là 55,43%/40,97% trên SciFact và 52,02%/31,70% trên FiQA ở cap 50/100. Stability-only tiết kiệm nhiều hơn: 57,13%/52,13% và 55,20%/49,57%. Với baseline fixed50 cùng cap, Pool-aware chỉ giảm 10,87% và 4,04%, trong khi P50 cold chậm hơn baseline.

Tổng CE thực tế gồm seed: **1.376.640 cặp**. SciFact đo 428.600 cặp logic, 214.300 CE mới, 214.300 hit; seed thêm 214.300 CE. FiQA đo 948.040 cặp logic, 474.020 CE mới, 474.020 hit; seed thêm 474.020 CE. Mọi lượt warm đo có 0 CE mới, nhưng vẫn có seed, truy xuất, embedding và điều phối. Chất lượng và độ sâu cold/warm không khác trong dữ liệu lưu.

FiQA Pool-aware-50 P50/P95 cold là 810,68/1028,66 ms, warm 558,34/735,89 ms; fixed30 cold 617,34/801,82 ms, warm 457,81/630,75 ms. SciFact Pool-aware-50 cold 506,29/575,96 ms, warm 235,99/270,65 ms; fixed50 cold 423,46/472,41 ms. Giảm số cặp không suy ra giảm độ trễ. Tất cả là độ trễ engine/giai đoạn Kaggle T4, không phải Modal hay HTTP; thứ tự cold–warm cố định, không diễn giải nhân quả. CPU hậu xử lý mất 989,54 giây, RSS đỉnh 288,41 MiB, được ghi riêng. Không biết hóa đơn hay thời gian cấp phát GPU; ước tính $0 không phải đối soát hóa đơn.

Không có lỗi lượt đo, trace thiếu, dispatch không rõ/trùng, CE chưa rõ, vượt deadline hoặc vi phạm ngân sách. **Toàn bộ 28.440 lượt đo abstain**, không gọi LLM, vì assessor đóng băng có minimum_coverage=null và trả UNKNOWN. Không được diễn giải thành mọi truy vấn thực sự không có bằng chứng. Chưa có đánh giá độ đúng câu trả lời, hỗ trợ ngữ nghĩa của trích dẫn hoặc hiệu quả sử dụng thực tế.

## Ý nghĩa nghiên cứu và bước tiếp theo

RQ6 nhận được bằng chứng tích cực về khả năng tích hợp truy xuất/điều phối giới hạn ngân sách, trace và cache trên Kaggle. Chưa chứng minh hiệu quả bổ sung của đặc trưng pool, lựa chọn tập con tùy ý có học, chất lượng câu trả lời end-to-end hoặc vận hành Modal. Chạy chính sách SciFact không đổi trên FiQA cho thấy chuyển được thực thi, không chứng minh lợi thế tổng quát hóa. Không ghép cặp truy vấn giữa hai miền và không chọn ngưỡng/K mới từ TEST. Giữ nguyên kết quả âm và chưa rõ; S2/S4 vẫn chưa khả dụng.

Giới hạn nguồn gốc FiQA vẫn giữ: byte truy vấn/qrels hiện tại được chủ sở hữu đóng băng, nhưng thiếu khóa hash lịch sử và tệp tải gốc để xác thực độc lập. Đủ 648 truy vấn không xác thực byte nguồn.

Báo cáo Anh/Việt, bảng theo truy vấn, thống kê, hình PNG/SVG và 60 cấu hình Studio đã làm sạch đều có. Studio chỉ sẵn sàng làm đầu vào tích hợp, còn chờ duyệt danh mục và ánh xạ schema; chưa công bố. AG5.6 sẵn sàng cho thiết kế/triển khai sau này với tác vụ tự soạn, assessor riêng, câu trả lời có trích dẫn và xác minh Modal giới hạn. **Không thực thi AG5.6 trong lượt này.** Xem kế hoạch kèm theo; bản tiếng Anh chứa đầy đủ bảng số và đường dẫn bằng chứng.
'''
    (OUT/'ag5_5_closure_summary_vi.md').write_text(vi,encoding='utf-8')


if __name__=='__main__':main()
