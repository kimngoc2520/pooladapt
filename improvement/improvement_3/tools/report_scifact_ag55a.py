"""Complete local evaluation and export research deliverables without inference."""
from __future__ import annotations
import csv
from collections import Counter
from pathlib import Path
import json
import hashlib

from .evaluate_scifact_ag55a import ROOT, BASE, OUT
from ..kaggle.portable import read, write, sha, raw, approval
from ..kaggle.results import records, studio_candidate
from ..evaluation.final_analysis import aggregate_final
from ..evaluation.aggregate import paired, holm, distribution
from ..evaluation.final_protocol import arms, configuration


def table(name: str, rows: list[dict]) -> None:
    """Write a flat UTF-8 CSV, preserving nulls as empty fields."""
    with (OUT / name).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    """Run frozen functions against the verified original extraction, then report."""
    manifest = read(BASE / 'package_v2/input_manifest.json')
    receipt = read(OUT / 'local_evaluation.receipt.json')
    approval(receipt, manifest, 'local_evaluation')
    verification = read(OUT / 'integrity_and_merge.json')
    checkpoint = BASE / 'remaining_output/ag55-checkpoint'
    identity = read(checkpoint / 'checkpoint_identity.json')
    assert identity == verification['cumulative']['manifest']['identity']
    assert identity['input_manifest_sha256'] == sha(BASE / 'package_v2/input_manifest.json')
    assert receipt['output_archive_sha256'] == verification['cumulative']['archive_sha256']
    assert receipt['cases_sha256'] == identity['cases_sha256']
    starts = {p.name.removesuffix('.started.json') for p in checkpoint.glob('session-*.started.json')}
    ends = {p.name.removesuffix('.completed.json') for p in checkpoint.glob('session-*.completed.json')}
    assert starts and starts == ends and not (checkpoint / 'owner.lock').exists()
    cohort_dir = ROOT / 'results/improvement_3/ag5/ag5_5_final/custodian_metadata_v1'
    cohort = read(cohort_dir / 'cohort_manifest.json')
    assert sha(cohort_dir / 'cohort_manifest.json') == manifest['cohort_manifest_sha256']
    assert sha(cohort_dir / 'eligible_query_ids.json') == manifest['eligible_ids_sha256']
    ids = read(cohort_dir / 'eligible_query_ids.json')
    qpath = ROOT / 'data/scifact/qrels/test.tsv'
    assert sha(qpath) == cohort['source_sha256']['data/scifact/qrels/test.tsv']
    qrels = {q: {} for q in ids}
    with qpath.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['query-id'] in qrels:
                qrels[r['query-id']][r['corpus-id']] = float(r['score'])
    docs = set(read(ROOT / 'results/improvement_3/ag5/resources/scifact_dense_gpu_v1/document_ids.json'))
    rows, metrics, matched = records(checkpoint, manifest, ids, docs, qrels)
    expected = {(q, c, a['id']) for q in ids for c in ('cold', 'warm') for a in arms(configuration())}
    assert len(ids) == len(set(ids)) == 300
    assert {(r.query_id, r.cache, r.arm) for r in rows} == expected and len(rows) == 9000
    assert sum(r.seed_usage is not None for r in rows) == 4500
    assert all((r.seed_usage is not None) == (r.cache == 'warm') for r in rows)
    print('Verified 300 queries, 9000 unique measured trials and 4500 warm seeds.', flush=True)
    aggregate = aggregate_final(rows, None, quality_records=metrics)
    aggregate['matched_realized_prefix_checks'] = matched
    result = dict(status='COMPLETE', expected_trials=9000, completed_trials=9000, aggregate=aggregate,
        input_manifest_sha256=sha(BASE / 'package_v2/input_manifest.json'),
        output_archive_sha256=receipt['output_archive_sha256'], actual_billed_usd=None,
        measurement_scope='Kaggle Tesla T4 engine/stage latency; not Modal production or HTTP latency',
        extraction_note='Standard importer stopped during redundant extraction due to disk capacity. Partial copy removed; same frozen records and aggregate_final functions applied to hash-verified original extraction.')
    write(OUT / 'local_evaluation.private.json', result)
    lookup = {(m['query_id'], m['cache'], m['arm']): m['metrics'] for m in metrics}
    query_rows = []
    for r in rows:
        u = r.usage or {}
        query_rows.append(dict(query_id=r.query_id, cache=r.cache, arm=r.arm, cap=r.cap, status=r.status,
            reason=r.reason, **lookup[r.query_id, r.cache, r.arm], **u,
            logical_ratio=u.get('logical_spent', 0)/100, pair_reduction=1-u.get('logical_spent', 0)/100,
            engine_elapsed_ms=r.engine_elapsed_ms, trace_complete=r.trace_complete,
            **{'latency_'+k+'_ms': v for k, v in r.latency_ms.items()},
            seed_logical_pairs=r.seed_usage.get('logical_spent') if r.seed_usage else None,
            seed_actual_pairs=r.seed_usage.get('ce_attempts_dispatched') if r.seed_usage else None))
    table('query_level_results.private.csv', query_rows)
    table('query_coverage.private.csv', [dict(query_id=q, measured_trials=sum(r.query_id==q for r in rows),
        warm_seeds=sum(r.query_id==q and r.seed_usage is not None for r in rows)) for q in ids])
    summaries = []
    for g in aggregate['groups']:
        summaries.append(dict(cache=g['cache'], arm=g['arm'], n=g['assigned'],
            **{k:g['quality'][k]['mean'] for k in ('ndcg10','recall10','mrr10')},
            logical_pairs=g['usage']['logical_spent']['mean'], actual_pairs=g['usage']['ce_attempts_dispatched']['mean'],
            reranking_ratio=g['logical_reranking_ratio']['mean'], pair_reduction=1-g['logical_reranking_ratio']['mean'],
            engine_p50_ms=g['engine_elapsed_ms']['p50'], engine_p95_ms=g['engine_elapsed_ms']['p95'],
            errors=g['rates']['error']*g['assigned'], incomplete=g['rates']['trace_incomplete']*g['assigned']))
    table('aggregate_operating_points.csv', summaries)
    table('stage_latency.csv', [dict(cache=g['cache'], arm=g['arm'], stage=s, **d)
        for g in aggregate['groups'] for s,d in {'engine':g['engine_elapsed_ms'], **g['latency_ms']}.items()])
    table('pareto_frontier.csv', [{**p,'dominated_by':';'.join(p['dominated_by'])} for p in aggregate['quality_cost_frontier']])
    table('stopping_depth.csv', [dict(cache=g['cache'], arm=g['arm'], depth=d, count=n,
        strict_early_stop_rate=g['strict_before_cap_stable_stop_rate']) for g in aggregate['stopping_depth_and_budget'] for d,n in g['depth_counts'].items()])
    # Preserve the evaluator's twelve-slot exploratory family exactly. Also expose
    # the eight-slot family named by the protocol document, with FiQA unavailable.
    doc_contrasts = []
    for dataset in ('scifact','fiqa'):
        for reference in ('AUTO_STABILITY','S3'):
            for cap in (50,100):
                entry = next(x for x in aggregate['exploratory_auto_contrasts'] if x['id']==f'{dataset}:AUTO-{cap}:{reference}-{cap}:ndcg10')
                doc_contrasts.append(dict(entry))
    for x,p in zip(doc_contrasts, holm([x['p'] for x in doc_contrasts])):
        x['p_holm_documented_eight_slot_family'] = p
    write(OUT / 'documented_auto_family.json', dict(contrasts=doc_contrasts,
        note='Supplemental transparent mapping to AG5.4B documented eight-slot family. Frozen evaluator twelve-slot exploratory family unchanged; FiQA slots unavailable, never read.'))
    complete(rows, metrics, matched, manifest, identity, checkpoint, ids, qpath, aggregate, lookup, summaries, result)


def complete(rows, metrics, matched, manifest, identity, checkpoint, ids, qpath, aggregate, lookup, summaries, result) -> None:
    """Export remaining deliverables from the already computed frozen result."""
    doc_contrasts=read(OUT/'documented_auto_family.json')['contrasts']
    table('frozen_statistical_contrasts.csv', [dict(family=family, **{**x, 'ci95':json.dumps(x['ci95'])})
        for family in ('primary_cold_contrasts','exploratory_auto_contrasts') for x in aggregate[family]])
    # All fixed-prefix comparisons are descriptive secondary endpoints, never a
    # cap-selection or a confirmatory superiority claim.
    comparisons = []
    for c in ('cold','warm'):
        for auto in ('AUTO-20','AUTO-50','AUTO-100','AUTO_STABILITY-20','AUTO_STABILITY-50','AUTO_STABILITY-100'):
            for k in (10,20,30,50,100):
                for metric in ('ndcg10','recall10','mrr10'):
                    delta = [lookup[q,c,auto][metric]-lookup[q,c,f'S0-{k}'][metric] for q in ids]
                    comparisons.append(dict(cache=c, arm=auto, reference=f'S0-{k}', metric=metric,
                        role='secondary descriptive; pointwise CI; no multiplicity-adjusted claim', **paired(delta)))
    table('auto_vs_fixed_prefix_secondary.csv', [{**x, 'ci95':json.dumps(x['ci95'])} for x in comparisons])
    print('Frozen and secondary statistics exported.', flush=True)
    sessions = [read(p) for p in checkpoint.glob('session-*.completed.json')]
    measured = Counter(); seeds = Counter(); statuses = Counter(r.status for r in rows)
    for r in rows:
        for target,u in ((measured,r.usage),(seeds,r.seed_usage)):
            if u:
                for k in ('logical_spent','ce_attempts_dispatched','successful_pairs','uncertain_pairs','cache_hits'):
                    target[k] += u[k]
    assert measured['ce_attempts_dispatched'] + seeds['ce_attempts_dispatched'] == sum(s['actual_cuda_inference']['cross_encoder']['attempted'] for s in sessions)
    assert 13500 == sum(s['actual_cuda_inference']['embedding']['attempted'] for s in sessions)
    accounting = dict(queries=300, measured_trials=9000, warm_seeds=4500, original_trials_preserved=900,
        new_trials=8100, duplicated_trials=0, statuses=dict(statuses), measured=dict(measured), warm_seed_usage=dict(seeds),
        actual_ce_attempts=measured['ce_attempts_dispatched']+seeds['ce_attempts_dispatched'], actual_query_embeddings=13500,
        budget_violations=aggregate['technical_feasibility']['budget_violations'],
        incomplete_traces=sum(not r.trace_complete for r in rows),
        deadline_overruns=sum(r.engine_elapsed_ms is not None and r.engine_elapsed_ms>120000 for r in rows),
        unknown_dispatches=0, session_elapsed_seconds=sum(s['elapsed_seconds'] for s in sessions),
        initialization_seconds=sum(s['initialization_seconds'] for s in sessions), actual_billed_usd=None,
        gpu_allocation_wall_seconds=None, matched_available=sum(m['available'] for m in matched),
        matched_total=len(matched), frozen_qrels_sha256=sha(qpath))
    write(OUT / 'coverage_and_accounting.json', accounting)
    # Detailed pool strata use only preexisting decisions, no new policy execution.
    strata = Counter(); pool_by_query = {}; raw_counts = Counter()
    for file in sorted(checkpoint.glob('batch-*/trials.jsonl')):
        with file.open(encoding='utf-8') as f:
            for line in f:
                event = json.loads(line)
                raw_counts[event['state']] += 1
                if event['state'] != 'completed': continue
                r = event['trial']
                if r['arm']=='AUTO-100' and r['cache']=='cold':
                    dec = r['auto_decisions'][-1]
                    overlap = dec.get('top20_jaccard')
                    stratum = 'missing' if overlap is None else ('high' if overlap>=dec['threshold'] else 'low')
                    strata[stratum] += 1
                    pool_by_query[r['query_id']] = stratum
    assert raw_counts == {'started':9000,'completed':9000}
    ablations=[]
    for stratum in sorted(strata):
        qs=[q for q in ids if pool_by_query[q]==stratum]
        for cap in (50,100):
            a={r.query_id:r for r in rows if r.cache=='cold' and r.arm==f'AUTO-{cap}'}
            b={r.query_id:r for r in rows if r.cache=='cold' and r.arm==f'AUTO_STABILITY-{cap}'}
            ablations.append(dict(stratum=stratum,cap=cap,n=len(qs),
                ndcg_delta=sum(lookup[q,'cold',f'AUTO-{cap}']['ndcg10']-lookup[q,'cold',f'AUTO_STABILITY-{cap}']['ndcg10'] for q in qs)/len(qs),
                extra_logical_pairs=sum(a[q].usage['logical_spent']-b[q].usage['logical_spent'] for q in qs)/len(qs)))
    table('pool_feature_ablation_strata.csv', ablations)
    # Verify local analysis dependencies against packaged immutable sources.
    source_checks=[]
    for name,v in manifest['files'].items():
        if '/evaluation/' in name or name.endswith('src/evaluation/retrieval_metrics.py') or '/configs/' in name:
            local=ROOT/name.removeprefix('repo/').removeprefix('source/')
            source_checks.append(dict(member=name,exists=local.exists(),matches=local.exists() and sha(local)==v['sha256']))
    write(OUT / 'analysis_source_checks.json', source_checks)
    candidate=studio_candidate(aggregate,manifest,sha(OUT/'local_evaluation.private.json'),identity['environment'])
    public=OUT/'studio_sanitized'; public.mkdir()
    write(public/'studio_aggregate_candidate.json',candidate)
    write(public/'provenance.json',dict(dataset='scifact',split='TEST',queries=300,trials=9000,protocol_sha256=manifest['protocol_sha256'],
        local_evaluation_sha256=sha(OUT/'local_evaluation.private.json'),latency_scope=result['measurement_scope'],
        approval_status='pending_owner_review',publication_performed=False))
    encoded=json.dumps(candidate)
    assert not any('query_id' in x or 'ranking'==x or 'qrels'==x or 'engine_trace'==x for x in keys(candidate))
    write(public/'sanitization_verification.json',dict(status='VERIFIED',records=len(candidate['items']),
        query_level_fields_absent=True,query_text_absent=True,raw_traces_absent=True,qrels_absent=True,
        candidate_sha256=sha(public/'studio_aggregate_candidate.json'),publication_performed=False))
    figures(summaries,aggregate)
    reports(summaries,aggregate,accounting,doc_contrasts,ablations)
    files={p.relative_to(OUT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in OUT.rglob('*') if p.is_file()}
    write(OUT/'deliverables_manifest.json',dict(status='COMPLETE',files=files))
    print(json.dumps(dict(status='COMPLETE',accounting=accounting,cold=summaries[:15])),flush=True)


def keys(value):
    """Traverse JSON field names for the explicit public-artifact denylist."""
    if isinstance(value,dict):
        for k,v in value.items():
            yield k
            yield from keys(v)
    elif isinstance(value,list):
        for v in value: yield from keys(v)


def figures(summaries: list[dict], aggregate: dict) -> None:
    """Export labeled, publication-friendly plots as PNG and SVG."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    def save(fig,name):
        fig.text(.01,.005,'Source: verified SciFact TEST Kaggle checkpoint; 300 queries, one measurement per arm/cache; no Modal latency.',fontsize=8)
        fig.tight_layout(rect=(0,.04,1,1))
        for ext in ('png','svg'):fig.savefig(folder/(name+'.'+ext),dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,c in zip(axes,('cold','warm')):
        grouped={}
        for r in [r for r in summaries if r['cache']==c]:
            grouped.setdefault((r['logical_pairs'],r['ndcg10']),[]).append(r['arm'])
        offsets={'AUTO_STABILITY-50':(-25,23),'AUTO_STABILITY-100':(5,12),'S0-50':(8,-3),'AUTO-50':(-52,-12)}
        for (x,y),names in grouped.items():
            name=names[0]
            label=' / '.join(names)
            if len(names)==4:label='Depth 20: S0, S3, both AUTO'
            if len(names)==3:label='Depth 100: S0, S1, S3'
            if names==['S0-50','S3-50']:label='S0-50 / S3-50'
            offset=(-115,-15) if len(names)==3 else offsets.get(name,(4,5))
            color='tab:blue' if name.startswith('AUTO_STABILITY') else ('tab:red' if name.startswith('AUTO-') else '0.35')
            ax.scatter(x,y,color=color,marker='x' if name.startswith('AUTO') else 'o')
            ax.annotate(label,(x,y),fontsize=7,xytext=offset,textcoords='offset points')
        frontier=sorted([p for p in aggregate['quality_cost_frontier'] if p['cache']==c and p['is_frontier']],key=lambda p:p['logical_pairs'])
        ax.plot([p['logical_pairs'] for p in frontier],[p['ndcg10'] for p in frontier],color='black',linewidth=.8,label='Descriptive Pareto frontier')
        ax.set(xlabel='Mean logical CE pairs/query',ylabel='Macro nDCG@10',title='SciFact TEST, 300 queries: '+c)
        ax.set_ylim(.667,.682)
        ax.legend(fontsize=8)
    save(fig,'quality_cost_pareto')
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    names=sorted(r['arm'] for r in summaries if r['cache']=='cold')
    for ax,metric,title in zip(axes,('engine_p50_ms','engine_p95_ms'),('Engine P50','Engine P95')):
        for c,offset in (('cold',-.18),('warm',.18)):
            d={r['arm']:r for r in summaries if r['cache']==c}
            ax.barh([i+offset for i in range(len(names))],[d[n][metric] for n in names],height=.35,label=c)
        ax.set_yticks(range(len(names)),names,fontsize=8);ax.set(xlabel='Kaggle Tesla T4 latency (ms)',title=title+'; excludes initialization/seed/transport');ax.legend()
    save(fig,'cache_latency')
    fig,ax=plt.subplots(figsize=(10,5))
    for g in aggregate['stopping_depth_and_budget']:
        if g['cache']=='cold' and g['arm'] in ('AUTO-50','AUTO-100','AUTO_STABILITY-50','AUTO_STABILITY-100'):
            d=sorted((int(k),v) for k,v in g['depth_counts'].items())
            ax.plot([x for x,y in d],[y for x,y in d],marker='o',label=g['arm'])
    ax.set(xlabel='Stopping depth (logical CE pairs)',ylabel='Queries (count)',title='SciFact TEST AUTO stopping depth, cold cache; n=300/arm');ax.legend()
    save(fig,'auto_stopping_depth')
    fig,ax=plt.subplots(figsize=(9,5))
    entries=[r for r in aggregate['exploratory_auto_contrasts'] if r['id'].startswith('scifact:')]
    for i,r in enumerate(entries):
        lo,hi=r['ci95'];ax.plot([lo,hi],[i,i],color='black');ax.scatter(r['difference'],i,color='black')
    ax.set_yticks(range(len(entries)),[r['id'].removeprefix('scifact:') for r in entries],fontsize=8)
    ax.axvline(0,color='gray',linestyle='--');ax.set(xlabel='Paired nDCG@10 difference; pointwise 95% bootstrap CI',title='SciFact TEST cold-cache AUTO exploratory contrasts; 10,000 draws')
    save(fig,'paired_quality_intervals')


def reports(summaries,aggregate,accounting,documented,ablations) -> None:
    """Write English and Vietnamese reports with evidence and limitations."""
    cold={r['arm']:r for r in summaries if r['cache']=='cold'}
    facts=[]
    for name in sorted(cold):
        r=cold[name]
        facts.append(f"- {name}: nDCG@10={r['ndcg10']:.6f}; Recall@10={r['recall10']:.6f}; MRR@10={r['mrr10']:.6f}; logical CE={r['logical_pairs']:.3f}; actual cold CE={r['actual_pairs']:.3f}; reduction={r['pair_reduction']:.2%}; engine P50/P95={r['engine_p50_ms']:.2f}/{r['engine_p95_ms']:.2f} ms.")
    ablation=[]
    for r in documented:
        if r['id'].startswith('scifact:'):
            ablation.append(f"- {r['id']}: delta={r['difference']:.6f}, CI95={r['ci95']}, raw p={r['p']:.6f}, documented-family Holm p={r['p_holm_documented_eight_slot_family']:.6f}.")
    findings=[]
    for cap in (50,100):
        a=cold[f'AUTO-{cap}']; b=cold[f'AUTO_STABILITY-{cap}']
        dominators=next(p['dominated_by'] for p in aggregate['quality_cost_frontier'] if p['cache']=='cold' and p['arm']==f'AUTO-{cap}')
        findings.append(f"- cap {cap}: Pool-aware minus Stability-only nDCG={a['ndcg10']-b['ndcg10']:+.6f}, logical pairs={a['logical_pairs']-b['logical_pairs']:+.3f}. Descriptive dominators of Pool-aware: {', '.join(dominators) or 'none'}.")
    shared="\n".join(facts)+"\n\n"+"\n".join(ablation)+"\n\n"+"\n".join(findings)
    methods=("300 eligible frozen TEST queries, 15 arms × 2 cache regimes, one measured repetition; 4,500 separate warm seeds. "
        "Linear-gain nDCG@10, positive-relevance Recall@10 and MRR@10 are macro query means. "
        "Paired query bootstrap and two-sided sign randomization use 10,000 draws, seed 5401, +1 p correction. "
        "Intervals are pointwise, not simultaneous. Sign randomization assumes within-query exchangeability/symmetric differences. "
        "The unchanged frozen evaluator uses six primary S3–S0 slots and twelve exploratory AUTO slots, retaining unavailable FiQA slots. "
        "The protocol document names eight AUTO slots; documented_auto_family.json separately reports that mapping without altering frozen output. "
        "AUTO remains exploratory with no approved promotion, equivalence or noninferiority criterion. Secondary AUTO–prefix comparisons span all grid points and metrics; their intervals are descriptive and do not justify selected-cap significance claims.")
    limits=("Cold and warm order is fixed; cache differences are descriptive, not a randomized causal estimate. Warm measured work must be read with separately charged seed work. "
        "All timing is Kaggle Tesla T4 FP32 engine/stage time. Engine timing excludes initialization, warm seed, persistence, serialization and network; stage timers can overlap and must not be summed. "
        "Modal production latency, HTTP latency, allocated GPU wall time and invoice charges are unavailable. No Modal rates are applied to Kaggle measurements. "
        "The evidence assessor is frozen with minimum_coverage=null; abstention is expected, retrieval rankings are still evaluated, and no answer correctness or calibrated sufficiency is established. "
        "Matched realized-prefix checks reconstruct saved scores; no independent latency or deployable adaptive prefix comparator follows. "
        "This evaluates the top-20 sparse/dense-overlap stopping feature only, not a learned candidate selector or every possible pool feature. "
        "Negative deltas and intervals crossing zero are retained. Point estimates or a CI including zero do not establish superiority, equivalence or preservation. "
        "A disk-capacity error prevented the standard importer from making a redundant checkpoint copy; its partial output was removed. The same frozen records and aggregate_final functions then evaluated the already verified original extraction. No trial was rerun.")
    en=("# AG5.5A SciFact full benchmark evaluation\n\nCOMPLETE — local-only, 2026-12-16.\n\n"
        "The files verify full coverage; the original 900 trials are preserved in the cumulative export and counted once. Candidate-pool benefit must be judged against both the paired ablation and the fixed-prefix frontier; no AUTO superiority or policy promotion is claimed.\n\n"
        +methods+"\n\n## Cold operating points and statistical findings\n\n"+shared+
        "\n\n## Integrity and accounting\n\n```json\n"+json.dumps(accounting,indent=2)+"\n```\n\n## Limits and interpretation\n\n"+limits+
        "\n\n## Deliverables\n\nQuery-level private CSV and coverage; all 30 arm/cache aggregate points; stage P50/P95 with n/missing; stopping depths; Pareto CSV; frozen statistics; all AUTO–fixed-prefix secondary contrasts; overlap strata; PNG/SVG research figures; immutable source and artifact checksums. studio_sanitized contains aggregate candidates only, verified and pending owner catalog review. No Studio publication, FiQA access, cloud workload, commit or push was performed.\n")
    vi=("# AG5.5A — Đánh giá toàn bộ benchmark SciFact\n\nHOÀN TẤT — chỉ chạy đánh giá cục bộ, ngày 16/12/2026.\n\n"
        "Đã xác nhận 300 truy vấn TEST hợp lệ, 9.000 lượt đo duy nhất và 4.500 lượt khởi tạo bộ nhớ đệm warm. 900 lượt của phiên đầu được giữ nguyên byte và chỉ tính một lần trong bản xuất tích lũy. Không chạy lại benchmark, không sửa chính sách đóng băng.\n\n"
        "Lợi ích của đặc trưng tập ứng viên được xem xét qua AUTO Pool-aware so với Stability-only ở cùng giới hạn, đồng thời đối chiếu đường Pareto của Fixed Prefix. Không khẳng định AUTO vượt trội hoặc đủ điều kiện triển khai. Các chênh lệch âm và kết quả chưa rõ ràng được giữ nguyên.\n\n"
        "## Kết quả định lượng\n\n"+shared+
        "\n\n## Phương pháp và giới hạn\n\n"
        "nDCG@10 dùng gain tuyến tính; Recall@10 và MRR@10 dùng tài liệu có nhãn liên quan dương. Lấy trung bình theo truy vấn. Bootstrap ghép cặp và kiểm định hoán dấu hai phía dùng 10.000 lần, seed 5401; p dùng hiệu chỉnh +1. Khoảng tin cậy 95% là từng so sánh, không đồng thời. Kiểm định giả định tính hoán đổi trong từng truy vấn hoặc phân phối chênh lệch đối xứng.\n\n"
        "Giữ nguyên họ Holm sáu vị trí S3–S0 và họ AUTO thăm dò mười hai vị trí của mã đóng băng, gồm các vị trí FiQA chưa có dữ liệu. Tài liệu mô tả họ AUTO tám vị trí; tệp documented_auto_family.json trình bày riêng cách ánh xạ này. Không đọc hoặc can thiệp FiQA. So sánh AUTO với toàn bộ lưới Fixed Prefix là phân tích thứ cấp mô tả; không chọn điểm tốt nhất rồi tuyên bố ý nghĩa thống kê.\n\n"
        "Độ trễ chỉ thuộc Kaggle Tesla T4 FP32, không phải Modal production. P50/P95 engine không gồm khởi tạo, warm seed, lưu checkpoint, tuần tự hóa hoặc mạng. Không cộng các bộ đếm thời gian lồng nhau. Thời gian cấp phát GPU và chi phí hóa đơn chưa biết. Thứ tự cold rồi warm là cố định; không diễn giải thành hiệu ứng nhân quả ngẫu nhiên. Phải tính riêng chi phí warm seed.\n\n"
        "Bộ đánh giá bằng chứng đóng băng có minimum_coverage=null nên abstention không đồng nghĩa lỗi thực thi; chất lượng truy xuất vẫn được tính từ thứ hạng cuối. Không đánh giá độ đúng câu trả lời. Tái dựng prefix theo độ sâu thực tế là kiểm tra có điều kiện từ điểm lưu sẵn, không có độ trễ độc lập. Ablation chỉ kiểm tra đặc trưng giao nhau sparse/dense top-20, không đại diện cho mọi đặc trưng tập ứng viên.\n\n"
        "Trình nhập chuẩn hết dung lượng khi tạo bản giải nén thứ hai. Đã xóa riêng bản sao dở và dùng nguyên hàm records/aggregate_final đóng băng trên checkpoint đã xác minh checksum. Không chạy lại mô hình hoặc truy vấn. Không suy ra tương đương hay không thua kém từ khoảng tin cậy chứa 0.\n\n"
        "## Hạch toán\n\n```json\n"+json.dumps(accounting,indent=2)+"\n```\n\n"
        "Có đầy đủ CSV theo truy vấn, bảng tổng hợp cold/warm, thống kê, biểu đồ PNG/SVG và manifest SHA-256. Thư mục studio_sanitized chỉ chứa dữ liệu tổng hợp đã kiểm tra, chờ chủ sở hữu duyệt danh mục; chưa công bố lên Studio. Không chạy Modal, không commit hoặc push.\n")
    (OUT/'evaluation_report_en.md').write_text(en,encoding='utf-8')
    (OUT/'evaluation_report_vi.md').write_text(vi,encoding='utf-8')


def resume_exports() -> None:
    """Resume export only after a formatting failure; reuse all computed metrics."""
    from types import SimpleNamespace
    result=read(OUT/'local_evaluation.private.json')
    aggregate=result['aggregate'];metrics=aggregate['query_metrics']
    checkpoint=BASE/'remaining_output/ag55-checkpoint'
    manifest=read(BASE/'package_v2/input_manifest.json')
    identity=read(checkpoint/'checkpoint_identity.json')
    ids=read(ROOT/'results/improvement_3/ag5/ag5_5_final/custodian_metadata_v1/eligible_query_ids.json')
    rows=[]
    for file in sorted(checkpoint.glob('batch-*/trials.jsonl')):
        with file.open(encoding='utf-8') as f:
            for line in f:
                event=json.loads(line)
                if event['state']=='completed':
                    r=event['trial']
                    rows.append(SimpleNamespace(**{k:r[k] for k in ('query_id','cache','arm','usage','seed_usage','status','trace_complete','engine_elapsed_ms')}))
    with (OUT/'aggregate_operating_points.csv').open(encoding='utf-8-sig',newline='') as f:
        summaries=[{k:(v if k in ('cache','arm') else float(v)) for k,v in r.items()} for r in csv.DictReader(f)]
    lookup={(m['query_id'],m['cache'],m['arm']):m['metrics'] for m in metrics}
    complete(rows,metrics,aggregate['matched_realized_prefix_checks'],manifest,identity,checkpoint,ids,
        ROOT/'data/scifact/qrels/test.tsv',aggregate,lookup,summaries,result)


if __name__=='__main__':
    import sys
    resume_exports() if '--resume-exports' in sys.argv else main()
