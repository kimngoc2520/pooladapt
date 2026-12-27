"""FiQA and cross-domain artifact exports from completed frozen evaluations."""
from __future__ import annotations
import csv
from collections import Counter
import json
from pathlib import Path
from typing import Any

from .evaluate_ag55bc import ROOT, BASE, OUT, SCI, CROSS
from ..kaggle.portable import read, raw, sha, write
from ..evaluation.aggregate import paired, holm
from ..evaluation.final_protocol import FinalTrial, arms, configuration


def table(folder: Path,name: str,rows: list[dict]) -> None:
    """Export finite, flat UTF-8 CSV records with explicit empty nulls."""
    with (folder/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def check_manifest(folder: Path) -> dict:
    """Verify all existing deliverables without evaluating their queries again."""
    m=read(folder/'deliverables_manifest.json')
    for name,r in m['files'].items():
        assert (folder/name).stat().st_size==r['bytes'] and sha(folder/name)==r['sha256'],name
    return m


def seal(folder: Path) -> None:
    """Bind generated outputs and analysis scripts in one checksummed manifest."""
    files={p.relative_to(folder).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p))
        for p in folder.rglob('*') if p.is_file() and p.name!='deliverables_manifest.json'}
    scripts={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(__file__).with_name('evaluate_ag55bc.py'))}
    write(folder/'deliverables_manifest.json',dict(status='COMPLETE',files=files,analysis_scripts=scripts))
    check_manifest(folder)


def points(aggregate: dict) -> list[dict]:
    """Flatten scientific metrics without mixing dataset or cache populations."""
    return [dict(dataset=g['dataset'],cache=g['cache'],arm=g['arm'],n=g['assigned'],
        **{k:g['quality'][k]['mean'] for k in ('ndcg10','recall10','mrr10')},
        logical_pairs=g['usage']['logical_spent']['mean'],actual_pairs=g['usage']['ce_attempts_dispatched']['mean'],
        cache_hits=g['usage']['cache_hits']['mean'],reranking_ratio=g['logical_reranking_ratio']['mean'],
        pair_reduction=1-g['logical_reranking_ratio']['mean'],engine_p50_ms=g['engine_elapsed_ms']['p50'],
        engine_p95_ms=g['engine_elapsed_ms']['p95'],errors=g['rates']['error']*g['assigned'],
        incomplete=g['rates']['trace_incomplete']*g['assigned']) for g in aggregate['groups']]


def frontiers(folder: Path,data: list[dict]) -> None:
    """Strict dominance with ties preserved, separate logical and physical axes."""
    result=[]
    for dataset in sorted({p['dataset'] for p in data}):
        for cache in ('cold','warm'):
            for population in ('all_arms','fixed_prefix_only'):
                peers=[p for p in data if p['dataset']==dataset and p['cache']==cache and (population=='all_arms' or p['arm'].startswith('S0-'))]
                for axis in ('logical_pairs','actual_pairs'):
                    for p in peers:
                        dominated=[o['arm'] for o in peers if o['ndcg10']>=p['ndcg10'] and o[axis]<=p[axis] and (o['ndcg10']>p['ndcg10'] or o[axis]<p[axis])]
                        result.append(dict(dataset=dataset,cache=cache,population=population,cost_axis=axis,
                            arm=p['arm'],cost=p[axis],ndcg10=p['ndcg10'],is_frontier=not dominated,dominated_by=';'.join(dominated)))
    table(folder,'pareto_frontiers.csv',result)


def family_mapping(aggregate: dict) -> list[dict]:
    """Expose documented eight-slot AUTO family beside frozen twelve-slot family."""
    values=[dict(x) for x in aggregate['exploratory_auto_contrasts'] if ':S0-20:' not in x['id']]
    assert len(values)==8
    for x,p in zip(values,holm([x['p'] for x in values])):x['p_holm_documented_eight']=p
    return values


def export_fiqa() -> tuple[dict,list,dict]:
    """Create FiQA tables/accounting using verified frozen compact records."""
    result=read(OUT/'frozen_evaluation/local_evaluation.private.json')
    assert result['status']=='COMPLETE'
    aggregate=result['aggregate']
    rows=[FinalTrial.model_validate_json(l) for l in (OUT/'frozen_evaluation/compact_rows.private.jsonl').open(encoding='utf-8')]
    ids=read(BASE/'cohort_v1/eligible_query_ids.json')
    assert len(ids)==len(set(ids))==648
    assert len(rows)==19440 and sum(r.seed_usage is not None for r in rows)==9720
    assert {(r.query_id,r.cache,r.arm) for r in rows}=={(q,c,a['id']) for q in ids for c in ('cold','warm') for a in arms(configuration())}
    assert all((r.seed_usage is not None)==(r.cache=='warm') for r in rows)
    metrics={(m['query_id'],m['cache'],m['arm']):m['metrics'] for m in aggregate['query_metrics']}
    qr=[]
    for r in rows:
        qr.append(dict(query_id=r.query_id,dataset=r.dataset,cache=r.cache,arm=r.arm,cap=r.cap,status=r.status,
            reason=r.reason,trace_complete=r.trace_complete,**metrics[r.query_id,r.cache,r.arm],**(r.usage or {}),
            engine_elapsed_ms=r.engine_elapsed_ms,**{'latency_'+k+'_ms':v for k,v in r.latency_ms.items()},
            seed_logical_pairs=r.seed_usage.get('logical_spent') if r.seed_usage else None,
            seed_actual_pairs=r.seed_usage.get('ce_attempts_dispatched') if r.seed_usage else None,
            top20_jaccard=r.auto_decisions[-1].get('top20_jaccard') if r.auto_decisions else None))
    table(OUT,'query_level_results.private.csv',qr)
    counts=Counter(r.query_id for r in rows);seeds=Counter(r.query_id for r in rows if r.seed_usage is not None)
    assert all(counts[q]==30 and seeds[q]==15 for q in ids)
    table(OUT,'query_coverage.private.csv',[dict(query_id=q,measured_trials=counts[q],warm_seeds=seeds[q]) for q in ids])
    p=points(aggregate);table(OUT,'aggregate_operating_points.csv',p);frontiers(OUT,p)
    table(OUT,'stage_latency.csv',[dict(dataset=g['dataset'],cache=g['cache'],arm=g['arm'],stage=s,**v)
        for g in aggregate['groups'] for s,v in {'engine':g['engine_elapsed_ms'],**g['latency_ms']}.items()])
    table(OUT,'stopping_depth.csv',[dict(dataset=g['dataset'],cache=g['cache'],arm=g['arm'],depth=d,count=n,
        strict_early_stop_rate=g['strict_before_cap_stable_stop_rate']) for g in aggregate['stopping_depth_and_budget'] for d,n in g['depth_counts'].items()])
    table(OUT,'stop_reasons.csv',[dict(cache=g['cache'],arm=g['arm'],reason=r,count=n)
        for g in aggregate['stopping_depth_and_budget'] for r,n in g['stop_reason_counts'].items()])
    table(OUT,'frozen_statistical_contrasts.csv',[dict(family=f,**{**x,'ci95':json.dumps(x['ci95'])})
        for f in ('primary_cold_contrasts','exploratory_auto_contrasts') for x in aggregate[f]])
    write(OUT/'documented_auto_family.json',dict(contrasts=family_mapping(aggregate),
        note='Eight-slot document family is supplemental; frozen six/twelve-slot families unchanged. SciFact unavailable slots retained here; full joint adjustments in AG5.5C.'))
    budgets=[]
    for field,limit in [('logical_spent',None),('ce_attempts_dispatched',None),('retrieval_iterations',1),('selection_rounds',10),('policy_actions',24),('llm_calls',0)]:
        known=[r for r in rows if r.usage and field in r.usage]
        budgets.append(dict(category=field,n=len(known),missing=len(rows)-len(known),
            violations=sum(r.usage[field]>(r.cap if limit is None else limit) for r in known)))
    table(OUT,'budget_compliance.csv',budgets)
    totals=[Counter(),Counter()]
    for r in rows:
        for target,usage in zip(totals,(r.usage,r.seed_usage)):
            if usage:
                for k in ('logical_spent','ce_attempts_dispatched','successful_pairs','uncertain_pairs','cache_hits','unique_pairs'):target[k]+=usage[k]
    sessions=[read(p) for p in (BASE/'full_output/fiqa-checkpoint').glob('session-*.completed.json')]
    actual=sum(s['actual_cuda_inference']['cross_encoder']['attempted'] for s in sessions)
    assert actual==sum(t['ce_attempts_dispatched'] for t in totals)
    assert sum(s['actual_cuda_inference']['embedding']['attempted'] for s in sessions)==29160
    bykey={(r.query_id,r.cache,r.arm):r for r in rows}
    cache=[]
    for arm in sorted({r.arm for r in rows}):
        cache.append(dict(arm=arm,n=648,
            quality_differences=sum(metrics[q,'cold',arm]!=metrics[q,'warm',arm] for q in ids),
            depth_differences=sum(bykey[q,'cold',arm].usage['logical_spent']!=bykey[q,'warm',arm].usage['logical_spent'] for q in ids),
            cold_actual_pairs=sum(bykey[q,'cold',arm].usage['ce_attempts_dispatched'] for q in ids),
            warm_actual_pairs=sum(bykey[q,'warm',arm].usage['ce_attempts_dispatched'] for q in ids),
            warm_seed_actual_pairs=sum(bykey[q,'warm',arm].seed_usage['ce_attempts_dispatched'] for q in ids)))
    table(OUT,'cold_warm_comparison.csv',cache)
    accounting=dict(status='COMPLETE',queries=648,measured_trials=19440,warm_seeds=9720,duplicate_keys=0,
        measured=dict(totals[0]),warm_seed_usage=dict(totals[1]),actual_ce_attempts=actual,query_embeddings=29160,
        statuses=dict(Counter(r.status for r in rows)),unknown_dispatches=0,
        incomplete_traces=sum(not r.trace_complete for r in rows),budget_categories=budgets,
        deadline_overruns=sum(r.engine_elapsed_ms is not None and r.engine_elapsed_ms>120000 for r in rows),
        session_elapsed_seconds=sum(s['elapsed_seconds'] for s in sessions),initialization_seconds=sum(s['initialization_seconds'] for s in sessions),
        gpu_allocated_wall_seconds=None,actual_billed_usd=None,
        cold_warm_quality_differences=sum(r['quality_differences'] for r in cache),cold_warm_depth_differences=sum(r['depth_differences'] for r in cache))
    write(OUT/'coverage_and_accounting.json',accounting)
    print('FiQA exact coverage, CUDA/seed reconciliation, tables and frozen statistics complete.',flush=True)
    secondary=[]
    for c in ('cold','warm'):
        for auto in ('AUTO-20','AUTO-50','AUTO-100','AUTO_STABILITY-20','AUTO_STABILITY-50','AUTO_STABILITY-100'):
            for k in (10,20,30,50,100):
                for metric in ('ndcg10','recall10','mrr10'):
                    stat=paired([metrics[q,c,auto][metric]-metrics[q,c,f'S0-{k}'][metric] for q in ids])
                    secondary.append(dict(cache=c,arm=auto,reference=f'S0-{k}',metric=metric,role='secondary descriptive, pointwise CI',**{**stat,'ci95':json.dumps(stat['ci95'])}))
    table(OUT,'auto_vs_fixed_prefix_secondary.csv',secondary)
    costs=[]
    for cap in (50,100):
        for ref in (f'AUTO_STABILITY-{cap}',f'S3-{cap}','S0-20'):
            for metric in ('logical_spent','ce_attempts_dispatched','engine_elapsed_ms'):
                values=[(getattr(bykey[q,'cold',f'AUTO-{cap}'],metric)-getattr(bykey[q,'cold',ref],metric)) if metric=='engine_elapsed_ms' else
                    bykey[q,'cold',f'AUTO-{cap}'].usage[metric]-bykey[q,'cold',ref].usage[metric] for q in ids]
                s=paired(values)
                costs.append(dict(cap=cap,reference=ref,metric=metric,role='secondary descriptive, pointwise CI',**{**s,'ci95':json.dumps(s['ci95'])}))
    table(OUT,'paired_cost_latency_secondary.csv',costs)
    threshold=read(ROOT/'improvement/improvement_3/configs/ag5_4b_auto_policy.json')['threshold']
    strata=[]
    for label in ('high','low','missing'):
        qs=[]
        for q in ids:
            decisions=bykey[q,'cold','AUTO-100'].auto_decisions
            j=decisions[-1].get('top20_jaccard') if decisions else None
            if ('missing' if j is None else ('high' if j>=threshold else 'low'))==label:qs.append(q)
        if not qs:continue
        for cap in (50,100):
            strata.append(dict(stratum=label,n=len(qs),cap=cap,
                ndcg_delta=sum(metrics[q,'cold',f'AUTO-{cap}']['ndcg10']-metrics[q,'cold',f'AUTO_STABILITY-{cap}']['ndcg10'] for q in qs)/len(qs),
                extra_logical_pairs=sum(bykey[q,'cold',f'AUTO-{cap}'].usage['logical_spent']-bykey[q,'cold',f'AUTO_STABILITY-{cap}'].usage['logical_spent'] for q in qs)/len(qs)))
    table(OUT,'pool_feature_ablation_strata.csv',strata)
    return result,p,accounting


def join_statistics(scifact: dict,fiqa: dict) -> dict:
    """Reuse saved within-dataset statistics; apply the frozen joint Holm families."""
    result={}
    for family,field,size in [('primary_cold_contrasts','p_holm',6),('exploratory_auto_contrasts','p_holm_exploratory',12)]:
        values=[]
        for a,dataset in ((scifact,'scifact'),(fiqa,'fiqa')):
            values.extend(dict(x) for x in a[family] if x['id'].startswith(dataset+':'))
        assert len(values)==size and all(x['n'] in (300,648) and x['p'] is not None for x in values)
        for x,p in zip(values,holm([x['p'] for x in values])):x[field]=p
        result[family]=values
    result['documented_eight_slot_auto_family']=family_mapping(result)
    result['scope']='Within-dataset paired tests only; joint family adjustment, never query pairing across datasets.'
    result['scifact_relevance_metrics_recomputed']=False
    return result


def make_figures(folder: Path,data: list[dict],aggregates: list[dict]) -> None:
    """Generate labeled research figures with separate domain/cache populations."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir=folder/'figures';figdir.mkdir()
    def save(fig,name):
        fig.text(.01,.004,'Source: verified frozen SciFact/FiQA TEST evaluations; Kaggle Tesla T4 FP32. Domain/cache populations separate; not Modal latency.',fontsize=7)
        fig.tight_layout(rect=(0,.05,1,1))
        for ext in ('png','svg'):fig.savefig(figdir/(name+'.'+ext),dpi=180,bbox_inches='tight')
        plt.close(fig)
    domains=sorted({r['dataset'] for r in data})
    fig,axes=plt.subplots(1,len(domains),figsize=(7*len(domains),5),squeeze=False)
    families=[('S0-','Fixed prefix','o','0.3'),('S3-','Incremental','s','tab:green'),('AUTO_STABILITY-','Stability-only','x','tab:blue'),('AUTO-','Pool-aware','+','tab:red')]
    for ax,dataset in zip(axes[0],domains):
        cold=[r for r in data if r['dataset']==dataset and r['cache']=='cold']
        for prefix,label,marker,color in families:
            group=sorted([r for r in cold if r['arm'].startswith(prefix)],key=lambda r:int(r['arm'].rsplit('-',1)[1]))
            ax.plot([r['logical_pairs'] for r in group],[r['ndcg10'] for r in group],marker=marker,color=color,label=label,linewidth=.8)
            for r in group:ax.annotate(r['arm'].rsplit('-',1)[1],(r['logical_pairs'],r['ndcg10']),fontsize=7,xytext=(4,-9 if prefix=='AUTO-' else 5),textcoords='offset points')
        full=next(r for r in cold if r['arm']=='S1-100');ax.scatter(full['logical_pairs'],full['ndcg10'],facecolors='none',edgecolors='black',s=100,label='Full reranking')
        ax.set(title=f"{dataset}: cold cache, n={int(full['n'])}/arm",xlabel='Mean logical CE pairs/query',ylabel='Macro nDCG@10');ax.margins(y=.22);ax.legend(fontsize=8)
    save(fig,'quality_cost_by_domain')
    fig,axes=plt.subplots(1,len(domains),figsize=(7*len(domains),6),squeeze=False)
    for ax,dataset in zip(axes[0],domains):
        names=sorted({r['arm'] for r in data if r['dataset']==dataset})
        for cache,offset,color in [('cold',-.18,'0.35'),('warm',.18,'tab:blue')]:
            lookup={r['arm']:r for r in data if r['dataset']==dataset and r['cache']==cache}
            ax.barh([i+offset for i in range(len(names))],[lookup[n]['engine_p50_ms'] for n in names],height=.35,label=cache+' P50',color=color)
            ax.scatter([lookup[n]['engine_p95_ms'] for n in names],[i+offset for i in range(len(names))],marker='|',color=color,label=cache+' P95')
        ax.set_yticks(range(len(names)),names,fontsize=8);ax.set(title=dataset+' engine latency',xlabel='Kaggle engine latency (ms), seed/setup excluded');ax.legend(fontsize=8)
    save(fig,'cache_latency_by_domain')
    fig,axes=plt.subplots(1,len(domains),figsize=(7*len(domains),5),squeeze=False)
    for ax,a in zip(axes[0],sorted(aggregates,key=lambda a:a['groups'][0]['dataset'])):
        for g in a['stopping_depth_and_budget']:
            if g['cache']=='cold' and g['arm'] in ('AUTO-50','AUTO-100','AUTO_STABILITY-50','AUTO_STABILITY-100'):
                counts=sorted((int(k),v/g['assigned']) for k,v in g['depth_counts'].items())
                ax.plot([x for x,y in counts],[y for x,y in counts],marker='o',label=g['arm'])
        ax.set(title=a['groups'][0]['dataset']+' cold-cache stopping depth',xlabel='Logical CE pairs',ylabel='Fraction of queries');ax.legend(fontsize=8)
    save(fig,'auto_stopping_depth')


LIMIT_EN=("FiQA provenance: current local query/qrel bytes are owner-frozen, not independently authenticated historical/upstream bytes; no prior query/qrel SHA lock or original download archive is available. Matching the 648-query BEIR count does not authenticate source bytes. Corpus/cache bytes match historical preparation records. "
    "All latency is Kaggle Tesla T4 FP32 engine/stage timing, excluding warm seeds, initialization, persistence, serialization and network. Stage timers can overlap. Modal production latency, HTTP latency, allocated GPU wall time and invoice charges are unavailable. Cold then warm is fixed order, not a randomized cache effect. Warm seeds are separately charged. "
    "Terminal rankings are evaluated for every assigned trial, including abstentions. The frozen assessor minimum_coverage=null does not establish answer correctness. Matched-prefix reconstructions add no inference and have no independent latency. No calibrated quality-preservation, noninferiority, equivalence or deployment-promotion criterion was frozen.")
LIMIT_VI=("Giới hạn nguồn gốc FiQA: byte truy vấn/qrels cục bộ hiện tại được chủ sở hữu đóng băng; không có khóa SHA lịch sử trước đó hoặc tệp tải gốc để xác thực độc lập với nguồn ban đầu. Đúng 648 truy vấn không xác thực byte dữ liệu. Corpus/cache khớp hồ sơ chuẩn bị lịch sử. "
    "Độ trễ chỉ thuộc Kaggle Tesla T4 FP32, không phải Modal production hoặc HTTP; không gồm warm seed, khởi tạo, lưu dữ liệu và mạng. Không cộng các bộ đếm thời gian lồng nhau. Không biết thời gian cấp phát GPU hoặc hóa đơn. Thứ tự cold rồi warm cố định nên không suy ra nhân quả; chi phí seed được tính riêng. "
    "Đánh giá thứ hạng cuối của mọi lượt, gồm abstention. minimum_coverage=null không đánh giá độ đúng câu trả lời. Tái dựng prefix có điều kiện không có độ trễ độc lập. Không có tiêu chí đóng băng để chứng nhận bảo toàn chất lượng, tương đương, không thua kém hoặc đủ điều kiện triển khai.")


def findings(data: list[dict],stats: dict) -> tuple[list[str],list[str]]:
    """Describe estimates and adjusted evidence without claiming universal transfer."""
    en=[];vi=[]
    for dataset in sorted({r['dataset'] for r in data}):
        cold={r['arm']:r for r in data if r['dataset']==dataset and r['cache']=='cold'}
        for cap in (50,100):
            a=cold[f'AUTO-{cap}'];b=cold[f'AUTO_STABILITY-{cap}']
            test=next(x for x in stats['exploratory_auto_contrasts'] if x['id']==f'{dataset}:AUTO-{cap}:AUTO_STABILITY-{cap}:ndcg10')
            en.append(f"{dataset}, cap {cap}: Pool-aware minus Stability-only nDCG={test['difference']:+.6f}, pointwise CI95={test['ci95']}, frozen-family Holm p={test['p_holm_exploratory']:.6f}; extra logical pairs={a['logical_pairs']-b['logical_pairs']:+.3f}/query. {'Detectable exploratory difference after correction' if test['p_holm_exploratory']<.05 else 'No statistically detectable difference after correction'}; no superiority or preservation certification.")
            vi.append(f"{dataset}, cap {cap}: Pool-aware trừ Stability-only có ΔnDCG={test['difference']:+.6f}, CI95 từng so sánh={test['ci95']}, p Holm theo họ đóng băng={test['p_holm_exploratory']:.6f}; tăng {a['logical_pairs']-b['logical_pairs']:+.3f} cặp logic/truy vấn. {'Có' if test['p_holm_exploratory']<.05 else 'Chưa có'} bằng chứng khác biệt sau hiệu chỉnh; không chứng nhận vượt trội hoặc bảo toàn chất lượng.")
        for name in ('S0-10','S0-20','S0-30','S0-50','S0-100','S1-100','S3-50','S3-100','AUTO_STABILITY-50','AUTO_STABILITY-100','AUTO-50','AUTO-100'):
            r=cold[name]
            line=f"{dataset} {name}: nDCG/Recall/MRR={r['ndcg10']:.6f}/{r['recall10']:.6f}/{r['mrr10']:.6f}; mean logical CE={r['logical_pairs']:.3f}; pair reduction={r['pair_reduction']:.2%}; engine P50/P95={r['engine_p50_ms']:.2f}/{r['engine_p95_ms']:.2f} ms."
            en.append(line);vi.append(line)
    return en,vi


def sanitize(folder: Path,candidate: dict,provenance: dict) -> None:
    """Bind aggregate candidates to mandatory provenance without admitting them."""
    def walk(value):
        if isinstance(value,dict):
            for k,v in value.items():
                assert k not in {'query_id','query_ids','query','qrels','ranking','engine_trace','pool_order','ce_scores','request_id'}
                yield from walk(v)
        elif isinstance(value,list):
            for v in value:yield from walk(v)
        else:yield value
    assert all(not isinstance(v,float) or __import__('math').isfinite(v) for v in walk(candidate))
    for item in candidate['items']:
        assert item['provenance']['approval_status']=='pending_owner_review'
        assert item['dataset'] in ('scifact','fiqa') and item['split']=='TEST'
        assert item['sample_count']==(648 if item['dataset']=='fiqa' else 300)
        assert 'not Modal' in item['execution_regime']
    folder.mkdir()
    write(folder/'provenance.json',provenance)
    candidate['provenance_manifest_sha256']=sha(folder/'provenance.json')
    write(folder/'studio_aggregate_candidate.json',candidate)
    write(folder/'sanitization_verification.json',dict(status='VERIFIED',aggregate_points=len(candidate['items']),
        no_query_text=True,no_query_or_document_ids=True,no_qrels=True,no_raw_traces=True,finite_numbers=True,
        publication_performed=False,approval_status='pending_owner_review',candidate_sha256=sha(folder/'studio_aggregate_candidate.json')))


def main() -> None:
    """Complete both stages; preserve original SciFact deliverables byte-for-byte."""
    original=check_manifest(SCI)
    fiqa,p,accounting=export_fiqa()
    sci=read(SCI/'local_evaluation.private.json')
    sci_manifest=read(ROOT/'results/improvement_3/ag5/ag5_5_kaggle/package_v2/input_manifest.json')
    fiqa_manifest=read(BASE/'final_upload_v1/input_manifest.json')
    assert sci['status']=='COMPLETE' and sci['completed_trials']==9000
    assert sci_manifest['protocol_sha256']==fiqa['protocol_sha256']
    assert sci_manifest['models']==fiqa['models']
    a=fiqa['aggregate'];combined=points(sci['aggregate'])+p
    CROSS.mkdir(exist_ok=False)
    joint=join_statistics(sci['aggregate'],a)
    write(CROSS/'joint_frozen_statistics.json',joint)
    table(CROSS,'joint_statistical_contrasts.csv',[dict(family=f,**{**x,'ci95':json.dumps(x['ci95'])})
        for f in ('primary_cold_contrasts','exploratory_auto_contrasts','documented_eight_slot_auto_family') for x in joint[f]])
    table(CROSS,'aggregate_operating_points.csv',combined);frontiers(CROSS,combined)
    table(CROSS,'stopping_depth.csv',[dict(dataset=g['dataset'],cache=g['cache'],arm=g['arm'],depth=k,count=v,n=g['assigned'])
        for ag in (sci['aggregate'],a) for g in ag['stopping_depth_and_budget'] for k,v in g['depth_counts'].items()])
    changes=[]
    for arm in sorted({r['arm'] for r in p}):
        for cache in ('cold','warm'):
            s=next(r for r in combined if r['dataset']=='scifact' and r['arm']==arm and r['cache']==cache)
            f=next(r for r in p if r['arm']==arm and r['cache']==cache)
            changes.append(dict(arm=arm,cache=cache,role='descriptive independent domain means; no cross-domain paired test',
                ndcg_fiqa_minus_scifact=f['ndcg10']-s['ndcg10'],logical_pairs_fiqa_minus_scifact=f['logical_pairs']-s['logical_pairs'],
                engine_p50_fiqa_minus_scifact_ms=f['engine_p50_ms']-s['engine_p50_ms']))
    table(CROSS,'descriptive_domain_differences.csv',changes)
    provenance=read(BASE/'cohort_v1/cohort_manifest.json')
    write(OUT/'fiqa_provenance_limitation.json',{k:provenance[k] for k in ('provenance_status','provenance_limitations','source_sha256')})
    binding=dict(protocol_sha256=fiqa['protocol_sha256'],models=fiqa['models'],
        scifact_evaluation_sha256=sha(SCI/'local_evaluation.private.json'),fiqa_evaluation_sha256=sha(OUT/'frozen_evaluation/local_evaluation.private.json'),
        fiqa_provenance_status=provenance['provenance_status'],fiqa_provenance_limitations=provenance['provenance_limitations'],
        hardware_scope='Kaggle Tesla T4 FP32, CPU 2 physical cores; not Modal production latency',
        policy_changes=False,scifact_rerun=False,query_pairing_across_domains=False,publication_performed=False,
        approval_status='pending_owner_review')
    candidate=read(OUT/'frozen_evaluation/studio_aggregate_candidate.json')
    sanitize(OUT/'studio_sanitized',candidate,dict(binding,scope='FiQA only; local frozen source provenance limited'))
    scandidate=read(SCI/'studio_sanitized/studio_aggregate_candidate.json')
    merged=dict(status='VERIFIED_AGGREGATES_PENDING_OWNER_CATALOG_REVIEW',items=scandidate['items']+candidate['items'],
        statistics=joint,no_query_text=True,no_qrels=True,no_query_or_document_ids=True,
        latency_regime='Kaggle Tesla T4 FP32; never Modal production latency')
    assert len(merged['items'])==60 and len({i['id'] for i in merged['items']})==60
    sanitize(CROSS/'studio_sanitized',merged,dict(binding,joint_statistics_sha256=sha(CROSS/'joint_frozen_statistics.json')))
    make_figures(OUT,p,[a]);make_figures(CROSS,combined,[sci['aggregate'],a])
    en,vi=findings(p,a)
    for lang,lines,limit in [('en',en,LIMIT_EN),('vi',vi,LIMIT_VI)]:
        intro=("# AG5.5B FiQA evaluation\n\nCOMPLETE: 648 eligible TEST queries, 19,440 unique measured trials, 9,720 warm seeds; 15 arms, two cache regimes, one repetition.\n\n" if lang=='en' else
            "# AG5.5B — Đánh giá FiQA\n\nHOÀN TẤT: 648 truy vấn TEST hợp lệ, 19.440 lượt đo duy nhất, 9.720 warm seed; 15 cấu hình, hai chế độ cache, một lần đo.\n\n")
        methods=("Frozen six-slot primary/twelve-slot exploratory AUTO Holm families retained, including unavailable SciFact slots in this standalone result. AG5.5C updates joint multiplicity using the saved SciFact tests. Supplemental documented eight-slot mapping is reported separately. Query-paired bootstrap and two-sided sign randomization: 10,000 draws, seed 5401, +1 p correction; pointwise percentile 95% CIs. Sign randomization assumes within-query exchangeability/symmetric differences. All AUTO–prefix grid comparisons are secondary descriptive, not cap-selected confirmatory claims.\n\n" if lang=='en' else
            "Giữ nguyên họ Holm sáu vị trí chính và mười hai vị trí AUTO thăm dò; phần SciFact chưa có trong kết quả FiQA riêng. AG5.5C dùng kiểm định SciFact đã lưu để hiệu chỉnh chung. Trình bày riêng họ tám vị trí trong tài liệu. Bootstrap ghép cặp và kiểm định hoán dấu hai phía: 10.000 lần, seed 5401, hiệu chỉnh p +1; CI95 phần trăm từng so sánh. Giả định tính hoán đổi trong truy vấn hoặc chênh lệch đối xứng. So sánh toàn bộ lưới AUTO–prefix là thứ cấp mô tả.\n\n")
        text=intro+methods+'\n\n'.join(lines)+'\n\n'+limit+'\n\n```json\n'+json.dumps(accounting,indent=2)+'\n```\n\n'
        text+=("Tables include all 30 operating points, all quality metrics, logical/actual work, seed usage, cache, stage n/missing/P50/P95, stops, budget categories, paired intervals and prefix comparisons. Three PNG/SVG figures and sanitized Studio candidates are provided; pending owner catalog review, not published.\n" if lang=='en' else
            "Đủ bảng 30 cấu hình/cache, ba chỉ số chất lượng, công việc logic/thực tế, seed, cache, độ trễ từng giai đoạn n/thiếu/P50/P95, dừng, ngân sách, CI ghép cặp và so sánh prefix. Có ba biểu đồ PNG/SVG và dữ liệu Studio đã làm sạch, chờ duyệt danh mục, chưa công bố.\n")
        (OUT/f'evaluation_report_{lang}.md').write_text(text,encoding='utf-8')
    en,vi=findings(combined,joint)
    # Concise cross-domain reports retain ablations and a short policy baseline set.
    en=[x for x in en if 'Pool-aware minus' in x or any(f' {n}:' in x for n in ('S0-10','S0-50','S1-100','AUTO-50','AUTO-100'))]
    vi=[x for x in vi if 'ΔnDCG' in x or any(f' {n}:' in x for n in ('S0-10','S0-50','S1-100','AUTO-50','AUTO-100'))]
    implication_en=("The same SciFact TRAIN overlap threshold and unchanged policies ran on FiQA without TEST fitting. This establishes execution transfer, not a generalization advantage. Judge utility against each domain's fixed-prefix frontier and stability-only ablation. Cross-domain mean differences are descriptive: no queries are paired between SciFact and FiQA, no pooled significance test is used, and no cross-domain latency causality is inferred. PoolAdapt's goal of preserving retrieval quality while reducing CE cost remains unproven for a candidate-pool-aware advantage unless both the paired quality evidence and cost/frontier comparison support it. This benchmark studies overlap-conditioned stopping over RRF prefixes, not a trained arbitrary candidate-subset selector. Negative and inconclusive estimates are retained; no thresholds, models or policies were changed.\n\nAG5.6 readiness: benchmark analysis is complete and S0/S1/S3 evidence-only authored-scenario design can proceed. Scenario tasks/rubrics and supported capability checks remain prerequisites; no scenario execution or answer generation was authorized here. S2/S4 remain unavailable. Benchmark completion does not establish semantic evidence sufficiency or approve production AUTO promotion. AG5.8 has 60 verified aggregate candidates with domain/cache identity and bound FiQA limitation, pending owner catalog approval and schema mapping; no publication occurred.")
    implication_vi=("Ngưỡng overlap phát triển từ SciFact TRAIN và các chính sách không đổi đã chạy trên FiQA, không tối ưu bằng TEST. Điều này cho thấy khả năng thực thi sang miền mới, không chứng minh lợi thế tổng quát hóa. Cần đối chiếu đường Pareto Fixed Prefix của từng miền và ablation Stability-only. Chênh lệch trung bình giữa miền chỉ mang tính mô tả: không ghép cặp truy vấn SciFact–FiQA, không kiểm định gộp và không suy ra nhân quả độ trễ. Mục tiêu PoolAdapt bảo toàn chất lượng và giảm CE chưa được chứng minh là có lợi nhờ đặc trưng pool nếu thiếu cả bằng chứng chất lượng ghép cặp và lợi ích chi phí/Pareto. Benchmark kiểm tra dừng prefix theo overlap, không phải bộ chọn tập ứng viên tùy ý được huấn luyện. Giữ kết quả âm và chưa rõ; không thay ngưỡng, mô hình hoặc chính sách.\n\nSẵn sàng AG5.6: hoàn tất phân tích benchmark; có thể thiết kế kịch bản tự soạn chỉ đánh giá bằng chứng cho S0/S1/S3. Vẫn cần tác vụ/rubric và xác nhận năng lực hỗ trợ; chưa cho phép chạy kịch bản hoặc sinh câu trả lời trong lượt này. S2/S4 vẫn chưa khả dụng. Hoàn tất benchmark không chứng minh đủ bằng chứng ngữ nghĩa hoặc cho phép triển khai AUTO. AG5.8 có 60 cấu hình tổng hợp đã kiểm tra, tách miền/cache và gắn giới hạn nguồn gốc FiQA; chờ chủ sở hữu duyệt danh mục và ánh xạ schema, chưa công bố.")
    for lang,lines,limit,imp in [('en',en,LIMIT_EN,implication_en),('vi',vi,LIMIT_VI,implication_vi)]:
        (CROSS/f'cross_domain_report_{lang}.md').write_text('# AG5.5C — '+('Cross-domain analysis' if lang=='en' else 'Phân tích liên miền')+'\n\n'+'\n\n'.join(lines)+'\n\n'+imp+'\n\n'+limit+'\n',encoding='utf-8')
    assert check_manifest(SCI)==original
    write(CROSS/'completion_and_readiness.json',dict(status='COMPLETE',scifact_queries=300,fiqa_queries=648,total_measured_trials=28440,total_warm_seeds=14220,
        sci_artifacts_unchanged=True,scifact_evaluation_rerun=False,models_or_policies_tuned=False,
        studio_aggregate_points=60,ag56_readiness='READY_FOR_AUTHORED_SCENARIO_DESIGN; tasks/rubrics and supported capability checks still required',
        ag58_readiness='VERIFIED_CANDIDATES_PENDING_OWNER_CATALOG_APPROVAL_AND_SCHEMA_MAPPING',publication_performed=False,
        fiqa_provenance_limitations=provenance['provenance_limitations']))
    write(OUT/'completion_verification.json',dict(status='VERIFIED_COMPLETE',queries=648,trials=19440,warm_seeds=9720,figures=3,studio_points=30,unknown_dispatches=0))
    seal(OUT);seal(CROSS)
    print(json.dumps(dict(status='AG5.5B_AG5.5C_COMPLETE',accounting=accounting,
        ablation=[x for x in joint['exploratory_auto_contrasts'] if ':AUTO_STABILITY-' in x['id']]),indent=2),flush=True)


if __name__=='__main__':main()
