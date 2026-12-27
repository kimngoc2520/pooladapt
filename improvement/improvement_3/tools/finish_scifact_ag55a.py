"""Verify and enrich completed local research artifacts; no benchmark execution."""
from __future__ import annotations
import csv
import json
from .evaluate_scifact_ag55a import ROOT, BASE, OUT
from ..kaggle.portable import read, sha, raw, write
from ..evaluation.aggregate import paired
from .report_scifact_ag55a import table


def main() -> None:
    """Complete accounting details and confirm all deliverables are consistent."""
    result=read(OUT/'local_evaluation.private.json')
    assert result['status']=='COMPLETE'
    if not (OUT/'evaluation_report_en.md').exists():
        from .report_scifact_ag55a import reports
        with (OUT/'aggregate_operating_points.csv').open(encoding='utf-8-sig',newline='') as f:
            summaries=[{k:(v if k in ('cache','arm') else float(v)) for k,v in r.items()} for r in csv.DictReader(f)]
        reports(summaries,result['aggregate'],read(OUT/'coverage_and_accounting.json'),
            read(OUT/'documented_auto_family.json')['contrasts'],[])
    with (OUT/'query_level_results.private.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==9000
    bykey={(r['query_id'],r['cache'],r['arm']):r for r in rows}
    ids=sorted({r['query_id'] for r in rows})
    assert len(bykey)==9000 and len(ids)==300
    budgets=[]
    for field,limit in [('logical_spent',None),('ce_attempts_dispatched',None),('retrieval_iterations',1),('selection_rounds',10),('policy_actions',24),('llm_calls',0)]:
        known=[r for r in rows if r.get(field)]
        budgets.append(dict(category=field,n=len(known),missing=len(rows)-len(known),
            violations=sum(float(r[field])>(float(r['cap']) if limit is None else limit) for r in known)))
    table('budget_violation_categories.csv',budgets)
    cache=[]
    for arm in sorted({r['arm'] for r in rows}):
        cache.append(dict(arm=arm,queries=300,
            quality_differences=sum(any(float(bykey[q,'cold',arm][m])!=float(bykey[q,'warm',arm][m]) for m in ('ndcg10','recall10','mrr10')) for q in ids),
            depth_differences=sum(bykey[q,'cold',arm]['logical_spent']!=bykey[q,'warm',arm]['logical_spent'] for q in ids),
            cold_actual_pairs=sum(float(bykey[q,'cold',arm]['ce_attempts_dispatched']) for q in ids),
            warm_measured_actual_pairs=sum(float(bykey[q,'warm',arm]['ce_attempts_dispatched']) for q in ids),
            warm_seed_actual_pairs=sum(float(bykey[q,'warm',arm]['seed_actual_pairs']) for q in ids)))
    table('cold_warm_comparison.csv',cache)
    with (OUT/'aggregate_operating_points.csv').open(encoding='utf-8-sig',newline='') as f:
        points=list(csv.DictReader(f))
    frontiers=[]
    for condition in ('cold','warm'):
        for population in ('all_arms','fixed_prefix_only'):
            peers=[p for p in points if p['cache']==condition and (population=='all_arms' or p['arm'].startswith('S0-'))]
            for axis in ('logical_pairs','actual_pairs'):
                for p in peers:
                    dominators=[o['arm'] for o in peers if float(o['ndcg10'])>=float(p['ndcg10']) and float(o[axis])<=float(p[axis]) and (float(o['ndcg10'])>float(p['ndcg10']) or float(o[axis])<float(p[axis]))]
                    frontiers.append(dict(cache=condition,population=population,cost_axis=axis,arm=p['arm'],ndcg10=p['ndcg10'],cost=p[axis],is_frontier=not dominators,dominated_by=';'.join(dominators)))
    table('pareto_frontier_cost_axes.csv',frontiers)
    cost=[]
    for cap in (50,100):
        for ref in (f'AUTO_STABILITY-{cap}','S0-20',f'S3-{cap}'):
            for metric in ('logical_spent','ce_attempts_dispatched','engine_elapsed_ms'):
                x=paired([float(bykey[q,'cold',f'AUTO-{cap}'][metric])-float(bykey[q,'cold',ref][metric]) for q in ids])
                cost.append(dict(arm=f'AUTO-{cap}',reference=ref,metric=metric,role='secondary descriptive, pointwise CI',**{**x,'ci95':json.dumps(x['ci95'])}))
    table('paired_cost_latency_secondary.csv',cost)
    m=read(BASE/'package_v2/input_manifest.json')
    checks=[]
    for name,v in m['files'].items():
        if '/evaluation/' in name or '/configs/' in name:
            p=ROOT/name.removeprefix('repo/')
            checks.append(dict(member=name,exists=p.exists(),matches=p.exists() and sha(p)==v['sha256']))
    assert len(checks)==17 and all(x['matches'] for x in checks)
    (OUT/'analysis_source_checks.json').write_bytes(raw(checks))
    contrasts=read(OUT/'documented_auto_family.json')['contrasts']
    en=[];vi=[]
    for cap in (50,100):
        r=next(x for x in contrasts if x['id']==f'scifact:AUTO-{cap}:AUTO_STABILITY-{cap}:ndcg10')
        c=next(x for x in cost if x['arm']==f'AUTO-{cap}' and x['reference']==f'AUTO_STABILITY-{cap}' and x['metric']=='logical_spent')
        significant=r['p_holm_documented_eight_slot_family']<.05
        assessment=('a statistically detectable positive exploratory quality difference' if significant and r['difference']>0 else
                    'a statistically detectable negative exploratory quality difference' if significant else 'no statistically detectable quality difference')
        en.append(f"At cap {cap}, adding the pool feature shows {assessment} against Stability-only: nDCG delta {r['difference']:+.6f}, pointwise CI {r['ci95']}, Holm p {r['p_holm_documented_eight_slot_family']:.6f}. Mean extra logical work is {c['difference']:+.3f} pairs, CI {c['ci95']}. This is not a superiority or quality-preservation certification.")
        vi.append(f"Ở cap {cap}, chênh lệch nDCG khi thêm đặc trưng pool là {r['difference']:+.6f}, CI 95% {r['ci95']}, p Holm {r['p_holm_documented_eight_slot_family']:.6f}; {'có' if significant else 'chưa có'} bằng chứng khác biệt thống kê ở mức 0,05 trong phân tích thăm dò. Chi phí logic tăng trung bình {c['difference']:+.3f} cặp, CI {c['ci95']}. Kết quả không chứng nhận vượt trội hoặc bảo toàn chất lượng.")
    for filename,heading,paragraphs in [('evaluation_report_en.md','Evidence-based pool-feature conclusion',en),('evaluation_report_vi.md','Kết luận về đặc trưng pool dựa trên bằng chứng',vi)]:
        with (OUT/filename).open('a',encoding='utf-8') as f:f.write('\n## '+heading+'\n\n'+'\n\n'.join(paragraphs)+'\n')
    summary=dict(status='VERIFIED_COMPLETE',queries=300,trials=9000,warm_seeds=4500,
        frozen_analysis_sources_verified=17,all_budget_categories_complete=all(r['missing']==0 for r in budgets),
        budget_violations=sum(r['violations'] for r in budgets),cold_warm_quality_differences=sum(r['quality_differences'] for r in cache),
        cold_warm_depth_differences=sum(r['depth_differences'] for r in cache),
        research_figures=len(list((OUT/'figures').glob('*.png'))),publication_performed=False,
        conclusions=en)
    write(OUT/'completion_verification.json',summary)
    files={p.relative_to(OUT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in OUT.rglob('*') if p.is_file() and p.name!='deliverables_manifest.json'}
    (OUT/'deliverables_manifest.json').write_bytes(raw(dict(status='COMPLETE',files=files)))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
