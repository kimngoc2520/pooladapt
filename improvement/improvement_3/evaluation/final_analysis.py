"""Independent static/incremental analysis and explicitly exploratory AUTO."""
from __future__ import annotations
from typing import Any
from collections import Counter
from .aggregate import aggregate, paired, holm, distribution
from .final_protocol import FinalTrial
from ..adapters.reranker import tiered_ranking


def aggregate_final(rows: list[FinalTrial], qrels: dict | None, *,
                    quality_records: list[dict] | None = None) -> dict[str, Any]:
    """Keep failures in denominators; no AUTO scientific promotion decision."""
    result=aggregate(rows,qrels,quality_records=quality_records)
    metrics={(r['dataset'],r['split'],r['cache'],r['arm'],r['query_id']):r['metrics']
             for r in result['query_metrics']}
    contrasts=[]
    for dataset in ('scifact','fiqa'):
        for cap in (50,100):
            for reference in (f'AUTO_STABILITY-{cap}',f'S3-{cap}','S0-20'):
                left={r.query_id:r for r in rows if r.dataset==dataset and r.cache=='cold' and r.arm==f'AUTO-{cap}'}
                right={r.query_id:r for r in rows if r.dataset==dataset and r.cache=='cold' and r.arm==reference}
                if len({r.split for r in [*left.values(),*right.values()]})>1:
                    raise ValueError('MIXED_SPLITS')
                complete=set(left)==set(right)
                delta=[metrics[(dataset,r.split,'cold',r.arm,q)]['ndcg10']-
                       metrics[(dataset,right[q].split,'cold',right[q].arm,q)]['ndcg10']
                       for q,r in sorted(left.items())] if complete else []
                contrasts.append(dict(id=f'{dataset}:AUTO-{cap}:{reference}:ndcg10',
                    exploratory=True,incomplete_paired_cohort=not complete,**paired(delta)))
    for row,p in zip(contrasts,holm([r['p'] for r in contrasts])):row['p_holm_exploratory']=p
    operational=[];frontier=[]
    for group in result['groups']:
        items=[r for r in rows if (r.dataset,r.split,r.cache,r.arm)==
               (group['dataset'],group['split'],group['cache'],group['arm'])]
        identity={k:group[k] for k in ('dataset','split','cache','arm')}
        operational.append(dict(**identity,assigned=len(items),
            depth_counts=dict(Counter(str(r.usage['logical_spent']) if r.usage else 'unknown' for r in items)),
            stop_reason_counts=dict(Counter(r.reason for r in items)),
            stable_stop_rate=sum(r.reason=='AUTO_STABLE_RANKING' for r in items)/len(items),
            strict_before_cap_stable_stop_rate=sum(r.reason=='AUTO_STABLE_RANKING' and r.usage is not None
                and r.usage['logical_spent']<r.cap for r in items)/len(items),
            logical_budget_utilization=distribution([r.usage['logical_spent']/r.cap if r.usage else None for r in items]),
            attempted_budget_utilization=distribution([r.usage['ce_attempts_dispatched']/r.cap if r.usage else None for r in items]),
            policy_actions=distribution([r.usage.get('policy_actions') if r.usage else None for r in items]),
            pool_jaccard=distribution([r.auto_decisions[-1].get('top20_jaccard') if r.auto_decisions else None for r in items])))
        ids={r.query_id for r in items}
        peers=[]
        for other in result['groups']:
            if any(other[k]!=group[k] for k in ('dataset','split','cache')):continue
            cohort={r.query_id for r in rows if (r.dataset,r.split,r.cache,r.arm)==
                    (other['dataset'],other['split'],other['cache'],other['arm'])}
            if cohort==ids:peers.append(other)
        q=group['quality']['ndcg10']['mean'];cost=group['usage']['logical_spent']['mean']
        dominated=[]
        if cost is not None:
            for other in peers:
                oq=other['quality']['ndcg10']['mean'];oc=other['usage']['logical_spent']['mean']
                if oc is not None and oq>=q and oc<=cost and (oq>q or oc<cost):dominated.append(other['arm'])
        frontier.append(dict(**identity,query_count=len(ids),ndcg10=q,logical_pairs=cost,
            dominated_by=dominated,is_frontier=not dominated if cost is not None else None,
            interpretation='descriptive matched-cohort means; no significance or policy promotion claim'))
    matched=[]
    for row in rows:
        if not row.arm.startswith(('S3-','AUTO-','AUTO_STABILITY-')):continue
        depth=int(row.usage['logical_spent']) if row.usage else None
        available=(row.trace_complete and row.status not in ('failed','timed_out','uncertain')
            and depth is not None and len(row.pool_order)==len(set(row.pool_order))==100
            and set(row.pool_order[:depth])==set(row.ce_scores) and len(row.ce_scores)==depth)
        identical=None
        if available:
            pool=[dict(id=doc,rank=i+1) for i,doc in enumerate(row.pool_order)]
            ranking=[r['id'] for r in tiered_ranking(pool,row.ce_scores)]
            identical=ranking[:10]==row.ranking[:10]
            if not identical:raise ValueError('CONDITIONAL_PREFIX_RECONSTRUCTION_MISMATCH')
        matched.append(dict(dataset=row.dataset,split=row.split,query_id=row.query_id,
            arm=row.arm,cache=row.cache,logical_pairs=depth,available=available,
            same_top10=identical,conditional_not_independently_deployable=True,
            new_model_calls=0,live_latency_ms=None))
    result.update(schema_version='ag5.5-aggregate-v1',exploratory_auto_contrasts=contrasts,
        auto_scientific_acceptance='NOT_ACCEPTED_NO_PROMOTION_RULE',
        technical_feasibility=dict(generation_calls=sum(r.generation_calls for r in rows),
            incomplete_traces=sum(not r.trace_complete for r in rows),
            budget_violations=sum(g['budget_violations']['count'] for g in result['groups'])),
        analysis_tracks=['technical_enforcement','static_vs_incremental',
                         'exploratory_auto_quality_cost','pool_feature_ablation'],
        matched_realized_prefix_checks=matched,
        quality_cost_frontier=frontier,stopping_depth_and_budget=operational,
        candidate_pool_ablation=[r for r in contrasts if ':AUTO_STABILITY-' in r['id']],
        actual_billed_usd=None)
    return result
