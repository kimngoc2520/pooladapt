"""Isolated qrel evaluator, complete denominators and paired-query uncertainty."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
from src.evaluation.retrieval_metrics import ndcg_at_k, recall_at_k, mrr_at_k
from .protocol import proposal
from .schema import Trial


def quality(ranking: list[str], qrels: dict[str, float]) -> dict[str, float]:
    """Positive linear graded gain; missing/corrupt qrels are integrity errors."""
    if not qrels or any(not math.isfinite(v) or v < 0 for v in qrels.values()) or not any(v>0 for v in qrels.values()):
        raise ValueError('QREL_INTEGRITY_ERROR')
    positive=[key for key,value in qrels.items() if value>0]
    return {'ndcg10':ndcg_at_k(ranking,qrels,10),'recall10':recall_at_k(ranking,positive,10),
            'mrr10':mrr_at_k(ranking,positive,10)}


def distribution(values: list[float | None]) -> dict[str, Any]:
    """Linear quantiles, available observations and explicit missing counts."""
    good=[v for v in values if v is not None]
    if any(not math.isfinite(v) for v in good):raise ValueError('NONFINITE_METRIC')
    return {'n':len(good),'missing':len(values)-len(good),'mean':float(np.mean(good)) if good else None,
        'p50':float(np.quantile(good,.5)) if good else None,'p95':float(np.quantile(good,.95)) if good else None}


def paired(differences: list[float], *, draws: int = 10000, seed: int = 5401) -> dict[str, Any]:
    """Query-level paired bootstrap CI and two-sided sign randomization test.

    Each element is one query's paired difference (average any predeclared
    repetitions first). Bounded chunks avoid a draws-by-cohort RAM allocation.
    The pointwise CI is not a simultaneous confidence interval.
    """
    if not differences:return {'n':0,'difference':None,'ci95':None,'p':None}
    x=np.asarray(differences,dtype=float)
    if not np.isfinite(x).all():raise ValueError('NONFINITE_DIFFERENCE')
    rng=np.random.default_rng(seed);means=[];extreme=0;observed=abs(float(x.mean()))
    for start in range(0,draws,128):
        count=min(128,draws-start)
        means.extend(x[rng.integers(0,len(x),size=(count,len(x)))].mean(axis=1).tolist())
        signs=rng.choice([-1,1],size=(count,len(x)))
        extreme+=int(np.sum(np.abs((signs*x).mean(axis=1))>=observed-1e-15))
    return {'n':len(x),'difference':float(x.mean()),'ci95':np.quantile(means,[.025,.975]).tolist(),
            'p':(extreme+1)/(draws+1)}


def holm(pvalues: list[float | None]) -> list[float | None]:
    """Holm family adjustment; unavailable contrasts retain family size."""
    result: list[float | None]=[None]*len(pvalues);previous=0.
    ordered=sorted(((p,i) for i,p in enumerate(pvalues) if p is not None))
    for rank,(p,index) in enumerate(ordered):
        previous=max(previous,min(1.,p*(len(pvalues)-rank)));result[index]=previous
    return result


def aggregate(rows: list[Trial], qrels: dict[str, dict[str, float]] | None,
              *, quality_records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Keep datasets/splits/cache/arm separate; never silently drop failures."""
    groups: dict[tuple, list[Trial]]=defaultdict(list);scores={};seen=set()
    saved={tuple(r[k] for k in ('dataset','split','cache','arm','query_id')):r['metrics'] for r in quality_records or []}
    for row in rows:
        key=(row.dataset,row.split,row.cache,row.arm,row.query_id)
        if key in seen:raise ValueError('DUPLICATE_TRIAL')
        seen.add(key)
        if quality_records is not None:
            if key not in saved:raise ValueError('MISSING_QUERY_METRICS')
            if set(saved[key])!={'ndcg10','recall10','mrr10'} or any(not math.isfinite(v) or not 0<=v<=1 for v in saved[key].values()):
                raise ValueError('INVALID_QUERY_METRICS')
            scores[key]=saved[key]
        else:
            if qrels is None or row.query_id not in qrels:raise ValueError('MISSING_QRELS')
            scores[key]=quality(row.ranking,qrels[row.query_id])
        groups[key[:4]].append(row)
    result=[]
    for key,items in sorted(groups.items()):
        usage=[r for r in items if r.usage is not None]
        result.append({'dataset':key[0],'split':key[1],'cache':key[2],'arm':key[3],'assigned':len(items),
            'quality':{metric:distribution([scores[(*key,r.query_id)][metric] for r in items]) for metric in ('ndcg10','recall10','mrr10')},
            'usage':{name:distribution([r.usage.get(name) if r.usage else None for r in items]) for name in
                ('logical_spent','unique_pairs','ce_attempts_dispatched','successful_pairs','uncertain_pairs','cache_hits','selection_rounds')},
            'totals':{name:sum(r.usage.get(name,0) for r in usage) if usage else None for name in
                ('logical_spent','unique_pairs','ce_attempts_dispatched','successful_pairs','uncertain_pairs','cache_hits')},
            'cache_hit_ratio_of_totals':sum(r.usage['cache_hits'] for r in usage)/sum(r.usage['logical_spent'] for r in usage)
                if sum(r.usage['logical_spent'] for r in usage)>0 else None,
            'logical_reranking_ratio':distribution([r.usage['logical_spent']/100 if r.usage else None for r in items]),
            'engine_elapsed_ms':distribution([r.engine_elapsed_ms for r in items]),
            'latency_ms':{stage:distribution([r.latency_ms.get(stage) for r in items]) for stage in ('retrieval','reranker','selector','policy','evidence')},
            'rates':{'error':sum(r.status in ('failed','timed_out','uncertain') for r in items)/len(items),
                'timeout':sum(r.status=='timed_out' for r in items)/len(items),
                'abstention':sum(r.status=='abstained' for r in items)/len(items),
                'unavailable':sum(r.status=='unavailable' for r in items)/len(items),
                'trace_incomplete':sum(not r.trace_complete for r in items)/len(items)},
            'budget_violations':{'n':len(usage),'missing':len(items)-len(usage),
                'count':sum(r.usage['logical_spent']>r.cap or r.usage['ce_attempts_dispatched']>r.cap
                            or r.usage['retrieval_iterations']>1 or r.usage['selection_rounds']>10
                            or r.usage['policy_actions']>24 for r in usage)},
            'seed_usage_reported_separately':True})
    contrasts=[];c=proposal()
    for dataset in ('scifact','fiqa'):
        for cap in c['equal_caps']:
            left={r.query_id:r for r in rows if r.dataset==dataset and r.cache=='cold' and r.arm==f'S3-{cap}'}
            right={r.query_id:r for r in rows if r.dataset==dataset and r.cache=='cold' and r.arm==f'S0-{cap}'}
            if set(left)!=set(right):
                contrasts.append({'id':f'{dataset}:S3-S0:{cap}:ndcg10',
                    'n':0,'difference':None,'ci95':None,'p':None,
                    'incomplete_paired_cohort':True,'left_n':len(left),'right_n':len(right)})
                continue
            if len({r.split for r in [*left.values(),*right.values()]})>1:raise ValueError('MIXED_SPLITS')
            delta=[scores[(dataset,r.split,'cold',r.arm,q)]['ndcg10']-scores[(dataset,right[q].split,'cold',right[q].arm,q)]['ndcg10'] for q,r in sorted(left.items())]
            contrasts.append({'id':f'{dataset}:S3-S0:{cap}:ndcg10',**paired(delta,draws=c['bootstrap_draws'],seed=c['seed'])})
    for contrast,adjusted in zip(contrasts,holm([x['p'] for x in contrasts])):contrast['p_holm']=adjusted
    matched=[]
    for dataset,split,cache,arm in sorted(groups):
        if not arm.startswith('S0-replay-'):continue
        cap=int(arm.rsplit('-',1)[1]);replays=groups[(dataset,split,cache,arm)]
        original={r.query_id:r for r in groups.get((dataset,split,cache,f'S3-{cap}'),[])}
        pairs=[(original[r.query_id],r) for r in replays if r.matched and r.query_id in original]
        matched.append({'dataset':dataset,'split':split,'cache':cache,'cap':cap,
            'assigned':len(replays),'matched_n':len(pairs),'unmatched_n':len(replays)-len(pairs),
            'conditional_ablation':True,
            'ndcg10_difference':paired([scores[(dataset,split,cache,a.arm,a.query_id)]['ndcg10']-
                scores[(dataset,split,cache,b.arm,b.query_id)]['ndcg10'] for a,b in pairs],draws=c['bootstrap_draws'],seed=c['seed'])})
    return {'schema_version':'ag5.4-aggregate-v1','groups':result,'primary_cold_contrasts':contrasts,
            'matched_logical_replays':matched,
            'query_metrics':[dict(zip(('dataset','split','cache','arm','query_id'),key),metrics=value) for key,value in scores.items()],
            'warning':'Synthetic rows are functional fixtures, never benchmark findings.'}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger',type=Path,required=True)
    parser.add_argument('--qrels',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--synthetic',action='store_true')
    args=parser.parse_args()
    # Real evaluation is invoked only by the authorized cloud batch launcher;
    # this convenience CLI never opens arbitrary benchmark qrels.
    if not args.synthetic:raise ValueError('OWNER_RELEASE_REQUIRED_USE_CLOUD_LAUNCHER')
    rows=[Trial.model_validate(r['trial']) for r in map(json.loads,args.ledger.read_text().splitlines()) if r['state']=='completed']
    if any(r.split!='synthetic' for r in rows):raise ValueError('SYNTHETIC_ONLY')
    result=aggregate(rows,json.loads(args.qrels.read_text()))
    with args.output.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False)


if __name__=='__main__':main()
