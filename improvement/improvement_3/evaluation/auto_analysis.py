"""Pre-requested matched-work analysis; reuses replay outputs, no policy tuning."""
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict
from .auto_replay import development_inputs
from .auto_threshold import ROOT
from .aggregate import quality,paired
from ..adapters.reranker import tiered_ranking


def analyze(folder: Path) -> dict:
    """Check same-prefix quality at realized L; never claim independent timing."""
    rows=[json.loads(line) for line in (folder/'query_results.jsonl').read_text().splitlines()]
    pools,scores,_,info=development_inputs()
    saved={r['query_id']:{x['method']:x for x in rows if x['query_id']==r['query_id']} for r in rows}
    matched=defaultdict(list);work_saving={}
    for row in rows:
        if row['strategy'] not in ('AUTO','AUTO_STABILITY'):continue
        q=row['query_id'];k=row['logical_pairs'];baseline=saved[q].get(f'S0-K{k}')
        if baseline is not None:
            metrics=baseline['metrics'];source='existing_verified_fixed_prefix_trial'
        else:
            ranking=tiered_ranking(pools[q],{r['id']:scores[q][r['id']] for r in pools[q][:k]})
            metrics=quality([r['id'] for r in ranking],info['qrels'][q]);source='conditional_saved_score_prefix_reconstruction'
        difference={m:row['metrics'][m]-metrics[m] for m in ('ndcg10','recall10','mrr10')}
        if any(abs(v)>1e-12 for v in difference.values()):raise ValueError('MATCHED_PREFIX_PARITY_FAILED')
        matched[row['method']].append({'query_id':q,'logical_pairs':k,'metric_difference':difference,'source':source})
    for method,items in matched.items():
        assigned=[r for r in rows if r['method']==method]
        work_saving[method]={'queries':len(assigned),'heuristic_stop_rate':sum(r['early_stop'] for r in assigned)/len(assigned),
            'strictly_before_cap_rate':sum(r['early_stop'] and r['logical_pairs']<r['cap'] for r in assigned)/len(assigned),
            'mean_pairs_saved_vs_cap':sum(r['cap']-r['logical_pairs'] for r in assigned)/len(assigned)}
    return {'execution':'offline_ce_score_replay_analysis','matched_work':{name:{'n':len(items),
        'paired_ndcg10':paired([r['metric_difference']['ndcg10'] for r in items]),
        'per_query':items,'interpretation':'Same-prefix cached-score identity, not independent policy effectiveness or latency.'}
        for name,items in matched.items()},'stopping_rates':work_saving,'additional_model_calls':0,'test_accessed':False}


if __name__=='__main__':
    folder=ROOT/'results/improvement_3/ag5/ag5_4b/development_replay'
    result=analyze(folder)
    with (folder/'supplemental_analysis.json').open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False)
    print('MATCHED_WORK_PARITY_PASS',sum(r['n'] for r in result['matched_work'].values()),'conditional comparisons; no engine rerun')
