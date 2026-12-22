"""One exploratory VALIDATION replay of the frozen AUTO policy, no model calls."""
from __future__ import annotations
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..agent.auto import load_policy
from ..agent.orchestrator import AgentEngine
from ..agent.state import EngineConfig,FeatureBundle,RetrievalResult,digest
from ..adapters.reranker import CrossEncoderAdapter,tiered_ranking
from .auto_threshold import ROOT,sha,derive
from .aggregate import quality,paired


def development_inputs() -> tuple[dict,dict,dict,dict]:
    """Read only named development artifacts after checking split declarations."""
    policy=load_policy()
    if derive()!=policy:raise ValueError('FROZEN_TRAIN_THRESHOLD_CHANGED')
    train=set((ROOT/'data/scifact/splits/train_query_ids.txt').read_text().splitlines())
    val=set((ROOT/'data/scifact/splits/validation_query_ids.txt').read_text().splitlines())
    base=ROOT/'results/phase2/01_candidate_logging'
    meta_path=ROOT/'improvement/improvement_2b/cs1_cross_encoder_cache_metadata.json'
    meta=json.loads(meta_path.read_text())
    cand_path=base/'candidate_features.csv'
    if (meta['cache_status']!='PASSED' or meta['candidate_features']['sha256']!=sha(cand_path)
        or meta['split']!={'TRAIN_queries':len(train),'VALIDATION_queries':len(val)}
        or meta['model_id']!='cross-encoder/ms-marco-MiniLM-L-6-v2'
        or meta['model_revision']!='233902d25c440f23af6f7d6e94d2946bac0bee0a'):
        raise ValueError('CE_REPLAY_PROVENANCE_MISMATCH')
    scores_path=ROOT/'improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv'
    prior=json.loads((ROOT/'improvement/improvement_2b/cs1_analysis_manifest.json').read_text())
    if sha(scores_path)!=prior['hashes']['ce_scores_cache']['raw_sha256_observed_not_verified_against_reference']:
        raise ValueError('CE_CACHE_CHANGED_SINCE_HISTORICAL_INSPECTION')
    pools=defaultdict(list);scores=defaultdict(dict);features={}
    with cand_path.open(newline='') as handle:
        for row in csv.DictReader(handle):
            q=row['query_id']
            if q not in train|val:raise ValueError('NON_DEVELOPMENT_CANDIDATE')
            if q not in val:continue
            item={'id':row['doc_id'],'rank':int(row['rrf_rank']),'text':row['doc_id'],
                  'rrf_score':float(row['rrf_score'])}
            for key in ('bm25_rank','dense_rank','bm25_score','dense_score','local_rrf_margin','rank_displacement'):
                item[key]=None if row[key]=='' else float(row[key])
            pools[q].append(item)
    with scores_path.open(newline='') as handle:
        for row in csv.DictReader(handle):
            q=row['query_id'];expected='VALIDATION' if q in val else 'TRAIN' if q in train else None
            if expected is None or row['split']!=expected:raise ValueError('NON_DEVELOPMENT_SCORE')
            if q not in val:continue
            rank=int(row['rrf_rank']);doc=row['doc_id'];value=float(row['ce_score'])
            if doc in scores[q] or not math.isfinite(value) or pools[q][rank-1]['id']!=doc:
                raise ValueError('CE_SCORE_ALIGNMENT_FAILED')
            scores[q][doc]=value
    with (base/'pool_features.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row['query_id'] in val:features[row['query_id']]=float(row['top20_overlap'])
    saved_path=ROOT/'results/phase2/development_reranking/validation/reranking_results.json'
    saved=json.loads(saved_path.read_text())
    if saved['split']!='validation' or saved['num_queries']!=len(val):raise ValueError('SAVED_SPLIT_MISMATCH')
    for method,k in (('full_rerank',100),('fixed_prefix_10',10),('fixed_prefix_20',20),('fixed_prefix_30',30),('fixed_prefix_50',50),('fixed_prefix_100',100)):
        records=saved['methods'][method]['predictions']
        if {r['query_id'] for r in records}!=val or len(records)!=len(val):raise ValueError('SAVED_COHORT_MISMATCH')
        for row in records:
            q=row['query_id'];pool=pools[q]
            if len(pool)!=100 or [r['rank'] for r in pool]!=list(range(1,101)) or len(scores[q])!=100:
                raise ValueError('REPLAY_POOL_INCOMPLETE')
            ranking=tiered_ranking(pool,{r['id']:scores[q][r['id']] for r in pool[:k]})
            if [r['id'] for r in ranking[:10]]!=row['document_ids']:raise ValueError('SAVED_RANKING_PARITY_FAILED')
    qrels_path=ROOT/'data/scifact/qrels/validation.tsv'
    qrels=defaultdict(dict)
    with qrels_path.open(newline='') as handle:
        for row in csv.DictReader(handle,delimiter='\t'):
            if row['query-id'] not in val:raise ValueError('NON_VALIDATION_QREL')
            qrels[row['query-id']][row['corpus-id']]=float(row['score'])
    if set(qrels)!=val or set(features)!=val or set(pools)!=val:raise ValueError('VALIDATION_COVERAGE_FAILED')
    files=[meta_path,cand_path,scores_path,base/'pool_features.csv',saved_path,qrels_path]
    provenance={'files':{p.relative_to(ROOT).as_posix():sha(p) for p in files},
        'threshold_sha256':digest(policy),'validation_queries':len(val),'candidate_rows':len(val)*100,
        'saved_rankings_verified':len(val)*6,'cache_model_revision':meta['model_revision'],
        'execution':'offline_ce_score_replay','historical_device':meta['device'],
        'historical_batch_size':meta['batch_size'],'historical_max_length':meta['max_length'],
        'limitations':['Cache has a historical observed digest, not an original signed reference digest.',
                      'Historical default truncation/activation not fully pinned; no equivalence to current GPU inference established.'],
        'test_accessed':False,'model_inference_calls':0}
    return dict(pools),dict(scores),features,{'qrels':dict(qrels),'provenance':provenance}


from ..adapters.retrieval import CachedPoolRetriever as ReplayRetriever


class ReplayCE:
    """Counterfactual adapter dispatch resolves historical scores, never inference."""
    _model=object()
    def __init__(self,scores: dict[str,float]):self.scores=scores
    def rerank(self,query: str,candidates: list[dict],top_k: int) -> list[dict]:
        return tiered_ranking(candidates,{r['id']:self.scores[r['id']] for r in candidates})[:top_k]


def run(output: Path) -> None:
    """Evaluate one frozen proposal once; preserve all per-query outcomes."""
    if output.exists():raise ValueError('REPLAY_OUTPUT_EXISTS_NO_AUTOMATIC_REPEAT')
    pools,scores,features,info=development_inputs()
    output.mkdir(parents=True)
    (output/'input_verification.json').write_text(json.dumps(info['provenance'],indent=2)+'\n')
    rows=[]
    with (output/'query_results.jsonl').open('x') as handle:
        for index,q in enumerate(sorted(pools)):
            methods=[(f'S0-K{k}','S0',k,k) for k in (10,20,30,50,100)]+[('S1','S1',100,10)]
            methods += [(f'{s}-B{cap}',s,cap,10) for cap in (20,50,100) for s in ('S3','AUTO_STABILITY','AUTO')]
            for name,strategy,cap,k in methods:
                adapter=CrossEncoderAdapter(ReplayCE(scores[q]),{'corpus_sha256':'0'*64,'model_id':'historical-cpu-ce-score-replay',
                    'model_revision':info['provenance']['cache_model_revision'],'weights_sha256':info['provenance']['files']['improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv'],
                    'preprocessing':{'kind':'verified_document_id_score_lookup_no_inference'}})
                result=AgentEngine(ReplayRetriever(pools[q],features[q]),adapter,record_kind='illustrative',
                    config=EngineConfig(fixed_k=k,logical_ce_pairs=cap,ce_attempt_pairs=cap,selection_rounds=10,
                        policy_actions=24,incremental_enabled=True,duration_ms=120000)).run('replay:'+q,strategy)
                usage=result.usage;ranking=[r['id'] for r in result.candidates]
                row={'query_id':q,'method':name,'strategy':strategy,'cap':cap,'metrics':quality(ranking,info['qrels'][q]),
                    'logical_pairs':usage['logical_spent'],'reranking_ratio':usage['logical_spent']/100,
                    'pair_reduction':1-usage['logical_spent']/100,'depth':usage['unique_pairs'],
                    'early_stop':result.reason=='AUTO_STABLE_RANKING','reason':result.reason,'status':result.status,
                    'budget_violation':usage['logical_spent']>cap or usage['ce_attempts_dispatched']>cap,
                    'trace_complete':result.trace['trace_complete'],'trace_sha256':digest(result.trace),
                    'policy_decisions':result.trace.get('auto_decisions',[]),
                    'actual_model_inference_calls':0,'actual_ce_attempts':0,
                    'counterfactual_adapter_attempts':usage['ce_attempts_dispatched'],
                    'gpu_latency_ms':None,'cloud_cost_usd':None}
                rows.append(row);handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
            if (index+1)%20==0:print('VALIDATION_REPLAY_COMPLETED',index+1,flush=True)
    groups={}
    for row in rows:groups.setdefault(row['method'],[]).append(row)
    means={name:{'n':len(items),'ndcg10':sum(r['metrics']['ndcg10'] for r in items)/len(items),
        'recall10':sum(r['metrics']['recall10'] for r in items)/len(items),'mrr10':sum(r['metrics']['mrr10'] for r in items)/len(items),
        'logical_pairs':sum(r['logical_pairs'] for r in items)/len(items),'reranking_ratio':sum(r['reranking_ratio'] for r in items)/len(items),
        'early_stop_rate':sum(r['early_stop'] for r in items)/len(items),
        'depth_distribution':{str(k):sum(r['depth']==k for r in items) for k in sorted({r['depth'] for r in items})},
        'budget_violations':sum(r['budget_violation'] for r in items),'trace_incomplete':sum(not r['trace_complete'] for r in items)} for name,items in groups.items()}
    comparisons=[]
    for cap in (20,50,100):
        for left,right in ((f'AUTO-B{cap}',f'AUTO_STABILITY-B{cap}'),(f'AUTO-B{cap}','S0-K10'),
                           (f'AUTO-B{cap}',f'S3-B{cap}'),(f'AUTO-B{cap}',f'S0-K{cap}')):
            a={r['query_id']:r for r in groups[left]};b={r['query_id']:r for r in groups[right]}
            comparisons.append({'left':left,'right':right,'ndcg10':paired([a[q]['metrics']['ndcg10']-b[q]['metrics']['ndcg10'] for q in sorted(a)]),
                'logical_pairs':paired([a[q]['logical_pairs']-b[q]['logical_pairs'] for q in sorted(a)])})
    frontier=[]
    for name,value in means.items():
        dominated=[other for other,v in means.items() if v['ndcg10']>=value['ndcg10'] and v['logical_pairs']<=value['logical_pairs']
            and (v['ndcg10']>value['ndcg10'] or v['logical_pairs']<value['logical_pairs'])]
        frontier.append({'method':name,'dominated_by':dominated,'frontier':not dominated})
    summary={'execution':'offline_ce_score_replay','split':'VALIDATION','queries':len(pools),'policy':load_policy(),
        'input_provenance':info['provenance'],'methods':means,'paired_exploratory':comparisons,'quality_cost_frontier':frontier,
        'actual_inference_calls':0,'actual_cloud_cost_usd':None,'TEST':'LOCKED',
        'scientific_acceptance':'PENDING_OWNER_REVIEW_NO_SUPERIORITY_CLAIM'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('VALIDATION_REPLAY_COMPLETE',len(pools),'queries',len(rows),'trials',flush=True)


if __name__=='__main__':run(ROOT/'results/improvement_3/ag5/ag5_4b/development_replay')
