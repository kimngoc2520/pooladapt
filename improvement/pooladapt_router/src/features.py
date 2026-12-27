"""Compact, strictly pre-CE query/pool features and verified R1 targets."""
from __future__ import annotations
import json
import math
import time
from collections import defaultdict
from typing import Any
import numpy as np
from . import r2_io as io
from .cache_adapter import PATHS, split_ids

Q=['query_length','num_numeric_tokens','avg_idf','max_idf']
P1=['top20_overlap','rank_correlation_union','sparse_dense_disagreement','dual_retriever_fraction']
P2=['top1_top2_rrf_margin','score_entropy','score_gini','concentration']
P3=['redundancy','prefix_anchor_jaccard10','prefix_coverage_jaccard10','anchor_coverage_jaccard10']
SCHEMAS={'QUERY':Q,'POOL':P1+P2+P3,'FULL':Q+P1+P2+P3,'FULL_NO_DIVERSITY':Q+P1+P2}
COSTS=np.array([0,10,20,50,10,20,50,10,20,50],dtype=float)


def validate_schema(names: list[str]) -> None:
    """Accept only enumerated pre-CE predictors; IDs and outcomes cannot enter."""
    io.require(bool(names) and len(names)==len(set(names)) and set(names)<=set(SCHEMAS['FULL']),'Forbidden or duplicate predictor')


def aligned_table(path: Any, ids: list[str], columns: list[str]) -> dict[str,dict[str,str]]:
    """TRAIN-filter before interpreting columns; reject duplicate/missing queries."""
    keep=set(ids); result={}
    for r in io.rows(path):
        q=r['query_id']
        if q not in keep:
            continue
        io.require(q not in result and all(c in r for c in columns),'Duplicate query/missing feature')
        result[q]={c:r[c] for c in columns}
    io.require(set(result)==keep,'Incomplete TRAIN table')
    return result


def load_features(ids: list[str]) -> tuple[np.ndarray,list[dict[str,Any]],dict[str,Any]]:
    """Derive four structural features from saved retrieval/selection IDs only."""
    started=time.perf_counter(); keep=set(ids)
    query=aligned_table(PATHS['query_features'],ids,Q)
    pool=aligned_table(PATHS['pool_features'],ids,P1[:3]+P2+['redundancy'])
    counts=defaultdict(list)
    for r in io.rows(PATHS['candidate_features']):
        if r['query_id'] in keep:
            counts[r['query_id']].append((r['doc_id'],int(r['rrf_rank']),bool(r['bm25_rank']) and bool(r['dense_rank'])))
    selected=defaultdict(dict); seen=set()
    for r in io.rows(io.R1/'selected_candidate_ids.csv'):
        q=r['query_id']; a=r['action_id']
        io.require(q in keep and (q,a) not in seen,'Selection split/duplicate')
        seen.add((q,a)); docs=json.loads(r['selected_document_ids'])
        io.require(len(docs)==len(set(docs))==int(r['logical_ce_pairs']),'Selection size/unique')
        selected[q][a]=set(docs)
    data=[]
    for q in ids:
        cs=counts[q]; io.require(len(cs)==100 and len({d for d,_,_ in cs})==100,'Candidate mapping')
        all_ids={d for d,_,_ in cs}
        io.require(all(selected[q][a]<=all_ids for a in selected[q]),'Selection candidate alignment')
        row={**query[q],**pool[q]}; row['dual_retriever_fraction']=sum(b for _,_,b in cs)/100
        for name,left,right in [('prefix_anchor_jaccard10','A1','A4'),('prefix_coverage_jaccard10','A1','A7'),('anchor_coverage_jaccard10','A4','A7')]:
            l,r=selected[q][left],selected[q][right]
            row[name]=len(l&r)/len(l|r)
        data.append([float(row[f]) if row[f]!='' else np.nan for f in SCHEMAS['FULL']])
    x=np.asarray(data,dtype=float); io.require(not np.isinf(x).any(),'Infinite features')
    inventory=[]; historical={r['field']:r for r in io.rows(io.R1/'feature_inventory.csv') if r['resource'] in {'query_features','pool_features'}}
    for j,f in enumerate(SCHEMAS['FULL']):
        reused=f in historical
        definition=historical[f]['definition'] if reused else 'fraction of100 retained candidates with both source ranks' if f=='dual_retriever_fraction' else 'intersection/union of named frozen pre-CE size10 selections'
        inventory.append(dict(name=f,group='Q' if f in Q else 'P1' if f in P1 else 'P2' if f in P2 else 'P3',
            source=str(PATHS['query_features' if f in Q else 'pool_features'].relative_to(io.ROOT)) if reused else 'R1 candidate_features / selected_candidate_ids; projected IDs only',
            definition=definition,dtype='float64',stage='before CE',missing=int(np.isnan(x[:,j]).sum()),
            reused=reused,leakage_eligible=True,
            production_requirement='existing retrieval/query feature' if reused else 'source-rank availability' if f=='dual_retriever_fraction' else 'run deterministic selectors and cached document similarity before Router; no CE',
            preprocessing='fold-training median (all missing=>0), train-only standard scale; no global fitting'))
    return x,inventory,dict(cache_projection_wall_seconds=time.perf_counter()-started,
        timing_limit='This is cached feature assembly, not full production feature extraction. Structural overlaps require all three selector orders at inference; saved R1 timing gives a conservative overhead estimate. No selection recomputation here.',
        reused_features=12,newly_derived_features=4)


def load_targets(ids: list[str]) -> tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    """Use only observed R1 metrics; never open CE score cache or qrels."""
    n=len(ids); lookup={q:i for i,q in enumerate(ids)}; arrays=[np.full((n,10),np.nan) for _ in range(3)]; seen=set()
    for r in io.rows(io.R1/'action_outcomes.csv'):
        q,a=r['query_id'],r['action_id']; io.require(q in lookup and a in {f'A{i}' for i in range(10)},'Foreign target')
        j=int(a[1:]); i=lookup[q]
        io.require((q,a) not in seen and r['split']=='TRAIN' and r['is_reference']=='False','Target duplicate/split')
        io.require(float(r['logical_ce_pairs'])==COSTS[j],'Action cost mismatch')
        seen.add((q,a))
        for output,name in zip(arrays,('ndcg_at_10','recall_at_10','mrr_at_10')):
            value=float(r[name]); io.require(math.isfinite(value) and 0<=value<=1,'Invalid target')
            output[i,j]=value
    io.require(len(seen)==n*10 and all(np.isfinite(v).all() for v in arrays),'Incomplete targets')
    for filename,expected in [('quality_matrix.csv',arrays[0]),('cost_matrix.csv',np.tile(COSTS/100,(n,1)))]:
        table=aligned_table(io.R1/filename,ids,[f'A{i}' for i in range(10)])
        actual=np.array([[float(table[q][f'A{i}']) for i in range(10)] for q in ids])
        io.require(np.allclose(actual,expected,rtol=0,atol=1e-14),'R1 raw matrix mismatch')
    full=aligned_table(io.R1/'full_reference_outcomes.csv',ids,['ndcg_at_10','recall_at_10','mrr_at_10'])
    f=np.array([[float(full[q][k]) for k in ('ndcg_at_10','recall_at_10','mrr_at_10')] for q in ids])
    return *arrays,f
