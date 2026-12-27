"""Frozen F6 cache replay through the existing agent; no models/providers.

One consolidated evaluator, compressed query evidence and aggregate reports.
All scientific inputs are immutable; only Improvement 3 F6 outputs are written.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
from types import SimpleNamespace
from typing import Any
import numpy as np
from threadpoolctl import threadpool_limits
from improvement.pooladapt_router.fiqa import f5 as frozen, f5_analysis as helpers, f5_complete
from improvement.pooladapt_router.fiqa.common import read, sha
from improvement.pooladapt_router.src import cache_adapter as ca
from improvement.pooladapt_router.src.router_statistics import holm
from ..adapters.selector import FrozenAnchorSelector
from ..adapters.reranker import CrossEncoderAdapter, tiered_ranking
from ..agent.orchestrator import AgentEngine
from ..agent.state import EngineConfig
from ..adapters.retrieval import CachedPoolRetriever as ReplayRetriever

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results/improvement_3/f6'
CONFIG_SHA='e6ece7a1d21862c417495991e4f61b0078500eae90bf62c974103712c5a4bc91'
F5=ROOT/'results/pooladapt_router/fiqa/f5/final'
METHODS=tuple([f'{s}_{k}' for s in ('prefix','anchor') for k in (10,20,50)]+[f'{s}_agentic_{k}' for s in ('prefix','anchor') for k in (20,50,100)]+[f'auto_pool_{k}' for k in (20,50,100)]+[f'pace_{k}' for k in (10,20,50)]+['skip','full_100'])


def dump(path: Path, value: Any) -> None:
    """Write a bounded explicit F6 artifact, rejecting non-finite JSON."""
    if not path.resolve().is_relative_to(OUT):raise ValueError('OUTSIDE_F6')
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


class HistoricalScores(CrossEncoderAdapter):
    """Reveal scores only inside selected score(); no model or future preview.

    Existing adapter retains authoritative logical/physical admission, finite
    checks and cache-hit accounting. required_attempts probes availability only.
    """
    def __init__(self, values: dict[str,float], pool: list[dict], query: str):
        class NoInference:
            _model=object()
            def rerank(self,*args,**kwargs):raise AssertionError('INFERENCE_FORBIDDEN')
        super().__init__(NoInference(),dict(corpus_sha256='0'*64,model_id='verified-F5-score-replay',model_revision='historical-namespace-separate-by-dataset',weights_sha256='0'*64,preprocessing={'kind':'selected-ID-read-only-lookup'}))
        self.reads: list[str]=[]
        keys={self.pair_key(query,row):row['id'] for row in pool}
        owner=self
        class SelectedOnly:
            def get(self,key,default=None):
                doc=keys[key]
                if doc not in owner.allowed:raise AssertionError('FUTURE_CE_SCORE_LEAK')
                owner.reads.append(doc)
                return values[doc]
        self.shared=SelectedOnly()
        self.allowed: set[str]=set()
    def required_attempts(self,context,rows,*,timeout=0):return 0
    def score(self,context,selected_ids,pool,allowance,**kwargs):
        self.allowed=set(selected_ids)
        try:return super().score(context,selected_ids,pool,allowance,**kwargs)
        finally:self.allowed=set()


def verified_inputs(temp: Path) -> tuple[dict,dict]:
    """Recheck canonical F5 hashes and original cache importer; never raw TEST."""
    if sha(OUT/'config.json')!=CONFIG_SHA:raise ValueError('F6_PROTOCOL_CHANGED')
    config=read(OUT/'config.json');manifest=read(F5/'manifest.json')
    for path,digest in config['source_hashes'].items():
        if sha(ROOT/path)!=digest:raise ValueError('FROZEN_SOURCE_CHANGED:'+path)
    for section in ('outputs','input_checksums'):
        for path,record in manifest[section].items():
            if sha(ROOT/path)!=record['sha256']:raise ValueError('F5_INPUT_CHANGED:'+path)
    cache,receipt=f5_complete.verify(temp)
    with np.load(F5/'per_query_results.npz',allow_pickle=False) as z:
        old={d:{k.split('__',1)[1]:z[k] for k in z.files if k.startswith(d+'__')} for d in ('scifact','fiqa')}
    return {'old':old,'fiqa_cache':cache},{'f5_manifest_sha256':sha(F5/'manifest.json'),'f5_outputs_and_inputs_verified':True,'fiqa_import':receipt,'f6_config_sha256':CONFIG_SHA}


def features(pool: list[dict], dataset: str, q: str, historical: dict) -> tuple[float|None,str]:
    """Never substitute retained-set overlap for unavailable source Top20."""
    if dataset=='scifact':return historical[q],'historical_full_source_top20_overlap'
    sources=[{r['id'] for r in pool if r.get(field) is not None and r[field]<=20} for field in ('bm25_rank','dense_rank')]
    if any(len(x)!=20 for x in sources):return None,'unavailable_incomplete_source_top20'
    return len(sources[0]&sources[1])/20,'all_20_each_source_retained_verified'


def run_dataset(dataset: str, inputs: dict) -> tuple[dict,list[dict],dict]:
    """Run exact state machine with sequentially revealed cached scores."""
    old=inputs['old'][dataset];qids=old['query_ids'].tolist();n=len(qids)
    old_names=old['methods'].tolist();qrels=helpers.judgments(dataset,qids)
    historical={}
    if dataset=='scifact':
        pools=ca.load_pools(qids);ce=helpers.validation_scores(qids,pools)
        vectors,index,vector_provenance=ca.embeddings()
        for row in helpers.csv_rows(ca.LOG/'pool_features.csv'):
            if row['query_id'] in pools:historical[row['query_id']]=float(row['top20_overlap'])
    else:
        base=ROOT/'results/cross_domain/fiqa_cache_complete/cache'
        vectors=np.load(base/'embeddings.npy',mmap_mode='r',allow_pickle=False)
        index={d:i for i,d in enumerate(read(base/'document_ids.json'))}
        vector_provenance={'shape':list(vectors.shape),'dtype':str(vectors.dtype),'mixed_historical_device':'not pooled with SciFact; no CPU/GPU equivalence claim'}
    metric=np.full((n,len(METHODS),3),np.nan);cost=np.full((n,len(METHODS)),np.nan)
    selection_ms=np.full_like(cost,np.nan);policy_ms=np.full_like(cost,np.nan)
    rounds=np.zeros_like(cost,dtype=np.int16);reasons=np.full(cost.shape,'UNAVAILABLE',dtype='<U40')
    rankings=np.full((n,len(METHODS),10),-1,dtype=np.int16)
    chosen=np.full((n,len(METHODS),100),-1,dtype=np.int16)
    round_ends=np.full((n,len(METHODS),10),-1,dtype=np.int16)
    stable=np.full((n,len(METHODS),11),-1,dtype=np.int16)
    physical=np.zeros_like(rounds);hits=np.zeros_like(rounds);violations=np.zeros_like(rounds)
    trace_hash=np.full(cost.shape,'',dtype='<U64');timing_mode=np.full(cost.shape,'not_measured',dtype='<U30')
    parity=consistency=0;diagnostics=[];overlap_sources=Counter();stop_counts={}
    for qi,q in enumerate(qids):
        if dataset=='scifact':
            pool=[dict(id=c.doc_id,rank=c.rrf_rank,rrf_score=c.rrf_score,bm25_rank=c.bm25_rank,dense_rank=c.dense_rank,bm25_score=None,dense_score=None,local_rrf_margin=None,rank_displacement=None,text=c.doc_id) for c in pools[q]]
            values=ce[q]
        else:
            record=inputs['fiqa_cache'][q]
            pool=[dict(r,local_rrf_margin=None,rank_displacement=None,text=r['id']) for r in record['pool']]
            values={r['id']:float(v) for r,v in zip(pool,record['scores'])}
        pids=[r['id'] for r in pool];rr={d:i for i,d in enumerate(pids)}
        if pids!=old['pool_doc_ids'][qi].tolist():raise ValueError('F5_POOL_PARITY')
        source=[ca.Candidate(r['id'],r['rank'],r['rrf_score'],r.get('bm25_rank'),r.get('dense_rank')) for r in pool]
        ca.validate_pool(source)
        provider=lambda ids: vectors[[index[d] for d in ids]]
        overlap,overlap_source=features(pool,dataset,q,historical);overlap_sources[overlap_source]+=1
        anchor_order=None
        for mi,name in enumerate(METHODS):
            is_adaptive='_agentic_' in name or name.startswith('auto_pool_')
            if name.startswith('auto_pool_') and overlap is None:continue
            if name.startswith('pace_') or name=='skip':
                oi=old_names.index(name)
                ids=pids if name=='skip' else [pids[i] for i in old['selected_rrf_indices'][qi,oi,0] if i>=0]
                ranked=pids if name=='skip' else frozen.reconstruct(pids,ids,values)
                cost[qi,mi]=0 if name=='skip' else len(ids)
                if name!='skip':chosen[qi,mi,:len(ids)]=[rr[d] for d in ids]
                metric[qi,mi]=frozen.metrics(ranked,qrels[q]);reasons[qi,mi]='F5_REUSED_SELECTION'
                hits[qi,mi]=int(cost[qi,mi]);rankings[qi,mi]=[rr[d] for d in ranked[:10]]
                if name.startswith('pace_'):
                    selection_ms[qi,mi]=old['timing_pace_ms'][qi] if 'timing_pace_ms' in old else old.get('timing_pace',np.full(n,np.nan))[qi]
                    timing_mode[qi,mi]='historical_F5_CPU'
                continue
            cap=100 if name=='full_100' else int(name.rsplit('_',1)[1]);is_anchor=name.startswith('anchor')
            strategy='S1' if name=='full_100' else 'AUTO' if name.startswith('auto_pool_') else 'POOLADAPT_AGENTIC' if is_anchor and is_adaptive else 'PREFIX_AGENTIC' if is_adaptive else 'ANCHOR' if is_anchor else 'S0'
            selector=FrozenAnchorSelector(provider) if is_anchor else None
            adapter=HistoricalScores(values,pool,'replay:'+q)
            result=AgentEngine(ReplayRetriever(pool,overlap),adapter,selector=selector,record_kind='illustrative',
                config=EngineConfig(fixed_k=10 if is_adaptive else cap,logical_ce_pairs=cap,ce_attempt_pairs=0,selection_rounds=10,policy_actions=24,retrieval_iterations=1,incremental_enabled=True,duration_ms=120000)).run('replay:'+q,strategy)
            usage=result.usage;ids=sum([r['document_ids'] for r in result.selection_history],[])
            ranked=[r['id'] for r in result.candidates]
            if (not result.trace['trace_complete'] or result.status!='abstained' or result.assessment.status!='UNKNOWN'
                    or result.answer is not None or len(ranked)!=100 or len(ids)!=len(set(ids))
                    or len(ids)!=usage['logical_spent'] or usage['logical_spent']>cap or usage['ce_attempts_dispatched']!=0
                    or usage['unique_pairs']!=len(ids) or usage['cache_hits']!=len(ids)
                    or set(adapter.reads)!=set(ids)):
                raise ValueError('F6_REPLAY_CONTRACT:'+dataset+':'+q+':'+name+':'+str(result.reason))
            prefix=sorted(ids,key=lambda d:(-values[d],rr[d],d))
            if ranked[:10]!=prefix[:10]:raise ValueError('MATCHED_ID_RANKING_MISMATCH')
            consistency+=1
            if is_anchor:
                if anchor_order is None:anchor_order=list(selector.ordered)
                if ids!=anchor_order[:len(ids)]:raise ValueError('INCREMENTAL_ANCHOR_CHANGED')
            elif name!='full_100' and ids!=pids[:len(ids)]:raise ValueError('PREFIX_PARITY')
            cost[qi,mi]=len(ids);rounds[qi,mi]=usage['selection_rounds'];reasons[qi,mi]=result.reason
            hits[qi,mi]=usage['cache_hits'];physical[qi,mi]=usage['ce_attempts_dispatched']
            metric[qi,mi]=frozen.metrics(ranked[:10],qrels[q]);rankings[qi,mi]=[rr[d] for d in ranked[:10]]
            chosen[qi,mi,:len(ids)]=[rr[d] for d in ids]
            ends=np.cumsum([len(r['document_ids']) for r in result.selection_history]);round_ends[qi,mi,:len(ends)]=ends
            decisions=result.trace.get('auto_decisions',[])
            stable[qi,mi,:len(decisions)]=[d['observed_stable_transitions'] for d in decisions]
            trace_hash[qi,mi]=hashlib.sha256(json.dumps(result.trace,sort_keys=True).encode()).hexdigest()
            selection_ms[qi,mi]=usage['stage_latency_ms'].get('selector',0)
            policy_ms[qi,mi]=usage['stage_latency_ms'].get('policy',0);timing_mode[qi,mi]='F6_CPU_cache_replay'
            if name in old_names:
                if not np.allclose(metric[qi,mi],old['metrics'][qi,old_names.index(name)],atol=1e-14,rtol=0):raise ValueError('F5_METRIC_PARITY')
                if is_anchor:
                    expected=[pids[i] for i in old['selected_rrf_indices'][qi,old_names.index(name),0] if i>=0]
                    if ids!=expected:raise ValueError('F5_ANCHOR_SELECTION_PARITY')
                    parity+=1
            if is_adaptive:
                stop_counts[name]=dict(Counter(reasons[:qi+1,mi].tolist()))
        if (qi+1)%50==0:print('F6_REPLAY',dataset,qi+1,n,flush=True)
    result={'query_ids':np.asarray(qids),'methods':np.asarray(METHODS),'metric_names':np.array(['ndcg_at_10','recall_at_10','mrr_at_10']),
        'metrics':metric,'logical_pairs':cost,'unique_pairs':cost.copy(),'physical_attempts':physical,'cache_hits':hits,'rounds':rounds,'stop_reason':reasons,
        'selection_ms':selection_ms,'policy_ms':policy_ms,'timing_mode':timing_mode,'top10_rrf_indices':rankings,'selected_rrf_indices':chosen,'round_end_depths':round_ends,
        'stable_transitions':stable,'trace_sha256':trace_hash,'violations':violations,'pool_doc_ids':old['pool_doc_ids']}
    rows=[]
    for mi,name in enumerate(METHODS):
        valid=np.isfinite(cost[:,mi]);count=int(valid.sum())
        if count not in (0,n):raise ValueError('PARTIAL_BASELINE_NOT_ALLOWED')
        if not count:continue
        ms=selection_ms[:,mi];ps=policy_ms[:,mi];quality=metric[:,mi].mean(axis=0)
        quant=lambda a,p:float(np.nanpercentile(a,p)) if np.isfinite(a).any() else None
        rows.append(dict(dataset=dataset,split='VALIDATION' if dataset=='scifact' else 'DEV',n=n,method=name,
            ndcg_at_10=float(quality[0]),recall_at_10=float(quality[1]),mrr_at_10=float(quality[2]),logical_pairs=float(cost[:,mi].mean()),unique_pairs=float(cost[:,mi].mean()),ce_pair_reduction=float(1-cost[:,mi].mean()/100),
            rounds=float(rounds[:,mi].mean()) if name!='skip' and not name.startswith('pace_') else None,
            early_stop_rate=float(np.mean((reasons[:,mi]=='AUTO_STABLE_RANKING') & (cost[:,mi]<int(name.rsplit('_',1)[1])))) if '_agentic_' in name or name.startswith('auto_pool_') else None,
            budget_exhaustion_rate=float(np.mean(cost[:,mi]==int(name.rsplit('_',1)[1]))) if '_agentic_' in name or name.startswith('auto_pool_') else None,
            cache_reuse_rate=1. if name!='skip' else None,physical_ce_attempts=0,physical_ce_latency_ms=None,monetary_cost=None,
            selection_mean_ms=float(np.nanmean(ms)) if np.isfinite(ms).any() else None,selection_p50_ms=quant(ms,50),selection_p95_ms=quant(ms,95),
            policy_mean_ms=float(np.nanmean(ps)) if np.isfinite(ps).any() else None,policy_p50_ms=quant(ps,50),policy_p95_ms=quant(ps,95),timing_scope=str(timing_mode[0,mi]),
            budget_violations=0,missing_rankings=0,invalid_selections=0,duplicate_dispatches=0,incomplete_traces=0,failure_rate=0.,abstention_rate=None if name=='skip' or name.startswith('pace_') else 1.,gpu_latency_status='NOT_MEASURED',matched_work_consistency=True))
    for row in rows:
        row['pareto']=not any(other['ndcg_at_10']>=row['ndcg_at_10'] and other['logical_pairs']<=row['logical_pairs'] and (other['ndcg_at_10']>row['ndcg_at_10'] or other['logical_pairs']<row['logical_pairs']) for other in rows)
    info=dict(queries=n,ce_mappings=n*100,fixed_anchor_F5_selection_parity=parity,matched_work_consistency_checks=consistency,source_overlap_provenance=dict(overlap_sources),stops=stop_counts,embeddings=vector_provenance,no_future_score_leak=True,all_trace_contracts_valid=True)
    return result,rows,info


def statistics(datasets: dict) -> list[dict]:
    """Frozen joint families; repeated F5 evidence is explicitly exploratory."""
    rows=[]
    for dataset,data in datasets.items():
        def values(name):return data['metrics'][:,METHODS.index(name),0]
        def add(family,contrast,left,right,delta=None):
            rows.append(dict(dataset=dataset,family=family,contrast=contrast,left=left,right=right,metric='ndcg_at_10',n=len(data['query_ids']),**helpers.paired(values(left)-values(right) if delta is None else delta)))
        for k in (10,20,50):add('primary','A_equal_fixed_K',f'anchor_{k}',f'prefix_{k}')
        for cap in (20,50,100):
            aa,pa=f'anchor_agentic_{cap}',f'prefix_agentic_{cap}'
            af,pf=(f'anchor_{cap}',f'prefix_{cap}') if cap!=100 else ('full_100','full_100')
            add('primary','B_equal_maximum_cap',aa,pa)
            add('secondary','adaptive_minus_fixed_equal_cap',aa,af)
            add('secondary','adaptive_minus_fixed_equal_cap',pa,pf)
            add('secondary','selection_budget_interaction',aa,pa,(values(aa)-values(pa))-(values(af)-values(pf)))
    for family,expected in [('primary',12),('secondary',18)]:
        selected=[r for r in rows if r['family']==family]
        if len(selected)!=expected:raise ValueError('STAT_FAMILY_INCOMPLETE')
        for row,p in zip(selected,holm([r['raw_p'] for r in selected])):
            row.update(holm_p=float(p),family_size=expected,exploratory=True,significant=bool(p<.05),supported_positive=bool(p<.05 and row['ci95_low']>0 and row['difference']>=.005))
    return rows


def figures(datasets: dict, rows: list[dict]) -> None:
    """Three consolidated scientific PNGs, separate axes for each dataset."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2,'figure.dpi':140})
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    for kind in ('quality_cost','controlled_2x2','stopping'):
        fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for ax,(dataset,data) in zip(axes,datasets.items()):
            group=[r for r in rows if r['dataset']==dataset]
            if kind=='quality_cost':
                for policy,color,mark in [('prefix','C0','o'),('anchor','C1','s'),('pace','C2','^')]:
                    fixed=[r for r in group if r['method'].startswith(policy+'_') and 'agentic' not in r['method']]
                    ax.plot([r['logical_pairs'] for r in fixed],[r['ndcg_at_10'] for r in fixed],marker=mark,color=color,label=policy+' fixed',alpha=.8)
                    adaptive=[r for r in group if r['method'].startswith(policy+'_agentic_')]
                    if adaptive:ax.plot([r['logical_pairs'] for r in adaptive],[r['ndcg_at_10'] for r in adaptive],marker='X',ls='--',color=color,label=policy+' agentic')
                full=next(r for r in group if r['method']=='full_100');ax.scatter([100],[full['ndcg_at_10']],marker='*',s=110,color='black',label='Full100')
                skip=next(r for r in group if r['method']=='skip')
                ax.scatter([0],[skip['ndcg_at_10']],marker='D',s=35,color='grey',label='RRF / Skip')
                ax.set(xlabel='Mean logical CE pairs (not GPU latency)',ylabel='nDCG@10')
            elif kind=='controlled_2x2':
                for policy,color in [('prefix','C0'),('anchor','C1')]:
                    for adaptive,ls in [(False,'-'),(True,'--')]:
                        yy=[next(r for r in group if r['method']==(f'{policy}_agentic_{cap}' if adaptive else f'{policy}_{cap}' if cap<100 else 'full_100'))['ndcg_at_10'] for cap in (20,50,100)]
                        ax.plot([20,50,100],yy,marker='o',ls=ls,color=color,label=policy+(' agentic' if adaptive else ' fixed'))
                ax.set(xlabel='Equal maximum cap (realized work differs)',ylabel='nDCG@10')
            else:
                bins=np.arange(15,110,10)
                for policy,color in [('prefix','C0'),('anchor','C1')]:
                    mi=METHODS.index(policy+'_agentic_100');ax.hist(data['logical_pairs'][:,mi],bins=bins,histtype='step',lw=2,color=color,label=policy+' cap100')
                ax.set(xlabel='Realized CE pairs (10 per round)',ylabel='Query count')
            ax.set_title(dataset.upper()+' / '+('VALIDATION' if dataset=='scifact' else 'DEV')+' (exploratory)');ax.legend(fontsize=8)
        if kind=='controlled_2x2':fig.suptitle('Fixed at cap100 = Full100 reference; curves are point estimates',fontsize=10)
        fig.savefig(folder/(kind+'.png'),dpi=180);plt.close(fig)


def dashboard(rows: list[dict]) -> None:
    """Sanitized catalog schema; no queries, qrels, documents or credentials."""
    payload=[]
    for row in rows:
        name=row['method'];cap=0 if name=='skip' else int(name.rsplit('_',1)[1])
        payload.append(dict(id='f6-'+row['dataset']+'-'+name,dataset=row['dataset'],split=row['split'],sample_count=row['n'],method=name,budget=cap,
            comparison_cohort_id='F6-'+row['dataset']+'-'+row['split']+'-exploratory',hardware='CPU score-cache replay; physical GPU NOT_MEASURED',execution_regime='frozen_F6_exploratory_cache_replay',cost_unit='logical CE pairs/query',cost_definition='Selected unique historical CE mappings; not physical GPU work or dollars',models={},
            quality={'nDCG@10':row['ndcg_at_10'],'Recall@10':row['recall_at_10'],'MRR@10':row['mrr_at_10']},cost={'logical_pairs':row['logical_pairs'],'actual_attempts':None,'end_to_end_ms':None},budget_utilization=row['logical_pairs']/cap if cap else None,
            provenance={'artifact_id':'results/improvement_3/f6/metrics.csv','sha256':sha(OUT/'metrics.csv'),'source_commit':'7deff1dcde824d64b8ced8a5c5c4ebca280246bd','approval_status':'exploratory_authorized'},frontier={'nDCG@10:logical_pairs':row['pareto']}))
    dump(OUT/'dashboard_aggregates.json',payload)


def run(temp: Path) -> None:
    """Evaluate once; outputs are additive and never overwrite historical runs."""
    if (OUT/'query_results.npz').exists():raise ValueError('F6_ALREADY_EXECUTED')
    started=time.monotonic();inputs,verification=verified_inputs(temp)
    datasets={};metrics=[];parity={}
    with threadpool_limits(limits=1):
        for dataset in ('scifact','fiqa'):
            data,rows,info=run_dataset(dataset,inputs);datasets[dataset]=data;metrics.extend(rows);parity[dataset]=info
            np.savez_compressed(temp/(dataset+'.npz'),**data)
        stats=statistics(datasets)
        np.savez_compressed(OUT/'query_results.npz',**{d+'__'+key:value for d,data in datasets.items() for key,value in data.items()})
        helpers.write_csv(OUT/'metrics.csv',metrics);helpers.write_csv(OUT/'statistical_results.csv',stats)
        figures(datasets,metrics);dashboard(metrics)
    manifest=dict(phase='F6',status='EVALUATED_PENDING_FINAL_VERIFICATION',config_sha256=CONFIG_SHA,verification=verification,parity=parity,elapsed_seconds=time.monotonic()-started,
        evidence='Exploratory controlled integration on previously exposed cohorts; no independent confirmation',physical_inference_calls=0,provider_calls=0,TEST_access=False,
        query_schema={'namespaces':['scifact__','fiqa__'],'metric_axis':['nDCG@10','Recall@10','MRR@10'],'indices':'zero-based original RRF pool; -1 padding; selected order grouped by round_end_depths','trace_sha256':'HMAC-pseudonymized transient engine traces; random request IDs/hmac keys mean hash itself is not reproducible; semantic round data retained','scores':'No future score visible before selection; SelectedOnly mapping guards each get','missing_baseline':'NaN metrics/cost, UNAVAILABLE reason, padding indices; never interpreted as zeros','physical_success':'No physical dispatch; historical successful cache lookups are not GPU successful-pair measurements','reproduction':'python -B -m improvement.improvement_3.evaluation.f6 --temp <outside-repo-temp>; refuses overwrite; to reproduce use isolated checkout/results target with same canonical inputs'},
        runtime={'python':platform.python_version(),'platform':platform.platform(),'dependencies':{name:importlib.metadata.version(name) for name in ('numpy','scipy','pytest','matplotlib','threadpoolctl')}},
        research_decisions={'implementation':'SUPPORTED_FOR_CONTROLLED_INTEGRATION','anchor':'EXPERIMENTAL_ONLY_DATASET_DEPENDENT','adaptive':'EVALUATE_WITH_FROZEN_CONTRASTS; no noninferiority claim','PACE':'IMPLEMENTED_AND_VERIFIED_F5_ADAPTATION; no paper reproduction','SAGE':'IMPLEMENTED_PARTIALLY_AND_BLOCKED_FOR_F6','dashboard':'SANITIZED_EXPLORATORY_DATA_PREPARED','live':'NOT_VALIDATED_NO_DEPLOYMENT'},
        outputs={p.relative_to(ROOT).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in OUT.rglob('*') if p.is_file()})
    dump(OUT/'manifest.json',manifest)
    print('F6_EVALUATED',len(metrics),len(stats),'seconds',manifest['elapsed_seconds'],flush=True)


def final_report(temp: Path) -> None:
    """Consolidate derived stop definitions and report; never rerun the policy."""
    metrics=[]
    for raw in helpers.csv_rows(OUT/'metrics.csv'):
        row={key:(None if value=='' else value) for key,value in raw.items()}
        for key,value in list(row.items()):
            if value is not None and key not in ('dataset','split','method','timing_scope','gpu_latency_status'):
                row[key]=True if value=='True' else False if value=='False' else float(value)
        metrics.append(row)
    with np.load(OUT/'query_results.npz',allow_pickle=False) as z:
        datasets={d:{key.split('__',1)[1]:z[key] for key in z.files if key.startswith(d+'__')} for d in ('scifact','fiqa')}
    # Stable-at-cap has precedence in the frozen controller. It is a stability
    # stop, but is not an early stop and saves no work relative to that cap.
    for row in metrics:
        name=row['method'];data=datasets[row['dataset']];mi=METHODS.index(name)
        if '_agentic_' in name or name.startswith('auto_pool_'):
            cap=int(name.rsplit('_',1)[1]);depth=data['logical_pairs'][:,mi];reason=data['stop_reason'][:,mi]
            row.update(early_stop_rate=float(np.mean((reason=='AUTO_STABLE_RANKING')&(depth<cap))),
                stability_stop_rate=float(np.mean(reason=='AUTO_STABLE_RANKING')),
                budget_exhaustion_rate=float(np.mean(depth==cap)),
                budget_stop_reason_rate=float(np.mean(reason=='LOGICAL_BUDGET_EXHAUSTED')))
        row['timer_resolution_ms']=(time.get_clock_info('monotonic').resolution*1000 if row['timing_scope']=='F6_CPU_cache_replay'
            else time.get_clock_info('perf_counter').resolution*1000 if row['timing_scope']=='historical_F5_CPU' else None)
    helpers.write_csv(OUT/'metrics.csv',metrics);dashboard(metrics)
    stats=[]
    for raw in helpers.csv_rows(OUT/'statistical_results.csv'):
        row=dict(raw)
        for key in ('difference','ci95_low','ci95_high','raw_p','holm_p','wins','ties','losses'):
            row[key]=float(row[key])
        stats.append(row)
    manifest=read(OUT/'manifest.json')
    static_names={f'{s}_{k}' for s in ('prefix','anchor','pace') for k in (10,20,50)}|{'skip','full_100'}
    decisions={}
    for dataset in datasets:
        rows=[r for r in metrics if r['dataset']==dataset]
        adaptive=[r for r in rows if '_agentic_' in r['method']]
        dominance={r['method']:[s['method'] for s in rows if s['method'] in static_names
            and s['ndcg_at_10']>=r['ndcg_at_10'] and s['logical_pairs']<=r['logical_pairs']
            and (s['ndcg_at_10']>r['ndcg_at_10'] or s['logical_pairs']<r['logical_pairs'])] for r in adaptive}
        decisions[dataset]={'static_dominance_of_adaptive':dominance,
            'supported_B_equal_cap':[r['left'] for r in stats if r['dataset']==dataset and r['contrast']=='B_equal_maximum_cap' and r['difference']>=.005 and r['ci95_low']>0 and r['holm_p']<.05],
            'interpretation':'Exploratory equal-cap selection effect; not equal realized work or independent confirmation',
            'quality_preservation':'NOT_ESTABLISHED_NO_JUSTIFIED_NONINFERIORITY_MARGIN',
            'adaptive_over_fixed_anchor':'No deployable benefit follows from matched-depth identity; assess static dominance and secondary equal-cap contrasts separately'}
    manifest['research_decisions'].update(datasets=decisions,adaptive='EXPERIMENTAL_ONLY_NO_QUALITY_PRESERVATION_CLAIM',
        combined='EXPERIMENTAL_ONLY; equal-cap B does not isolate an adaptive gain over fixed Anchor')
    manifest['independent_conclusions']={
        'anchor_correctness':'SUPPORTED_FOR_CONTROLLED_INTEGRATION; 1986 fixed selections, nested incremental ordering, no leakage/duplicate/budget/trace failures',
        'anchor_value':'EXPERIMENTAL_ONLY; FiQA fixed10 supported under Holm12; SciFact improvement INCONCLUSIVE; no novelty/universal superiority',
        'adaptive_budget':'DOMINATED_BY_STATIC_BASELINE at caps50/100 on both cohorts; cap20 IDENTICAL_TO_FIXED20; no quality-preservation claim',
        'anchor_plus_agentic':'NO_SUPPORTED_INCREMENTAL_BENEFIT; no B contrast passes frozen practical/statistical rule; fixed20 point-dominates cap50/100',
        'PACE':'IMPLEMENTED_AND_VERIFIED as research adaptation through verified F5 selections; not faithful paper or live reproduction',
        'SAGE':'IMPLEMENTED_PARTIALLY; BLOCKED_BY_RESOURCES_AND_VALIDATED_SLO_PROTOCOL',
        'dashboard':'SUPPORTED_LOCAL_SANITIZED_EXPLORATORY_AGGREGATES; visual redesign reserved for F7',
        'live_deployment':'NOT_VALIDATED; no new physical model/provider/cloud execution or deployment'}
    manifest['runtime']['clocks']={name:vars(time.get_clock_info(name)) for name in ('monotonic','perf_counter')}
    manifest['timing_limitations']='F6 inherits existing engine GetTickCount64 monotonic timer (15.625ms resolution). Single fixed-order replay does not separate cold-page/import/order effects; first Anchor10 and subsequent paths are not counterbalanced. Zero quantiles mean below coarse resolution; CPU numbers are not a fair kernel speed ranking, GPU latency or production SLO estimate. F5 PACE uses separate high-resolution historical timing.'
    manifest['stop_rate_definition']={'early_stop_rate':'AUTO_STABLE_RANKING AND depth < cap',
        'stability_stop_rate':'AUTO_STABLE_RANKING, including at-cap ties',
        'budget_exhaustion_rate':'depth == cap, regardless of stable/budget reason precedence',
        'budget_stop_reason_rate':'LOGICAL_BUDGET_EXHAUSTED reason only',
        'correction':'Derived rate-label correction only; no selections, stopping, outcomes, statistical rules or thresholds changed'}
    manifest['executed_source_archive']={'path':'results/improvement_3/f6/provenance_sources.zip',
        'prefix':'executed_f6/','hashes':read(temp/'executed_source_hashes.json'),
        'later_changes':'Trace source-commit/selector identity metadata and reporting only; frozen controller and selector semantics unchanged. Exact executed version retained for reproducibility.'}
    table=f5_complete.table
    text="""# F6 — Tích hợp agentic có kiểm soát và dọn Improvement 3

**Kết luận:** tích hợp đúng nhưng không thiết lập lợi ích bổ sung của Agentic Anchor. Fixed Anchor-20 trên FiQA đạt nDCG .391185/20 pairs, cao hơn Agentic cap50 (.383948/44.98 pairs) và cap100 (.382276/51.86 pairs). SciFact Fixed Prefix-20 đạt .754349/20 pairs, cao hơn Agentic Anchor cap50 (.746250/41.728 pairs) và cap100 (.745190/47.346 pairs). Các operating point adaptive50/100 bị static baseline chi phối theo point estimates. Cap20 adaptive bằng fixed20 theo construction. Không B contrast nào đạt quy tắc hỗ trợ đã đóng băng.

FiQA Fixed Anchor-10 tiếp tục có giá trị thăm dò: delta +.026966 so Prefix10, CI95% [.016571,.038087], Holm12=.001200. Anchor20 có p Holm12=.059394 trong F6, khác family4 của F5 (.016198); không nới family/alpha hậu nghiệm. Secondary FiQA Agentic Anchor100 hơn Full100 +.008888 (CI [.004783,.013139], Holm18=.001800), nhưng vẫn kém Fixed Anchor20 và dùng nhiều pairs hơn. Không biến so sánh thuận lợi với Full100 thành claim lợi ích adaptive.

F6 là kiểm tra kỹ thuật và replay thăm dò có kiểm soát trên cohort đã được dùng ở F5: SciFact VALIDATION 162 truy vấn và FiQA DEV 500 truy vấn. Không phải xác nhận độc lập, đánh giá TEST hay bằng chứng production. Tách biệt thành công tích hợp với ưu thế khoa học. Không huấn luyện, không truy hồi/embedding/CE inference mới, không gọi nhà cung cấp, Kaggle hoặc Modal; không deploy/commit/push.

## Thiết kế đóng băng và quy tắc diễn giải

`config.json` được đóng băng trước outcome F6; SHA256 `e6ece7a1d21862c417495991e4f61b0078500eae90bf62c974103712c5a4bc91`. Fixed K=10/20/50; adaptive cap=20/50/100. Primary A: Anchor−Prefix tại cùng K (6); primary B: Anchor Agentic−Prefix Agentic tại cùng cap (6). Holm chung 12. Secondary: adaptive−fixed cùng cap (12) và tương tác selection×budget (6), Holm chung 18. nDCG@10 chính; Recall@10/MRR@10 phụ. Bootstrap paired và sign-randomization 10.000 lần, seed5401, p có +1, CI percentile95%, alpha=.05, điểm khác biệt thực tiễn .005. Không có margin noninferiority được biện minh; nonsignificance không chứng minh bảo toàn chất lượng. A tái sử dụng bằng chứng F5 trên cùng cohort; p Holm F6 có family12, không thay đổi p Holm family4 lịch sử của F5.

Matched-work theo từng truy vấn là kiểm tra cùng ID/cùng CE score phải có cùng ranking, không phải chính sách triển khai hay bằng chứng adaptive tăng chất lượng. Không có matched-mean policy khả thi được đóng băng trước đó; không nội suy/chọn K sau khi nhìn kết quả. Cùng cap, cùng realized work, cùng mean work, cùng latency và cùng tiền là các điều kiện khác nhau.

## Audit baseline và ranh giới đóng góp

- **PACE-EF: IMPLEMENTED_AND_VERIFIED, research-only adaptation.** [evidence_frontload](../../../../src/baselines/pace_ef.py:60), `marginal_contribution`:48, `evidence_coverage`:35; [pace_order](../../../../src/evaluation/phase2_inputs.py:49). Greedy lexical coverage `F(S)=sum_t IDF(t) max_{i in S} rho_i BM25_i(t)`, rho min-max RRF với epsilon1e-8, cập nhật maxima sau mỗi chọn, tie tolerance1e-12 rồi RRF/ID. Cần query tokens, title+text, corpus IDF/avgdl (k1=1.5,b=.75); không cần cosine ứng viên. Full greedy ordering rồi lấy K. Tái sử dụng selections/metrics F5 đã kiểm chứng tại K10/20/50 cho cả hai cohort; không dựng lại BM25 index hay tính lại PACE. Chưa có adapter live PACE chuẩn hóa telemetry trong API; khả dụng ở Dashboard bằng aggregate F6. Khác PACE gốc: BM25 thay SPLADE, không soft-anchor relevance refinement hoặc pressure-adaptive budgeting; không gọi là tái lập paper.
- **SAGE-adapted: IMPLEMENTED_PARTIALLY; BLOCKED_BY_RESOURCES cho F6.** [select_budget](../../../../src/baselines/sage_slo.py:46), `select_sage_slo`:51, `model_logits`:69; [build_model/main](../../../../experiments/run_sage_slo.py:20). Có RandomForest budget-classification trên features retrieval, temperature/budget-bias rồi lấy Prefix; không phải chỉ tên trong tài liệu. `results/phase2/09_sage_slo/sage_slo_sanity.json` ghi sanity trên 162 VALIDATION, T=1, lambda0 cho mean K10; không phải operating point matched-budget cuối cùng. Thiếu mô hình SLO đã được chấp nhận/đủ provenance tương thích F6, latency estimator/deadline action model, queue/resource telemetry và giao thức hiệu chỉnh. Không load model pickle, không train, không bịa SAGE bằng threshold, không tạo metric F6 giả. Fixed-K SAGE chỉ trùng Prefix, không thêm baseline độc lập. Trạng thái unavailable được đưa vào registry/Dashboard kèm lý do.
- **Anchor: adapted deterministic selector của dự án, không có claim novelty.** [canonical order](../../../../improvement/pooladapt_router/src/strategies.py:26), nhánh Anchor:44. Ép các source-leading BM25/Dense anchors (dedup, sort RRF/ID); `score=.5*minmax(RRF)+.5*mean(clip(cosine_to_anchors,0,1))`; anchors trước, phần còn lại giảm score rồi RRF/ID. Chọn prefix K của một ordering duy nhất nên nested. Không có cập nhật coverage/diversity theo S, không học trọng số, không chọn ablation Dense-only hậu nghiệm. Adapter dùng đúng canonical implementation và float64 re-L2+cosine NxN như F5; chưa tối ưu sang Nx2. Missing source rank dùng fallback RRF đầu tiên đúng F5; không coi đó là anchor thực sự bị tìm lại ngoài pool.
- **Coverage** trong Router là weighted facility-location greedy, khác static Anchor và lexical PACE-EF; không cần thêm lại vào 2×2 chính F6. **S0/S1** giữ fixed Prefix/Full; **S3** giữ luồng cũ, UNKNOWN có thể dùng hết cap; **S2/S4** vẫn disabled. **AUTO_STABILITY** là controller chính tái dùng; **AUTO Pool-aware** là comparator lịch sử (overlap TRAIN threshold .17647058823529413, một/hai stable transitions), không đổi thành chính sách mới.
- Attribution: Retrieval-Router cung cấp bối cảnh nghiên cứu multi-arm/offline quality-cost learning cho các phase Router cũ; không có Qwen/LoRA/training Router trong F6. PACE cung cấp evidence-frontloading/coverage framing; SAGE cung cấp feature-conditioned budget/SLO framing cho baseline cũ. PoolAdapt gốc: module selector trước CE và kiến trúc RAG phân tầng; Improvement3: state machine, ledger/cache/evidence/API. F6 đóng góp tích hợp có kiểm soát, adapter canonical, sequential revelation và đánh giá 2×2; không phải thuật toán Anchor mới, không phải LLM planning. Xem audit F5 [anchor_mechanism_audit.md](../../../../improvement/pooladapt_router/docs/anchor_mechanism_audit.md) để đối chiếu paper và giới hạn nguồn.

## Tài nguyên tái dùng và provenance

SciFact: pool100×162, 16.200 CE mappings; corpus embeddings 5.183×384. FiQA: pool100×500 từ ZIP F5, 50.000 CE scores; corpus embeddings 57.638×384; 500 query embeddings có sẵn được kiểm tra nhưng selector không cần đọc semantic query vector. FiQA TRAIN5500/550000 chỉ là inventory nguồn có sẵn, không cần nạp vào F6. F5 frozen IDs, ZIP checksum/CRC, checkpoint read-only, manifests, corpus/order/model/preprocessing, finite/unit vectors và alignment CE đều được kiểm lại. Không trộn cache hai dataset, không giả định CPU/GPU bitwise-equivalent; SciFact CE historical observed digest không phải checksum gốc được ký. CE raw logits/tie-order theo F5; nDCG dùng linear gain. Full100 là reference, không phải quality oracle.

SciFact AUTO dùng overlap nguồn lịch sử. 500/500 pool FiQA chứa đủ source Top20 BM25 và Dense nên overlap Top20 chính xác có thể khôi phục; không dùng retained-overlap xấp xỉ thay full-source overlap. Full source Top100 lists không được export nên không tái xác minh raw retrieval. Model/preprocessing/provenance chi tiết ở manifest F5 được tham chiếu/hash trong manifest F6; không xem telemetry GPU từng batch là đã đo. SciFact VALIDATION đã có lịch sử exposure; FiQA DEV được dùng ở F5, nên F6 cả hai đều exploratory.

## Luồng quyết định và tính đúng kỹ thuật

Một lần retrieve pool → kiểm tra ranks/IDs/schema → tính Anchor ordering một lần từ corpus vectors có sẵn → chọn 10 ID chưa score → charge budget và lookup đúng score đã chọn → cập nhật ranking → gọi **cùng** `AutoStoppingPolicy(stability_only=True)` → dừng sau một Top10 transition không đổi hoặc đúng boundary/cap. Minimum stop do stability là depth20, initial/block10, không thêm threshold. Trước khi chọn, `HistoricalScores.SelectedOnly.get` cấm đọc score tương lai; preview chỉ trả số attempt=0 vì đã xác minh coverage cache. Không có qrels/CE score trong selector; evaluator qrels chỉ nhận ranking kết quả. Những ID đã score không bị dispatch lần nữa. `query_results.npz` giữ selected indices, round ends, stable counts, stop reasons, ranking indices, logical/unique/physical/cache-hit ledgers và semantic trace digest.

UNKNOWN vẫn dẫn tới abstention và không gọi generator. Ranking stability không phải factual sufficiency. Tất cả backend trials tại benchmark đều abstain đúng thiết kế; chất lượng ở đây là retrieval ranking, không phải chất lượng answer. HMAC/request IDs khiến trace digest không tái lập bitwise; selections, round boundaries, reasons và metrics phải tái lập. Phiên bản code thực thi trước bổ sung trace identity/report metadata được giữ trong `provenance_sources.zip:executed_f6/`, cùng checksum. Metadata cuối sửa source commit/selector identity cho API mới; không đổi selector, controller, outcomes hoặc ngưỡng.

## Kết quả số theo dataset

`logical_pairs` là mean công việc logic; physical attempts=0 trong replay. `early_stop_rate` chỉ tính stable **trước cap**; `stability_stop_rate` gồm stable ngay tại cap. `budget_exhaustion_rate` là depth==cap, khác stop-reason budget vì controller kiểm tra stability trước budget. PACE là F5 cache-reference, không chạy lại engine và không có abstention/round telemetry mới.

"""
    for dataset in datasets:
        rows=[r for r in metrics if r['dataset']==dataset]
        text+='### '+dataset.upper()+(' VALIDATION (162)' if dataset=='scifact' else ' DEV (500)')+'\n\n'
        text+=table(rows,['method','ndcg_at_10','recall_at_10','mrr_at_10','logical_pairs','rounds','early_stop_rate','budget_exhaustion_rate','pareto'])+'\n'
    text+='## Kiểm định paired và ý nghĩa thực tiễn\n\n'
    text+=table([r for r in stats if r['family']=='primary'],['dataset','contrast','left','right','difference','ci95_low','ci95_high','holm_p','wins','ties','losses'])+'\n'
    text+='Secondary equal-cap và tương tác (không phải matched realized work):\n\n'
    text+=table([r for r in stats if r['family']=='secondary'],['dataset','contrast','left','right','difference','ci95_low','ci95_high','holm_p'])+'\n'
    text+='## Công việc, overhead, reliability và failure cases\n\n'
    text+=table([r for r in metrics if r['method'] in ('prefix_20','anchor_20','prefix_agentic_100','anchor_agentic_100','pace_20')],['dataset','method','logical_pairs','selection_mean_ms','selection_p50_ms','selection_p95_ms','policy_mean_ms','policy_p50_ms','policy_p95_ms','timing_scope'])+'\n'
    text+='CPU selector/policy wall time dùng một BLAS thread; không phải GPU/online/E2E latency. PACE timing giữ nhãn historical_F5_CPU và khác thời điểm/method; không dùng để suy ra speedup production. CE-attempts/successful physical pairs mới bằng0, cache hits bằng logical pairs ở các method dùng CE. GPU latency và actual money: NOT_MEASURED. Không đủ dữ liệu kết luận overhead tương xứng với CE tiết kiệm; không suy ra USD từ pair reduction. Không có lỗi budget/selection/trace/missing-ranking/duplicate-dispatch trên cohort hoàn chỉnh. Edge cases thất bại có kiểm soát được test riêng; không được tính là lỗi benchmark.\n\n'
    text+='**Giới hạn timer quan trọng:** engine hiện hữu dùng `time.monotonic/GetTickCount64`, resolution 15.625 ms trên máy này. Vì vậy P50/mean có lượng tử hóa và số0 không có nghĩa là không tốn thời gian. Replay theo thứ tự cố định có thể chịu cold pages/import và hiệu ứng thứ tự ở nhánh Anchor10 đầu tiên; các thành phần này chưa được tách hoặc cân bằng. Ví dụ mean selection FiQA Anchor10 153.788 ms và Anchor20 10.324 ms không phải bằng chứng K10 chậm hơn K20 về thuật toán. Các timing F6 chỉ là wall time thăm dò; không dùng xếp hạng kernel hoặc đặt SLO. F5 PACE dùng counter độ phân giải cao ở thời điểm khác. Cần profile prewarmed/counterbalanced với perf_counter trong giao thức engineering riêng; không đổi hay chạy lại outcome F6 để có số đẹp hơn.\n\n'
    text+='**Boundary API:** replay F6 dùng10 rounds/24 actions để hỗ trợ cap100; server defaults hiện hữu vẫn5 rounds/20 actions. API có thể dừng vì round/action limit trước cap100 nếu owner chưa cấu hình controller limits phù hợp. Không tự nâng server caps, không coi limit client là quyền vượt giới hạn server.\n\n'
    failures=[]
    for dataset,data in datasets.items():
        left=METHODS.index('anchor_agentic_100');right=METHODS.index('prefix_agentic_100')
        delta=data['metrics'][:,left,0]-data['metrics'][:,right,0]
        for i in np.argsort(delta)[:3]:
            failures.append(dict(dataset=dataset,query_id=str(data['query_ids'][i]),anchor_depth=int(data['logical_pairs'][i,left]),prefix_depth=int(data['logical_pairs'][i,right]),ndcg_delta=float(delta[i])))
    text+=table(failures,['dataset','query_id','anchor_depth','prefix_depth','ndcg_delta'])+'\nCác ca delta âm chỉ minh họa thất bại, không dùng tìm rule hay gán nguyên nhân. Khác selection và realized budget cùng thay đổi; cần ablation/thiết kế mới để kết luận cơ chế nhân quả.\n\n'
    text+='## Quyết định độc lập và giới hạn\n\n'
    for dataset,decision in decisions.items():
        text+='- '+dataset+': B equal-cap đạt quy tắc hỗ trợ thăm dò tại '+(', '.join(decision['supported_B_equal_cap']) or 'không operating point nào')+'. Static dominance của adaptive: `'+json.dumps(decision['static_dominance_of_adaptive'],ensure_ascii=False)+'`. Đây là dominance theo point estimates, không phải kiểm định stochastic dominance.\n'
    text+='''
- Correctness Anchor: SUPPORTED_FOR_CONTROLLED_INTEGRATION nếu toàn bộ parity/ledger/trace/tests trong manifest PASS. Value FiQA/SciFact vẫn dataset-dependent; không nâng thành ưu thế phổ quát hoặc claim novelty.
- Adaptive budgeting: EXPERIMENTAL_ONLY. B kiểm tra Anchor trong cùng controller/cap; không tự chứng minh controller tốt hơn Fixed Anchor. Tương tác và secondary phải đọc cùng realized cost. Không có quality-preservation criterion được biện minh, nên không tuyên bố giảm work mà bảo toàn quality.
- Combination: matched-depth one-shot bằng incremental là consistency identity; không phải lợi ích chất lượng bổ sung của “agentic”. Point-dominated operating points ghi DOMINATED_BY_STATIC_BASELINE ở phần dominance; không ép kết luận dương.
- PACE: ready làm adapted research baseline qua cache đã kiểm chứng; live API chưa được validate. SAGE: unavailable có lý do, không fabricated metrics.
- Dashboard: sẵn dữ liệu aggregate local đã sanitize, gắn cohort/split/exploratory; chưa deploy hoặc tái thiết kế thị giác. Live inference/deployment: NOT_VALIDATED. Giữ mặc định hiện hữu (engine S0, API S3, UI AUTO); không đưa Anchor/PoolAdapt Agentic thành default. S2/S4 không mở lại.

## Cleanup, kiểm chứng và tái lập

Phạm vi sửa/xóa chỉ `improvement/improvement_3/` và `results/improvement_3/`. Dọn đúng2252 tệp content/index npm-cache cũ (761.616.498 byte); không xóa node_modules, browsers, venv, model weights, corpus/embedding/CE cache, Kaggle archives, approval/provider ledgers hay lịch sử kết quả. Npm logs giữ lại; đường dẫn cache trong launcher vẫn hợp lệ vì npm tự tạo cache rỗng. Có1046 nhóm trùng exact trong source/metadata được inventory nhưng phần lớn là dependency/hardlinks; không coi chúng là rác. Không dedup dữ liệu opaque/TEST. Giữ2550 hard-link entries đã kiểm tra, không đếm chúng thành disk saving giả.

Consolidate `ReplayRetriever` sang `adapters/retrieval.CachedPoolRetriever`; alias import cũ giữ tương thích, bản untracked trước sửa được lưu recoverable kèm hash. Không xóa protocol/reports29docs lịch sử vì giữ unique evidence/hash references. README là entry point cập nhật; ba module mới gồm evaluator, maintenance utility và cohesive tests. Inventory trước/sau, từng đường dẫn đã xóa/hash/lý do, source hashes, versions, commands và checksum outputs trong manifest/archive; không tạo nhiều cleanup reports.

Backend regression sau cleanup:418 PASS. Frontend/TypeScript/lint/packaging/startup verification cuối được ghi trong manifest (không thay số test lịch sử). Network guard chặn transport trong backend tests; synthetic fixtures không phải dữ liệu TEST thật. Modal allowlist113 files được copy tạm và import trong thư mục cách ly thành công; không import/deploy app Modal hoặc gọi cloud. PowerShell startup scripts parse không lỗi; không chạy launcher vì launcher sẽ load/encode model, ngoài quyền F6. Cả cache/model directories lẫn F5/AG5.5 evidence được giữ; việc invalidating source hash do refactor được công khai và có bản code cũ trong archive, không viết lại immutable manifests.

Reproduce offline trong workspace cách ly có input đúng hash và thư mục F6 chỉ chứa config đóng băng: `.f4-env/Scripts/python.exe -B -m improvement.improvement_3.evaluation.f6 --temp <temporary-outside-repo>`. Lệnh từ chối ghi đè outcome đã tồn tại. Report/derived-rate consolidation: gọi `final_report(Path(<temp>))` sau replay, giữ `executed_source_hashes.json` ở temp. Sources đã thực thi nằm trong archive để kiểm tra version; source hiện tại giữ nguyên phép chọn/dừng và bổ sung metadata. Fold/model-training parameters: N/A, không có fit; seed dùng cho statistics. Model revisions/preprocessing/input hashes tham chiếu receipt F5, config Anchor và controller. CPU timing/HMAC không phải đại lượng bitwise reproducible.

## Đề nghị F7 và workload còn lại

F7 có thể cải thiện visual Dashboard, cách giải thích selection vs budget, cohort filters và unavailable states dựa trên dữ liệu aggregate đã chuẩn bị. Không lấy exploratory DEV/VALIDATION làm independent confirmation. Trước live/deploy cần kiểm tra riêng model-resident preprocessing, source package identity, request/cache isolation, cold/warm retrieval/selection/CE/trace latency, physical attempted/successful pairs, rollback và SLO. Smoke kỹ thuật tối thiểu đề xuất (chưa thực hiện/chưa phê duyệt): một fictional query mỗi corpus, query embedding tối đa2 và CE union tối đa200 nếu cần Full100 cho cả hai; reuse scores cho các chiến lược, provider0. Số này chỉ smoke chức năng, không đủ ước lượng P95 hay chứng minh quality/latency/SLO. Robustness/latency evaluation cần protocol/quota riêng. F6 không cần Kaggle mới, không mở TEST hoặc tự chạy GPU/Modal.
'''
    import xml.etree.ElementTree as ET
    backend_total=sum(int(s.get('tests','0')) for s in ET.parse(temp/'final-tests.xml').getroot().iter('testsuite'))
    text=text.replace('Backend regression sau cleanup:418 PASS',f'Backend regression sau cleanup:{backend_total} PASS')
    text=text.replace('../../../../','../../../')
    (OUT/'report_vi.md').write_text(text,encoding='utf-8')
    dump(OUT/'manifest.json',manifest)


def f76_sage_summary(rows: list[dict], replay: dict, inputs: dict) -> dict[str, Any]:
    """Project a frozen learned policy onto cached quality and held-out GPU trials.

    Full-cohort quality is calibrated simulation, never physical SLO compliance.
    Only the five disjoint held-out trials per dataset measure policy attainment.
    """
    from ..cloud.performance import collect_profile
    from ..adapters.sage import LatencyProfile, SLOConfig, SageSLOAdapter
    from src.baselines.sage_slo import BUDGET_GRID
    from collections import Counter
    import os
    source=os.environ['POOLADAPT_SOURCE_SHA256']
    from ..cloud.modal_app import SOURCE_SHA256, MANIFEST_SHA256, MANIFEST
    if source!=SOURCE_SHA256 or sha(MANIFEST)!=MANIFEST_SHA256:
        raise ValueError('CALIBRATION_EXPECTED_RUNTIME_NOT_VERIFIED')
    registration=MANIFEST.parent/'registration.json'
    manifest=read(MANIFEST)
    if sha(registration)!=manifest['files']['registration.json']['sha256']:
        raise ValueError('CALIBRATION_RESOURCE_IDENTITY_INVALID')
    specs={s['dataset']:s['ce_model'] for s in read(registration)['corpora']}
    expected={}
    for dataset,model in specs.items():
        expected[dataset]=dict(hardware='Tesla T4',model_id=model['model_id'],model_revision=model['revision'],
            weights_sha256=model['files']['model.safetensors'],
            preprocessing=json.dumps({'text':'original corpus text','files':model['files'],'max_length':512},sort_keys=True),
            batch_size='8',concurrency='1',dataset=dataset,source_revision=source,platform='modal-main',
            runtime=json.dumps({'torch':'2.7.1','transformers':'4.57.3','sentence-transformers':'5.1.2','numpy':'2.2.6'},sort_keys=True),
            precision='float32-tf32-disabled',execution_path='CrossEncoderAdapter.score/BoundedGPU',
            cache_condition='fresh-isolated-adapter-per-trial',cuda='12.6',
            timing_instrumentation='delegating-tokenizer-and-CUDA-forward-hooks')
    if any(r['dataset'] not in expected or r['identity']!=expected[r['dataset']] for r in rows):
        raise ValueError('CALIBRATION_RUNTIME_INCOMPATIBLE')
    if any(r['identity']['source_revision']!=source for r in rows):
        raise ValueError('MIXED_CALIBRATION_RUNTIME')
    profile=collect_profile(None,rows)
    profile.update(status='Calibrated — Experimental',
        slo_scope='Warm CE adapter stage with pre-reserved request allowance; excludes PostgreSQL admission/finalization, retrieval, generation, initialization and HTTP',
        limitations=['Five held-out development queries per dataset; no production tail guarantee.',
                     'Quality uses historical CE cache. Full-cohort SLO values are estimates, not physical compliance.',
                     'T=1 and lambda=0 fixed before outcomes; no quality-based threshold tuning.'])
    records=[];policy={}
    base=read(OUT/'dashboard_aggregates.json')
    for dataset,data in replay['datasets'].items():
        physical=profile['datasets'][dataset]
        latency=LatencyProfile(physical['identity'],{int(k):v['calibration']['p95'] for k,v in physical['points'].items()},
            {int(k):v['calibration']['n'] for k,v in physical['points'].items()},'F76 final-source physical samples')
        valid=latency.compatible(expected[dataset],False) and data['status']=='VERIFIED_CACHED_REPLAY'
        physical.update(status='Calibrated — Experimental' if valid else 'Insufficient Validation',
            reason='RECOVERED_TRAIN_CHECKPOINT; FIVE_HELD_OUT_ONLY' if valid else 'PROFILE_OR_FEATURE_PARITY_INCOMPATIBLE')
        if not valid:profile['status']='Insufficient Validation';continue
        lookup={q:i for i,q in enumerate(data['query_ids'])}
        quality=np.asarray(data['prefix_quality_by_k'])
        policy[dataset]={}
        for slo in (250,500,1000):
            adapter=SageSLOAdapter(SLOConfig(slo,25,1,0),latency,expected[dataset])
            decisions=[adapter.decide(logits,elapsed_ms=0.,deadline_remaining_ms=float(slo),logical_remaining=100,attempts_remaining=100,pool_size=100) for logits in data['logits']]
            held=[]
            for index in range(20,25):
                q=inputs[dataset][index]['id'];decision=decisions[lookup[q]]
                trial=next((r for r in rows if r['dataset']==dataset and r['sample']==index and r['k']==decision.budget),None)
                held.append((decision,trial))
            observed=[r['stage_ms'] for d,r in held if r is not None]
            errors=[abs(r['stage_ms']-latency.ce_p95_ms[d.budget]) for d,r in held if r is not None]
            distribution=dict(Counter(str(d.budget) for d,r in held))
            physical['scenarios'][str(slo)].update(held_out_n=5,
                attainment=sum(r is not None and r['stage_ms']+25<=slo for d,r in held)/5,
                prediction_mae_ms=float(np.mean(errors)) if errors else None,
                selected_k_distribution=distribution,fallback_rate=sum(d.budget==0 for d,r in held)/5,
                decision_reason='RECOVERED_SAGE_ON_HELD_OUT_PHYSICAL_MEASUREMENTS')
            policy[dataset][str(slo)]={'full_cohort_selected_k':dict(Counter(str(d.budget) for d in decisions)),
                'full_cohort_n':len(decisions),'full_cohort_slo_physical_compliance':None,
                'held_out_observed_stage_ms':observed,'held_out_n':5}
            if slo!=500:continue
            for cap in (10,20,50,100):
                choices=[adapter.decide(logits,elapsed_ms=0.,deadline_remaining_ms=500.,logical_remaining=cap,attempts_remaining=cap,pool_size=100).budget for logits in data['logits']]
                # Zero-CE fallback has zero reranked-prefix quality here; it is
                # an abstention, never counted as successful neural SLO service.
                metrics=np.asarray([quality[i,BUDGET_GRID.index(k)] if k else [0.,0.,0.] for i,k in enumerate(choices)])
                reference=next(r for r in base if r['dataset']==dataset and r['method']=='prefix_10')
                records.append({**reference,'id':f'f76-{dataset}-sage_500_{cap}','method':f'sage_500_{cap}',
                    'display_name':f'SAGE-adapted / cap {cap} / 500 ms simulation','budget':cap,
                    'quality':dict(zip(('nDCG@10','Recall@10','MRR@10'),metrics.mean(axis=0).tolist())),
                    'cost':{'logical_pairs':float(np.mean(choices)),'actual_attempts':None,'end_to_end_ms':None,
                            'estimated_reranking_ms':float(np.mean([latency.ce_p95_ms[k] if k else 0 for k in choices]))},
                    'budget_utilization':float(np.mean(choices))/cap,
                    'provenance':{'artifact_id':'results/phase2/checkpoints/sage_slo.pkl','sha256':replay['checkpoint_sha256'],
                        'source_commit':'69abd54','approval_status':'exploratory_authorized'},'frontier':{}})
    return {'source_revision':source,'calibration':profile,'items':records,
            'policy':{'checkpoint_sha256':replay['checkpoint_sha256'],'temperature':1,'budget_bias_lambda':0,
                      'datasets':policy,'quality_mode':'Calibrated cached simulation on the exact F6 comparison cohorts; not a new F6 run or statistical superiority claim'}}


def f76_sage_replay(temp: Path) -> dict[str, Any]:
    """Recover frozen learned preferences and cached prefix quality, without fitting.

    The canonical checkpoint was independently reproduced byte-for-byte from
    the original 647 TRAIN rows before this loader was authorized. FiQA features
    use cached query embeddings and CPU retrieval only; exact retained source
    rank parity is mandatory before projecting the original 13 features.
    No outcomes influence preferences, SLO parameters or latency calibration.
    """
    import csv
    from src.pooladapt.checkpoints import load_checkpoint
    from src.baselines.sage_slo import model_logits, BUDGET_GRID
    from experiments.run_sage_slo import FEATURES
    from src.evaluation.phase2_inputs import frozen_features
    from src.retrieval.bm25 import BM25Retriever
    from improvement.pooladapt_router.fiqa.cohort import extract_queries
    checkpoint = ROOT/'results/phase2/checkpoints/sage_slo.pkl'
    if sha(checkpoint) != 'b8bb00aa12b649348e5fa300581dee6d3082759692f70000bc0d48a1d116690d':
        raise ValueError('SAGE_CHECKPOINT_PROVENANCE_CHANGED')
    model = load_checkpoint(checkpoint, expected_name='SAGE-SLO')
    inputs,provenance = verified_inputs(temp)
    output = {'checkpoint_sha256':sha(checkpoint),'temperature':1.0,'lambda':0.0,
              'provenance':provenance,'test_outcomes_or_qrels_accessed':False,'datasets':{}}
    def table(path: Path) -> dict:
        with path.open(encoding='utf-8-sig',newline='') as handle:
            return {r['query_id']:r for r in csv.DictReader(handle)}
    folder=ROOT/'results/phase2/01_candidate_logging'
    sf_pool,sf_query=table(folder/'pool_features.csv'),table(folder/'query_features.csv')
    for dataset in ('scifact','fiqa'):
        old=inputs['old'][dataset];ids=old['query_ids'].tolist()
        logits=[];all_pools=[];scores=[];mismatch=0
        if dataset=='scifact':
            pools=ca.load_pools(ids);values=helpers.validation_scores(ids,pools)
        else:
            corpus={}
            with (ROOT/'data/fiqa/corpus.jsonl').open(encoding='utf-8') as handle:
                for line in handle:
                    row=json.loads(line);corpus[row['_id']]=row
            bm25=BM25Retriever(corpus)
            cache_dir=ROOT/'results/cross_domain/fiqa_cache_complete/cache'
            documents=read(cache_dir/'document_ids.json')
            vectors=np.load(cache_dir/'embeddings.npy',mmap_mode='r',allow_pickle=False)
            queries={r['query_id']:r['query'] for r in extract_queries(ROOT/'data/fiqa/queries.jsonl',ids)}
        for qi,q in enumerate(ids):
            if dataset=='scifact':
                merged={**sf_pool[q],**sf_query[q]}
                features={name:float(merged[name]) if merged.get(name,'') else np.nan for name in FEATURES}
                pids=[c.doc_id for c in pools[q]];ce=values[q]
            else:
                record=inputs['fiqa_cache'][q];pool=record['pool'];pids=[r['id'] for r in pool]
                sparse=bm25.retrieve(queries[q],100)
                with threadpool_limits(limits=2):
                    dense_scores=vectors@np.asarray(record['embedding'],dtype=np.float32)
                threshold=np.partition(dense_scores,-100)[-100]
                top=sorted(np.flatnonzero(dense_scores>=threshold),key=lambda i:(-float(dense_scores[i]),documents[i]))[:100]
                dense=[dict(id=documents[i],rank=r+1,score=float(dense_scores[i])) for r,i in enumerate(top)]
                for name,source in (('bm25',sparse),('dense',dense)):
                    ranks={r['id']:r['rank'] for r in source}
                    mismatch+=sum(r.get(name+'_rank')!=ranks.get(r['id']) for r in pool)
                features=frozen_features(queries[q],pool,sparse,dense,corpus,bm25)
                ce={d:float(v) for d,v in zip(pids,record['scores'])}
            if pids!=old['pool_doc_ids'][qi].tolist():raise ValueError('SAGE_POOL_PARITY_FAILED')
            logits.append(model_logits(model,features,FEATURES).tolist())
            all_pools.append(pids);scores.append(ce)
            if qi%100==0:print(json.dumps({'sage_replay_dataset':dataset,'completed':qi,'physical_ce':0}),flush=True)
        if mismatch:
            output['datasets'][dataset]={'status':'SOURCE_RANK_PARITY_FAILED','mismatched_fields':mismatch,
                'reason':'CPU reconstruction differs from original GPU source ranks; no surrogate features or quality point published'}
            continue
        # Outcomes are consumed only after all immutable learned preferences exist.
        judgments=helpers.judgments(dataset,ids)
        quality=[]
        for q,pids,ce in zip(ids,all_pools,scores):
            quality.append([frozen.metrics(frozen.reconstruct(pids,pids[:k],ce)[:10],judgments[q]).tolist() for k in BUDGET_GRID])
        output['datasets'][dataset]={'status':'VERIFIED_CACHED_REPLAY','query_ids':ids,'logits':logits,
            'prefix_quality_by_k':quality,'source_rank_mismatches':mismatch,'physical_ce':0}
        if dataset=='fiqa':del bm25,corpus,vectors
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--temp',type=Path,required=True);args=parser.parse_args()
    args.temp.mkdir(parents=True,exist_ok=True);run(args.temp)
