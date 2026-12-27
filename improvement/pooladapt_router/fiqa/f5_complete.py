"""Complete frozen F5 from verified downloaded caches; no inference or training.

All original F5 evidence remains immutable; consolidated results live in final/.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import tempfile
import time
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

from improvement.pooladapt_router.fiqa import f5 as c, f5_analysis as a, f5_kaggle as k
from improvement.pooladapt_router.fiqa.common import atomic, csv_rows, identity, read, require, sha
from improvement.pooladapt_router.src import cache_adapter as ca
from improvement.pooladapt_router.src.router_statistics import holm

FINAL=c.OUT/'final'


def records(path: Path) -> Iterator[dict]:
    """Yield one bounded original cache record at a time."""
    with zipfile.ZipFile(path) as z:
        with z.open('cache.jsonl') as stream:
            for line in stream:
                require(len(line)<1024**2,'Oversized record')
                yield json.loads(line)


def verify(temp: Path) -> tuple[dict,dict]:
    """Reuse the existing importer, plus read-only checkpoint and dtype checks."""
    frozen=c.check_freeze();folder=c.OUT/'kaggle_output';archive=folder/'f5_dev_output.zip'
    checksum=read(folder/'f5_dev_output.sha256.json')
    require(archive.stat().st_size==checksum['bytes'],'Archive byte count')
    with tempfile.TemporaryDirectory(prefix='f5_verify_',dir=temp) as validation_dir:
        receipt=k.import_output(archive,checksum['archive_sha256'],Path(validation_dir)/'verified')
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None,'ZIP CRC failure');meta=json.loads(z.read('manifest.json'))
    scope=read(c.OUT/'kaggle/input_upload/scope_manifest.json');config=scope['backend_config']
    cache={};fp32=True
    for row in records(archive):
        q=row['query_id'];require(q not in cache,'Duplicate query')
        for values in (row['embedding'],row['scores']):
            arr=np.asarray(values,dtype=np.float64)
            fp32=fp32 and np.array_equal(arr,arr.astype(np.float32).astype(np.float64))
        for i,doc in enumerate(row['pool']):
            require(doc['rank']==i+1,'Explicit RRF rank mismatch')
            for field in ('bm25_score','dense_score'):
                require(doc[field] is None or np.isfinite(doc[field]),'Nonfinite retrieval score')
        cache[q]=row
    require(list(cache)==sorted(scope['query_ids']),'Export must follow its declared SQLite ORDER BY qid')
    require(fp32,'Downloaded values not exact FP32 round trips')
    checkpoint=folder/'checkpoint.sqlite3';checkpoint_info={'present':checkpoint.exists()}
    if checkpoint.exists():
        con=sqlite3.connect(checkpoint.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
        try:
            require(con.execute('PRAGMA integrity_check').fetchall()==[('ok',)],'SQLite integrity')
            require(con.execute('SELECT contract FROM metadata').fetchall()==[(scope['contract_sha256'],)],'Checkpoint contract')
            ids=[r[0] for r in con.execute('SELECT qid FROM records ORDER BY qid')]
            require(ids==list(cache),'Checkpoint query alignment')
            uncertain=con.execute('SELECT COUNT(*) FROM records WHERE inflight IS NOT NULL').fetchone()[0]
            require(uncertain==0,'Uncertain checkpoint neural work')
            for q,embedding,pool,scores,inflight in con.execute('SELECT * FROM records ORDER BY qid'):
                require(json.loads(embedding)==cache[q]['embedding'] and json.loads(pool)==cache[q]['pool'] and json.loads(scores)==cache[q]['scores'],'Checkpoint/final discrepancy '+q)
            checkpoint_info.update(sha256=sha(checkpoint),bytes=checkpoint.stat().st_size,matched_queries=len(ids),matched_ce_pairs=50000,uncertain_records=uncertain,integrity='ok')
        finally:con.close()
    corpus_dir=c.ROOT/'results/cross_domain/fiqa_cache_complete/cache'
    ids=read(corpus_dir/'document_ids.json')
    require(identity(ids)==config['document_order_sha256'] and len(ids)==len(set(ids))==57638,'Corpus document order')
    require(sha(corpus_dir/'embeddings.npy')==config['embeddings_sha256'],'Corpus embedding SHA')
    require(sha(c.ROOT/'data/fiqa/corpus.jsonl')==config['corpus_sha256'],'Corpus SHA')
    vectors=np.load(corpus_dir/'embeddings.npy',mmap_mode='r',allow_pickle=False)
    require(vectors.shape==(57638,384) and vectors.dtype==np.float32,'Corpus embedding schema')
    norm_error=0.
    for start in range(0,len(vectors),2048):
        block=vectors[start:start+2048];require(np.isfinite(block).all(),'Corpus embedding nonfinite')
        norm_error=max(norm_error,float(np.max(abs(np.linalg.norm(block,axis=1)-1))))
    require(norm_error<1e-5,'Corpus L2 normalization')
    receipt.update(zip_crc='PASSED',internal_manifest=meta,checkpoint=checkpoint_info,
        export_order='Lexicographic query ID, exact SQLite export order; reindexed to frozen numeric cohort for evaluation',
        corpus_documents=len(ids),corpus_vector_shape=list(vectors.shape),corpus_dtype='float32',max_corpus_norm_error=norm_error,
        numeric_payload_dtype='JSON has no dtype; all query/CE values roundtrip exactly through FP32, matching source backend',
        model_revisions=dict(dense=config['dense_revision'],ce=config['ce_revision']),
        model_verification='Downloaded contract matches SHA-bound private input, pinned snapshots and preprocessing; no independent GPU execution telemetry or binary inference verification in output',
        retrieval_verification='RRF/source ranks and scores/config checked on retained pool; full pre-fusion source lists not exported, so exact retrieval Top100 was not independently recomputed',
        queries=500,ce_pairs=50000,missing=0,duplicates=0,corrupt=0,uncertain=0,query_encodings_reported_max=500,
        batch_completeness='All500 records have100 CE scores; checkpoint has no inflight work. Per-batch GPU call/timing records were not exported.',
        test_scope='Exact frozen DEV query ID allowlist; no TEST query/qrel/outcome payload read',
        physical_work='50k unique completed score mappings; source permits at most50k pairs. Actual GPU call counters/timing unavailable, not fabricated.')
    return cache,receipt


def load_scifact() -> tuple[dict,dict]:
    """Independently replay saved selections against authorized existing CE/qrels."""
    with np.load(c.OUT/'per_query_outcomes.npz',allow_pickle=False) as z:data={key:z[key] for key in z.files}
    ids=data['query_ids'].tolist();names=data['methods'].tolist();pools=ca.load_pools(ids)
    ce=a.validation_scores(ids,pools);qrels=a.judgments('scifact',ids);v,mapping,_=ca.embeddings()
    count=0;max_error=0.
    for i,q in enumerate(ids):
        pids=[x.doc_id for x in pools[q]]
        u=np.asarray(v[[mapping[x] for x in pids]],dtype=np.float64);u/=np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-12)
        anchor=c.order(pools[q],'anchor',np.clip(u@u.T,0,1))
        for j,name in enumerate(names):
            values=[]
            for rr in data['selected_rrf_indices'][i,j]:
                if (rr<0).all():continue
                selected=[pids[x] for x in rr if x>=0]
                if name.startswith('anchor_'):require(selected==anchor[:len(selected)],'SciFact Anchor policy parity')
                ranked=pids if name=='skip' else c.reconstruct(pids,selected,ce[q])
                values.append(c.metrics(ranked,qrels[q]));count+=1
            error=float(np.max(abs(np.mean(values,axis=0)-data['metrics'][i,j])))
            max_error=max(max_error,error)
    require(max_error<1e-14,'Historical SciFact metric parity failed')
    return data,dict(queries=len(ids),ce_pairs=16200,rankings_reconstructed=count,max_metric_error=max_error,anchor_policy_parity=True)


def pool_profile(pool: list[c.Candidate]) -> np.ndarray:
    """Descriptive retained-pool features; never oracle/CE inputs to selection."""
    score=np.array([x.rrf_score for x in pool]);p=score/score.sum();ordered=np.sort(score)
    paired=np.array([(x.bm25_rank,x.dense_rank) for x in pool if x.bm25_rank is not None and x.dense_rank is not None])
    correlation=float(np.corrcoef(paired.T)[0,1]) if len(paired)>1 and np.std(paired,axis=0).min()>0 else np.nan
    return np.array([sum(x.bm25_rank is not None and x.dense_rank is not None for x in pool)/100,
        sum(x.bm25_rank is not None and x.dense_rank is not None and x.bm25_rank<=20 and x.dense_rank<=20 for x in pool)/20,
        correlation,float(-(p*np.log(p)).sum()),float(2*np.dot(np.arange(1,101),ordered)/(100*score.sum())-101/100),float(score[:10].sum()/score.sum())])


FEATURES=['retained_dual_source_fraction','retained_top20_overlap_over20','retained_common_rank_correlation','rrf_entropy','rrf_gini','rrf_top10_concentration']


def evaluate_fiqa(cache: dict,temp: Path) -> dict:
    """Execute frozen pre-CE policies, then cache lookups and local DEV metrics."""
    ids=c.check_freeze()['protocol']['cohorts']['fiqa'];scope=read(c.OUT/'kaggle/input_upload/scope_manifest.json')
    with zipfile.ZipFile(c.OUT/'kaggle/input_upload/f5_dev_input.bin') as z:query_rows=json.loads(z.read('dev_queries.json'))
    require([r['query_id'] for r in query_rows]==ids,'Input query order')
    queries={r['query_id']:r['query'] for r in query_rows};corpus={}
    with (c.ROOT/'data/fiqa/corpus.jsonl').open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line);corpus[row['_id']]=row
    mapping={d:i for i,d in enumerate(read(c.ROOT/'results/cross_domain/fiqa_cache_complete/cache/document_ids.json'))}
    vectors=np.load(c.ROOT/'results/cross_domain/fiqa_cache_complete/cache/embeddings.npy',mmap_mode='r',allow_pickle=False)
    start=time.perf_counter();bm25=a.lexical_statistics(corpus);lexical_seconds=time.perf_counter()-start
    chosen=[];pools={};timings={};profiles=[]
    for qi,q in enumerate(ids):
        pool=[c.Candidate(x['id'],i+1,x['rrf_score'],x['bm25_rank'],x['dense_rank']) for i,x in enumerate(cache[q]['pool'])]
        ca.validate_pool(pool);pools[q]=pool;pids=[x.doc_id for x in pool];profiles.append(pool_profile(pool))
        enriched=[dict(id=x.doc_id,rrf_score=x.rrf_score,title=corpus[x.doc_id].get('title',''),text=corpus[x.doc_id]['text']) for x in pool]
        samples={}
        for repeat in range(4):
            start=time.perf_counter();v=np.asarray(vectors[[mapping[d] for d in pids]],dtype=np.float64);end=time.perf_counter()
            v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12);sim=np.clip(v@v.T,0,1);done=time.perf_counter()
            one=dict(embedding_lookup=(end-start)*1000,similarity_feature=(done-end)*1000)
            for policy in ('prefix','anchor','coverage',*c.ABLATIONS):
                start=time.perf_counter()
                c.ablate(pool,sim,policy) if policy in c.ABLATIONS else c.order(pool,policy,sim)
                one[policy]=(time.perf_counter()-start)*1000
            start=time.perf_counter();pace=[r['id'] for r in a.pace_order(queries[q],enriched,bm25)];one['pace']=(time.perf_counter()-start)*1000
            start=time.perf_counter()
            # Same exact frozen five seeds; a single permutation serves nested K.
            for seed in c.SEEDS:np.random.default_rng(int(identity([seed,q])[:16],16)).permutation(pids)
            one['random']=(time.perf_counter()-start)*1000
            if repeat:
                for key,value in one.items():samples.setdefault(key,[]).append(value)
        for key,value in samples.items():timings.setdefault(key,[]).append(float(np.mean(value)))
        chosen.append(c.selections(pool,sim,pace,q))
        if (qi+1)%25==0:print('FiQA pre-CE selection',qi+1,'/500',flush=True)
    # Qrels and score lookup happen only after all query selections are frozen.
    qrels=a.judgments('fiqa',ids);require(sum(len(x) for x in qrels.values())==1238,'DEV qrel count')
    require(all(d in mapping for rel in qrels.values() for d in rel),'DEV qrel document outside registered corpus')
    names=list(chosen[0]);values=np.empty((500,len(names),3));diagnostics=np.empty((500,len(names),6))
    selected=np.full((500,len(names),5,100),-1,dtype=np.int16);pool_recall=[]
    for i,q in enumerate(ids):
        pids=[x.doc_id for x in pools[q]];mapping_q={d:j for j,d in enumerate(pids)}
        scores=dict(zip(pids,cache[q]['scores']));positive={d for d,v in qrels[q].items() if v>0}
        pool_recall.append(len(set(pids)&positive)/len(positive))
        for j,name in enumerate(names):
            quality=[];diags=[]
            for rep,selection in enumerate(chosen[i][name]):
                budget=0 if name=='skip' else len(selection)
                require(len(selection)==len(set(selection)) and set(selection)<=set(pids),'Selection IDs')
                if name not in ('skip','full_100'):require(budget==int(name.rsplit('_',1)[1]),'Budget violation')
                selected[i,j,rep,:len(selection)]=[mapping_q[d] for d in selection]
                quality.append(c.metrics(pids if name=='skip' else c.reconstruct(pids,selection,scores),qrels[q]))
                left=set(selection) if budget else set();prefix=set(pids[:budget]);gain=left-prefix;loss=prefix-left
                diags.append([len(left&prefix)/len(left|prefix) if left|prefix else 1.,len(gain),len(gain&positive),len(loss&positive),len(gain)/budget if budget else 0.,len(left&positive)])
            values[i,j]=np.mean(quality,axis=0);diagnostics[i,j]=np.mean(diags,axis=0)
    data=dict(query_ids=np.array(ids),methods=np.array(names),metrics=values,selected_rrf_indices=selected,
        selection_diagnostics=diagnostics,pool_recall_at_100=np.array(pool_recall),pool_doc_ids=np.array([[x.doc_id for x in pools[q]] for q in ids]),
        profiles=np.array(profiles),feature_names=np.array(FEATURES),lexical_statistics_seconds=np.array(lexical_seconds),
        **{'timing_'+key:np.array(value) for key,value in timings.items()})
    np.savez_compressed(temp/'fiqa_derived.npz',**data)
    return data


def summarize(dataset: str,data: dict) -> list[dict]:
    """One metrics row per method; Pareto excludes ablations and historical rows."""
    result=[];names=data['methods'].tolist();n=len(data['query_ids'])
    for j,name in enumerate(names):
        budget=0 if name=='skip' else int(name.rsplit('_',1)[1]);policy=name.rsplit('_',1)[0]
        quality=data['metrics'][:,j];diag=data['selection_diagnostics'][:,j]
        row=dict(dataset=dataset,split='VALIDATION' if dataset=='scifact' else 'DEV',scope='SUPPLEMENTARY_EXPOSED' if dataset=='scifact' else 'PRESPECIFIED_DEV',
            method=name,policy=policy,n=n,missing=0,failed=0,budget_violations=0,logical_ce_pairs=budget,ce_pair_ratio=budget/100,ce_pair_reduction=1-budget/100,
            ndcg_at_10=float(quality[:,0].mean()),recall_at_10=float(quality[:,1].mean()),mrr_at_10=float(quality[:,2].mean()),
            ndcg_minus_full=float((quality[:,0]-data['metrics'][:,names.index('full_100'),0]).mean()),pool_recall_at_100=float(data['pool_recall_at_100'].mean()),
            jaccard_prefix=float(diag[:,0].mean()),replacement_count=float(diag[:,1].mean()),judged_relevant_gains=float(diag[:,2].mean()),judged_relevant_losses=float(diag[:,3].mean()),replacement_fraction=float(diag[:,4].mean()),
            local_physical_ce_pairs=0,gpu_latency_ms=None,end_to_end_latency_ms=None,monetary_cost=None)
        key='timing_'+policy
        if key in data:
            base=data[key];prep=data['timing_embedding_lookup']+data['timing_similarity_feature'] if policy in ('anchor','coverage',*c.ABLATIONS) else 0
            total=base+prep;row.update(selection_mean_ms=float(total.mean()),selection_p50_ms=float(np.median(total)),selection_p95_ms=float(np.quantile(total,.95)))
        row['main_baseline']=policy in ('prefix','anchor','coverage','random','pace') or name in ('skip','full_100')
        result.append(row)
    for row in result:
        peers=[r for r in result if r['main_baseline']]
        row['pareto_efficient']=not any(r['logical_ce_pairs']<=row['logical_ce_pairs'] and r['ndcg_at_10']>=row['ndcg_at_10'] and (r['logical_ce_pairs']<row['logical_ce_pairs'] or r['ndcg_at_10']>row['ndcg_at_10']) for r in peers) if row['main_baseline'] else None
        row['pareto_all_variants_exploratory']=not any(r['logical_ce_pairs']<=row['logical_ce_pairs'] and r['ndcg_at_10']>=row['ndcg_at_10'] and (r['logical_ce_pairs']<row['logical_ce_pairs'] or r['ndcg_at_10']>row['ndcg_at_10']) for r in result)
    return result


def statistics(datasets: dict) -> list[dict]:
    """Recompute all complete Holm families; never reuse partial adjustments."""
    rows=[]
    for dataset,data in datasets.items():
        rs=a.statistical_rows(dataset,data['methods'].tolist(),data['metrics'])
        for row in rs:
            baseline=float(data['metrics'][:,data['methods'].tolist().index(row['baseline']),0].mean())
            row.update(relative_improvement_percent=100*row['difference']/baseline if baseline else None,
                wins_percent=100*row['wins']/row['n'],losses_percent=100*row['losses']/row['n'],ties_percent=100*row['ties']/row['n'])
        rows+=rs
    sizes=dict(primary=4,pace=6,coverage=6,random=6,ablation=36)
    for family,size in sizes.items():
        members=[r for r in rows if r['family']==family];require(len(members)==size,'Complete family '+family)
        for row,value in zip(members,holm([r['raw_p'] for r in members])):
            row.update(holm_p=value,family_size=size,family_status='COMPLETE_BOTH_DATASETS',
                statistically_significant_improvement=bool(value<.05 and row['difference']>0),
                statistically_significant_degradation=bool(value<.05 and row['difference']<0),
                positive_evidence_at_practical_reference=bool(value<.05 and row['ci95_low']>0 and row['difference']>=.005))
    return rows


def diagnostics(datasets: dict,stats: list[dict]) -> list[dict]:
    """Controlled ablations plus explicitly exploratory outcome associations."""
    result=[]
    for r in stats:
        if r['family']=='ablation':
            row=dict(kind='PRESPECIFIED_ABLATION',**r);data=datasets[r['dataset']];names=data['methods'].tolist();left=names.index(r['method']);right=names.index(r['baseline'])
            overlaps=[]
            for i in range(r['n']):
                l=set(data['selected_rrf_indices'][i,left,0]);rr=set(data['selected_rrf_indices'][i,right,0]);l.discard(-1);rr.discard(-1);overlaps.append(len(l&rr)/len(l|rr))
            row['jaccard_anchor']=float(np.mean(overlaps));result.append(row)
    for dataset,data in datasets.items():
        names=data['methods'].tolist()
        if 'profiles' not in data:
            pools=ca.load_pools(data['query_ids'].tolist());data['profiles']=np.array([pool_profile(pools[q]) for q in data['query_ids']]);data['feature_names']=np.array(FEATURES)
        for budget in (10,20,50):
            j=names.index(f'anchor_{budget}');b=names.index(f'prefix_{budget}');delta=data['metrics'][:,j,0]-data['metrics'][:,b,0]
            replaced=data['selection_diagnostics'][:,j,1]>0
            result.append(dict(kind='EXPLORATORY_REPLACEMENT_OUTCOMES',dataset=dataset,budget=budget,n=len(delta),
                replaced_queries=int(replaced.sum()),useful_quality_replacements=int((replaced&(delta>1e-12)).sum()),
                harmful_quality_replacements=int((replaced&(delta< -1e-12)).sum()),neutral_quality_replacements=int((replaced&(abs(delta)<=1e-12)).sum()),
                identical_selection_queries=int((~replaced).sum()),inference='Useful/harmful defined by observed query nDCG difference; not document-level causal labels'))
            for label,mask in [('wins',delta>1e-12),('losses',delta< -1e-12),('ties',abs(delta)<=1e-12)]:
                if not mask.any():continue
                result.append(dict(kind='EXPLORATORY_WIN_LOSS_PROFILE',dataset=dataset,budget=budget,group=label,n=int(mask.sum()),ndcg_difference=float(delta[mask].mean()),
                    **{feature:float(np.nanmean(data['profiles'][mask,i])) for i,feature in enumerate(FEATURES)},
                    jaccard_prefix=float(data['selection_diagnostics'][mask,j,0].mean()),judged_relevant_gains=float(data['selection_diagnostics'][mask,j,2].mean()),judged_relevant_losses=float(data['selection_diagnostics'][mask,j,3].mean()),
                    inference='Descriptive association, not causal; no new decision threshold'))
            features=np.column_stack([data['profiles'],data['selection_diagnostics'][:,j,0],data['pool_recall_at_100']])
            for index,feature in enumerate([*FEATURES,'anchor_prefix_jaccard','pool_recall_at_100']):
                x=features[:,index];finite=np.isfinite(x);edges=np.quantile(x[finite],[.25,.5,.75]);bins=np.searchsorted(edges,x,side='right')
                for group in range(4):
                    mask=finite&(bins==group)
                    if mask.any():result.append(dict(kind='EXPLORATORY_WITHIN_DATASET_QUARTILE',dataset=dataset,budget=budget,feature=feature,quantile_group=group,n=int(mask.sum()),quantile_edges=json.dumps(edges.tolist()),ndcg_difference=float(delta[mask].mean()),inference='Exploratory data-derived descriptive bins; no testing/tuning'))
    return result


def historical_rows() -> list[dict]:
    """Historical TRAIN tables are descriptive, never paired against DEV results."""
    result=[]
    for r in csv_rows(c.ROOT/'results/pooladapt_router/r1/strategy_summary.csv'):
        name='full_100' if r['is_reference']=='True' else 'skip' if r['policy']=='skip' else r['policy']+'_'+r['logical_ce_pairs']
        result.append(dict(dataset='scifact',split='TRAIN',scope='HISTORICAL_EXPLORATORY',method=name,policy=r['policy'],n=647,logical_ce_pairs=int(r['logical_ce_pairs']),ndcg_at_10=float(r['ndcg_at_10']),recall_at_10=float(r['recall_at_10']),mrr_at_10=float(r['mrr_at_10'])))
    base=c.ROOT/'results/pooladapt_router/fiqa/f2_f3/imports/run_v1/analysis'
    actions={r['id']:r for r in read(base/'action_definitions.json')};totals={key:np.zeros(3) for key in actions};counts={key:0 for key in actions}
    for filename in ('action_outcomes.csv','full100_references.csv'):
        for r in csv_rows(base/filename):
            key=r['action'];totals[key]+=np.array([float(r[x]) for x in ('ndcg','recall','mrr')]);counts[key]+=1
    for key,spec in actions.items():
        require(counts[key]==5500,'Historical TRAIN action count')
        policy=spec['policy'];budget=spec['k'];name='full_100' if policy=='full' else 'skip' if policy=='skip' else f'{policy}_{budget}'
        values=totals[key]/counts[key]
        result.append(dict(dataset='fiqa',split='TRAIN',scope='HISTORICAL_EXPLORATORY',method=name,policy=policy,n=5500,logical_ce_pairs=budget,ndcg_at_10=float(values[0]),recall_at_10=float(values[1]),mrr_at_10=float(values[2])))
    return result


COLORS=dict(prefix='#2468a2',anchor='#ce4d31',coverage='#73549b',pace='#27805c',random='#b88519')


def figures(datasets: dict,metrics: list[dict],stats: list[dict],history: list[dict]) -> None:
    """Six consolidated, consistently colored PNGs; no inferred latency savings."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=FINAL/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'figure.dpi':150})
    index={(r['dataset'],r['method']):r for r in metrics}
    for number in range(1,7):
        if number==1:
            fig,axes=plt.subplots(2,3,figsize=(13,7))
            for i,dataset in enumerate(datasets):
                for j,metric in enumerate(('ndcg_at_10','recall_at_10','mrr_at_10')):
                    ax=axes[i,j]
                    for policy,color in COLORS.items():ax.plot([10,20,50],[index[dataset,f'{policy}_{k}'][metric] for k in (10,20,50)],'o-',color=color,label=policy)
                    ax.axhline(index[dataset,'full_100'][metric],color='black',linestyle='--',label='Full100 reference')
                    ax.axhline(index[dataset,'skip'][metric],color='gray',linestyle=':',label='Skip RRF')
                    ax.set(xlabel='Logical CE pairs/query',ylabel=metric,ylim=(0,1),title=dataset+(' VALIDATION (exposed)' if i==0 else ' DEV'))
            axes[0,-1].legend(fontsize=7);fig.suptitle('Frozen F5 cache-only method comparison; random = within-query mean of five seeds');name='method_comparison.png'
        elif number==2:
            fig,axes=plt.subplots(1,2,figsize=(11,4.5))
            for ax,dataset in zip(axes,datasets):
                for policy,color in COLORS.items():ax.plot([10,20,50],[index[dataset,f'{policy}_{k}']['ndcg_at_10'] for k in (10,20,50)],'o-',color=color,label=policy)
                peers=[r for r in metrics if r['dataset']==dataset and r['main_baseline']]
                efficient=sorted([r for r in peers if r['pareto_efficient']],key=lambda r:r['logical_ce_pairs'])
                ax.plot([r['logical_ce_pairs'] for r in efficient],[r['ndcg_at_10'] for r in efficient],color='black',linestyle='--',label='Observed Pareto frontier')
                for method,marker in [('skip','s'),('full_100','X')]:
                    r=index[dataset,method];ax.scatter(r['logical_ce_pairs'],r['ndcg_at_10'],marker=marker,color='black');ax.annotate(method,(r['logical_ce_pairs'],r['ndcg_at_10']),fontsize=7,xytext=(3,4),textcoords='offset points')
                ax.set(title=dataset,xlabel='Logical CE pairs/query',ylabel='nDCG@10',ylim=(0,1));ax.legend(fontsize=7)
            fig.suptitle('Within-dataset quality–logical-cost frontier; Full100 is not an oracle');name='quality_cost_frontier.png'
        elif number==3:
            fig,axes=plt.subplots(1,2,figsize=(11,4.3))
            for ax,dataset in zip(axes,datasets):
                rs=[next(r for r in stats if r['dataset']==dataset and r['method']==f'anchor_{k}' and r['baseline']==f'prefix_{k}') for k in (10,20,50)]
                mean=np.array([r['difference'] for r in rs]);lo=np.array([r['ci95_low'] for r in rs]);hi=np.array([r['ci95_high'] for r in rs])
                ax.errorbar([10,20,50],mean,yerr=[mean-lo,hi-mean],fmt='o',capsize=4,color=COLORS['anchor']);ax.axhline(0,color='gray');ax.axhline(.005,color='gray',linestyle=':')
                for k,r in zip((10,20,50),rs):ax.annotate('Holm p='+f'{r["holm_p"]:.3g}' if k!=50 else 'K50 descriptive',(k,r['ci95_high']),fontsize=8,xytext=(0,7),textcoords='offset points',ha='center')
                ax.margins(y=.35);ax.set(title=dataset,xlabel='K',ylabel='Anchor − Prefix nDCG@10; paired95%CI',xticks=[10,20,50],xlim=(3,57))
            fig.suptitle('10,000 paired bootstraps; complete four-primary Holm family; dotted line = +0.005');name='anchor_prefix_paired.png'
        elif number==4:
            fig,axes=plt.subplots(2,3,figsize=(13,7))
            for i,dataset in enumerate(datasets):
                for j,budget in enumerate((10,20,50)):
                    rs=[r for r in stats if r['dataset']==dataset and r['family']=='ablation' and r['method'].endswith('_'+str(budget))]
                    y=np.arange(6);mean=np.array([r['difference'] for r in rs]);lo=np.array([r['ci95_low'] for r in rs]);hi=np.array([r['ci95_high'] for r in rs]);ax=axes[i,j]
                    ax.errorbar(mean,y,xerr=[mean-lo,hi-mean],fmt='o',capsize=2,color=COLORS['anchor']);ax.axvline(0,color='gray');ax.set(yticks=y,yticklabels=[r['method'].rsplit('_',1)[0] for r in rs],xlabel='Ablated − full Anchor nDCG; paired95%CI',title=f'{dataset}, K={budget}')
            fig.suptitle('Prespecified component ablations; Holm family = all36 contrasts, no tuned variants');name='anchor_ablation.png'
        elif number==5:
            fig,axes=plt.subplots(2,3,figsize=(13,7))
            for i,(dataset,data) in enumerate(datasets.items()):
                names=data['methods'].tolist();wins=[];losses=[];ties=[]
                for budget in (10,20,50):
                    delta=data['metrics'][:,names.index(f'anchor_{budget}'),0]-data['metrics'][:,names.index(f'prefix_{budget}'),0]
                    wins.append(100*np.mean(delta>1e-12));losses.append(100*np.mean(delta< -1e-12));ties.append(100*np.mean(abs(delta)<=1e-12))
                axes[i,0].bar(['10','20','50'],wins,label='win',color=COLORS['pace']);axes[i,0].bar(['10','20','50'],ties,bottom=wins,label='tie',color='#c2c2c2');axes[i,0].bar(['10','20','50'],losses,bottom=np.array(wins)+ties,label='loss',color=COLORS['anchor'])
                axes[i,0].set(title=dataset,xlabel='K',ylabel='Anchor vs Prefix queries (%)',ylim=(0,100));axes[i,0].legend(fontsize=7)
                for policy in ('anchor','coverage','pace'):
                    rs=[index[dataset,f'{policy}_{k}'] for k in (10,20,50)]
                    axes[i,1].plot([10,20,50],[r['jaccard_prefix'] for r in rs],'o-',color=COLORS[policy],label=policy)
                    axes[i,2].plot([10,20,50],[r['judged_relevant_gains']-r['judged_relevant_losses'] for r in rs],'o-',color=COLORS[policy],label=policy)
                axes[i,1].set(xlabel='K',ylabel='Jaccard with Prefix-K',ylim=(0,1));axes[i,1].legend(fontsize=7);axes[i,2].set(xlabel='K',ylabel='Net judged-relevant replacements/query');axes[i,2].axhline(0,color='gray')
            fig.suptitle('Selection diagnostics; unjudged documents are not confirmed irrelevant');name='query_diagnostics.png'
        else:
            fig,axes=plt.subplots(1,2,figsize=(11,4.5))
            historic={(r['dataset'],r['method']):r for r in history}
            for ax,dataset in zip(axes,datasets):
                for source,style in [(historic,'--'),(index,'-')]:
                    delta=[source[dataset,f'anchor_{k}']['ndcg_at_10']-source[dataset,f'prefix_{k}']['ndcg_at_10'] for k in (10,20,50)]
                    ax.plot([10,20,50],delta,'o'+style,color=COLORS['anchor'] if style=='-' else COLORS['prefix'],label='F5 VALIDATION/DEV' if style=='-' else 'Historical TRAIN exploratory')
                ax.axhline(0,color='gray');ax.set(title=dataset,xlabel='K',ylabel='Anchor − Prefix mean nDCG@10');ax.legend(fontsize=8)
            fig.suptitle('TRAIN-to-held-out change, descriptive only; different queries are not paired');name='train_heldout_comparison.png'
        fig.tight_layout();fig.savefig(out/name);plt.close(fig)


def table(rows: list[dict],fields: list[str]) -> str:
    """Readable report tables, with exact numeric values retained in CSV/NPZ."""
    def fmt(value):
        if value is None or value=='':return 'N/A'
        if isinstance(value,(float,np.floating)):return f'{value:.6f}'
        return str(value)
    return '| '+' | '.join(fields)+' |\n| '+' | '.join('---' for _ in fields)+' |\n'+'\n'.join('| '+' | '.join(fmt(row.get(key)) for key in fields)+' |' for row in rows)+'\n'


def finish_reports(temp: Path) -> None:
    """Render final reports without overwriting the frozen or earlier F5 evidence."""
    manifest=read(temp/'analysis_manifest.json')
    with np.load(FINAL/'per_query_results.npz',allow_pickle=False) as z:
        datasets={dataset:{key.split('__',1)[1]:z[key] for key in z.files if key.startswith(dataset+'__')} for dataset in ('scifact','fiqa')}
    stats=statistics(datasets);metrics=[r for dataset,data in datasets.items() for r in summarize(dataset,data)];history=historical_rows()
    full_intervals=[]
    for dataset,data in datasets.items():
        names=data['methods'].tolist()
        for budget in (10,20,50):
            result=a.paired(data['metrics'][:,names.index(f'anchor_{budget}'),0]-data['metrics'][:,names.index('full_100'),0])
            row=next(r for r in metrics if r['dataset']==dataset and r['method']==f'anchor_{budget}')
            row.update(ndcg_minus_full_ci95_low=result['ci95_low'],ndcg_minus_full_ci95_high=result['ci95_high'])
            full_intervals.append(dict(dataset=dataset,method=f'anchor_{budget}',difference=result['difference'],ci95_low=result['ci95_low'],ci95_high=result['ci95_high']))
    a.write_csv(FINAL/'metrics.csv',metrics+history)
    a.write_csv(FINAL/'ablation_diagnostics.csv',diagnostics(datasets,stats))
    a.write_csv(FINAL/'statistical_results.csv',stats)
    by={(r['dataset'],r['method']):r for r in metrics};primaries=[r for r in stats if r['family']=='primary']
    # The frozen protocol contains alpha/delta/families, but no numerical A-D
    # taxonomy mapping. Keep evidence flags separate from qualitative judgment.
    significant=[r for r in primaries if r['positive_evidence_at_practical_reference']]
    negative=[r for r in primaries if r['statistically_significant_degradation']]
    if negative:recommendation='D_LIMITED_GENERALIZATION'
    elif significant:recommendation='B_ADAPTED_BASELINE_WITH_EMPIRICAL_VALUE'
    else:recommendation='C_INCONCLUSIVE'
    best={dataset:{str(k):max([r for r in metrics if r['dataset']==dataset and r['main_baseline'] and r['logical_ce_pairs']==k],key=lambda r:r['ndcg_at_10'])['method'] for k in (10,20,50)} for dataset in datasets}
    efficient={dataset:[r['method'] for r in metrics if r['dataset']==dataset and r['pareto_efficient']] for dataset in datasets}
    decision=dict(phase='F5',status='COMPLETE_PENDING_FINAL_VERIFICATION',recommendation=recommendation,
        frozen_evidence_rules=dict(alpha=.05,point_delta=.005,primary_family=4,bootstrap=10000,randomizations=10000,seed=5401),
        decision_boundary='Frozen protocol does not specify a numeric A-D decision-code mapping. The recommendation is a qualitative evidence synthesis, not a newly relaxed advancement gate. Positive flags require frozen significance/CI and practical point reference.',
        central_selector='NOT_ESTABLISHED',anchor_role='EXPERIMENTAL_ALTERNATIVE',fixed_prefix='RETAIN_AS_DEFAULT_REFERENCE_NOT_DEPLOYMENT_CHANGE',
        experimental_agentic_integration='Scientifically reasonable only as a separately frozen controlled experiment at supported operating points; no automatic activation or production/default claim' if significant else 'Insufficient positive evidence to prioritize integration',
        supported_research_operating_points=[dict(dataset=r['dataset'],method=r['method']) for r in significant],
        f6='A narrowly scoped controlled F6 is scientifically justified at supported operating points; require separate authorization/protocol and E2E/cost/robustness validation. Do not start F6.' if significant else 'Further narrowly scoped research requires stronger evidence; do not start F6',
        primary_results=primaries,best_observed_main_method_at_k=best,observed_pareto_methods=efficient,
        highest_observed_including_prespecified_ablations={dataset:max([r for r in metrics if r['dataset']==dataset],key=lambda r:r['ndcg_at_10']) for dataset in datasets},
        limits=['SciFact VALIDATION previously exposed; supplementary','No identified earlier FiQA DEV use in audited sources, undocumented history not excluded',
            'No cross-domain transfer experiment; independent within-dataset results only','N100 only, no larger-pool scalability proof','No justified noninferiority margin',
            'No GPU/E2E/monetary measurements exported','No algorithmic novelty established; no learned-router held-out comparison'],
        source_audit='improvement/pooladapt_router/docs/anchor_mechanism_audit.md',
        seminar_claim='A reproducible study of fixed-budget candidate-pool-aware selection, documenting inherited mechanisms and mixed/limited held-out evidence; no universal quality-preservation or novelty claim.')
    atomic(FINAL/'research_decision.json',decision)
    figures(datasets,metrics,stats,history)
    try:
        import psutil
        info=psutil.Process().memory_info()
        manifest['ram']['peak_working_set_bytes']=max(manifest['ram']['peak_working_set_bytes'] or 0,getattr(info,'peak_wset',0))
    except ImportError:pass
    comparisons=[]
    for dataset in datasets:
        for budget in (10,20,50):
            r=next(r for r in stats if r['dataset']==dataset and r['method']==f'anchor_{budget}' and r['baseline']==f'prefix_{budget}')
            comparisons.append(dict(dataset=dataset,K=budget,prefix=by[dataset,f'prefix_{budget}']['ndcg_at_10'],anchor=by[dataset,f'anchor_{budget}']['ndcg_at_10'],
                delta=r['difference'],relative_percent=r['relative_improvement_percent'],ci95_low=r['ci95_low'],ci95_high=r['ci95_high'],raw_p=r['raw_p'],holm_p=r['holm_p'],wins=r['wins'],ties=r['ties'],losses=r['losses']))
    historical=[]
    for dataset in datasets:
        for split in ('TRAIN','VALIDATION' if dataset=='scifact' else 'DEV'):
            source=[r for r in history if r['dataset']==dataset] if split=='TRAIN' else [r for r in metrics if r['dataset']==dataset]
            lookup={r['method']:r for r in source}
            historical.append(dict(dataset=dataset,split=split,**{f'{p}{k}':lookup[f'{p}_{k}']['ndcg_at_10'] for p in ('prefix','anchor','coverage') for k in (10,20,50)},Full100=lookup['full_100']['ndcg_at_10']))
    anchors=[dict(dataset=dataset,**{key:by[dataset,'anchor_10'].get(key) for key in ('selection_mean_ms','selection_p50_ms','selection_p95_ms')}) for dataset in datasets]
    metric_table=table([r for r in metrics if r['main_baseline']],['dataset','method','n','ndcg_at_10','recall_at_10','mrr_at_10','logical_ce_pairs','pareto_efficient'])
    comparison_table=table(comparisons,['dataset','K','prefix','anchor','delta','relative_percent','ci95_low','ci95_high','raw_p','holm_p','wins','ties','losses'])
    history_table=table(historical,['dataset','split','prefix10','anchor10','prefix20','anchor20','prefix50','anchor50','Full100'])
    ablations=[r for r in stats if r['family']=='ablation'];ablation_table=table(ablations,['dataset','method','difference','ci95_low','ci95_high','holm_p'])
    timing_table=table(anchors,['dataset','selection_mean_ms','selection_p50_ms','selection_p95_ms'])
    full_table=table(full_intervals,['dataset','method','difference','ci95_low','ci95_high'])
    corrected_components=[r for r in stats if r['family']=='ablation' and r['holm_p']<.05]
    component_table=table(corrected_components,['dataset','method','difference','ci95_low','ci95_high','holm_p'])
    pareto_text='\n'.join(f'- {dataset}: best at equal K {json.dumps(best[dataset])}; observed Pareto {", ".join(efficient[dataset])}.' for dataset in datasets)
    note='No corrected significant practical Anchor gain' if not significant else 'Some corrected significant practical Anchor gains; not consistent superiority at every budget/dataset'
    shared=f'''## Verified artifacts and protocol

Archive SHA256 `{manifest['import_verification']['archive_sha256']}`. Exact500 FiQA DEV IDs,57,638 corpus documents,500 vectors of dimension384,50,000 finite CE mappings. ZIP CRC, internal payload SHA, original private input contract, corpus/vector order/hash and frozen model revisions passed. Optional checkpoint passed read-only SQLite integrity and matches every final record, with0 inflight records. JSON does not carry a dtype; values roundtrip exactly through FP32 as specified by the source. Final export order is lexicographic by query ID; evaluation reindexes the same records to frozen cohort order. No record dropped or repaired.

The actual download is `f5_dev_output.sha256.json`, not the `.sha256` filename anticipated by the new request. No checksum was changed. Imported caches remain at their original paths in `../kaggle_output/`; the importer receipt is consolidated into manifest rather than duplicating data. The archive is self-contained; checkpoint adds corroboration, not a dependency for future replay.

Protocol SHA `{manifest['protocol_sha256']}` remains unchanged. C1/C2 are FiQA K10/K20, C3/C4 SciFact K10/K20; the request listed SciFact first but did not change the four contrasts. Holm is recomputed jointly from all four real p-values. The original partial adjusted p-values are not reused.10,000 paired query bootstraps and sign-randomizations,seed5401,+1 correction,95%percentileCI,alpha0.05,practical point reference0.005. PACE/Coverage/Random each have6 contrasts; ablations36, all complete. K50 Anchor–Prefix is descriptive/exploratory; no corrected confirmatory claim.

SciFact parity: {manifest['scifact_parity']['queries']} queries,{manifest['scifact_parity']['ce_pairs']} CE mappings,{manifest['scifact_parity']['rankings_reconstructed']} cached rankings independently reconstructed; maximum metric error {manifest['scifact_parity']['max_metric_error']}. Original SciFact metrics/selections remain unchanged. SciFact VALIDATION was used in historical exploratory AUTO replay and separate budget calibration; AUTO threshold fitting itself was TRAIN-only. It is supplementary, not an untouched confirmation. No earlier FiQA DEV use identified in audited F1–F4DE source/manifests, but undocumented historical exposure cannot be excluded. No TEST query bodies/qrels/outcomes read.

## Actual metrics and observed Pareto analysis

{metric_table}
{pareto_text}

Pareto uses mean nDCG@10 and logical pairs only, within each dataset and among main baselines; ablations are not used to select a new default. Highest observed values and same-K winners are descriptive, not validation-tuned deployment choices. Full100 is a reference, not a quality oracle. Dominated main methods have `pareto_efficient=False` in metrics.csv. Increasing K is not guaranteed to improve nDCG.

## Anchor versus Prefix, complete-family statistics

{comparison_table}
{note}. A positive point beyond0.005 is not a statistically established gain when its CI includes0. Nonsignificance is not equivalence; no formal noninferiority margin was frozen. Full100 quality differences are descriptive, so90/80/50% logical CE reduction at K10/20/50 does not prove quality preservation, GPU latency savings or monetary savings.

Descriptive paired intervals for Anchor−Full100, not noninferiority tests:

{full_table}

## Prespecified ablations

{ablation_table}
Component contrasts passing the complete36-member Holm family:

{component_table}
Differences are ablated−full Anchor, not Anchor−ablated. All six variants were frozen: no_similarity, no_rrf, no_forced_anchors, bm25_only, dense_only, rrf_two. No weights, thresholds or variants were tuned. No separate diversity/coverage/agreement component exists inside Anchor. The diagnostics CSV includes Anchor-relative Jaccard and exploratory outcome-conditioned profiles/quartiles. Unjudged documents are not treated as confirmed irrelevant.

For FiQA K10, removing similarity reduces mean nDCG by0.010292 (Holm≈0.0420); BM25-only reduces it by0.023567 (Holm≈0.00720). Forced membership removal has a negative point effect but does not pass the36-member Holm family. Dense-only K20 has the highest observed FiQA point value among prespecified ablations,≈0.395478, but its difference from full Anchor20 is uncertain (Holm=1); this is not a validation-selected replacement algorithm.

Anchor is static attraction to1–2 mandatory source-leading documents plus0.5 normalized RRF, not an iterative coverage/diversity method. Changing K changes which non-prefix replacements displace existing candidates; CE ranking after selection can change Top10 even when a judged document is retained. Observed inclusion/exclusion and quality associations support conditional explanations, not a universal cause. Removing forced seeds without changing quality means forced membership has little observed marginal effect for those cases, not that source-anchor similarity is irrelevant. Pool Recall@100 limits all selectors to available candidates. Exact win/loss/tie groups and retained-pool agreement/score profiles are in `ablation_diagnostics.csv`; additional quartile analyses are explicitly exploratory, not learned rules.

## Historical TRAIN versus held-out results

{history_table}
Historical Coverage values are also retained in metrics.csv. Historical R1/F2F3 do not contain a matching lexical PACE-EF/Random campaign: NOT_EVALUATED for those historical cells; no different algorithm is substituted. Current PACE-EF uses exact existing lexical factors and full greedy ordering, distinct from original PACE's representations/refinement/pressure control. SAGE fixed-K selection duplicates Prefix and is excluded under the frozen protocol.

The differences between TRAIN and held-out rows are descriptive across different queries; no paired cross-split p-value is valid here. Learned routers previously failed TRAIN-only advancement criteria, but their OOF TRAIN outcomes cannot be compared as paired experiments with F5 DEV Anchor. F5 therefore does not establish that deterministic selection universally outperforms learned routing or proves cross-domain transfer.

## CPU overhead, physical work and memory

{timing_table}
Selection ms/query: one CPU/BLAS thread; one warmup then three measured repeats/query. Anchor/Coverage include cached lookup, float64 re-L2, clipped NxN cosine and full ordering, shared across K. PACE includes candidate lexical factor construction and full100 greedy ordering; corpus IDF/length statistics are a separately recorded one-time preparation, not a retrieval operation. Random reports the complete five-seed selection bundle, not per-repetition inference. Per-query lookup/feature/order times are stored in NPZ. Ablation adapter includes extra original-selector validation, so its timing is not a pure arithmetic component-cost estimate.

SciFact overhead is preserved from its earlier F5 measurement; FiQA overhead is measured in this completion run under current resource pressure. These scopes are documented, not presented as a controlled cross-dataset hardware comparison. Both datasets use only cached CE lookup locally:0 new local retrieval,0 embeddings,0 CE,0 training.50,000 completed unique FiQA score mappings and no inflight work are verified; actual Kaggle per-batch call counters/GPU timing were not exported. No end-to-end latency or monetary cost was measured. Cache replay runtime is not GPU inference runtime.

Analysis runtime at numerical completion: {manifest['runtime_seconds']:.2f}s. RAM: `{json.dumps(manifest.get('ram'))}`. Final wall time/file accounting/tests/preservation are consolidated into manifest after final validation. Original F5 files and all downloads remain unchanged; new final deliverables reside only in this directory. No model weights, training checkpoints, duplicated archives, per-query files, PDF copies or automatic dependency installation.

## Mechanism, attribution and decision

Decision **{recommendation}**. Anchor remains an experimental alternative; evidence does not establish it as the central/default selector or automatically justify production/agentic integration. Keep Fixed Prefix as the stable default reference. Further narrow research can be justified, but no F6 was started. The frozen protocol specifies tests and the practical reference, not a numerical mapping from evidence to A–D codes; this is a bounded qualitative research recommendation, not a newly relaxed acceptance criterion. Historical learned-router gates remain closed and unchanged.

{decision['f6']}

Anchor's formula and exact source are unchanged: `strategies.py:44–56`, `f5.py:ablate/selections`; same0.5/0.5 weights, min-max RRF epsilon1e-8, clipped cosine, deduplicated forced BM25/Dense seeds, RRF/ID ties, exact K. The original source audit remains authoritative at `improvement/pooladapt_router/docs/anchor_mechanism_audit.md`. PACE supplies evidence-frontloading/coverage inspiration; SAGE supplies earlier adaptive-budget framing; Retrieval-Router supplies prior routing/supervision inspiration. The local forced-seed combination is an identified project design, not established algorithmic novelty. N100 alone is not a scaling result; fixed-K selection is not learned routing, adaptive K or agentic autonomy.

Thesis/seminar claim: a reproducible controlled study of candidate-pool-aware fixed-budget selection, showing exactly where effects persist or fail and separating inherited methods from project engineering. Chapter4 should state exact algorithms, provenance and leakage controls; Chapter5 should retain negative/inconclusive results, distinguish exploratory TRAIN/exposed SciFact/new FiQA, and bound generalization and latency claims. Do not claim a faithful PACE reproduction, universal superiority, quality equivalence/preservation, actual GPU/monetary savings, novel generic coverage machinery or proven agentic gains.

Reproduction: existing `.f4-env`, module `improvement.pooladapt_router.fiqa.f5_complete --temp <current-run-baseline-dir>`, followed by `finish_reports(temp)`; focused tests and exact source/input/output checksums in manifest. Data stays local, including DEV qrels. Stop after F5; no commit/push/deploy/Studio/policy change.
'''
    vi='# F5 hoàn tất — Anchor xác định, FiQA DEV và so sánh hai dataset\n\n'
    vi+=f'**Kết luận: {recommendation}.** Đã xác minh và đánh giá đủ SciFact162 VALIDATION và FiQA500 DEV bằng cache; không chạy inference mới. Giữ Anchor là phương án nghiên cứu, chưa chọn làm phương pháp trung tâm.\n\n'
    vi+=f'''## Xác minh import và giao thức

Đã dùng importer F5 có sẵn. SHA256 ZIP: `{manifest['import_verification']['archive_sha256']}`; CRC ZIP và SHA member đều đúng. File checksum thực tế là `.sha256.json`, khác tên `.sha256` dự kiến; không sửa checksum. Đủ500 query DEV duy nhất,57.638 tài liệu corpus,500 query vector384 chiều,50.000 CE score hữu hạn. Checkpoint được mở read-only/immutable, SQLite integrity `ok`; mọi vector/pool/score khớp archive và không còn inflight. Không cần checkpoint để replay archive cuối tự chứa đủ dữ liệu.

Contract output khớp SHA-bound input, corpus order/hash, model revisions và preprocessing đã khóa. JSON không lưu dtype, nhưng toàn bộ vector/CE values roundtrip FP32 chính xác như backend. Archive sắp xếp query ID dạng chuỗi đúng lệnh SQL export; đánh giá reindex đúng cohort đã khóa, không đổi hay bỏ record. Qrels DEV vẫn local, đủ1.238 dòng. Không đọc TEST query bodies/qrels/outcomes; kiểm tra exact DEV allowlist.

Protocol SHA `{manifest['protocol_sha256']}` giữ nguyên. Thứ tự thật C1/C2=FiQA K10/K20, C3/C4=SciFact K10/K20; yêu cầu mới liệt kê SciFact trước không làm đổi contrast. Đã tính lại Holm với đủ4 p thật, không dùng p điều chỉnh SciFact partial trước đây. Bootstrap paired10.000 và sign-randomization hai phía10.000,seed5401,p+1,95%percentileCI,alpha0,05,ngưỡng point thực tiễn0,005. Family PACE/Coverage/Random mỗi6 contrast, ablation36 contrast đều đầy đủ. K50 Anchor−Prefix là mô tả/thăm dò, không được coi kiểm định xác nhận có điều chỉnh.

Đã dựng lại độc lập {manifest['scifact_parity']['rankings_reconstructed']} ranking SciFact từ16.200 CE mapping và qrels VALIDATION, sai số metric lớn nhất {manifest['scifact_parity']['max_metric_error']}; Anchor policy khớp. SciFact VALIDATION đã dùng cho AUTO exploratory replay và các calibration trước đây nên chỉ là bằng chứng bổ sung. Threshold AUTO riêng được fit TRAIN-only. Không tìm thấy FiQA DEV ảnh hưởng F1–F4DE trong nguồn đã audit, nhưng không thể loại trừ lịch sử không được ghi nhận.

## Metric thật và frontier chất lượng–chi phí logic

{metric_table}
{pareto_text}

Các method có `pareto_efficient=False` trong metrics.csv bị một main baseline khác trội về nDCG/CE logic. Frontier tách dataset, không gộp query; ablation không dùng để chọn default mới. Best observed chỉ là mô tả, không phải tham số được tune trên DEV. Full100 là reference, không phải quality oracle. Tăng độ sâu reranking không bảo đảm tăng nDCG.

## Anchor so Prefix: thống kê và mức cải thiện thực tiễn

{comparison_table}
Độ lệch là Anchor−Prefix. Point dương vượt0,005 không đủ chứng minh cải thiện nếu CI chứa0 hoặc Holm không đạt0,05. Point/CI/p/relative% và win/tie/loss được giữ đầy đủ trong CSV; không suy ra tương đương từ kết quả không significant. Không có margin noninferiority được biện minh trong protocol nên không khẳng định bảo toàn quality so Full100. Giảm CE logic90%/80%/50% ở K10/20/50 không phải đo được giảm latency GPU hay tiền.

CI paired mô tả Anchor−Full100, không phải kiểm định noninferiority:

{full_table}

## Ablation đã khóa và giải thích cơ chế

{ablation_table}
Các contrast component đạt Holm<0,05 trong family đủ36:

{component_table}
Độ lệch ablation là biến thể−Anchor đầy đủ. Sáu biến thể giữ nguyên: bỏ similarity, bỏ RRF, bỏ ép anchor, BM25-only, Dense-only, hai anchor RRF. Không tune trọng số/threshold, không thêm biến thể theo DEV. Trong Anchor không có diversity penalty/coverage update/agreement bonus riêng để ablate.

Anchor dùng hấp dẫn similarity tới1–2 seed bắt buộc và điểm0,5RRF+0,5cosine cố định. Khi K đổi, số ứng viên ngoài Prefix và tài liệu bị thay thế đổi; CE sau selection còn có thể thay Top10 ngay khi vẫn giữ relevant document. Việc Anchor tốt hơn ở một K nhưng kém ở K khác phải đọc cùng judged-relevant gains/losses, overlap và pool Recall@100; không quy thành nguyên nhân chung chỉ từ tương quan. Không đổi quality khi bỏ ép seed không có nghĩa phần similarity theo seed là vô dụng. Unjudged không đồng nghĩa irrelevant.

Riêng FiQA K10, bỏ similarity giảm0,010292 (Holm≈0,0420), dùng BM25-only giảm0,023567 (Holm≈0,00720): có bằng chứng trong ablation đã khóa về giá trị similarity và việc giữ thêm Dense anchor so BM25-only. Bỏ ép seed giảm point0,007409 nhưng Holm≈0,4059; chưa tách được đóng góp bắt buộc membership với độ chắc chắn tương tự. Bỏ RRF có point âm nhưng không qua Holm family36. Ở K20/K50, bỏ ép seed không đổi quality trong cả hai dataset. Những kết quả này là tác động có kiểm soát trong protocol/cache đang xét, không phải quy luật nhân quả phổ quát.

Dense-only K20 đạt point FiQA khoảng0,395478, cao hơn main Anchor20; đây là maximum mô tả trong ablation đã định trước, không phải selector mới được chọn/tune trên DEV. Chênh Dense-only−Anchor20≈0,004293, CI chứa0 và Holm=1. Không thay cấu hình cố định bằng biến thể này.

File ablation_diagnostics.csv có overlap Anchor, nhóm query thắng/thua/hòa, đặc trưng agreement/disagreement trên **pool được giữ lại**, phân bố RRF, replacement và các quartile mô tả. Các nhóm bổ sung đều ghi EXPLORATORY; không thử/tune rule hoặc threshold từ chúng. NPZ giữ query-level delta, selected IDs theo chỉ số pool, random repetitions và feature/timing cần tái lập. Không gán causal explanation vượt controlled ablation.

## So sánh TRAIN lịch sử và held-out

{history_table}
Coverage TRAIN lịch sử cũng có trong metrics.csv. R1/F2F3 không có campaign lexical PACE-EF/Random tương ứng: các ô lịch sử đó NOT_EVALUATED, không thay thuật toán khác vào. PACE hiện tại dùng helper lexical BM25/greedy đúng dự án, khác PACE paper về representation/soft refinement/pressure budgeting. SAGE fixed-K trùng Prefix nên không được tính như selector độc lập.

TRAIN và VALIDATION/DEV có query khác nhau, chỉ so sánh mô tả, không kiểm định paired giữa split. Learned Router cũ không vượt gate TRAIN-only, nhưng F5 không có phép so sánh held-out paired giữa router và Anchor. Không kết luận selector xác định luôn hơn learned routing, cũng không gọi hai phép đánh giá riêng từng dataset là cross-domain transfer.

## Overhead, inference thực và tài nguyên

{timing_table}
Đơn vị ms/query. Một CPU/BLAS thread,1 warmup+3 repeats/query. Anchor/Coverage tính lookup vector cache, re-L2 float64, cosine100×100 và full ordering dùng chung K. PACE gồm lexical candidate factors và greedy ordering100; corpus lexical statistics là chuẩn bị một lần, không retrieval mới. Random timing là bundle5 seed. Adapter ablation có thêm validation bằng original selector, không coi chênh thời gian là chi phí thuần của phép tính bị bỏ.

Overhead SciFact được giữ từ lần F5 trước; FiQA được đo lần này trên cùng scope nhưng tài nguyên/tải máy có thể khác. Không trình bày chúng như benchmark hardware cross-dataset có kiểm soát. Mọi metric dùng CE cache:0 retrieval mới,0 embedding inference,0 CE inference local,0 training. Đã xác minh50.000 score mapping hoàn tất nhưng output không lưu per-batch GPU counter/timing, nên không bịa số call hay latency GPU. Không đo E2E hoặc monetary cost; runtime replay không phải inference latency.

Runtime tới lúc hoàn tất số học: {manifest['runtime_seconds']:.2f}s. RAM process: `{json.dumps(manifest.get('ram'))}`. Thời gian toàn workflow, tests, preservation, file count/bytes cuối được ghi manifest sau kiểm tra cuối. Mọi file F5 cũ và download giữ nguyên.14 deliverable nghiên cứu mới đặt trong final/, không sinh model weights, training checkpoints, bản sao cache/archive, file từng query hay PDF trùng.

## Quyết định nghiên cứu, F6 và luận văn

**{recommendation}**. Giữ Anchor là experimental alternative; chưa có cơ sở chọn làm selector trung tâm/default hoặc tự động tích hợp Agentic PoolAdapt. Giữ Fixed Prefix làm default reference ổn định, không đổi production. Có thể nghiên cứu tiếp với câu hỏi hẹp nhưng chưa bắt đầu F6. Protocol khóa alpha/delta/family, không có ánh xạ số học A–D; mã khuyến nghị là tổng hợp bằng chứng định tính có giới hạn, không phải nới gate sau khi thấy outcome. Gate Learned Router trước đây không bị thay đổi.

Hai operating point FiQA K10/K20 có bằng chứng cải thiện đủ để biện minh **một thử nghiệm F6 tích hợp có kiểm soát**, với protocol và ủy quyền riêng, đo E2E/overhead/chi phí thực và khả năng khôi phục default. Điều này không phải phép bật production, không tự đổi default và không mở lại tối ưu Learned Router; phiên này dừng F5.

Mã Anchor vẫn ở strategies.py:44–56; epsilon1e-8, trọng số0,5/0,5, clip cosine, deduplicate source seeds, ép seed, tie RRF/ID và K giữ nguyên. PACE đóng góp motivation frontloading/coverage; SAGE đóng góp framing adaptive budget cũ; Retrieval-Router đóng góp inspiration routing/supervision trước đây. Tổ hợp forced seed của dự án không tự chứng minh novelty. N100 chưa chứng minh scalability lớn hơn; selector fixed-K không phải adaptive K hay quyết định agentic.

Phát biểu seminar phù hợp: hiện thực hóa và đánh giá có thể tái lập việc chọn tập con theo candidate pool dưới ngân sách CE, ghi rõ ý tưởng kế thừa, kỹ thuật hiện thực và những chỗ kết quả không khái quát. Chương4 mô tả thuật toán/giao thức/provenance/leakage controls; Chương5 tách TRAIN thăm dò, SciFact đã lộ, FiQA DEV, uncertainty và failure. Không claim faithful PACE reproduction, superiority phổ quát, quality equivalence, tiết kiệm GPU/tiền thực, novelty coverage chuẩn hoặc agentic gains đã chứng minh.

Tái lập bằng môi trường .f4-env và module f5_complete với baseline thư mục tạm của lần chạy; source/input/output SHA và lệnh kiểm thử ở manifest. Dừng sau F5; không commit/push/deploy, không đổi Improvement2/3, Studio hoặc policy.
'''
    en='# F5 complete — deterministic Anchor cross-dataset evaluation\n\n'+shared
    (FINAL/'report_vi.md').write_text(vi,encoding='utf-8');(FINAL/'report_en.md').write_text(en,encoding='utf-8')
    manifest.update(status='COMPLETE_PENDING_FINAL_VERIFICATION',research_decision=recommendation,figures=6,decision_code_policy=decision['decision_boundary'])
    import importlib.metadata
    manifest['dependency_versions']={name:importlib.metadata.version(name) for name in ('numpy','scipy','matplotlib','threadpoolctl','pytest','rank-bm25')}
    manifest['timing_components_ms']={dataset:{key.removeprefix('timing_'):dict(mean=float(value.mean()),p50=float(np.median(value)),p95=float(np.quantile(value,.95))) for key,value in data.items() if key.startswith('timing_')} for dataset,data in datasets.items()}
    try:
        import psutil
        info=psutil.Process().memory_info()
        manifest['ram']['peak_working_set_bytes']=max(manifest['ram']['peak_working_set_bytes'] or 0,getattr(info,'peak_wset',0))
        manifest['ram']['rss_after_figures_bytes']=info.rss
    except ImportError:pass
    manifest['highest_observed_including_ablations']=decision['highest_observed_including_prespecified_ablations']
    atomic(temp/'analysis_manifest.json',manifest)
    print('Final reports/figures written; decision',recommendation,flush=True)


def snapshot(temp: Path) -> None:
    """Capture a fresh read-only baseline for a future cache-only reproduction."""
    temp.mkdir(parents=True,exist_ok=True)
    require(not (temp/'baseline.json').exists(),'Existing baseline must be reused unchanged')
    def git(*args):return subprocess.check_output(['git','--no-optional-locks',*args],cwd=c.ROOT,text=True)
    baseline=dict(head=git('rev-parse','HEAD').strip(),branch=git('branch','--show-current').strip(),status=git('status','--porcelain=v1','--untracked-files=all'),index_sha256=sha(c.ROOT/'.git/index'),files={})
    require(baseline['branch']=='experiment/pool-aware-reranking-router','Unexpected branch')
    for base in ('src','improvement/pooladapt_router','results/pooladapt_router'):
        for directory,dirs,files in os.walk(c.ROOT/base):
            dirs[:]=[d for d in dirs if d not in ('node_modules','.next','__pycache__','.git')]
            for name in files:
                p=Path(directory)/name;s=p.stat();row=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
                if p.suffix in ('.py','.md','.json','.csv') and 'results' not in p.parts:row['sha256']=sha(p)
                baseline['files'][p.relative_to(c.ROOT).as_posix()]=row
    atomic(temp/'baseline.json',baseline)


def actual_anchor_parity(temp: Path) -> dict:
    """Verify all1500 FiQA Anchor selections without CE/qrel selector inputs."""
    base=c.ROOT/'results/cross_domain/fiqa_cache_complete/cache'
    mapping={d:i for i,d in enumerate(read(base/'document_ids.json'))}
    vectors=np.load(base/'embeddings.npy',mmap_mode='r',allow_pickle=False)
    cache={r['query_id']:r for r in records(c.OUT/'kaggle_output/f5_dev_output.zip')}
    with np.load(FINAL/'per_query_results.npz',allow_pickle=False) as z:
        names=z['fiqa__methods'].tolist()
        with threadpool_limits(limits=1):
            for i,q in enumerate(z['fiqa__query_ids']):
                raw=cache[str(q)]['pool'];docs=[r['id'] for r in raw]
                pool=[c.Candidate(r['id'],j+1,r['rrf_score'],r['bm25_rank'],r['dense_rank']) for j,r in enumerate(raw)]
                v=np.asarray(vectors[[mapping[d] for d in docs]],dtype=np.float64);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
                ordered=c.order(pool,'anchor',np.clip(v@v.T,0,1))
                for budget in (10,20,50):
                    selected=[docs[p] for p in z['fiqa__selected_rrf_indices'][i,names.index(f'anchor_{budget}'),0] if p>=0]
                    require(selected==ordered[:budget],'Actual FiQA Anchor source parity')
    result=dict(queries=500,budgets=[10,20,50],selections=1500,exact_source_parity=True,ce_or_qrels_passed_to_selector=False)
    atomic(temp/'anchor_parity.json',result);return result


def finalize(temp: Path, tests_xml: Path) -> dict:
    """Verify original evidence/index, publish one final provenance manifest."""
    import xml.etree.ElementTree as ET
    baseline=read(temp/'baseline.json');m=read(temp/'analysis_manifest.json');changed=[];hashed=0
    for name,row in baseline['files'].items():
        p=c.ROOT/name
        if not p.is_file():changed.append([name,'missing']);continue
        s=p.stat()
        if (s.st_size,s.st_mtime_ns)!=(row['bytes'],row['mtime_ns']):changed.append([name,'size/mtime'])
        if 'sha256' in row:
            hashed+=1
            if sha(p)!=row['sha256']:changed.append([name,'SHA256'])
    require(not changed,'Historical artifact changed '+str(changed[:10]))
    def git(*args):return subprocess.check_output(['git','--no-optional-locks',*args],cwd=c.ROOT,text=True)
    require(git('rev-parse','HEAD').strip()==baseline['head'] and git('branch','--show-current').strip()==baseline['branch'],'Git branch/HEAD changed')
    require(sha(c.ROOT/'.git/index')==baseline['index_sha256'],'Git index changed')
    before=set(baseline['status'].splitlines());after=set(git('status','--porcelain=v1','--untracked-files=all').splitlines())
    require(before<=after,'Pre-existing Git status entry changed')
    sources=[Path(__file__),Path(__file__).with_name('test_f5_complete.py')]
    own=list(FINAL.rglob('*'))+sources+[FINAL/'manifest.json'];own=sorted({p for p in own if p.is_file() or p==FINAL/'manifest.json'})
    allowed={p.relative_to(c.ROOT).as_posix() for p in own}
    require(all(line.startswith('?? ') and line[3:] in allowed for line in after-before),'Unexpected new Git status')
    require(all(p.relative_to(c.ROOT).as_posix() not in baseline['files'] for p in own),'Historical path overwritten')
    old=c.check_freeze()
    for name,row in old['outputs'].items():require(sha(c.ROOT/name)==row['sha256'],'Earlier F5 output changed')
    suites=list(ET.parse(tests_xml).getroot().iter('testsuite'));tests={key:sum(int(s.get(key,'0')) for s in suites) for key in ('tests','failures','errors','skipped')}
    require(tests['tests']>=94 and tests['failures']==tests['errors']==0,'Focused tests failed')
    download=c.OUT/'kaggle_output';receipt=m['import_verification']
    require(sha(download/'f5_dev_output.zip')==receipt['archive_sha256'],'Downloaded ZIP changed')
    if receipt['checkpoint']['present']:require(sha(download/'checkpoint.sqlite3')==receipt['checkpoint']['sha256'],'Checkpoint changed')
    inputs=[p for p in download.iterdir() if p.is_file()]
    inputs += [c.ROOT/'data/fiqa/qrels/dev.tsv',c.ROOT/'data/scifact/qrels/validation.tsv',c.ROOT/'data/fiqa/corpus.jsonl',
        c.ROOT/'results/cross_domain/fiqa_cache_complete/cache/embeddings.npy',c.ROOT/'results/cross_domain/fiqa_cache_complete/cache/document_ids.json',
        c.OUT/'manifest.json',c.DOC,c.OUT/'kaggle/input_upload/scope_manifest.json',c.OUT/'per_query_outcomes.npz',
        ca.PATHS['ce_cache'],ca.PATHS['candidate_features'],c.ROOT/'results/pooladapt_router/r1/strategy_summary.csv']
    m['input_checksums']={p.relative_to(c.ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in inputs}
    m['source_hashes'].update({p.relative_to(c.ROOT).as_posix():sha(p) for p in sources})
    m['verification']=dict(baseline_paths_checked=len(baseline['files']),source_sha256_checked=hashed,changes=0,
        original_f5_output_checksums_checked=len(old['outputs']),pre_existing_git_entries=len(before),new_git_entries=len(after-before),
        head_unchanged=True,branch_unchanged=True,index_unchanged=True,downloaded_files_unchanged=True,tests=tests,
        figures_visually_reviewed=6,baseline_sha256=sha(temp/'baseline.json'),scope='Existing paths checked by size/mtime, source hashes where baseline recorded, earlier F5 exact output hashes. Not a claim that every historical cache was rehashed.')
    parity=read(temp/'anchor_parity.json') if (temp/'anchor_parity.json').exists() else actual_anchor_parity(temp)
    require(parity['exact_source_parity'] and parity['queries']==500,'Actual FiQA Anchor source parity missing')
    m['verification']['fiqa_actual_anchor_source_parity']=parity
    m['query_archive_schema']=dict(namespaces=['scifact__','fiqa__'],metric_axis=['ndcg_at_10','recall_at_10','mrr_at_10'],
        diagnostic_axis=['jaccard_prefix','replacement_count','judged_relevant_gains','judged_relevant_losses','outside_prefix_fraction','selected_judged_relevant'],
        selected_rrf_indices='[query,method,replicate,position]; zero-based pool indices; -1 padding; five replicates for Random, one otherwise. Skip stores its RRF ranking reference of100 docs but logical CE budget is0.',
        paired_differences='metrics[:, methods.index(anchor_K),0] minus metrics[:, methods.index(prefix_K),0]; K=10,20,50 independently within each dataset',
        timings='Each entry is the mean of3 measured repeats for one query, after1 warmup; mean/P50/P95 are over these query means. Full ordering is shared across K; random bundle contains five seeds.',
        exploratory_features='retained-pool profiles/quartiles only; no query-label feature enters selector; subgroup results descriptive, not tuned rules')
    decision=read(FINAL/'research_decision.json');decision['status']='COMPLETE';atomic(FINAL/'research_decision.json',decision)
    m.update(status='COMPLETE',completed_utc=datetime.now(timezone.utc).isoformat(),local_new_retrieval_calls=0,local_new_embedding_calls=0,local_new_ce_calls=0,training_calls=0,new_cloud_executions=0)
    if 'first_worker_sample' in m:m['total_workflow_elapsed_seconds']=time.time()-m['first_worker_sample']['start_epoch']
    m['reproduction_commands']=[r'.\.f4-env\Scripts\python.exe -B -m improvement.pooladapt_router.fiqa.f5_complete --temp <fresh-temp> --output results/pooladapt_router/fiqa/f5/<fresh-output>',
        r'.\.f4-env\Scripts\python.exe -B -m pytest improvement/pooladapt_router/fiqa/test_f5_complete.py improvement/pooladapt_router/fiqa/test_f5.py improvement/pooladapt_router/tests/test_r1.py tests/test_pace_ef.py -q -p no:cacheprovider --junitxml <temp>/tests.xml',
        'Default tests target final/; for another reproduction output, independently verify its NPZ/CSV or bind f5_complete.FINAL in the verification harness.',
        r'.\.f4-env\Scripts\python.exe -B -m improvement.pooladapt_router.fiqa.f5_complete --temp <same-temp> --finalize-tests-xml <temp>/tests.xml']
    for filename in ('report_vi.md','report_en.md'):
        p=FINAL/filename;text=p.read_text(encoding='utf-8')
        require('F5 final verification:' not in text,'Already finalized report')
        text+=f'\n\nF5 final verification: {tests["tests"]} tests passed; {len(baseline["files"])} historical paths checked, {hashed} source hashes and22 original F5 output hashes unchanged. Git HEAD/branch/index and pre-existing work preserved. {len(own)} newly created permanent files:14 research deliverables and2 consolidated source/test modules. Exact bytes/checksums in manifest. No new inference/training/cloud/TEST access; stop F5.\n'
        p.write_text(text,encoding='utf-8')
    m['outputs']={p.relative_to(c.ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in own if p!=FINAL/'manifest.json'}
    m['footprint']=dict(new_permanent_files=len(own),new_research_deliverables=14,new_source_test_modules=2,total_bytes=0,archive_cache_copies=0)
    for _ in range(10):
        atomic(FINAL/'manifest.json',m);size=sum(p.stat().st_size for p in own)
        if m['footprint']['total_bytes']==size:break
        m['footprint']['total_bytes']=size
    else:raise ValueError('Unstable manifest footprint')
    require(all(sha(c.ROOT/name)==row['sha256'] for name,row in m['outputs'].items()),'Final output checksum mismatch')
    print(json.dumps(dict(status=m['status'],decision=m['research_decision'],tests=tests,footprint=m['footprint'],ram=m.get('ram'),runtime_seconds=m['runtime_seconds']),ensure_ascii=False),flush=True)
    return m


def main() -> None:
    """Run cache-only completion into a new final folder, preserving prior F5."""
    global FINAL
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--temp',type=Path,required=True);parser.add_argument('--output',type=Path);parser.add_argument('--finalize-tests-xml',type=Path);args=parser.parse_args()
    if args.output:
        FINAL=args.output.resolve();require(FINAL.is_relative_to(c.OUT),'Output must stay under the F5 directory')
    start=time.perf_counter();started=datetime.now(timezone.utc).isoformat();temp=args.temp
    if not (temp/'baseline.json').exists():snapshot(temp)
    require(temp.is_dir() and (temp/'baseline.json').is_file(),'Current-run preservation baseline required')
    if args.finalize_tests_xml:
        finalize(temp,args.finalize_tests_xml);return
    require(not (FINAL/'manifest.json').exists(),'Preserve existing completed F5 results')
    cache,receipt=verify(temp);print('Import/checkpoint/corpus verification passed',flush=True)
    scifact,parity=load_scifact();print('SciFact independent cached metric parity passed',flush=True)
    saved=temp/'fiqa_derived.npz'
    if saved.exists():
        with np.load(saved,allow_pickle=False) as z:fiqa={key:z[key] for key in z.files}
    else:
        with threadpool_limits(limits=1):fiqa=evaluate_fiqa(cache,temp)
    datasets=dict(scifact=scifact,fiqa=fiqa)
    with threadpool_limits(limits=1):stats=statistics(datasets)
    metrics=[r for dataset,data in datasets.items() for r in summarize(dataset,data)];diags=diagnostics(datasets,stats);history=historical_rows()
    FINAL.mkdir(parents=True,exist_ok=True)
    a.write_csv(FINAL/'metrics.csv',metrics+history);a.write_csv(FINAL/'statistical_results.csv',stats);a.write_csv(FINAL/'ablation_diagnostics.csv',diags)
    np.savez_compressed(FINAL/'per_query_results.npz',**{dataset+'__'+key:value for dataset,data in datasets.items() for key,value in data.items()})
    manifest=dict(phase='F5',status='ANALYZED_PENDING_FINAL_VERIFICATION',started_utc=started,protocol_sha256=c.check_freeze()['protocol_sha256'],
        original_protocol=c.check_freeze()['protocol'],import_verification=receipt,scifact_parity=parity,
        local_new_retrieval_calls=0,local_new_embedding_calls=0,local_new_ce_calls=0,training_calls=0,new_cloud_executions=0,
        discrepancy='Latest request lists SciFact first; actual frozen IDs remain C1/C2 FiQA and C3/C4 SciFact. Same four contrasts, order preserved.',
        prior_evidence='Original F5 reports/results/manifests and downloaded files unchanged; completed outputs isolated in final/',
        historical_scope='TRAIN exploratory and held-out outcomes kept separate; no paired cross-split or cross-domain transfer claim',
        runtime_seconds=time.perf_counter()-start,python=platform.python_version(),platform=platform.platform(),
        source_hashes={str(p.relative_to(c.ROOT)).replace('\\','/'):sha(p) for p in [Path(__file__),c.ROOT/'improvement/pooladapt_router/fiqa/f5_analysis.py',c.ROOT/'improvement/pooladapt_router/fiqa/f5_kaggle.py']},
        reproducibility='Use same original downloaded archive, scope, corpus/vector/qrel hashes and original F5 frozen helpers. No new model or retrieval execution.',
        source_audit_path='improvement/pooladapt_router/docs/anchor_mechanism_audit.md')
    try:
        import psutil
        info=psutil.Process().memory_info();manifest['ram']=dict(rss_at_analysis_end_bytes=info.rss,peak_working_set_bytes=getattr(info,'peak_wset',None),available_bytes=psutil.virtual_memory().available)
    except ImportError:manifest['ram']=None
    if (temp/'first_process_timing.json').exists():
        samples=read(temp/'first_process_timing.json')
        if samples:
            worker=max(samples,key=lambda r:r['cpu']['user'])
            manifest['completion_pass_seconds']=manifest['runtime_seconds']
            manifest['runtime_seconds']=time.time()-worker['start_epoch']
            manifest['runtime_scope']='Wall time since original numerical Python worker creation, including recovery from historical CSV schema adapter error; selectors reused from verified current-run temporary NPZ, not recomputed'
            manifest['first_worker_sample']=worker
            if manifest['ram'] is not None:manifest['ram']['peak_working_set_bytes']=max(manifest['ram'].get('peak_working_set_bytes') or 0,worker['memory'].get('peak_wset',0))
    atomic(temp/'analysis_manifest.json',manifest)
    print('F5 numerical completion saved',json.dumps([r for r in stats if r['family']=='primary']),flush=True)
    finish_reports(temp)


if __name__=='__main__':main()
