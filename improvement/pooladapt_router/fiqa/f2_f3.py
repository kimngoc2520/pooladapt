"""Offline F2/F3 verification and analysis of immutable FiQA TRAIN caches.

Run with the project report Python and ``-B``. No model is instantiated, no
network is used, and all generated research files stay in the F2/F3 tree.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / '.venv/Lib/site-packages'))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance
from improvement.pooladapt_router.fiqa.common import atomic, read, sha, require, identity, csv_rows, csv_write
from improvement.pooladapt_router.fiqa import frozen_core as f
from improvement.pooladapt_router.fiqa.cohort import nested_subsets, train_qrels
from improvement.pooladapt_router.src.router_statistics import holm
from improvement.pooladapt_router.src.oracle import matched_cost

BASE = ROOT / 'results/pooladapt_router/fiqa/f2_f3'
F1 = ROOT / 'results/pooladapt_router/fiqa/f1'
R1 = ROOT / 'results/pooladapt_router/r1'
R2 = ROOT / 'results/pooladapt_router/r2'
IMPORTED = BASE / 'imports/run_v1'
TOL = 1e-12


def table(name: str, data: list[dict], folder: str = 'analysis') -> None:
    """Publish one derived table without touching imported or historical bytes."""
    csv_write(BASE / folder / name, data)


def numeric_csv(path: Path, columns: list[str]) -> tuple[list[str], np.ndarray]:
    """Load a small TRAIN-only matrix with its explicit query order."""
    rows = list(csv_rows(path))
    return [r['query_id'] for r in rows], np.array([[float(r[c]) for c in columns] for r in rows])


def independent_metrics(ranking: list[str], rel: dict[str, float]) -> tuple[float, float, float]:
    """Independently implement project linear-gain nDCG and positive recall/MRR."""
    top = ranking[:10]
    positives = {d for d, value in rel.items() if value > 0}
    ideal = sorted(rel.values(), reverse=True)[:10]
    dcg = sum(rel.get(d, 0.) / np.log2(i + 2) for i, d in enumerate(top))
    idcg = sum(v / np.log2(i + 2) for i, v in enumerate(ideal))
    rr = next((1. / (i + 1) for i, d in enumerate(top) if d in positives), 0.)
    return (dcg / idcg if idcg else 0., len(set(top) & positives) / len(positives) if positives else 0., rr)


def bootstrap_means(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """10,000 paired query resamples and sign randomizations in bounded chunks."""
    n, m = values.shape
    samples = np.empty((10000, m)); rng = np.random.default_rng(5401)
    for start in range(0, 10000, 100):
        ix = rng.integers(0, n, size=(100, n))
        counts = np.array([np.bincount(row, minlength=n) / n for row in ix])
        samples[start:start+100] = counts @ values
    rng = np.random.default_rng(5401); exceed = np.zeros(m); observed = values.mean(axis=0)
    for _ in range(100):
        signs = rng.choice(np.array([-1., 1.]), size=(100, n))
        exceed += (np.abs(signs @ values / n) >= np.abs(observed) - 1e-15).sum(axis=0)
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return lo, hi, (exceed + 1) / 10001


def tie_weights(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Distribute winner mass equally over quality/reward ties within 1e-12."""
    ties = mask[None, :] & (np.abs(values - values[:, mask].max(axis=1)[:, None]) <= TOL)
    return ties / ties.sum(axis=1)[:, None]


def diagnostics(q: np.ndarray, dataset: str) -> list[dict]:
    """Describe quality supervision separately from cost-induced reward variation."""
    spread = np.ptp(q, axis=1); n = len(q); winners = np.abs(q-q.max(axis=1)[:, None]) <= TOL
    values = {'queries': n, 'informative_count': int((spread>TOL).sum()),
              'informative_fraction': float((spread>TOL).mean()),
              'identical_count': int((spread<=TOL).sum()), 'identical_fraction': float((spread<=TOL).mean()),
              'all_zero_count': int((q.max(axis=1)<=TOL).sum()),
              'all_zero_fraction': float((q.max(axis=1)<=TOL).mean()),
              'identical_nonzero_count': int(((spread<=TOL)&(q.max(axis=1)>TOL)).sum()),
              'tied_winner_fraction': float((winners.sum(axis=1)>1).mean()),
              'mean_best_second_margin': float(np.mean(np.sort(q, axis=1)[:, -1]-np.sort(q, axis=1)[:, -2]))}
    for t in (.001,.005,.010,.020): values[f'spread_gt_{t:g}_fraction'] = float((spread>t).mean())
    for k, ix in [(10,[1,4,7]),(20,[2,5,8]),(50,[3,6,9])]:
        sub=q[:,ix]; best=ix[int(np.argmax(sub.mean(axis=0)))]; informative=np.ptp(sub,axis=1)>TOL
        values[f'k{k}_informative_count']=int(informative.sum())
        values[f'k{k}_informative_fraction']=float(informative.mean())
        values[f'k{k}_identical_fraction']=float((~informative).mean())
        values[f'k{k}_switch_beats_best_static_count']=int((sub.max(axis=1)-q[:,best]>TOL).sum())
        values[f'k{k}_switch_beats_best_static_fraction']=float((sub.max(axis=1)-q[:,best]>TOL).mean())
        values[f'k{k}_coverage_strictly_beats_both_count']=int((q[:,ix[2]]-q[:,ix[:2]].max(axis=1)>TOL).sum())
    for family, ix in [('prefix',[0,1,2,3]),('anchor',[0,4,5,6]),('coverage',[0,7,8,9])]:
        best=ix[int(np.argmax(q[:,ix].mean(axis=0)))]; useful=q[:,ix].max(axis=1)-q[:,best]>TOL
        values[family+'_budget_change_useful_count']=int(useful.sum())
        values[family+'_budget_change_useful_fraction']=float(useful.mean())
    return [dict(dataset=dataset,metric=k,value=v) for k,v in values.items()]


def verify_saved() -> dict:
    """Stream all queries, independently reconstruct rankings and all three metrics."""
    config=read(F1/'final_upload_v1/execution_config.json'); ids=read(IMPORTED/'analysis/query_order.json')
    cohort=read(F1/'train_cohort_manifest.json'); require(ids==cohort['query_order'],'TRAIN order')
    mapping_path=ROOT/'results/cross_domain/fiqa_cache_complete/cache/document_ids.json'
    corpus_ids=read(mapping_path); require(len(corpus_ids)==len(set(corpus_ids))==config['documents'],'Corpus IDs')
    require(identity(corpus_ids)==config['document_order_sha256'],'Document ordering')
    rel=train_qrels(F1/'prepared_train/train_qrels.tsv',set(corpus_ids))
    require(sha(F1/'prepared_train/train_qrels.tsv')==config['qrels_sha256'],'TRAIN qrels hash')
    require(sha(F1/'prepared_train/train_queries.json')==config['queries_sha256'],'TRAIN queries hash')
    require(set(rel)==set(ids) and sum(map(len,rel.values()))==14166,'TRAIN scope/count')
    source=read(F1/'final_upload_v1/input_manifest.json')
    require(identity(source['source_files'])==source['source_identity'],'Source identity')
    source_check={name:sha(ROOT/'improvement/pooladapt_router/fiqa'/name)==digest for name,digest in source['source_files'].items()}
    require(all(source_check.values()),'Frozen source bytes changed')
    spans=read(F1/'frozen_source_manifest.json')['spans']
    require(all(sha(ROOT/row['source'])==row['source_sha256'] for row in spans),'Historical pure source identity')
    q=np.load(IMPORTED/'analysis/quality_matrix.npy',mmap_mode='r'); x=np.load(IMPORTED/'analysis/feature_matrix.npy',mmap_mode='r')
    quality=np.empty((len(ids),11,3)); overlap=np.zeros((10,10)); outside=np.zeros((10,10)); gained=np.zeros((10,10)); lost=np.zeros((10,10)); unjudged=np.zeros(11)
    recalls=[]; no_rel=[]; docset=set(corpus_ids); max_error=0.; unique_pairs=set()
    # Query/document mappings are counted per query, not across unrelated queries.
    vectors=np.load(ROOT/'results/cross_domain/fiqa_cache_complete/cache/embeddings.npy',mmap_mode='r')
    require(sha(ROOT/'data/fiqa/corpus.jsonl')==config['corpus_sha256'],'Corpus hash')
    require(sha(ROOT/'results/cross_domain/fiqa_cache_complete/cache/embeddings.npy')==config['embeddings_sha256'],'Embedding reuse hash')
    map_index={d:i for i,d in enumerate(corpus_ids)}; selection_checks=0
    require(read(R2/'shared/feature_contract.json')['ordered_schemas']['FULL']==f.SCHEMAS['FULL'],'Feature order')
    for i,query_id in enumerate(ids):
        stem=f'q{i:05d}.json'; r=read(IMPORTED/'retrieval'/stem); p=read(IMPORTED/'pre_ce'/stem); c=read(IMPORTED/'ce'/stem); o=read(IMPORTED/'outcomes'/stem)
        pool=r['pool']; docs=[d['id'] for d in pool]; require(set(docs)<=docset,'Invalid candidate ID')
        require(all(set(d['id'] for d in r[name])<=docset for name in ('bm25','dense')),'Invalid retrieval ID')
        for d in pool:
            require(abs(d['rrf_score']-sum(1/(60+d[key]) for key in ('bm25_rank','dense_rank') if d[key] is not None))<1e-14,'RRF formula')
        positives={d for d,v in rel[query_id].items() if v>0}
        recalls.append(len(set(docs)&positives)/len(positives))
        if not set(docs)&positives: no_rel.append(query_id)
        rank={d:j for j,d in enumerate(docs)}
        sets=[set(p['selected'][a.id]) for a in f.ACTIONS]
        for j,a in enumerate((*f.ACTIONS,f.FULL)):
            selected=p['selected'][a.id]
            ordered=docs if a.k==0 else sorted(selected,key=lambda d:(-c['scores'][rank[d]],rank[d],d))
            require(ordered[:10]==o['final_top10'][a.id],'Ranking reconstruction')
            quality[i,j]=independent_metrics(ordered,rel[query_id])
            saved=np.array([o['metrics'][a.id][key] for key in ('ndcg','recall','mrr')])
            max_error=max(max_error,float(abs(saved-quality[i,j]).max()))
            require(np.allclose(saved,quality[i,j],rtol=0,atol=1e-12),'Independent metric mismatch')
            if j<10: require(abs(q[i,j]-saved[0])<TOL,'Quality matrix alignment')
            unjudged[j]+=sum(d not in rel[query_id] for d in selected)/a.k if a.k else sum(d not in rel[query_id] for d in docs[:10])/10
        require(np.allclose(x[i],np.array([np.nan if v is None else v for v in p['features']]),equal_nan=True),'Feature matrix alignment')
        for j in range(10):
            for k in range(10):
                union=sets[j]|sets[k]; overlap[j,k]+=len(sets[j]&sets[k])/len(union) if union else 1
                outside[j,k]+=len(sets[j]-sets[k]); gained[j,k]+=len((sets[j]-sets[k])&positives); lost[j,k]+=len((sets[k]-sets[j])&positives)
        if i%100==0:
            candidates=[f.Candidate(d['id'],d['rank'],d['rrf_score'],d['bm25_rank'],d['dense_rank']) for d in pool]
            v=np.asarray(vectors[[map_index[d] for d in docs]],dtype=np.float64); v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12); sim=np.clip(v@v.T,0,1)
            for policy in ('prefix','anchor','coverage'):
                order=f.order(candidates,policy,sim)
                for a in f.ACTIONS:
                    if a.policy==policy: require(f.select(order,a.k)==p['selected'][a.id],'Selector reconstruction')
            selection_checks+=1
        if i%1000==0: print(f'Independent verification {i}/{len(ids)}',flush=True)
    require(np.allclose(quality[:,10,0],np.load(IMPORTED/'analysis/full100_quality.npy'),atol=TOL,rtol=0),'Full quality alignment')
    rows=list(csv_rows(IMPORTED/'analysis/action_outcomes.csv'))
    for i,row in enumerate(rows): require(np.allclose([float(row[k]) for k in ('ndcg','recall','mrr')],quality[i//10,i%10],atol=TOL,rtol=0),'Action CSV metric alignment')
    n=len(ids)
    np.save(BASE/'analysis/verified_quality_metrics.npy',quality,allow_pickle=False)
    np.save(BASE/'analysis/candidate_pool_recall.npy',np.asarray(recalls),allow_pickle=False)
    table('candidate_overlap.csv',[dict(left=f.ACTIONS[j].id,right=f.ACTIONS[k].id,mean_jaccard=overlap[j,k]/n,outside_right=outside[j,k]/n,judged_relevant_gained=gained[j,k]/n,judged_relevant_lost=lost[j,k]/n) for j in range(10) for k in range(10)])
    table('unjudged_selection_rate.csv',[dict(action=a.id,unjudged_rate=unjudged[j]/n,denominator='selected set; skip uses top10',interpretation='unjudged is not confirmed irrelevant') for j,a in enumerate((*f.ACTIONS,f.FULL))])
    result=dict(status='PASS',queries=n,qrel_rows=sum(map(len,rel.values())),documents=len(corpus_ids),candidate_mappings=n*100,unique_ce_scores=n*100,action_outcomes=n*10,full100_references=n,internal_batches=len(list((IMPORTED/'batch_checksums').glob('*.json'))),features=list(x.shape),quality_matrix=list(q.shape),metric_rankings_verified=n*11,independent_metric_max_error=max_error,selector_queries_reconstructed=selection_checks,candidate_pool_recall100=float(np.mean(recalls)),no_judged_relevant_in_pool_count=len(no_rel),no_judged_relevant_query_ids=no_rel,source_checks=source_check,train_only=True,document_embedding_sha_verified=True,ce_provenance='VERIFIED_SAVED_EXECUTION_RECORDS; source/input/receipt bound; not independent observation of GPU execution',historical_scifact_ce_provenance='OBSERVED_ONLY')
    atomic(BASE/'verification/completeness_report.json',result)
    return result


def run_analysis() -> dict:
    """Compute exploratory static, Oracle, supervision and domain comparisons."""
    config=read(F1/'final_upload_v1/execution_config.json'); ids=read(IMPORTED/'analysis/query_order.json')
    y=np.load(BASE/'analysis/verified_quality_metrics.npy'); q=y[:,:10,0]; x=np.load(IMPORTED/'analysis/feature_matrix.npy'); costs=np.array([a.k/100 for a in f.ACTIONS]); n=len(q)
    sq_ids,sq=numeric_csv(R1/'quality_matrix.csv',[a.id for a in f.ACTIONS]); sx_ids,sx=numeric_csv(R2/'shared/feature_matrix.csv',f.SCHEMAS['FULL']); require(sq_ids==sx_ids,'SciFact TRAIN matrix order')
    boot=f.bootstrap(q,costs,config); table('oracle_bootstrap.csv',boot); saved=list(csv_rows(IMPORTED/'analysis/bootstrap.csv'))
    require(len(saved)==len(boot),'Bootstrap rows')
    for a,b in zip(boot,saved):
        for key in ('point','ci95_low','ci95_high'): require(abs(a[key]-float(b[key]))<1e-11,'Independent bootstrap mismatch')
    actions=(*f.ACTIONS,f.FULL); pair_specs=[(4,1),(5,2),(6,3),(7,1),(8,2),(9,3),(4,7),(5,8),(6,9)]
    # One declared family: nine nDCG selector comparisons; other metrics descriptive.
    diff=np.column_stack([y[:,j,0]-y[:,k,0] for j,k in pair_specs]); lo,hi,pval=bootstrap_means(diff); adjusted=holm(pval.tolist())
    stats=[]; comparisons=[]; overlap=list(csv_rows(BASE/'analysis/candidate_overlap.csv')); overlaps={(r['left'],r['right']):r for r in overlap}
    for t,(j,k) in enumerate(pair_specs):
        d=diff[:,t]; ov=overlaps[(actions[j].id,actions[k].id)]
        row=dict(left=actions[j].id,right=actions[k].id,mean_ndcg_difference=float(d.mean()),ci95_low=float(lo[t]),ci95_high=float(hi[t]),positive=int((d>TOL).sum()),negative=int((d<-TOL).sum()),neutral=int((abs(d)<=TOL).sum()),win_rate=float((d>TOL).mean()),loss_rate=float((d<-TOL).mean()),tie_rate=float((abs(d)<=TOL).mean()),mean_jaccard=float(ov['mean_jaccard']),mean_selected_outside_right=float(ov['outside_right']),judged_relevant_gained=float(ov['judged_relevant_gained']),judged_relevant_lost=float(ov['judged_relevant_lost']),recall_difference=float((y[:,j,1]-y[:,k,1]).mean()),mrr_difference=float((y[:,j,2]-y[:,k,2]).mean()))
        comparisons.append(row); stats.append(dict(comparison=f'{actions[j].id}-{actions[k].id}',metric='ndcg@10',difference=float(d.mean()),ci95_low=float(lo[t]),ci95_high=float(hi[t]),raw_p=float(pval[t]),holm_p=float(adjusted[t]),family='9 paired selector nDCG contrasts',resamples=10000,seed=5401,scope='exploratory TRAIN'))
    table('same_budget_comparisons.csv',comparisons); table('statistical_results.csv',stats)
    # Static CIs use the same query-resampling convention, including all metrics.
    slo,shi,_=bootstrap_means(y.reshape(n,-1)); slo=slo.reshape(11,3); shi=shi.reshape(11,3)
    static=[]; means=y.mean(axis=0); allcost=np.r_[costs*100,100]
    for j,a in enumerate(actions):
        prefix={10:1,20:2,50:3}.get(a.k,j)
        dominated=any(allcost[k]<=a.k and means[k,0]>=means[j,0]-TOL and (allcost[k]<a.k or means[k,0]>means[j,0]+TOL) for k in range(11) if k!=j)
        static.append(dict(action=a.id,method=f'{a.policy}-{a.k}',k=a.k,ndcg_at_10=float(means[j,0]),recall_at_10=float(means[j,1]),mrr_at_10=float(means[j,2]),mean_ce_pairs=a.k,ce_reduction=1-a.k/100,delta_prefix=float(means[j,0]-means[prefix,0]),delta_skip=float(means[j,0]-means[0,0]),delta_full=float(means[j,0]-means[10,0]),ndcg_sd=float(y[:,j,0].std(ddof=1)),ndcg_ci_low=float(slo[j,0]),ndcg_ci_high=float(shi[j,0]),recall_ci_low=float(slo[j,1]),recall_ci_high=float(shi[j,1]),mrr_ci_low=float(slo[j,2]),mrr_ci_high=float(shi[j,2]),pareto=not dominated))
    table('static_strategy_results.csv',static)
    relative=[]
    for j,a in enumerate(actions):
        refs={'Skip':0,'Full100':10}
        if a.k in (10,20,50): refs['PrefixK']={10:1,20:2,50:3}[a.k]
        for reference,k in refs.items():
            delta=y[:,j,0]-y[:,k,0]
            relative.append(dict(action=a.id,reference=reference,mean_ndcg_difference=float(delta.mean()),positive_queries=int((delta>TOL).sum()),negative_queries=int((delta<-TOL).sum()),zero_queries=int((abs(delta)<=TOL).sum()),positive_fraction=float((delta>TOL).mean()),negative_fraction=float((delta<-TOL).mean()),zero_fraction=float((abs(delta)<=TOL).mean())))
    table('action_relative_gains.csv',relative)
    same=[]
    for k,ix in [(10,[1,4,7]),(20,[2,5,8]),(50,[3,6,9])]:
        ci=next(r for r in boot if r['comparison']=='same_budget' and r['budget']==k); best=ix[int(q[:,ix].mean(axis=0).argmax())]
        same.append(dict(k=k,best_static=f.ACTIONS[best].id,best_static_quality=float(q[:,best].mean()),oracle_quality=float(q[:,ix].max(axis=1).mean()),headroom=ci['point'],ci95_low=ci['ci95_low'],ci95_high=ci['ci95_high'],delta_quality=.005,interpretation='PROMISING_FOR_TRAINING' if ci['ci95_low']>.005 else 'LIMITED_HEADROOM',informative_queries=int((np.ptp(q[:,ix],axis=1)>TOL).sum())))
    table('same_budget_headroom.csv',same)
    oracle=[]; distribution=[]; soft=[]; per_query=[]
    for cap in config['budget_caps']:
        mask=costs*100<=cap
        for penalty in config['lambda_grid']:
            reward=f.reward(q,costs,penalty); joint=f.winners(reward,costs,mask); arange=np.arange(n); jointq=q[arange,joint]; jointr=reward[arange,joint]
            staticix=np.flatnonzero(mask)[np.argmax(reward[:,mask].mean(axis=0))]
            for family,ix in [('joint',list(range(10))),('prefix',[0,1,2,3]),('anchor',[0,4,5,6]),('coverage',[0,7,8,9])]:
                family_mask=mask&np.isin(np.arange(10),ix); win=f.winners(reward,costs,family_mask); weights=tie_weights(reward,family_mask)
                bestix=np.flatnonzero(family_mask)[np.argmax(reward[:,family_mask].mean(axis=0))]
                oracle.append(dict(cap=cap,penalty=penalty,family=family,mean_quality=float(q[arange,win].mean()),mean_reward=float(reward[arange,win].mean()),mean_pairs=float(costs[win].mean()*100),best_static=f.ACTIONS[bestix].id,best_static_quality=float(q[:,bestix].mean()),best_static_reward=float(reward[:,bestix].mean()),reward_headroom=float(reward[arange,win].mean()-reward[:,bestix].mean()),joint_minus_family_reward=float((jointr-reward[arange,win]).mean()),joint_minus_family_quality=float((jointq-q[arange,win]).mean()),cost_comparison='same cap; realized costs differ; see matched-cost frontier'))
                for j,a in enumerate(f.ACTIONS): distribution.append(dict(cap=cap,penalty=penalty,family=family,action=a.id,deterministic_count=int((win==j).sum()),tie_aware_count=float(weights[:,j].sum()),tie_aware_fraction=float(weights[:,j].mean())))
            targets=f.soft_targets(reward,mask,config['soft_target_temperature']); stored=np.load(IMPORTED/f'analysis/soft_targets_cap{cap}_lambda{penalty:g}.npy')
            require(np.allclose(targets,stored,rtol=0,atol=1e-12),'Soft target replay')
            require(np.allclose(reward,np.load(IMPORTED/f'analysis/reward_lambda_{penalty:g}.npy'),atol=TOL,rtol=0),'Reward replay')
            require(np.allclose(targets.sum(axis=1),1) and np.all(targets[:,~mask]==0),'Feasibility mask')
            ent=-(targets*np.log(np.maximum(targets,1e-300))).sum(axis=1); norm=ent/np.log(mask.sum()); maximum=targets.max(axis=1)
            weights=tie_weights(reward,mask)
            soft.append(dict(cap=cap,penalty=penalty,temperature=.1,feasible_actions=int(mask.sum()),entropy_mean=float(ent.mean()),normalized_entropy_mean=float(norm.mean()),maximum_probability_mean=float(maximum.mean()),near_uniform_fraction=float((norm>=.99).mean()),near_uniform_definition='entropy/log(feasible actions)>=0.99',quality_tie_fraction=float((np.ptp(q[:,mask],axis=1)<=TOL).mean()),reward_tie_fraction=float((np.ptp(reward[:,mask],axis=1)<=TOL).mean()),tied_winner_fraction=float(((weights>0).sum(axis=1)>1).mean())))
    table('oracle_summary.csv',oracle); table('joint_vs_budget_oracle.csv',oracle); table('strategy_distribution.csv',distribution); table('soft_target_diagnostics.csv',soft)
    # Saved offline Oracle LP: common realized cost constraint, outcome-aware upper bound.
    frontier=[]
    for ceiling in (3.,5.,7.5,10.,20.):
        for family,ix in [('joint',list(range(10))),('prefix',[0,1,2,3]),('anchor',[0,4,5,6]),('coverage',[0,7,8,9])]:
            row=matched_cost(q,costs,np.isin(np.arange(10),ix),ceiling/100)
            frontier.append(dict(family=family,mean_pairs_ceiling=ceiling,**row,scope='fractional outcome-aware nondeployable Oracle'))
    table('matched_cost_oracle.csv',frontier)
    diag=diagnostics(q,'FiQA')+diagnostics(sq,'SciFact'); table('supervision_diagnostics.csv',diag)
    for i,query_id in enumerate(ids):
        sortedq=np.sort(q[i]); per_query.append(dict(query_id=query_id,spread=float(np.ptp(q[i])),best_second_margin=float(sortedq[-1]-sortedq[-2]),tied_quality_winners=int(np.sum(abs(q[i]-q[i].max())<=TOL)),selection_gain_k10=float(q[i,[1,4,7]].max()-q[i,4]),selection_gain_k20=float(q[i,[2,5,8]].max()-q[i,5]),selection_gain_k50=float(q[i,[3,6,9]].max()-q[i,6])))
    table('per_query_supervision.csv',per_query)
    corr=np.corrcoef(q.T); table('action_correlation.csv',[dict(left=f.ACTIONS[j].id,right=f.ACTIONS[k].id,pearson=float(corr[j,k])) for j in range(10) for k in range(10)])
    # Descriptive feature associations: no hypothesis tests or feature selection.
    features=[]; shift=[]; assoc=[]; groups=[]
    for j,name in enumerate(f.SCHEMAS['FULL']):
        for dataset,array in [('FiQA',x),('SciFact',sx)]:
            v=array[:,j]; finite=v[np.isfinite(v)]; p5,median,p95=np.quantile(finite,[.05,.5,.95]); sd=float(finite.std(ddof=1))
            features.append(dict(dataset=dataset,feature=name,mean=float(finite.mean()),sd=sd,median=float(median),minimum=float(finite.min()),maximum=float(finite.max()),p5=float(p5),p95=float(p95),missing=int((~np.isfinite(v)).sum()),zero_fraction=float((finite==0).mean()),constant=bool(np.ptp(finite)<=TOL),near_constant=bool(sd<1e-8)))
        a=x[:,j]; b=sx[:,j]; a=a[np.isfinite(a)]; b=b[np.isfinite(b)]; scale=np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
        shift.append(dict(feature=name,standardized_mean_difference=float((a.mean()-b.mean())/scale) if scale>TOL else '',ks_distance=float(ks_2samp(a,b).statistic),wasserstein=float(wasserstein_distance(a,b)),comparison='independent TRAIN domains; descriptive only'))
        for label,target in [('anchor_minus_prefix10',q[:,4]-q[:,1]),('coverage_minus_prefix10',q[:,7]-q[:,1]),('selection_headroom10',q[:,[1,4,7]].max(axis=1)-q[:,4]),('joint_gain_static',q.max(axis=1)-q[:,5])]:
            valid=np.isfinite(x[:,j]); rho=float(spearmanr(x[valid,j],target[valid]).statistic) if np.ptp(x[valid,j])>TOL else None
            assoc.append(dict(feature=name,target=label,spearman=rho if rho is not None else '',scope='exploratory descriptive; no significance test or target-driven feature selection'))
        if name in ('top20_overlap','redundancy','score_entropy','concentration','sparse_dense_disagreement'):
            cut=float(np.nanmedian(x[:,j]))
            for label,mask in [('low',x[:,j]<=cut),('high',x[:,j]>cut)]:
                groups.append(dict(feature=name,group=label,median_cut=cut,queries=int(mask.sum()),anchor_minus_prefix10=float((q[mask,4]-q[mask,1]).mean()),coverage_minus_prefix10=float((q[mask,7]-q[mask,1]).mean()),selection_gain10=float((q[mask][:,[1,4,7]].max(axis=1)-q[mask,4]).mean())))
    table('feature_statistics.csv',features); table('domain_shift_analysis.csv',shift); table('feature_outcome_associations.csv',assoc); table('feature_groups.csv',groups)
    fc=[]
    for dataset,array in [('FiQA',x),('SciFact',sx)]:
        for j,name in enumerate(f.SCHEMAS['FULL']):
            for k,other in enumerate(f.SCHEMAS['FULL']):
                valid=np.isfinite(array[:,j])&np.isfinite(array[:,k]); value=np.corrcoef(array[valid,j],array[valid,k])[0,1]
                fc.append(dict(dataset=dataset,left=name,right=other,pearson=float(value) if np.isfinite(value) else ''))
    table('feature_correlations.csv',fc)
    subsets=read(F1/'learning_curve_subsets.json'); expected=nested_subsets(ids,[647,1500,3000,5500],[5401,5402,5403]); require(subsets==expected==read(IMPORTED/'learning_curve_subsets.json'),'Nested deterministic subsets')
    index={query_id:i for i,query_id in enumerate(ids)}; learning=[]
    for seed,by_size in subsets.items():
        previous=set()
        for size,row in sorted(by_size.items(),key=lambda item:int(item[0])):
            selected=row['query_ids']; require(len(set(selected))==int(size) and previous<=set(selected)<=set(ids),'Subset nesting'); previous=set(selected)
            ix=[index[v] for v in selected]; local=q[ix]; info=np.ptp(local,axis=1)>TOL
            learning.append(dict(seed=seed,size=int(size),informative_count=int(info.sum()),informative_fraction=float(info.mean()),selection10_informative_count=int((np.ptp(local[:,[1,4,7]],axis=1)>TOL).sum()),selection20_informative_count=int((np.ptp(local[:,[2,5,8]],axis=1)>TOL).sum()),selection50_informative_count=int((np.ptp(local[:,[3,6,9]],axis=1)>TOL).sum()),query_order_sha256=identity(selected),train_only=True,deterministic=True,outcome_based_sampling=False))
    table('learning_curve_readiness.csv',learning)
    # Cross-domain table uses actual SciFact outputs, never constants from the prompt.
    sci_static=list(csv_rows(R1/'strategy_summary.csv')); sci_same=list(csv_rows(R1/'same_budget_headroom.csv')); sci_oracle=list(csv_rows(R1/'oracle_summary.csv'))
    comparison=[]
    def add(metric: str, scifact: object, fiqa: object, interpretation: str) -> None:
        comparison.append(dict(metric=metric,scifact=scifact,fiqa=fiqa,interpretation=interpretation))
    complete=read(BASE/'verification/completeness_report.json')
    sqrel=list(csv_rows(ROOT/'data/scifact/qrels/train_split.tsv','\t'))
    add('corpus_documents',read(R1/'resource_integrity.json')['embeddings']['shape'][0],complete['documents'],'domain difference')
    add('TRAIN_queries',len(sq),n,'independent samples')
    add('TRAIN_qrel_rows',len(sqrel),complete['qrel_rows'],'judgment density differs')
    add('mean_judged_relevant_per_query',sum(float(r['score'])>0 for r in sqrel)/len(sq),complete['qrel_rows']/n,'positive qrels; FiQA all positive verified')
    add('candidate_pool_size',100,100,'exact contract')
    add('CE_coverage',read(R1/'resource_integrity.json')['train_candidate_pairs'],complete['unique_ce_scores'],'SciFact OBSERVED_ONLY; FiQA saved execution verified')
    # Physical TRAIN candidate input only; do not scan mixed outcome caches.
    from improvement.pooladapt_router.src.cache_adapter import load_pools, load_qrels
    scipools=load_pools(sq_ids); scirel=load_qrels(sq_ids)
    sr=[]
    for query_id in sq_ids:
        positives={d for d,v in scirel[query_id].items() if v>0}; sr.append(len({c.doc_id for c in scipools[query_id]}&positives)/len(positives))
    add('candidate_pool_recall100',float(np.mean(sr)),complete['candidate_pool_recall100'],'not raw method superiority across domains')
    for a in static:
        s=next(r for r in sci_static if r['action_id']==a['action']); add(a['action']+'_ndcg10',s['ndcg_at_10'],a['ndcg_at_10'],'domain-specific observed quality')
    add('best_static',max(sci_static,key=lambda r:float(r['ndcg_at_10']))['action_id'],max(static,key=lambda r:r['ndcg_at_10'])['action'],'observed mean; not superiority test')
    for row in same:
        s=next(r for r in sci_same if int(r['budget'])==row['k']); add(f'selection_headroom_k{row["k"]}',s['headroom'],row['headroom'],'nondeployable Oracle; independent query samples')
        add(f'selection_oracle_k{row["k"]}',s['oracle_quality'],row['oracle_quality'],'nondeployable Oracle')
    for metric in ('informative_count','informative_fraction','identical_fraction','all_zero_fraction'):
        add(metric,next(r['value'] for r in diag if r['dataset']=='SciFact' and r['metric']==metric),next(r['value'] for r in diag if r['dataset']=='FiQA' and r['metric']==metric),'quality differences, not cost-induced rewards')
    # Compute both domains with one exact frozen rule for tie-aware and budget summaries.
    for dataset,values in [('SciFact',sq),('FiQA',q)]:
        win=f.winners(values,costs,np.ones(10,dtype=bool)); weights=tie_weights(values,np.ones(10,dtype=bool))
        summary=dict(joint_headroom=float(values.max(axis=1).mean()-values.mean(axis=0).max()),budget_prefix_headroom=float(values[:,:4].max(axis=1).mean()-values[:,:4].mean(axis=0).max()),joint_mean_realized_pairs=float(costs[win].mean()*100),oracle_action_entropy=float(-np.sum(weights.mean(axis=0)*np.log(np.maximum(weights.mean(axis=0),1e-300)))))
        target=f.soft_targets(values,np.ones(10,dtype=bool),.1); summary['soft_target_entropy']=float(-(target*np.log(np.maximum(target,1e-300))).sum(axis=1).mean())
        summary['variable_features']=sum(r['dataset']==dataset and not r['near_constant'] for r in features)
        for key,value in summary.items():
            existing=next((r for r in comparison if r['metric']==key),None)
            if existing is None: add(key,value if dataset=='SciFact' else '',value if dataset=='FiQA' else '','cap50 lambda0; ties shared where applicable')
            else: existing[dataset.lower()]=value
    # Independent-domain intervals for differences in headroom: never pair query IDs.
    cross=[]; rng=np.random.default_rng(5401)
    for k,ix in [(10,[1,4,7]),(20,[2,5,8]),(50,[3,6,9])]:
        fq=q[:,ix]; sc=sq[:,ix]; samples=np.empty(10000)
        for start in range(0,10000,100):
            fi=rng.integers(0,len(fq),size=(100,len(fq))); si=rng.integers(0,len(sc),size=(100,len(sc)))
            fw=np.array([np.bincount(row,minlength=len(fq))/len(fq) for row in fi]); sw=np.array([np.bincount(row,minlength=len(sc))/len(sc) for row in si])
            samples[start:start+100]=(fw@fq.max(axis=1)-(fw@fq).max(axis=1))-(sw@sc.max(axis=1)-(sw@sc).max(axis=1))
        low,high=np.quantile(samples,[.025,.975]); point=float(fq.max(axis=1).mean()-fq.mean(axis=0).max()-sc.max(axis=1).mean()+sc.mean(axis=0).max())
        cross.append(dict(k=k,fiqa_minus_scifact_headroom=point,ci95_low=float(low),ci95_high=float(high),resamples=10000,seed=5401,sampling='independent domain queries; best static refit separately',interpretation='exploratory domain difference; not causal sample-size evidence'))
    table('cross_domain_headroom_uncertainty.csv',cross,'comparison')
    add('FiQA_learned_Router_result','see historical R2 TRAIN OOF','N/A','FiQA Router not trained; no direct learned-model comparison')
    r2a=next(r for r in csv_rows(R2/'r2a/quality_comparison.csv') if r['method']=='M2_FULL')
    r2b=next(r for r in csv_rows(R2/'r2b/reward_comparison.csv') if r['method']=='M2_FULL' and int(r['budget_cap'])==50 and float(r['penalty'])==.05)
    for metric,key,row in [('R2A_primary_Ridge_ndcg','ndcg_at_10',r2a),('R2A_delta_Anchor10','delta_vs_anchor10',r2a),('R2B_primary_Joint_Ridge_ndcg','ndcg_at_10',r2b),('R2B_primary_Joint_Ridge_pairs','mean_ce_pairs',r2b),('R2B_primary_Joint_Ridge_reward','mean_reward',r2b)]:
        add(metric,row[key],'N/A','Historical SciFact TRAIN OOF reference only; FiQA model not trained')
    table('scifact_vs_fiqa_comparison.csv',comparison,'comparison')
    summary=dict(static=static,same=same,oracle=oracle,soft=soft,diagnostics=diag,comparison=comparison,learning=learning,statistics=stats)
    atomic(BASE/'analysis/summary.json',summary)
    return summary


def main() -> None:
    """Run explicitly selected local analysis stage; retain import immutability."""
    for folder in ('verification','analysis','comparison','figures','reports'): (BASE/folder).mkdir(parents=True,exist_ok=True)
    stage=sys.argv[1] if len(sys.argv)>1 else 'verify'
    if stage=='verify': print(json.dumps(verify_saved(),indent=2))
    elif stage=='analyze': run_analysis()
    else: raise SystemExit('Use verify or analyze')


if __name__=='__main__': main()
