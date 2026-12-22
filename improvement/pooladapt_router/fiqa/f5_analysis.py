"""F5 cache adapters, consolidated statistics and figures; never neural inference."""
from __future__ import annotations

from collections import Counter
import csv
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import time
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from . import f5 as c
from .common import atomic, csv_rows, identity, read, require, sha
from .cohort import extract_queries
from ..src import cache_adapter as ca
from ..src.router_statistics import holm
from src.evaluation.phase2_inputs import pace_order
from src.retrieval.bm25 import tokenize


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a small union-schema table, retaining missing values explicitly."""
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def lexical_statistics(corpus: dict) -> SimpleNamespace:
    """Derive only BM25 corpus statistics, not retrieval or embeddings.

    Preserve rank_bm25's insertion-order IDF accumulation and negative-IDF floor.
    The existing pace_order consumes this narrow interface without get_scores.
    """
    df = {}; total = 0
    for doc in corpus.values():
        words = tokenize(str(doc.get('title', '')) + ' ' + str(doc.get('text', '')))
        total += len(words)
        for word in dict.fromkeys(words):
            df[word] = df.get(word, 0) + 1
    n = len(corpus)
    idf = {w: math.log(n - freq + .5) - math.log(freq + .5) for w, freq in df.items()}
    floor = .25 * sum(idf.values()) / len(idf)
    idf = {w: floor if value < 0 else value for w, value in idf.items()}
    return SimpleNamespace(_index=SimpleNamespace(idf=idf, k1=1.5, b=.75, avgdl=total/n))


def validation_scores(ids: list[str], pools: dict) -> dict:
    """A separate validation adapter keeps historical TRAIN-only guards intact."""
    result = {q: {} for q in ids}
    for row in csv_rows(ca.PATHS['ce_cache']):
        q = row['query_id']
        if q not in result:
            continue
        rank = int(row['rrf_rank']); d = row['doc_id']; value = float(row['ce_score'])
        require(row['split'] == 'VALIDATION' and 1 <= rank <= 100, 'Validation CE split/rank')
        require(pools[q][rank-1].doc_id == d and d not in result[q] and np.isfinite(value), 'CE alignment/duplicate/nonfinite')
        result[q][d] = value
    require(all(set(result[q]) == {x.doc_id for x in pools[q]} for q in ids), 'Incomplete validation CE')
    return result


def judgments(dataset: str, ids: list[str]) -> dict:
    """Read only the explicitly authorized physical validation/dev qrel file."""
    path = c.ROOT / ('data/scifact/qrels/validation.tsv' if dataset == 'scifact' else 'data/fiqa/qrels/dev.tsv')
    result = {q: {} for q in ids}
    for r in csv_rows(path, '\t'):
        q, d, v = r['query-id'], r['corpus-id'], float(r['score'])
        require(q in result and d not in result[q] and np.isfinite(v) and v >= 0, 'Qrel scope/duplicate/value')
        result[q][d] = v
    require(all(any(v > 0 for v in r.values()) for r in result.values()), 'Missing positive qrel')
    return result


def paired(difference: np.ndarray) -> dict:
    """Reuse the frozen 10k bootstrap/sign-randomization numerical helper."""
    from .f2_f3 import bootstrap_means
    lo, hi, p = bootstrap_means(difference[:, None])
    return dict(difference=float(difference.mean()), paired_sd=float(difference.std(ddof=1)),
        ci95_low=float(lo[0]), ci95_high=float(hi[0]), raw_p=float(p[0]),
        wins=int((difference > 1e-12).sum()), losses=int((difference < -1e-12).sum()), ties=int((abs(difference) <= 1e-12).sum()),
        direction='positive' if difference.mean() > 0 else 'negative' if difference.mean() < 0 else 'zero',
        reaches_practical_delta=bool(difference.mean() >= .005), ci_supports_practical_delta=bool(lo[0] > .005),
        draws=10000, seed=5401)


def statistical_rows(dataset: str, names: list[str], values: np.ndarray) -> list[dict]:
    """Keep the four primary slots and each secondary family fixed under missingness."""
    specifications = []
    for k in (10, 20, 50):
        specifications.append((f'C{1 if dataset=="fiqa" else 3}' if k == 10 else f'C{2 if dataset=="fiqa" else 4}' if k == 20 else dataset+'_K50',
                               'primary' if k != 50 else 'K50_descriptive', 'anchor', 'prefix', k))
        for other in ('pace', 'coverage', 'random'):
            specifications.append((f'{dataset}_anchor_{other}_{k}', other, 'anchor', other, k))
        for variant in c.ABLATIONS:
            specifications.append((f'{dataset}_{variant}_{k}', 'ablation', variant, 'anchor', k))
    rows = []
    for ident, family, left, right, k in specifications:
        d = values[:, names.index(f'{left}_{k}'), 0] - values[:, names.index(f'{right}_{k}'), 0]
        r = dict(dataset=dataset, comparison=ident, family=family, method=f'{left}_{k}', baseline=f'{right}_{k}', metric='ndcg_at_10',
                 status='EVALUATED_SUPPLEMENTARY' if dataset == 'scifact' else 'EVALUATED', n=len(d), **paired(d))
        rows.append(r)
    family_sizes = dict(primary=4, pace=6, coverage=6, random=6, ablation=36)
    for family, total in family_sizes.items():
        members = [r for r in rows if r['family'] == family]
        adjusted = holm([r['raw_p'] for r in members] + [1.] * (total - len(members)))
        for r, value in zip(members, adjusted):
            r.update(holm_p=value, family_size=total, family_status='PARTIAL_MISSING_FIQA_P_RESERVED_1', independent_validation=False if dataset == 'scifact' else None)
    for r in rows:
        if r['family'] == 'K50_descriptive':
            r.update(holm_p=None, family_size=0, family_status='DESCRIPTIVE_EXPLORATORY_NO_CORRECTED_CLAIM')
    return rows


def run_scifact() -> tuple[list[dict], list[dict]]:
    """Replay all 162 frozen validation queries with their existing 16,200 CE scores."""
    m = c.check_freeze(); ids = m['protocol']['cohorts']['scifact']
    meta = read(ca.PATHS['ce_metadata']); validation = read(ca.PATHS['ce_validation'])
    require(meta['cache_status'] == validation['baseline_parity']['status'] == 'PASSED', 'Historical CE validation')
    require(sha(ca.PATHS['candidate_features']) == meta['candidate_features']['sha256'], 'Historical pool SHA')
    vectors, mapping, emb_meta = ca.embeddings()
    pools = ca.load_pools(ids)
    queries = {r['query_id']: r['query'] for r in extract_queries(c.ROOT/'data/scifact/queries.jsonl', ids)}
    corpus = {}
    with (c.ROOT/'data/scifact/corpus.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line); corpus[r['_id']] = r
    started = time.perf_counter(); bm25 = lexical_statistics(corpus); lexical_seconds = time.perf_counter()-started
    # Select from pure retrieval inputs before loading validation scores or qrels.
    chosen = []; timings = {}; overlap = []
    for qi, q in enumerate(ids):
        pool = pools[q]; pids = [x.doc_id for x in pool]
        samples = {}
        for repeat in range(4):
            a = time.perf_counter(); v = np.asarray(vectors[[mapping[d] for d in pids]], dtype=np.float64)
            b = time.perf_counter(); v = v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            sim = np.clip(v@v.T, 0, 1); e = time.perf_counter()
            one = {'embedding_lookup': (b-a)*1000, 'similarity_feature': (e-b)*1000}
            for policy in ('prefix', 'anchor', 'coverage'):
                a = time.perf_counter(); c.order(pool, policy, sim); one[policy] = (time.perf_counter()-a)*1000
            enriched = [dict(id=d, rrf_score=x.rrf_score, **{k: corpus[d].get(k, '') for k in ('title','text')}) for d, x in zip(pids, pool)]
            a = time.perf_counter(); pace = [r['id'] for r in pace_order(queries[q], enriched, bm25)]; one['pace'] = (time.perf_counter()-a)*1000
            if repeat:
                for key, value in one.items(): samples.setdefault(key, []).append(value)
        for key, values in samples.items(): timings.setdefault(key, []).append(float(np.mean(values)))
        selection = c.selections(pool, sim, pace, q); chosen.append(selection)
        if qi % 40 == 0: print('Selected SciFact', qi+1, '/', len(ids), flush=True)
    names = list(chosen[0]); scores = validation_scores(ids, pools); qrels = judgments('scifact', ids)
    outcomes = np.empty((len(ids), len(names), 3)); selected_indices = np.full((len(ids), len(names), 5, 100), -1, dtype=np.int16)
    diagnostics = np.empty((len(ids), len(names), 6)); pool_recall = []
    baseline_parity = 0
    historic = read(c.ROOT/'results/phase2/development_reranking/validation/reranking_results.json')
    old_full = {r['query_id']: r['document_ids'] for r in historic['methods']['full_rerank']['predictions']}
    for i, q in enumerate(ids):
        pids = [x.doc_id for x in pools[q]]; index = {d: j for j,d in enumerate(pids)}
        positive = {d for d,v in qrels[q].items() if v > 0}
        pool_recall.append(len(set(pids)&positive)/len(positive))
        full = c.reconstruct(pids, pids, scores[q]); baseline_parity += full[:10] == old_full[q]
        for j, name in enumerate(names):
            values = []; diags = []
            for rep, s in enumerate(chosen[i][name]):
                k = 0 if name == 'skip' else len(s)
                require(len(s) == len(set(s)) and set(s) <= set(pids), 'Selected candidate alignment')
                if name not in ('skip', 'full_100'): require(len(s) == int(name.rsplit('_',1)[1]), 'Exact K')
                selected_indices[i,j,rep,:len(s)] = [index[d] for d in s]
                ranked = pids if name == 'skip' else c.reconstruct(pids, s, scores[q])
                values.append(c.metrics(ranked, qrels[q]))
                reference = set(pids[:k]); sel = set(s) if k else set()
                gain, loss = sel-reference, reference-sel
                diags.append([len(sel&reference)/len(sel|reference) if sel|reference else 1., len(gain), len(gain&positive), len(loss&positive), len(gain)/k if k else 0., len(sel&positive)])
            outcomes[i,j] = np.mean(values, axis=0); diagnostics[i,j] = np.mean(diags, axis=0)
    require(baseline_parity == len(ids), 'Cached Full ranking parity failed')
    stats = statistical_rows('scifact', names, outcomes)
    summary = []
    for j,name in enumerate(names):
        k = 0 if name == 'skip' else int(name.rsplit('_',1)[1])
        row = dict(dataset='scifact', split='VALIDATION', status='EVALUATED_SUPPLEMENTARY', method=name, n=len(ids), logical_ce_pairs=k,
            ce_pair_reduction=1-k/100, ndcg_at_10=float(outcomes[:,j,0].mean()), recall_at_10=float(outcomes[:,j,1].mean()), mrr_at_10=float(outcomes[:,j,2].mean()),
            pool_recall_at_100=float(np.mean(pool_recall)), ndcg_minus_full=float(np.mean(outcomes[:,j,0]-outcomes[:,names.index('full_100'),0])),
            jaccard_prefix=float(diagnostics[:,j,0].mean()), unique_gains=float(diagnostics[:,j,1].mean()), judged_relevant_gains=float(diagnostics[:,j,2].mean()),
            judged_relevant_losses=float(diagnostics[:,j,3].mean()), outside_prefix_fraction=float(diagnostics[:,j,4].mean()), selected_judged_relevant=float(diagnostics[:,j,5].mean()),
            unjudged_interpretation='Unjudged is not confirmed irrelevant', physical_ce_calls=0, real_inference_latency=None)
        policy = name.rsplit('_',1)[0]
        if policy in timings:
            values = np.array(timings[policy]); feature = np.array(timings['embedding_lookup'])+np.array(timings['similarity_feature']) if policy in ('anchor','coverage') else np.zeros(len(ids))
            row.update(selector_order_mean_ms=float(values.mean()), selector_total_mean_ms=float((values+feature).mean()), selector_total_p50_ms=float(np.median(values+feature)), selector_total_p95_ms=float(np.quantile(values+feature,.95)))
        summary.append(row)
    np.savez_compressed(c.OUT/'per_query_outcomes.npz', dataset=np.array('scifact'), query_ids=np.array(ids), methods=np.array(names), metrics=outcomes,
        metric_names=np.array(['ndcg_at_10','recall_at_10','mrr_at_10']), selected_rrf_indices=selected_indices,
        selection_diagnostics=diagnostics, diagnostic_names=np.array(['jaccard_prefix','gains','judged_relevant_gains','judged_relevant_losses','outside_prefix_fraction','selected_judged_relevant']),
        pool_recall_at_100=np.array(pool_recall), pool_doc_ids=np.array([[x.doc_id for x in pools[q]] for q in ids]),
        **{'timing_'+k:np.array(v) for k,v in timings.items()})
    m.update(status='LOCAL_COMPLETE_FIQA_DEV_PENDING', decision='E_PENDING_VALIDATION_RESOURCES', scifact_complete_queries=len(ids), scifact_ce_pairs_reused=16200,
        scifact_full_top10_historical_exact_parity=baseline_parity, embeddings=emb_meta, lexical_statistics_seconds=lexical_seconds,
        timing_scope='Warm cached CPU; three measured repeats/query after one warmup; full ordering shared across budgets; preprocessing lexical corpus statistics once; no CE/GPU inference',
        environment=dict(python=platform.python_version(), platform=platform.platform(), packages={p:importlib.metadata.version(p) for p in ('numpy','scipy','matplotlib','threadpoolctl')}, cpu_threads=1))
    try:
        import psutil
        m['process_rss_bytes_at_end']=psutil.Process().memory_info().rss
        m['available_ram_bytes_at_end']=psutil.virtual_memory().available
    except ImportError: m['process_rss_bytes_at_end']=None
    paths = [ca.PATHS[k] for k in ('candidate_features','ce_cache','ce_metadata','ce_validation','corpus','embeddings','embedding_ids','embedding_manifest','embedding_receipt')]
    paths += [c.ROOT/'data/scifact/qrels/validation.tsv', c.ROOT/'data/scifact/splits/validation_query_ids.txt', c.ROOT/'data/fiqa/qrels/dev.tsv']
    m['verified_inputs']={str(p.relative_to(c.ROOT)).replace('\\','/'):dict(sha256=sha(p),bytes=p.stat().st_size) for p in paths}
    atomic(c.OUT/'manifest.json',m)
    for name in ['skip', 'full_100']+[f'{p}_{k}' for p in ('prefix','random','pace','anchor','coverage') for k in (10,20,50)]:
        summary.append(dict(dataset='fiqa', split='DEV', status='PENDING_MISSING_RETRIEVAL_QUERY_EMBEDDINGS_CE', method=name, n=500, physical_ce_calls=0))
    for ident,k in [('C1',10),('C2',20)]:
        stats.append(dict(dataset='fiqa', comparison=ident, family='primary', method=f'anchor_{k}', baseline=f'prefix_{k}', metric='ndcg_at_10',status='PENDING',n=500,family_size=4,raw_p=None,holm_p=None))
    write_csv(c.OUT/'validation_results.csv',summary)
    write_csv(c.OUT/'statistical_results.csv',stats)
    write_csv(c.OUT/'ablation_results.csv',[r for r in stats if r['family']=='ablation'])
    figures(summary,stats)
    return summary,stats


def figures(rows: list[dict], stats: list[dict]) -> None:
    """Four consolidated PNGs display actual SciFact replay; FiQA stays pending."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=c.OUT/'figures';out.mkdir(exist_ok=True)
    rows=[r for r in rows if r['dataset']=='scifact']; by={r['method']:r for r in rows}
    plt.rcParams.update({'font.size':9,'figure.dpi':130})
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,metric in zip(axes,['ndcg_at_10','recall_at_10','mrr_at_10']):
        for policy in ('prefix','random','pace','anchor','coverage'):
            ax.plot([10,20,50],[by[f'{policy}_{k}'][metric] for k in (10,20,50)],marker='o',label=policy)
        ax.axhline(by['full_100'][metric],color='black',linestyle='--',label='Full100');ax.set(xlabel='Logical CE pairs/query',ylabel=metric)
    axes[-1].legend(fontsize=7);fig.suptitle('SciFact VALIDATION n=162 — supplementary; FiQA DEV pending');fig.tight_layout();fig.savefig(out/'strategy_comparison.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for policy in ('prefix','random','pace','anchor','coverage'):
        axes[0].plot([10,20,50],[by[f'{policy}_{k}']['ndcg_at_10'] for k in (10,20,50)],'o-',label=policy)
    axes[0].scatter([100],[by['full_100']['ndcg_at_10']],color='black',label='Full100');axes[0].set(xlabel='Logical CE pairs/query',ylabel='nDCG@10');axes[0].legend(fontsize=7)
    policies=['prefix','pace','anchor','coverage'];axes[1].bar(policies,[by[p+'_10']['selector_total_mean_ms'] for p in policies]);axes[1].set(ylabel='Warm CPU selection total (ms/query)',xlabel='Full ordering, shared across K')
    fig.suptitle('SciFact cached replay — logical cost and CPU overhead, no GPU latency claim');fig.tight_layout();fig.savefig(out/'quality_cost_frontier.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,k in zip(axes,(10,20,50)):
        rs=[r for r in stats if r['family']=='ablation' and r['method'].endswith('_'+str(k))]
        y=np.arange(len(rs));means=np.array([r['difference'] for r in rs]);lo=np.array([r['ci95_low'] for r in rs]);hi=np.array([r['ci95_high'] for r in rs])
        ax.errorbar(means,y,xerr=np.array([means-lo,hi-means]),fmt='o');ax.axvline(0,color='gray');ax.set(yticks=y,yticklabels=[r['method'].rsplit('_',1)[0] for r in rs],xlabel='Δ nDCG vs full Anchor; paired95%CI',title=f'K={k}')
    fig.suptitle('SciFact supplementary ablations — missing FiQA members reserved in Holm family');fig.tight_layout();fig.savefig(out/'anchor_ablation.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for p in ('pace','anchor','coverage'):
        axes[0].plot([10,20,50],[by[f'{p}_{k}']['outside_prefix_fraction'] for k in (10,20,50)],'o-',label=p)
        axes[1].plot([10,20,50],[by[f'{p}_{k}']['judged_relevant_gains']-by[f'{p}_{k}']['judged_relevant_losses'] for k in (10,20,50)],'o-',label=p)
        axes[2].plot([10,20,50],[by[f'{p}_{k}']['jaccard_prefix'] for k in (10,20,50)],'o-',label=p)
    for ax,label in zip(axes,['Fraction outside Prefix-K','Net judged-relevant gains/query','Jaccard with Prefix-K']):ax.set(xlabel='K',ylabel=label)
    axes[-1].legend();fig.suptitle('SciFact selection diagnostics — unjudged documents are not confirmed irrelevant');fig.tight_layout();fig.savefig(out/'candidate_selection_analysis.png');plt.close(fig)


def enrich_ablations() -> None:
    """Add Anchor-relative selection overlap and separately scoped CPU timing."""
    c.check_freeze()
    with np.load(c.OUT/'per_query_outcomes.npz',allow_pickle=False) as z:data={key:z[key] for key in z.files}
    ids=data['query_ids'].tolist();names=data['methods'].tolist();pools=ca.load_pools(ids);vectors,mapping,_=ca.embeddings()
    timings={variant:[] for variant in ('anchor',*c.ABLATIONS)}
    for q in ids:
        pool=pools[q];v=np.asarray(vectors[[mapping[x.doc_id] for x in pool]],dtype=np.float64)
        v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12);sim=np.clip(v@v.T,0,1)
        for variant in timings:
            measured=[]
            for repeat in range(4):
                start=time.perf_counter()
                c.order(pool,'anchor',sim) if variant=='anchor' else c.ablate(pool,sim,variant)
                if repeat:measured.append((time.perf_counter()-start)*1000)
            timings[variant].append(float(np.mean(measured)))
    rows=list(csv_rows(c.OUT/'ablation_results.csv'))
    for r in rows:
        name=r['method'];variant,budget=name.rsplit('_',1);j=names.index(name);b=names.index('anchor_'+budget)
        overlaps=[]
        for i in range(len(ids)):
            left=set(data['selected_rrf_indices'][i,j,0]);right=set(data['selected_rrf_indices'][i,b,0]);left.discard(-1);right.discard(-1)
            overlaps.append(len(left&right)/len(left|right))
        r.update(jaccard_full_anchor=float(np.mean(overlaps)),ordering_mean_ms=float(np.mean(timings[variant])),
            ordering_p50_ms=float(np.median(timings[variant])),ordering_p95_ms=float(np.quantile(timings[variant],.95)),
            ordering_minus_anchor_mean_ms=float(np.mean(np.asarray(timings[variant])-np.asarray(timings['anchor']))),
            timing_scope='Separate warm cached matrix benchmark; identical validation path; ablation adapter includes extra original-order validation; not a pure arithmetic cost estimate')
    write_csv(c.OUT/'ablation_results.csv',rows)
    for key,value in timings.items():data['ablation_ordering_ms_'+key]=np.array(value)
    np.savez_compressed(c.OUT/'per_query_outcomes.npz',**data)


def audit_and_reports() -> None:
    """Consolidate actual-source provenance and readable research conclusions."""
    import ast
    from datetime import datetime,timezone
    m=c.check_freeze();rows=list(csv_rows(c.OUT/'validation_results.csv'));stats=list(csv_rows(c.OUT/'statistical_results.csv'))
    by={r['method']:r for r in rows if r['dataset']=='scifact'};primary={r['comparison']:r for r in stats if r['family']=='primary'}
    # The paper column is intentionally terse; full equations are in the audit.
    mechanisms=[
      ('Research objective','EF+pressure budgeting','Lexical EF only','Fixed-K pool subset','Fixed-K semantic coverage','ADAPTED_FROM_PACE'),
      ('Retrieval','SPLADE-v3','BM25+MiniLM+RRF60','Same frozen hybrid pool','Same frozen hybrid pool','PROJECT_SPECIFIC_MODIFICATION'),
      ('Candidate representation','Nonnegative SPLADE','BM25 document factors','MiniLM384 vectors+ranks','MiniLM384 candidate facets','PROJECT_SPECIFIC_MODIFICATION'),
      ('Sparse versus dense','SPLADE sparse semantic','Lexical sparse term factors','Dense cosine plus sparse/dense source ranks','Dense cosine plus RRF weights','PROJECT_SPECIFIC_MODIFICATION'),
      ('Anchors','All-candidate soft weights','Absent','1-2 forced source leaders','Absent','PROJECT_SPECIFIC_MODIFICATION'),
      ('Anchor contribution','Leave-self-out refinement','Absent','Equal mean similarity','Absent','PROJECT_SPECIFIC_MODIFICATION'),
      ('Similarity','Document similarity','None','clip(float64 normalized dot,0,1)','Same as Anchor','EXISTING_STANDARD_TECHNIQUE'),
      ('Coverage','Paper Eq1','sum_t IDF_t max_i rho_i*BM25factor_it','Absent','sum_j normalizedRRF_j max_i rho_i*cos_ij','ADAPTED_FROM_PACE'),
      ('Diversity','Marginal coverage','Diminishing returns per term','No diversity penalty','Diminishing returns per candidate facet','EXISTING_STANDARD_TECHNIQUE'),
      ('Candidate scoring','Paper Eq3+9','Lexical marginal gain','0.5*minmaxRRF+0.5*anchorMean','Semantic marginal gain','PROJECT_SPECIFIC_MODIFICATION'),
      ('Selection','Greedy marginal gain','Full greedy order then K','Forced seeds then static sort','Greedy first50 then original tail','PROJECT_SPECIFIC_MODIFICATION'),
      ('Query dependency','q(v) and relevance','Query term weights','Indirect through retrieved pool/ranks','Indirect through pool/RRF weights','PROJECT_SPECIFIC_MODIFICATION'),
      ('Pool dependency','Soft anchors+coverage','RRF minmax+term maxima','Source seeds+minmax+similarity','Pool facets+weights+maxima','ADAPTED_FROM_PACE'),
      ('Budget','Pressure-adaptive','Externally fixed K','Externally fixed K10/20/50','Externally fixed K10/20/50','PROJECT_SPECIFIC_MODIFICATION'),
      ('CE requirements','Pre/post refinement variants','No CE during selection','No CE during selection','No CE during selection','EXISTING_STANDARD_TECHNIQUE'),
      ('Complexity','Greedy+soft anchors','O(N^2*queryTerms) full ordering','O(N^2*d+NlogN),spaceO(N^2+Nd)','O(N^2*d+K*N^2),spaceO(N^2+Nd)','PROJECT_SPECIFIC_MODIFICATION'),
      ('Integration','RAG serving','Pre-CE selector baseline','Research cache replay,not production','Research cache replay,not production','PROJECT_SPECIFIC_MODIFICATION'),
      ('Preprocessing','Paper Eq5-9','rank_bm25 tokenizer/IDF,rho epsilon1e-8','float64 re-L2;rho epsilon1e-8','Same vectors and rho as Anchor','PROJECT_SPECIFIC_MODIFICATION'),
      ('Mathematical equivalence','Reference objective','Same max-over-dimensions template after changing inputs/coefficient;not original mapping','Not equivalent to greedy coverage','Weighted facility-location exactly on fixed matrix','MATHEMATICALLY_EQUIVALENT'),
      ('Reference code parity','Author implementation not located','Local code inspected','Local source and FiQA AST parity tested','Local source and FiQA AST parity tested','UNVERIFIED'),
    ]
    write_csv(c.OUT/'mechanism_comparison.csv',[dict(mechanism=x[0],original_pace=x[1],project_pace_ef=x[2],anchor=x[3],coverage=x[4],classification=x[5],
        reference='https://arxiv.org/html/2608.25115v1#S3.SS1',reference_code='UNVERIFIED_NOT_LOCATED',
        pace_source='src/baselines/pace_ef.py:evidence_frontload:60-94;src/evaluation/phase2_inputs.py:pace_order:49-64',
        anchor_source='improvement/pooladapt_router/src/strategies.py:order:44-56',coverage_source='improvement/pooladapt_router/src/strategies.py:order:57-67',
        classification_scope='Specific local mechanism; not paper-wide novelty; equivalence row applies to Coverage/facility-location only') for x in mechanisms])
    paths=['improvement/pooladapt_router/src/strategies.py','improvement/pooladapt_router/src/cache_adapter.py','improvement/pooladapt_router/scripts/run_r1.py',
        'improvement/pooladapt_router/fiqa/engine.py','improvement/pooladapt_router/fiqa/frozen_core.py','improvement/pooladapt_router/fiqa/package.py',
        'src/baselines/pace_ef.py','src/evaluation/phase2_inputs.py','src/baselines/sage_slo.py','src/pooladapt/selector.py','src/agent/workflow.py',
        'src/retrieval/dense.py','src/retrieval/bm25.py','src/retrieval/rrf.py','src/evaluation/retrieval_metrics.py',
        'improvement/improvement_3/evaluation/auto_threshold.py','improvement/improvement_3/evaluation/auto_replay.py',
        'experiments/run_phase2_evaluation.py','experiments/run_pooladapt.py','experiments/run_sage_slo.py',
        'improvement/pooladapt_router/fiqa/f5.py','improvement/pooladapt_router/fiqa/f5_analysis.py','improvement/pooladapt_router/fiqa/f5_kaggle.py','improvement/pooladapt_router/fiqa/test_f5.py']
    evidence=[]
    for name in paths:
        p=c.ROOT/name;source=p.read_text(encoding='utf-8-sig');lines=source.splitlines();tree=ast.parse(source)
        evidence.append(dict(path=name,sha256=sha(p),basis='Actual working-tree source, including untracked files',
            symbols=[dict(name=node.name,first_line=node.lineno,last_line=node.end_lineno,excerpt='\n'.join(lines[node.lineno-1:min(node.end_lineno,node.lineno+5)]))
                for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef))]))
    m['source_evidence']=evidence
    m['resources']=[
        dict(resource='SciFact validation IDs162',classification='DIRECT_REUSE',path='data/scifact/splits/validation_query_ids.txt'),
        dict(resource='FiQA DEV IDs500/qrel rows1238',classification='DIRECT_REUSE',path='data/fiqa/qrels/dev.tsv',qrels_transferred=False),
        dict(resource='SciFact pool16200 retrieval rows',classification='REUSE_WITH_ADAPTER',path='results/phase2/01_candidate_logging/candidate_features.csv',adapter='load_pools filters authorized IDs before materialization'),
        dict(resource='SciFact full CE16200',classification='REUSE_WITH_ADAPTER',path='improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv',adapter='F5 separate validation-only loader; historical TRAIN loader unchanged',verified_full_top10_parity=162),
        dict(resource='SciFact Development reranking JSON',classification='INCOMPATIBLE',path='results/phase2/development_reranking/validation/reranking_results.json',reason='Top10 IDs only; used for parity, not as full CE score cache'),
        dict(resource='SciFact corpus vectors5183x384',classification='DIRECT_REUSE',path=str(ca.EMB.relative_to(c.ROOT)).replace('\\','/'),contract=m['embeddings']),
        dict(resource='SciFact query embeddings',classification='MISSING',blocking=False,reason='Not needed to replay an existing pool'),
        dict(resource='FiQA corpus vectors57638x384',classification='DIRECT_REUSE',path='results/cross_domain/fiqa_cache_complete/cache',provenance='Mixed historical CPU/GPU generation; no bitwise parity assertion'),
        dict(resource='FiQA DEV query embeddings/retrieval/pools/CE',classification='MISSING',blocking=True,missing_queries=500,missing_ce_pairs=50000),
        dict(resource='FiQA legacy sqlite CE',classification='INCOMPATIBLE',path='results/cross_domain/fiqa_cache/cross_encoder/a173117cf3b99053d83059cfe9a0698e927f707b55364415fc038fe21d8e097c.sqlite3',authorized_dev_matches=0,inspection='Schema and parameterized SELECT count WHERE authorized DEV IDs only; no foreign scores/text read'),
        dict(resource='FiQA F2/F3 archive',classification='INCOMPATIBLE',reason='5500 TRAIN; never substitute for DEV',path='results/pooladapt_router/fiqa/f2_f3/kaggle_output/fiqa_router_full_output.zip'),
        dict(resource='Legacy AG5.5 FiQA cohort',classification='INCOMPATIBLE',reason='Cohort manifest declares TEST648; payload not accessed',path='results/improvement_3/ag5/ag5_5_fiqa_kaggle/cohort_v1/cohort_manifest.json'),
        dict(resource='Pinned models/offline dependencies/resource archive',classification='DIRECT_REUSE',path='results/pooladapt_router/fiqa/f1/final_upload_v1/fiqa_router_resources.bin',sha256=read(c.OUT/'kaggle/input_upload/scope_manifest.json')['inputs']['fiqa_router_resources.bin']['sha256']),
        dict(resource='Selection IDs/features',classification='DERIVE_FROM_EXISTING_CACHE',path='per_query_outcomes.npz',ce_leakage=False),
        dict(resource='Metrics/bootstrap/Holm',classification='DIRECT_REUSE',paths=['src/evaluation/retrieval_metrics.py','improvement/pooladapt_router/fiqa/f2_f3.py:bootstrap_means','improvement/pooladapt_router/src/router_statistics.py:holm']),
    ]
    m['resource_search']=dict(roots=['data','results','results/cross_domain','results/cost_matched_analysis','results/improvement_3','results/pooladapt_router','improvement/improvement_2','improvement/improvement_3','improvement/pooladapt_router'],
        includes='Tracked/untracked/ignored resource filenames, cache schemas, cohort manifests and compatible archive member lists; corpus order/model contracts verified',
        excludes='TEST payloads/qrels/outcomes; unrelated deployment SQLite traces; dependency/build trees',limitation='No DEV-compatible resource located in the audited catalog; does not prove absence of unnamed/unenumerated external caches')
    m['cohort_history_clarification']=dict(scifact='AUTO threshold selected from TRAIN only (auto_threshold.py); exploratory AUTO VALIDATION replay (auto_replay.py) already occurred. Separate historical PoolAdapt/SAGE budget calibration used validation. Frozen protocol shorthand calibration does not mean AUTO threshold fitting on validation.',
        fiqa='F1-F4/F4DE sources/manifests audited as TRAIN-only; no identified DEV influence, but cannot prove absence of undocumented historical use')
    m['implementation_verification']=dict(similarity='Matched historical R1 and FiQA: float64 re-normalization and NxN clipped cosine',
        correction='An initial disposable arithmetic check used float32 dot; corrected to exact historical preprocessing. Only no_forced_anchors ordering differed on9 queries, all quality metrics identical. Final files use float64. No selector parameter/protocol changed after freeze.')
    with np.load(c.OUT/'per_query_outcomes.npz',allow_pickle=False) as z:
        m['timing_components_ms']={key:dict(mean=float(z['timing_'+key].mean()),p50=float(np.median(z['timing_'+key])),p95=float(np.quantile(z['timing_'+key],.95))) for key in ('embedding_lookup','similarity_feature')}
        names=z['methods'].tolist();values=z['metrics'];full=names.index('full_100')
        full_intervals=[]
        for budget in (10,20,50):
            result=paired(values[:,names.index(f'anchor_{budget}'),0]-values[:,full,0])
            full_intervals.append(dict(method=f'anchor_{budget}',difference=result['difference'],ci95_low=result['ci95_low'],ci95_high=result['ci95_high'],scope='Descriptive paired interval only; not noninferiority or preservation evidence'))
        m['anchor_minus_full_descriptive_intervals']=full_intervals
    m['reproduction_commands']=[r'.\.f4-env\Scripts\python.exe -B -m improvement.pooladapt_router.fiqa.f5 check',
        r'.\.f4-env\Scripts\python.exe -B -m improvement.pooladapt_router.fiqa.f5_analysis',
        r'.\.f4-env\Scripts\python.exe -B -m pytest improvement/pooladapt_router/fiqa/test_f5.py improvement/pooladapt_router/tests/test_r1.py tests/test_pace_ef.py -q -p no:cacheprovider',
        'Kaggle import command: see kaggle/README_vi.md; no cloud/upload executed']
    atomic(c.OUT/'manifest.json',m)
    def table(rs: list[dict],fields: list[str]) -> str:
        def fmt(v: object) -> str:
            try:return f'{float(v):.6f}' if v is not None and v!='' else 'N/A'
            except (ValueError,TypeError):return str(v)
        return '| '+' | '.join(fields)+' |\n| '+' | '.join('---' for _ in fields)+' |\n'+'\n'.join('| '+' | '.join(fmt(r.get(k)) for k in fields)+' |' for r in rs)+'\n'
    comparison=table([dict(method='PACE original',rule='Soft refinement + marginal coverage',budget='Pressure-adaptive',status='Paper verified; code UNVERIFIED'),
        dict(method='PACE-EF project',rule='BM25 lexical maximum-coverage greedy',budget='Fixed K',status='Adapted baseline'),
        dict(method='Anchor',rule='Forced source seeds + static RRF/cosine',budget='Fixed K',status='Project-specific selector; novelty UNVERIFIED'),
        dict(method='Coverage',rule='Weighted semantic facility-location greedy',budget='Fixed K',status='Standard objective; local adaptation')],['method','rule','budget','status'])
    selected=[by[f'{p}_{k}'] for k in (10,20,50) for p in ('prefix','anchor','pace','coverage')]+[by['full_100'],by['skip']]
    result_table=table(selected,['method','ndcg_at_10','recall_at_10','mrr_at_10','logical_ce_pairs','ndcg_minus_full'])
    primary_table=table([primary['C3'],primary['C4']],['comparison','difference','ci95_low','ci95_high','raw_p','holm_p','wins','losses','ties'])
    overhead_table=table([by[p+'_10'] for p in ('prefix','pace','anchor','coverage')],['method','selector_total_mean_ms','selector_total_p50_ms','selector_total_p95_ms'])
    component_table=table([dict(component=key,**value) for key,value in m['timing_components_ms'].items()],['component','mean','p50','p95'])
    full_table=table(full_intervals,['method','difference','ci95_low','ci95_high'])
    vi=f'''# F5 — kiểm toán Anchor và validation cục bộ

**Quyết định: E_PENDING_VALIDATION_RESOURCES.** Đã hoàn tất replay SciFact162 VALIDATION; FiQA500 DEV chưa có retrieval/query embeddings/CE tương thích. Chưa thể kết luận khái quát hai dataset hay chọn Anchor làm phương pháp trung tâm. Không bắt đầu F6/tích hợp.

Giao thức được khóa lúc `{m['frozen_utc']}` trước khi đọc outcome validation; SHA `{m['protocol_sha256']}`. Nhánh/HEAD giữ nguyên như manifest. [Giao thức](../../../../improvement/pooladapt_router/docs/f5_validation_protocol.md), [audit nguồn](../../../../improvement/pooladapt_router/docs/anchor_mechanism_audit.md).

## Anchor thực sự làm gì

Lấy tài liệu tốt nhất còn trong pool của BM25 và Dense, gộp trùng thành1–2 anchor, bắt buộc giữ chúng. Với ứng viên còn lại: `rho=(RRF-min)/(max-min+1e-8)`, `a=mean(clip(cosine với anchor,0,1))`, `score=0.5*rho+0.5*a`; chọn phần còn lại theo score giảm dần, RRF rank/ID khi hòa. Anchor10 giữ anchor rồi8/9 ứng viên; Anchor20 thêm18/19. Không có học, diversity penalty, coverage update, bonus agreement riêng hay CE/qrels trong selector.

Nguồn: [strategies.py:26](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/strategies.py:26>), nhánh Anchor44–56; [FiQA pre_ce:14](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/engine.py:14>); công thức, pseudocode và ví dụ tổng hợp N5/K3 có trong audit. Vectors được tái chuẩn hóa float64 đúng R1/FiQA; ma trận cosine100×100 dùng chung.

## Bốn phương pháp và ghi nguồn

{comparison}
PACE được xác minh theo [paper v1](https://arxiv.org/html/2608.25115v1); xem audit để biết bibliographic record/equations và giới hạn code gốc chưa tìm thấy. Khác code không đồng nghĩa mới về thuật toán. Anchor khác chức năng với PACE-EF và Coverage; có thể gọi là selector xác định riêng của dự án trong bối cảnh PACE-inspired, chưa đủ để gọi thuật toán mới.

Retrieval-Router cung cấp cảm hứng routing nhiều hành động/supervision trước đây, không xác lập nguồn công thức hai anchor. PACE cung cấp motivation frontloading/coverage; SAGE cung cấp hướng adaptive budget ở baseline cũ. Pipeline PoolAdapt cũ và reranker/retrieval được kế thừa; tổ hợp forced source anchors + RRF/cosine là lựa chọn hiện thực của dự án. F5 bổ sung audit, protocol, replay kiểm soát leakage và ablation. Không gán các kỹ thuật chuẩn cho đóng góp mới.

## Resource và tính độc lập

Tái sử dụng162 pool×100 và16.200 CE score từ `improvement_2b`; kiểm tra mapping/rank/split/finite, SHA pool, vector contract/order/hash và parity Top10 Full162/162 với Development. Development JSON riêng chỉ lưu Top10 nên không thay thế cache CE đầy đủ. PACE dùng lại helper; chỉ tính corpus lexical statistics, không dựng retrieval mới. Corpus vectors SciFact5183×384 và FiQA57638×384 có sẵn; không encode lại.

SciFact đã được dùng trong phát triển AUTO: threshold AUTO lấy từ TRAIN (`auto_threshold.py`), nhưng đã replay VALIDATION (`auto_replay.py`); PoolAdapt/SAGE cũ còn dùng validation để hiệu chuẩn ngân sách. Vì vậy kết quả dưới đây là **bổ sung, không validation độc lập**. Cụm calibration trong frozen metadata được làm rõ tại manifest, không sửa lịch sử/protocol. Không phát hiện FiQA DEV ảnh hưởng F1–F4DE trong nguồn/manifest đã kiểm tra; không thể chứng minh tuyệt đối việc không dùng trong mọi lịch sử ngoài catalog.

FiQA legacy SQLite có0 mapping cho đúng500 DEV; F2/F3 chỉ có5500 TRAIN; legacy AG5.5 manifest khai báo TEST648 nên không đọc payload và không dùng. Không truy cập TEST data/qrels/outcomes. Chỉ đọc ID token của các record query ngoài cohort để lọc, không decode nội dung query ngoài cohort.

## Kết quả thực — chỉ SciFact VALIDATION162

{result_table}
Pool Recall@100 trung bình: {float(by['anchor_10']['pool_recall_at_100']):.6f}. Random gồm5 seed5401–5405, gộp trong từng query; không coi seed là query độc lập. nDCG dùng linear relevance gain đúng helper lịch sử. Missing FiQA không được thay bằng TRAIN/TEST hoặc gán0.

## Thống kê và ablation

{primary_table}
Độ lệch tính Anchor−Prefix, nDCG@10. Bootstrap paired10.000, sign-randomization10.000 hai phía, seed5401,95% percentileCI, p+1. Holm giữ đủ4 primary; C1/C2 FiQA chưa có, dùng p=1 chỉ để tính điều chỉnh **bảo thủ cho family chưa đầy đủ**, không phải p thực tế FiQA. Hai CI chứa0; C3 point vượt0,005 nhưng chưa chứng minh cải thiện; C4 âm. Không khẳng định nhân quả/collapse từ kết quả này.

Các family phụ PACE/Coverage/Random có6 so sánh, ablation36, giữ slot FiQA còn thiếu.18 ablation SciFact đều Holm p=1 trong partial family. Bỏ RRF ở K20 giảm point khoảng0,02448 nhưng CI vẫn chứa0; bỏ forced anchors ở K20/50 không đổi quality. Đây là tác động trong cache/protocol đang xét, không chứng minh thành phần luôn cần thiết. `ablation_results.csv` ghi CI, overlap với full Anchor và benchmark riêng; adapter ablation có thêm original-order validation nên không dùng chênh timing để suy ra chi phí thuần của phép tính bị bỏ. Không ablate diversity/coverage/agreement vì chúng không có trong Anchor.

So Full100: chỉ báo cáo chênh quality và giảm CE logic90%/80%/50%; không có noninferiority margin được biện minh. Kết quả không có ý nghĩa thống kê không chứng minh giữ nguyên quality. Các gains/losses chỉ tính tài liệu **được judged relevant**; unjudged không đồng nghĩa irrelevant. Diagnostics gồm Jaccard, outside-Prefix, gains/losses, win/loss/tie và selected IDs trong NPZ.

Khoảng tin cậy paired mô tả Anchor−Full100 (không kiểm định noninferiority):

{full_table}

## Overhead CPU thực đo

{overhead_table}
Thành phần chuẩn bị similarity (ms/query):

{component_table}
ms/query, một CPU thread, cache nóng,1 warmup+3 lần đo/query. Anchor/Coverage gồm vector lookup + float64 re-L2/cosine + full ordering; Prefix không cần vector; PACE gồm lexical candidate construction + full100 ordering. Cùng ranh giới tài nguyên cần cho từng selector; ordering dùng chung K10/20/50, không nhân ba chi phí. Thời gian lexical corpus statistics một lần: {m['lexical_statistics_seconds']:.3f}s. NPZ có tách lookup/feature/order; RSS cuối process {m.get('process_rss_bytes_at_end',0)/1024**2:.2f}MiB, không phải peak. Số đo phụ thuộc tải/tài nguyên hiện tại, không so trực tiếp latency lịch sử CPU/Kaggle/Modal.

CE lookup/replay khác CE inference: F5 cục bộ có0 physical CE calls,0 embedding inference và0 training. Không có đo GPU/E2E/speedup thực; giảm logical pairs không quy đổi thành % latency. Anchor hiện tính NxN cosine; tối ưu chỉ N×2 là đề xuất, chưa thực thi.

## Kaggle còn cần và cách tiếp tục

Một folder upload private: [input_upload](kaggle/input_upload/), gồm `fiqa_router_resources.bin` (hard link byte-identical với F1, không chiếm thêm bản sao cache vật lý), `f5_dev_input.bin` và `scope_manifest.json`. [Notebook](kaggle/f5_dev_cache.ipynb), [hướng dẫn VI](kaggle/README_vi.md), [streaming importer](../../../../improvement/pooladapt_router/fiqa/f5_kaggle.py).

Chưa upload/chạy cloud. Chủ sở hữu tự kiểm tra GPU T4 miễn phí, Internet OFF, image/version khớp rồi Run All. Công việc còn thiếu: encode tối đa500 query DEV, BM25+dense/RRF pools500×100, CE tối đa50.000 cặp; không encode corpus, không lặp5500 TRAIN, không chạy SciFact lại, không upload qrels. Model snapshots và offline deps được xác minh bằng archive SHA/member SHA. Resume bỏ qua điểm đã commit; inflight không rõ kết quả sẽ chặn thay vì CE lặp. Importer chỉ xác minh và ghi receipt; FiQA replay/thống kê/kết luận liên dataset còn pending sau import.

## Định vị đóng góp và khuyến nghị

Chưa chọn Anchor làm phương pháp trung tâm hoặc bật vào Agentic pipeline. Candidate-pool-aware/selective reranking và ngân sách CE logic có cơ sở code; N100 không chứng minh scalability lớn hơn; fixed-K không phải adaptive budget; selector xác định không tự tạo quyết định agentic. Đề xuất bước tiếp: hoàn tất cache FiQA DEV theo đúng giao thức rồi đánh giá C1/C2 và các family đầy đủ, giữ cả kết quả âm. Không điều chỉnh tham số theo SciFact vừa thấy.

Phát biểu seminar phù hợp: “Nghiên cứu hiện thực hóa và đánh giá lựa chọn tập con dựa trên candidate pool dưới ngân sách CE, so sánh Anchor xác định với các baseline được ghi nguồn bằng replay và ablation có kiểm soát; tính mới thuật toán và khả năng khái quát còn cần xác minh.” Chương4 tách pipeline/kỹ thuật kế thừa, cấu hình selector và engineering; Chương5 tách TRAIN thăm dò, SciFact đã lộ, FiQA pending, uncertainty và giới hạn production.

## Tái lập, kiểm tra và bảo toàn

Nguồn, symbol spans/excerpts, hashes input/output, cấu hình, cohort IDs, seed, versions và lệnh tái lập nằm trong [manifest](manifest.json). NPZ chứa query/method/metric axes, selected RRF indices (−1 padding), random repetitions, diagnostics và timing; không model weights hay qrel payload. TEST/training/new local neural inference không nằm trong entry point này. Kết quả kiểm thử, bảo toàn lịch sử và số file/bytes cuối cùng được ghi vào manifest sau xác minh cuối. Chỉ xóa temporary F5 do phiên này tạo; không xóa cache lịch sử.13? Không đoán số file: xem số cuối tại manifest.
'''
    vi=vi.replace('13? Không đoán số file: xem số cuối tại manifest.','Số file/bytes được tính thực tế trong manifest, không ước lượng.')
    (c.OUT/'report_vi.md').write_text(vi,encoding='utf-8')
    en=f'''# F5 — deterministic Anchor audit and local validation

**E_PENDING_VALIDATION_RESOURCES.** SciFact162 VALIDATION queries are complete using16,200 existing CE scores. FiQA500 DEV /1,238 qrels remain pending compatible retrieval, query vectors and50,000 CE mappings. No F6 or integration.

Frozen before outcomes at {m['frozen_utc']}; protocol SHA `{m['protocol_sha256']}`. [Exact protocol](../../../../improvement/pooladapt_router/docs/f5_validation_protocol.md), [source audit, equations, pseudocode, synthetic example and attribution](../../../../improvement/pooladapt_router/docs/anchor_mechanism_audit.md).

Anchor forces the best retained BM25/Dense documents (deduplicated1–2), then ranks the rest by half min-max RRF plus half mean clipped cosine to those seeds. K is fixed externally. It contains no selected-set coverage/diversity update or CE/qrel access. Historical float64 re-normalization is retained. It is functionally distinct from lexical PACE-EF and semantic Coverage; project-specific implementation does not establish algorithmic novelty.

{comparison}
The [original PACE paper](https://arxiv.org/html/2608.25115v1) is verified; author-code parity and novelty are unverified. The detailed audit distinguishes inherited frontloading/routing/budget ideas, standard machinery, local combinations and proposed-only integration.

## Actual SciFact results, supplementary

{result_table}
## Primary statistics

{primary_table}
Paired10k query bootstraps and10k two-sided sign randomizations, seed5401,+1 correction,95%percentileCI. Differences are Anchor−Prefix. Both CIs include zero. The four-member Holm family reserves missing FiQA C1/C2 with p=1 only for conservative partial adjustment; these are not observed FiQA p-values. C3 exceeds the0.005 point reference, without statistical support; C4 is negative. No formal noninferiority margin or quality-preservation claim. Full100 comparisons are descriptive.

SciFact was previously used for exploratory AUTO replay and separate PoolAdapt/SAGE calibration. AUTO threshold estimation itself was TRAIN-only. SciFact is therefore supplementary, not independent validation. No identified FiQA DEV influence in audited TRAIN-only F1–F4DE records proves absence of undocumented use. No TEST bodies/qrels/outcomes were accessed.

All18 SciFact component ablations have partial-family Holm p=1 (36 slots across datasets). No-RRF K20 has a negative point effect≈0.02448 with a CI containing zero. Removing forced anchors leaves quality unchanged at K20/50. Controlled effects are conditional on this dataset/cache; no broad causal claim follows. Additional nonexistent diversity/coverage/agreement mechanisms were not invented for ablation. Random averages five seeds within each query. Judged-relevant gains/losses never classify unjudged documents as confirmed irrelevant.

## CPU overhead, actual cached replay

{overhead_table}
Embedding lookup and similarity preparation components, ms/query:

{component_table}
Milliseconds/query; one thread; one warmup and three repeats/query; full order shared over K. Anchor/Coverage include cached lookup, float64 re-L2/cosine and ordering. PACE includes candidate lexical construction and full greedy ordering; one-time corpus statistics cost {m['lexical_statistics_seconds']:.3f}s. Embedding/feature/order components and per-query values are in NPZ. End RSS {m.get('process_rss_bytes_at_end',0)/1024**2:.2f}MiB is not peak memory. Ablation adapter timing includes extra original-order validation. Runtime variation/resource pressure limits extrapolation. Logical CE pair reductions90/80/50% are not measured GPU or E2E latency savings. Local physical CE calls, neural encodings and training calls all zero.

## Missing work and clean continuation

[Private upload folder](kaggle/input_upload/) contains a byte-identical hard link to existing F1 resources, one small DEV/code archive, and one consolidated scope/checksum manifest. [Notebook](kaggle/f5_dev_cache.ipynb), [Vietnamese guide](kaggle/README_vi.md), [streaming verifier/importer](../../../../improvement/pooladapt_router/fiqa/f5_kaggle.py). Nothing was uploaded/executed. Internet OFF, free T4 GPU0, pinned snapshots/versions, at most500 query encodings and50k CE pairs; no corpus encoding, TRAIN rerun, qrel transfer, SciFact recomputation or external LLM. Committed work resumes without redundant inference; uncertain in-flight calls fail closed.

After verified import, FiQA selector replay, ablations, complete-family statistics and cross-dataset decision remain pending. The importer validates and records provenance; it does not claim that future analysis has already run. Further evaluation is justified; making Anchor central or integrating it now is unsupported. Fixed-K pool selection is not adaptive budgeting or agentic autonomy; N100 does not establish larger-pool scalability.

Undergraduate contribution: an auditable candidate-pool selection implementation and controlled empirical evaluation under logical CE constraints, with inherited mechanisms attributed and novelty/generalization bounded. Chapter4: inherited pipeline versus exact selector and reproducibility engineering. Chapter5: exploratory TRAIN, exposed SciFact validation, pending FiQA, negative/inconclusive evidence and operational limitations.

See manifest for source spans/excerpts, input hashes, environment, seeds/configuration, commands, final tests, preservation and actual created file/disk counts. Only current-run temporary files may be removed. No historical implementation/artifact/index mutation, training, local neural inference, dependency installation, commit or push is part of F5.
'''
    (c.OUT/'report_en.md').write_text(en,encoding='utf-8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run_scifact()
        enrich_ablations()
        audit_and_reports()
