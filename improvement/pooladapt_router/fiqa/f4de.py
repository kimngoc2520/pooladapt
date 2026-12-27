"""Compact, cache-only F4D/F4E campaign; no encoder, retrieval or CE execution.

One campaign module owns feature derivation and sequential fitting. Temporary
OOF fold receipts live outside the repository. Historical F4 helpers remain
unchanged; the final manifest consolidates protocol, audit and fit provenance.
"""
from __future__ import annotations

import os
for _thread_key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_thread_key] = '1'
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import argparse
import collections
import hashlib
import io
import json
import pickle
import re
import subprocess
import time
import traceback
import zipfile
from typing import Any
import numpy as np
from scipy import linalg
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from improvement.pooladapt_router.fiqa.common import read, sha, identity, atomic, require
from improvement.pooladapt_router.fiqa.f4_common import load_data, CASES, F1, F3, IMP
from improvement.pooladapt_router.fiqa.f4_train import MemoryMonitor
from improvement.pooladapt_router.src.features import SCHEMAS, COSTS
from improvement.pooladapt_router.src.router_models import FoldPreprocessor, QualityRegressor, decisions
from improvement.pooladapt_router.src.soft_router import SoftRouter
from improvement.pooladapt_router.src.training import grouped_assignment
from src.retrieval.bm25 import tokenize

OUT = ROOT/'results/pooladapt_router/fiqa/f4d_f4e'
F4 = ROOT/'results/pooladapt_router/fiqa/f4'
CACHE = ROOT/'results/cross_domain/fiqa_cache_complete/cache'
CASE_IDS = ['a10', 'a20', 'b_joint', 'b_anchor', 'b_prefix']
SECONDARY_D = ['D0', 'D1', 'D2', 'D6', 'D8', 'D9']
ALPHAS = [.1, 1., 10., 100., 1000.]
S_NAMES = [
    'query_cos_mean','query_cos_max','query_cos_min','query_cos_std','query_cos_top3_mean','query_centroid_cos',
    'pair_cos_mean','pair_cos_max','pair_cos_std',
    'rrf_mean','rrf_rank_mean_over100','rrf_rank_max_over100','dual_fraction',
    'bm25_present_fraction','dense_present_fraction','joint_rank_correlation','joint_rank_disagreement',
    'bm25_score_mean_observed','dense_score_mean_observed','outside_prefix_fraction',
    'query_term_coverage','corpus_idf_term_coverage','new_query_term_fraction_vs_prefix']
X_NAMES = ['prefix_anchor_jaccard','prefix_coverage_jaccard','anchor_coverage_jaccard','union_fraction_pool',
           'prefix_exclusive_fraction','anchor_exclusive_fraction','coverage_exclusive_fraction',
           'anchor_minus_prefix_query_cos','coverage_minus_prefix_query_cos',
           'anchor_minus_prefix_diversity','coverage_minus_prefix_diversity',
           'anchor_minus_prefix_rrf','coverage_minus_prefix_rrf']


def write_manifest(m: dict[str, Any]) -> None:
    """Publish only the one consolidated, progressively completed manifest."""
    OUT.mkdir(parents=True, exist_ok=True)
    atomic(OUT/'manifest.json', m)


class PreCEArchive:
    """Verified ZIP adapter whose read API rejects CE, outcomes and qrels."""
    def __init__(self) -> None:
        self.path = F3/'kaggle_output/fiqa_router_full_output.zip'
        self.manifest = read(F3/'kaggle_output/fiqa_router_full_output.manifest.json')
        require(sha(self.path) == read(F3/'kaggle_output/fiqa_router_full_output.sha256.json')['archive_sha256'], 'Archive checksum')
        self.z = zipfile.ZipFile(self.path)
        require(json.loads(self.z.read('manifest.json')) == self.manifest, 'Archive manifest')
        self.verified: dict[str, str] = {}

    def get(self, name: str) -> bytes:
        """Allow only named, checksum-bound pre-CE resources."""
        require(name.startswith(('query_embeddings/', 'retrieval/', 'pre_ce/')) and '..' not in name, 'Forbidden feature I/O')
        raw = self.z.read(name); expected = self.manifest['files'][name]['sha256']
        require(hashlib.sha256(raw).hexdigest() == expected, 'Pre-CE member checksum '+name)
        self.verified[name] = expected
        return raw

    def close(self) -> None:
        self.z.close()


def unit_vectors(a: np.ndarray) -> np.ndarray:
    """Normalize compatible frozen vectors; zero vectors fail closed."""
    a = np.asarray(a, dtype=np.float64)
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    require(np.isfinite(a).all() and np.all(norm > 1e-12), 'Nonfinite/zero semantic vector')
    return a/np.maximum(norm, 1e-12)


def strategy_features(query: np.ndarray, vectors: np.ndarray, retrieval: dict, selected: dict,
                      query_terms: set[str], document_terms: list[set[str]], idf: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Pure pre-CE features: no labels, observed rewards, CE scores or file access.

    Returns ten action rows (Skip's selected-set descriptors remain NaN), and
    39 cross-policy summaries. Signed cosine is retained. Diversity=1-mean
    pair cosine is not duplicated as a separate selected-set column.
    """
    pool = retrieval['pool']; ids = [c['id'] for c in pool]; position = {d:i for i,d in enumerate(ids)}
    require(len(ids) == len(set(ids)) == 100 and len(vectors) == 100, 'Pool identity')
    v = unit_vectors(vectors); q = unit_vectors(query)
    sim = np.clip(v@v.T, -1, 1); query_cos = np.clip(v@q, -1, 1)
    result = np.full((10, len(S_NAMES)), np.nan)
    sets: dict[int, set[str]] = {}; covered: dict[int, set[str]] = {}
    for a in range(1, 10):
        docs = selected[f'A{a}']; k = int(COSTS[a]); require(len(docs) == len(set(docs)) == k and set(docs) <= set(ids), 'Selection identity')
        sets[a] = set(docs); ix = np.array([position[d] for d in docs]); rows = [pool[j] for j in ix]
        c = query_cos[ix]; centroid = v[ix].mean(axis=0); norm = np.linalg.norm(centroid)
        centroid_cos = float(q@centroid/norm) if norm > 1e-12 else np.nan
        pair = sim[np.ix_(ix, ix)][np.triu_indices(k, 1)]
        bm = [r for r in rows if r['bm25_rank'] is not None]; de = [r for r in rows if r['dense_rank'] is not None]
        both = [r for r in rows if r['bm25_rank'] is not None and r['dense_rank'] is not None]
        ranks = np.array([[r['bm25_rank'], r['dense_rank']] for r in both], dtype=float)
        corr = float(np.corrcoef(ranks.T)[0, 1]) if len(ranks)>1 and np.std(ranks, axis=0).min()>0 else np.nan
        disagreement = float(np.mean(abs(ranks[:, 0]-ranks[:, 1]))/99) if len(ranks) else np.nan
        terms = set().union(*(document_terms[j] for j in ix)); hit = query_terms & terms; covered[a] = hit
        prefix_terms = set().union(*document_terms[:k]); prefix_hit = query_terms & prefix_terms
        total_idf = sum(idf[t] for t in query_terms)
        result[a] = [c.mean(),c.max(),c.min(),c.std(),np.sort(c)[-min(3,k):].mean(),centroid_cos,
            pair.mean(),pair.max(),pair.std(), np.mean([r['rrf_score'] for r in rows]),
            np.mean([r['rank'] for r in rows])/100,max(r['rank'] for r in rows)/100,len(both)/k,
            len(bm)/k,len(de)/k,corr,disagreement,
            np.mean([r['bm25_score'] for r in bm]) if bm else np.nan,
            np.mean([r['dense_score'] for r in de]) if de else np.nan,
            len(set(docs)-set(ids[:k]))/k,
            len(hit)/len(query_terms) if query_terms else np.nan,
            sum(idf[t] for t in hit)/total_idf if total_idf>0 else np.nan,
            len(hit-prefix_hit)/len(query_terms) if query_terms else np.nan]
    cross = []
    for j, k in enumerate((10,20,50)):
        a,b,c = 1+j,4+j,7+j; sa,sb,sc = sets[a],sets[b],sets[c]
        cross.extend([len(sa&sb)/len(sa|sb),len(sa&sc)/len(sa|sc),len(sb&sc)/len(sb|sc),
            len(sa|sb|sc)/100,len(sa-(sb|sc))/k,len(sb-(sa|sc))/k,len(sc-(sa|sb))/k,
            result[b,0]-result[a,0],result[c,0]-result[a,0],
            result[a,6]-result[b,6],result[a,6]-result[c,6],
            result[b,9]-result[a,9],result[c,9]-result[a,9]])
    require(not np.isinf(result).any() and np.isfinite(cross).all(), 'Feature numeric validity')
    return result, np.array(cross)


def build_features(temp: Path, m: dict) -> None:
    """Recover query shards and derive only bounded, cached pre-CE features."""
    if (OUT/'derived_features.npz').exists():
        require(sha(OUT/'derived_features.npz') == m['feature_artifact_sha256'], 'Derived feature checksum'); return
    started = time.perf_counter(); a = PreCEArchive()
    cohort = read(F1/'train_cohort_manifest.json'); ids = cohort['query_order']
    texts = read(F1/'prepared_train/train_queries.json'); require([r['query_id'] for r in texts] == ids, 'TRAIN order')
    qterms = [set(tokenize(r['query'])) for r in texts]; vocabulary = set().union(*qterms)
    doc_ids = read(CACHE/'document_ids.json'); mapping = {d:i for i,d in enumerate(doc_ids)}
    vectors = np.load(CACHE/'embeddings.npy', mmap_mode='r', allow_pickle=False)
    terms = []; frequencies = collections.Counter(); lexical_start = time.perf_counter()
    with (ROOT/'data/fiqa/corpus.jsonl').open(encoding='utf-8') as f:
        for i,line in enumerate(f):
            row = json.loads(line); require(row['_id'] == doc_ids[i], 'Corpus order')
            ts = set(tokenize(row.get('title','')+' '+row.get('text',''))) & vocabulary
            terms.append(ts); frequencies.update(ts)
    require(len(terms) == 57638, 'Corpus count')
    idf = {t:float(np.log((len(terms)+1)/(frequencies[t]+1))) for t in vocabulary}
    lexical_seconds = time.perf_counter()-lexical_start
    # Recovered cache is temporary; the final consolidated NPZ is authoritative.
    semantic = np.load(temp/'recovered_query_embeddings.npy', allow_pickle=False)
    action = np.empty((5500,10,len(S_NAMES))); cross = np.empty((5500,39)); timings=[]; source_bindings=[]
    originals = np.load(IMP/'analysis/feature_matrix.npy', allow_pickle=False)
    for i,qid in enumerate(ids):
        stem=f'q{i:05d}.json'; retrieval=json.loads(a.get('retrieval/'+stem)); pre=json.loads(a.get('pre_ce/'+stem))
        require(retrieval['query_id']==pre['query_id']==qid and retrieval['pool_sha256']==pre['pool_sha256']==identity(retrieval['pool']), 'Retrieval/pre-CE binding')
        require(pre['selected']['A0']==[] and pre['feature_schema']==SCHEMAS['FULL'], 'Skip/schema contract')
        pv=np.array([np.nan if x is None else x for x in pre['features']]);require(np.allclose(pv, originals[i], equal_nan=True), 'Existing feature parity')
        cached_query=np.load(io.BytesIO(a.get('query_embeddings/'+f'q{i:05d}.npy')),allow_pickle=False);require(np.array_equal(cached_query,semantic[i]),'Recovered query shard parity')
        pool=retrieval['pool'];ix=[mapping[r['id']] for r in pool]
        t=time.perf_counter();action[i],cross[i]=strategy_features(semantic[i],vectors[ix],retrieval,pre['selected'],qterms[i],[terms[j] for j in ix],idf)
        timings.append(time.perf_counter()-t)
        require(np.allclose(cross[i,:3],originals[i,13:16],rtol=0,atol=1e-14), 'K10 overlap parity')
        source_bindings.append([a.manifest['files']['query_embeddings/'+f'q{i:05d}.npy']['sha256'],a.verified['retrieval/'+stem],a.verified['pre_ce/'+stem]])
        if i%1000==0: print(f'FEATURES {i}/5500',flush=True)
    a.close()
    names = [f'A{a}.{name}' for a in range(1,10) for name in S_NAMES]+[f'K{k}.{name}' for k in (10,20,50) for name in X_NAMES]
    strategy = np.column_stack([action[:,1:,:].reshape(5500,-1),cross])
    duplicate = [9*len(S_NAMES)+j for j in range(3)]
    fusion = [j for j in range(len(names)) if j not in duplicate]
    require(strategy.shape==(5500,246) and len(fusion)==243, 'Compact strategy dimensions')
    folds=read(F4/'shared/protocol_freeze.json')
    from improvement.pooladapt_router.fiqa.common import csv_rows
    outer_rows=list(csv_rows(F4/'shared/fold_assignments.csv')); require([r['query_id'] for r in outer_rows]==ids, 'F4 outer order')
    outer=np.array([int(r['outer_fold']) for r in outer_rows]);groups=np.array([r['group_sha256'] for r in outer_rows])
    np.savez_compressed(OUT/'derived_features.npz',query_ids=np.array(ids),query_embeddings=semantic,
        strategy_features=strategy,strategy_names=np.array(names),strategy_fusion_columns=np.array(fusion),
        action_names=np.array(S_NAMES),outer_fold=outer,groups=groups,action_budgets=COSTS,action_is_skip=np.arange(10)==0,
        feature_seconds=np.array(timings),source_member_sha256=np.array(source_bindings))
    m['feature_artifact_sha256']=sha(OUT/'derived_features.npz')
    m['features']=dict(original_names=SCHEMAS['FULL'],action_names=S_NAMES,strategy_names=names,fusion_strategy_columns=fusion,
        strategy_dimensions=246,new_unique_strategy_dimensions=243,raw_query_embedding_dimensions=384,pca_components=64,
        groups={'S1':S_NAMES[:6],'S2':S_NAMES[6:9],'S3':S_NAMES[9:20],'S4':S_NAMES[20:],'S5':X_NAMES,'S6':'Skip has no CE selected set: all descriptors NaN; explicit action_is_skip and budget metadata; constant action descriptors excluded from predictors'},
        formulas=dict(cosine='signed cosine normalized float64, floor1e-12; fail closed zero vectors',pairwise='unordered off-diagonal pairs only; diversity=1-mean cosine derived,not duplicated',idf='ln((57638+1)/(corpus_document_frequency+1)); title+space+text; lower-case regex tokenization; no BM25 index',rank_missing='conditional observed score means plus source membership fractions; undefined correlation NaN',cross_strategy='3 overlaps,union/100,3 exclusive fractions perK;2 semantic mean differences,2 diversity differences,2 mean RRF differences',fusion='Drop3 K10 Jaccards already present in original16 from strategy block when concatenating original statistics'),
        lexical_derivation_seconds=lexical_seconds,lexical_vocabulary=len(vocabulary),total_feature_wall_seconds=time.perf_counter()-started,
        per_query_feature_ms={'mean':1000*float(np.mean(timings)),'median':1000*float(np.median(timings)),'p95':1000*float(np.quantile(timings,.95))},
        strategy_construction='Pre-CE selected IDs DIRECT_REUSE; no new selection ordering. Existing F4 baseline ignores selector construction at model inference; live recomputation cost not measured.',
        estimated_array_bytes=int(semantic.nbytes+originals.nbytes+strategy.nbytes+action.nbytes),source_verified_pre_ce_members=len(a.verified),feature_api_no_labels_or_CE=True)
    write_manifest(m)


def feature_layout(config: str, data: dict) -> list[tuple[str,np.ndarray]]:
    """Return feature blocks, removing exact duplicate K10 overlap columns."""
    original=data['original']; s=data['strategy_features'];sf=s[:,data['strategy_fusion_columns']]
    emb=data['query_embeddings'];p='pca' if config in {'D3','D9'} else 'semantic'
    table={'D0':[('statistics',original)],'D1':[('semantic',emb)],'D2':[('semantic',emb),('statistics',original)],
        'D3':[('pca',emb),('statistics',original)],'D4':[('semantic',emb),('pool',original[:,4:])],
        'D5':[('strategy',s)],'D6':[('statistics',original),('strategy',sf)],
        'D7':[('semantic',emb),('strategy',s)],'D8':[('semantic',emb),('statistics',original),('strategy',sf)],
        'D9':[('pca',emb),('statistics',original),('strategy',sf)]}
    return table[config]


class FusionPreprocessor:
    """Fold-local PCA, median imputation and balanced block standardization.

    Each block receives sqrt(16/d) after the historical scalar standardizer.
    Original16 alone therefore exactly retains F4 preprocessing. PCA is fitted
    only on the supplied partition, using a fixed seeded randomized solver.
    """
    def fit(self, blocks: list[tuple[str,np.ndarray]], train: np.ndarray) -> 'FusionPreprocessor':
        require(len(train)>0, 'Empty preprocessing partition');self.states=[];self.training_indices_=np.array(train)
        for name,array in blocks:
            pca=PCA(n_components=min(64,len(train),array.shape[1]),svd_solver='randomized',random_state=5401).fit(array[train].astype(np.float64)) if name=='pca' else None
            fit=pca.transform(array[train].astype(np.float64)) if pca is not None else array[train]
            prep=FoldPreprocessor().fit(fit);self.states.append((name,pca,prep,float(np.sqrt(16/fit.shape[1]))))
        return self

    def transform(self, blocks: list[tuple[str,np.ndarray]], indices: np.ndarray) -> np.ndarray:
        """Apply frozen training statistics to any aligned feature rows."""
        result=[]
        for (name,array),(expected,pca,prep,scale) in zip(blocks,self.states):
            require(name==expected,'Feature block order')
            z=pca.transform(array[indices].astype(np.float64)) if pca is not None else array[indices]
            result.append(prep.transform(z)*scale)
        return np.column_stack(result)


def sample_weights(q: np.ndarray, acts: list[int], penalty: float, variant: str) -> np.ndarray:
    """Outcome-dependent TRAIN-only masks; no target-derived inference feature."""
    informative=np.ptp(q[:,acts],axis=1)>1e-12
    if variant=='E1':return ((q[:,acts]-penalty*COSTS[acts]/100).max(axis=1)>0).astype(float)
    if variant=='E2':return informative.astype(float)
    if variant=='E3':return np.where(informative,3.,1.)
    require(variant=='E0','Unknown supervision variant');return np.ones(len(q))


def weighted_ce(logits: Any, target: Any, mask: Any, weights: Any) -> Any:
    """Stable normalized weighted CE; all-zero weights yield differentiable0."""
    import torch
    values=-(target*torch.log_softmax(logits.masked_fill(~mask,-1e9),dim=1)).sum(dim=1)
    return (values*weights).sum()/weights.sum().clamp(min=1.)


def train_mlp(blocks: list, q: np.ndarray, groups: np.ndarray, tr: np.ndarray, ho: np.ndarray,
              case: dict, variant: str, seed: int, hard: bool=False) -> tuple[np.ndarray,dict]:
    """Reuse the R2 network/targets with fold-local fusion and TRAIN weights."""
    import torch
    assignment=grouped_assignment(groups[tr].tolist(),3,seed);fit=tr[assignment!=0];stop=tr[assignment==0]
    acts=sorted(case['actions'],key=lambda a:(COSTS[a],a));outputs=sorted(range(10),key=lambda a:(COSTS[a],a)) if case['phase']=='f4b' else acts
    mask=np.isin(outputs,acts);m=torch.tensor(mask,dtype=torch.bool)
    weights=sample_weights(q[tr],acts,case['penalty'],variant);wf=sample_weights(q[fit],acts,case['penalty'],variant);ws=sample_weights(q[stop],acts,case['penalty'],variant)
    retained_fit=fit[wf>0];retained=tr[weights>0]
    require(len(retained_fit)>0 and len(retained)>0,'No retained training observations')
    prep=FusionPreprocessor().fit(blocks,retained_fit)
    zfit=torch.tensor(prep.transform(blocks,fit),dtype=torch.float32);zstop=torch.tensor(prep.transform(blocks,stop),dtype=torch.float32)
    builder=SoftRouter(seed,hard,160)
    def targets(ix: np.ndarray) -> Any:
        return torch.tensor(builder._targets(q[ix][:,outputs]-case['penalty']*COSTS[outputs]/100,mask))
    tf,ts=targets(fit),targets(stop);wfit=torch.tensor(wf,dtype=torch.float32);wstop=torch.tensor(ws,dtype=torch.float32)
    net=builder._network(zfit.shape[1],len(outputs));opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    history=[];best=float('inf');best_epoch=1;stale=0
    for epoch in range(1,161):
        net.train();opt.zero_grad();loss=weighted_ce(net(zfit),tf,m,wfit);loss.backward();opt.step();net.eval()
        with torch.no_grad():val=float(weighted_ce(net(zstop),ts,m,wstop)) if ws.sum()>0 else float(loss.detach())
        history.append([epoch,float(loss.detach()),val])
        if val<best-1e-6:best=val;best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=20:break
    prep=FusionPreprocessor().fit(blocks,retained);z=torch.tensor(prep.transform(blocks,tr),dtype=torch.float32);target=targets(tr);w=torch.tensor(weights,dtype=torch.float32)
    net=builder._network(z.shape[1],len(outputs));opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    for _ in range(best_epoch):
        net.train();opt.zero_grad();loss=weighted_ce(net(z),target,m,w);loss.backward();opt.step()
    net.eval();tic=time.perf_counter();zh=torch.tensor(prep.transform(blocks,ho),dtype=torch.float32)
    with torch.no_grad():pred=net(zh).numpy().astype(float)
    predict_seconds=time.perf_counter()-tic
    # Reload parity in RAM; do not save fold weights to repository or disk.
    restored_prep,restored=pickle.loads(pickle.dumps((prep,net)));restored.eval()
    restored_input=torch.tensor(restored_prep.transform(blocks,ho),dtype=torch.float32)
    with torch.no_grad():require(np.array_equal(pred,restored(restored_input).numpy()),'MLP RAM serialization parity')
    informative=np.ptp(q[tr][:,acts],axis=1)>1e-12;reward=q[tr][:,acts]-case['penalty']*COSTS[acts]/100
    skips=case['phase']=='f4b' and 0 in acts
    skip_optimal=(reward[:,acts.index(0)]>=reward.max(axis=1)-1e-12) if skips else np.zeros(len(tr),bool)
    counts=dict(eligible=len(tr),retained=int((weights>0).sum()),excluded=int((weights==0).sum()),informative=int(informative.sum()),equal_quality=int((~informative).sum()),all_zero_quality=int((q[tr][:,acts].max(axis=1)==0).sum()),skip_optimal=int(skip_optimal.sum()),skip_optimal_excluded=int((skip_optimal&(weights==0)).sum()),zero_reward_skip_optimal_excluded=int((skip_optimal&(reward.max(axis=1)==0)&(weights==0)).sum()),weight1=int((weights==1).sum()),weight3=int((weights==3).sum()),effective_sample_size=float(weights.sum()**2/(weights@weights)))
    return pred,dict(outputs=outputs,score_kind='routing_logit',selected_epoch=best_epoch,history=history,
        sample_statistics=counts,training_weight_sha256=identity(weights.tolist()),retained_training_sha256=identity(retained.tolist()),
        empty_inner_stop_mask=bool(ws.sum()==0),predict_seconds=predict_seconds,estimator_fits=2,reload_parity=True)


def svd_path(x: np.ndarray, y: np.ndarray, val: np.ndarray) -> tuple[list[np.ndarray],dict]:
    """Exact multi-output Ridge solutions sharing one decomposition across alpha.

    Reusing target-independent SVD is algebraically equivalent to the F4
    sklearn solver; synthetic regression tests verify prediction parity.
    """
    mean=x.mean(axis=0);ym=y.mean(axis=0);u,s,v=linalg.svd(x-mean,full_matrices=False)
    eligible=s>1e-15;ut=u[:,eligible].T@(y-ym);vv=v[eligible].T;ss=s[eligible]
    coefs=[vv@((ss/(ss*ss+alpha))[:,None]*ut) for alpha in ALPHAS]
    predictions=[(val-mean)@coef+ym for coef in coefs]
    return predictions,dict(mean=mean,ym=ym,coefs=coefs)


def configurations() -> list[dict]:
    """Bounded complete configuration list, frozen before experimental fitting."""
    result=[]
    for family,ds in [('ridge',[f'D{i}' for i in range(10)]),('lightgbm',SECONDARY_D),('soft_mlp',SECONDARY_D)]:
        result.extend(dict(family=family,features=d,case=case,supervision='E0') for d in ds for case in CASE_IDS)
    result.extend(dict(family='hard_mlp',features=d,case=case,supervision='E0') for d in ['D0','D8'] for case in ['a10','a20','b_joint'])
    result.extend(dict(family='soft_mlp',features='D8',case=case,supervision=e) for e in ['E1','E2','E3'] for case in ['a10','a20','b_joint'])
    return result


def config_key(spec: dict) -> str:
    return '__'.join(spec[k] for k in ['case','family','features','supervision'])


def audit_resources(temp: Path) -> None:
    """Reproducible read-only inventory, reconstruction and preservation baseline."""
    temp.mkdir(parents=True,exist_ok=True)
    if not (temp/'resource_audit.json').exists():
        summary={'resources':[]}
        for tag in ['full_output','checkpoint']:
            path=F3/'kaggle_output'/f'fiqa_router_{tag}.zip';side=read(path.with_suffix('.sha256.json'))
            digest=sha(path);require(digest==side['archive_sha256'],'Downloaded original checksum')
            with zipfile.ZipFile(path) as z:
                manifest=json.loads(z.read('manifest.json'));require(manifest==read(path.with_suffix('.manifest.json')),'Sidecar manifest')
                shards=[n for n in manifest['files'] if n.startswith('query_embeddings/')]
                require(len(shards)==5500,'Complete TRAIN query shards')
                summary['resources'].append(dict(resource=tag,status='DIRECT_REUSE',archive_sha256=digest,manifest_status=manifest['status'],query_shards=len(shards)))
                if tag=='full_output':
                    embedding=[]
                    for i in range(5500):
                        name=f'query_embeddings/q{i:05d}.npy';raw=z.read(name);require(hashlib.sha256(raw).hexdigest()==manifest['files'][name]['sha256'],'Query shard hash')
                        row=np.load(io.BytesIO(raw),allow_pickle=False);require(row.shape==(384,) and row.dtype==np.float32 and np.isfinite(row).all(),'Query embedding schema');embedding.append(row)
                    e=np.array(embedding);norm=np.linalg.norm(e,axis=1);require(np.allclose(norm,1,atol=2e-6),'Query normalization')
                    np.save(temp/'recovered_query_embeddings.npy',e,allow_pickle=False)
                    summary['query_embedding_integrity']=dict(shape=list(e.shape),dtype=str(e.dtype),norm_min=float(norm.min()),norm_max=float(norm.max()),all_member_sha256_verified=True)
        for path,expected in [(ROOT/'data/fiqa/corpus.jsonl','ff593e4df9933955dc3af83be0c3fa28ac7465f627e08c2e53593e734d506517'),(CACHE/'embeddings.npy','a86cdf362d651c446044c5f9b4df0af80a717e1a1e8180deff2490b101186a07'),(CACHE/'document_ids.json','5ca5698cd3de6c10fb019abed0ef89912cffcd8c4628ab98a7a3b39fbf23fb87')]:
            h=sha(path);require(h==expected,'Corpus identity');summary['resources'].append(dict(resource=path.relative_to(ROOT).as_posix(),status='DIRECT_REUSE',sha256=h))
        v=np.load(CACHE/'embeddings.npy',mmap_mode='r',allow_pickle=False);norm=np.linalg.norm(v,axis=1);require(v.shape==(57638,384) and np.isfinite(v).all() and np.allclose(norm,1,atol=2e-5),'Corpus numerical integrity')
        config=read(F1/'final_upload_v1/execution_config.json');metadata=read(CACHE/'metadata.json')
        require(config['dense_revision']==metadata['contract']['model']['local_snapshot_directory_revision']=='1110a243fdf4706b3f48f1d95db1a4f5529b4d41','Encoder revision')
        summary['encoder']=dict(model=config['dense_model'],revision=config['dense_revision'],query_preprocessing='query text only,max256,float32,L2 floor1e-12',corpus_preprocessing=metadata['contract']['text_construction'])
        summary['corpus_embedding_integrity']=dict(shape=list(v.shape),dtype=str(v.dtype),norm_min=float(norm.min()),norm_max=float(norm.max()))
        summary['lexical_cache']='No persisted token/IDF files in full output. Corpus-only query-vocabulary DF stream;no BM25 reconstruction.'
        atomic(temp/'resource_audit.json',summary)
    if not (temp/'baseline.json').exists():
        files=[]
        for branch in ['r1','r2','fiqa/f1','fiqa/f2_f3','fiqa/f4','source_audit']:
            files += [p for p in (ROOT/'results/pooladapt_router'/branch).rglob('*') if p.is_file()]
        for parent in ['improvement/pooladapt_router','src/agent','src/pooladapt','src/baselines']:
            files += [p for p in (ROOT/parent).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
        base=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),git_status=subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=all'],text=True),index_sha256=sha(ROOT/'.git/index'),files={})
        for i,p in enumerate(sorted(set(files))):
            base['files'][p.relative_to(ROOT).as_posix()]=sha(p)
            if i%5000==0:print('PRESERVATION_BASELINE',i,flush=True)
        atomic(temp/'baseline.json',base)
    require(bool(read(temp/'baseline.json')['files']),'Existing preservation baseline still being computed')


def freeze(temp: Path) -> dict:
    """One consolidated manifest includes audit, protocol and reproduction state."""
    require((temp/'resource_audit.json').exists() and (temp/'baseline.json').exists(),'Read-only cache audit/baseline required')
    if (OUT/'manifest.json').exists():
        m=read(OUT/'manifest.json');require(m['status']!='COMPLETE','Campaign already complete; preserve results')
        for name,h in m['source_hashes'].items():require(sha(ROOT/name)==h,'Frozen implementation changed '+name)
        return m
    require(not OUT.exists(),'Output directory already exists')
    base=read(temp/'baseline.json');require(bool(base['files']),'Preservation baseline incomplete');require(base['branch']=='experiment/pool-aware-reranking-router','Branch')
    deps=read(F4/'shared/environment_versions.json');inputs={}
    for path in [F1/'final_upload_v1/execution_config.json',F1/'train_cohort_manifest.json',F4/'shared/fold_assignments.csv',F4/'shared/protocol_freeze.json',F4/'manifest.json',F3/'manifest.json',ROOT/'results/pooladapt_router/source_audit/source_evidence.json',CACHE/'metadata.json']:
        inputs[path.relative_to(ROOT).as_posix()]=sha(path)
    m=dict(format='pooladapt-f4de-compact-v1',status='AUDITED_BEFORE_FEATURES',scope='EXPLORATORY_TRAIN_ONLY; not independent confirmation',
        reference_commit='6fca6dd498161d0a49820b1b0b45060b1e976306',resource_audit=read(temp/'resource_audit.json'),input_hashes=inputs,
        temp_directory=str(temp),workspace=dict(branch=base['branch'],head=base['head'],initial_git_status=base['git_status']),
        source_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__),Path(__file__).with_name('f4de_report.py'),Path(__file__).with_name('test_f4de.py')]},
        reused_source_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'improvement/pooladapt_router/src').glob('*.py')},
        dependencies=deps,configurations=configurations(),zero_new_embedding_CE_retrieval_calls=True,production_activation=False,F5_executed=False,
        artifact_policy=dict(permanent_output_target=13,compressed_oof='NPZ; no installed pyarrow/fastparquet; no new dependencies',weights='No fold/seed weights saved; in-memory serialization tests; only qualifying candidate may justify an additional research bundle',temporary='All fold predictions,transform arrays,test XML and resume receipts outside repository; remove only current execution temp after successful final verification',figures='5 multipanel PNG; no PDF'),
        protocol=dict(seed=5401,outer='Exact F4 grouped5fold indices',inner='Same grouped3-fold function and5401+outer_fold seed as F4',
            tasks={k:CASES[k] for k in CASE_IDS},alpha_grid=ALPHAS,alpha_tie='largest alpha within1e-12 best inner routed nDCG/reward',
            ridge='Historical median/standardization; block scale sqrt(16/d); exact shared SVD multi-output Ridge path; all10 targets independent columns; same eligible-action inner objective as F4',
            scaling='Each feature block train-only median/standardized then sqrt(16/block_dim); Original16 D0 unchanged. Constant columns center0. No outcome-informed feature filtering.',
            pca='64 components,randomized solver,random_state5401,fit only inner training or outer training; no global PCA matrix saved',
            mlp='Reuse R2 SoftRouter network/target generation;32/16 ReLU,Dropout.1,AdamW lr.003 wd.01,max160,patience20,min_delta1e-6; inner loss epoch selection,then fresh all-outer-train refit; CPU1thread',
            lightgbm='Exact existing bounded F4 config; per-action regressors,80trees,depth2,4leaves,min_child30,lr.04,L1.1,L2=2,njobs1',
            supervision={'E0':'all outer TRAIN queries','E1':'max feasible(Q-.05*K/100)>0 for Joint; maxQ>0 for equal-K cases','E2':'ptp(Q over task eligible actions)>1e-12','E3':'weight3 if informative else1; normalized weighted CE'},
            masked_preprocessing='E1/E2 fit preprocessing only retained inner-fit/outer-train rows; E3 all rows. Early-stop criterion uses corresponding weights only on inner-stop rows belonging to outer TRAIN. Outer held-out outcomes never used.',
            empty_mask='All-zero weighted batch differentiable0; empty retained fit blocks recorded as failure; empty inner-stop uses inner-training loss,flagged; never substitute outer labels',
            temperature=.1,budgets=[10,20,50],lambdas=[0,.01,.025,.05,.1],sensitivity='Regression only,shared saved quality predictions; MLP matching primary condition only',
            primary=['C1 D8Ridge-Anchor10 nDCG','C2 D8Ridge-D0Ridge K10 nDCG','C3 D8Ridge-D2Ridge K10 nDCG','C4 D8Ridge-Anchor20 nDCG','C5 D8JointRidge-F4JointRidge reward','C6 D8JointRidge-D8AnchorBudgetRidge reward','C7 D8SoftE1-E0 Joint reward','C8 D8SoftE2-E0 Joint reward'],
            statistics='10000 paired query bootstraps and two-sided sign randomizations,seed5401,+1 p correction;95percentileCI;Holm across C1-C8;secondary families separately',
            secondary_families=['feature contrasts: each family,D1-D0,D2-D1,D6-D0,D8-D2,D8-D7,D8-D0,D4-D1,D3-D2,D9-D8 for a10/a20/joint where available','model-vs-Anchor: all nonprimary learned a10/a20 configs','supervision: E1/E2/E3-E0 bytask,excluding primaryC7/C8','joint controls: each E0 configuration joint-vs-AnchorBudget and joint-vs-static,excludingC6'],
            acceptance='FixedK mean gain>=.005 vsAnchor,positive CI lower,Holm p<.05,zero budget violations. Joint reward positive corrected evidence vs BOTH Anchor-budget and fold-best static; disclose quality/cost. Secondary candidates only for a separately frozen independent protocol. No automatic F5.',
            decision_labels=['PROMISING_FOR_VALIDATION','INCONCLUSIVE','LIMITED_LEARNABILITY','NO_DEMONSTRATED_INCREMENTAL_BENEFIT','BLOCKED_BY_MISSING_RESOURCE'],
            no_followup_tuning=True,no_learning_curves=True),
        reproduction_commands=[r'.f4-env\Scripts\python.exe -B improvement\pooladapt_router\fiqa\f4de.py --temp-dir <new_outside_repo_temp> --output-dir results/pooladapt_router/fiqa/f4d_f4e_reproduction_v1 --stage all',r'.f4-env\Scripts\python.exe -B -m pytest -p no:cacheprovider --basetemp <new_outside_repo_temp>/pytest --junitxml <new_outside_repo_temp>/tests.xml improvement/pooladapt_router/fiqa/test_f4de.py improvement/pooladapt_router/tests improvement/pooladapt_router/fiqa/test_f4.py (run this preflight BEFORE the campaign command)'])
    for record in read(F1/'frozen_source_manifest.json')['spans']:require(sha(ROOT/record['source'])==record['source_sha256'],'Frozen selector/feature source changed')
    m['resource_audit']['selection_compatibility']=dict(status='DIRECT_REUSE',queries=5500,actions=9,provenance='Pre-CE selected IDs,hash-bound to F1 frozen pure source and F2/F3 verified reconstruction;not CE-ranked IDs',source_hashes_verified=True)
    m['resource_audit']['lexical_resource_status']='DERIVE_FROM_PRE_CE_CACHE:corpus-only DF;no persisted IDF cache needed'
    write_manifest(m);return m


def record_trial(temp: Path, key: str, fold: int, pred: np.ndarray, meta: dict) -> None:
    """Atomic external temporary receipts permit resume without keeping weights."""
    manifest=read(OUT/'manifest.json');meta=dict(meta,seed=5401+fold,binding=identity([manifest['source_hashes'],manifest['input_hashes'],manifest['feature_artifact_sha256'],manifest['frozen_protocol_sha256']]))
    folder=temp/'trials';folder.mkdir(exist_ok=True);path=folder/f'{key}__fold{fold}.npz'
    with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,prediction=pred)
    os.replace(path.with_suffix('.tmp'),path)
    atomic(path.with_suffix('.json'),dict(**meta,prediction_sha256=sha(path)))


def previous_trial(temp: Path,key: str,fold: int) -> tuple[np.ndarray,dict] | None:
    p=temp/'trials'/f'{key}__fold{fold}.npz'
    if not p.with_suffix('.json').exists():return None
    meta=read(p.with_suffix('.json'));manifest=read(OUT/'manifest.json');require(meta['binding']==identity([manifest['source_hashes'],manifest['input_hashes'],manifest['feature_artifact_sha256'],manifest['frozen_protocol_sha256']]),'Incompatible temporary trial');require(sha(p)==meta['prediction_sha256'],'Temporary checkpoint corruption')
    return np.load(p,allow_pickle=False)['prediction'],meta


def fit_campaign(temp: Path,m: dict) -> None:
    """Sequential models; share compatible Ridge decompositions and F4 OOF."""
    started=time.perf_counter();cpu_started=time.process_time()
    for path,h in m['input_hashes'].items():require(sha(ROOT/path)==h,'Input changed after freeze')
    require(sha(OUT/'derived_features.npz')==m['feature_artifact_sha256'],'Derived feature integrity')
    d=load_data();features=dict(np.load(OUT/'derived_features.npz',allow_pickle=False));features['original']=d['x'];n=len(d['ids'])
    require(np.array_equal(features['outer_fold'],d['outer']) and features['query_ids'].tolist()==d['ids'],'Exact F4 fold/query alignment')
    outer=d['outer'];q=d['q'];groups=np.array(d['groups']);predictions={};receipts=[];failure=[]
    dims={key:sum(64 if name=='pca' else x.shape[1] for name,x in feature_layout(key,features)) for key in [f'D{i}' for i in range(10)]}
    m['feature_dimensions']=dims;m['status']='PROTOCOL_FROZEN_BEFORE_EXPERIMENTAL_FITS';m['frozen_protocol_sha256']=identity(m['protocol']);m['planned']=dict(configurations=len(configurations()),logical_outer_trials=len(configurations())*5,reused_outer_trials=90,new_outer_trials=535,ridge_factorizations=180,peak_memory_estimate_MiB=900,actual_memory_gate='None; compact arrays and one CPU worker')
    write_manifest(m);print('FROZEN_PLAN '+json.dumps(m['planned'])+' DIMENSIONS '+json.dumps(dims),flush=True)
    with MemoryMonitor() as memory,threadpool_limits(limits=1):
        for spec in configurations():
            if spec['features']!='D0':continue
            key=config_key(spec);case=CASES[spec['case']];model={'ridge':'M2_FULL','lightgbm':'M3_FULL','soft_mlp':'M4_SOFT','hard_mlp':'M5_HARD'}[spec['family']]
            path=F4/case['phase']/'predictions'/f"{spec['case']}_{model}.npy";require(sha(path)==read(F4/'manifest.json')['files'][path.relative_to(F4).as_posix()]['sha256'],'Historical OOF checksum');pred=np.load(path,allow_pickle=False)
            acts=sorted(range(10) if 'mlp' in spec['family'] and case['phase']=='f4b' else case['actions'],key=lambda a:(COSTS[a],a))
            require(pred.shape==(n,len(acts)) and np.isfinite(pred).all(),'Compatible F4 baseline')
            predictions[key]=pred;receipts.append(dict(**spec,key=key,fold=-1,status='REUSED_F4',outputs=acts,score_kind='routing_logit' if 'mlp' in spec['family'] else 'quality',path=str(path.relative_to(ROOT)),sha256=sha(path),fit_seconds=0,estimator_fits=0))
        # A single quality decomposition serves all action spaces because Ridge outputs are independent.
        for config in ['D8','D2','D9','D1','D3','D4','D5','D6','D7']:
            blocks=feature_layout(config,features)
            for fold in range(5):
                tr=np.flatnonzero(outer!=fold);ho=np.flatnonzero(outer==fold);seed=5401+fold
                specs=[dict(family='ridge',features=config,case=c,supervision='E0') for c in CASE_IDS]
                old=[previous_trial(temp,config_key(s),fold) for s in specs]
                if all(v is not None for v in old):
                    for spec,(pred,meta) in zip(specs,old):
                        key=config_key(spec);predictions.setdefault(key,np.full((n,len(meta['outputs'])),np.nan))[ho]=pred;receipts.append(meta)
                    continue
                tic=time.perf_counter();inner=grouped_assignment(groups[tr].tolist(),3,seed);ip=np.full((len(ALPHAS),len(tr),10),np.nan)
                for f in range(3):
                    a=tr[inner!=f];b=tr[inner==f];prep=FusionPreprocessor().fit(blocks,a)
                    path,_=svd_path(prep.transform(blocks,a),q[a],prep.transform(blocks,b));ip[:,inner==f,:]=np.array(path)
                chosen_alpha={};search={}
                for spec in specs:
                    case=CASES[spec['case']];scores=[]
                    for j,alpha in enumerate(ALPHAS):
                        chosen=decisions(ip[j][:,case['actions']],case['actions'],COSTS,case['cap'],case['penalty'])
                        scores.append(float((q[tr,chosen]-case['penalty']*COSTS[chosen]/100).mean()))
                    best=max(scores);selected=max(j for j,x in enumerate(scores) if x>=best-1e-12)
                    chosen_alpha[spec['case']]=selected;search[spec['case']]=scores
                prep=FusionPreprocessor().fit(blocks,tr);zt=prep.transform(blocks,tr);zh=prep.transform(blocks,ho)
                pt,coef=svd_path(zt,q[tr],zh);fit_seconds=time.perf_counter()-tic
                # One RAM serialization check of all alpha coefficient arrays.
                reloaded=pickle.loads(pickle.dumps((prep,coef)))
                restored_pred=(reloaded[0].transform(blocks,ho)-reloaded[1]['mean'])@reloaded[1]['coefs'][0]+reloaded[1]['ym']
                require(np.allclose(restored_pred,pt[0],rtol=0,atol=1e-12),'Ridge fusion serialization prediction parity')
                for j,spec in enumerate(specs):
                    key=config_key(spec);acts=CASES[spec['case']]['actions'];sel=chosen_alpha[spec['case']]
                    tic=time.perf_counter();pred=(prep.transform(blocks,ho)-coef['mean'])@coef['coefs'][sel]+coef['ym'];pred=pred[:,acts];ps=time.perf_counter()-tic
                    meta=dict(**spec,key=key,fold=fold,status='SUCCESS',outputs=acts,score_kind='quality',selected_alpha=ALPHAS[sel],inner_scores=search[spec['case']],fit_seconds=fit_seconds/len(specs),shared_fit_group=f'{config}_fold{fold}',estimator_fits=20 if j==0 else 0,fit_count_note='15 inner+5 outer alpha solutions computed once for all5 task spaces;4 SVD factorizations',predict_seconds=ps,reload_parity=True,train_sha256=identity(tr.tolist()),held_sha256=identity(ho.tolist()))
                    record_trial(temp,key,fold,pred,meta);predictions.setdefault(key,np.full((n,len(acts)),np.nan))[ho]=pred;receipts.append(meta)
                print(f'RIDGE {config} fold{fold} {fit_seconds:.2f}s',flush=True)
            m['progress']=dict(stage='ridge',representation=config);write_manifest(m)
        nonlinear_specs=sorted(configurations(),key=lambda spec:(
            0 if spec['family']=='soft_mlp' and spec['features']=='D8' and spec['supervision'] in {'E0','E1','E2'} else 1,
            ['E0','E1','E2','E3'].index(spec['supervision']),
            0 if spec['case']=='b_joint' else 1))
        for spec in nonlinear_specs:
            if spec['family']=='ridge' or spec['features']=='D0':continue
            key=config_key(spec);case=CASES[spec['case']];blocks=feature_layout(spec['features'],features)
            for fold in range(5):
                tr=np.flatnonzero(outer!=fold);ho=np.flatnonzero(outer==fold);seed=5401+fold
                previous=previous_trial(temp,key,fold)
                if previous is not None:pred,meta=previous
                else:
                    tic=time.perf_counter()
                    try:
                        if spec['family']=='lightgbm':
                            prep=FusionPreprocessor().fit(blocks,tr);zt=prep.transform(blocks,tr);zh=prep.transform(blocks,ho);acts=case['actions']
                            model=QualityRegressor(family='lightgbm',seed=seed).fit(zt,q[tr][:,acts])
                            # QualityRegressor's second scalar standardizer is an affine transform;
                            # tree thresholds/partitioning are invariant to the block scaling.
                            t=time.perf_counter();pred=model.predict(zh);ps=time.perf_counter()-t
                            restored_prep,restored=pickle.loads(pickle.dumps((prep,model)))
                            require(np.array_equal(pred,restored.predict(restored_prep.transform(blocks,ho))),'LightGBM fusion serialization parity')
                            meta=dict(outputs=acts,score_kind='quality',estimator_fits=len(acts),predict_seconds=ps,reload_parity=True)
                        else:
                            pred,meta=train_mlp(blocks,q,groups,tr,ho,case,spec['supervision'],seed,spec['family']=='hard_mlp')
                        meta.update(**spec,key=key,fold=fold,status='SUCCESS',fit_seconds=time.perf_counter()-tic,train_sha256=identity(tr.tolist()),held_sha256=identity(ho.tolist()))
                        record_trial(temp,key,fold,pred,meta)
                    except Exception:
                        failure.append(dict(spec=spec,fold=fold,traceback=traceback.format_exc()));m['failures']=failure;write_manifest(m);raise
                predictions.setdefault(key,np.full((n,len(meta['outputs'])),np.nan))[ho]=pred;receipts.append(meta)
                print(f"FIT {key} fold{fold} {meta['fit_seconds']:.2f}s",flush=True)
            m['progress']=dict(stage='nonlinear',configuration=key);write_manifest(m)
        require(len(predictions)==125 and all(len(x)==5500 and np.isfinite(x).all() for x in predictions.values()),'Complete OOF configurations')
        np.savez_compressed(OUT/'oof_predictions.npz',query_ids=np.array(d['ids']),outer_fold=outer,**predictions)
        elapsed=time.perf_counter()-started
    for receipt in receipts:
        if 'history' in receipt:
            history=receipt.pop('history');receipt['epochs_executed']=len(history);receipt['best_inner_stop_loss']=min(v[2] for v in history);receipt['last_inner_losses']=history[-1]
    m['trials']=receipts;m['failures']=failure;m['status']='TRAINING_COMPLETE'
    m['runtime']=dict(training_wall_seconds=elapsed,peak_rss_bytes=memory.peak,process_cpu_seconds=time.process_time()-cpu_started,new_outer_trials=sum(r['status']=='SUCCESS' for r in receipts),reused_outer_trials=5*sum(r['status']=='REUSED_F4' for r in receipts),new_estimator_fits=sum(r['estimator_fits'] for r in receipts),oof_configurations=len(predictions),ridge_svd_factorizations=180,fit_count_convention='Ridge675 inner+225 outer alpha solutions shared across tasks;LGB per-action fits;MLP epoch-selection and refit counted separately; F4 reuse excluded')
    m['oof_sha256']=sha(OUT/'oof_predictions.npz');write_manifest(m)


def main() -> None:
    """Run/resume one compact campaign; reports never trigger model fitting."""
    parser=argparse.ArgumentParser();parser.add_argument('--temp-dir',type=Path,required=True);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--stage',choices=['audit','features','train','report','all'],default='all');args=parser.parse_args()
    global_output=args.output_dir.resolve();require(global_output.is_relative_to(ROOT/'results/pooladapt_router/fiqa') and global_output.name.startswith('f4d_f4e'),'New isolated F4DE output path required');globals()['OUT']=global_output
    temp=args.temp_dir.resolve();require(not temp.is_relative_to(ROOT),'Temporary computation must be outside repository')
    if args.stage=='report':
        from improvement.pooladapt_router.fiqa.f4de_report import publish
        publish(temp,global_output);return
    audit_resources(temp)
    if args.stage=='audit':return
    m=freeze(temp)
    if args.stage in {'features','all'}:build_features(temp,m)
    if args.stage in {'train','all'}:fit_campaign(temp,m)
    if args.stage=='all':
        from improvement.pooladapt_router.fiqa.f4de_report import publish
        publish(temp,global_output)


if __name__=='__main__':
    import warnings
    warnings.filterwarnings('ignore',message='X does not have valid feature names')
    main()
