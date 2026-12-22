"""TRAIN-only adapters; selection objects never contain CE or relevance fields."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .io import ROOT, digest, read_json, require, rows

LOG = ROOT/'results/phase2/01_candidate_logging'
REF = ROOT/'improvement/improvement_2b'
EMB = ROOT/'results/improvement_3/ag5/resources/scifact_dense_gpu_v1'
PATHS = {
    'train_ids': ROOT/'data/scifact/splits/train_query_ids.txt',
    'validation_ids': ROOT/'data/scifact/splits/validation_query_ids.txt',
    'split_metadata': ROOT/'data/scifact/splits/split_metadata.json',
    'train_qrels': ROOT/'data/scifact/qrels/train_split.tsv',
    'candidate_features': LOG/'candidate_features.csv',
    'query_features': LOG/'query_features.csv', 'pool_features': LOG/'pool_features.csv',
    'feature_metadata': LOG/'metadata.json',
    'ce_cache': REF/'cs1_cross_encoder_cache_scores.csv',
    'ce_metadata': REF/'cs1_cross_encoder_cache_metadata.json',
    'ce_validation': REF/'cs1_cross_encoder_cache_validation.json',
    'registered_manifest': REF/'cs_d_protocol_manifest.json',
    'canonical': ROOT/'results/baseline_verification/query_level_table.csv',
    'train_predictions': ROOT/'results/phase2/development_reranking/train/reranking_results.json',
    'corpus': ROOT/'data/scifact/corpus.jsonl',
    'embeddings': EMB/'embeddings.npy', 'embedding_ids': EMB/'document_ids.json',
    'embedding_metadata': EMB/'metadata.json', 'embedding_manifest': EMB/'resource_manifest.json',
    'embedding_receipt': EMB/'import_receipt.json',
}


@dataclass(frozen=True)
class Candidate:
    """Allowlisted immutable pre-CE candidate information."""
    doc_id: str
    rrf_rank: int
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None


def split_ids() -> tuple[list[str], set[str]]:
    """Verify the historical split without opening validation text or qrels."""
    train = PATHS['train_ids'].read_text(encoding='utf-8-sig').split()
    valid = PATHS['validation_ids'].read_text(encoding='utf-8-sig').split()
    m = read_json(PATHS['split_metadata'])
    require(len(train)==len(set(train))==647 and len(valid)==len(set(valid))==162, 'Split counts/duplicates')
    require(not set(train)&set(valid), 'Split overlap')
    require(m['dataset']=='scifact' and m['source_split']=='original_train' and m['random_seed']==42
            and m['train_query_count']==647 and m['validation_query_count']==162
            and m['test_overlap_count']==m['overlap_count']==0, 'Split declaration mismatch')
    return sorted(train, key=int), set(valid)


def validate_pool(pool: list[Candidate], n: int = 100) -> None:
    """Validate IDs, source ranks, RRF parameters and stable pool order."""
    require(len(pool)==n and len({c.doc_id for c in pool})==n, 'Pool count/duplicate IDs')
    require([c.rrf_rank for c in pool]==list(range(1,n+1)), 'RRF rank alignment')
    require(pool==sorted(pool,key=lambda c:(-c.rrf_score,c.doc_id)), 'RRF order mismatch')
    for field in ('bm25_rank','dense_rank'):
        ranks = [getattr(c,field) for c in pool if getattr(c,field) is not None]
        require(len(ranks)==len(set(ranks)) and all(1<=r<=100 for r in ranks), 'Invalid source ranks')
    for c in pool:
        require(bool(c.doc_id) and math.isfinite(c.rrf_score), 'Invalid candidate')
        expected=sum(1/(60+r) for r in (c.bm25_rank,c.dense_rank) if r is not None)
        require(abs(c.rrf_score-expected)<1e-12, 'RRF k=60 reconstruction mismatch')


def load_pools(train: list[str]) -> dict[str,list[Candidate]]:
    """Filter combined Development features before building TRAIN pools."""
    keep=set(train)
    pools: dict[str,list[Candidate]]=defaultdict(list)
    for r in rows(PATHS['candidate_features']):
        if r['query_id'] not in keep:
            continue
        for name in ('bm25_score','dense_score','local_rrf_margin','rank_displacement'):
            require(not r[name] or math.isfinite(float(r[name])), 'Invalid numeric feature')
        pools[r['query_id']].append(Candidate(r['doc_id'], int(r['rrf_rank']), float(r['rrf_score']),
            int(r['bm25_rank']) if r['bm25_rank'] else None, int(r['dense_rank']) if r['dense_rank'] else None))
    require(set(pools)==keep, 'Missing TRAIN pools')
    for pool in pools.values():
        pool.sort(key=lambda c:c.rrf_rank)
        validate_pool(pool)
    return dict(pools)


def load_ce(train: list[str], pools: dict[str,list[Candidate]], path: Path | None = None) -> dict[str,dict[str,float]]:
    """Reuse finite historical scores only; reject absent, corrupt or misaligned pairs."""
    keep=set(train)
    scores: dict[str,dict[str,float]]={q:{} for q in train}
    for r in rows(path or PATHS['ce_cache']):
        q=r['query_id']
        if q not in keep:
            continue
        d=r['doc_id']; rank=int(r['rrf_rank']); value=float(r['ce_score'])
        require(r['split']=='TRAIN' and 1<=rank<=100, 'CE split/rank mismatch')
        require(pools[q][rank-1].doc_id==d and d not in scores[q] and math.isfinite(value), 'CE ID/duplicate/nonfinite')
        scores[q][d]=value
    require(all(set(scores[q])=={c.doc_id for c in pools[q]} for q in train), 'Incomplete CE cache')
    return scores


def load_qrels(train: list[str]) -> dict[str,dict[str,float]]:
    """Read only physical TRAIN qrels and reject foreign query IDs."""
    result: dict[str,dict[str,float]]={q:{} for q in train}
    for r in rows(PATHS['train_qrels'],'\t'):
        q,d,v=r['query-id'],r['corpus-id'],float(r['score'])
        require(q in result and d not in result[q] and math.isfinite(v) and v>=0, 'Invalid TRAIN qrel')
        result[q][d]=v
    require(all(result.values()), 'Missing TRAIN qrels')
    return result


def embeddings() -> tuple[np.ndarray,dict[str,int],dict[str,Any]]:
    """Verify corpus ordering, cache checksums, normalization and recorded revision."""
    import json
    meta=read_json(PATHS['embedding_metadata']); contract=meta['contract']
    manifest=read_json(PATHS['embedding_manifest']); receipt=read_json(PATHS['embedding_receipt'])
    require(contract==manifest['contract'] and meta['status']=='COMPLETE', 'Embedding manifest mismatch')
    require(contract['dataset']=='scifact' and contract['rows']==5183 and contract['dtype']=='float32'
            and contract['max_seq_length']==256, 'Embedding contract')
    require(contract['model']['model_id']=='sentence-transformers/all-MiniLM-L6-v2'
            and contract['model']['local_snapshot_directory_revision']=='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', 'Embedding model')
    require(contract['text_construction']=='title + single space + text, without stripping'
            and contract['normalization']=='src.retrieval.dense.DenseRetriever._normalize, floor=1e-12', 'Embedding preprocessing')
    for name in ('embeddings.npy','document_ids.json','metadata.json'):
        require(digest(EMB/name)==manifest['files'][name]['sha256'], 'Corrupt embedding cache: '+name)
    ids=read_json(PATHS['embedding_ids'])
    corpus_ids=[]
    with PATHS['corpus'].open(encoding='utf-8') as handle:
        for line in handle:
            corpus_ids.append(json.loads(line)['_id'])
    identity=hashlib_identity(ids)
    require(ids==corpus_ids and len(ids)==len(set(ids))==5183, 'Corpus document mapping')
    require(identity==contract['document_order_sha256']==receipt['document_order_sha256'], 'Corpus order digest')
    require(digest(PATHS['corpus'])==contract['corpus_sha256']==receipt['corpus_sha256'], 'Corpus checksum')
    vectors=np.load(PATHS['embeddings'],mmap_mode='r',allow_pickle=False)
    require(vectors.shape==(5183,384) and vectors.dtype==np.float32 and np.isfinite(vectors).all(), 'Embedding array schema')
    norms=np.linalg.norm(vectors,axis=1)
    require(np.max(np.abs(norms-1))<1e-5, 'Embedding normalization')
    return vectors,{d:i for i,d in enumerate(ids)},dict(shape=list(vectors.shape),
        maximum_norm_error=float(np.max(np.abs(norms-1))),
        provenance='VERIFIED_IMPORTED_NOT_OPERATIONAL; CPU/GPU bitwise equivalence NOT_VERIFIED; historical retrieval revision unpinned')


def hashlib_identity(value: Any) -> str:
    """Use the corpus registration canonical JSON identity."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
