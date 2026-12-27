"""Frozen deterministic policies accepting only immutable retrieval candidates."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.baselines.pace_ef import normalize_rrf_scores
from .cache_adapter import Candidate
from .io import require


@dataclass(frozen=True)
class Action:
    """Selection policy and logical CE budget."""
    id: str
    policy: str
    k: int


ACTIONS = (Action('A0','skip',0),) + tuple(
    Action(f'A{1+3*p+i}',policy,k)
    for p,policy in enumerate(('prefix','anchor','coverage')) for i,k in enumerate((10,20,50)))
FULL = Action('REF_FULL','full',100)


def order(pool: list[Candidate], policy: str, similarity: np.ndarray | None = None) -> list[str]:
    """Return nested size-K selections; no CE or qrels are accepted.

    Anchor: force the best available BM25 and Dense candidates, then rank by
    equal-weight min-max RRF and mean nonnegative anchor cosine.
    Coverage: facility-location greedy gains sum_j w_j max(rho_i*s_ij-m_j,0),
    w_j=RRF_j/sum(RRF), rho=minmax(RRF,epsilon=1e-8), s=max(0,cosine).
    Both use rank then ID tie breaking, with coverage gain tolerance 1e-12.
    """
    require(policy in {'skip','prefix','full','anchor','coverage'}, 'Unknown policy')
    require(bool(pool) and all(type(c) is Candidate for c in pool), 'Pre-CE schema required')
    require(len({c.doc_id for c in pool})==len(pool) and [c.rrf_rank for c in pool]==list(range(1,len(pool)+1)), 'Invalid input order/IDs')
    ids=[c.doc_id for c in pool]
    if policy in {'skip','prefix','full'}:
        return ids
    require(similarity is not None and similarity.shape==(len(pool),len(pool)) and np.isfinite(similarity).all(), 'Similarity schema')
    sim=np.clip(similarity,0,1)
    rho=np.asarray(normalize_rrf_scores([c.rrf_score for c in pool]),dtype=float)
    if policy=='anchor':
        anchors=[]
        for field in ('bm25_rank','dense_rank'):
            available=[i for i,c in enumerate(pool) if getattr(c,field) is not None]
            i=min(available,key=lambda i:(getattr(pool[i],field),pool[i].rrf_rank,ids[i])) if available else 0
            if i not in anchors:
                anchors.append(i)
        anchors.sort(key=lambda i:(pool[i].rrf_rank,ids[i]))
        score=.5*rho+.5*sim[:,anchors].mean(axis=1)
        rest=sorted((i for i in range(len(pool)) if i not in anchors),key=lambda i:(-score[i],pool[i].rrf_rank,ids[i]))
        return [ids[i] for i in anchors+rest]
    weighted=rho[:,None]*sim
    weights=np.asarray([c.rrf_score for c in pool]); weights=weights/weights.sum()
    maxima=np.zeros(len(pool)); remaining=np.ones(len(pool),dtype=bool); chosen=[]
    # Only the first 50 positions are needed by this frozen action space.
    for _ in range(min(50,len(pool))):
        gains=np.maximum(weighted-maxima,0)@weights
        gains[~remaining]=-np.inf
        best=float(gains.max())
        i=int(np.flatnonzero(remaining & (gains>=best-1e-12))[0])
        chosen.append(i); remaining[i]=False
        maxima=np.maximum(maxima,weighted[i])
    chosen.extend(np.flatnonzero(remaining).tolist())
    return [ids[i] for i in chosen]


def select(ordered: list[str], k: int) -> list[str]:
    """Select exactly K distinct IDs, failing on bad budgets or ordering."""
    require(type(k) is int and 0<=k<=len(ordered) and len(set(ordered))==len(ordered), 'Invalid selection budget/IDs')
    return ordered[:k]
