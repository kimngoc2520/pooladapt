"""Generated exact pure source spans: see frozen_source_manifest.json."""
from __future__ import annotations
from collections import Counter
from collections.abc import Mapping, Sequence, Iterable
from typing import Any
from dataclasses import dataclass
import re
import math
import numpy as np
from rank_bm25 import BM25Okapi
from .common import require

# improvement/pooladapt_router/src/cache_adapter.py
@dataclass(frozen=True)
class Candidate:
    """Allowlisted immutable pre-CE candidate information."""
    doc_id: str
    rrf_rank: int
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None


# src/baselines/pace_ef.py
EPSILON = 1e-8


# src/baselines/pace_ef.py
def normalize_rrf_scores(scores: Sequence[float], epsilon: float = EPSILON) -> list[float]:
    """Min-max normalize RRF scores within one candidate pool."""
    if not scores:
        return []
    low, high = min(scores), max(scores)
    denominator = high - low + epsilon
    return [(score - low) / denominator for score in scores]


# improvement/pooladapt_router/src/strategies.py
@dataclass(frozen=True)
class Action:
    """Selection policy and logical CE budget."""
    id: str
    policy: str
    k: int


# improvement/pooladapt_router/src/strategies.py
ACTIONS = (Action('A0','skip',0),) + tuple(
    Action(f'A{1+3*p+i}',policy,k)
    for p,policy in enumerate(('prefix','anchor','coverage')) for i,k in enumerate((10,20,50)))


# improvement/pooladapt_router/src/strategies.py
FULL = Action('REF_FULL','full',100)


# improvement/pooladapt_router/src/strategies.py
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


# improvement/pooladapt_router/src/strategies.py
def select(ordered: list[str], k: int) -> list[str]:
    """Select exactly K distinct IDs, failing on bad budgets or ordering."""
    require(type(k) is int and 0<=k<=len(ordered) and len(set(ordered))==len(ordered), 'Invalid selection budget/IDs')
    return ordered[:k]


# src/retrieval/bm25.py
def tokenize(text: str) -> list[str]:
    """Use a small deterministic tokenizer suitable for the baseline."""
    return re.findall(r"\w+", text.lower())


# src/retrieval/bm25.py
class BM25Retriever:
    """Retrieve documents from a BEIR corpus using BM25Okapi."""

    def __init__(self, corpus: Mapping[str, Mapping[str, Any]]) -> None:
        self.document_ids = list(corpus)
        self._tokenized_corpus = [
            tokenize(f"{document.get('title', '')} {document.get('text', '')}")
            for document in corpus.values()
        ]
        self._index = BM25Okapi(self._tokenized_corpus)

    def retrieve(self, query: str, top_n: int = 100) -> list[dict[str, Any]]:
        if top_n < 0:
            raise ValueError("top_n must be non-negative")
        scores = self._index.get_scores(tokenize(query))
        ranked_indices = sorted(range(len(self.document_ids)), key=lambda index: (-scores[index], self.document_ids[index]))
        return [
            {"id": self.document_ids[index], "score": float(scores[index]), "rank": rank}
            for rank, index in enumerate(ranked_indices[:top_n], start=1)
        ]


# src/retrieval/rrf.py
RRF_K = 60


# src/retrieval/rrf.py
def fuse_ranked_lists(
    ranked_lists: Mapping[str, Sequence[Mapping[str, Any]]], top_n: int = 100, k: int = RRF_K
) -> list[dict[str, Any]]:
    """Fuse ranked lists using standard RRF, retaining source ranks and scores.

    Candidates must expose an ``id`` key. A missing candidate contributes zero.
    """
    if k < 0 or top_n < 0:
        raise ValueError("k and top_n must be non-negative")
    pooled: dict[str, dict[str, Any]] = {}
    for source, candidates in ranked_lists.items():
        seen_in_source: set[str] = set()
        for rank, candidate in enumerate(candidates, start=1):
            document_id = str(candidate["id"])
            if document_id in seen_in_source:
                continue
            seen_in_source.add(document_id)
            result = pooled.setdefault(document_id, {"id": document_id, "rrf_score": 0.0})
            result.update({key: value for key, value in candidate.items() if key != "id"})
            result[f"{source}_rank"] = rank
            if "score" in candidate:
                result[f"{source}_score"] = candidate["score"]
            result["rrf_score"] += 1 / (k + rank)
    results = sorted(pooled.values(), key=lambda item: (-item["rrf_score"], item["id"]))[:top_n]
    for rank, result in enumerate(results, start=1):
        result["rank"] = rank
    return results


# src/pooladapt/selector.py
FROZEN_FEATURES: tuple[str, ...] = (
    "top1_top2_rrf_margin", "top20_overlap", "rank_correlation_union", "score_entropy", "score_gini", "redundancy", "concentration", "sparse_dense_agreement", "sparse_dense_disagreement", "query_length", "num_numeric_tokens", "avg_idf", "max_idf",
)


# src/evaluation/phase2_inputs.py
def validate_pool(pool: Sequence[Mapping[str, Any]]) -> None:
    """Require exactly 100 unique documents, without relevance fields."""
    if len(pool) != 100 or len({str(c['id']) for c in pool}) != 100:
        raise ValueError("expected exactly 100 unique candidate documents")
    if any(any(token in key.lower() for token in ('qrel', 'relevance', 'm_star', 'label')) for c in pool for key in c):
        raise ValueError("relevance fields must never enter selector inputs")


# src/evaluation/phase2_inputs.py
def frozen_features(query: str, pool: Sequence[Mapping[str, Any]],
                    sparse: Sequence[Mapping[str, Any]], dense: Sequence[Mapping[str, Any]],
                    corpus: Mapping[str, Mapping[str, Any]], bm25: BM25Retriever) -> dict[str, float]:
    """Reproduce run_candidate_logging's 13 features without labels or IDs."""
    validate_pool(pool)
    bm, de = {c['id']: c for c in sparse}, {c['id']: c for c in dense}
    scores = np.asarray([c['rrf_score'] for c in pool], dtype=float)
    probs = scores / scores.sum()
    paired = np.asarray([(bm[x]['rank'], de[x]['rank']) for x in set(bm) | set(de) if x in bm and x in de])
    rho = float(np.corrcoef(paired.T)[0, 1]) if len(paired) > 1 and np.std(paired, axis=0).min() > 0 else np.nan
    gaps = [abs(bm[c['id']]['rank'] - de[c['id']]['rank']) for c in pool if c['id'] in bm and c['id'] in de]
    disagreement = float(np.mean(gaps) / 99) if gaps else np.nan
    token_sets = [set(tokenize(corpus[c['id']].get('title', '') + ' ' + corpus[c['id']].get('text', ''))) for c in pool[:20]]
    jac = [len(a & b) / len(a | b) for i, a in enumerate(token_sets) for b in token_sets[:i] if a | b]
    sorted_scores = np.sort(scores)
    gini = float(2 * np.dot(np.arange(1, 101), sorted_scores) / (100 * sorted_scores.sum()) - 101 / 100)
    tokens = tokenize(query)
    idfs = [bm25._index.idf[t] for t in tokens if t in bm25._index.idf]
    values = (scores[0] - scores[1], len({c['id'] for c in sparse[:20]} & {c['id'] for c in dense[:20]}) / 20,
              rho, float(-(probs * np.log(probs)).sum()), gini, float(np.mean(jac)) if jac else np.nan,
              float(scores[:10].sum() / scores.sum()), 1 - disagreement, disagreement,
              len(tokens), sum(t.isnumeric() for t in tokens), float(np.mean(idfs)) if idfs else np.nan,
              max(idfs) if idfs else np.nan)
    return dict(zip(FROZEN_FEATURES, values))


# src/evaluation/retrieval_metrics.py
def _relevance(relevance: Mapping[Any, float] | Iterable[Any], document_id: Any) -> float:
	if isinstance(relevance, Mapping):
		return float(relevance.get(document_id, 0.0))
	return 1.0 if document_id in set(relevance) else 0.0


# src/evaluation/retrieval_metrics.py
def ndcg_at_k(ranked_ids: Sequence[Any], relevance: Mapping[Any, float] | Iterable[Any], k: int = 10) -> float:
	if k <= 0:
		raise ValueError("k must be positive")
	relevance = relevance if isinstance(relevance, Mapping) else {document_id: 1.0 for document_id in relevance}
	gains = [_relevance(relevance, document_id) for document_id in ranked_ids[:k]]
	dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
	ideal = sorted((_relevance(relevance, document_id) for document_id in relevance), reverse=True)[:k]
	idcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal))
	return dcg / idcg if idcg else 0.0


# src/evaluation/retrieval_metrics.py
def recall_at_k(ranked_ids: Sequence[Any], relevant_ids: Iterable[Any], k: int = 10) -> float:
	relevant = set(relevant_ids)
	return len(set(ranked_ids[:k]) & relevant) / len(relevant) if relevant else 0.0


# src/evaluation/retrieval_metrics.py
def mrr_at_k(ranked_ids: Sequence[Any], relevant_ids: Iterable[Any], k: int = 10) -> float:
	relevant = set(relevant_ids)
	for rank, document_id in enumerate(ranked_ids[:k], start=1):
		if document_id in relevant:
			return 1.0 / rank
	return 0.0


# improvement/pooladapt_router/src/rewards.py
def reward(quality: np.ndarray, costs: np.ndarray, penalty: float) -> np.ndarray:
    """Return Q-lambda*C; signed nonpositive rewards remain valid."""
    require(quality.ndim==2 and costs.shape==(quality.shape[1],) and np.isfinite(quality).all()
            and np.isfinite(costs).all() and np.all((costs>=0)&(costs<=1))
            and np.isfinite(penalty) and penalty>=0, 'Invalid reward inputs')
    return quality-penalty*costs


# improvement/pooladapt_router/src/rewards.py
def soft_targets(values: np.ndarray, mask: np.ndarray, temperature: float = .1) -> np.ndarray:
    """Stable row-wise softmax with infeasible actions assigned exactly zero."""
    require(values.ndim==2 and mask.shape==(values.shape[1],) and mask.dtype==bool and mask.any()
            and np.isfinite(values).all() and np.isfinite(temperature) and temperature>0, 'Invalid softmax inputs')
    logits=np.where(mask[None,:],values/temperature,-np.inf)
    weights=np.exp(logits-logits.max(axis=1,keepdims=True))
    return weights/weights.sum(axis=1,keepdims=True)


# improvement/pooladapt_router/src/oracle.py
def winners(values: np.ndarray, costs: np.ndarray, feasible: np.ndarray) -> np.ndarray:
    """Exact ties favor lower logical cost then numeric stable action order."""
    require(values.ndim==2 and costs.shape==feasible.shape==(values.shape[1],)
            and feasible.dtype==bool and feasible.any() and np.isfinite(values).all(), 'Invalid Oracle inputs')
    order=sorted(np.flatnonzero(feasible),key=lambda i:(costs[i],i))
    return np.asarray(order)[np.argmax(values[:,order],axis=1)]


# improvement/pooladapt_router/src/oracle.py
def bootstrap(quality: np.ndarray, costs: np.ndarray, config: dict[str,Any]) -> list[dict[str,Any]]:
    """10,000 paired query resamples; best-static choice is recomputed each time."""
    n=quality.shape[0]; rng=np.random.default_rng(config['bootstrap']['seed'])
    descriptions=[]; specifications=[]
    for k in (10,20,50):
        ix=np.array([1,4,7])+(0 if k==10 else 1 if k==20 else 2)
        q=quality[:,ix]; descriptions.append(('same_budget',k,'',float(q.max(axis=1).mean()-q.mean(axis=0).max())))
        specifications.append(('same',q,None,None))
    for cap in config['budget_caps']:
        for penalty in config['lambda_grid']:
            r=quality-penalty*costs; feasible=costs*100<=cap
            win=winners(r,costs,feasible); observed=r[np.arange(n),win]
            prefix=feasible & (np.arange(len(costs))<4); bw=winners(r,costs,prefix)
            descriptions.append(('oracle_minus_refitted_static_reward',cap,penalty,float(observed.mean()-r[:,feasible].mean(axis=0).max())))
            specifications.append(('same',r[:,feasible],observed,None))
            descriptions.append(('joint_minus_budget_reward',cap,penalty,float(np.mean(observed-r[np.arange(n),bw]))))
            specifications.append(('paired',observed-r[np.arange(n),bw],None,None))
            # Cost/quality differences at fixed cap are explicitly unmatched-cost diagnostics.
            descriptions.append(('joint_minus_budget_quality_unmatched',cap,penalty,float(np.mean(quality[np.arange(n),win]-quality[np.arange(n),bw]))))
            specifications.append(('paired',quality[np.arange(n),win]-quality[np.arange(n),bw],None,None))
    b=config['bootstrap']['resamples']; samples=np.empty((b,len(specifications)))
    for start in range(0,b,250):
        count=min(250,b-start)
        counts=np.zeros((count,n),dtype=float)
        draws=rng.integers(0,n,size=(count,n))
        for i in range(count):
            counts[i]=np.bincount(draws[i],minlength=n)/n
        for j,(kind,values,oracle,_) in enumerate(specifications):
            if kind=='paired':
                samples[start:start+count,j]=counts@values
            else:
                means=counts@values
                best=values.max(axis=1) if oracle is None else oracle
                samples[start:start+count,j]=counts@best-means.max(axis=1)
    intervals=np.quantile(samples,[.025,.975],axis=0)
    return [dict(comparison=name,budget=cap,penalty=penalty,point=point,
                 ci95_low=float(intervals[0,j]),ci95_high=float(intervals[1,j]),
                 resamples=b,seed=config['bootstrap']['seed'],unit='paired TRAIN query',
                 static_refit=name in {'same_budget','oracle_minus_refitted_static_reward'})
            for j,(name,cap,penalty,point) in enumerate(descriptions)]


# improvement/pooladapt_router/src/features.py
Q=['query_length','num_numeric_tokens','avg_idf','max_idf']


# improvement/pooladapt_router/src/features.py
P1=['top20_overlap','rank_correlation_union','sparse_dense_disagreement','dual_retriever_fraction']


# improvement/pooladapt_router/src/features.py
P2=['top1_top2_rrf_margin','score_entropy','score_gini','concentration']


# improvement/pooladapt_router/src/features.py
P3=['redundancy','prefix_anchor_jaccard10','prefix_coverage_jaccard10','anchor_coverage_jaccard10']


# improvement/pooladapt_router/src/features.py
SCHEMAS={'QUERY':Q,'POOL':P1+P2+P3,'FULL':Q+P1+P2+P3,'FULL_NO_DIVERSITY':Q+P1+P2}

