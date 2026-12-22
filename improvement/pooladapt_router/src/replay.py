"""Offline pointwise CE replay using established project ranking and metrics."""
from __future__ import annotations
from typing import Any
from src.evaluation.retrieval_metrics import ndcg_at_k, recall_at_k, mrr_at_k
from improvement.improvement_2b.cs1_analysis import ce_sort_pool
from .cache_adapter import Candidate
from .io import require


def reconstruct(pool: list[Candidate], selected: list[str], ce: dict[str,float]) -> list[str]:
    """Rerank only selected IDs; Skip returns original RRF; no suffix appended."""
    if not selected:
        return [c.doc_id for c in pool]
    rank={c.doc_id:c.rrf_rank for c in pool}
    require(len(selected)==len(set(selected)) and set(selected)<=set(rank), 'Selected ID mismatch')
    ranked=ce_sort_pool([dict(doc_id=d,rrf_rank=rank[d],ce_score=ce[d]) for d in selected])
    return [r['doc_id'] for r in ranked]


def evaluate(ranking: list[str], qrels: dict[str,float]) -> dict[str,Any]:
    """Use linear-gain project nDCG and positive-only recall/MRR at 10."""
    positive={d for d,v in qrels.items() if v>0}
    return dict(ndcg_at_10=ndcg_at_k(ranking,qrels,10), recall_at_10=recall_at_k(ranking,positive,10),
                mrr_at_10=mrr_at_k(ranking,positive,10))
