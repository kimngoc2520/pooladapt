"""PoolAdapt 2B candidate feature contract (11 pre-Cross-Encoder columns).

Input is exactly one query's 100-candidate hybrid RRF pool. Only retrieval
fields are read; labels, qrels and Cross-Encoder outputs are not accepted as
features. Missing retriever rank/score pairs may be None, empty string or NaN.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

FEATURE_NAMES = (
    "rrf_rank", "rrf_score", "local_rrf_margin", "bm25_rank", "bm25_score_z",
    "dense_rank", "dense_score_z", "rank_displacement", "is_missing_bm25",
    "is_missing_dense", "is_last_rrf_rank",
)
POOL_SIZE = 100
MISSING_RANK = 101
STD_FLOOR = 1e-12
RRF_K = 60
SCORE_ATOL = 1e-10


def _value(row: Mapping[str, Any], key: str) -> float | None:
    raw = row[key]  # absent key is a schema error, not a missing value
    if raw is None or type(raw).__name__ == "NAType" or raw == "":  # pandas.NA
        return None
    number = float(raw)
    if math.isnan(number):
        return None
    if math.isinf(number):
        raise ValueError(f"{key} is infinite")
    return number


def _require_integer_rank(values: list[float | None], name: str) -> list[int | None]:
    out: list[int | None] = []
    for value in values:
        if value is None:
            out.append(None)
            continue
        if not value.is_integer() or not 1 <= value <= POOL_SIZE:
            raise ValueError(f"{name} must contain integer ranks in 1..100")
        out.append(int(value))
    present = [v for v in out if v is not None]
    if len(present) != len(set(present)):
        raise ValueError(f"{name} ranks must be unique within the query")
    return out


def _validate_rank_score_order(
    ranks: list[int | None], scores: list[float | None], doc_ids: list[str], name: str
) -> None:
    pairs = [(r, s, d) for r, s, d in zip(ranks, scores, doc_ids) if r is not None]
    if any(s is None for _, s, _ in pairs):
        raise ValueError(f"{name} rank and score must be present together")
    pairs.sort(key=lambda x: x[0])
    for previous, current in zip(pairs, pairs[1:]):
        _, prev_score, prev_id = previous
        _, curr_score, curr_id = current
        if prev_score < curr_score - SCORE_ATOL:
            raise ValueError(f"{name} scores must be non-increasing with rank")
        if prev_score == curr_score and prev_id > curr_id:
            raise ValueError(f"{name} score ties must use doc_id ascending")


def _zscore(values: list[float | None]) -> list[float]:
    present = np.asarray([v for v in values if v is not None], dtype=np.float64)
    std = present.std(ddof=0) if present.size else 0.0
    if std < STD_FLOOR:
        return [0.0] * len(values)
    mean = present.mean()
    return [0.0 if v is None else float((v - mean) / std) for v in values]


def build_features(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], np.ndarray]:
    """Return (doc_ids, matrix[100, 11]) aligned with input row order."""
    if len(rows) != POOL_SIZE:
        raise ValueError(f"expected {POOL_SIZE} candidates, got {len(rows)}")
    query_ids = [str(r["query_id"]) for r in rows]
    if len(set(query_ids)) != 1:
        raise ValueError("rows must belong to exactly one query")
    doc_ids = [str(r["doc_id"]) for r in rows]
    if any(not d for d in doc_ids) or len(set(doc_ids)) != len(doc_ids):
        raise ValueError("doc_id must be non-empty and unique")

    rrf_rank_raw = [_value(r, "rrf_rank") for r in rows]
    rrf_rank = _require_integer_rank(rrf_rank_raw, "rrf_rank")
    if None in rrf_rank or sorted(rrf_rank) != list(range(1, POOL_SIZE + 1)):
        raise ValueError("rrf_rank must be a permutation of 1..100")
    rrf_scores = [_value(r, "rrf_score") for r in rows]
    if any(v is None for v in rrf_scores):
        raise ValueError("rrf_score must be finite and present")

    sources: dict[str, tuple[list[int | None], list[float | None]]] = {}
    for name in ("bm25", "dense"):
        ranks_raw = [_value(r, f"{name}_rank") for r in rows]
        scores = [_value(r, f"{name}_score") for r in rows]
        ranks = _require_integer_rank(ranks_raw, f"{name}_rank")
        if any((rank is None) != (score is None) for rank, score in zip(ranks, scores)):
            raise ValueError(f"{name} rank and score must be missing together")
        _validate_rank_score_order(ranks, scores, doc_ids, name)
        sources[name] = (ranks, scores)

    bm25_rank, bm25_score = sources["bm25"]
    dense_rank, dense_score = sources["dense"]
    if any(br is None and dr is None for br, dr in zip(bm25_rank, dense_rank)):
        raise ValueError("each candidate must be present in at least one retriever")

    # Verify the recorded RRF score and rank against the fixed k=60 fusion contract.
    expected_rrf = []
    for br, dr in zip(bm25_rank, dense_rank):
        expected_rrf.append((1.0 / (RRF_K + br) if br is not None else 0.0)
                            + (1.0 / (RRF_K + dr) if dr is not None else 0.0))
    for observed, expected in zip(rrf_scores, expected_rrf):
        if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=SCORE_ATOL):
            raise ValueError("rrf_score is inconsistent with BM25/Dense ranks and RRF k=60")
    rrf_order = sorted(range(POOL_SIZE), key=lambda i: (-rrf_scores[i], doc_ids[i]))
    expected_ranks = [0] * POOL_SIZE
    for position, index in enumerate(rrf_order, start=1):
        expected_ranks[index] = position
    if [int(r) for r in rrf_rank] != expected_ranks:
        raise ValueError("rrf_rank is inconsistent with RRF score/doc_id ordering")

    bm25_z, dense_z = _zscore(bm25_score), _zscore(dense_score)
    score_at = {int(rank): float(score) for rank, score in zip(rrf_rank, rrf_scores)}
    matrix = []
    for i in range(POOL_SIZE):
        rank, br, dr = int(rrf_rank[i]), bm25_rank[i], dense_rank[i]
        last = rank == POOL_SIZE
        matrix.append([
            rank,
            float(rrf_scores[i]),
            0.0 if last else float(rrf_scores[i]) - score_at[rank + 1],
            MISSING_RANK if br is None else br,
            bm25_z[i],
            MISSING_RANK if dr is None else dr,
            dense_z[i],
            0.0 if br is None or dr is None else abs(br - dr),
            float(br is None),
            float(dr is None),
            float(last),
        ])
    return doc_ids, np.asarray(matrix, dtype=np.float64)
