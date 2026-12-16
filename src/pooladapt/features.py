"""Extensible candidate-level retrieval features for PoolAdapt (2A & 2B)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

CANDIDATE_FEATURE_NAMES_2B: tuple[str, ...] = (
    "rrf_rank",
    "rrf_score",
    "local_rrf_margin",
    "bm25_rank",
    "bm25_score_z",
    "dense_rank",
    "dense_score_z",
    "rank_displacement",
    "is_missing_bm25",
    "is_missing_dense",
    "is_last_rrf_rank",
)
CANDIDATE_SCHEMA_ORDER_SHA256_2B = hashlib.sha256(
    "\n".join(CANDIDATE_FEATURE_NAMES_2B).encode("utf-8")
).hexdigest()
POOL_SIZE_2B = 100
MISSING_RANK_2B = 101
STD_FLOOR_2B = 1e-12
RRF_K_2B = 60
SCORE_ATOL_2B = 1e-10


def characterize_candidates(candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach source availability and rank-gap signals while preserving candidates."""
    featured: list[dict[str, Any]] = []
    for candidate in candidates:
        item = dict(candidate)
        sparse_rank, dense_rank = item.get("bm25_rank"), item.get("dense_rank")
        item["sparse_dense_agreement"] = sparse_rank is not None and dense_rank is not None
        item["rank_gap"] = abs(sparse_rank - dense_rank) if item["sparse_dense_agreement"] else None
        featured.append(item)
    return featured


def _numeric_or_none(row: Mapping[str, Any], key: str) -> float | None:
    raw = row[key]  # absent key raises KeyError deliberately
    if raw is None or type(raw).__name__ == "NAType" or raw == "":
        return None
    number = float(raw)
    if math.isnan(number):
        return None
    if math.isinf(number):
        raise ValueError(f"{key} is infinite")
    return number


def _require_integer_ranks(values: list[float | None], name: str, pool_size: int) -> list[int | None]:
    out: list[int | None] = []
    for value in values:
        if value is None:
            out.append(None)
            continue
        if not value.is_integer() or not 1 <= value <= pool_size:
            raise ValueError(f"{name} must contain integer ranks in 1..{pool_size}")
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
    for (_, prev_score, prev_id), (_, curr_score, curr_id) in zip(pairs, pairs[1:]):
        if prev_score < curr_score - SCORE_ATOL_2B:
            raise ValueError(f"{name} scores must be non-increasing with rank")
        if prev_score == curr_score and prev_id > curr_id:
            raise ValueError(f"{name} score ties must use doc_id ascending")


def _zscore_present(values: list[float | None]) -> list[float]:
    present = np.asarray([v for v in values if v is not None], dtype=np.float64)
    std = present.std(ddof=0) if present.size else 0.0
    if std < STD_FLOOR_2B:
        return [0.0] * len(values)
    mean = present.mean()
    return [0.0 if v is None else float((v - mean) / std) for v in values]


def verify_feature_schema_2b(feature_names: Sequence[str], expected_sha256: str | None = None) -> None:
    """Validate exact 11-column 2B candidate feature order and SHA-256 fingerprint."""
    if tuple(feature_names) != CANDIDATE_FEATURE_NAMES_2B:
        raise ValueError("feature names/order do not match frozen 11-column 2B whitelist")
    actual_sha = hashlib.sha256("\n".join(feature_names).encode("utf-8")).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"2B schema SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}")
    if actual_sha != CANDIDATE_SCHEMA_ORDER_SHA256_2B:
        raise ValueError("2B schema SHA-256 mismatch with canonical whitelist")


def build_features_2b(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], np.ndarray]:
    """Build the approved 11-column pre-CE feature matrix[100, 11] for one query pool."""
    if len(rows) != POOL_SIZE_2B:
        raise ValueError(f"expected {POOL_SIZE_2B} candidates, got {len(rows)}")
    query_ids = [str(r["query_id"]) for r in rows]
    if len(set(query_ids)) != 1:
        raise ValueError("rows must belong to exactly one query")
    doc_ids = [str(r["doc_id"]) for r in rows]
    if any(not d for d in doc_ids) or len(set(doc_ids)) != len(doc_ids):
        raise ValueError("doc_id must be non-empty and unique")

    rrf_rank = _require_integer_ranks([_numeric_or_none(r, "rrf_rank") for r in rows], "rrf_rank", POOL_SIZE_2B)
    if None in rrf_rank or sorted(rrf_rank) != list(range(1, POOL_SIZE_2B + 1)):
        raise ValueError("rrf_rank must be a permutation of 1..100")
    rrf_scores = [_numeric_or_none(r, "rrf_score") for r in rows]
    if any(v is None for v in rrf_scores):
        raise ValueError("rrf_score must be finite and present")

    sources: dict[str, tuple[list[int | None], list[float | None]]] = {}
    for name in ("bm25", "dense"):
        ranks = _require_integer_ranks(
            [_numeric_or_none(r, f"{name}_rank") for r in rows], f"{name}_rank", POOL_SIZE_2B
        )
        scores = [_numeric_or_none(r, f"{name}_score") for r in rows]
        if any((rk is None) != (sc is None) for rk, sc in zip(ranks, scores)):
            raise ValueError(f"{name} rank and score must be missing together")
        _validate_rank_score_order(ranks, scores, doc_ids, name)
        sources[name] = (ranks, scores)

    bm25_rank, bm25_score = sources["bm25"]
    dense_rank, dense_score = sources["dense"]
    if any(br is None and dr is None for br, dr in zip(bm25_rank, dense_rank)):
        raise ValueError("each candidate must be present in at least one retriever")

    expected_rrf = [
        (1.0 / (RRF_K_2B + br) if br is not None else 0.0)
        + (1.0 / (RRF_K_2B + dr) if dr is not None else 0.0)
        for br, dr in zip(bm25_rank, dense_rank)
    ]
    for observed, expected in zip(rrf_scores, expected_rrf):
        if observed is None or not math.isclose(observed, expected, rel_tol=0.0, abs_tol=SCORE_ATOL_2B):
            raise ValueError("rrf_score is inconsistent with BM25/Dense ranks and RRF k=60")
    rrf_order = sorted(range(POOL_SIZE_2B), key=lambda i: (-float(rrf_scores[i]), doc_ids[i]))
    expected_ranks = [0] * POOL_SIZE_2B
    for pos, idx in enumerate(rrf_order, start=1):
        expected_ranks[idx] = pos
    if [int(r) for r in rrf_rank if r is not None] != expected_ranks:
        raise ValueError("rrf_rank is inconsistent with RRF score/doc_id ordering")

    bm25_z, dense_z = _zscore_present(bm25_score), _zscore_present(dense_score)
    score_at = {int(rank): float(score) for rank, score in zip(rrf_rank, rrf_scores) if rank is not None and score is not None}
    matrix = []
    for i in range(POOL_SIZE_2B):
        rank, br, dr = int(rrf_rank[i]), bm25_rank[i], dense_rank[i]
        last = rank == POOL_SIZE_2B
        matrix.append([
            rank,
            float(rrf_scores[i]),
            0.0 if last else float(rrf_scores[i]) - score_at[rank + 1],
            MISSING_RANK_2B if br is None else br,
            bm25_z[i],
            MISSING_RANK_2B if dr is None else dr,
            dense_z[i],
            0.0 if br is None or dr is None else abs(br - dr),
            float(br is None),
            float(dr is None),
            float(last),
        ])
    return doc_ids, np.asarray(matrix, dtype=np.float64)
