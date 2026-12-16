import random

import numpy as np
import pytest

from improvement.improvement_2b.features_2b import (
    FEATURE_NAMES,
    build_features,
)

COL = {name: i for i, name in enumerate(FEATURE_NAMES)}


def pool():
    """Valid synthetic RRF pool with BM25-only, Dense-only and overlap rows."""
    rows = []
    for i in range(1, 101):
        bm_rank = i if i <= 65 else None
        de_rank = i if i <= 30 else (i - 35 if i >= 66 else None)
        bm_score = 100.0 - bm_rank if bm_rank is not None else None
        de_score = 1.0 - 0.001 * de_rank if de_rank is not None else None
        rrf_score = ((1 / (60 + bm_rank)) if bm_rank is not None else 0.0) + ((1 / (60 + de_rank)) if de_rank is not None else 0.0)
        rows.append({"query_id": "q", "doc_id": f"d{i:03d}", "rrf_rank": 0,
                     "rrf_score": rrf_score, "bm25_rank": bm_rank, "bm25_score": bm_score,
                     "dense_rank": de_rank, "dense_score": de_score})
    order = sorted(range(100), key=lambda j: (-rows[j]["rrf_score"], rows[j]["doc_id"]))
    for rank, idx in enumerate(order, start=1):
        rows[idx]["rrf_rank"] = rank
    return rows


def test_schema_is_exact():
    assert len(FEATURE_NAMES) == 11
    ids, x = build_features(pool())
    assert x.shape == (100, 11) and len(set(ids)) == 100 and np.isfinite(x).all()


def test_missing_values_and_flags():
    rows = pool()
    x = build_features(rows)[1]
    bm25_only = next(i for i, r in enumerate(rows) if r["bm25_rank"] is not None and r["dense_rank"] is None)
    dense_only = next(i for i, r in enumerate(rows) if r["dense_rank"] is not None and r["bm25_rank"] is None)
    assert x[bm25_only, COL["dense_rank"]] == 101
    assert x[bm25_only, COL["dense_score_z"]] == 0
    assert x[bm25_only, COL["is_missing_dense"]] == 1
    assert x[bm25_only, COL["rank_displacement"]] == 0
    assert x[dense_only, COL["bm25_rank"]] == 101
    assert x[dense_only, COL["is_missing_bm25"]] == 1


def test_last_rank_and_margin():
    rows = pool()
    _, x = build_features(rows)
    last = next(i for i, r in enumerate(rows) if r["rrf_rank"] == 100)
    rank1 = next(i for i, r in enumerate(rows) if r["rrf_rank"] == 1)
    rank2_score = next(r["rrf_score"] for r in rows if r["rrf_rank"] == 2)
    assert x[last, COL["is_last_rrf_rank"]] == 1
    assert x[last, COL["local_rrf_margin"]] == 0
    assert x[rank1, COL["local_rrf_margin"]] == pytest.approx(rows[rank1]["rrf_score"] - rank2_score)


def test_zscore_uses_present_candidates_only():
    rows = pool()
    _, x = build_features(rows)
    present = x[[i for i, r in enumerate(rows) if r["bm25_score"] is not None], COL["bm25_score_z"]]
    assert present.mean() == pytest.approx(0, abs=1e-12)
    assert present.std() == pytest.approx(1)


def test_constant_scores_give_zero():
    rows = pool()
    for row in rows:
        if row["bm25_rank"] is not None:
            row["bm25_score"] = 5.0
    # Equal BM25 scores require doc_id ascending rank order; this fixture already does.
    assert not build_features(rows)[1][:, COL["bm25_score_z"]].any()


def test_row_order_does_not_change_values():
    rows = pool()
    ids, x = build_features(rows)
    random.Random(0).shuffle(rows)
    ids2, x2 = build_features(rows)
    order = [ids2.index(i) for i in ids]
    assert np.allclose(x, x2[order])


def test_forbidden_columns_are_ignored():
    rows = pool()
    base = build_features(rows)[1]
    for row in rows:
        row.update(ce_score=9.9, qrels=1, budget=20, m_star=7)
    assert np.array_equal(base, build_features(rows)[1])


@pytest.mark.parametrize("mutate", [
    lambda r: r[1].update(doc_id="d001"),
    lambda r: r[1].update(query_id="other"),
    lambda r: r[1].update(rrf_rank=1),
    lambda r: r[0].update(bm25_rank=101),
    lambda r: r[1].update(bm25_rank=r[0]["bm25_rank"]),
    lambda r: r[1].update(bm25_score=1000.0),
    lambda r: r[0].update(dense_score=float("inf")),
    lambda r: r[0].update(rrf_score=float("nan")),
    lambda r: r[0].update(bm25_rank=None, bm25_score=None, dense_rank=None, dense_score=None),
])
def test_invalid_pool_fails_fast(mutate):
    rows = pool()
    mutate(rows)
    with pytest.raises((ValueError, KeyError)):
        build_features(rows)


def test_missing_column_fails_fast():
    rows = pool()
    rows[0].pop("dense_rank")
    with pytest.raises(KeyError):
        build_features(rows)


def rerank(rows):
    order = sorted(range(100), key=lambda j: (-rows[j]["rrf_score"], rows[j]["doc_id"]))
    for rank, idx in enumerate(order, start=1):
        rows[idx]["rrf_rank"] = rank


def test_rrf_score_must_match_source_ranks():
    rows = pool()
    rows[0]["rrf_score"] += 1e-3
    rerank(rows)
    with pytest.raises(ValueError, match="rrf_score is inconsistent"):
        build_features(rows)


def test_rrf_rank_must_follow_score():
    rows = pool()
    first, second = sorted(rows, key=lambda r: r["rrf_rank"])[:2]
    first["rrf_rank"], second["rrf_rank"] = 2, 1
    with pytest.raises(ValueError, match="rrf_rank is inconsistent"):
        build_features(rows)


@pytest.mark.parametrize("source", ["bm25", "dense"])
def test_duplicate_source_rank(source):
    rows = pool()
    a, b = [r for r in rows if r["bm25_rank"] is not None and r["dense_rank"] is not None][:2]
    b[f"{source}_rank"] = a[f"{source}_rank"]
    with pytest.raises(ValueError, match="must be unique"):
        build_features(rows)


@pytest.mark.parametrize("value", [0, 1.5, -1])
def test_source_rank_out_of_domain(value):
    rows = pool()
    rows[0]["bm25_rank"] = value
    with pytest.raises(ValueError, match="integer ranks"):
        build_features(rows)


def test_near_equal_scores_are_not_treated_as_ties():
    rows = pool()
    rows[0]["doc_id"] = "zzz"
    rows[1]["bm25_score"] = rows[0]["bm25_score"] - 1e-12
    rerank(rows)
    build_features(rows)


def test_nan_pair_is_missing():
    rows = pool()
    i = next(i for i, r in enumerate(rows) if r["bm25_rank"] is not None and r["dense_rank"] is None)
    rows[i]["dense_rank"] = rows[i]["dense_score"] = float("nan")
    assert build_features(rows)[1][i, COL["is_missing_dense"]] == 1


def test_pandas_na_pair_is_missing():
    pd = pytest.importorskip("pandas")
    rows = pool()
    i = next(i for i, r in enumerate(rows) if r["bm25_rank"] is not None and r["dense_rank"] is None)
    rows[i]["dense_rank"] = rows[i]["dense_score"] = pd.NA
    assert build_features(rows)[1][i, COL["is_missing_dense"]] == 1
