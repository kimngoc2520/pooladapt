"""Synthetic unit tests for PoolAdapt 2B utility, noise gate, Ridge CV, tie-break & TEST isolation."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from improvement.improvement_2b.features_2b import (
    FEATURE_NAMES as FEATURE_NAMES_2B_REF,
    build_features as build_features_2b_ref,
)
from src.evaluation.retrieval_metrics import ndcg_at_k
from src.pooladapt.features import (
    CANDIDATE_FEATURE_NAMES_2B,
    CANDIDATE_SCHEMA_ORDER_SHA256_2B,
    build_features_2b,
    verify_feature_schema_2b,
)
from src.pooladapt.selector import (
    ALPHA_GRID_2B,
    assert_train_only_scope,
    compute_candidate_utility_draws,
    evaluate_noise_gate,
    generate_utility_dataset,
    load_ce_scores_csv,
    predict_and_select_2b,
    rank_candidates_by_prediction,
    rerank_subset_from_ce_scores,
    select_candidates_for_reranking,
    stream_seed_sequence,
    train_ridge_selector_cv,
)
from src.reranking.cross_encoder import CrossEncoderReranker


def _make_synthetic_pool(query_id: str, seed_offset: int = 0) -> list[dict]:
    """Create a deterministic 100-candidate hybrid pool consistent with RRF k=60."""
    rows = []
    for i in range(1, 101):
        # Mix agreement and missingness cleanly across queries
        idx = ((i - 1 + seed_offset) % 100) + 1
        bm_rank = idx if idx <= 65 else None
        de_rank = idx if idx <= 30 else (idx - 35 if idx >= 66 else None)
        bm_score = 100.0 - bm_rank if bm_rank is not None else None
        de_score = 1.0 - 0.001 * de_rank if de_rank is not None else None
        rrf_score = (1.0 / (60 + bm_rank) if bm_rank is not None else 0.0) + (
            1.0 / (60 + de_rank) if de_rank is not None else 0.0
        )
        rows.append({
            "query_id": query_id,
            "doc_id": f"{query_id}_d{i:03d}",
            "rrf_rank": 0,
            "rrf_score": rrf_score,
            "bm25_rank": bm_rank,
            "bm25_score": bm_score,
            "dense_rank": de_rank,
            "dense_score": de_score,
            "text": f"synthetic doc {i}",
        })
    order = sorted(range(100), key=lambda j: (-rows[j]["rrf_score"], rows[j]["doc_id"]))
    for rank, pos in enumerate(order, start=1):
        rows[pos]["rrf_rank"] = rank
    rows.sort(key=lambda r: (r["rrf_rank"], r["doc_id"]))
    return rows


def test_feature_schema_parity_and_hash():
    expected_sha = "151df13785dcdcc8ab3a9aa30ee75aa99c335e22ef95860b843c115ed940142f"
    assert CANDIDATE_FEATURE_NAMES_2B == FEATURE_NAMES_2B_REF
    assert CANDIDATE_SCHEMA_ORDER_SHA256_2B == expected_sha
    verify_feature_schema_2b(CANDIDATE_FEATURE_NAMES_2B, expected_sha256=expected_sha)

    pool = _make_synthetic_pool("q1")
    ids_src, mat_src = build_features_2b(pool)
    ids_ref, mat_ref = build_features_2b_ref(pool)
    assert ids_src == ids_ref
    assert np.allclose(mat_src, mat_ref, atol=1e-12)

    with pytest.raises(ValueError):
        verify_feature_schema_2b(list(reversed(CANDIDATE_FEATURE_NAMES_2B)))
    with pytest.raises(ValueError):
        verify_feature_schema_2b(CANDIDATE_FEATURE_NAMES_2B, expected_sha256="0" * 64)


def test_rng_reproducibility_and_stream_isolation():
    pool = _make_synthetic_pool("q_rng")
    qrels = {pool[0]["doc_id"]: 1, pool[15]["doc_id"]: 1}
    ce_scores = {c["doc_id"]: 10.0 - 0.05 * c["rrf_rank"] for c in pool}

    s1 = stream_seed_sequence("q_rng", pool[5]["doc_id"], 20, base_seed=42)
    s2 = stream_seed_sequence("q_rng", pool[5]["doc_id"], 20, base_seed=42)
    s_other_b = stream_seed_sequence("q_rng", pool[5]["doc_id"], 30, base_seed=42)
    assert s1.entropy == s2.entropy
    assert s1.entropy != s_other_b.entropy

    r1 = compute_candidate_utility_draws("q_rng", pool[5], pool, qrels, ce_scores, 20, num_contexts=32, seed=42)
    r2 = compute_candidate_utility_draws("q_rng", pool[5], pool, qrels, ce_scores, 20, num_contexts=32, seed=42)
    assert r1["draws"] == r2["draws"]
    assert len(r1["draws"]) == 32
    expected_se = float(np.std(r1["draws"], ddof=1) / math.sqrt(32))
    assert r1["se"] == pytest.approx(expected_se)
    assert r1["half_a_mean"] == pytest.approx(float(np.mean(r1["draws"][:16])))
    assert r1["half_b_mean"] == pytest.approx(float(np.mean(r1["draws"][16:])))


def test_utility_uses_all_qrels_for_idcg_and_excludes_zero_in_pool_pos():
    p_elig = _make_synthetic_pool("q_elig")
    p_zero = _make_synthetic_pool("q_zero")
    # q_elig has 1 positive in pool + 1 missed positive outside pool (must still enter IDCG!)
    qrels = {
        "q_elig": {p_elig[2]["doc_id"]: 1, "outside_corpus_doc": 1},
        "q_zero": {"only_outside_doc": 1},
    }
    ce_elig = {c["doc_id"]: 10.0 - 0.01 * c["rrf_rank"] for c in p_elig}
    ce_zero = {c["doc_id"]: 10.0 - 0.01 * c["rrf_rank"] for c in p_zero}

    out = generate_utility_dataset(
        {"q_elig": p_elig, "q_zero": p_zero},
        qrels,
        {"q_elig": ce_elig, "q_zero": ce_zero},
        budgets=(10, 20, 30, 50),
        num_contexts=32,
        seed=42,
    )
    assert out["utility_name"] == "observed_qrels_utility"
    assert out["eligible_query_ids"] == ["q_elig"]
    assert out["excluded_zero_positive_query_ids"] == ["q_zero"]
    assert out["excluded_zero_positive_count"] == 1
    assert len(out["records"]) == 100

    # Target at rank 3 (positive) must have lower max utility because IDCG denominator includes 2 positives
    pos_rec = next(r for r in out["records"] if r["doc_id"] == p_elig[2]["doc_id"])
    assert pos_rec["scalar_target"] == pytest.approx(sum(pos_rec["per_budget_mean"].values()) / 4.0)
    assert 0.0 < pos_rec["scalar_target"] < 1.0


def test_noise_gate_pass_fail_coverage_and_se_report():
    # Construct synthetic queries with positive & stable split-half correlation -> PASS
    rng = np.random.default_rng(123)
    good_records = []
    qids = [f"q{i}" for i in range(6)]
    for qid in qids:
        for idx in range(100):
            base = (0.05 + 0.03 * idx) if idx < 15 else 0.0
            noise_a = 0.01 * rng.normal() if idx < 15 else 0.0
            noise_b = 0.01 * rng.normal() if idx < 15 else 0.0
            ha, hb = base + noise_a, base + noise_b
            good_records.append({
                "query_id": qid,
                "doc_id": f"{qid}_d{idx}",
                "scalar_target": 0.5 * (ha + hb),
                "scalar_se": 0.01,
                "half_a_scalar": ha,
                "half_b_scalar": hb,
            })
    res_pass = evaluate_noise_gate(good_records, qids)
    assert res_pass["status"] == "PASS" and res_pass["passed"] is True
    assert res_pass["gate1_pass"] and res_pass["gate2_pass"] and res_pass["gate3_pass"]
    assert set(res_pass["gate3_sensitivity"].keys()) == {0.30, 0.50, 0.70}
    assert res_pass["report_only_se_over_abs_mean"]["eligible_candidates"] > 0

    # Fail Gate 3 coverage (<50% eligible queries have nonzero variance across halves)
    low_cov_records = []
    for qi, qid in enumerate(qids):
        for idx in range(100):
            if qi < 2 and idx < 15:
                ha, hb = 0.2 + 0.01 * idx, 0.2 + 0.01 * idx
            elif qi == 2 and idx < 15:
                ha, hb = 0.2, 0.2  # zero variance in query -> invalid Pearson
            else:
                ha, hb = 0.0, 0.0
            low_cov_records.append({
                "query_id": qid,
                "doc_id": f"{qid}_d{idx}",
                "scalar_target": 0.5 * (ha + hb),
                "scalar_se": 0.01,
                "half_a_scalar": ha,
                "half_b_scalar": hb,
            })
    res_low_cov = evaluate_noise_gate(low_cov_records, qids)
    assert res_low_cov["status"] == "NOISE_GATE_FAIL"
    assert res_low_cov["gate3_coverage"] == pytest.approx(2 / 6)
    assert res_low_cov["gate3_coverage_pass"] is False

    # Fail Gate 1 (<5% nonzero scalar candidates)
    sparse_records = [
        {**r, "scalar_target": (r["scalar_target"] if int(r["doc_id"].split("_d")[1]) < 2 else 0.0)}
        for r in good_records
    ]
    res_g1_fail = evaluate_noise_gate(sparse_records, qids)
    assert res_g1_fail["gate1_pass"] is False and res_g1_fail["status"] == "NOISE_GATE_FAIL"

    # Fail Gate 3 mean correlation < tau (negative correlation)
    neg_records = [{**r, "half_b_scalar": -r["half_b_scalar"]} for r in good_records]
    res_neg = evaluate_noise_gate(neg_records, qids)
    assert res_neg["gate3_pass"] is False and res_neg["status"] == "NOISE_GATE_FAIL"

    # Ridge MUST refuse to run when noise gate fails
    with pytest.raises(RuntimeError, match="NOISE_GATE_FAIL"):
        train_ridge_selector_cv({}, neg_records, {}, {}, res_neg)


def test_ridge_groupkfold_one_se_uses_ndcg20_and_never_mse():
    # Build 10 synthetic queries where positive docs correlate with dense_score_z/bm25_score_z
    pools = {}
    qrels = {}
    ce_scores = {}
    utility_records = []
    qids = [f"q{i:02d}" for i in range(10)]
    for i, qid in enumerate(qids):
        pool = _make_synthetic_pool(qid, seed_offset=i)
        pools[qid] = pool
        pos_ids = {pool[5]["doc_id"], pool[25]["doc_id"]}
        qrels[qid] = {d: 1 for d in pos_ids}
        ce_scores[qid] = {
            c["doc_id"]: (10.0 if c["doc_id"] in pos_ids else -0.01 * c["rrf_rank"])
            for c in pool
        }
        _, x = build_features_2b(pool)
        # Positive docs exist at rrf_rank 6 and 26 -> align target slightly with rrf_score + dense_score_z
        for row_idx, c in enumerate(pool):
            val = 0.4 if c["doc_id"] in pos_ids else (0.02 * x[row_idx, 6] if row_idx < 25 else 0.0)
            utility_records.append({
                "query_id": qid,
                "doc_id": c["doc_id"],
                "rrf_rank": c["rrf_rank"],
                "scalar_target": val,
                "scalar_se": 0.01,
                "half_a_scalar": val,
                "half_b_scalar": val,
            })

    gate = evaluate_noise_gate(utility_records, qids)
    assert gate["passed"] is True

    res = train_ridge_selector_cv(
        pools,
        utility_records,
        qrels,
        ce_scores,
        gate,
        alpha_grid=ALPHA_GRID_2B,
        n_splits=5,
        primary_budget=20,
        train_query_ids=qids,
    )
    assert len(res["cv_table"]) == 9
    assert len(res["fold_assignments"]) == 5
    # Verify GroupKFold strictly partitions queries
    flat_assigned = [q for fold in res["fold_assignments"] for q in fold]
    assert len(flat_assigned) == 10 and set(flat_assigned) == set(qids)
    # Verify one-SE rule math explicitly: largest alpha >= best_mean - best_alpha_se
    best_entry = max(
        (e for e in res["cv_table"] if e["mean_score"] == res["best_mean_score"]),
        key=lambda e: e["alpha"],
    )
    expected_se = float(np.std(best_entry["fold_scores"], ddof=1) / math.sqrt(5))
    assert res["best_alpha_se"] == pytest.approx(expected_se)
    expected_selected = max(
        e["alpha"] for e in res["cv_table"] if e["mean_score"] >= res["best_mean_score"] - expected_se
    )
    assert res["selected_alpha"] == expected_selected

    selected, preds = predict_and_select_2b(res["pipeline"], pools[qids[0]], budget=20)
    assert len(selected) == 20 and len(preds) == 100


def test_one_se_chooses_larger_alpha_within_se_even_with_higher_mse(monkeypatch):
    # Verify explicitly that alpha selection uses nDCG@10 one-SE rule (NOT min-MSE).
    import src.pooladapt.selector as sel

    pools = {f"q{i:02d}": _make_synthetic_pool(f"q{i:02d}", seed_offset=i) for i in range(5)}
    qids = sorted(pools)
    qrels = {qid: {pools[qid][0]["doc_id"]: 1} for qid in qids}
    ce_scores = {qid: {c["doc_id"]: 1.0 for c in pools[qid]} for qid in qids}
    utility_records = [
        {
            "query_id": qid,
            "doc_id": c["doc_id"],
            "rrf_rank": c["rrf_rank"],
            "scalar_target": (0.3 if c["rrf_rank"] <= 5 else 0.0),
            "scalar_se": 0.01,
            "half_a_scalar": (0.3 if c["rrf_rank"] <= 5 else 0.0),
            "half_b_scalar": (0.3 if c["rrf_rank"] <= 5 else 0.0),
        }
        for qid in qids
        for c in pools[qid]
    ]
    gate = {"passed": True}

    # Make MSE favor alpha=0.001, best nDCG@10 mean favor alpha=1.0, and alpha=100.0 fall inside 1-SE
    fold_ndcg_by_alpha = {
        0.001: [0.50, 0.50, 0.50, 0.50, 0.50],  # lowest MSE in this test, but lower nDCG
        1.0: [0.90, 0.80, 0.70, 0.85, 0.75],    # best mean = 0.80, SE = std([.9,.8,.7,.85,.75], ddof=1)/sqrt(5) ≈ 0.03535
        100.0: [0.78, 0.78, 0.78, 0.78, 0.78],  # mean = 0.78 >= 0.80 - 0.03535 -> selected!
        10000.0: [0.60, 0.60, 0.60, 0.60, 0.60],
    }

    call_idx = {"alpha_pos": -1}
    alpha_list = [0.001, 1.0, 100.0, 10000.0]

    class DummyPipe:
        def __init__(self, steps):
            self.alpha = steps[-1][1].alpha

        def fit(self, X, y):
            return self

        def predict(self, X):
            # Constant predictions trigger rrf_rank ascending tie-break; MSE lowest at alpha=0.001
            val = 0.015 if self.alpha == 0.001 else 5.0
            return np.full(len(X), val)

    monkeypatch.setattr(sel, "Pipeline", DummyPipe)

    # Map each held-out fold query to the prescribed nDCG score for that alpha
    seen = {}

    def fake_ndcg(ranked, rel, k=10):
        # Identify alpha from current fit count (5 folds per alpha)
        idx = len(seen) // 5
        fold = len(seen) % 5
        a = alpha_list[idx]
        seen[len(seen)] = a
        return fold_ndcg_by_alpha[a][fold]

    monkeypatch.setattr(sel, "ndcg_at_k", fake_ndcg)
    out = train_ridge_selector_cv(
        pools, utility_records, qrels, ce_scores, gate, alpha_grid=alpha_list, n_splits=5
    )
    assert out["best_alpha"] == 1.0
    assert out["selected_alpha"] == 100.0


def test_selector_tie_break_and_cross_encoder_reranker_preservation():
    # Equal predicted scores tie-break strictly by (rrf_rank ASC, doc_id ASC)
    cands = [
        {"doc_id": "d_b", "rrf_rank": 3, "text": "b"},
        {"doc_id": "d_a", "rrf_rank": 3, "text": "a"},
        {"doc_id": "d_top", "rrf_rank": 1, "text": "t"},
        {"doc_id": "d_mid", "rrf_rank": 2, "text": "m"},
    ]
    pred_ranked = rank_candidates_by_prediction(cands, [1.0, 1.0, 1.0, 1.0])
    assert [c["doc_id"] for c in pred_ranked] == ["d_top", "d_mid", "d_a", "d_b"]

    # Selector prefers d_b (rank 3) and d_mid (rank 2) and d_a (rank 3) over d_top (rank 1)
    # BEFORE passing to untouched CrossEncoderReranker, selector re-sorts selected by (rrf_rank, doc_id)
    selected = select_candidates_for_reranking(cands, [5.0, 4.0, 1.0, 3.0], budget=3, prepare_for_ce=True)
    assert [c["doc_id"] for c in selected] == ["d_mid", "d_a", "d_b"]

    class ConstantTieModel:
        def predict(self, pairs):
            return [0.5 for _ in pairs]

    reranker = CrossEncoderReranker(top_k=3, model=ConstantTieModel())
    ce_input = [{**c, "id": c["doc_id"]} for c in selected]
    reranked = reranker.rerank("query", ce_input, top_k=3)
    # Because selector pre-ordered by (rrf_rank ASC, doc_id ASC), untouched CrossEncoderReranker preserves it on CE ties!
    assert [r["id"] for r in reranked] == ["d_mid", "d_a", "d_b"]
    assert rerank_subset_from_ce_scores(selected, {c["doc_id"]: 0.5 for c in selected}, cutoff=3) == ["d_mid", "d_a", "d_b"]


def test_parameterized_ce_csv_and_test_isolation_guards(tmp_path: Path):
    train_csv = tmp_path / "train_val_ce_scores.csv"
    with train_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "doc_id", "ce_score"])
        w.writerow(["train_q1", "d1", "1.25"])
        w.writerow(["val_q2", "d2", "2.50"])

    loaded = load_ce_scores_csv(train_csv, allowed_query_ids={"train_q1"}, forbidden_test_query_ids={"test_q999"})
    assert list(loaded.keys()) == ["train_q1"] and loaded["train_q1"]["d1"] == 1.25

    contaminated_csv = tmp_path / "contaminated_ce_scores.csv"
    with contaminated_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "doc_id", "ce_score"])
        w.writerow(["train_q1", "d1", "1.25"])
        w.writerow(["test_q999", "d2", "9.99"])

    with pytest.raises(ValueError, match="prohibited TEST query_id"):
        load_ce_scores_csv(contaminated_csv, forbidden_test_query_ids={"test_q999"})

    # Refusing any path targeting qrels/test.tsv or final_gpu
    with pytest.raises(ValueError, match="TEST artifact path"):
        load_ce_scores_csv(Path("data/scifact/qrels/test.tsv"))
    with pytest.raises(ValueError, match="TEST artifact path"):
        load_ce_scores_csv(Path("results/phase2/evaluation/final_gpu/ce.csv"))

    # Utility generation & CV must fail if any TEST query ID is passed
    pool = _make_synthetic_pool("test_q1")
    with pytest.raises(ValueError, match="TEST query IDs are prohibited"):
        generate_utility_dataset(
            {"test_q1": pool},
            {"test_q1": {pool[0]["doc_id"]: 1}},
            {"test_q1": {c["doc_id"]: 1.0 for c in pool}},
            forbidden_test_query_ids={"test_q1"},
        )


def test_builder_parity_valid_pools_edge_cases():
    # 1. Mixed missingness + string/nan representations + shuffled row order
    rng = np.random.default_rng(123)
    pool_mixed = _make_synthetic_pool("q_mix", seed_offset=7)
    for row in pool_mixed:
        if row["bm25_rank"] is None:
            row["bm25_rank"] = ""
            row["bm25_score"] = float("nan")
        if row["dense_rank"] is None:
            row["dense_score"] = None
    shuffled_idx = rng.permutation(len(pool_mixed))
    pool_shuffled = [dict(pool_mixed[i]) for i in shuffled_idx]

    # 2. Constant non-missing retriever scores (std < 1e-12 -> zscore falls back to 0.0) and rank ties
    pool_const = []
    for i in range(1, 101):
        bm_rank = i if i <= 80 else None
        de_rank = i if i >= 21 else None
        bm_score = 10.0 if bm_rank is not None else None
        de_score = 0.5 if de_rank is not None else None
        rrf_score = (1.0 / (60 + bm_rank) if bm_rank is not None else 0.0) + (
            1.0 / (60 + de_rank) if de_rank is not None else 0.0
        )
        pool_const.append({
            "query_id": "q_const",
            "doc_id": f"q_const_d{i:03d}",
            "rrf_rank": 0,
            "rrf_score": rrf_score,
            "bm25_rank": bm_rank,
            "bm25_score": bm_score,
            "dense_rank": de_rank,
            "dense_score": de_score,
            "text": f"const doc {i}",
        })
    order = sorted(range(100), key=lambda j: (-pool_const[j]["rrf_score"], pool_const[j]["doc_id"]))
    for rank, pos in enumerate(order, start=1):
        pool_const[pos]["rrf_rank"] = rank
    pool_const.sort(key=lambda r: (r["rrf_rank"], r["doc_id"]))

    expected_sha = "151df13785dcdcc8ab3a9aa30ee75aa99c335e22ef95860b843c115ed940142f"
    assert CANDIDATE_FEATURE_NAMES_2B == FEATURE_NAMES_2B_REF
    assert CANDIDATE_SCHEMA_ORDER_SHA256_2B == expected_sha

    pools_to_check = [
        _make_synthetic_pool("q_std", seed_offset=0),
        _make_synthetic_pool("q_off17", seed_offset=17),
        _make_synthetic_pool("q_off53", seed_offset=53),
        pool_shuffled,
        pool_const,
    ]
    col = {name: idx for idx, name in enumerate(CANDIDATE_FEATURE_NAMES_2B)}
    for pool in pools_to_check:
        ids_src, mat_src = build_features_2b(pool)
        ids_ref, mat_ref = build_features_2b_ref(pool)
        assert ids_src == ids_ref
        assert mat_src.shape == (100, 11)
        assert mat_ref.shape == (100, 11)
        assert np.array_equal(mat_src, mat_ref)
        for row_idx, row in enumerate(pool):
            bm_missing = row["bm25_rank"] is None or row["bm25_rank"] == "" or (
                isinstance(row["bm25_rank"], float) and math.isnan(row["bm25_rank"])
            )
            de_missing = row["dense_rank"] is None or row["dense_rank"] == "" or (
                isinstance(row["dense_rank"], float) and math.isnan(row["dense_rank"])
            )
            assert mat_src[row_idx, col["is_missing_bm25"]] == float(bm_missing)
            assert mat_src[row_idx, col["is_missing_dense"]] == float(de_missing)
            if bm_missing:
                assert mat_src[row_idx, col["bm25_rank"]] == 101.0
                assert mat_src[row_idx, col["bm25_score_z"]] == 0.0
                assert mat_src[row_idx, col["rank_displacement"]] == 0.0
            if de_missing:
                assert mat_src[row_idx, col["dense_rank"]] == 101.0
                assert mat_src[row_idx, col["dense_score_z"]] == 0.0
                assert mat_src[row_idx, col["rank_displacement"]] == 0.0
            if row["rrf_rank"] == 100:
                assert mat_src[row_idx, col["is_last_rrf_rank"]] == 1.0
                assert mat_src[row_idx, col["local_rrf_margin"]] == 0.0


def test_builder_parity_invalid_inputs():
    def _assert_same_error(rows: list[dict], expected_exc: type[Exception]) -> None:
        with pytest.raises(expected_exc) as exc_ref:
            build_features_2b_ref([dict(r) for r in rows])
        with pytest.raises(expected_exc) as exc_src:
            build_features_2b([dict(r) for r in rows])
        assert type(exc_ref.value) is type(exc_src.value) is expected_exc

    # Duplicate rrf_rank
    dup_rrf = _make_synthetic_pool("q_inv1")
    dup_rrf[1]["rrf_rank"] = dup_rrf[0]["rrf_rank"]
    _assert_same_error(dup_rrf, ValueError)

    # Duplicate bm25_rank and duplicate dense_rank
    dup_bm = _make_synthetic_pool("q_inv2")
    present_bm = [i for i, r in enumerate(dup_bm) if r["bm25_rank"] is not None]
    dup_bm[present_bm[1]]["bm25_rank"] = dup_bm[present_bm[0]]["bm25_rank"]
    _assert_same_error(dup_bm, ValueError)

    dup_de = _make_synthetic_pool("q_inv2b")
    present_de = [i for i, r in enumerate(dup_de) if r["dense_rank"] is not None]
    dup_de[present_de[1]]["dense_rank"] = dup_de[present_de[0]]["dense_rank"]
    _assert_same_error(dup_de, ValueError)

    # Out-of-domain ranks (0, 101, fractional, negative)
    for bad_rank in (0, -1, 101, 1.5):
        out_dom = _make_synthetic_pool("q_inv3")
        out_dom[0]["dense_rank"] = bad_rank
        _assert_same_error(out_dom, ValueError)

    # Wrong rrf_score value (inconsistent with BM25/Dense RRF k=60 formula)
    wrong_rrf_val = _make_synthetic_pool("q_inv_rrf_val")
    wrong_rrf_val[0]["rrf_score"] += 1e-3
    order = sorted(range(100), key=lambda j: (-wrong_rrf_val[j]["rrf_score"], wrong_rrf_val[j]["doc_id"]))
    for rank, pos in enumerate(order, start=1):
        wrong_rrf_val[pos]["rrf_rank"] = rank
    _assert_same_error(wrong_rrf_val, ValueError)

    # Rank-score order mismatch: RRF rank contradicts RRF score ordering
    bad_rrf_order = _make_synthetic_pool("q_inv_rrf_ord")
    bad_rrf_order[0]["rrf_rank"], bad_rrf_order[1]["rrf_rank"] = (
        bad_rrf_order[1]["rrf_rank"],
        bad_rrf_order[0]["rrf_rank"],
    )
    _assert_same_error(bad_rrf_order, ValueError)

    # Rank-score order mismatch: BM25 score higher at worse BM25 rank & score tie with doc_id descending
    bad_bm_order = _make_synthetic_pool("q_inv_bm_ord")
    bm_rows = sorted(
        [r for r in bad_bm_order if r["bm25_rank"] is not None],
        key=lambda r: r["bm25_rank"],
    )
    bm_rows[1]["bm25_score"] = bm_rows[0]["bm25_score"] + 5.0
    _assert_same_error(bad_bm_order, ValueError)

    bad_de_tie = _make_synthetic_pool("q_inv_de_tie")
    de_rows = sorted(
        [r for r in bad_de_tie if r["dense_rank"] is not None],
        key=lambda r: r["dense_rank"],
    )
    de_rows[0]["doc_id"] = "zzz_doc"
    de_rows[1]["doc_id"] = "aaa_doc"
    de_rows[1]["dense_score"] = de_rows[0]["dense_score"]
    _assert_same_error(bad_de_tie, ValueError)

    # Invalid rrf_score (missing, NaN, Inf), inf on source score, and unpaired NaN
    for bad_score in (None, float("nan"), float("inf")):
        bad_rrf = _make_synthetic_pool("q_inv4")
        bad_rrf[0]["rrf_score"] = bad_score
        _assert_same_error(bad_rrf, ValueError)

    inf_bm = _make_synthetic_pool("q_inv_inf")
    inf_bm[0]["bm25_score"] = float("inf")
    _assert_same_error(inf_bm, ValueError)

    unpaired_nan = _make_synthetic_pool("q_inv_nan")
    unpaired_nan[0]["dense_score"] = float("nan")
    _assert_same_error(unpaired_nan, ValueError)

    neither_ret = _make_synthetic_pool("q_inv_none")
    neither_ret[0].update(bm25_rank=None, bm25_score=None, dense_rank=None, dense_score=None)
    _assert_same_error(neither_ret, ValueError)

    # Missing required key
    for missing_key in ("rrf_score", "bm25_score", "dense_rank", "doc_id"):
        miss_rows = _make_synthetic_pool("q_inv5")
        miss_rows[0].pop(missing_key)
        _assert_same_error(miss_rows, KeyError)


def test_ridge_one_se_alpha_tolerance_and_effectiveness(monkeypatch: pytest.MonkeyPatch):
    import src.pooladapt.selector as selector_mod

    pools = {f"tq_{i:02d}": _make_synthetic_pool(f"tq_{i:02d}", seed_offset=i) for i in range(10)}
    qrels = {qid: {pool[0]["doc_id"]: 1, pool[4]["doc_id"]: 1} for qid, pool in pools.items()}
    ce_scores = {
        qid: {c["doc_id"]: 10.0 - 0.1 * c["rrf_rank"] for c in pool}
        for qid, pool in pools.items()
    }
    utility_dataset = generate_utility_dataset(pools, qrels, ce_scores, budgets=(20,), num_contexts=4, seed=42)
    utility_records = utility_dataset["records"]
    gate = {"passed": True}

    def _run_with_fold_scores(fold_scores_by_alpha: dict[float, list[float]], alpha_tolerance: float) -> dict:
        alpha_order = sorted(fold_scores_by_alpha.keys())
        queries_per_fold = 2
        call_idx = {"n": 0}

        def _controlled_ndcg(*_args, **_kwargs) -> float:
            idx = call_idx["n"]
            call_idx["n"] += 1
            alpha_pos = idx // (5 * queries_per_fold)
            fold_pos = (idx % (5 * queries_per_fold)) // queries_per_fold
            return float(fold_scores_by_alpha[alpha_order[alpha_pos]][fold_pos])

        monkeypatch.setattr(selector_mod, "ndcg_at_k", _controlled_ndcg)
        return train_ridge_selector_cv(
            pools,
            utility_records,
            qrels,
            ce_scores,
            gate,
            alpha_grid=alpha_order,
            alpha_tolerance=alpha_tolerance,
            n_splits=5,
        )

    # Exact power-of-two fixture: best_alpha=1.0 -> mean=0.5, se=0.125, threshold=0.375
    best_folds = [0.375, 0.375, 0.375, 0.375, 1.0]

    # 1. Exact tie: alpha=10.0 equals threshold=0.375 exactly
    out_tie = _run_with_fold_scores(
        {
            0.1: [0.25] * 5,
            1.0: best_folds,
            10.0: [0.375] * 5,
            100.0: [0.25] * 5,
        },
        alpha_tolerance=1e-12,
    )
    assert out_tie["best_alpha"] == 1.0
    assert out_tie["one_se_threshold"] == 0.375
    assert out_tie["alpha_tolerance"] == 1e-12
    assert out_tie["selected_alpha"] == 10.0

    # 2. Difference < 1e-12 (5e-13 below threshold): 1e-12 selects 100.0; 0.0 drops back to 10.0
    near_tie_table = {
        0.1: [0.25] * 5,
        1.0: best_folds,
        10.0: [0.375] * 5,
        100.0: [0.375 - 5e-13] * 5,
    }
    out_with_tol = _run_with_fold_scores(near_tie_table, alpha_tolerance=1e-12)
    out_without_tol = _run_with_fold_scores(near_tie_table, alpha_tolerance=0.0)
    assert out_with_tol["selected_alpha"] == 100.0
    assert out_without_tol["selected_alpha"] == 10.0
    assert out_with_tol["selected_alpha"] != out_without_tol["selected_alpha"]

    # 3. Difference > 1e-12 (5e-12 below threshold): rejected even with 1e-12 tolerance
    out_outside = _run_with_fold_scores(
        {
            0.1: [0.25] * 5,
            1.0: best_folds,
            10.0: [0.375] * 5,
            100.0: [0.375 - 5e-12] * 5,
        },
        alpha_tolerance=1e-12,
    )
    assert out_outside["selected_alpha"] == 10.0

    # 4. Largest eligible alpha chosen when multiple larger alphas meet threshold
    out_largest = _run_with_fold_scores(
        {
            0.1: [0.25] * 5,
            1.0: best_folds,
            10.0: [0.40] * 5,
            100.0: [0.375] * 5,
            1000.0: [0.30] * 5,
        },
        alpha_tolerance=1e-12,
    )
    assert out_largest["selected_alpha"] == 100.0


def test_b2_interface_parameterized_ce_csv(tmp_path: Path):
    ce_csv = tmp_path / "custom_subdir" / "scifact_dev_ce_scores.csv"
    ce_csv.parent.mkdir(parents=True, exist_ok=True)
    with ce_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "doc_id", "ce_score"])
        w.writerow(["train_001", "doc_10", "3.25"])
        w.writerow(["train_002", "doc_20", "-1.50"])
        w.writerow(["val_001", "doc_30", "0.75"])

    train_ids = {"train_001", "train_002"}
    test_ids = {"test_901", "test_902"}

    # Parameterized path read restricted to allowed TRAIN IDs
    loaded_train = load_ce_scores_csv(ce_csv, allowed_query_ids=train_ids, forbidden_test_query_ids=test_ids)
    assert set(loaded_train.keys()) == train_ids
    assert loaded_train["train_001"]["doc_10"] == pytest.approx(3.25)
    assert loaded_train["train_002"]["doc_20"] == pytest.approx(-1.50)

    # Missing parameterized CSV fails cleanly
    with pytest.raises(FileNotFoundError, match="CE score CSV not found"):
        load_ce_scores_csv(tmp_path / "nonexistent_ce.csv")

    # Parameterized CSV containing a TEST ID must be rejected
    bad_ce_csv = tmp_path / "with_test_id.csv"
    with bad_ce_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "doc_id", "ce_score"])
        w.writerow(["train_001", "doc_10", "3.25"])
        w.writerow(["test_901", "doc_99", "8.00"])
    with pytest.raises(ValueError, match="prohibited TEST query_id"):
        load_ce_scores_csv(bad_ce_csv, allowed_query_ids=train_ids, forbidden_test_query_ids=test_ids)


def test_b2_interface_split_ids_and_train_only_scope(tmp_path: Path):
    train_ids = {"tr_1", "tr_2", "tr_3"}
    val_ids = {"va_1", "va_2"}
    test_ids = {"te_1", "te_2"}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Valid TRAIN-only scope passes
    assert_train_only_scope(
        ["tr_1", "tr_2"],
        train_query_ids=train_ids,
        forbidden_test_query_ids=test_ids,
        source_path=tmp_path / "train_split.tsv",
    )

    # Validation query leaking into TRAIN scope is rejected
    with pytest.raises(ValueError, match="outside allowed TRAIN split"):
        assert_train_only_scope(["tr_1", "va_1"], train_query_ids=train_ids, forbidden_test_query_ids=test_ids)

    # TEST query leaking into TRAIN scope is rejected
    with pytest.raises(ValueError, match="TEST query IDs are prohibited"):
        assert_train_only_scope(["tr_1", "te_1"], train_query_ids=train_ids, forbidden_test_query_ids=test_ids)

    # Known TEST artifact path patterns are rejected without opening files
    for forbidden_path in (
        Path("data/scifact/qrels/test.tsv"),
        Path("results/phase2/evaluation/final_gpu/summary.csv"),
        Path("cache/scifact_test_ce_scores.csv"),
    ):
        with pytest.raises(ValueError, match="TEST artifact path"):
            assert_train_only_scope([], source_path=forbidden_path)


def test_b2_interface_schema_enforcement_and_selector_inputs():
    class _LinearStubEstimator:
        def __init__(self, finite: bool = True) -> None:
            self.finite = finite
            self.seen_shape: tuple[int, int] | None = None

        def predict(self, x: np.ndarray) -> np.ndarray:
            arr = np.asarray(x, dtype=np.float64)
            self.seen_shape = arr.shape
            if not self.finite:
                out = np.zeros(arr.shape[0], dtype=np.float64)
                out[0] = np.nan
                return out
            return np.arange(arr.shape[0], dtype=np.float64)

    expected_sha = "151df13785dcdcc8ab3a9aa30ee75aa99c335e22ef95860b843c115ed940142f"
    verify_feature_schema_2b(CANDIDATE_FEATURE_NAMES_2B, expected_sha256=expected_sha)
    assert len(CANDIDATE_FEATURE_NAMES_2B) == 11

    pool = _make_synthetic_pool("iface_q0")
    stub = _LinearStubEstimator(finite=True)
    selected, preds = predict_and_select_2b(
        stub,
        pool,
        budget=20,
        feature_names=CANDIDATE_FEATURE_NAMES_2B,
        expected_schema_sha256=expected_sha,
        prepare_for_ce=True,
    )
    assert stub.seen_shape == (100, 11)
    assert preds.shape == (100,)
    assert len(selected) == 20
    assert [(c["rrf_rank"], c["doc_id"]) for c in selected] == sorted(
        (c["rrf_rank"], c["doc_id"]) for c in selected
    )

    # Schema enforcement: wrong order, missing feature, mismatched hash
    with pytest.raises(ValueError, match="whitelist"):
        predict_and_select_2b(stub, pool, budget=20, feature_names=CANDIDATE_FEATURE_NAMES_2B[:-1])
    with pytest.raises(ValueError, match="whitelist"):
        predict_and_select_2b(stub, pool, budget=20, feature_names=list(reversed(CANDIDATE_FEATURE_NAMES_2B)))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        predict_and_select_2b(stub, pool, budget=20, expected_schema_sha256="f" * 64)

    # Selector input boundary conditions: invalid pool size, invalid budget, non-finite predictions
    with pytest.raises(ValueError, match="expected 100 candidates"):
        predict_and_select_2b(stub, pool[:99], budget=20)
    with pytest.raises(ValueError, match="invalid budget"):
        predict_and_select_2b(stub, pool, budget=0)
    with pytest.raises(ValueError, match="invalid budget"):
        predict_and_select_2b(stub, pool, budget=101)
    with pytest.raises(ValueError, match="predicted_scores must be finite"):
        predict_and_select_2b(_LinearStubEstimator(finite=False), pool, budget=20)


class _PicklableScorerStub:
    """Deterministic picklable stub estimator (never trained/fitted) for FrozenArtifact tests."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def predict(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        assert arr.ndim == 2 and arr.shape == (100, 11)
        assert np.isfinite(arr).all()
        # Combine only the 11 canonical features (col 1 = rrf_score, col 4 = bm25_score_z, col 6 = dense_score_z)
        return self.scale * (10.0 * arr[:, 1] + 0.1 * arr[:, 4] + 0.2 * arr[:, 6] - 0.001 * arr[:, 0])


def _write_synthetic_frozen_scorer(
    tmp_path: Path,
    *,
    feature_names: list[str] | tuple[str, ...] = CANDIDATE_FEATURE_NAMES_2B,
    schema_hash: str | None = CANDIDATE_SCHEMA_ORDER_SHA256_2B,
) -> Path:
    import hashlib
    import json
    import pickle

    tmp_path.mkdir(parents=True, exist_ok=True)
    bundle_path = tmp_path / "synthetic_scorer.pkl"
    with bundle_path.open("wb") as handle:
        pickle.dump(_PicklableScorerStub(), handle)
    weights_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()

    train_manifest_path = tmp_path / "synthetic_train_manifest.json"
    train_manifest_path.write_text(
        json.dumps({"source_dataset": "scifact", "fiqa_used": False}) + "\n",
        encoding="utf-8",
    )
    train_sha = hashlib.sha256(train_manifest_path.read_bytes()).hexdigest()

    metadata = {
        "kind": "candidate_scorer",
        "source_dataset": "scifact",
        "feature_names": list(feature_names),
        "frozen": True,
        "deployment_artifact": True,
        "preprocessing_frozen": True,
        "weights_sha256": weights_sha,
        "training_manifest": train_manifest_path.name,
        "training_manifest_sha256": train_sha,
    }
    if schema_hash is not None:
        metadata["schema_order_sha256"] = schema_hash
    bundle_path.with_suffix(".json").write_text(json.dumps(metadata) + "\n", encoding="utf-8")
    return bundle_path


def test_fiqa_moved_paths_and_config_contract():
    from improvement.improvement_2.scripts import prepare_fiqa, run_cross_domain as rcd

    repo_root = Path(__file__).resolve().parents[1]
    expected_files = (
        repo_root / "improvement/improvement_2/scripts/run_cross_domain.py",
        repo_root / "improvement/improvement_2/scripts/prepare_fiqa.py",
        repo_root / "improvement/improvement_2/configs/fiqa_preparation.yaml",
    )
    for path in expected_files:
        assert path.is_file(), f"Missing authorized FiQA integration file: {path}"

    assert rcd.ROOT == repo_root
    assert rcd.DEFAULT_CONFIG == repo_root / "improvement/improvement_2/configs/fiqa_preparation.yaml"
    assert prepare_fiqa.ROOT == repo_root
    assert prepare_fiqa.DEFAULT_CONFIG == rcd.DEFAULT_CONFIG

    cfg = rcd.read_config(rcd.DEFAULT_CONFIG)
    assert cfg["candidate_feature_order"] == list(CANDIDATE_FEATURE_NAMES_2B)
    assert cfg["schema_order_sha256"] == CANDIDATE_SCHEMA_ORDER_SHA256_2B
    assert cfg["evaluation_enabled"] is False


def test_fiqa_frozen_artifact_schema_gates_and_canonical_builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from improvement.improvement_2.scripts import run_cross_domain as rcd

    # 1. Rejects wrong feature order, missing schema hash, and wrong schema hash
    reordered = list(reversed(CANDIDATE_FEATURE_NAMES_2B))
    bad_order_bundle = _write_synthetic_frozen_scorer(tmp_path / "bad_order", feature_names=reordered)
    with pytest.raises(ValueError, match="whitelist"):
        rcd.FrozenArtifact(
            bad_order_bundle,
            "candidate_scorer",
            reordered,
            trusted=True,
        )

    missing_hash_bundle = _write_synthetic_frozen_scorer(tmp_path / "missing_hash", schema_hash=None)
    with pytest.raises(ValueError, match="schema_order_sha256"):
        rcd.FrozenArtifact(
            missing_hash_bundle,
            "candidate_scorer",
            list(CANDIDATE_FEATURE_NAMES_2B),
            trusted=True,
        )

    bad_hash_bundle = _write_synthetic_frozen_scorer(tmp_path / "bad_hash", schema_hash="0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        rcd.FrozenArtifact(
            bad_hash_bundle,
            "candidate_scorer",
            list(CANDIDATE_FEATURE_NAMES_2B),
            trusted=True,
        )

    valid_bundle = _write_synthetic_frozen_scorer(tmp_path / "valid")
    with pytest.raises(ValueError, match="contract mismatch|whitelist"):
        rcd.FrozenArtifact(valid_bundle, "candidate_scorer", reordered, trusted=True)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        rcd.FrozenArtifact(
            valid_bundle,
            "candidate_scorer",
            list(CANDIDATE_FEATURE_NAMES_2B),
            trusted=True,
            schema_order_sha256="a" * 64,
        )

    # 2. Valid FrozenArtifact calls canonical build_features_2b and aligns doc_ids & (100, 11) matrix
    scorer = rcd.FrozenArtifact(
        valid_bundle,
        "candidate_scorer",
        list(CANDIDATE_FEATURE_NAMES_2B),
        trusted=True,
        schema_order_sha256=CANDIDATE_SCHEMA_ORDER_SHA256_2B,
    )

    pool = _make_synthetic_pool("fiqa_synth_q1", seed_offset=3)
    # Mix missing bm25/dense representations to verify canonical builder missingness parity
    rng = np.random.default_rng(7)
    shuffled_pool = [dict(pool[i]) for i in rng.permutation(len(pool))]
    expected_doc_ids, expected_matrix = build_features_2b(shuffled_pool)

    spy_calls: list[tuple[int, tuple[int, int]]] = []
    orig_builder = rcd.build_features_2b

    def _spy_builder(rows):
        ids, mat = orig_builder(rows)
        spy_calls.append((len(ids), mat.shape))
        return ids, mat

    monkeypatch.setattr(rcd, "build_features_2b", _spy_builder)

    seen_matrices: list[np.ndarray] = []
    orig_predict = scorer.pipeline.predict

    def _spy_predict(mat):
        arr = np.asarray(mat, dtype=np.float64)
        seen_matrices.append(arr)
        return orig_predict(arr)

    monkeypatch.setattr(scorer.pipeline, "predict", _spy_predict)

    scores = scorer.score("fiqa_synth_q1", shuffled_pool)
    assert len(spy_calls) == 1
    assert spy_calls[0] == (100, (100, 11))
    assert len(seen_matrices) == 1
    assert seen_matrices[0].shape == (100, 11)
    assert np.array_equal(seen_matrices[0], expected_matrix)
    assert scores.query_id == "fiqa_synth_q1"
    assert scores.document_ids == expected_doc_ids
    assert len(scores.scores) == 100 and np.isfinite(scores.scores).all()

    # Missingness flags and z-scores in matrix match canonical builder exactly
    col_is_missing_bm25 = CANDIDATE_FEATURE_NAMES_2B.index("is_missing_bm25")
    col_is_missing_dense = CANDIDATE_FEATURE_NAMES_2B.index("is_missing_dense")
    col_bm25_z = CANDIDATE_FEATURE_NAMES_2B.index("bm25_score_z")
    col_dense_z = CANDIDATE_FEATURE_NAMES_2B.index("dense_score_z")
    for idx, row in enumerate(shuffled_pool):
        if row["bm25_rank"] is None:
            assert seen_matrices[0][idx, col_is_missing_bm25] == 1.0
            assert seen_matrices[0][idx, col_bm25_z] == 0.0
        if row["dense_rank"] is None:
            assert seen_matrices[0][idx, col_is_missing_dense] == 1.0
            assert seen_matrices[0][idx, col_dense_z] == 0.0

    # 3. Verify select_exact + candidate_features end-to-end with FrozenArtifact (no real data)
    pool_for_select = [
        {**row, "id": row["doc_id"], "rank": row["rrf_rank"]}
        for row in _make_synthetic_pool("fiqa_synth_q2", seed_offset=11)
    ]
    selected = rcd.select_exact("fiqa_synth_q2", pool_for_select, 20, scorer, learned=True)
    assert len(selected) == 20
    assert len({row["id"] for row in selected}) == 20

    # 4. FrozenArtifact.score() also fails immediately if schema order/hash metadata is altered post-init
    scorer.feature_names = list(reversed(CANDIDATE_FEATURE_NAMES_2B))
    with pytest.raises(ValueError, match="whitelist"):
        scorer.score("fiqa_synth_q1", shuffled_pool)
    scorer.feature_names = list(CANDIDATE_FEATURE_NAMES_2B)
    scorer.metadata["schema_order_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        scorer.score("fiqa_synth_q1", shuffled_pool)
    scorer.metadata["schema_order_sha256"] = None
    with pytest.raises(ValueError, match="schema_order_sha256"):
        scorer.score("fiqa_synth_q1", shuffled_pool)


def test_b1_contract_duplicate_ids_and_split_half_aggregation():
    # 1. Duplicate doc_id fails fast in prediction ranking, selection, and CE reranking
    dup_cands = [
        {"doc_id": "dup_1", "rrf_rank": 1},
        {"doc_id": "dup_1", "rrf_rank": 2},
    ]
    with pytest.raises(ValueError, match="duplicate"):
        rank_candidates_by_prediction(dup_cands, [1.0, 0.5])
    with pytest.raises(ValueError, match="duplicate"):
        select_candidates_for_reranking(dup_cands, [1.0, 0.5], budget=1)
    with pytest.raises(ValueError, match="duplicate"):
        rerank_subset_from_ce_scores(dup_cands, {"dup_1": 1.0}, cutoff=1)

    # 2. All protocol-forbidden inputs are ignored by canonical feature builder
    base_pool = _make_synthetic_pool("q_forbid")
    _, base_mat = build_features_2b(base_pool)
    for row in base_pool:
        row.update(
            ce_score=1.23,
            ce_rank=1,
            qrels=1,
            m_star=10,
            oracle_outcomes=1,
            teacher_top10=1,
            cs2_5_pilot_annotations="SUPPORT",
            post_rerank_metrics=0.9,
            budget=20,
            normalized_budget=0.2,
        )
    _, tainted_mat = build_features_2b(base_pool)
    assert np.array_equal(base_mat, tainted_mat)

    # 3. Four-budget split-half unweighted mean aggregation + Gate 2 + zero-half filtering
    pool = _make_synthetic_pool("q_4b")
    qrels = {"q_4b": {pool[0]["doc_id"]: 1, pool[8]["doc_id"]: 1}}
    ce_scores = {c["doc_id"]: 10.0 - 0.1 * c["rrf_rank"] for c in pool}
    out_4b = generate_utility_dataset(
        {"q_4b": pool},
        qrels,
        {"q_4b": ce_scores},
        budgets=(10, 20, 30, 50),
        num_contexts=32,
        seed=42,
    )
    cand0 = pool[0]
    draws_a = []
    draws_b = []
    for b in (10, 20, 30, 50):
        res_b = compute_candidate_utility_draws("q_4b", cand0, pool, qrels["q_4b"], ce_scores, b, num_contexts=32, seed=42)
        draws_a.append(res_b["half_a_mean"])
        draws_b.append(res_b["half_b_mean"])
    rec0 = next(r for r in out_4b["records"] if r["doc_id"] == cand0["doc_id"])
    assert rec0["half_a_scalar"] == pytest.approx(sum(draws_a) / 4.0)
    assert rec0["half_b_scalar"] == pytest.approx(sum(draws_b) / 4.0)

    # Gate 2 fail (<50% eligible queries have nonzero scalar target) & zero-half pair exclusion in Pearson
    qids = ["g2_q0", "g2_q1", "g2_q2", "g2_q3"]
    # Make g2_q0 active with known nonzero pairs (-1 vs +1 negative slope on filtered points) and remaining 3 all zero
    recs_g2_fail = []
    for qi, qid in enumerate(qids):
        for idx in range(100):
            if qi == 0 and idx == 0:
                ha, hb = 1.0, 2.0
            elif qi == 0 and idx == 1:
                ha, hb = 2.0, 1.0
            elif qi == 0 and idx < 20:
                # Constant offset (>epsilon on both) would ruin negative slope unless carefully tracked;
                # keep idx 2..19 at 0.0 so Pearson uses ONLY idx 0 and idx 1 -> exact -1.0!
                ha, hb = 0.0, 0.0
            else:
                ha, hb = 0.0, 0.0
            recs_g2_fail.append({
                "query_id": qid,
                "doc_id": f"{qid}_d{idx}",
                "scalar_target": 0.5 * (ha + hb),
                "scalar_se": 0.01,
                "half_a_scalar": ha,
                "half_b_scalar": hb,
            })
    res_g2 = evaluate_noise_gate(recs_g2_fail, qids)
    assert res_g2["gate2_pass"] is False
    assert res_g2["status"] == "NOISE_GATE_FAIL"
    assert res_g2["per_query_pearson"]["g2_q0"] == pytest.approx(-1.0)


def test_b1_retrieval_parity_and_test_manifest_helpers(tmp_path: Path):
    import hashlib
    import json
    from improvement.improvement_2b.b1_reconstruction import (
        build_test_query_id_manifest,
        compute_retrieval_parity,
    )

    # 1. Synthetic retrieval parity: exact match vs PARITY_FAIL (>1e-5 dense delta)
    ref_csv = tmp_path / "ref_candidate_features.csv"
    pool = _make_synthetic_pool("q10")
    with ref_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["query_id", "doc_id", "bm25_rank", "bm25_score", "dense_rank", "dense_score", "rrf_rank", "rrf_score"],
        )
        w.writeheader()
        for r in pool:
            w.writerow({
                "query_id": r["query_id"],
                "doc_id": r["doc_id"],
                "bm25_rank": "" if r["bm25_rank"] is None else r["bm25_rank"],
                "bm25_score": "" if r["bm25_score"] is None else r["bm25_score"],
                "dense_rank": "" if r["dense_rank"] is None else r["dense_rank"],
                "dense_score": "" if r["dense_score"] is None else r["dense_score"],
                "rrf_rank": r["rrf_rank"],
                "rrf_score": r["rrf_score"],
            })

    ok_parity = compute_retrieval_parity(pool, ref_csv, {"q10"}, dense_delta_tol=1e-5)
    assert ok_parity["status"] == "BEHAVIORALLY_EQUIVALENT"
    assert ok_parity["exact_candidate_doc_set_queries"] == 1
    assert ok_parity["exact_rrf_rank_queries"] == 1
    assert ok_parity["dense_pairs_over_tol"] == 0

    perturbed = [dict(r) for r in pool]
    for r in perturbed:
        if r["dense_score"] is not None:
            r["dense_score"] = float(r["dense_score"]) + 2e-5
            break
    bad_parity = compute_retrieval_parity(perturbed, ref_csv, {"q10"}, dense_delta_tol=1e-5)
    assert bad_parity["status"] == "PARITY_FAIL"
    assert bad_parity["dense_pairs_over_tol"] == 1

    # 2. Synthetic TEST query-ID manifest count validation (rejects wrong counts without opening qrels)
    q_jsonl = tmp_path / "queries.jsonl"
    q_jsonl.write_text("\n".join(json.dumps({"_id": str(i), "text": f"t{i}"}) for i in range(1109)) + "\n", encoding="utf-8")
    tr_txt = tmp_path / "train.txt"
    va_txt = tmp_path / "val.txt"
    tr_txt.write_text("\n".join(str(i) for i in range(647)) + "\n", encoding="utf-8")
    va_txt.write_text("\n".join(str(i) for i in range(647, 809)) + "\n", encoding="utf-8")
    dev_csv = tmp_path / "dev.csv"
    with dev_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id"])
        for i in range(809):
            w.writerow([str(i)])

    tman = build_test_query_id_manifest(q_jsonl, dev_csv, tr_txt, va_txt, "synthetic-cmd")
    assert tman["total_queries_jsonl"] == 1109
    assert tman["dev_query_count"] == 809
    assert tman["test_query_count"] == 300
    assert tman["dev_test_overlap"] == 0
    assert tman["test_qrels_opened"] is False
    assert tman["test_ce_cache_opened"] is False
    assert tman["test_query_ids_sha256"] == hashlib.sha256(
        "\n".join(str(i) for i in range(809, 1109)).encode("utf-8")
    ).hexdigest()


def test_b1_reconstructed_artifacts_integrity_and_ce_snapshot():
    import hashlib
    import json

    recon_dir = Path("results/improvement_2b/b1_reconstruction")
    if not recon_dir.is_dir():
        pytest.skip("b1_reconstruction outputs not present in workspace")

    sha_man = json.loads((recon_dir / "artifact_sha256_manifest.json").read_text(encoding="utf-8"))
    for rel_path, meta in sha_man["artifacts"].items():
        fpath = Path(rel_path)
        assert fpath.is_file()
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == meta["raw_sha256"]

    ret_man = json.loads((recon_dir / "retrieval_runtime_manifest.json").read_text(encoding="utf-8"))
    assert ret_man["scope"] == "TRAIN_PLUS_VALIDATION_ONLY"
    assert ret_man["test_queries_included"] is False
    assert ret_man["qrels_opened"] is False
    assert ret_man["query_counts"] == {"train": 647, "validation": 162, "total": 809, "rows": 80900, "pool_size": 100}
    assert ret_man["dense"]["revision"] == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    assert ret_man["bm25"]["version"] == "0.2.2"
    assert ret_man["rrf"]["k"] == 60

    parity = json.loads((recon_dir / "retrieval_parity_report.json").read_text(encoding="utf-8"))
    assert parity["status"] == "BEHAVIORALLY_EQUIVALENT"
    assert parity["exact_candidate_doc_set_queries"] == 809
    assert parity["exact_rrf_rank_queries"] == 809
    assert parity["dense_pairs_over_tol"] == 0

    tman = json.loads((recon_dir / "test_query_id_manifest.json").read_text(encoding="utf-8"))
    assert tman["test_query_count"] == 300
    assert tman["dev_test_overlap"] == 0
    assert tman["test_qrels_opened"] is False
    assert tman["test_ce_cache_opened"] is False
    assert hashlib.sha256("\n".join(tman["test_query_ids"]).encode("utf-8")).hexdigest() == tman["test_query_ids_sha256"]

    # Pinned CE snapshot integrity check (without running CE inference)
    ce_weights = Path(
        "results/improvement_2b/b1_preflight/models/cross_encoder/233902d25c440f23af6f7d6e94d2946bac0bee0a/model.safetensors"
    )
    if ce_weights.is_file():
        assert hashlib.sha256(ce_weights.read_bytes()).hexdigest() == (
            "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"
        )
