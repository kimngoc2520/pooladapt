"""PoolAdapt selectors (2A query-level adaptive-K & 2B candidate-level selective reranking)."""
from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.retrieval_metrics import ndcg_at_k
from src.pooladapt.features import (
    CANDIDATE_FEATURE_NAMES_2B,
    CANDIDATE_SCHEMA_ORDER_SHA256_2B,
    build_features_2b,
    verify_feature_schema_2b,
)

BUDGET_GRID: tuple[int, ...] = (10, 20, 30, 50, 100)
FROZEN_FEATURES: tuple[str, ...] = (
    "top1_top2_rrf_margin", "top20_overlap", "rank_correlation_union", "score_entropy", "score_gini", "redundancy", "concentration", "sparse_dense_agreement", "sparse_dense_disagreement", "query_length", "num_numeric_tokens", "avg_idf", "max_idf",
)
FORBIDDEN_TOKENS = ("qrel", "relevance", "m_star", "oracle", "label", "reranker", "cross_encoder", "reranked", "post_", "final_score", "query_id", "doc_id")

UTILITY_BUDGETS_2B: tuple[int, ...] = (10, 20, 30, 50)
CONTEXT_DRAWS_2B = 32
DEFAULT_SEED_2B = 42
EPSILON_2B = 1e-12
ALPHA_GRID_2B: tuple[float, ...] = tuple(float(a) for a in np.logspace(-4, 4, 9))
ALPHA_TOLERANCE_2B = 1e-12


def budget_bias() -> np.ndarray:
    """Return g(k)=-(k-mean(G))/std(G), with population standard deviation."""
    budgets = np.asarray(BUDGET_GRID, dtype=float)
    return -(budgets - budgets.mean()) / budgets.std()


def calibrated_logits(logits: Sequence[float], temperature: float, budget_bias_lambda: float) -> np.ndarray:
    """Return z'_k(q)=z_k(q)/T+lambda*g(k)."""
    values = np.asarray(logits, dtype=float)
    if values.shape != (len(BUDGET_GRID),):
        raise ValueError("one logit is required for every supported budget")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not np.isfinite(budget_bias_lambda):
        raise ValueError("budget_bias_lambda must be finite")
    return values / temperature + budget_bias_lambda * budget_bias()


def validate_feature_names(feature_names: Sequence[str]) -> tuple[str, ...]:
    """Allow exactly the frozen, pre-reranking query/pool feature vector."""
    names = tuple(feature_names)
    forbidden = [name for name in names if any(token in name.lower() for token in FORBIDDEN_TOKENS)]
    if forbidden:
        raise ValueError(f"forbidden inference feature(s): {forbidden}")
    if names != FROZEN_FEATURES:
        raise ValueError("PoolAdapt requires exactly the frozen 13 Phase 2 features")
    return names


class PoolAdaptSelector:
    """Wrap one fitted probabilistic classifier over all five budget classes."""
    def __init__(self, model: Any, feature_names: Sequence[str] = FROZEN_FEATURES) -> None:
        self.model = model
        self.feature_names = validate_feature_names(feature_names)

    def logits(self, query_features: Mapping[str, float]) -> np.ndarray:
        values = np.asarray([[float(query_features[name]) for name in self.feature_names]], dtype=float)
        probabilities = self.model.predict_proba(values)[0]
        by_budget = {int(label): float(probability) for label, probability in zip(self.model.classes_, probabilities)}
        return np.log(np.asarray([max(by_budget.get(budget, 0.0), 1e-12) for budget in BUDGET_GRID]))

    def predict(self, query_features: Mapping[str, float], temperature: float = 1.0, budget_bias_lambda: float = 0.0) -> int:
        """Predict a budget; argmax provides the required smaller-K tie break."""
        return BUDGET_GRID[int(np.argmax(calibrated_logits(self.logits(query_features), temperature, budget_bias_lambda)))]


def select_rrf_prefix(candidates: Sequence[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    """Return the unmodified first K RRF candidates; no candidate-level selection."""
    if budget not in BUDGET_GRID:
        raise ValueError(f"budget must be one of {BUDGET_GRID}")
    if len(candidates) < budget:
        raise ValueError("candidate pool is shorter than the requested RRF prefix")
    return list(candidates[:budget])


# ---------------------------------------------------------------------------
# Improvement 2B: Candidate-level selective reranking, utility & Ridge CV
# ---------------------------------------------------------------------------

def _doc_id(candidate: Mapping[str, Any]) -> str:
    if "doc_id" in candidate:
        val = str(candidate["doc_id"])
    elif "id" in candidate:
        val = str(candidate["id"])
    else:
        raise KeyError("candidate must contain 'doc_id' or 'id'")
    if not val:
        raise ValueError("candidate document ID must be non-empty")
    return val


def _rrf_rank(candidate: Mapping[str, Any]) -> int:
    if "rrf_rank" in candidate:
        return int(candidate["rrf_rank"])
    if "rank" in candidate:
        return int(candidate["rank"])
    raise KeyError("candidate must contain 'rrf_rank' or 'rank'")


def assert_train_only_scope(
    query_ids: Sequence[str],
    *,
    train_query_ids: set[str] | Sequence[str] | None = None,
    forbidden_test_query_ids: set[str] | Sequence[str] | None = None,
    source_path: str | Path | None = None,
) -> None:
    """Enforce strict TEST isolation before accessing labels, pools, or CE scores."""
    if source_path is not None:
        parts = {part.lower() for part in Path(source_path).parts}
        name = Path(source_path).name.lower()
        if "final_gpu" in parts or (name == "test.tsv" and "qrels" in parts) or "test_ce" in name:
            raise ValueError(f"Refusing potential TEST artifact path: {source_path}")
    qset = {str(q) for q in query_ids}
    if forbidden_test_query_ids is not None:
        overlap = qset & {str(q) for q in forbidden_test_query_ids}
        if overlap:
            raise ValueError(f"TEST query IDs are prohibited during development/training: {sorted(overlap)[:5]}")
    if train_query_ids is not None:
        outside = qset - {str(q) for q in train_query_ids}
        if outside:
            raise ValueError(f"Query IDs outside allowed TRAIN split: {sorted(outside)[:5]}")


def load_ce_scores_csv(
    csv_path: str | Path,
    *,
    allowed_query_ids: set[str] | Sequence[str] | None = None,
    forbidden_test_query_ids: set[str] | Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Load precomputed pointwise CE scores from a parameterized CSV path."""
    path = Path(csv_path)
    assert_no_test_path = path
    assert_train_only_scope([], source_path=assert_no_test_path)
    if not path.is_file():
        raise FileNotFoundError(f"CE score CSV not found: {path}")

    allowed_set = {str(q) for q in allowed_query_ids} if allowed_query_ids is not None else None
    forbidden_set = {str(q) for q in forbidden_test_query_ids} if forbidden_test_query_ids is not None else set()
    by_query: dict[str, dict[str, float]] = {}

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"query_id", "doc_id", "ce_score"}
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError(f"CE score CSV must contain columns {sorted(required)}, got {reader.fieldnames}")
        for row in reader:
            qid = str(row["query_id"]).strip()
            did = str(row["doc_id"]).strip()
            if qid in forbidden_set:
                raise ValueError(f"CE score CSV contains prohibited TEST query_id: {qid}")
            if allowed_set is not None and qid not in allowed_set:
                continue
            score = float(row["ce_score"])
            if not math.isfinite(score):
                raise ValueError(f"Non-finite ce_score for ({qid}, {did})")
            qmap = by_query.setdefault(qid, {})
            if did in qmap:
                raise ValueError(f"Duplicate (query_id, doc_id) in CE score CSV: ({qid}, {did})")
            qmap[did] = score
    return by_query


def sort_candidates_by_rrf(pool: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return candidates sorted strictly by (rrf_rank ASC, doc_id ASC) with uniqueness checks."""
    ordered = [dict(c) for c in pool]
    ids = [_doc_id(c) for c in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate candidate doc_id in pool")
    ordered.sort(key=lambda c: (_rrf_rank(c), _doc_id(c)))
    return ordered


def rank_candidates_by_prediction(
    candidates: Sequence[Mapping[str, Any]],
    predicted_scores: Sequence[float],
) -> list[dict[str, Any]]:
    """Sort candidates by (predicted_score DESC, rrf_rank ASC, doc_id ASC)."""
    if len(candidates) != len(predicted_scores):
        raise ValueError("candidates and predicted_scores lengths must match")
    ids = [_doc_id(c) for c in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate candidate doc_id")
    scores = np.asarray(predicted_scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("predicted_scores must be finite")
    indexed = sorted(
        zip(candidates, scores.tolist()),
        key=lambda item: (-float(item[1]), _rrf_rank(item[0]), _doc_id(item[0])),
    )
    return [dict(c, predicted_score=float(s)) for c, s in indexed]


def select_candidates_for_reranking(
    candidates: Sequence[Mapping[str, Any]],
    predicted_scores: Sequence[float],
    budget: int,
    *,
    prepare_for_ce: bool = True,
) -> list[dict[str, Any]]:
    """Select Top-K candidates by selector prediction, ordered for deterministic CE ties.

    When ``prepare_for_ce=True``, the selected ``budget`` candidates are sorted by
    ``(rrf_rank ASC, doc_id ASC)`` before entering ``CrossEncoderReranker.rerank()``,
    so its stable descending score sort resolves CE ties as ``(ce_score DESC, rrf_rank ASC, doc_id ASC)``
    without modifying ``CrossEncoderReranker``.
    """
    if budget < 1 or budget > len(candidates):
        raise ValueError(f"invalid budget {budget} for pool size {len(candidates)}")
    selected = rank_candidates_by_prediction(candidates, predicted_scores)[:budget]
    if prepare_for_ce:
        selected.sort(key=lambda c: (_rrf_rank(c), _doc_id(c)))
    return selected


def rerank_subset_from_ce_scores(
    candidates: Sequence[Mapping[str, Any]],
    ce_scores: Mapping[str, float],
    cutoff: int = 10,
) -> list[str]:
    """Rank selected candidates strictly by (ce_score DESC, rrf_rank ASC, doc_id ASC) and cut Top-K."""
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    ids = [_doc_id(c) for c in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate candidate doc_id in selected subset")
    ranked = sorted(
        candidates,
        key=lambda c: (-float(ce_scores[_doc_id(c)]), _rrf_rank(c), _doc_id(c)),
    )
    return [_doc_id(c) for c in ranked[:cutoff]]


def stream_seed_sequence(
    query_id: str,
    doc_id: str,
    budget: int,
    base_seed: int = DEFAULT_SEED_2B,
) -> np.random.SeedSequence:
    """Create a deterministic, platform-stable SeedSequence via SHA-256 (never Python hash())."""
    payload = f"{query_id}\0{doc_id}\0{int(budget)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    words = [int.from_bytes(digest[i : i + 4], "big") for i in range(0, 32, 4)]
    return np.random.SeedSequence([int(base_seed), *words])


def compute_candidate_utility_draws(
    query_id: str,
    target_candidate: Mapping[str, Any],
    pool: Sequence[Mapping[str, Any]],
    query_qrels: Mapping[str, int],
    query_ce_scores: Mapping[str, float],
    budget: int,
    *,
    num_contexts: int = CONTEXT_DRAWS_2B,
    seed: int = DEFAULT_SEED_2B,
    cutoff: int = 10,
) -> dict[str, Any]:
    """Sample R counterfactual contexts of size B-1 and replacement r without replacement."""
    if num_contexts < 2 or num_contexts % 2 != 0:
        raise ValueError("num_contexts must be an even integer >= 2 for split-half")
    if budget < 1 or budget >= len(pool):
        raise ValueError(f"budget must satisfy 1 <= B < len(pool) ({len(pool)}), got {budget}")

    target_id = _doc_id(target_candidate)
    ordered_pool = sort_candidates_by_rrf(pool)
    others = [c for c in ordered_pool if _doc_id(c) != target_id]
    if len(others) != len(ordered_pool) - 1:
        raise ValueError(f"target candidate {target_id} not found in pool")

    rng = np.random.default_rng(stream_seed_sequence(query_id, target_id, budget, base_seed=seed))
    draws: list[float] = []
    for _ in range(num_contexts):
        indices = rng.choice(len(others), size=budget, replace=False)
        context = [others[int(idx)] for idx in indices[:-1]]
        replacement = others[int(indices[-1])]
        with_target = [*context, target_candidate]
        with_repl = [*context, replacement]
        ranked_target = rerank_subset_from_ce_scores(with_target, query_ce_scores, cutoff=cutoff)
        ranked_repl = rerank_subset_from_ce_scores(with_repl, query_ce_scores, cutoff=cutoff)
        ndcg_target = ndcg_at_k(ranked_target, query_qrels, k=cutoff)
        ndcg_repl = ndcg_at_k(ranked_repl, query_qrels, k=cutoff)
        draws.append(float(ndcg_target - ndcg_repl))

    arr = np.asarray(draws, dtype=np.float64)
    half = num_contexts // 2
    return {
        "draws": draws,
        "mean": float(arr.mean()),
        "se": float(arr.std(ddof=1) / math.sqrt(num_contexts)),
        "half_a_mean": float(arr[:half].mean()),
        "half_b_mean": float(arr[half:].mean()),
    }


def generate_utility_dataset(
    pools_by_query: Mapping[str, Sequence[Mapping[str, Any]]],
    qrels_by_query: Mapping[str, Mapping[str, int]],
    ce_scores_by_query: Mapping[str, Mapping[str, float]],
    *,
    budgets: Sequence[int] = UTILITY_BUDGETS_2B,
    num_contexts: int = CONTEXT_DRAWS_2B,
    seed: int = DEFAULT_SEED_2B,
    train_query_ids: set[str] | Sequence[str] | None = None,
    forbidden_test_query_ids: set[str] | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generate observed_qrels_utility and split-half targets for eligible TRAIN queries."""
    query_ids = sorted(pools_by_query.keys())
    assert_train_only_scope(
        query_ids,
        train_query_ids=train_query_ids,
        forbidden_test_query_ids=forbidden_test_query_ids,
    )

    records: list[dict[str, Any]] = []
    eligible_queries: list[str] = []
    excluded_zero_positive: list[str] = []

    for qid in query_ids:
        pool = sort_candidates_by_rrf(pools_by_query[qid])
        if len(pool) != 100:
            raise ValueError(f"query {qid}: expected 100 candidates, got {len(pool)}")
        q_qrels = qrels_by_query.get(qid, {})
        q_ce = ce_scores_by_query[qid]
        in_pool_pos = sum(1 for c in pool if q_qrels.get(_doc_id(c), 0) > 0)
        if in_pool_pos == 0:
            excluded_zero_positive.append(qid)
            continue

        eligible_queries.append(qid)
        for cand in pool:
            did = _doc_id(cand)
            per_budget_mean: dict[int, float] = {}
            per_budget_se: dict[int, float] = {}
            half_a_means: list[float] = []
            half_b_means: list[float] = []
            for budget in budgets:
                res = compute_candidate_utility_draws(
                    qid,
                    cand,
                    pool,
                    q_qrels,
                    q_ce,
                    int(budget),
                    num_contexts=num_contexts,
                    seed=seed,
                )
                per_budget_mean[int(budget)] = res["mean"]
                per_budget_se[int(budget)] = res["se"]
                half_a_means.append(res["half_a_mean"])
                half_b_means.append(res["half_b_mean"])

            n_budgets = len(budgets)
            scalar_target = float(sum(per_budget_mean.values()) / n_budgets)
            scalar_se = math.sqrt(sum(se ** 2 for se in per_budget_se.values()) / (n_budgets ** 2))
            records.append({
                "query_id": qid,
                "doc_id": did,
                "rrf_rank": _rrf_rank(cand),
                "utility_name": "observed_qrels_utility",
                "scalar_target": scalar_target,
                "scalar_se": scalar_se,
                "half_a_scalar": float(sum(half_a_means) / n_budgets),
                "half_b_scalar": float(sum(half_b_means) / n_budgets),
                "per_budget_mean": per_budget_mean,
                "per_budget_se": per_budget_se,
            })

    return {
        "utility_name": "observed_qrels_utility",
        "records": records,
        "eligible_query_ids": eligible_queries,
        "excluded_zero_positive_query_ids": excluded_zero_positive,
        "excluded_zero_positive_count": len(excluded_zero_positive),
        "budgets": [int(b) for b in budgets],
        "num_contexts": int(num_contexts),
        "seed": int(seed),
    }


def evaluate_noise_gate(
    utility_records: Sequence[Mapping[str, Any]],
    eligible_query_ids: Sequence[str],
    *,
    primary_tau: float = 0.50,
    sensitivity_taus: Sequence[float] = (0.30, 0.50, 0.70),
    epsilon: float = EPSILON_2B,
) -> dict[str, Any]:
    """Run the 3 D07 noise-gate checks on eligible TRAIN queries."""
    eligible_set = set(eligible_query_ids)
    n_eligible = len(eligible_set)
    if n_eligible == 0:
        raise ValueError("eligible_query_ids must be non-empty")

    by_query: dict[str, list[Mapping[str, Any]]] = {qid: [] for qid in eligible_query_ids}
    for rec in utility_records:
        qid = str(rec["query_id"])
        if qid in by_query:
            by_query[qid].append(rec)

    expected_targets = n_eligible * 100
    all_records = [rec for qid in eligible_query_ids for rec in by_query[qid]]
    nonzero_candidates = sum(1 for rec in all_records if abs(float(rec["scalar_target"])) > epsilon)
    frac_nonzero_candidates = nonzero_candidates / len(all_records) if all_records else 0.0
    if len(all_records) != expected_targets:
        raise ValueError(f"expected {expected_targets} scalar candidate targets, got {len(all_records)}")

    queries_with_nonzero = sum(
        1 for qid in eligible_query_ids
        if any(abs(float(rec["scalar_target"])) > epsilon for rec in by_query[qid])
    )
    frac_queries_nonzero = queries_with_nonzero / n_eligible

    gate1_pass = frac_nonzero_candidates >= 0.05
    gate2_pass = frac_queries_nonzero >= 0.50

    per_query_r: dict[str, float | None] = {}
    valid_rs: list[float] = []
    for qid in eligible_query_ids:
        filtered = [
            rec for rec in by_query[qid]
            if abs(float(rec["half_a_scalar"])) > epsilon or abs(float(rec["half_b_scalar"])) > epsilon
        ]
        if len(filtered) < 2:
            per_query_r[qid] = None
            continue
        va = np.asarray([float(rec["half_a_scalar"]) for rec in filtered], dtype=np.float64)
        vb = np.asarray([float(rec["half_b_scalar"]) for rec in filtered], dtype=np.float64)
        if np.ptp(va) <= 1e-15 or np.ptp(vb) <= 1e-15 or np.std(va) <= 1e-15 or np.std(vb) <= 1e-15:
            per_query_r[qid] = None
            continue
        r = float(np.corrcoef(va, vb)[0, 1])
        if not math.isfinite(r):
            per_query_r[qid] = None
            continue
        per_query_r[qid] = r
        valid_rs.append(r)

    coverage = len(valid_rs) / n_eligible
    mean_pearson = float(np.mean(valid_rs)) if valid_rs else float("nan")
    gate3_coverage_pass = coverage >= 0.50
    gate3_pass = bool(gate3_coverage_pass and valid_rs and math.isfinite(mean_pearson) and mean_pearson >= primary_tau)
    sensitivity = {
        float(tau): bool(gate3_coverage_pass and valid_rs and math.isfinite(mean_pearson) and mean_pearson >= float(tau))
        for tau in sensitivity_taus
    }

    se_ratios = [
        float(rec["scalar_se"]) / abs(float(rec["scalar_target"]))
        for rec in all_records
        if abs(float(rec["scalar_target"])) > epsilon and "scalar_se" in rec
    ]
    passed = bool(gate1_pass and gate2_pass and gate3_pass)
    return {
        "status": "PASS" if passed else "NOISE_GATE_FAIL",
        "passed": passed,
        "gate1_fraction_nonzero_candidates": frac_nonzero_candidates,
        "gate1_pass": gate1_pass,
        "gate2_fraction_nonzero_queries": frac_queries_nonzero,
        "gate2_pass": gate2_pass,
        "gate3_valid_query_count": len(valid_rs),
        "gate3_eligible_query_count": n_eligible,
        "gate3_coverage": coverage,
        "gate3_coverage_pass": gate3_coverage_pass,
        "gate3_mean_raw_pearson": mean_pearson,
        "gate3_primary_tau": float(primary_tau),
        "gate3_pass": gate3_pass,
        "gate3_sensitivity": sensitivity,
        "per_query_pearson": per_query_r,
        "report_only_se_over_abs_mean": {
            "eligible_candidates": len(se_ratios),
            "excluded_near_zero_candidates": len(all_records) - len(se_ratios),
            "median": float(np.median(se_ratios)) if se_ratios else None,
            "mean": float(np.mean(se_ratios)) if se_ratios else None,
        },
    }


def train_ridge_selector_cv(
    pools_by_query: Mapping[str, Sequence[Mapping[str, Any]]],
    utility_records: Sequence[Mapping[str, Any]],
    qrels_by_query: Mapping[str, Mapping[str, int]],
    ce_scores_by_query: Mapping[str, Mapping[str, float]],
    noise_gate_result: Mapping[str, Any],
    *,
    alpha_grid: Sequence[float] = ALPHA_GRID_2B,
    alpha_tolerance: float = ALPHA_TOLERANCE_2B,
    n_splits: int = 5,
    primary_budget: int = 20,
    cutoff: int = 10,
    train_query_ids: set[str] | Sequence[str] | None = None,
    forbidden_test_query_ids: set[str] | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Select Ridge alpha via 5-fold GroupKFold one-SE rule on CV nDCG@10@K=20 and refit on TRAIN."""
    if not noise_gate_result.get("passed", False):
        raise RuntimeError("NOISE_GATE_FAIL: Ridge training blocked by noise gate")

    target_map: dict[tuple[str, str], float] = {
        (str(rec["query_id"]), str(rec["doc_id"])): float(rec["scalar_target"])
        for rec in utility_records
    }
    eligible_qids = sorted({str(rec["query_id"]) for rec in utility_records})
    assert_train_only_scope(
        eligible_qids,
        train_query_ids=train_query_ids,
        forbidden_test_query_ids=forbidden_test_query_ids,
    )
    if len(eligible_qids) < n_splits:
        raise ValueError(f"need at least {n_splits} eligible queries for GroupKFold, got {len(eligible_qids)}")

    # Pre-build deterministic 11-column pre-CE feature matrices per query
    query_blocks: list[dict[str, Any]] = []
    for qid in eligible_qids:
        pool = sort_candidates_by_rrf(pools_by_query[qid])
        doc_ids, x_q = build_features_2b(pool)
        y_q = np.asarray([target_map[(qid, did)] for did in doc_ids], dtype=np.float64)
        query_blocks.append({"query_id": qid, "pool": pool, "doc_ids": doc_ids, "X": x_q, "y": y_q})

    X_all = np.vstack([b["X"] for b in query_blocks])
    y_all = np.concatenate([b["y"] for b in query_blocks])
    groups = np.concatenate([np.full(len(b["doc_ids"]), idx, dtype=int) for idx, b in enumerate(query_blocks)])

    splitter = GroupKFold(n_splits=n_splits)
    splits = list(splitter.split(X_all, y_all, groups))
    fold_assignments = [
        [query_blocks[g]["query_id"] for g in sorted(set(groups[val_idx].tolist()))]
        for _, val_idx in splits
    ]

    cv_table: list[dict[str, Any]] = []
    for alpha in sorted(float(a) for a in alpha_grid):
        fold_scores: list[float] = []
        fold_mses: list[float] = []
        for tr_idx, val_idx in splits:
            pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
            pipe.fit(X_all[tr_idx], y_all[tr_idx])
            preds_val = pipe.predict(X_all[val_idx])
            fold_mses.append(float(np.mean((preds_val - y_all[val_idx]) ** 2)))

            val_group_ids = sorted(set(groups[val_idx].tolist()))
            val_group_array = groups[val_idx]
            val_preds_by_group = {
                g: preds_val[val_group_array == g]
                for g in val_group_ids
            }

            q_ndcgs: list[float] = []
            for g in val_group_ids:
                blk = query_blocks[g]
                qid = blk["query_id"]
                selected = select_candidates_for_reranking(
                    blk["pool"], val_preds_by_group[g], budget=primary_budget, prepare_for_ce=True
                )
                ranked = rerank_subset_from_ce_scores(selected, ce_scores_by_query[qid], cutoff=cutoff)
                q_ndcgs.append(ndcg_at_k(ranked, qrels_by_query.get(qid, {}), k=cutoff))
            fold_scores.append(float(np.mean(q_ndcgs)))

        mean_score = float(np.mean(fold_scores))
        se_score = float(np.std(fold_scores, ddof=1) / math.sqrt(len(fold_scores)))
        cv_table.append({
            "alpha": alpha,
            "fold_scores": fold_scores,
            "mean_score": mean_score,
            "se_score": se_score,
            "diagnostic_mean_mse": float(np.mean(fold_mses)),
        })

    best_mean = max(entry["mean_score"] for entry in cv_table)
    best_entry = max((e for e in cv_table if e["mean_score"] == best_mean), key=lambda e: e["alpha"])
    alpha_tol = float(alpha_tolerance)
    if not np.isfinite(alpha_tol) or alpha_tol < 0.0:
        raise ValueError(f"alpha_tolerance must be finite and non-negative, got {alpha_tolerance!r}")
    one_se_threshold = float(best_entry["mean_score"] - best_entry["se_score"])
    eligible_threshold = float(one_se_threshold - alpha_tol)
    selected_entry = max((e for e in cv_table if e["mean_score"] >= eligible_threshold), key=lambda e: e["alpha"])

    final_pipeline = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=float(selected_entry["alpha"])))])
    final_pipeline.fit(X_all, y_all)

    return {
        "model_family": "Ridge",
        "feature_names": list(CANDIDATE_FEATURE_NAMES_2B),
        "schema_order_sha256": CANDIDATE_SCHEMA_ORDER_SHA256_2B,
        "selected_alpha": float(selected_entry["alpha"]),
        "best_alpha": float(best_entry["alpha"]),
        "best_mean_score": float(best_entry["mean_score"]),
        "best_alpha_se": float(best_entry["se_score"]),
        "one_se_threshold": one_se_threshold,
        "alpha_tolerance": alpha_tol,
        "cv_table": cv_table,
        "fold_assignments": fold_assignments,
        "pipeline": final_pipeline,
    }


def predict_and_select_2b(
    pipeline: Pipeline,
    pool: Sequence[Mapping[str, Any]],
    budget: int,
    *,
    feature_names: Sequence[str] = CANDIDATE_FEATURE_NAMES_2B,
    expected_schema_sha256: str = CANDIDATE_SCHEMA_ORDER_SHA256_2B,
    prepare_for_ce: bool = True,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Compute pre-CE 11-column features, score candidates, and return budget-selected pool."""
    verify_feature_schema_2b(feature_names, expected_sha256=expected_schema_sha256)
    ordered_pool = sort_candidates_by_rrf(pool)
    _, matrix = build_features_2b(ordered_pool)
    preds = np.asarray(pipeline.predict(matrix), dtype=np.float64)
    selected = select_candidates_for_reranking(ordered_pool, preds, budget=budget, prepare_for_ce=prepare_for_ce)
    return selected, preds
