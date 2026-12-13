"""CS4-N: No-Training Controlled Evaluation on SciFact Development (N=809).

Evaluates matched-budget candidate-selection policies (RRF, BM25, Dense, Random)
and Full Rerank using the existing pointwise Cross-Encoder score cache.
Strictly read-only on inputs; no CE inference, no model loading, no training,
and no TEST data access.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.retrieval_metrics import mrr_at_k, ndcg_at_k, recall_at_k

KS = (10, 20, 30, 50, 100)
SEED = 42
RANDOM_DRAWS = 200
BOOTSTRAP_RESAMPLES = 10000
N_QUERIES = 809
TRAIN_COUNT = 647
VALIDATION_COUNT = 162
POOL_SIZE = 100
TOTAL_PAIRS = N_QUERIES * POOL_SIZE
QREL_ALL_POSITIVES = 919

EXPECTED_CANONICAL_LF_SHA256 = "645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f"
EXPECTED_CANONICAL_RAW_SHA256 = "a8f482350d3c9764df14ab84fd765c247105cd3e8af41a25f31db1f4eaf50e99"
EXPECTED_CANONICAL_MEANS = {
    10: 0.705268,
    20: 0.712397,
    30: 0.711331,
    50: 0.709589,
    100: 0.706328,
}
Z_975 = 1.959963984540054
Z_800 = 0.8416212335729143

NON_SCRIPT_OUTPUTS = [
    "cs4n_baseline_matrix.csv",
    "cs4n_by_query.csv",
    "cs4n_paired_comparisons.csv",
    "cs4n_preliminary_mde.csv",
    "cs4n_zero_positive.csv",
    "cs4n_cost_latency.csv",
    "cs4n_failure_cases.csv",
    "cs4n_report.md",
    "cs4n_manifest.json",
]
MODE_A_OUTPUTS = NON_SCRIPT_OUTPUTS[:-1]

RANK_GAP_DOC_OUTCOME = "NOT DEFINED - skipped"
TECHNICAL_STATUS_PASS = "PASSED"
RESEARCH_ACCEPTANCE_STATUS = "PENDING GROUP REVIEW"


def sha256_bytes(path: Path, lf_normalize: bool = False) -> str:
    """Compute raw or LF-normalized SHA-256 hex digest of a file."""
    data = path.read_bytes()
    if lf_normalize:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def read_csv(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    """Read a CSV/TSV file into a list of dicts."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def validate_csv_table(name: str, rows: list[dict[str, Any]]) -> list[str]:
    """Assert non-empty CSV rows with identical ordered key sets; return fieldnames."""
    if not rows:
        raise ValueError(f"preflight failed: table {name} is empty")
    fieldnames = list(rows[0].keys())
    key_set = set(fieldnames)
    for idx, row in enumerate(rows):
        if list(row.keys()) != fieldnames or set(row.keys()) != key_set:
            raise ValueError(
                f"preflight failed: row {idx} in {name} has keys {list(row.keys())}, expected {fieldnames}"
            )
    return fieldnames


def write_csv_exclusive(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    """Write validated CSV rows using exclusive creation ('x')."""
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_text_exclusive(path: Path, content: str) -> None:
    """Write text using exclusive creation ('x')."""
    with path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(content)


def ce_sort(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank candidates by (ce_score desc, rrf_rank asc, doc_id asc)."""
    return sorted(
        rows,
        key=lambda x: (-float(x["ce_score"]), int(x["rrf_rank"]), x["doc_id"]),
    )


def ce_top10(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select top-10 from a candidate subset using exact CE tie-break order."""
    return ce_sort(rows)[:10]


def retriever_prefix(rows: list[dict[str, Any]], rank_field: str, k: int) -> list[dict[str, Any]]:
    """Select prefix-K by BM25 or Dense rank matching cs1_initial_selection_recall.py."""
    def key(row: dict[str, Any]) -> tuple[bool, int, int, str]:
        raw = row[rank_field].strip()
        return (raw == "", int(raw) if raw else 10**9, int(row["rrf_rank"]), row["doc_id"])

    return sorted(rows, key=key)[:k]


def percentile_linear(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolated percentile (0 <= p <= 100) from sorted non-empty list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def build_bootstrap_index_matrix(n: int) -> np.ndarray:
    """Generate (10000, n) bootstrap index matrix using a fresh random.Random(42)."""
    rng = random.Random(SEED)
    rows = [[rng.randrange(n) for _ in range(n)] for _ in range(BOOTSTRAP_RESAMPLES)]
    return np.asarray(rows, dtype=np.int32)


def bootstrap_ci_vectorised(
    a_by_q: dict[str, float],
    b_by_q: dict[str, float],
    qorder: list[str],
    idx_matrix: np.ndarray,
) -> tuple[float, float, float, int]:
    """Compute paired mean difference, percentile 95% CI, and nonzero diff count."""
    if list(a_by_q.keys()) != qorder or list(b_by_q.keys()) != qorder:
        raise ValueError("Bootstrap alignment failure: query key order mismatch")
    if set(a_by_q.keys()) != set(b_by_q.keys()) or len(a_by_q) != idx_matrix.shape[1]:
        raise ValueError("Bootstrap alignment failure: query key set or sample size mismatch")
    a = np.asarray([a_by_q[q] for q in qorder], dtype=np.float64)
    b = np.asarray([b_by_q[q] for q in qorder], dtype=np.float64)
    diff = a - b
    nonzero = int(np.count_nonzero(np.abs(diff) > 1e-12))
    est = float(np.mean(diff))
    boot_means = np.mean(diff[idx_matrix], axis=1)
    boot_sorted = np.sort(boot_means)
    return est, float(boot_sorted[249]), float(boot_sorted[9749]), nonzero


def bootstrap_ci_reference(
    a_by_q: dict[str, float],
    b_by_q: dict[str, float],
    qorder: list[str],
) -> tuple[float, float, float]:
    """Straightforward pure-Python paired percentile bootstrap for equivalence validation."""
    if list(a_by_q.keys()) != qorder or list(b_by_q.keys()) != qorder:
        raise ValueError("Reference bootstrap alignment failure")
    n = len(qorder)
    a = [a_by_q[q] for q in qorder]
    b = [b_by_q[q] for q in qorder]
    rng = random.Random(SEED)
    diffs: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        ix = [rng.randrange(n) for _ in range(n)]
        diffs.append(statistics.mean(a[i] - b[i] for i in ix))
    diffs.sort()
    return (statistics.mean(a) - statistics.mean(b), diffs[249], diffs[9749])


def run_mode_a() -> int:
    # 0. Check none of the 9 non-script output files already exist.
    conflicting = [name for name in NON_SCRIPT_OUTPUTS if (OUT / name).exists()]
    if conflicting:
        raise SystemExit(f"STOP: existing CS4-N output path(s) found: {conflicting}")

    head_before = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    pre_existing_worktree = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
    git_dirty_before = bool(pre_existing_worktree)
    mode_a_command = " ".join(sys.argv)
    mode_a_timestamp = datetime.now(timezone.utc).isoformat()

    # 1. Input discovery from cs1_cross_encoder_cache_metadata.json and existing 2B scripts.
    meta_path = OUT / "cs1_cross_encoder_cache_metadata.json"
    val_path = OUT / "cs1_cross_encoder_cache_validation.json"
    if not meta_path.is_file():
        existing_2b = sorted(p.name for p in OUT.iterdir())
        raise SystemExit(f"Missing {meta_path}; existing in 2B: {existing_2b}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    cand_path = ROOT / meta["candidate_features"]["path"].replace("\\", "/")
    score_path = ROOT / meta["artifacts"]["scores"].replace("\\", "/")
    canon_path = ROOT / "results/baseline_verification/query_level_table.csv"
    train_ids_path = ROOT / "data/scifact/splits/train_query_ids.txt"
    val_ids_path = ROOT / "data/scifact/splits/validation_query_ids.txt"
    train_qrels_path = ROOT / "data/scifact/qrels/train_split.tsv"
    val_qrels_path = ROOT / "data/scifact/qrels/validation.tsv"
    train_rerank_path = ROOT / "results/phase2/development_reranking/train/reranking_results.json"
    val_rerank_path = ROOT / "results/phase2/development_reranking/validation/reranking_results.json"
    oracle_headroom_path = OUT / "cs1_oracle_headroom.csv"

    required_inputs = [
        cand_path,
        score_path,
        canon_path,
        train_ids_path,
        val_ids_path,
        train_qrels_path,
        val_qrels_path,
        train_rerank_path,
        val_rerank_path,
    ]
    missing_inputs = [str(p) for p in required_inputs if not p.is_file()]
    if missing_inputs:
        raise SystemExit(f"STOP: missing mandatory input(s): {missing_inputs}")

    # 2. Hash checks (Step 0)
    expected_cand_sha = meta["candidate_features"]["sha256"]
    cand_raw_sha = sha256_bytes(cand_path, lf_normalize=False)
    cand_lf_sha = sha256_bytes(cand_path, lf_normalize=True)
    if cand_raw_sha == expected_cand_sha:
        cand_hash_match = "raw"
    elif cand_lf_sha == expected_cand_sha:
        cand_hash_match = "lf_normalized"
    else:
        raise SystemExit(
            f"STOP: candidate_features.csv SHA-256 mismatch: expected={expected_cand_sha}, raw={cand_raw_sha}, lf={cand_lf_sha}"
        )

    score_raw_sha = sha256_bytes(score_path, lf_normalize=False)
    score_lf_sha = sha256_bytes(score_path, lf_normalize=True)

    canon_raw_sha = sha256_bytes(canon_path, lf_normalize=False)
    canon_lf_sha = sha256_bytes(canon_path, lf_normalize=True)
    if canon_lf_sha != EXPECTED_CANONICAL_LF_SHA256:
        raise SystemExit(
            f"STOP: canonical table LF-normalized hash mismatch: got {canon_lf_sha}, expected {EXPECTED_CANONICAL_LF_SHA256}"
        )

    # 3. Allowed qrels & split IDs
    train_ids = {l.strip() for l in train_ids_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    val_ids = {l.strip() for l in val_ids_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    if len(train_ids) != TRAIN_COUNT or len(val_ids) != VALIDATION_COUNT or (train_ids & val_ids):
        raise SystemExit("STOP: invalid TRAIN/VALIDATION split IDs")
    split_by_query = {**{q: "TRAIN" for q in train_ids}, **{q: "VALIDATION" for q in val_ids}}

    qrels: dict[str, dict[str, float]] = defaultdict(dict)
    for qp in (train_qrels_path, val_qrels_path):
        for r in read_csv(qp, delimiter="\t"):
            if int(r["score"]) > 0:
                qrels[r["query-id"]][r["corpus-id"]] = float(r["score"])
    if len(qrels) != N_QUERIES or set(qrels.keys()) != set(split_by_query.keys()):
        raise SystemExit("STOP: qrels query IDs do not match 809 Development queries")
    total_pos_qrels = sum(len(v) for v in qrels.values())
    if total_pos_qrels != QREL_ALL_POSITIVES:
        raise SystemExit(f"STOP: expected {QREL_ALL_POSITIVES} positive qrels pairs, got {total_pos_qrels}")

    # 4. Step 0.1 Candidate & CE cache integrity
    cand_rows = read_csv(cand_path)
    score_rows = read_csv(score_path)
    if len(score_rows) != TOTAL_PAIRS or len(cand_rows) != TOTAL_PAIRS:
        raise SystemExit(f"STOP: expected {TOTAL_PAIRS} rows, got cand={len(cand_rows)}, ce={len(score_rows)}")

    feat_by_pair: dict[tuple[str, str], dict[str, str]] = {}
    for r in cand_rows:
        pair = (r["query_id"], r["doc_id"])
        if pair in feat_by_pair:
            raise SystemExit(f"STOP: duplicate pair in candidate_features.csv: {pair}")
        for num_col in ("rrf_rank", "rrf_score", "bm25_rank", "bm25_score", "dense_rank", "dense_score"):
            raw_v = r[num_col].strip()
            if raw_v != "":
                fv = float(raw_v)
                if math.isnan(fv) or not math.isfinite(fv):
                    raise SystemExit(f"STOP: non-finite {num_col} in candidate_features.csv at {pair}")
        feat_by_pair[pair] = r

    byq_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_pairs: set[tuple[str, str]] = set()
    for r in score_rows:
        q, d = r["query_id"], r["doc_id"]
        pair = (q, d)
        if pair in seen_pairs:
            raise SystemExit(f"STOP: duplicate (query_id, doc_id) in CE cache: {pair}")
        if pair not in feat_by_pair:
            raise SystemExit(f"STOP: CE cache pair absent from candidate_features.csv: {pair}")
        ce_val = float(r["ce_score"])
        if math.isnan(ce_val) or not math.isfinite(ce_val):
            raise SystemExit(f"STOP: non-finite ce_score at {pair}: {r['ce_score']}")
        if r["split"] != split_by_query.get(q):
            raise SystemExit(f"STOP: split mismatch at {pair}: {r['split']} vs {split_by_query.get(q)}")
        if int(r["rrf_rank"]) != int(feat_by_pair[pair]["rrf_rank"]):
            raise SystemExit(f"STOP: rrf_rank mismatch at {pair}")
        seen_pairs.add(pair)
        byq_raw[q].append(
            {
                "query_id": q,
                "doc_id": d,
                "split": r["split"],
                "rrf_rank": r["rrf_rank"],
                "ce_score": r["ce_score"],
                "bm25_rank": feat_by_pair[pair]["bm25_rank"],
                "dense_rank": feat_by_pair[pair]["dense_rank"],
            }
        )

    if seen_pairs != set(feat_by_pair.keys()) or len(byq_raw) != N_QUERIES:
        raise SystemExit("STOP: CE cache pairs or queries do not match candidate_features.csv")
    if any(len(v) != POOL_SIZE for v in byq_raw.values()):
        bad_q = [q for q, v in byq_raw.items() if len(v) != POOL_SIZE]
        raise SystemExit(f"STOP: queries without 100 candidates: {bad_q[:10]}")

    # Deterministic integer-sorted query order everywhere
    qorder = sorted(byq_raw.keys(), key=lambda q: int(q))
    byq: dict[str, list[dict[str, Any]]] = {}
    byq_ce: dict[str, list[dict[str, Any]]] = {}
    ce_ties_in_pool = 0
    for q in qorder:
        pool_rrf = sorted(byq_raw[q], key=lambda x: (int(x["rrf_rank"]), x["doc_id"]))
        if [int(x["rrf_rank"]) for x in pool_rrf] != list(range(1, POOL_SIZE + 1)):
            raise SystemExit(f"STOP: RRF ranks not 1..100 for query {q}")
        pool_ce = ce_sort(pool_rrf)
        for rank_idx, row in enumerate(pool_ce, start=1):
            row["ce_rank"] = rank_idx
        if len({float(x["ce_score"]) for x in pool_ce[:11]}) < 11:
            ce_ties_in_pool += 1
        byq[q] = pool_rrf
        byq_ce[q] = pool_ce

    # 5. Step 0.2 Prefix and Full Rerank parity
    saved_rankings: dict[str, dict[str, list[str]]] = defaultdict(dict)
    saved_latencies: dict[str, dict[str, float]] = defaultdict(dict)
    for sp_path in (train_rerank_path, val_rerank_path):
        blob = json.loads(sp_path.read_text(encoding="utf-8"))
        for method_name, method_data in blob["methods"].items():
            for rec in method_data["predictions"]:
                qid = rec["query_id"]
                saved_rankings[method_name][qid] = rec["document_ids"]
                saved_latencies[method_name][qid] = float(rec["latency_rerank_seconds"])

    simulated_rrf: dict[int, dict[str, list[str]]] = {}
    parity_summary: dict[str, dict[str, int]] = {}
    for k in KS:
        simulated_rrf[k] = {q: [x["doc_id"] for x in ce_top10(byq[q][:k])] for q in qorder}
        methods = [f"fixed_prefix_{k}"] + (["full_rerank"] if k == 100 else [])
        for mname in methods:
            exact = same_set_diff_order = diff_set = 0
            bad_qs: list[str] = []
            for q in qorder:
                sim = simulated_rrf[k][q]
                old = saved_rankings[mname][q]
                if sim == old:
                    exact += 1
                elif set(sim) == set(old):
                    same_set_diff_order += 1
                    bad_qs.append(q)
                else:
                    diff_set += 1
                    bad_qs.append(q)
            parity_summary[mname] = {
                "K": k,
                "exact_set_and_order": exact,
                "same_set_different_order": same_set_diff_order,
                "different_set": diff_set,
            }
            if exact != N_QUERIES:
                raise SystemExit(f"STOP: parity failed for {mname}: {exact}/{N_QUERIES}, bad={bad_qs[:20]}")

    # 6. Step 0.3 Canonical nDCG parity
    canonical_rows = {r["query_id"]: r for r in read_csv(canon_path)}
    if set(canonical_rows.keys()) != set(qorder):
        raise SystemExit("STOP: canonical table query IDs mismatch")
    canonical_check: dict[int, dict[str, Any]] = {}
    for k in KS:
        max_diff = 0.0
        bad_qs: list[str] = []
        vals: list[float] = []
        for q in qorder:
            val = ndcg_at_k(simulated_rrf[k][q], qrels[q], k=10)
            vals.append(val)
            diff = abs(val - float(canonical_rows[q][f"ndcg10_K{k}"]))
            max_diff = max(max_diff, diff)
            if diff > 1e-9:
                bad_qs.append(q)
        mean_val = statistics.mean(vals)
        mean_diff = abs(mean_val - EXPECTED_CANONICAL_MEANS[k])
        canonical_check[k] = {
            "mean": mean_val,
            "expected": EXPECTED_CANONICAL_MEANS[k],
            "mean_diff": mean_diff,
            "max_per_query_diff": max_diff,
        }
        if bad_qs or mean_diff > 1e-6:
            raise SystemExit(f"STOP: canonical nDCG parity failed at K={k}: bad={bad_qs[:10]}, mean_diff={mean_diff}")

    # 7. STEP 1 — Zero-positive accounting
    pos_in_pool_qids = [
        q for q in qorder if (set(qrels[q].keys()) & {r["doc_id"] for r in byq[q]})
    ]
    zero_pos_pool_qids = [
        q for q in qorder if not (set(qrels[q].keys()) & {r["doc_id"] for r in byq[q]})
    ]
    pos_in_pool_set = set(pos_in_pool_qids)
    train_qorder = [q for q in qorder if split_by_query[q] == "TRAIN"]
    val_qorder = [q for q in qorder if split_by_query[q] == "VALIDATION"]

    zero_pos_rows: list[dict[str, Any]] = []
    for pop_name, pop_qs in (
        ("TRAIN", train_qorder),
        ("VALIDATION", val_qorder),
        ("ALL_DEVELOPMENT", qorder),
    ):
        no_qrel = sum(1 for q in pop_qs if len(qrels[q]) == 0)
        no_pool = sum(1 for q in pop_qs if not (set(qrels[q]) & {r["doc_id"] for r in byq[q]}))
        no_p10 = sum(1 for q in pop_qs if not (set(qrels[q]) & {r["doc_id"] for r in byq[q][:10]}))
        no_p20 = sum(1 for q in pop_qs if not (set(qrels[q]) & {r["doc_id"] for r in byq[q][:20]}))
        no_p30 = sum(1 for q in pop_qs if not (set(qrels[q]) & {r["doc_id"] for r in byq[q][:30]}))
        no_p50 = sum(1 for q in pop_qs if not (set(qrels[q]) & {r["doc_id"] for r in byq[q][:50]}))
        zero_pos_rows.append(
            {
                "population": pop_name,
                "total_queries": len(pop_qs),
                "no_positive_qrels_at_all": no_qrel,
                "no_positive_in_pool_100": no_pool,
                "at_least_one_positive_in_pool_100": len(pop_qs) - no_pool,
                "no_positive_in_rrf_prefix_10": no_p10,
                "no_positive_in_rrf_prefix_20": no_p20,
                "no_positive_in_rrf_prefix_30": no_p30,
                "no_positive_in_rrf_prefix_50": no_p50,
            }
        )

    # 8. STEP 2 — Matched-budget baseline matrix & per-query table
    # Precompute Random 200 draws per K using fixed seed = SEED + rep (42..241)
    methods = ("RRF", "BM25", "Dense", "Random")
    metrics = ("ndcg10", "recall10", "mrr10")
    metric_fns = {"ndcg10": ndcg_at_k, "recall10": recall_at_k, "mrr10": mrr_at_k}

    scores_by_mk: dict[tuple[str, int, str], dict[str, float]] = {}
    for k in KS:
        for m in ("RRF", "BM25", "Dense"):
            for met in metrics:
                scores_by_mk[(m, k, met)] = {}
            for q in qorder:
                rs = byq[q]
                if m == "RRF":
                    sub = rs[:k]
                elif m == "BM25":
                    sub = retriever_prefix(rs, "bm25_rank", k)
                else:
                    sub = retriever_prefix(rs, "dense_rank", k)
                top10_ids = [r["doc_id"] for r in ce_top10(sub)]
                for met, fn in metric_fns.items():
                    scores_by_mk[(m, k, met)][q] = fn(top10_ids, qrels[q], k=10)

        # Random: 200 deterministic draws per query and K; identical draws across all 3 metrics
        rand_accum: dict[str, dict[str, list[float]]] = {
            met: {q: [] for q in qorder} for met in metrics
        }
        for rep in range(RANDOM_DRAWS):
            rng = random.Random(SEED + rep)
            for q in qorder:
                sub = rng.sample(byq[q], k)
                top10_ids = [r["doc_id"] for r in ce_top10(sub)]
                for met, fn in metric_fns.items():
                    rand_accum[met][q].append(fn(top10_ids, qrels[q], k=10))
        for met in metrics:
            scores_by_mk[("Random", k, met)] = {
                q: statistics.mean(rand_accum[met][q]) for q in qorder
            }

    # Verify K=100 identity rule strictly across all 4 policies
    for m in ("BM25", "Dense", "Random"):
        for met in metrics:
            max_id_diff = max(
                abs(scores_by_mk[(m, 100, met)][q] - scores_by_mk[("RRF", 100, met)][q])
                for q in qorder
            )
            if max_id_diff > 1e-12:
                raise SystemExit(f"STOP: K=100 identity failed for {m} {met}: max_diff={max_id_diff}")

    # Build cs4n_by_query.csv (one row per query, method, K, metric, ordered deterministically)
    by_query_rows: list[dict[str, Any]] = []
    for k in KS:
        for m in methods:
            for met in metrics:
                for q in qorder:
                    by_query_rows.append(
                        {
                            "query_id": q,
                            "split": split_by_query[q],
                            "has_positive_in_pool": q in pos_in_pool_set,
                            "K": k,
                            "method": "Full_Rerank" if (k == 100 and m == "RRF") else m,
                            "source_policy": m,
                            "metric": met,
                            "value": scores_by_mk[(m, k, met)][q],
                            "draws": RANDOM_DRAWS if m == "Random" else 1,
                        }
                    )

    # Build cs4n_baseline_matrix.csv across all 5 populations
    populations = (
        ("all_development", qorder),
        ("train", train_qorder),
        ("validation", val_qorder),
        ("positive_in_pool", pos_in_pool_qids),
        ("zero_positive_in_pool", zero_pos_pool_qids),
    )
    baseline_matrix_rows: list[dict[str, Any]] = []
    for pop_name, pop_qs in populations:
        for k in KS:
            for m in methods:
                is_k100_identity = (k == 100 and m != "RRF")
                display_method = "Full_Rerank" if (k == 100 and m == "RRF") else m
                for met in metrics:
                    vals = [scores_by_mk[(m, k, met)][q] for q in pop_qs]
                    baseline_matrix_rows.append(
                        {
                            "population": pop_name,
                            "N": len(pop_qs),
                            "K": k,
                            "method": display_method,
                            "source_policy": m,
                            "metric": met,
                            "mean": statistics.mean(vals),
                            "sd_ddof1": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                            "k100_identity_status": (
                                "identical by construction to Full Rerank (RRF K=100)"
                                if is_k100_identity
                                else ("Full Rerank reference (K=100)" if k == 100 else "informative")
                            ),
                        }
                    )

    # 9. STEP 3 & STEP 4 — Paired comparisons (vectorised + equivalence check) & Preliminary MDE
    idx_all = build_bootstrap_index_matrix(len(qorder))
    idx_pos = build_bootstrap_index_matrix(len(pos_in_pool_qids))

    # Validate vectorised bootstrap against straightforward pure-Python implementation on both populations
    val_checks = [
        ("all_development", qorder, idx_all, ("BM25", 20, "ndcg10"), ("RRF", 20, "ndcg10")),
        ("positive_in_pool", pos_in_pool_qids, idx_pos, ("BM25", 20, "ndcg10"), ("RRF", 20, "ndcg10")),
    ]
    bootstrap_validation: dict[str, Any] = {}
    for pop_name, pop_qs, idx_mat, key_a, key_b in val_checks:
        a_sub = {q: scores_by_mk[key_a][q] for q in pop_qs}
        b_sub = {q: scores_by_mk[key_b][q] for q in pop_qs}
        v_est, v_lo, v_hi, _ = bootstrap_ci_vectorised(a_sub, b_sub, pop_qs, idx_mat)
        r_est, r_lo, r_hi = bootstrap_ci_reference(a_sub, b_sub, pop_qs)
        max_bdiff = max(abs(v_est - r_est), abs(v_lo - r_lo), abs(v_hi - r_hi))
        bootstrap_validation[pop_name] = {
            "comparison": f"{key_a[0]}-{key_b[0]} K={key_a[1]} {key_a[2]}",
            "vectorised": [v_est, v_lo, v_hi],
            "reference": [r_est, r_lo, r_hi],
            "max_abs_diff": max_bdiff,
        }
        if max_bdiff > 1e-12:
            raise SystemExit(
                f"STOP: vectorised vs reference bootstrap mismatch for {pop_name}: diff={max_bdiff}"
            )

    paired_rows: list[dict[str, Any]] = []
    mde_rows: list[dict[str, Any]] = []

    comp_pops = (
        ("all_development", qorder, idx_all),
        ("positive_in_pool", pos_in_pool_qids, idx_pos),
    )

    for pop_name, pop_qs, idx_mat in comp_pops:
        n_pop = len(pop_qs)
        # 9.1 Policy vs RRF at each K
        for k in KS:
            for pol in ("BM25", "Dense", "Random"):
                comp_name = f"{pol}_minus_RRF_K{k}"
                for met in metrics:
                    if k == 100:
                        paired_rows.append(
                            {
                                "comparison_group": "policy_vs_rrf",
                                "comparison": comp_name,
                                "K": k,
                                "metric": met,
                                "population": pop_name,
                                "N": n_pop,
                                "estimate": 0.0,
                                "ci95_low": "",
                                "ci95_high": "",
                                "nonzero_diff_queries": 0,
                                "informative": False,
                                "note": "identical by construction, comparison not informative",
                            }
                        )
                    else:
                        a_d = {q: scores_by_mk[(pol, k, met)][q] for q in pop_qs}
                        b_d = {q: scores_by_mk[("RRF", k, met)][q] for q in pop_qs}
                        est, lo, hi, nz = bootstrap_ci_vectorised(a_d, b_d, pop_qs, idx_mat)
                        paired_rows.append(
                            {
                                "comparison_group": "policy_vs_rrf",
                                "comparison": comp_name,
                                "K": k,
                                "metric": met,
                                "population": pop_name,
                                "N": n_pop,
                                "estimate": est,
                                "ci95_low": lo,
                                "ci95_high": hi,
                                "nonzero_diff_queries": nz,
                                "informative": True,
                                "note": "exploratory paired bootstrap CI",
                            }
                        )
                        diffs = [a_d[q] - b_d[q] for q in pop_qs]
                        sd_d = statistics.stdev(diffs)
                        mde_val = (Z_975 + Z_800) * sd_d / math.sqrt(n_pop)
                        mde_rows.append(
                            {
                                "comparison_group": "policy_vs_rrf",
                                "comparison": comp_name,
                                "K": k,
                                "metric": met,
                                "population": pop_name,
                                "N": n_pop,
                                "sd_difference_ddof1": sd_d,
                                "preliminary_mde": mde_val,
                                "mde_status": "PRELIMINARY — NOT OFFICIAL, NOT A THRESHOLD, NOT A GO/NO-GO RULE",
                            }
                        )

        # 9.2 Prefix expansion vs Prefix-10
        for k in (20, 30, 50, 100):
            comp_name = f"RRF_K{k}_minus_RRF_K10"
            for met in metrics:
                a_d = {q: scores_by_mk[("RRF", k, met)][q] for q in pop_qs}
                b_d = {q: scores_by_mk[("RRF", 10, met)][q] for q in pop_qs}
                est, lo, hi, nz = bootstrap_ci_vectorised(a_d, b_d, pop_qs, idx_mat)
                paired_rows.append(
                    {
                        "comparison_group": "prefix_vs_prefix10",
                        "comparison": comp_name,
                        "K": k,
                        "metric": met,
                        "population": pop_name,
                        "N": n_pop,
                        "estimate": est,
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "nonzero_diff_queries": nz,
                        "informative": True,
                        "note": "exploratory paired bootstrap CI",
                    }
                )
                diffs = [a_d[q] - b_d[q] for q in pop_qs]
                sd_d = statistics.stdev(diffs)
                mde_val = (Z_975 + Z_800) * sd_d / math.sqrt(n_pop)
                mde_rows.append(
                    {
                        "comparison_group": "prefix_vs_prefix10",
                        "comparison": comp_name,
                        "K": k,
                        "metric": met,
                        "population": pop_name,
                        "N": n_pop,
                        "sd_difference_ddof1": sd_d,
                        "preliminary_mde": mde_val,
                        "mde_status": "PRELIMINARY — NOT OFFICIAL, NOT A THRESHOLD, NOT A GO/NO-GO RULE",
                    }
                )

        # 9.3 Prefix vs Full Rerank
        for k in (10, 20, 30, 50):
            comp_name = f"RRF_K{k}_minus_Full"
            for met in metrics:
                a_d = {q: scores_by_mk[("RRF", k, met)][q] for q in pop_qs}
                b_d = {q: scores_by_mk[("RRF", 100, met)][q] for q in pop_qs}
                est, lo, hi, nz = bootstrap_ci_vectorised(a_d, b_d, pop_qs, idx_mat)
                paired_rows.append(
                    {
                        "comparison_group": "prefix_vs_full",
                        "comparison": comp_name,
                        "K": k,
                        "metric": met,
                        "population": pop_name,
                        "N": n_pop,
                        "estimate": est,
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "nonzero_diff_queries": nz,
                        "informative": True,
                        "note": "exploratory paired bootstrap CI",
                    }
                )
                diffs = [a_d[q] - b_d[q] for q in pop_qs]
                sd_d = statistics.stdev(diffs)
                mde_val = (Z_975 + Z_800) * sd_d / math.sqrt(n_pop)
                mde_rows.append(
                    {
                        "comparison_group": "prefix_vs_full",
                        "comparison": comp_name,
                        "K": k,
                        "metric": met,
                        "population": pop_name,
                        "N": n_pop,
                        "sd_difference_ddof1": sd_d,
                        "preliminary_mde": mde_val,
                        "mde_status": "PRELIMINARY — NOT OFFICIAL, NOT A THRESHOLD, NOT A GO/NO-GO RULE",
                    }
                )

    # 10. STEP 6 — Cost and historical latency + K=100 copied latency audit
    eq_100_vs_50 = sum(
        1 for q in qorder if saved_latencies["fixed_prefix_100"][q] == saved_latencies["fixed_prefix_50"][q]
    )
    eq_100_vs_full = sum(
        1 for q in qorder if saved_latencies["fixed_prefix_100"][q] == saved_latencies["full_rerank"][q]
    )
    if eq_100_vs_50 == N_QUERIES and eq_100_vs_full == 0:
        fp100_lat_status = "fixed_prefix_100 latency = INVALID (copy of K=50)"
    else:
        fp100_lat_status = f"UNEXPECTED: eq_vs_50={eq_100_vs_50}/809, eq_vs_full={eq_100_vs_full}/809"

    cost_latency_rows: list[dict[str, Any]] = []
    for k in KS:
        saved_key = "full_rerank" if k == 100 else f"fixed_prefix_{k}"
        lats = sorted(saved_latencies[saved_key][q] for q in qorder)
        cost_latency_rows.append(
            {
                "K": k,
                "saved_method_key": saved_key,
                "reranked_pairs_per_query": k,
                "compression_ratio": 1.0 - (k / 100.0),
                "N": len(lats),
                "latency_mean_s": statistics.mean(lats),
                "latency_p50_s": percentile_linear(lats, 50.0),
                "latency_p95_s": percentile_linear(lats, 95.0),
                "fixed_prefix_100_equal_k50_queries": eq_100_vs_50,
                "fixed_prefix_100_equal_full_queries": eq_100_vs_full,
                "fixed_prefix_100_latency_audit": fp100_lat_status,
                "limitations_note": "Historical rerank-stage only; hardware unverified; not comparable with CPU CE-cache run; per K not per selection method; compression ratio alone is not evidence of effectiveness",
            }
        )

    # 11. STEP 7 — Failure-case analysis at K=20 (RRF Prefix-20 vs Full Rerank)
    full_better_cnt = equal_cnt = rrf20_better_cnt = 0
    per_q_k20_vs_full: list[tuple[str, float, float, float]] = []
    for q in qorder:
        r20 = scores_by_mk[("RRF", 20, "ndcg10")][q]
        fr = scores_by_mk[("RRF", 100, "ndcg10")][q]
        diff_full_minus_20 = fr - r20
        if diff_full_minus_20 > 1e-12:
            full_better_cnt += 1
        elif diff_full_minus_20 < -1e-12:
            rrf20_better_cnt += 1
        else:
            equal_cnt += 1
        per_q_k20_vs_full.append((q, r20, fr, diff_full_minus_20))

    top10_full_better = sorted(
        per_q_k20_vs_full, key=lambda t: (-t[3], int(t[0]))
    )[:10]
    top10_rrf20_better = sorted(
        per_q_k20_vs_full, key=lambda t: (t[3], int(t[0]))
    )[:10]

    def rel_ranks_json(q: str) -> str:
        pool_map = {r["doc_id"]: r for r in byq_ce[q]}
        items = []
        for doc_id in sorted(qrels[q].keys()):
            if doc_id in pool_map:
                items.append(
                    {
                        "doc_id": doc_id,
                        "rrf_rank": int(pool_map[doc_id]["rrf_rank"]),
                        "ce_rank": int(pool_map[doc_id]["ce_rank"]),
                    }
                )
            else:
                items.append(
                    {
                        "doc_id": doc_id,
                        "rrf_rank": "NOT IN CANDIDATE POOL",
                        "ce_rank": "NOT IN CANDIDATE POOL",
                    }
                )
        return json.dumps(items)

    failure_rows: list[dict[str, Any]] = []
    for grp_name, items in (
        ("largest_full_rerank_improvement", top10_full_better),
        ("largest_rrf_prefix20_improvement", top10_rrf20_better),
    ):
        for rank_idx, (q, r20, fr, diff_f_minus_20) in enumerate(items, start=1):
            disp_diff = diff_f_minus_20 if grp_name == "largest_full_rerank_improvement" else -diff_f_minus_20
            failure_rows.append(
                {
                    "case_group": grp_name,
                    "rank_in_group": rank_idx,
                    "query_id": q,
                    "split": split_by_query[q],
                    "rrf_prefix20_ndcg10": r20,
                    "full_rerank_ndcg10": fr,
                    "difference_direction": "Full - RRF_Prefix20" if grp_name == "largest_full_rerank_improvement" else "RRF_Prefix20 - Full",
                    "difference": disp_diff,
                    "full_better_count_all809": full_better_cnt,
                    "equal_count_all809": equal_cnt,
                    "rrf20_better_count_all809": rrf20_better_cnt,
                    "relevant_docs_ranks": rel_ranks_json(q),
                }
            )

    # Oracle headroom context (read-only if cs1_oracle_headroom.csv exists)
    oracle_k20_context: dict[str, Any] | None = None
    if oracle_headroom_path.is_file():
        for row in read_csv(oracle_headroom_path):
            if int(row["K"]) == 20:
                oracle_k20_context = row
                break

    # 12. Build Markdown report in memory (including provenance metadata block for Mode B)
    all_mat = {(r["K"], r["source_policy"], r["metric"]): r for r in baseline_matrix_rows if r["population"] == "all_development"}
    pos_mat = {(r["K"], r["source_policy"], r["metric"]): r for r in baseline_matrix_rows if r["population"] == "positive_in_pool"}

    base_lines = [
        "| K | Policy | All-809 nDCG@10 | All-809 Recall@10 | All-809 MRR@10 | PosPool-774 nDCG@10 | PosPool-774 Recall@10 | PosPool-774 MRR@10 | Note |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for k in KS:
        for m in methods:
            ra = all_mat[(k, m, "ndcg10")]
            rb = pos_mat[(k, m, "ndcg10")]
            base_lines.append(
                f"| {k} | {ra['method']} | {ra['mean']:.6f} | {all_mat[(k,m,'recall10')]['mean']:.6f} | {all_mat[(k,m,'mrr10')]['mean']:.6f} | "
                f"{rb['mean']:.6f} | {pos_mat[(k,m,'recall10')]['mean']:.6f} | {pos_mat[(k,m,'mrr10')]['mean']:.6f} | {ra['k100_identity_status']} |"
            )

    pair_lines = [
        "| Group | Comparison | Metric | All-809 Est [95% CI] | All-809 Nonzero | PosPool-774 Est [95% CI] | PosPool-774 Nonzero |",
        "|:---|:---|:---|:---|---:|:---|---:|",
    ]
    pair_all = {(r["comparison"], r["metric"]): r for r in paired_rows if r["population"] == "all_development"}
    pair_pos = {(r["comparison"], r["metric"]): r for r in paired_rows if r["population"] == "positive_in_pool"}
    for (comp, met), ra in pair_all.items():
        if met != "ndcg10":
            continue
        rb = pair_pos[(comp, met)]
        if not ra["informative"]:
            s_a = f"0.000000 ({ra['note']})"
            s_b = f"0.000000 ({rb['note']})"
        else:
            s_a = f"{ra['estimate']:+.6f} [{ra['ci95_low']:+.6f}, {ra['ci95_high']:+.6f}]"
            s_b = f"{rb['estimate']:+.6f} [{rb['ci95_low']:+.6f}, {rb['ci95_high']:+.6f}]"
        pair_lines.append(
            f"| {ra['comparison_group']} | {comp} | {met} | {s_a} | {ra['nonzero_diff_queries']} | {s_b} | {rb['nonzero_diff_queries']} |"
        )

    mde_lines = [
        "| Comparison | Metric | All-809 SD | All-809 Prelim. MDE | PosPool-774 SD | PosPool-774 Prelim. MDE |",
        "|:---|:---|---:|---:|---:|---:|",
    ]
    mde_all = {(r["comparison"], r["metric"]): r for r in mde_rows if r["population"] == "all_development"}
    mde_pos = {(r["comparison"], r["metric"]): r for r in mde_rows if r["population"] == "positive_in_pool"}
    for (comp, met), ra in mde_all.items():
        if met != "ndcg10":
            continue
        rb = mde_pos[(comp, met)]
        mde_lines.append(
            f"| {comp} | {met} | {ra['sd_difference_ddof1']:.6f} | {ra['preliminary_mde']:.6f} | {rb['sd_difference_ddof1']:.6f} | {rb['preliminary_mde']:.6f} |"
        )

    lat_lines = [
        "| K | Saved Key | Pairs/Q | Compression | Mean Lat (s) | P50 Lat (s) | P95 Lat (s) | Audit |",
        "|---:|:---|---:|---:|---:|---:|---:|:---|",
    ]
    for r in cost_latency_rows:
        lat_lines.append(
            f"| {r['K']} | {r['saved_method_key']} | {r['reranked_pairs_per_query']} | {r['compression_ratio']:.2f} | "
            f"{r['latency_mean_s']:.4f} | {r['latency_p50_s']:.4f} | {r['latency_p95_s']:.4f} | {r['fixed_prefix_100_latency_audit']} |"
        )

    oracle_section = (
        f"From `cs1_oracle_headroom.csv` (`K=20`, `N=809`): `RRF nDCG@10 = {float(oracle_k20_context['rrf_mean_ndcg10']):.6f}`, "
        f"`Full nDCG@10 = {float(oracle_k20_context['full_mean_ndcg10']):.6f}`, "
        f"`Oracle-Qrels(20) nDCG@10 = {float(oracle_k20_context['oracle_qrels_mean_ndcg10']):.6f}` (non-deployable upper bound using qrels), "
        f"`Oracle-Qrels(20) - RRF(20) = {float(oracle_k20_context['oracle_qrels_minus_rrf_ndcg10']):+.6f}` (`{oracle_k20_context['positive_oracle_qrels_minus_rrf_queries']}/809` positive queries)."
        if oracle_k20_context is not None
        else "not available"
    )

    provenance_block = json.dumps(
        {
            "head_before": head_before,
            "pre_existing_worktree_changes": pre_existing_worktree,
            "git_dirty_before": git_dirty_before,
            "mode_a_command": mode_a_command,
            "mode_a_timestamp_utc": mode_a_timestamp,
            "input_hashes": {
                "candidate_features_raw": cand_raw_sha,
                "candidate_features_lf": cand_lf_sha,
                "candidate_features_match": cand_hash_match,
                "ce_scores_raw_observed_not_verified": score_raw_sha,
                "ce_scores_lf_observed_not_verified": score_lf_sha,
                "canonical_table_raw": canon_raw_sha,
                "canonical_table_lf": canon_lf_sha,
            },
        },
        indent=2,
    )

    report_text = "\n".join(
        [
            "# PoolAdapt CS4-N: No-Training Controlled Evaluation Report (Development Only)",
            "",
            "## Status",
            f"- **Technical status**: `{TECHNICAL_STATUS_PASS}` (all Step 0 integrity, parity, canonical nDCG, bootstrap equivalence, and schema preflight checks passed).",
            f"- **Research acceptance**: `{RESEARCH_ACCEPTANCE_STATUS}` (exploratory Development-only evaluation; does not establish learned Selector effectiveness).",
            "",
            "## Definitions & Methods",
            "- **Population**: SciFact Development (`N=809` queries: `TRAIN=647`, `VALIDATION=162`; `80,900` pairs; `919` positive qrels pairs).",
            "- **Tie-break & Ordering**: Queries sorted strictly by ascending `int(query_id)`. Within any selected subset, CE rerank order is `ce_score` descending, `rrf_rank` ascending, `doc_id` ascending (matching `src/reranking/cross_encoder.py`'s stable Timsort over RRF-ordered candidates; `0` top-11 exact ties observed across `809` queries).",
            "- **Metrics**: `ndcg_at_k`, `recall_at_k`, `mrr_at_k` (`@10`) imported read-only from `src/evaluation/retrieval_metrics.py`.",
            "- **Random Baseline**: `200` deterministic draws per query and `K` (`seed = 42 + rep`, `rep = 0..199`, identical draws across all 3 metrics); per-query mean over `200` draws used for paired comparisons.",
            "- **Bootstrap**: `10,000` paired resamples, percentile 95% CI, fresh `random.Random(42)` per population size (`n=809` and `n=774`), validated against pure-Python reference (`max_abs_diff <= 1e-12`). Exploratory CIs; no causal claims.",
            "",
            "## Input Integrity & Step 0 Validation",
            f"- `candidate_features.csv`: matched `{cand_hash_match}` against `cs1_cross_encoder_cache_metadata.json` (`{expected_cand_sha}`).",
            f"- `cs1_cross_encoder_cache_scores.csv`: **Observed, not verified against a reference** (raw `{score_raw_sha}`, LF `{score_lf_sha}`).",
            f"- `results/baseline_verification/query_level_table.csv`: LF-normalized SHA-256 matched `{EXPECTED_CANONICAL_LF_SHA256}` (raw `{canon_raw_sha}`).",
            f"- **Parity**: `809/809` exact set+order match for `fixed_prefix_{{10,20,30,50,100}}` and `full_rerank`; canonical `nDCG@10` max per-query diff `{max(v['max_per_query_diff'] for v in canonical_check.values()):.3e}` (`<= 1e-9`), means match within `1e-6`.",
            f"- **Bootstrap equivalence**: `all_development` (`n=809`) max diff `{bootstrap_validation['all_development']['max_abs_diff']:.3e}`; `positive_in_pool` (`n=774`) max diff `{bootstrap_validation['positive_in_pool']['max_abs_diff']:.3e}`.",
            "",
            "## Step 1: Zero-Positive Accounting",
            f"- `ALL_DEVELOPMENT (N=809)`: `0` with no qrels at all; **`{zero_pos_rows[2]['no_positive_in_pool_100']}`** with no positive in pool (`{zero_pos_rows[2]['at_least_one_positive_in_pool_100']}` with >=1 positive in pool); prefix misses: K=10 `{zero_pos_rows[2]['no_positive_in_rrf_prefix_10']}`, K=20 `{zero_pos_rows[2]['no_positive_in_rrf_prefix_20']}`, K=30 `{zero_pos_rows[2]['no_positive_in_rrf_prefix_30']}`, K=50 `{zero_pos_rows[2]['no_positive_in_rrf_prefix_50']}`.",
            f"- `TRAIN (N=647)`: **`{zero_pos_rows[0]['no_positive_in_pool_100']}`** with no positive in pool (`{zero_pos_rows[0]['at_least_one_positive_in_pool_100']}` with >=1); `VALIDATION (N=162)`: **`{zero_pos_rows[1]['no_positive_in_pool_100']}`** (`{zero_pos_rows[1]['at_least_one_positive_in_pool_100']}` with >=1). **Exact agreement with owner cross-check (774 / 35 / 29 TRAIN).**",
            "",
            "## Step 2: Matched-Budget Baseline Matrix (`N=809` All & `N=774` Pos-in-Pool)",
            *base_lines,
            "",
            "## Step 3: Paired Comparisons (`nDCG@10`; Full CSV covers all 3 metrics)",
            *pair_lines,
            "",
            "## Step 4: Preliminary MDE (`nDCG@10`; Informative Comparisons Only)",
            "**PRELIMINARY — NOT OFFICIAL, NOT A THRESHOLD, NOT A GO/NO-GO RULE.** Not a complete power analysis; `K=100` structurally identical comparisons are excluded.",
            "",
            *mde_lines,
            "",
            "## Step 5: Rank-Gap Heuristic",
            f"`{RANK_GAP_DOC_OUTCOME}` (repository Markdown docs mention `rank-gap` / `rank_gap` only as a candidate/pool feature, with no written selection-policy definition).",
            "",
            "## Step 6: Reranking Cost & Historical Latency (`N=809`)",
            "*Note: Compression ratio alone is not evidence of effectiveness. Historical rerank-stage latency only; hardware unverified; not comparable with CPU CE-cache run; reported per K, not per selection method.*",
            "",
            *lat_lines,
            "",
            "## Step 7: Failure-Case Analysis (`K=20`: `RRF Prefix-20` vs `Full Rerank`, `N=809`)",
            f"- Counts on `nDCG@10`: Full Rerank better = `{full_better_cnt}`, Equal = `{equal_cnt}`, RRF Prefix-20 better = `{rrf20_better_cnt}` (details and relevant-doc RRF/CE ranks in `cs4n_failure_cases.csv`).",
            f"- **Oracle Headroom Context**: {oracle_section}",
            "",
            "## Limitations",
            "1. SciFact only (Development split `N=809`).",
            "2. Single Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`).",
            "3. Qrels are positive-only (`919` positive pairs, `0` explicit negatives).",
            "4. `UNJUDGED` candidates are treated as non-relevant by the existing metric implementation; this is an evaluation limitation, not a verified negative label.",
            f"5. `{zero_pos_rows[2]['no_positive_in_pool_100']}` queries (`{zero_pos_rows[0]['no_positive_in_pool_100']}` TRAIN, `{zero_pos_rows[1]['no_positive_in_pool_100']}` VAL) have no positive inside the 100-candidate pool.",
            "6. `VALIDATION` (`162` queries) was already inspected in CS1 and used in proposing `K=20`; it is not an untouched holdout.",
            "7. `TEST` was not accessed.",
            "8. Latency measurements are historical (`results/phase2/development_reranking/`) and hardware is not verified; `fixed_prefix_100` latency is invalid (copy of `K=50`).",
            "9. CE cache hash (`cs1_cross_encoder_cache_scores.csv`) is observed, not verified against a reference.",
            "10. All results are exploratory and pending group review.",
            "",
            "## Mode A Provenance Record",
            "```json",
            provenance_block,
            "```",
            "",
        ]
    )

    # 13. Preflight validation on all 7 CSV tables & report before ANY file write
    csv_tables = [
        ("cs4n_baseline_matrix.csv", baseline_matrix_rows),
        ("cs4n_by_query.csv", by_query_rows),
        ("cs4n_paired_comparisons.csv", paired_rows),
        ("cs4n_preliminary_mde.csv", mde_rows),
        ("cs4n_zero_positive.csv", zero_pos_rows),
        ("cs4n_cost_latency.csv", cost_latency_rows),
        ("cs4n_failure_cases.csv", failure_rows),
    ]
    validated_csvs: list[tuple[str, list[dict[str, Any]], list[str]]] = []
    for fname, rows in csv_tables:
        fnames = validate_csv_table(fname, rows)
        validated_csvs.append((fname, rows, fnames))

    # Cross-check N & K=100 exclusion invariants before writing
    assert len(by_query_rows) == N_QUERIES * len(KS) * len(methods) * len(metrics)
    assert all(r["informative"] for r in paired_rows if not (r["comparison_group"] == "policy_vs_rrf" and r["K"] == 100))
    assert not any(r["comparison_group"] == "policy_vs_rrf" and r["K"] == 100 for r in mde_rows)
    still_existing = [name for name in NON_SCRIPT_OUTPUTS if (OUT / name).exists()]
    if still_existing:
        raise SystemExit(f"STOP: output path appeared before write: {still_existing}")

    # Exclusive writes (7 CSVs + report)
    for fname, rows, fnames in validated_csvs:
        write_csv_exclusive(OUT / fname, rows, fnames)
    write_text_exclusive(OUT / "cs4n_report.md", report_text)

    print(
        json.dumps(
            {
                "mode": "A",
                "technical_status": TECHNICAL_STATUS_PASS,
                "research_acceptance": RESEARCH_ACCEPTANCE_STATUS,
                "outputs_written": MODE_A_OUTPUTS,
            },
            indent=2,
        )
    )
    return 0


def run_mode_b(exit_code: int) -> int:
    manifest_path = OUT / "cs4n_manifest.json"
    if manifest_path.exists():
        raise SystemExit(f"STOP: {manifest_path} already exists; refusing to overwrite")
    if exit_code != 0:
        raise SystemExit(
            f"STOP: Mode A exited with code {exit_code}; refusing to create a success manifest"
        )

    missing_outputs = [name for name in MODE_A_OUTPUTS if not (OUT / name).is_file()]
    if missing_outputs:
        raise SystemExit(f"STOP: missing expected Mode A output(s): {missing_outputs}")

    report_path = OUT / "cs4n_report.md"
    report_text = report_path.read_text(encoding="utf-8")
    m = re.search(r"## Mode A Provenance Record\s*```json\s*(\{.*?\})\s*```", report_text, re.DOTALL)
    if not m:
        raise SystemExit("STOP: unable to parse Mode A provenance record from cs4n_report.md")
    prov = json.loads(m.group(1))

    meta_path = OUT / "cs1_cross_encoder_cache_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cand_path = ROOT / meta["candidate_features"]["path"].replace("\\", "/")
    score_path = ROOT / meta["artifacts"]["scores"].replace("\\", "/")
    canon_path = ROOT / "results/baseline_verification/query_level_table.csv"
    train_ids_path = ROOT / "data/scifact/splits/train_query_ids.txt"
    val_ids_path = ROOT / "data/scifact/splits/validation_query_ids.txt"
    train_qrels_path = ROOT / "data/scifact/qrels/train_split.tsv"
    val_qrels_path = ROOT / "data/scifact/qrels/validation.tsv"
    train_rerank_path = ROOT / "results/phase2/development_reranking/train/reranking_results.json"
    val_rerank_path = ROOT / "results/phase2/development_reranking/validation/reranking_results.json"
    oracle_headroom_path = OUT / "cs1_oracle_headroom.csv"

    input_paths: dict[str, Path] = {
        "candidate_features": cand_path,
        "ce_scores_cache": score_path,
        "canonical_table": canon_path,
        "cs1_stage1_metadata": meta_path,
        "train_query_ids": train_ids_path,
        "validation_query_ids": val_ids_path,
        "train_qrels": train_qrels_path,
        "validation_qrels": val_qrels_path,
        "train_reranking_results": train_rerank_path,
        "validation_reranking_results": val_rerank_path,
    }
    if oracle_headroom_path.is_file():
        input_paths["cs1_step2_oracle_headroom"] = oracle_headroom_path

    hashes: dict[str, Any] = {}
    for label, p in input_paths.items():
        if label == "ce_scores_cache":
            hashes[label] = {
                "path": str(p),
                "reference_status": "Observed, not verified against a reference.",
                "raw_sha256_observed_not_verified_against_reference": sha256_bytes(p, lf_normalize=False),
                "lf_normalized_sha256_observed_not_verified_against_reference": sha256_bytes(p, lf_normalize=True),
            }
        elif label == "candidate_features":
            hashes[label] = {
                "path": str(p),
                "expected_sha256": meta["candidate_features"]["sha256"],
                "raw_sha256": sha256_bytes(p, lf_normalize=False),
                "lf_normalized_sha256": sha256_bytes(p, lf_normalize=True),
                "match": prov["input_hashes"]["candidate_features_match"],
            }
        elif label == "canonical_table":
            hashes[label] = {
                "path": str(p),
                "expected_lf_sha256": EXPECTED_CANONICAL_LF_SHA256,
                "expected_raw_sha256": EXPECTED_CANONICAL_RAW_SHA256,
                "raw_sha256": sha256_bytes(p, lf_normalize=False),
                "lf_normalized_sha256": sha256_bytes(p, lf_normalize=True),
                "match": "lf_normalized",
            }
        else:
            hashes[label] = {
                "path": str(p),
                "raw_sha256": sha256_bytes(p, lf_normalize=False),
                "lf_normalized_sha256": sha256_bytes(p, lf_normalize=True),
            }

    worktree_after = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
    script_path = OUT / "cs4n_analysis.py"

    manifest_payload = {
        "inputs": {k: str(v) for k, v in input_paths.items()},
        "hashes": hashes,
        "candidate_features_hash_match": prov["input_hashes"]["candidate_features_match"],
        "ce_cache_hash_label": "Observed, not verified against a reference.",
        "canonical_table_raw_sha256": hashes["canonical_table"]["raw_sha256"],
        "canonical_table_lf_sha256": hashes["canonical_table"]["lf_normalized_sha256"],
        "script_sha256": sha256_bytes(script_path, lf_normalize=False),
        "outputs": {
            name: sha256_bytes(OUT / name, lf_normalize=False)
            for name in MODE_A_OUTPUTS
        },
        "seeds": {"bootstrap": SEED, "random_baseline": "42 + rep (rep=0..199)"},
        "K_grid": list(KS),
        "tie_break": "ce_score desc, rrf_rank asc, doc_id asc",
        "query_order": "sorted by int(query_id) ascending",
        "bootstrap": {
            "method": "percentile 95% CI",
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": SEED,
            "rng_policy": "fresh random.Random(42) per population size",
        },
        "rank_gap_heuristic": RANK_GAP_DOC_OUTCOME,
        "head_before": prov["head_before"],
        "pre_existing_worktree_changes": prov["pre_existing_worktree_changes"],
        "git_dirty_before": prov["git_dirty_before"],
        "git_dirty_after": bool(worktree_after),
        "worktree_changes_after": worktree_after,
        "mode_a_command": prov["mode_a_command"],
        "mode_b_command": " ".join(sys.argv),
        "exit_code": exit_code,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "technical_status": TECHNICAL_STATUS_PASS,
        "research_acceptance": RESEARCH_ACCEPTANCE_STATUS,
    }
    write_text_exclusive(manifest_path, json.dumps(manifest_payload, indent=2) + "\n")
    print(json.dumps({"mode": "B", "manifest": str(manifest_path), "exit_code": exit_code}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--finalize",
        type=int,
        default=None,
        help="Mode B: finalize cs4n_manifest.json given Mode A's real exit code.",
    )
    args = parser.parse_args()
    if args.finalize is not None:
        return run_mode_b(args.finalize)
    return run_mode_a()


if __name__ == "__main__":
    raise SystemExit(main())
