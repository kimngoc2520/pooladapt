"""
[Naming refactor 2026-12-10: Formerly `cs1_step12_analysis.py`; pre-refactor run hashes preserved in `cs1_analysis_manifest.json`.]
Exploratory development-only promotion and oracle-headroom analysis (CS1 Steps 1-2).

Reads only locked SciFact development splits (TRAIN=647, VALIDATION=162) and
the existing pointwise Cross-Encoder score cache. Performs no Cross-Encoder
inference, no model loading, no training, and no CS1 stop/go decision.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.retrieval_metrics import mrr_at_k, ndcg_at_k, recall_at_k

KS = (10, 20, 30, 50, 100)
SEED = 42
N_QUERIES = 809
TRAIN_COUNT = 647
VALIDATION_COUNT = 162
POOL_SIZE = 100
TOTAL_PAIRS = N_QUERIES * POOL_SIZE
QREL_ALL_POSITIVES = 919
QREL_POOL_POSITIVES = 875
RANDOM_DRAWS = 200
BOOTSTRAP_RESAMPLES = 10000
EXPECTED_CANONICAL_LF_SHA256 = "645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f"
EXPECTED_CANONICAL_MEANS = {
    10: 0.705268,
    20: 0.712397,
    30: 0.711331,
    50: 0.709589,
    100: 0.706328,
}
STAGE05_EXPECTED = {
    20: (62, 43, 27, 16),
    30: (83, 51, 33, 18),
    50: (112, 56, 41, 15),
    100: (129, 53, 43, 10),
}
Z_975 = statistics.NormalDist().inv_cdf(0.975)
Z_800 = statistics.NormalDist().inv_cdf(0.80)
MDE_ZERO_TOL = 1e-12

OUTPUT_NAMES = [
    "cs1_promotion_summary.csv",
    "cs1_promotion_by_query.csv",
    "cs1_teacher_recall.csv",
    "cs1_candidate_characteristics.csv",
    "cs1_oracle_headroom.csv",
    "cs1_oracle_by_query.csv",
    "cs1_preliminary_mde.csv",
    "cs1_analysis_parity_checks.json",
    "cs1_analysis_report.md",
    "cs1_analysis_manifest.json",
]

PROMOTION_COUNTER_KEYS = (
    "outside",
    "promoted",
    "lost",
    "retained",
    "net",
    "nonrelevant_entering",
    "nonrelevant_displaced",
    "netpos",
    "netzero",
    "netneg",
)


def sha256_bytes(path: Path, lf_normalize: bool = False) -> str:
    """Return SHA-256 hex digest of raw bytes or CRLF->LF normalized bytes."""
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
    expected_set = set(fieldnames)
    for idx, row in enumerate(rows):
        if list(row.keys()) != fieldnames or set(row.keys()) != expected_set:
            raise ValueError(
                f"preflight failed: row {idx} in {name} has keys {list(row.keys())}, expected {fieldnames}"
            )
    return fieldnames


def write_csv_exclusive(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    """Write validated CSV rows using exclusive file creation."""
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_text_exclusive(path: Path, content: str) -> None:
    """Write text using exclusive file creation."""
    with path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(content)


def ce_top10(rows: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """Select the RRF prefix-K and rank by (ce_score desc, rrf_rank asc, doc_id asc)[:10]."""
    return sorted(
        rows[:k],
        key=lambda x: (-float(x["ce_score"]), int(x["rrf_rank"]), x["doc_id"]),
    )[:10]


def ce_sort_pool(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort an entire candidate pool in exact CE tie-break order."""
    return sorted(
        rows,
        key=lambda x: (-float(x["ce_score"]), int(x["rrf_rank"]), x["doc_id"]),
    )


def retriever_prefix(rows: list[dict[str, Any]], rank_field: str, k: int) -> list[dict[str, Any]]:
    """Select prefix-K by BM25 or Dense rank using cs1_initial_selection_recall.py missing-rank rule."""
    def key(row: dict[str, Any]) -> tuple[bool, int, int, str]:
        raw = row[rank_field].strip()
        return (raw == "", int(raw) if raw else 10**9, int(row["rrf_rank"]), row["doc_id"])

    return sorted(rows, key=key)[:k]


def boot_paired(
    a_by_q: dict[str, float],
    b_by_q: dict[str, float],
    qorder: list[str],
) -> tuple[float, float, float]:
    """Paired percentile 95% bootstrap CI (10,000 resamples, fresh Random(42))."""
    if list(a_by_q.keys()) != qorder or list(b_by_q.keys()) != qorder:
        raise ValueError("bootstrap alignment error: key sets or key order mismatch qorder")
    if set(a_by_q.keys()) != set(b_by_q.keys()) or len(qorder) != N_QUERIES:
        raise ValueError("bootstrap alignment error: invalid query count or key set")
    a = [a_by_q[q] for q in qorder]
    b = [b_by_q[q] for q in qorder]
    rng = random.Random(SEED)
    diffs: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        ix = [rng.randrange(N_QUERIES) for _ in range(N_QUERIES)]
        diffs.append(statistics.mean(a[i] - b[i] for i in ix))
    diffs.sort()
    return (statistics.mean(a) - statistics.mean(b), diffs[249], diffs[9749])


def oracle_dcg(gains_in_ce_order: list[float], K: int, n: int) -> float:
    """Exact windowed DP for max DCG@n of any size-K subset ranked in CE order."""
    N = len(gains_in_ce_order)
    M = N - K + n
    d = [0.0] + [-1e99] * n
    for g in gains_in_ce_order[:M]:
        for j in range(n, 0, -1):
            d[j] = max(d[j], d[j - 1] + g / math.log2(j + 1))
    return d[n]


def oracle_dp_with_topn(
    ce_rows: list[dict[str, Any]],
    K: int,
    qrel_map: dict[str, float],
    n: int = 10,
) -> tuple[float, list[str]]:
    """Compute exact Oracle-Qrels nDCG@n via shared oracle_dcg and reconstruct an optimal top-n doc_id list."""
    gains = [float(qrel_map.get(r["doc_id"], 0.0)) for r in ce_rows]
    best_dcg = oracle_dcg(gains, K, n)
    ideal_gains = sorted(qrel_map.values(), reverse=True)[:n]
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(ideal_gains))
    ndcg = best_dcg / ideal if ideal else 0.0

    # Reconstruct one optimal top-n sequence within the same window M = N - K + n
    # so Recall@n and MRR@n can be evaluated consistently alongside nDCG@n.
    N = len(ce_rows)
    M = N - K + n
    dp_tables: list[list[float]] = []
    d = [0.0] + [-1e99] * n
    dp_tables.append(list(d))
    for g in gains[:M]:
        new_d = list(d)
        for j in range(n, 0, -1):
            cand = d[j - 1] + g / math.log2(j + 1)
            if cand > new_d[j]:
                new_d[j] = cand
        d = new_d
        dp_tables.append(list(d))

    chosen_reversed: list[str] = []
    j = n
    for idx in range(M - 1, -1, -1):
        if j == 0:
            break
        g = gains[idx]
        take_val = dp_tables[idx][j - 1] + g / math.log2(j + 1)
        if abs(dp_tables[idx + 1][j] - take_val) <= 1e-12:
            chosen_reversed.append(ce_rows[idx]["doc_id"])
            j -= 1
    if j != 0 or len(chosen_reversed) != n:
        raise RuntimeError(f"Oracle DP backtrack failed: remaining j={j}, len={len(chosen_reversed)}")
    topn_ids = list(reversed(chosen_reversed))
    check_ndcg = ndcg_at_k(topn_ids, qrel_map, k=n)
    if abs(check_ndcg - ndcg) > 1e-12:
        raise RuntimeError(f"Oracle DP backtrack nDCG mismatch: {check_ndcg} vs {ndcg}")
    return ndcg, topn_ids


def brute_dcg(rows: list[tuple[int, str]], k: int, gains_by_id: dict[str, float], n: int) -> float:
    """Brute-force enumeration over all size-K subsets for DP verification."""
    best = -1.0
    for subset in combinations(rows, k):
        ordered = sorted(subset, key=lambda x: x[0])
        val = sum(gains_by_id[x[1]] / math.log2(i + 2) for i, x in enumerate(ordered[:n]))
        if val > best:
            best = val
    return best


def quantile_stats(values: list[float]) -> tuple[Any, Any, Any, Any]:
    """Return (median, q1, q3, iqr) using inclusive quartiles."""
    if not values:
        return ("", "", "", "")
    s = sorted(values)
    if len(s) == 1:
        return (s[0], s[0], s[0], 0.0)
    q1, med, q3 = statistics.quantiles(s, n=4, method="inclusive")
    return (med, q1, q3, q3 - q1)


def percentile_from_sorted(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolated percentile (0 <= p <= 100) from sorted non-empty list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def compute_mde_rows(
    oracle_ndcg_by_k: dict[int, dict[str, float]],
    rrf_ndcg_by_k: dict[int, dict[str, float]],
    full_ndcg_const: dict[str, float],
    qorder: list[str],
) -> list[dict[str, Any]]:
    """Compute preliminary MDE rows, normalizing <= 1e-12 float noise to 0.0 and N/A."""
    mde_rows: list[dict[str, Any]] = []
    for k in KS:
        comparisons = [
            ("OracleQrels-RRF", oracle_ndcg_by_k[k], rrf_ndcg_by_k[k], "Oracle-Qrels(K) - RRF prefix-K"),
            ("Full-RRF", full_ndcg_const, rrf_ndcg_by_k[k], "Full - RRF prefix-K (equals Oracle-Teacher(K) - RRF prefix-K for K>=10)"),
            ("RRF-RRF10", rrf_ndcg_by_k[k], rrf_ndcg_by_k[10], "RRF prefix-K - RRF prefix-10"),
        ]
        for comp_name, a_dict, b_dict, note in comparisons:
            if list(a_dict.keys()) != qorder or list(b_dict.keys()) != qorder:
                raise ValueError("MDE paired alignment mismatch")
            raw_dif = [a_dict[q] - b_dict[q] for q in qorder]
            dif = [0.0 if abs(val) <= MDE_ZERO_TOL else val for val in raw_dif]
            mean_dif = statistics.mean(dif)
            sd_dif = statistics.stdev(dif)
            if abs(mean_dif) <= MDE_ZERO_TOL and sd_dif <= MDE_ZERO_TOL:
                mean_dif = 0.0
                sd_dif = 0.0
            mde_val = (Z_975 + Z_800) * sd_dif / math.sqrt(N_QUERIES)
            if mde_val <= MDE_ZERO_TOL:
                mde_val = 0.0
                ratio: Any = "N/A"
            else:
                ratio = mean_dif / mde_val
            mde_rows.append(
                {
                    "K": k,
                    "comparison": comp_name,
                    "mean_difference": mean_dif,
                    "sd_difference_ddof1": sd_dif,
                    "preliminary_mde": mde_val,
                    "headroom_to_mde_ratio": ratio,
                    "note": note,
                }
            )
    return mde_rows


def build_report(
    *,
    cand_hash_match: str,
    expected_cand_sha: str,
    cache_reference_status: str,
    score_raw_sha: str,
    score_lf_sha: str,
    canon_raw_sha: str,
    boundary_report: dict[str, Any],
    dp_verification: dict[str, Any],
    promo_summary_rows: list[dict[str, Any]],
    teacher_recall_rows: list[dict[str, Any]],
    headroom_rows: list[dict[str, Any]],
    mde_rows: list[dict[str, Any]],
) -> str:
    """Build the CS1 Steps 1-2 Markdown report from verified summary tables."""
    promo_lines = [
        "| K | Outside | Promoted | Lost | Retained | Net | Non-rel Entering | Non-rel Displaced | Net (>0 / =0 / <0) | Promoted/Outside | Promoted/919 | Promoted/875 | Mean nDCG@10 | Mean Recall@10 | Mean MRR@10 | Stage 0.5 Match |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in promo_summary_rows:
        s05 = json.loads(r["stage05_check"])["exact_match"] if r["stage05_check"] else "N/A (K=10)"
        promo_lines.append(
            f"| {r['K']} | {r['outside']} | {r['promoted']} | {r['lost']} | {r['retained']} | {r['net']} | "
            f"{r['nonrelevant_entering']} | {r['nonrelevant_displaced']} | "
            f"{r['netpos']}/{r['netzero']}/{r['netneg']} | {float(r['promoted_rate_of_outside']):.4f} | "
            f"{float(r['promoted_rate_all919']):.4f} | {float(r['promoted_rate_pool875']):.4f} | "
            f"{float(r['mean_ndcg']):.6f} | {float(r['mean_recall']):.6f} | {float(r['mean_mrr']):.6f} | {s05} |"
        )

    teacher_lines = [
        "| Method | K | Teacher Recall (|S_K ∩ T_100| / 10) | Teacher Hits (/10) | Draw Std | Draws |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    for r in teacher_recall_rows:
        teacher_lines.append(
            f"| {r['method']} | {r['K']} | {float(r['teacher_recall_mean']):.6f} | "
            f"{float(r['teacher_hits_out_of_10_mean']):.4f} | {float(r['draw_std']):.6f} | {r['draws']} |"
        )

    headroom_lines = [
        "| K | RRF nDCG@10 | BM25 nDCG@10 | Dense nDCG@10 | Random nDCG@10 | Oracle-Qrels nDCG@10 | Oracle-Teacher / Full nDCG@10 | Oracle-Qrels - RRF (95% CI) | Oracle-Teacher - RRF (95% CI) | Oracle-Qrels - Full (95% CI) | Pos Queries (OQ-RRF) |",
        "|---:|---:|---:|---:|---:|---:|---:|:---|:---|:---|---:|",
    ]
    for r in headroom_rows:
        ci1 = json.loads(r["oracle_qrels_minus_rrf_ci95"])
        ci2 = json.loads(r["oracle_teacher_minus_rrf_ci95"])
        ci3 = json.loads(r["oracle_qrels_minus_full_ci95"])
        headroom_lines.append(
            f"| {r['K']} | {float(r['rrf_mean_ndcg10']):.6f} | {float(r['bm25_mean_ndcg10']):.6f} | "
            f"{float(r['dense_mean_ndcg10']):.6f} | {float(r['random_mean_ndcg10']):.6f} | "
            f"{float(r['oracle_qrels_mean_ndcg10']):.6f} | {float(r['full_mean_ndcg10']):.6f} | "
            f"{ci1[0]:+.6f} [{ci1[1]:+.6f}, {ci1[2]:+.6f}] | "
            f"{ci2[0]:+.6f} [{ci2[1]:+.6f}, {ci2[2]:+.6f}] | "
            f"{ci3[0]:+.6f} [{ci3[1]:+.6f}, {ci3[2]:+.6f}] | "
            f"{r['positive_oracle_qrels_minus_rrf_queries']} |"
        )

    mde_lines = [
        "| K | Comparison | Mean Diff | SD (ddof=1) | Preliminary MDE | Headroom / MDE Ratio |",
        "|---:|:---|---:|---:|---:|---:|",
    ]
    for r in mde_rows:
        ratio_raw = r["headroom_to_mde_ratio"]
        ratio_str = "N/A" if ratio_raw in ("", "N/A") else f"{float(ratio_raw):.4f}"
        mde_lines.append(
            f"| {r['K']} | {r['comparison']} | {float(r['mean_difference']):+.6f} | "
            f"{float(r['sd_difference_ddof1']):.6f} | {float(r['preliminary_mde']):.6f} | {ratio_str} |"
        )

    return "\n".join(
        [
            "# PoolAdapt CS1 Steps 1–2 Exploratory Report (Development Only)",
            "",
            "## Scope, Technical Status, and Research Acceptance",
            "- **Scope**: Exploratory development-only analysis (`TRAIN=647`, `VALIDATION=162`, total `809` queries; `80,900` candidate pairs) computed from the existing pointwise Cross-Encoder cache (`cs1_cross_encoder_cache_scores.csv`). No Cross-Encoder inference, no model loading, no training, no TEST split access, and no CS1 go/no-go decision.",
            "- **Technical Status**: All Step 0 integrity, hash, parity, canonical nDCG@10, DP brute-force verification, metric convention, and real-data invariant checks **PASSED**.",
            "- **Research Acceptance**: **Group review pending** (technical pass does not imply research acceptance).",
            "",
            "## Definitions",
            "- **Pool & Prefix**: For each query, $S_{100}$ is the RRF candidate pool ($N=100$), $S_K$ is the RRF prefix-$K$, $T_K$ is the Cross-Encoder top-10 of $S_K$ (tie-break: `ce_score` descending, `rrf_rank` ascending, `doc_id` ascending), and $T_{100}$ is the teacher (Full Rerank) top-10.",
            "- **Relevance Promotion (Table A)**: Using development qrels (`919` total positive pairs across `809` queries; `875` positive pairs present in the $N=100$ pools), `outside` is positives in $S_K \\setminus T_{10}$, `promoted` is `outside` $\\cap T_K$, `lost` is $(rel \\cap T_{10}) \\setminus T_K$, `retained` is $(rel \\cap T_{10}) \\cap T_K$, and `net = promoted - lost`. Promotion/loss rates report explicit denominators: `outside`, `919` (all development positives), and `875` (in-pool positives).",
            "- **Teacher Recall (Table B)**: $|S_K \\cap T_{100}| / 10$ averaged over the `809` development queries.",
            "- **Oracle-Qrels(K)**: **Non-deployable UPPER BOUND** that uses development qrels to choose a size-$K$ subset maximizing **nDCG@10** under CE ordering (`oracle_dcg` exact DP). Because it uses qrels and removes distractors, it is NOT deployable, is NOT an estimate of what any selector can achieve, and may exceed Full Rerank. Reported `Oracle-Qrels` `Recall@10` and `MRR@10` in `cs1_oracle_headroom.csv` / `cs1_oracle_by_query.csv` are evaluated on **one reconstructed nDCG-optimal solution** (`oracle_dp_with_topn`), **not** from separate oracles maximizing Recall@10 or MRR@10 individually; **multiple tied nDCG-optimal solutions may exist** (for example, among equal-gain or zero-gain fillers within the DP window $M = N - K + 10$).",
            "- **Oracle-Teacher(K)**: Ceiling of the teacher-imitation objective; equals Full Rerank for every $K \\ge 10$ (any size-$K$ subset containing $T_{100}$ achieves Full Rerank top-10). Do not interpret as a deployable selector result.",
            "- **Candidate Characteristics Group `other_outside_prefix10`**: Defined as **all non-relevant candidates in the full $N=100$ pool with RRF rank > 10** (`{d in S_100 : rrf_rank(d) > 10} \\ rel`), rather than only the candidates newly added to $S_K \\setminus S_{10}$ at a specific $K$ (which is why its count $n = 72,681$ is identical for $K \\in \\{20, 30, 100\\}$).",
            "",
            "## Step 0 Verification Summary",
            f"- **candidate_features.csv**: SHA-256 matched `{cand_hash_match}` against `cs1_cross_encoder_cache_metadata.json` (`{expected_cand_sha}`).",
            f"- **cs1_cross_encoder_cache_scores.csv**: `{cache_reference_status}` (checkpoint `manifest.json` has no per-chunk hashes/counts). Observed SHA-256 (not verified against a reference): raw `{score_raw_sha}`, LF-normalized `{score_lf_sha}`.",
            f"- **Canonical table (`query_level_table.csv`)**: LF-normalized SHA-256 matched `{EXPECTED_CANONICAL_LF_SHA256}` (`raw={canon_raw_sha}`).",
            "- **Parity**: 809/809 exact top-10 set+order match for `fixed_prefix_{10,20,30,50,100}` and `full_rerank`; canonical per-query nDCG@10 diffs $\\le 10^{-9}$ and means match within $10^{-6}$.",
            f"- **Boundary gap (rank 10 vs rank 11)**: min `{boundary_report['min_gap']:.6g}`, `< 1e-4`: `{boundary_report['below_1e4']}`, `< 1e-3`: `{boundary_report['below_1e3']}`, top-11 exact ties: `{boundary_report['top11_exact_tie_queries']}`.",
            f"- **DP verification & metric convention**: `n=3` (`{dp_verification['n3_pools']}` pools) and `n=4` (`{dp_verification['n4_pools']}` pools), `{dp_verification['disagreements']}` disagreements (`tol=1e-12`); metric convention check `PASSED`; real-data invariants `PASSED`.",
            "",
            "## Step 1 (A): Relevance-Label Promotion Analysis (Exploratory)",
            *promo_lines,
            "",
            "## Step 1 (B): Teacher-Label Recall of Prefix-K (Exploratory)",
            *teacher_lines,
            "",
            "## Step 1: Candidate Characteristics (Descriptive Only, No Hypothesis Tests)",
            "Full descriptive statistics (`n`, `n_non_missing`, `median`, `q1`, `q3`, `iqr`, `missing_share`) for `relevant_promoted`, `relevant_displaced`, and `other_outside_prefix10` (all non-relevant pool candidates with RRF rank > 10, across the full $N=100$ pool) at $K \\in \\{20, 30, 100\\}$ across `rrf_rank`, `bm25_rank`, `dense_rank`, `ce_rank` are recorded in `cs1_candidate_characteristics.csv`.",
            "",
            "## Step 2: Oracle Headroom & Preliminary MDE (Exploratory)",
            "Note: `Oracle-Qrels` optimizes nDCG@10; its Recall@10 and MRR@10 columns in the accompanying CSVs reflect one reconstructed nDCG-optimal subset (multiple tied nDCG-optimal subsets may exist).",
            "",
            *headroom_lines,
            "",
            "### Preliminary MDE Ratios (Preliminary, NOT Official, NOT a Threshold)",
            "Note: Differences with all per-query values within `1e-12` (including `K=100` `OracleQrels-RRF` where `Oracle-Qrels(100) == Full == RRF(100)`) are normalized to `0.0` with `Headroom / MDE Ratio = N/A`.",
            "",
            *mde_lines,
            "",
            "## Limitations",
            "- SciFact development splits only (`TRAIN=647`, `VALIDATION=162`); findings may not generalize to other datasets or TEST.",
            "- Single Cross-Encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`).",
            "- Pointwise CE score cache was built on CPU (`batch_size=32`).",
            "- Device and batch size of the saved Full Rerank run (`results/phase2/development_reranking/`) are not recorded in existing saved reranking artifacts.",
            "- Hugging Face model revision is not pinned by the baseline reranker code.",
            "- SciFact qrels are positive-only (unjudged candidates are treated as non-relevant / gain 0).",
            "",
            "## Proposed Decision Rule (PROPOSED, to be confirmed by the group, evaluated by the group and not by this script)",
            "PROPOSED, to be confirmed by the group, evaluated by the group and not by this script: \"If the teacher-consistent headroom at K=10 (Oracle-Teacher(10) - RRF prefix-10) is smaller than the preliminary MDE at K=10, the primary endpoint for CS2/CS3 moves to K=20 (pre-registered) or the study reports a diagnosed negative result. At K>=20 teacher imitation cannot exceed Full, which is below RRF prefix-20, so relevance supervision from Development qrels is required there (qrels as training labels only, never as features).\"",
            "",
        ]
    )


def run_full(head_before: str, worktree_before: list[str]) -> tuple[dict[str, Any], int]:
    """Execute the full CS1 Steps 1-2 analysis from scratch with exclusive creation."""

    existing_outputs = [name for name in OUTPUT_NAMES if (OUT / name).exists()]
    if existing_outputs:
        raise SystemExit(f"Refusing to overwrite existing output(s): {existing_outputs}")

    # 1. Locate inputs from cs1_cross_encoder_cache_metadata.json and existing 2B conventions.
    meta_path = OUT / "cs1_cross_encoder_cache_metadata.json"
    val_path = OUT / "cs1_cross_encoder_cache_validation.json"
    ckpt_manifest_path = OUT / "cs1_cross_encoder_cache_checkpoints" / "manifest.json"
    for req in (meta_path, val_path, ckpt_manifest_path):
        if not req.is_file():
            raise SystemExit(f"Missing required 2B metadata file: {req}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cand_rel = meta["candidate_features"]["path"].replace("\\", "/")
    cand_path = ROOT / cand_rel
    score_rel = meta["artifacts"]["scores"].replace("\\", "/")
    score_path = ROOT / score_rel
    canon_path = ROOT / "results/baseline_verification/query_level_table.csv"
    train_ids_path = ROOT / "data/scifact/splits/train_query_ids.txt"
    val_ids_path = ROOT / "data/scifact/splits/validation_query_ids.txt"
    train_qrels_path = ROOT / "data/scifact/qrels/train_split.tsv"
    val_qrels_path = ROOT / "data/scifact/qrels/validation.tsv"
    train_rerank_path = ROOT / "results/phase2/development_reranking/train/reranking_results.json"
    val_rerank_path = ROOT / "results/phase2/development_reranking/validation/reranking_results.json"

    for req in (
        cand_path,
        score_path,
        canon_path,
        train_ids_path,
        val_ids_path,
        train_qrels_path,
        val_qrels_path,
        train_rerank_path,
        val_rerank_path,
    ):
        if not req.is_file():
            raise SystemExit(f"Missing required input file: {req}")

    # STEP 0.1 - Hash handling
    expected_cand_sha = meta["candidate_features"]["sha256"]
    cand_raw_sha = sha256_bytes(cand_path, lf_normalize=False)
    cand_lf_sha = sha256_bytes(cand_path, lf_normalize=True)
    if cand_raw_sha == expected_cand_sha:
        cand_hash_match = "raw"
    elif cand_lf_sha == expected_cand_sha:
        cand_hash_match = "lf_normalized"
    else:
        raise SystemExit(
            f"candidate_features.csv SHA-256 mismatch: expected={expected_cand_sha}, raw={cand_raw_sha}, lf={cand_lf_sha}"
        )

    ckpt_manifest = json.loads(ckpt_manifest_path.read_text(encoding="utf-8"))
    has_chunk_refs = any(
        key in ckpt_manifest for key in ("chunks", "chunk_hashes", "chunk_row_counts")
    )
    if has_chunk_refs:
        raise SystemExit("Unexpected per-chunk hash/row-count schema in manifest.json; implement chunk verification.")
    cache_reference_status = "NO RECORDED REFERENCE HASH"
    score_raw_sha = sha256_bytes(score_path, lf_normalize=False)
    score_lf_sha = sha256_bytes(score_path, lf_normalize=True)

    canon_raw_sha = sha256_bytes(canon_path, lf_normalize=False)
    canon_lf_sha = sha256_bytes(canon_path, lf_normalize=True)
    if canon_lf_sha != EXPECTED_CANONICAL_LF_SHA256:
        raise SystemExit(
            f"Canonical table LF-normalized SHA-256 mismatch: got {canon_lf_sha}, expected {EXPECTED_CANONICAL_LF_SHA256}"
        )

    # STEP 0.2 - Data integrity, split mapping, qrels, candidate set parity
    train_ids = {line.strip() for line in train_ids_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    val_ids = {line.strip() for line in val_ids_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    if len(train_ids) != TRAIN_COUNT or len(val_ids) != VALIDATION_COUNT or (train_ids & val_ids):
        raise SystemExit("Development split ID files failed 647/162 disjoint check")
    split_by_query = {**{q: "TRAIN" for q in train_ids}, **{q: "VALIDATION" for q in val_ids}}

    qrels: dict[str, dict[str, float]] = defaultdict(dict)
    for qp in (train_qrels_path, val_qrels_path):
        for r in read_csv(qp, delimiter="\t"):
            if int(r["score"]) > 0:
                qrels[r["query-id"]][r["corpus-id"]] = float(r["score"])
    if len(qrels) != N_QUERIES or set(qrels.keys()) != set(split_by_query.keys()):
        raise SystemExit("Development qrels query IDs do not match 809 split query IDs")
    if sum(len(v) for v in qrels.values()) != QREL_ALL_POSITIVES:
        raise SystemExit(f"Expected {QREL_ALL_POSITIVES} positive qrel pairs, got {sum(len(v) for v in qrels.values())}")

    cand_rows = read_csv(cand_path)
    score_rows = read_csv(score_path)
    if len(cand_rows) != TOTAL_PAIRS or len(score_rows) != TOTAL_PAIRS:
        raise SystemExit(f"Expected {TOTAL_PAIRS} rows in candidate and score files")

    feat_by_pair: dict[tuple[str, str], dict[str, str]] = {}
    for r in cand_rows:
        key = (r["query_id"], r["doc_id"])
        if key in feat_by_pair:
            raise SystemExit(f"Duplicate pair in candidate_features.csv: {key}")
        feat_by_pair[key] = r

    byq_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_pairs: set[tuple[str, str]] = set()
    split_row_counts = {"TRAIN": 0, "VALIDATION": 0}
    for r in score_rows:
        q = r["query_id"]
        d = r["doc_id"]
        key = (q, d)
        if key in seen_pairs:
            raise SystemExit(f"Duplicate (query_id, doc_id) in CE cache: {key}")
        if key not in feat_by_pair:
            raise SystemExit(f"CE cache pair absent from candidate_features.csv: {key}")
        ce_val = float(r["ce_score"])
        if math.isnan(ce_val) or not math.isfinite(ce_val):
            raise SystemExit(f"Non-finite ce_score for {key}: {r['ce_score']}")
        expected_split = split_by_query.get(q)
        if expected_split is None or r["split"] != expected_split:
            raise SystemExit(f"Split mapping mismatch for {key}: got {r['split']}, expected {expected_split}")
        if int(r["rrf_rank"]) != int(feat_by_pair[key]["rrf_rank"]):
            raise SystemExit(f"RRF rank mismatch for {key}")
        split_row_counts[r["split"]] += 1
        seen_pairs.add(key)
        merged = {
            "query_id": q,
            "doc_id": d,
            "split": r["split"],
            "rrf_rank": r["rrf_rank"],
            "ce_score": r["ce_score"],
            "bm25_rank": feat_by_pair[key]["bm25_rank"],
            "dense_rank": feat_by_pair[key]["dense_rank"],
        }
        byq_raw[q].append(merged)

    if seen_pairs != set(feat_by_pair.keys()) or len(seen_pairs) != TOTAL_PAIRS:
        raise SystemExit("CE cache pair set does not exactly equal candidate_features.csv")
    if len(byq_raw) != N_QUERIES or set(byq_raw.keys()) != set(split_by_query.keys()):
        raise SystemExit("CE cache query set does not match 809 development queries")
    if any(len(v) != POOL_SIZE for v in byq_raw.values()):
        raise SystemExit("Not all queries have exactly 100 candidates")

    # Alignment (F3): single canonical query order sorted by int(query_id), and pools sorted by (rrf_rank, doc_id).
    qorder = sorted(byq_raw.keys(), key=lambda x: int(x))
    byq: dict[str, list[dict[str, Any]]] = {}
    byq_ce: dict[str, list[dict[str, Any]]] = {}
    for q in qorder:
        pool_rrf = sorted(byq_raw[q], key=lambda x: (int(x["rrf_rank"]), x["doc_id"]))
        if [int(x["rrf_rank"]) for x in pool_rrf] != list(range(1, POOL_SIZE + 1)):
            raise SystemExit(f"RRF ranks for query {q} are not 1..100")
        pool_ce = ce_sort_pool(pool_rrf)
        for ce_rank, row in enumerate(pool_ce, start=1):
            row["ce_rank"] = str(ce_rank)
        byq[q] = pool_rrf
        byq_ce[q] = pool_ce

    pool_positive_count = sum(
        len(set(qrels[q].keys()) & {r["doc_id"] for r in byq[q]}) for q in qorder
    )
    if pool_positive_count != QREL_POOL_POSITIVES:
        raise SystemExit(f"Expected {QREL_POOL_POSITIVES} positive qrels in pool, got {pool_positive_count}")

    # STEP 0.3 - Parity against saved reranking_results.json for K in {10,20,30,50,100} and full_rerank
    saved_rankings: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for split_path in (train_rerank_path, val_rerank_path):
        blob = json.loads(split_path.read_text(encoding="utf-8"))
        for method_name, method_data in blob["methods"].items():
            for pred in method_data["predictions"]:
                saved_rankings[method_name][pred["query_id"]] = pred["document_ids"]

    simulated_rrf: dict[int, dict[str, list[str]]] = {}
    parity: dict[str, dict[str, Any]] = {}
    for k in KS:
        simulated_rrf[k] = {
            q: [x["doc_id"] for x in ce_top10(byq[q], k)] for q in qorder
        }
        methods_to_check = [f"fixed_prefix_{k}"]
        if k == 100:
            methods_to_check.append("full_rerank")
        for method_name in methods_to_check:
            same = order_diff = set_diff = 0
            bad_queries: list[str] = []
            for q in qorder:
                sim_ids = simulated_rrf[k][q]
                old_ids = saved_rankings[method_name][q]
                if sim_ids == old_ids:
                    same += 1
                elif set(sim_ids) == set(old_ids):
                    order_diff += 1
                    bad_queries.append(q)
                else:
                    set_diff += 1
                    bad_queries.append(q)
            parity[method_name] = {
                "K": k,
                "same_set_and_order": same,
                "same_set_different_order": order_diff,
                "different_set": set_diff,
                "non_exact_queries": bad_queries,
            }
            if same != N_QUERIES:
                raise SystemExit(
                    f"Parity failed for {method_name}: {same}/{N_QUERIES} exact; non-exact queries: {bad_queries}"
                )

    # STEP 0.4 - Recomputed nDCG@10 vs canonical query_level_table.csv
    canonical_rows = {r["query_id"]: r for r in read_csv(canon_path)}
    if set(canonical_rows.keys()) != set(qorder):
        raise SystemExit("Canonical table query IDs do not match 809 development queries")
    canonical_ndcg_check: dict[str, Any] = {"per_query_tol": 1e-9, "mean_tol": 1e-6, "by_K": {}}
    for k in KS:
        max_abs_diff = 0.0
        bad_q: list[str] = []
        vals: list[float] = []
        for q in qorder:
            val = ndcg_at_k(simulated_rrf[k][q], qrels[q], k=10)
            vals.append(val)
            canon_val = float(canonical_rows[q][f"ndcg10_K{k}"])
            diff = abs(val - canon_val)
            if diff > max_abs_diff:
                max_abs_diff = diff
            if diff > 1e-9:
                bad_q.append(q)
        mean_val = statistics.mean(vals)
        mean_diff = abs(mean_val - EXPECTED_CANONICAL_MEANS[k])
        canonical_ndcg_check["by_K"][str(k)] = {
            "observed_mean": mean_val,
            "expected_mean": EXPECTED_CANONICAL_MEANS[k],
            "mean_abs_diff": mean_diff,
            "max_per_query_abs_diff": max_abs_diff,
            "per_query_pass": len(bad_q) == 0,
            "mean_pass": mean_diff <= 1e-6,
            "failed_queries": bad_q,
        }
        if bad_q or mean_diff > 1e-6:
            raise SystemExit(f"Canonical nDCG check failed at K={k}: bad_q={bad_q}, mean_diff={mean_diff}")

    # STEP 0.5 - Boundary gap report (rank 10 vs rank 11 CE score in full pool)
    gaps: list[float] = []
    below_1e4_queries: list[str] = []
    below_1e3_queries: list[str] = []
    top11_exact_tie_queries: list[str] = []
    for q in qorder:
        pool_ce = byq_ce[q]
        gap = float(pool_ce[9]["ce_score"]) - float(pool_ce[10]["ce_score"])
        gaps.append(gap)
        if gap < 1e-4:
            below_1e4_queries.append(q)
        if gap < 1e-3:
            below_1e3_queries.append(q)
        top11_scores = [float(pool_ce[i]["ce_score"]) for i in range(11)]
        if len(set(top11_scores)) < 11:
            top11_exact_tie_queries.append(q)
    gaps_sorted = sorted(gaps)
    boundary_report = {
        "n_queries": len(gaps_sorted),
        "min_gap": gaps_sorted[0],
        "p05_gap": percentile_from_sorted(gaps_sorted, 5),
        "q1_gap": percentile_from_sorted(gaps_sorted, 25),
        "median_gap": percentile_from_sorted(gaps_sorted, 50),
        "q3_gap": percentile_from_sorted(gaps_sorted, 75),
        "p95_gap": percentile_from_sorted(gaps_sorted, 95),
        "max_gap": gaps_sorted[-1],
        "mean_gap": statistics.mean(gaps_sorted),
        "below_1e4": len(below_1e4_queries),
        "below_1e4_queries": below_1e4_queries,
        "below_1e3": len(below_1e3_queries),
        "below_1e3_queries": below_1e3_queries,
        "top11_exact_tie_queries": len(top11_exact_tie_queries),
        "top11_exact_tie_query_ids": top11_exact_tie_queries,
    }

    # Pre-verify Step 2 metric convention and DP before using real data for Step 2.
    # Convention check against src/evaluation/retrieval_metrics.ndcg_at_k on 100 random examples.
    conv_rng = random.Random(SEED)
    convention_ok = True
    for idx in range(100):
        pool_sz = 10 if idx % 2 == 0 else 15
        gains_map = {str(i): float(conv_rng.randint(0, 3)) for i in range(pool_sz)}
        ranked_list = [str(i) for i in range(10)]
        dcg = sum(gains_map[doc] / math.log2(rank + 2) for rank, doc in enumerate(ranked_list))
        ideal = sum(g / math.log2(rank + 2) for rank, g in enumerate(sorted(gains_map.values(), reverse=True)[:10]))
        expected_ndcg = dcg / ideal if ideal else 0.0
        observed_ndcg = ndcg_at_k(ranked_list, gains_map, k=10)
        if abs(observed_ndcg - expected_ndcg) > 1e-12:
            convention_ok = False
            break
    if not convention_ok:
        raise SystemExit("Metric convention check failed against src.evaluation.retrieval_metrics.ndcg_at_k")

    # DP brute-force synthetic verification (n=3: 200 pools, n=4: 50 pools; binary + graded).
    dp_rng = random.Random(SEED)
    dp_disagreements: list[dict[str, Any]] = []
    dp_verification = {"n3_pools": 0, "n4_pools": 0, "disagreements": 0, "passed": True, "first_5_disagreements": []}
    for n_val, pool_count in ((3, 200), (4, 50)):
        for z in range(pool_count):
            size = dp_rng.randint(8, 10)
            rows_syn = [(i, str(i)) for i in range(size)]
            graded = (z % 2 == 0)
            gains_syn = {
                str(i): float(dp_rng.randint(0, 3) if graded else dp_rng.randint(0, 1))
                for i in range(size)
            }
            k_syn = dp_rng.randint(n_val, 6)
            dp_val = oracle_dcg([gains_syn[str(i)] for i in range(size)], k_syn, n_val)
            bf_val = brute_dcg(rows_syn, k_syn, gains_syn, n_val)
            dp_verification[f"n{n_val}_pools"] += 1
            if abs(dp_val - bf_val) > 1e-12:
                dp_verification["disagreements"] += 1
                dp_verification["passed"] = False
                if len(dp_disagreements) < 5:
                    dp_disagreements.append(
                        {
                            "n": n_val,
                            "K": k_syn,
                            "relevances_in_ce_order": [gains_syn[str(i)] for i in range(size)],
                            "dp_value": dp_val,
                            "bruteforce_value": bf_val,
                        }
                    )
    dp_verification["first_5_disagreements"] = dp_disagreements
    if not dp_verification["passed"]:
        raise SystemExit(f"DP synthetic verification failed: {json.dumps(dp_disagreements)}")

    # STEP 1 (A) - Relevance-label promotion analysis
    base_t10 = {q: set(simulated_rrf[10][q]) for q in qorder}
    baseline_metrics_by_q: dict[str, dict[str, float]] = {
        "ndcg": {q: ndcg_at_k(simulated_rrf[10][q], qrels[q], k=10) for q in qorder},
        "recall": {q: recall_at_k(simulated_rrf[10][q], qrels[q], k=10) for q in qorder},
        "mrr": {q: mrr_at_k(simulated_rrf[10][q], qrels[q], k=10) for q in qorder},
    }

    promo_by_query_rows: list[dict[str, Any]] = []
    promo_summary_rows: list[dict[str, Any]] = []
    for k in KS:
        counters = {key: 0 for key in PROMOTION_COUNTER_KEYS}
        metrics_by_q: dict[str, dict[str, float]] = {"ndcg": {}, "recall": {}, "mrr": {}}
        for q in qorder:
            rs = byq[q]
            t_k = set(simulated_rrf[k][q])
            b_10 = base_t10[q]
            rel = set(qrels[q].keys())
            in_prefix_k = {r["doc_id"] for r in rs[:k]}
            outside = (rel - b_10) & in_prefix_k
            promoted = outside & t_k
            lost = (rel & b_10) - t_k
            retained = (rel & b_10) & t_k
            net = len(promoted) - len(lost)
            nonrel_enter = len((t_k - b_10) - rel)
            nonrel_disp = len((b_10 - t_k) - rel)

            promo_by_query_rows.append(
                {
                    "query_id": q,
                    "K": k,
                    "outside": len(outside),
                    "promoted": len(promoted),
                    "lost": len(lost),
                    "retained": len(retained),
                    "net": net,
                    "nonrelevant_entering": nonrel_enter,
                    "nonrelevant_displaced": nonrel_disp,
                    "qrel_denominator_all": QREL_ALL_POSITIVES,
                    "qrel_denominator_in_pool": QREL_POOL_POSITIVES,
                }
            )
            counters["outside"] += len(outside)
            counters["promoted"] += len(promoted)
            counters["lost"] += len(lost)
            counters["retained"] += len(retained)
            counters["net"] += net
            counters["nonrelevant_entering"] += nonrel_enter
            counters["nonrelevant_displaced"] += nonrel_disp
            if net > 0:
                counters["netpos"] += 1
            elif net < 0:
                counters["netneg"] += 1
            else:
                counters["netzero"] += 1

            metrics_by_q["ndcg"][q] = ndcg_at_k(simulated_rrf[k][q], qrels[q], k=10)
            metrics_by_q["recall"][q] = recall_at_k(simulated_rrf[k][q], qrels[q], k=10)
            metrics_by_q["mrr"][q] = mrr_at_k(simulated_rrf[k][q], qrels[q], k=10)

        stage05_val = ""
        if k in STAGE05_EXPECTED:
            exp_tuple = STAGE05_EXPECTED[k]
            obs_tuple = (counters["outside"], counters["promoted"], counters["lost"], counters["net"])
            stage05_val = json.dumps(
                {"expected": list(exp_tuple), "observed": list(obs_tuple), "exact_match": obs_tuple == exp_tuple}
            )

        summary_row: dict[str, Any] = {
            "K": k,
            **counters,
            "promoted_rate_of_outside": counters["promoted"] / counters["outside"] if counters["outside"] else 0.0,
            "promoted_rate_all919": counters["promoted"] / QREL_ALL_POSITIVES,
            "promoted_rate_pool875": counters["promoted"] / QREL_POOL_POSITIVES,
            "lost_rate_all919": counters["lost"] / QREL_ALL_POSITIVES,
            "lost_rate_pool875": counters["lost"] / QREL_POOL_POSITIVES,
            "net_rate_all919": counters["net"] / QREL_ALL_POSITIVES,
            "net_rate_pool875": counters["net"] / QREL_POOL_POSITIVES,
        }
        for mname in ("ndcg", "recall", "mrr"):
            summary_row[f"mean_{mname}"] = statistics.mean(metrics_by_q[mname][q] for q in qorder)
            summary_row[f"{mname}_diff_vs_K10_ci95"] = json.dumps(
                list(boot_paired(metrics_by_q[mname], baseline_metrics_by_q[mname], qorder))
            )
        summary_row["stage05_check"] = stage05_val
        promo_summary_rows.append(summary_row)

    # STEP 1 (B) - Teacher-label recall of prefix-K
    teacher_top10 = {q: set(simulated_rrf[100][q]) for q in qorder}
    teacher_recall_rows: list[dict[str, Any]] = []
    for method in ("RRF", "BM25", "Dense", "Random"):
        for k in KS:
            draw_recalls: list[float] = []
            draw_hits: list[float] = []
            n_draws = RANDOM_DRAWS if method == "Random" else 1
            for rep in range(n_draws):
                rng = random.Random(SEED + rep)
                per_q_recall: list[float] = []
                per_q_hits: list[int] = []
                for q in qorder:
                    rs = byq[q]
                    if method == "RRF":
                        sub = rs[:k]
                    elif method == "BM25":
                        sub = retriever_prefix(rs, "bm25_rank", k)
                    elif method == "Dense":
                        sub = retriever_prefix(rs, "dense_rank", k)
                    else:
                        sub = rng.sample(rs, k)
                    hits = len({z["doc_id"] for z in sub} & teacher_top10[q])
                    per_q_hits.append(hits)
                    per_q_recall.append(hits / 10.0)
                draw_recalls.append(statistics.mean(per_q_recall))
                draw_hits.append(statistics.mean(per_q_hits))
            teacher_recall_rows.append(
                {
                    "method": method,
                    "K": k,
                    "teacher_recall_mean": statistics.mean(draw_recalls),
                    "teacher_hits_out_of_10_mean": statistics.mean(draw_hits),
                    "draw_std": statistics.pstdev(draw_recalls) if len(draw_recalls) > 1 else 0.0,
                    "draws": len(draw_recalls),
                }
            )

    # STEP 1 Candidate characteristics (descriptive only, K in {20, 30, 100})
    char_rows: list[dict[str, Any]] = []
    for k in (20, 30, 100):
        for group in ("relevant_promoted", "relevant_displaced", "other_outside_prefix10"):
            selected_candidates: list[dict[str, Any]] = []
            for q in qorder:
                rs = byq[q]
                b_10 = base_t10[q]
                t_k = set(simulated_rrf[k][q])
                rel = set(qrels[q].keys())
                if group == "relevant_promoted":
                    target_ids = (rel - b_10) & t_k
                elif group == "relevant_displaced":
                    target_ids = (rel & b_10) - t_k
                else:
                    target_ids = {r["doc_id"] for r in rs if int(r["rrf_rank"]) > 10} - rel
                selected_candidates.extend(r for r in rs if r["doc_id"] in target_ids)

            n_group = len(selected_candidates)
            for feat_name in ("rrf_rank", "bm25_rank", "dense_rank", "ce_rank"):
                nums = [float(r[feat_name]) for r in selected_candidates if r[feat_name].strip() != ""]
                missing_cnt = sum(1 for r in selected_candidates if r[feat_name].strip() == "")
                med, q1, q3, iqr = quantile_stats(nums)
                char_rows.append(
                    {
                        "K": k,
                        "group": group,
                        "feature": feat_name,
                        "n": n_group,
                        "n_non_missing": len(nums),
                        "median": med,
                        "q1": q1,
                        "q3": q3,
                        "iqr": iqr,
                        "missing_share": missing_cnt / n_group if n_group else 0.0,
                    }
                )

    # STEP 2 - Oracle headroom and preliminary MDE
    full_ndcg_by_q = {q: ndcg_at_k(simulated_rrf[100][q], qrels[q], k=10) for q in qorder}
    full_recall_by_q = {q: recall_at_k(simulated_rrf[100][q], qrels[q], k=10) for q in qorder}
    full_mrr_by_q = {q: mrr_at_k(simulated_rrf[100][q], qrels[q], k=10) for q in qorder}

    oracle_by_query_rows: list[dict[str, Any]] = []
    headroom_rows: list[dict[str, Any]] = []
    oracle_ndcg_by_k: dict[int, dict[str, float]] = {}
    rrf_ndcg_by_k: dict[int, dict[str, float]] = {}
    full_ndcg_const = full_ndcg_by_q

    for k in KS:
        oq_ndcg: dict[str, float] = {}
        oq_recall: dict[str, float] = {}
        oq_mrr: dict[str, float] = {}

        rrf_ndcg: dict[str, float] = {}
        rrf_recall: dict[str, float] = {}
        rrf_mrr: dict[str, float] = {}

        bm25_ndcg: dict[str, float] = {}
        bm25_recall: dict[str, float] = {}
        bm25_mrr: dict[str, float] = {}

        dense_ndcg: dict[str, float] = {}
        dense_recall: dict[str, float] = {}
        dense_mrr: dict[str, float] = {}

        rand_ndcg_accum: dict[str, list[float]] = {q: [] for q in qorder}
        rand_recall_accum: dict[str, list[float]] = {q: [] for q in qorder}
        rand_mrr_accum: dict[str, list[float]] = {q: [] for q in qorder}

        for rep in range(RANDOM_DRAWS):
            rng = random.Random(SEED + rep)
            for q in qorder:
                sub = rng.sample(byq[q], k)
                top10_ids = [r["doc_id"] for r in ce_top10(sub, k)]
                rand_ndcg_accum[q].append(ndcg_at_k(top10_ids, qrels[q], k=10))
                rand_recall_accum[q].append(recall_at_k(top10_ids, qrels[q], k=10))
                rand_mrr_accum[q].append(mrr_at_k(top10_ids, qrels[q], k=10))

        rand_ndcg = {q: statistics.mean(rand_ndcg_accum[q]) for q in qorder}
        rand_recall = {q: statistics.mean(rand_recall_accum[q]) for q in qorder}
        rand_mrr = {q: statistics.mean(rand_mrr_accum[q]) for q in qorder}

        for q in qorder:
            oq_v, oq_top10 = oracle_dp_with_topn(byq_ce[q], k, qrels[q], n=10)
            oq_ndcg[q] = oq_v
            oq_recall[q] = recall_at_k(oq_top10, qrels[q], k=10)
            oq_mrr[q] = mrr_at_k(oq_top10, qrels[q], k=10)

            rrf_top10 = simulated_rrf[k][q]
            rrf_ndcg[q] = ndcg_at_k(rrf_top10, qrels[q], k=10)
            rrf_recall[q] = recall_at_k(rrf_top10, qrels[q], k=10)
            rrf_mrr[q] = mrr_at_k(rrf_top10, qrels[q], k=10)

            bm25_top10 = [r["doc_id"] for r in ce_top10(retriever_prefix(byq[q], "bm25_rank", k), k)]
            bm25_ndcg[q] = ndcg_at_k(bm25_top10, qrels[q], k=10)
            bm25_recall[q] = recall_at_k(bm25_top10, qrels[q], k=10)
            bm25_mrr[q] = mrr_at_k(bm25_top10, qrels[q], k=10)

            dense_top10 = [r["doc_id"] for r in ce_top10(retriever_prefix(byq[q], "dense_rank", k), k)]
            dense_ndcg[q] = ndcg_at_k(dense_top10, qrels[q], k=10)
            dense_recall[q] = recall_at_k(dense_top10, qrels[q], k=10)
            dense_mrr[q] = mrr_at_k(dense_top10, qrels[q], k=10)

            oracle_by_query_rows.append(
                {
                    "query_id": q,
                    "K": k,
                    "oracle_qrels_ndcg10": oq_ndcg[q],
                    "oracle_qrels_recall10": oq_recall[q],
                    "oracle_qrels_mrr10": oq_mrr[q],
                    "rrf_ndcg10": rrf_ndcg[q],
                    "bm25_ndcg10": bm25_ndcg[q],
                    "dense_ndcg10": dense_ndcg[q],
                    "random_mean_ndcg10": rand_ndcg[q],
                    "full_ndcg10": full_ndcg_by_q[q],
                    "oracle_teacher_ndcg10": full_ndcg_by_q[q],
                    "oracle_qrels_minus_rrf_ndcg10": oq_ndcg[q] - rrf_ndcg[q],
                    "oracle_teacher_minus_rrf_ndcg10": full_ndcg_by_q[q] - rrf_ndcg[q],
                    "oracle_qrels_minus_full_ndcg10": oq_ndcg[q] - full_ndcg_by_q[q],
                }
            )

        oracle_ndcg_by_k[k] = oq_ndcg
        rrf_ndcg_by_k[k] = rrf_ndcg

        # Real-data invariants (per query)
        if k == 100 and any(abs(oq_ndcg[q] - full_ndcg_by_q[q]) > 1e-12 for q in qorder):
            raise SystemExit("Invariant failed: Oracle-Qrels(100) != Full Rerank nDCG@10")
        if any(oq_ndcg[q] + 1e-12 < max(full_ndcg_by_q[q], rrf_ndcg[q]) for q in qorder):
            raise SystemExit(f"Invariant failed at K={k}: Oracle-Qrels(K) < max(Full, RRF prefix-K)")

        ci_oq_rrf = boot_paired(oq_ndcg, rrf_ndcg, qorder)
        ci_ot_rrf = boot_paired(full_ndcg_by_q, rrf_ndcg, qorder)
        ci_oq_full = boot_paired(oq_ndcg, full_ndcg_by_q, qorder)

        headroom_rows.append(
            {
                "K": k,
                "rrf_mean_ndcg10": statistics.mean(rrf_ndcg[q] for q in qorder),
                "rrf_mean_recall10": statistics.mean(rrf_recall[q] for q in qorder),
                "rrf_mean_mrr10": statistics.mean(rrf_mrr[q] for q in qorder),
                "bm25_mean_ndcg10": statistics.mean(bm25_ndcg[q] for q in qorder),
                "bm25_mean_recall10": statistics.mean(bm25_recall[q] for q in qorder),
                "bm25_mean_mrr10": statistics.mean(bm25_mrr[q] for q in qorder),
                "dense_mean_ndcg10": statistics.mean(dense_ndcg[q] for q in qorder),
                "dense_mean_recall10": statistics.mean(dense_recall[q] for q in qorder),
                "dense_mean_mrr10": statistics.mean(dense_mrr[q] for q in qorder),
                "random_mean_ndcg10": statistics.mean(rand_ndcg[q] for q in qorder),
                "random_mean_recall10": statistics.mean(rand_recall[q] for q in qorder),
                "random_mean_mrr10": statistics.mean(rand_mrr[q] for q in qorder),
                "random_draws": RANDOM_DRAWS,
                "oracle_qrels_mean_ndcg10": statistics.mean(oq_ndcg[q] for q in qorder),
                "oracle_qrels_mean_recall10": statistics.mean(oq_recall[q] for q in qorder),
                "oracle_qrels_mean_mrr10": statistics.mean(oq_mrr[q] for q in qorder),
                "oracle_teacher_mean_ndcg10": statistics.mean(full_ndcg_by_q[q] for q in qorder),
                "oracle_teacher_mean_recall10": statistics.mean(full_recall_by_q[q] for q in qorder),
                "oracle_teacher_mean_mrr10": statistics.mean(full_mrr_by_q[q] for q in qorder),
                "full_mean_ndcg10": statistics.mean(full_ndcg_by_q[q] for q in qorder),
                "full_mean_recall10": statistics.mean(full_recall_by_q[q] for q in qorder),
                "full_mean_mrr10": statistics.mean(full_mrr_by_q[q] for q in qorder),
                "oracle_qrels_minus_rrf_ndcg10": ci_oq_rrf[0],
                "oracle_qrels_minus_rrf_ci95": json.dumps(list(ci_oq_rrf)),
                "positive_oracle_qrels_minus_rrf_queries": sum(
                    1 for q in qorder if oq_ndcg[q] - rrf_ndcg[q] > 1e-12
                ),
                "oracle_teacher_minus_rrf_ndcg10": ci_ot_rrf[0],
                "oracle_teacher_minus_rrf_ci95": json.dumps(list(ci_ot_rrf)),
                "positive_oracle_teacher_minus_rrf_queries": sum(
                    1 for q in qorder if full_ndcg_by_q[q] - rrf_ndcg[q] > 1e-12
                ),
                "oracle_qrels_minus_full_ndcg10": ci_oq_full[0],
                "oracle_qrels_minus_full_ci95": json.dumps(list(ci_oq_full)),
                "positive_oracle_qrels_minus_full_queries": sum(
                    1 for q in qorder if oq_ndcg[q] - full_ndcg_by_q[q] > 1e-12
                ),
            }
        )

    # Monotonic non-increasing invariant across K in {10, 20, 30, 50, 100}
    max_monotonic_violation = 0.0
    for q in qorder:
        seq = [oracle_ndcg_by_k[k][q] for k in KS]
        for i in range(len(seq) - 1):
            viol = seq[i + 1] - seq[i]
            if viol > max_monotonic_violation:
                max_monotonic_violation = viol
            if viol > 1e-12:
                raise SystemExit(f"Invariant failed for query {q}: Oracle-Qrels not non-increasing across K")

    invariants_report = {
        "oracle_100_equals_full_max_abs_diff": max(
            abs(oracle_ndcg_by_k[100][q] - full_ndcg_by_q[q]) for q in qorder
        ),
        "oracle_ge_max_full_rrf_min_margin": min(
            oracle_ndcg_by_k[k][q] - max(full_ndcg_by_q[q], rrf_ndcg_by_k[k][q])
            for k in KS
            for q in qorder
        ),
        "oracle_non_increasing_max_increase": max_monotonic_violation,
        "passed": True,
    }

    # Preliminary MDE (preliminary, NOT official, NOT a threshold)
    mde_rows = compute_mde_rows(oracle_ndcg_by_k, rrf_ndcg_by_k, full_ndcg_const, qorder)

    # Build parity JSON and Markdown report in memory
    checks_payload = {
        "hashes": {
            "candidate_features": {
                "path": str(cand_path),
                "expected_sha256": expected_cand_sha,
                "raw_sha256": cand_raw_sha,
                "lf_normalized_sha256": cand_lf_sha,
                "match": cand_hash_match,
            },
            "ce_scores_cache": {
                "path": str(score_path),
                "reference_status": cache_reference_status,
                "checkpoint_manifest_has_chunk_hashes_or_counts": has_chunk_refs,
                "raw_sha256_observed_not_verified_against_reference": score_raw_sha,
                "lf_normalized_sha256_observed_not_verified_against_reference": score_lf_sha,
            },
            "canonical_table": {
                "path": str(canon_path),
                "raw_sha256": canon_raw_sha,
                "lf_normalized_sha256": canon_lf_sha,
                "expected_lf_sha256": EXPECTED_CANONICAL_LF_SHA256,
                "pass": True,
            },
        },
        "integrity": {
            "rows": len(score_rows),
            "unique_queries": len(byq),
            "pool_size": POOL_SIZE,
            "unique_pairs": len(seen_pairs),
            "split_row_counts": split_row_counts,
            "train_queries": len(train_ids),
            "validation_queries": len(val_ids),
            "qrel_positive_pairs_all": QREL_ALL_POSITIVES,
            "qrel_positive_pairs_in_pool": pool_positive_count,
            "query_order_convention": "sorted by int(query_id)",
        },
        "parity": parity,
        "canonical_ndcg_check": canonical_ndcg_check,
        "boundary": boundary_report,
        "dp_bruteforce": dp_verification,
        "metric_convention_passed": convention_ok,
        "invariants": invariants_report,
    }
    checks_text = json.dumps(checks_payload, indent=2) + "\n"

    report_text = build_report(
        cand_hash_match=cand_hash_match,
        expected_cand_sha=expected_cand_sha,
        cache_reference_status=cache_reference_status,
        score_raw_sha=score_raw_sha,
        score_lf_sha=score_lf_sha,
        canon_raw_sha=canon_raw_sha,
        boundary_report=boundary_report,
        dp_verification=dp_verification,
        promo_summary_rows=promo_summary_rows,
        teacher_recall_rows=teacher_recall_rows,
        headroom_rows=headroom_rows,
        mde_rows=mde_rows,
    )

    # PREFLIGHT: validate every CSV table schema & row consistency before writing ANY file.
    csv_specs = [
        ("cs1_promotion_summary.csv", promo_summary_rows),
        ("cs1_promotion_by_query.csv", promo_by_query_rows),
        ("cs1_teacher_recall.csv", teacher_recall_rows),
        ("cs1_candidate_characteristics.csv", char_rows),
        ("cs1_oracle_headroom.csv", headroom_rows),
        ("cs1_oracle_by_query.csv", oracle_by_query_rows),
        ("cs1_preliminary_mde.csv", mde_rows),
    ]
    validated_csvs: list[tuple[str, list[dict[str, Any]], list[str]]] = []
    for fname, rows in csv_specs:
        fnames = validate_csv_table(fname, rows)
        validated_csvs.append((fname, rows, fnames))

    # Exclusive creation writes (only after preflight passes completely)
    for fname, rows, fnames in validated_csvs:
        write_csv_exclusive(OUT / fname, rows, fnames)
    write_text_exclusive(OUT / "cs1_analysis_parity_checks.json", checks_text)
    write_text_exclusive(OUT / "cs1_analysis_report.md", report_text)

    # Compute head_after, git_dirty_after and SHA-256 of ALL final outputs + edited script, then write manifest exclusively
    head_after = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    worktree_after = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
    input_paths_for_hash = {
        "candidate_features": cand_path,
        "ce_scores_cache": score_path,
        "canonical_table": canon_path,
        "cs1_stage1_metadata": meta_path,
        "cs1_stage1_validation": val_path,
        "cs1_stage1_checkpoint_manifest": ckpt_manifest_path,
        "train_query_ids": train_ids_path,
        "validation_query_ids": val_ids_path,
        "train_qrels": train_qrels_path,
        "validation_qrels": val_qrels_path,
        "train_reranking_results": train_rerank_path,
        "validation_reranking_results": val_rerank_path,
    }
    input_hashes: dict[str, Any] = {}
    for label, p in input_paths_for_hash.items():
        if label == "ce_scores_cache":
            input_hashes[label] = {
                "path": str(p),
                "reference_status": cache_reference_status,
                "raw_sha256_observed_not_verified_against_reference": score_raw_sha,
                "lf_normalized_sha256_observed_not_verified_against_reference": score_lf_sha,
            }
        elif label == "candidate_features":
            input_hashes[label] = {
                "path": str(p),
                "expected_sha256": expected_cand_sha,
                "raw_sha256": cand_raw_sha,
                "lf_normalized_sha256": cand_lf_sha,
                "match": cand_hash_match,
            }
        elif label == "canonical_table":
            input_hashes[label] = {
                "path": str(p),
                "expected_lf_sha256": EXPECTED_CANONICAL_LF_SHA256,
                "raw_sha256": canon_raw_sha,
                "lf_normalized_sha256": canon_lf_sha,
                "match": "lf_normalized",
            }
        else:
            input_hashes[label] = {
                "path": str(p),
                "raw_sha256": sha256_bytes(p, lf_normalize=False),
                "lf_normalized_sha256": sha256_bytes(p, lf_normalize=True),
            }

    final_output_files = [name for name in OUTPUT_NAMES if name != "cs1_analysis_manifest.json"] + ["cs1_analysis.py"]
    manifest_base = {
        "mode": "full",
        "inputs": {k: str(v) for k, v in input_paths_for_hash.items()},
        "hashes": input_hashes,
        "candidate_features_hash_match": cand_hash_match,
        "canonical_table_raw_sha256": canon_raw_sha,
        "canonical_table_lf_sha256": canon_lf_sha,
        "ce_cache_reference_status": cache_reference_status,
        "script_sha256": sha256_bytes(OUT / "cs1_analysis.py", lf_normalize=False),
        "seeds": {"bootstrap": SEED, "random": SEED, "dp_verification": SEED, "convention_check": SEED},
        "K_grid": list(KS),
        "tie_break": "ce_score desc, rrf_rank asc, doc_id asc",
        "query_order": "sorted by int(query_id)",
        "head_before": head_before,
        "pre_existing_worktree_changes": worktree_before,
        "git_dirty_before": bool(worktree_before),
        "outputs": {
            name: sha256_bytes(OUT / name, lf_normalize=False)
            for name in final_output_files
        },
    }
    return manifest_base, 0


def run_postprocess_only(
    head_before: str,
    worktree_before: list[str],
    backup_dir: Path | None,
) -> tuple[dict[str, Any], int]:
    """Safely update only MDE, report, and manifest from verified existing outputs."""
    manifest_path = OUT / "cs1_analysis_manifest.json"
    checks_path = OUT / "cs1_analysis_parity_checks.json"
    if not manifest_path.is_file() or not checks_path.is_file():
        raise SystemExit("Existing manifest or parity checks JSON missing for postprocess-only mode")

    prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks_payload = json.loads(checks_path.read_text(encoding="utf-8"))

    # 1. Verify hashes of all preserved valid outputs against prior manifest before doing anything.
    preserved_outputs = [
        "cs1_promotion_summary.csv",
        "cs1_promotion_by_query.csv",
        "cs1_teacher_recall.csv",
        "cs1_candidate_characteristics.csv",
        "cs1_oracle_headroom.csv",
        "cs1_oracle_by_query.csv",
        "cs1_analysis_parity_checks.json",
    ]
    prior_hashes = prior_manifest.get("outputs", {})
    for name in preserved_outputs + ["cs1_preliminary_mde.csv", "cs1_analysis_report.md"]:
        p = OUT / name
        if not p.is_file():
            raise SystemExit(f"Expected existing output missing: {p}")
        observed = sha256_bytes(p, lf_normalize=False)
        expected = prior_hashes.get(name)
        if expected and observed != expected:
            raise SystemExit(f"Hash mismatch for existing output {name}: observed={observed}, manifest={expected}")

    # 2. Load verified existing CSVs and re-check alignment & K=100 invariants.
    promo_summary_rows = read_csv(OUT / "cs1_promotion_summary.csv")
    teacher_recall_rows = read_csv(OUT / "cs1_teacher_recall.csv")
    headroom_rows = read_csv(OUT / "cs1_oracle_headroom.csv")
    oracle_by_query_rows = read_csv(OUT / "cs1_oracle_by_query.csv")
    prior_mde_rows = read_csv(OUT / "cs1_preliminary_mde.csv")

    qorder = sorted({r["query_id"] for r in oracle_by_query_rows}, key=lambda x: int(x))
    if len(qorder) != N_QUERIES or len(oracle_by_query_rows) != N_QUERIES * len(KS):
        raise SystemExit("oracle_by_query rows/queries mismatch")

    oracle_ndcg_by_k: dict[int, dict[str, float]] = {k: {} for k in KS}
    rrf_ndcg_by_k: dict[int, dict[str, float]] = {k: {} for k in KS}
    full_ndcg_by_q: dict[str, float] = {}
    for row in oracle_by_query_rows:
        k = int(row["K"])
        q = row["query_id"]
        oracle_ndcg_by_k[k][q] = float(row["oracle_qrels_ndcg10"])
        rrf_ndcg_by_k[k][q] = float(row["rrf_ndcg10"])
        if k == 100:
            full_ndcg_by_q[q] = float(row["full_ndcg10"])

    # Enforce canonical qorder insertion order for all paired dicts
    oracle_ndcg_by_k = {k: {q: oracle_ndcg_by_k[k][q] for q in qorder} for k in KS}
    rrf_ndcg_by_k = {k: {q: rrf_ndcg_by_k[k][q] for q in qorder} for k in KS}
    full_ndcg_const = {q: full_ndcg_by_q[q] for q in qorder}

    # Check K=100 invariant on loaded per-query data
    max_k100_diff = max(abs(oracle_ndcg_by_k[100][q] - rrf_ndcg_by_k[100][q]) for q in qorder)
    if max_k100_diff > MDE_ZERO_TOL:
        raise SystemExit(f"K=100 OracleQrels-RRF invariant violated: max diff={max_k100_diff}")

    # 3. Recompute MDE rows and verify all non-tolerance rows match prior MDE identically.
    mde_rows = compute_mde_rows(oracle_ndcg_by_k, rrf_ndcg_by_k, full_ndcg_const, qorder)
    mde_fieldnames = validate_csv_table("cs1_preliminary_mde.csv", mde_rows)

    prior_mde_map = {(int(r["K"]), r["comparison"]): r for r in prior_mde_rows}
    for row in mde_rows:
        key = (int(row["K"]), row["comparison"])
        prev = prior_mde_map[key]
        if key == (100, "OracleQrels-RRF"):
            if row["mean_difference"] != 0.0 or row["sd_difference_ddof1"] != 0.0 or row["preliminary_mde"] != 0.0 or row["headroom_to_mde_ratio"] != "N/A":
                raise SystemExit(f"MDE K=100 normalization check failed: {row}")
        elif key in ((10, "RRF-RRF10"), (100, "Full-RRF")):
            if row["mean_difference"] != 0.0 or row["sd_difference_ddof1"] != 0.0 or row["preliminary_mde"] != 0.0 or row["headroom_to_mde_ratio"] != "N/A":
                raise SystemExit(f"MDE zero-diff N/A check failed for {key}: {row}")
        else:
            for col in ("mean_difference", "sd_difference_ddof1", "preliminary_mde", "headroom_to_mde_ratio"):
                if abs(float(row[col]) - float(prev[col])) > 1e-12:
                    raise SystemExit(f"Unexpected MDE drift for {key} col={col}: {row[col]} vs {prev[col]}")

    # 4. Build updated report in memory and verify required sections & clarifications.
    report_text = build_report(
        cand_hash_match=checks_payload["hashes"]["candidate_features"]["match"],
        expected_cand_sha=checks_payload["hashes"]["candidate_features"]["expected_sha256"],
        cache_reference_status=checks_payload["hashes"]["ce_scores_cache"]["reference_status"],
        score_raw_sha=checks_payload["hashes"]["ce_scores_cache"]["raw_sha256_observed_not_verified_against_reference"],
        score_lf_sha=checks_payload["hashes"]["ce_scores_cache"]["lf_normalized_sha256_observed_not_verified_against_reference"],
        canon_raw_sha=checks_payload["hashes"]["canonical_table"]["raw_sha256"],
        boundary_report=checks_payload["boundary"],
        dp_verification=checks_payload["dp_bruteforce"],
        promo_summary_rows=promo_summary_rows,
        teacher_recall_rows=teacher_recall_rows,
        headroom_rows=headroom_rows,
        mde_rows=mde_rows,
    )
    for required_phrase in (
        "one reconstructed nDCG-optimal solution",
        "multiple tied nDCG-optimal solutions may exist",
        "other_outside_prefix10",
        "PROPOSED, to be confirmed by the group, evaluated by the group and not by this script:",
        "| 100 | OracleQrels-RRF | +0.000000 | 0.000000 | 0.000000 | N/A |",
    ):
        if required_phrase not in report_text:
            raise SystemExit(f"Report validation failed: missing {required_phrase!r}")

    # 5. Backup the 3 files being replaced (outside repo in backup_dir if given) and stage replacements before overwriting.
    targets_to_replace = ("cs1_preliminary_mde.csv", "cs1_analysis_report.md", "cs1_analysis_manifest.json")
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        for name in targets_to_replace:
            shutil.copy2(OUT / name, backup_dir / f"{name}.bak")
        stage_mde = backup_dir / "cs1_preliminary_mde.csv.staged"
        stage_rep = backup_dir / "cs1_analysis_report.md.staged"
        if stage_mde.exists():
            stage_mde.unlink()
        if stage_rep.exists():
            stage_rep.unlink()
        write_csv_exclusive(stage_mde, mde_rows, mde_fieldnames)
        write_text_exclusive(stage_rep, report_text)
        # Validate staged files before replacing originals
        if len(read_csv(stage_mde)) != len(mde_rows):
            raise SystemExit("Staged MDE CSV validation failed")
        if stage_rep.read_text(encoding="utf-8") != report_text:
            raise SystemExit("Staged report validation failed")
        shutil.copy2(stage_mde, OUT / "cs1_preliminary_mde.csv")
        shutil.copy2(stage_rep, OUT / "cs1_analysis_report.md")
    else:
        with (OUT / "cs1_preliminary_mde.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=mde_fieldnames)
            writer.writeheader()
            writer.writerows(mde_rows)
        (OUT / "cs1_analysis_report.md").write_text(report_text, encoding="utf-8", newline="\n")

    # 6. Re-verify preserved outputs remain byte-identical and update manifest with head_after and real in-process return code.
    for name in preserved_outputs:
        if sha256_bytes(OUT / name, lf_normalize=False) != prior_hashes[name]:
            raise SystemExit(f"Preserved output {name} changed unexpectedly")

    head_after = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    worktree_after = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
    final_output_files = [name for name in OUTPUT_NAMES if name != "cs1_analysis_manifest.json"] + ["cs1_analysis.py"]
    manifest_base = {
        "mode": "postprocess_only",
        "inputs": prior_manifest["inputs"],
        "hashes": prior_manifest["hashes"],
        "candidate_features_hash_match": prior_manifest["candidate_features_hash_match"],
        "canonical_table_raw_sha256": prior_manifest["canonical_table_raw_sha256"],
        "canonical_table_lf_sha256": prior_manifest["canonical_table_lf_sha256"],
        "ce_cache_reference_status": prior_manifest["ce_cache_reference_status"],
        "script_sha256": sha256_bytes(OUT / "cs1_analysis.py", lf_normalize=False),
        "seeds": prior_manifest["seeds"],
        "K_grid": prior_manifest["K_grid"],
        "tie_break": prior_manifest["tie_break"],
        "query_order": prior_manifest["query_order"],
        "head_before": head_before,
        "pre_existing_worktree_changes": worktree_before,
        "git_dirty_before": bool(worktree_before),
        "outputs": {
            name: sha256_bytes(OUT / name, lf_normalize=False)
            for name in final_output_files
        },
    }
    return manifest_base, 0


def write_manifest_record(
    manifest_base: dict[str, Any],
    return_code: int,
    *,
    exclusive: bool,
    backup_dir: Path | None,
) -> None:
    """Finalize manifest with head_after, git_dirty_after, and real in-process return code."""
    head_after = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    worktree_after = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
    manifest_payload = {
        **manifest_base,
        "head_after": head_after,
        "worktree_changes_after": worktree_after,
        "git_dirty_after": bool(worktree_after),
        "command": " ".join(sys.argv),
        "in_process_return_code": return_code,
        "external_exit_code_status": "not_observable_from_within_exiting_process",
        "exit_code_limitation": (
            "This manifest is written by the Python process prior to exiting and records "
            "in_process_return_code passed to SystemExit(...); the external OS exit code after "
            "process termination is observed only by the caller."
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_text = json.dumps(manifest_payload, indent=2) + "\n"
    manifest_path = OUT / "cs1_analysis_manifest.json"
    if exclusive:
        write_text_exclusive(manifest_path, manifest_text)
    elif backup_dir is not None:
        stage_man = backup_dir / "cs1_analysis_manifest.json.staged"
        if stage_man.exists():
            stage_man.unlink()
        write_text_exclusive(stage_man, manifest_text)
        json.loads(stage_man.read_text(encoding="utf-8"))
        shutil.copy2(stage_man, manifest_path)
    else:
        manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--postprocess-only",
        action="store_true",
        help="Recompute only MDE/report/manifest from verified existing outputs (no CE/bootstrap rerun).",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Optional external directory (outside repo) for backups and staged validation before replacing files.",
    )
    args = parser.parse_args()

    head_before = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    worktree_before = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
    if args.postprocess_only:
        manifest_base, return_code = run_postprocess_only(head_before, worktree_before, args.backup_dir)
        write_manifest_record(manifest_base, return_code, exclusive=False, backup_dir=args.backup_dir)
    else:
        manifest_base, return_code = run_full(head_before, worktree_before)
        write_manifest_record(manifest_base, return_code, exclusive=True, backup_dir=None)
    print(
        json.dumps(
            {
                "status": "COMPLETED",
                "mode": manifest_base["mode"],
                "in_process_return_code": return_code,
            },
            indent=2,
        )
    )
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
