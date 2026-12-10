"""CS-D v4: Candidate-level Diagnostic Study on SciFact Development (N=809).

Implements the owner-frozen CS-D v4 protocol (cs_d_protocol.md) and
owner-approved RNG addendum (cs_d_rng_addendum.md, approved 2026-12-09).
Offline diagnostic analysis only: no CE inference, no model loading, no
training, no tuning, and strictly no TEST data access.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).parent / "results" / "cs_d"
BASE_2B = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.correlation import holm_adjust
from src.evaluation.retrieval_metrics import ndcg_at_k, recall_at_k

PROTOCOL_VERSION = "CS-D v4"
ROOT_SEED = 20261205
RANDOM_SEEDS = (0, 1, 2, 3, 4)
N_RESAMPLES = 10000
ALPHA = 0.05
MDE_CONST = 2.8
DEGENERATE_THRESHOLD = 0.30
SENTINEL_RANK = 101

N_DEV = 809
N_TRAIN = 647
N_VAL = 162
POOL_SIZE = 100
TOTAL_PAIRS = N_DEV * POOL_SIZE
QREL_TOTAL_POS = 919

EXPECTED_ARTIFACT_HASHES = {
    "source_protocol": (
        BASE_2B / "PoolAdapt_CS_D.md",
        "bcb190507f096273df1fe4d30082b60fc4eae68f0ec01d92cbd8edbedc2a42ce",
    ),
    "frozen_protocol": (
        BASE_2B / "cs_d_protocol.md",
        "56df738a23a94878c4f1c256fbdd65355f280e376ff0f62f36136fe6bf974442",
    ),
    "frozen_manifest": (
        BASE_2B / "cs_d_protocol_manifest.json",
        "bc3f9d227f5b2637a03eb10f9934aeed2cb7502d329c697ba40c9fe90a66bad0",
    ),
    "implementation_plan": (
        BASE_2B / "cs_d_implementation_plan.md",
        "529c99b614021309a7ae40ef55b62d32e0cc2cf6bf05a67341ff41c1cf8a100f",
    ),
    "rng_addendum": (
        BASE_2B / "cs_d_rng_addendum.md",
        "e3d51a97346c748e5f84bb89443bc59fe40de787d2da4c376122be6ece1d6960",
    ),
}
EXPECTED_CANONICAL_LF_SHA256 = "645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f"
EXPECTED_CANONICAL_RAW_SHA256 = "a8f482350d3c9764df14ab84fd765c247105cd3e8af41a25f31db1f4eaf50e99"
EXPECTED_R4_NDCG = {10: 0.705268, 20: 0.712397, 30: 0.711331}

WINDOWS = {"W50": (11, 50), "W100": (11, 100)}
BUDGETS = (10, 15, 20, 30)
RULES = ("R1", "R2", "R3", "R4")
PRIMARY_BINS = (("11-20", 11, 20), ("21-30", 21, 30), ("31-50", 31, 50))
ALL_BINS = (*PRIMARY_BINS, ("51-100", 51, 100))

LEVEL1_FEATURES = ("abs_disp", "signed_disp", "rrf_margin")
LEVEL1_ITEM_INDEX = {"abs_disp": 0, "signed_disp": 1, "rrf_margin": 2}
RULE_ITEM_INDEX = {"R1": 0, "R2": 1, "R3": 2}
BUDGET_ITEM_INDEX = {15: 0, 20: 1, 30: 2}
SPLIT_INDEX = {"ALL": 0, "TRAIN": 1, "VALIDATION": 2}

OWNER_CONFIRMATIONS = {
    "addendum_approval": {
        "file": "cs_d_rng_addendum.md",
        "sha256": "e3d51a97346c748e5f84bb89443bc59fe40de787d2da4c376122be6ece1d6960",
        "owner_approval_date": "2026-12-09",
        "status": "APPROVED_BY_OWNER",
        "approval_mechanism": "Approval recorded in execution prompt; addendum file intentionally unchanged to preserve verified SHA-256.",
    },
    "candidate_identifier": {
        "confirmation": "candidate_id == doc_id",
        "actual_schema_column": "doc_id",
        "identifier_reading": "query_id and doc_id are read as strings; no identifier type coercion.",
    },
    "proc_3": {
        "status": "RUN",
        "purpose": "Descriptive paired query bootstrap CI for delta_vs_random against the per-query Random-mean vector.",
        "p_value": False,
        "holm_correction": False,
        "included_in_decision_criterion_1": False,
        "included_in_any_hypothesis_test_family": False,
        "additional_columns": [
            "delta_vs_random_ci95_lower",
            "delta_vs_random_ci95_upper",
        ],
    },
}


def sha256_bytes(path: Path, lf_normalize: bool = False) -> str:
    """Compute raw or LF-normalized SHA-256 hex digest."""
    data = path.read_bytes()
    if lf_normalize:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def validate_csv_rows(name: str, rows: list[dict[str, Any]]) -> list[str]:
    """Validate non-empty rows with uniform ordered keys."""
    if not rows:
        raise ValueError(f"Output schema validation failed: {name} has 0 rows")
    fields = list(rows[0].keys())
    expected = set(fields)
    for idx, r in enumerate(rows):
        if list(r.keys()) != fields or set(r.keys()) != expected:
            raise ValueError(f"Schema mismatch in {name} at row {idx}: {list(r.keys())} != {fields}")
    return fields


def write_csv_exclusive(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    """Write validated CSV exclusively ('x' mode)."""
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_text_exclusive(path: Path, text: str) -> None:
    """Write text file exclusively ('x' mode)."""
    with path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(text)


def spawn_rng(
    level: int,
    proc: int,
    split_idx: int,
    item: int,
    used_spawn_keys: set[tuple[int, int, int, int]],
) -> np.random.Generator:
    """Create a unique Generator per (level, proc, split, item) per RNG addendum §8.1.B."""
    key = (level, proc, split_idx, item)
    if key in used_spawn_keys:
        raise RuntimeError(f"Duplicate spawn_key detected: {key}")
    used_spawn_keys.add(key)
    return np.random.default_rng(np.random.SeedSequence(ROOT_SEED, spawn_key=key))


def random_t_select(
    window: str,
    query_id: str,
    budget_t: int,
    seed: int,
    window_candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str, str, int]:
    """Deterministic per-(window, query_id, T, seed) sampling per RNG addendum §8.1.A."""
    m = budget_t - 10
    if m <= 0:
        return [], "", "", 0
    key = f"cs_d_v4|random|window={window}|query={query_id}|T={budget_t}|seed={seed}"
    digest_bytes = hashlib.sha256(key.encode("utf-8")).digest()
    entropy = int.from_bytes(digest_bytes[:16], "big")
    rng = np.random.default_rng(entropy)
    ordered = sorted(window_candidates, key=lambda c: c["doc_id"])
    n = len(ordered)
    if n < m:
        raise ValueError(f"Window {window} has {n} < {m} candidates for query {query_id}")
    u = rng.random(n)
    order = np.argsort(u, kind="stable")
    selected = [ordered[int(idx)] for idx in order[:m]]
    return selected, key, digest_bytes.hex(), entropy


def select_rule_candidates(
    rule: str,
    window: str,
    budget_t: int,
    pool_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Select Prefix-10 + m rule candidates in window using frozen tie-breaking & fallback.

    Returns (all_selected_T, additional_m, fallback_chosen).
    """
    lo, hi = WINDOWS[window]
    prefix10 = [r for r in pool_rows if 1 <= r["rrf_rank"] <= 10]
    if len(prefix10) != 10:
        raise ValueError(f"Expected 10 Prefix-10 rows, got {len(prefix10)}")
    m = budget_t - 10
    if m == 0:
        return list(prefix10), [], []

    in_window = [r for r in pool_rows if lo <= r["rrf_rank"] <= hi]
    if rule == "R4":
        ordered_r4 = sorted(in_window, key=lambda c: (c["rrf_rank"], c["doc_id"]))
        chosen = ordered_r4[:m]
        if len(chosen) != m:
            raise ValueError(f"R4 failed to select {m} candidates in {window}")
        return prefix10 + chosen, chosen, []

    eligible = [r for r in in_window if not r["missing_bm25"] and not r["missing_dense"]]

    def score_of(c: dict[str, Any]) -> float:
        if rule == "R1":
            return float(c["signed_disp"])
        if rule == "R2":
            return -float(c["signed_disp"])
        if rule == "R3":
            return float(c["abs_disp"])
        raise ValueError(f"Unknown rule {rule}")

    ordered_eligible = sorted(eligible, key=lambda c: (-score_of(c), c["rrf_rank"], c["doc_id"]))
    primary_chosen = ordered_eligible[:m]
    fallback_chosen: list[dict[str, Any]] = []
    if len(primary_chosen) < m:
        chosen_ids = {c["doc_id"] for c in primary_chosen}
        remaining = [c for c in in_window if c["doc_id"] not in chosen_ids]
        remaining_ordered = sorted(remaining, key=lambda c: (c["rrf_rank"], c["doc_id"]))
        needed = m - len(primary_chosen)
        fallback_chosen = remaining_ordered[:needed]
    additional = primary_chosen + fallback_chosen
    if len(additional) != m:
        raise ValueError(f"{rule} {window} T={budget_t} selected {len(additional)} != {m}")
    combined = prefix10 + additional
    if len({c["doc_id"] for c in combined}) != budget_t:
        raise ValueError(f"Duplicate doc_id in {rule} {window} T={budget_t}")
    return combined, additional, fallback_chosen


def rerank_by_ce(selected_rows: list[dict[str, Any]], ce_lookup: dict[str, dict[str, Any]]) -> list[str]:
    """Sort selected candidates by (ce_score desc, rrf_rank asc, doc_id asc) and return top-10 doc_ids."""
    ranked = sorted(
        selected_rows,
        key=lambda c: (-ce_lookup[c["doc_id"]]["ce_score"], c["rrf_rank"], c["doc_id"]),
    )
    return [c["doc_id"] for c in ranked[:10]]


def concordance_counts(pos_vals: list[float], neg_vals: list[float]) -> tuple[float, float, int]:
    """Compute (concordant + 0.5*tied_pairs_component, total_pairs) within one stratum."""
    c_val = 0.0
    t_val = 0.0
    for pv in pos_vals:
        for nv in neg_vals:
            if pv > nv:
                c_val += 1.0
            elif pv == nv:
                t_val += 1.0
    return c_val, t_val, len(pos_vals) * len(neg_vals)


def unstratified_auc(items: list[dict[str, Any]], feature_key: str) -> tuple[float | None, int]:
    """Compute unstratified AUC(L1) for valid items of feature_key."""
    pos_vals = [float(x[feature_key]) for x in items if x["L1"] == 1 and x[feature_key] is not None]
    neg_vals = [float(x[feature_key]) for x in items if x["L1"] == 0 and x[feature_key] is not None]
    if not pos_vals or not neg_vals:
        return None, 0
    c_v, t_v, tot = concordance_counts(pos_vals, neg_vals)
    return (c_v + 0.5 * t_v) / tot, tot


def paired_bootstrap_ci(
    deltas: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Single-call bootstrap per RNG addendum §8.1.B: idx = rng.integers(0, n, size=(10000, n))."""
    n = deltas.shape[0]
    idx = rng.integers(0, n, size=(N_RESAMPLES, n))
    means = np.sort(deltas[idx].mean(axis=1))
    return float(means[249]), float(means[9749])


def paired_sign_flip_pvalue(
    deltas: np.ndarray,
    obs_mean: float,
    rng: np.random.Generator,
) -> float:
    """Single-call sign-flip permutation per RNG addendum §8.1.B: two-sided p-value."""
    n = deltas.shape[0]
    signs = rng.integers(0, 2, size=(N_RESAMPLES, n)) * 2 - 1
    perm_means = (deltas[None, :] * signs).mean(axis=1)
    extreme = int(np.count_nonzero(np.abs(perm_means) >= abs(obs_mean) - 1e-12))
    return float((extreme + 1) / (N_RESAMPLES + 1))


def run_synthetic_tests() -> dict[str, bool]:
    """Run Step 1 in-memory synthetic unit & RNG tests before touching real analyses."""
    # 1. Feature definitions, missingness, tie-breaking, fallback, R4 equivalence
    synth_pool = []
    for r in range(1, 101):
        miss_b = (r % 7 == 0 and r > 10)
        miss_d = (r % 11 == 0 and r > 10)
        b_rank = SENTINEL_RANK if miss_b else (101 - r if r > 10 else r)
        d_rank = SENTINEL_RANK if miss_d else r
        s_disp = None if (miss_b or miss_d) else (b_rank - d_rank)
        a_disp = None if (miss_b or miss_d) else abs(b_rank - d_rank)
        synth_pool.append(
            {
                "query_id": "9999",
                "doc_id": f"doc_{1000 - r:04d}",
                "rrf_rank": r,
                "bm25_rank": b_rank,
                "dense_rank": d_rank,
                "missing_bm25": miss_b,
                "missing_dense": miss_d,
                "signed_disp": s_disp,
                "abs_disp": a_disp,
                "local_rrf_margin": None if r == 100 else 0.001,
            }
        )
    # Force fallback test: only 2 eligible in W50, ask m=5 (T=15)
    sparse_w50 = []
    for r in range(1, 51):
        miss = r > 12
        sparse_w50.append(
            {
                "query_id": "8888",
                "doc_id": f"d_{r:03d}",
                "rrf_rank": r,
                "bm25_rank": SENTINEL_RANK if miss else r,
                "dense_rank": SENTINEL_RANK if miss else r + 2,
                "missing_bm25": miss,
                "missing_dense": False,
                "signed_disp": None if miss else -2,
                "abs_disp": None if miss else 2,
                "local_rrf_margin": 0.001,
            }
        )
    sel, add, fb = select_rule_candidates("R1", "W50", 15, sparse_w50)
    assert len(sel) == 15 and len(add) == 5 and len(fb) == 3
    assert [c["rrf_rank"] for c in fb] == [13, 14, 15]
    sel_r4, _, fb_r4 = select_rule_candidates("R4", "W50", 20, synth_pool)
    assert [c["rrf_rank"] for c in sel_r4] == list(range(1, 21)) and fb_r4 == []

    # 2. Random-T Step 0 tests (addendum §8.1.C)
    w50_cands = [c for c in synth_pool if 11 <= c["rrf_rank"] <= 50]
    p10_ids = {c["doc_id"] for c in synth_pool if c["rrf_rank"] <= 10}
    s_a, k_a, d_a, e_a = random_t_select("W50", "9999", 20, 0, w50_cands)
    s_b, k_b, d_b, e_b = random_t_select("W50", "9999", 20, 0, list(reversed(w50_cands)))
    assert k_a == k_b and d_a == d_b and e_a == e_b
    assert [c["doc_id"] for c in s_a] == [c["doc_id"] for c in s_b]
    assert len(s_a) == 10 and len({c["doc_id"] for c in s_a}) == 10
    assert not ({c["doc_id"] for c in s_a} & p10_ids)
    seed_sets = [
        tuple(c["doc_id"] for c in random_t_select("W50", "9999", 20, sd, w50_cands)[0])
        for sd in RANDOM_SEEDS
    ]
    assert len(set(seed_sets)) == 5

    # 3. Bootstrap, permutation & Holm reproducibility
    test_used: set[tuple[int, int, int, int]] = set()
    r1 = spawn_rng(1, 1, 0, 0, test_used)
    r2 = spawn_rng(1, 1, 0, 0, set())
    arr = np.array([0.1, -0.05, 0.2, 0.0, 0.15])
    assert paired_bootstrap_ci(arr, r1) == paired_bootstrap_ci(arr, r2)
    p1 = paired_sign_flip_pvalue(arr, float(arr.mean()), spawn_rng(1, 2, 0, 0, test_used))
    p2 = paired_sign_flip_pvalue(arr, float(arr.mean()), spawn_rng(1, 2, 0, 0, set()))
    assert p1 == p2
    assert holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    return {"synthetic_tests_passed": True}


def main() -> int:
    # Step 0: Capture Git state before doing anything
    head_before = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    branch_name = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    worktree_before = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
    worktree_before_all = subprocess.check_output(
        ["git", "status", "--short", "--untracked-files=all"], cwd=ROOT, text=True
    ).splitlines()

    if OUT_DIR.exists():
        existing_items = sorted(p.name for p in OUT_DIR.iterdir())
        raise SystemExit(f"STOP: output directory {OUT_DIR} already exists: {existing_items}")

    # Step 0.1: Verify all 5 frozen/addendum hashes directly from bytes
    artifact_hash_records: dict[str, Any] = {}
    for key, (path, exp_hash) in EXPECTED_ARTIFACT_HASHES.items():
        if not path.is_file():
            raise SystemExit(f"STOP: missing frozen artifact {path}")
        obs_raw = sha256_bytes(path, lf_normalize=False)
        obs_lf = sha256_bytes(path, lf_normalize=True)
        if obs_raw != exp_hash:
            raise SystemExit(f"STOP: hash mismatch on {path}: obs={obs_raw} expected={exp_hash}")
        artifact_hash_records[key] = {
            "path": str(path),
            "expected_sha256": exp_hash,
            "observed_raw_sha256": obs_raw,
            "observed_lf_sha256": obs_lf,
            "pass": True,
        }

    # Step 0.2: Locate and verify input files & hashes
    meta_path = BASE_2B / "cs1_cross_encoder_cache_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cand_path = ROOT / meta["candidate_features"]["path"].replace("\\", "/")
    ce_path = ROOT / meta["artifacts"]["scores"].replace("\\", "/")
    canon_path = ROOT / "results/baseline_verification/query_level_table.csv"
    train_ids_path = ROOT / "data/scifact/splits/train_query_ids.txt"
    val_ids_path = ROOT / "data/scifact/splits/validation_query_ids.txt"
    split_meta_path = ROOT / "data/scifact/splits/split_metadata.json"
    train_qrels_path = ROOT / "data/scifact/qrels/train_split.tsv"
    val_qrels_path = ROOT / "data/scifact/qrels/validation.tsv"
    train_rerank_path = ROOT / "results/phase2/development_reranking/train/reranking_results.json"
    val_rerank_path = ROOT / "results/phase2/development_reranking/validation/reranking_results.json"

    for p in (
        cand_path,
        ce_path,
        canon_path,
        train_ids_path,
        val_ids_path,
        split_meta_path,
        train_qrels_path,
        val_qrels_path,
        train_rerank_path,
        val_rerank_path,
    ):
        if not p.is_file():
            raise SystemExit(f"STOP: missing input file {p}")

    cand_raw_sha = sha256_bytes(cand_path, lf_normalize=False)
    cand_lf_sha = sha256_bytes(cand_path, lf_normalize=True)
    if cand_raw_sha != meta["candidate_features"]["sha256"]:
        raise SystemExit(f"STOP: candidate_features.csv SHA-256 mismatch: {cand_raw_sha}")
    ce_raw_sha = sha256_bytes(ce_path, lf_normalize=False)
    ce_lf_sha = sha256_bytes(ce_path, lf_normalize=True)
    canon_raw_sha = sha256_bytes(canon_path, lf_normalize=False)
    canon_lf_sha = sha256_bytes(canon_path, lf_normalize=True)
    if canon_lf_sha != EXPECTED_CANONICAL_LF_SHA256:
        raise SystemExit(f"STOP: canonical table LF hash mismatch: {canon_lf_sha}")

    # Step 0.3: Read CSVs preserving query_id & doc_id as strings (no type coercion!)
    cand_df = pd.read_csv(cand_path, dtype={"query_id": str, "doc_id": str}, keep_default_na=False)
    ce_df = pd.read_csv(ce_path, dtype={"query_id": str, "doc_id": str, "split": str}, keep_default_na=False)
    expected_cand_cols = [
        "query_id", "doc_id", "bm25_rank", "bm25_score", "dense_rank",
        "dense_score", "rrf_rank", "rrf_score", "local_rrf_margin", "rank_displacement",
    ]
    expected_ce_cols = ["query_id", "doc_id", "split", "rrf_rank", "ce_score"]
    if list(cand_df.columns) != expected_cand_cols or list(ce_df.columns) != expected_ce_cols:
        raise SystemExit("STOP: unexpected CSV columns")
    if len(cand_df) != TOTAL_PAIRS or len(ce_df) != TOTAL_PAIRS:
        raise SystemExit(f"STOP: row count mismatch cand={len(cand_df)}, ce={len(ce_df)}")

    train_ids = {l.strip() for l in train_ids_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    val_ids = {l.strip() for l in val_ids_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    if len(train_ids) != N_TRAIN or len(val_ids) != N_VAL or (train_ids & val_ids):
        raise SystemExit("STOP: split ID counts/disjointness failed")
    dev_ids = train_ids | val_ids
    split_by_query = {**{q: "TRAIN" for q in train_ids}, **{q: "VALIDATION" for q in val_ids}}

    qrels_train_df = pd.read_csv(train_qrels_path, sep="\t", dtype={"query-id": str, "corpus-id": str})
    qrels_val_df = pd.read_csv(val_qrels_path, sep="\t", dtype={"query-id": str, "corpus-id": str})
    qrels: dict[str, dict[str, float]] = defaultdict(dict)
    for df in (qrels_train_df, qrels_val_df):
        for r in df.to_dict(orient="records"):
            sc = int(r["score"])
            if sc > 0:
                qrels[str(r["query-id"])][str(r["corpus-id"])] = float(sc)
    if set(qrels.keys()) != dev_ids or sum(len(v) for v in qrels.values()) != QREL_TOTAL_POS:
        raise SystemExit("STOP: qrels query coverage or positive count mismatch")

    # Build pool-only structures first (Step 2 pool-only preflight will only receive pools, no CE/qrels)
    pools_by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cand_pairs: set[tuple[str, str]] = set()
    for row in cand_df.to_dict(orient="records"):
        q = row["query_id"]
        d = row["doc_id"]
        if q not in dev_ids:
            raise SystemExit(f"STOP: query_id {q!r} outside Development split (TEST isolation guard)")
        pair = (q, d)
        if pair in cand_pairs:
            raise SystemExit(f"STOP: duplicate candidate pair {pair}")
        cand_pairs.add(pair)

        rrf_rank = int(row["rrf_rank"])
        rrf_score = float(row["rrf_score"])
        if not math.isfinite(rrf_score):
            raise SystemExit(f"STOP: non-finite rrf_score at {pair}")

        miss_b = row["bm25_rank"].strip() == ""
        miss_d = row["dense_rank"].strip() == ""
        bm25_rank = SENTINEL_RANK if miss_b else int(row["bm25_rank"])
        dense_rank = SENTINEL_RANK if miss_d else int(row["dense_rank"])
        abs_disp = None if (miss_b or miss_d) else abs(bm25_rank - dense_rank)
        signed_disp = None if (miss_b or miss_d) else (bm25_rank - dense_rank)

        raw_m = row["local_rrf_margin"].strip()
        margin_val = None if raw_m == "" else float(raw_m)
        if margin_val is not None and not math.isfinite(margin_val):
            raise SystemExit(f"STOP: non-finite local_rrf_margin at {pair}")

        pools_by_q[q].append(
            {
                "query_id": q,
                "doc_id": d,
                "rrf_rank": rrf_rank,
                "rrf_score": rrf_score,
                "bm25_rank": bm25_rank,
                "dense_rank": dense_rank,
                "missing_bm25": miss_b,
                "missing_dense": miss_d,
                "abs_disp": abs_disp,
                "signed_disp": signed_disp,
                "local_rrf_margin": margin_val,
                "rrf_margin": margin_val,
            }
        )

    if set(pools_by_q.keys()) != dev_ids or any(len(v) != POOL_SIZE for v in pools_by_q.values()):
        raise SystemExit("STOP: candidate pools do not form 809 x 100")

    # Verify rrf_rank ordering & local_rrf_margin exact formula before Step 2
    qorder_str = sorted(pools_by_q.keys())  # canonical lexicographical string order per addendum §8.1.B.5
    non_term_cnt = term_cnt = margin_mismatches = 0
    max_margin_err = 0.0
    for q in qorder_str:
        rs = sorted(pools_by_q[q], key=lambda c: (c["rrf_rank"], c["doc_id"]))
        if [c["rrf_rank"] for c in rs] != list(range(1, POOL_SIZE + 1)):
            raise SystemExit(f"STOP: RRF ranks not 1..100 for query {q}")
        rs_by_score = sorted(rs, key=lambda c: (-c["rrf_score"], c["doc_id"]))
        if [c["doc_id"] for c in rs] != [c["doc_id"] for c in rs_by_score]:
            raise SystemExit(f"STOP: RRF ordering violation for query {q}")
        for i, c in enumerate(rs):
            if i + 1 < POOL_SIZE:
                non_term_cnt += 1
                if c["local_rrf_margin"] is None:
                    raise SystemExit(f"STOP: unexpected missing local_rrf_margin at rank {c['rrf_rank']} q={q}")
                expected_m = c["rrf_score"] - rs[i + 1]["rrf_score"]
                err = abs(c["local_rrf_margin"] - expected_m)
                max_margin_err = max(max_margin_err, err)
                if c["local_rrf_margin"] < 0 or err > 1e-12:
                    margin_mismatches += 1
            else:
                term_cnt += 1
                if c["local_rrf_margin"] is not None:
                    raise SystemExit(f"STOP: expected terminal blank local_rrf_margin at rank 100 q={q}")
        pools_by_q[q] = rs
    if margin_mismatches > 0 or non_term_cnt != 80091 or term_cnt != 809:
        raise SystemExit(f"STOP: local_rrf_margin audit failed: errs={margin_mismatches}")

    # Verify CE cache integrity & parity (still Step 0 hard gate)
    ce_by_q: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    ce_pairs: set[tuple[str, str]] = set()
    for row in ce_df.to_dict(orient="records"):
        q, d = row["query_id"], row["doc_id"]
        if q not in dev_ids:
            raise SystemExit(f"STOP: CE cache contains non-Development query {q!r}")
        pair = (q, d)
        if pair in ce_pairs:
            raise SystemExit(f"STOP: duplicate pair in CE cache {pair}")
        ce_pairs.add(pair)
        ce_val = float(row["ce_score"])
        if not math.isfinite(ce_val):
            raise SystemExit(f"STOP: non-finite ce_score at {pair}")
        if row["split"] != split_by_query[q]:
            raise SystemExit(f"STOP: split mismatch in CE cache at {pair}")
        ce_by_q[q][d] = {"ce_score": ce_val, "rrf_rank": int(row["rrf_rank"]), "split": row["split"]}
    if ce_pairs != cand_pairs:
        raise SystemExit("STOP: CE cache pair set differs from candidate_features.csv")

    saved_rerank: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for sp_path in (train_rerank_path, val_rerank_path):
        blob = json.loads(sp_path.read_text(encoding="utf-8"))
        for mname, mdata in blob["methods"].items():
            for rec in mdata["predictions"]:
                saved_rerank[mname][rec["query_id"]] = rec["document_ids"]

    full_top10_by_q: dict[str, set[str]] = {}
    fixed_prefix_top10: dict[int, dict[str, list[str]]] = {}
    for k in (10, 15, 20, 30, 50, 100):
        fixed_prefix_top10[k] = {
            q: rerank_by_ce(pools_by_q[q][:k], ce_by_q[q]) for q in qorder_str
        }
    full_top10_by_q = {q: set(fixed_prefix_top10[100][q]) for q in qorder_str}
    for k in (10, 20, 30, 50, 100):
        mname = f"fixed_prefix_{k}"
        if any(fixed_prefix_top10[k][q] != saved_rerank[mname][q] for q in qorder_str):
            raise SystemExit(f"STOP: saved parity failed for {mname}")
    if any(fixed_prefix_top10[100][q] != saved_rerank["full_rerank"][q] for q in qorder_str):
        raise SystemExit("STOP: saved parity failed for full_rerank")

    canonical_df = pd.read_csv(canon_path, dtype={"query_id": str})
    canon_map = {r["query_id"]: r for r in canonical_df.to_dict(orient="records")}
    for k in (10, 20, 30, 50, 100):
        vals = [ndcg_at_k(fixed_prefix_top10[k][q], qrels[q], k=10) for q in qorder_str]
        for q, v in zip(qorder_str, vals):
            if abs(v - float(canon_map[q][f"ndcg10_K{k}"])) > 1e-9:
                raise SystemExit(f"STOP: canonical nDCG@10 parity failed at q={q}, K={k}")
        if k in EXPECTED_R4_NDCG:
            if round(statistics.mean(vals), 6) != EXPECTED_R4_NDCG[k]:
                raise SystemExit(
                    f"STOP: BLOCKED — R4/Fixed-Prefix K={k} nDCG@10={statistics.mean(vals):.6f} != {EXPECTED_R4_NDCG[k]:.6f}"
                )

    # Step 1: Run synthetic tests in memory
    synth_status = run_synthetic_tests()

    # Step 2: Pool-only fallback preflight (uses ONLY pools_by_q, no CE scores or qrels)
    preflight_rows: list[dict[str, Any]] = []
    degenerate_flags: dict[tuple[str, str, int], bool] = {}
    selections_cache: dict[tuple[str, str, int, str], tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for w in ("W50", "W100"):
        for rule in RULES:
            for t in BUDGETS:
                for q in qorder_str:
                    selections_cache[(w, rule, t, q)] = select_rule_candidates(rule, w, t, pools_by_q[q])

    # Compute overall fallback rate on ALL first to determine DEGENERATE flag
    for w in ("W50", "W100"):
        for rule in RULES:
            for t in BUDGETS:
                m = t - 10
                if m == 0:
                    degenerate_flags[(w, rule, t)] = False
                else:
                    all_fb = sum(len(selections_cache[(w, rule, t, q)][2]) for q in qorder_str)
                    all_rate = all_fb / (len(qorder_str) * m)
                    degenerate_flags[(w, rule, t)] = all_rate > DEGENERATE_THRESHOLD

                for sp_name, sp_qs in (
                    ("ALL", qorder_str),
                    ("TRAIN", [q for q in qorder_str if split_by_query[q] == "TRAIN"]),
                    ("VALIDATION", [q for q in qorder_str if split_by_query[q] == "VALIDATION"]),
                ):
                    if m == 0:
                        preflight_rows.append(
                            {
                                "split": sp_name,
                                "window": w,
                                "rule": rule,
                                "budget_T": t,
                                "m_additional_slots": 0,
                                "queries": len(sp_qs),
                                "total_additional_slots": 0,
                                "fallback_slots": 0,
                                "overall_fallback_rate": 0.0,
                                "mean_query_fallback_rate": 0.0,
                                "queries_with_fallback": 0,
                                "fallback_slots_p50": 0.0,
                                "fallback_slots_max": 0,
                                "degenerate_flag": False,
                            }
                        )
                    else:
                        fb_counts = [len(selections_cache[(w, rule, t, q)][2]) for q in sp_qs]
                        fb_rates = [c / m for c in fb_counts]
                        tot_slots = len(sp_qs) * m
                        tot_fb = sum(fb_counts)
                        preflight_rows.append(
                            {
                                "split": sp_name,
                                "window": w,
                                "rule": rule,
                                "budget_T": t,
                                "m_additional_slots": m,
                                "queries": len(sp_qs),
                                "total_additional_slots": tot_slots,
                                "fallback_slots": tot_fb,
                                "overall_fallback_rate": tot_fb / tot_slots,
                                "mean_query_fallback_rate": statistics.mean(fb_rates),
                                "queries_with_fallback": sum(1 for c in fb_counts if c > 0),
                                "fallback_slots_p50": statistics.median(fb_counts),
                                "fallback_slots_max": max(fb_counts),
                                "degenerate_flag": degenerate_flags[(w, rule, t)],
                            }
                        )

    # Step 3: Level 1 enrichment (L1 from Full Rerank 100; L2 descriptive)
    used_spawn_keys: set[tuple[int, int, int, int]] = set()
    l1_items_by_q: dict[str, list[dict[str, Any]]] = {}
    for q in qorder_str:
        t100 = full_top10_by_q[q]
        items = []
        for c in pools_by_q[q]:
            if c["rrf_rank"] >= 11:
                items.append({**c, "L1": 1 if c["doc_id"] in t100 else 0, "neg_rrf_rank": -c["rrf_rank"], "neg_bm25_rank": None if c["missing_bm25"] else -c["bm25_rank"], "neg_dense_rank": None if c["missing_dense"] else -c["dense_rank"]})
        l1_items_by_q[q] = items

    # Primary Level 1: W50 incremental stratified AUC vs -rrf_rank (3 features, Holm over 3)
    enrichment_strat_rows: list[dict[str, Any]] = []
    l1_raw_pvals: list[float] = []
    l1_tmp_records: list[dict[str, Any]] = []
    for feat in LEVEL1_FEATURES:
        eligible_qs: list[str] = []
        feat_aucs: list[float] = []
        ref_aucs: list[float] = []
        deltas_list: list[float] = []
        total_pairs_feat = 0
        for q in qorder_str:
            items = [x for x in l1_items_by_q[q] if 11 <= x["rrf_rank"] <= 50]
            c_f_sum = t_f_sum = c_r_sum = t_r_sum = 0.0
            denom_sum = 0
            for _, lo, hi in PRIMARY_BINS:
                bin_items = [x for x in items if lo <= x["rrf_rank"] <= hi and x[feat] is not None]
                pos = [x for x in bin_items if x["L1"] == 1]
                neg = [x for x in bin_items if x["L1"] == 0]
                if not pos or not neg:
                    continue
                cf, tf, d_cnt = concordance_counts([float(x[feat]) for x in pos], [float(x[feat]) for x in neg])
                cr, tr, _ = concordance_counts([float(-x["rrf_rank"]) for x in pos], [float(-x["rrf_rank"]) for x in neg])
                c_f_sum += cf
                t_f_sum += tf
                c_r_sum += cr
                t_r_sum += tr
                denom_sum += d_cnt
            if denom_sum >= 1:
                eligible_qs.append(q)
                auc_f = (c_f_sum + 0.5 * t_f_sum) / denom_sum
                auc_r = (c_r_sum + 0.5 * t_r_sum) / denom_sum
                feat_aucs.append(auc_f)
                ref_aucs.append(auc_r)
                deltas_list.append(auc_f - auc_r)
                total_pairs_feat += denom_sum

        # RNG streams per addendum §8.1.B (eligible queries already sorted lexicographically via qorder_str)
        assert eligible_qs == sorted(eligible_qs)
        deltas_arr = np.asarray(deltas_list, dtype=np.float64)
        obs_mean = float(np.mean(deltas_arr))
        item_idx = LEVEL1_ITEM_INDEX[feat]
        rng_boot = spawn_rng(1, 1, 0, item_idx, used_spawn_keys)
        rng_perm = spawn_rng(1, 2, 0, item_idx, used_spawn_keys)
        ci_lo, ci_hi = paired_bootstrap_ci(deltas_arr, rng_boot)
        raw_p = paired_sign_flip_pvalue(deltas_arr, obs_mean, rng_perm)
        l1_raw_pvals.append(raw_p)
        l1_tmp_records.append(
            {
                "feature": feat,
                "window": "W50",
                "eligible_query_count": len(eligible_qs),
                "eligible_pair_count": total_pairs_feat,
                "auc_strat_feature_macro": statistics.mean(feat_aucs),
                "auc_strat_rrf_reference_macro": statistics.mean(ref_aucs),
                "mean_delta_auc": obs_mean,
                "ci95_lower": ci_lo,
                "ci95_upper": ci_hi,
                "raw_p": raw_p,
                "spawn_key_bootstrap": f"(1, 1, 0, {item_idx})",
                "spawn_key_permutation": f"(1, 2, 0, {item_idx})",
            }
        )

    l1_holm = holm_adjust(l1_raw_pvals)
    for rec, hp in zip(l1_tmp_records, l1_holm):
        sig = hp < ALPHA and rec["mean_delta_auc"] > 0
        enrichment_strat_rows.append(
            {
                **rec,
                "holm_p": hp,
                "status": "SIGNIFICANT_POSITIVE" if sig else ("SIGNIFICANT_NEGATIVE" if hp < ALPHA else "NOT_SIGNIFICANT"),
            }
        )

    # Descriptive enrichment (unstratified W50/W100 + per-bin + W100 stratified; no resampling streams)
    enrichment_desc_rows: list[dict[str, Any]] = []
    desc_feature_specs = (
        ("rrf_rank", "neg_rrf_rank"),
        ("bm25_rank", "neg_bm25_rank"),
        ("dense_rank", "neg_dense_rank"),
        ("abs_disp", "abs_disp"),
        ("signed_disp", "signed_disp"),
        ("rrf_margin", "rrf_margin"),
    )
    for analysis_scope, scope_bins in (
        ("unstratified_W50", (("W50", 11, 50),)),
        ("unstratified_W100", (("W100", 11, 100),)),
        ("per_bin", ALL_BINS),
    ):
        for bname, lo, hi in scope_bins:
            for feat_label, feat_col in desc_feature_specs:
                aucs_f: list[float] = []
                aucs_r: list[float] = []
                tot_pairs = 0
                for q in qorder_str:
                    items = [x for x in l1_items_by_q[q] if lo <= x["rrf_rank"] <= hi and x[feat_col] is not None]
                    pos = [x for x in items if x["L1"] == 1]
                    neg = [x for x in items if x["L1"] == 0]
                    if not pos or not neg:
                        continue
                    cf, tf, cnt = concordance_counts([float(x[feat_col]) for x in pos], [float(x[feat_col]) for x in neg])
                    cr, tr, _ = concordance_counts([float(-x["rrf_rank"]) for x in pos], [float(-x["rrf_rank"]) for x in neg])
                    aucs_f.append((cf + 0.5 * tf) / cnt)
                    aucs_r.append((cr + 0.5 * tr) / cnt)
                    tot_pairs += cnt
                enrichment_desc_rows.append(
                    {
                        "analysis_type": analysis_scope,
                        "bin_or_window": bname,
                        "feature": feat_label,
                        "eligible_query_count": len(aucs_f),
                        "eligible_pair_count": tot_pairs,
                        "macro_auc_feature": statistics.mean(aucs_f) if aucs_f else "",
                        "macro_auc_rrf_reference": statistics.mean(aucs_r) if aucs_r else "",
                        "macro_delta_auc": (statistics.mean(aucs_f) - statistics.mean(aucs_r)) if aucs_f else "",
                    }
                )

    # Also W100 exploratory stratified (4 bins: 11-20, 21-30, 31-50, 51-100) without resampling
    for feat_label, feat_col in desc_feature_specs:
        aucs_f = []
        aucs_r = []
        tot_pairs = 0
        for q in qorder_str:
            c_f_sum = t_f_sum = c_r_sum = t_r_sum = 0.0
            denom_sum = 0
            for _, lo, hi in ALL_BINS:
                bin_items = [x for x in l1_items_by_q[q] if lo <= x["rrf_rank"] <= hi and x[feat_col] is not None]
                pos = [x for x in bin_items if x["L1"] == 1]
                neg = [x for x in bin_items if x["L1"] == 0]
                if not pos or not neg:
                    continue
                cf, tf, cnt = concordance_counts([float(x[feat_col]) for x in pos], [float(x[feat_col]) for x in neg])
                cr, tr, _ = concordance_counts([float(-x["rrf_rank"]) for x in pos], [float(-x["rrf_rank"]) for x in neg])
                c_f_sum += cf
                t_f_sum += tf
                c_r_sum += cr
                t_r_sum += tr
                denom_sum += cnt
            if denom_sum >= 1:
                aucs_f.append((c_f_sum + 0.5 * t_f_sum) / denom_sum)
                aucs_r.append((c_r_sum + 0.5 * t_r_sum) / denom_sum)
                tot_pairs += denom_sum
        enrichment_desc_rows.append(
            {
                "analysis_type": "stratified_W100_exploratory",
                "bin_or_window": "W100_4bins",
                "feature": feat_label,
                "eligible_query_count": len(aucs_f),
                "eligible_pair_count": tot_pairs,
                "macro_auc_feature": statistics.mean(aucs_f) if aucs_f else "",
                "macro_auc_rrf_reference": statistics.mean(aucs_r) if aucs_r else "",
                "macro_delta_auc": (statistics.mean(aucs_f) - statistics.mean(aucs_r)) if aucs_f else "",
            }
        )

    # L2 conditional positive diagnostic (qrels-positive outside Prefix-10)
    l2_rows: list[dict[str, Any]] = []
    for bname, lo, hi in (*ALL_BINS, ("W50_all", 11, 50), ("W100_all", 11, 100)):
        pos_cands = [
            x
            for q in qorder_str
            for x in l1_items_by_q[q]
            if lo <= x["rrf_rank"] <= hi and x["doc_id"] in qrels[q]
        ]
        promoted = sum(1 for x in pos_cands if x["L1"] == 1)
        l2_rows.append(
            {
                "bin_or_window": bname,
                "qrels_positive_count": len(pos_cands),
                "unique_query_count": len({x["query_id"] for x in pos_cands}),
                "ce_promoted_l1_count": promoted,
                "l2_promotion_rate": (promoted / len(pos_cands)) if pos_cands else 0.0,
                "note": "Descriptive only over qrels-positive candidates outside Prefix-10; UNJUDGED never treated as negative",
            }
        )

    # Step 4: Level 2 rule-based selection & Random-T baseline
    # Evaluate all rules and Random-T across W50 & W100, T in {10, 15, 20, 30}
    rule_metrics: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for w in ("W50", "W100"):
        for rule in RULES:
            for t in BUDGETS:
                for q in qorder_str:
                    sel, _, fb = selections_cache[(w, rule, t, q)]
                    top10 = rerank_by_ce(sel, ce_by_q[q])
                    rule_metrics[(w, rule, t, q)] = {
                        "ndcg10": ndcg_at_k(top10, qrels[q], k=10),
                        "recall10": recall_at_k(top10, qrels[q], k=10),
                        "reranked_pairs": len(sel),
                        "fallback_count": len(fb),
                        "selected_ids": [c["doc_id"] for c in sel],
                        "fallback_ids": [c["doc_id"] for c in fb],
                    }

    # Verify R4 in W50 & T=10 identity across all rules before continuing
    for t in BUDGETS:
        for q in qorder_str:
            if rule_metrics[("W50", "R4", t, q)]["selected_ids"] != [c["doc_id"] for c in pools_by_q[q][:t]]:
                raise SystemExit(f"STOP: IMPLEMENTATION_FAILED — R4 != Fixed Prefix-{t} at q={q}")
            if abs(rule_metrics[("W50", "R4", t, q)]["ndcg10"] - ndcg_at_k(fixed_prefix_top10[t][q], qrels[q], k=10)) > 1e-12:
                raise SystemExit(f"STOP: IMPLEMENTATION_FAILED — R4 nDCG != Fixed Prefix-{t} at q={q}")
    for w in ("W50", "W100"):
        for rule in ("R1", "R2", "R3"):
            for q in qorder_str:
                if rule_metrics[(w, rule, 10, q)]["selected_ids"] != rule_metrics[(w, "R4", 10, q)]["selected_ids"]:
                    raise SystemExit(f"STOP: IMPLEMENTATION_FAILED — T=10 identity failed for {w} {rule} q={q}")

    # Random-T across 5 seeds (0..4) using exact addendum key/entropy/argsort
    random_metrics: dict[tuple[str, int, str], dict[str, Any]] = {}
    random_provenance_records: list[dict[str, Any]] = []
    for w in ("W50", "W100"):
        lo, hi = WINDOWS[w]
        for t in BUDGETS:
            for q in qorder_str:
                if t == 10:
                    p10_top10 = fixed_prefix_top10[10][q]
                    nd = ndcg_at_k(p10_top10, qrels[q], k=10)
                    rc = recall_at_k(p10_top10, qrels[q], k=10)
                    random_metrics[(w, t, q)] = {
                        "ndcg10_per_seed": {s: nd for s in RANDOM_SEEDS},
                        "recall10_per_seed": {s: rc for s in RANDOM_SEEDS},
                        "ndcg10_mean": nd,
                        "recall10_mean": rc,
                        "ndcg10_seed_sd": 0.0,
                    }
                else:
                    p10 = pools_by_q[q][:10]
                    w_cands = [c for c in pools_by_q[q] if lo <= c["rrf_rank"] <= hi]
                    nd_seeds: dict[int, float] = {}
                    rc_seeds: dict[int, float] = {}
                    for sd in RANDOM_SEEDS:
                        rand_m, rkey, rdig, rent = random_t_select(w, q, t, sd, w_cands)
                        comb = p10 + rand_m
                        if len(comb) != t or len({c["doc_id"] for c in comb}) != t:
                            raise SystemExit(f"STOP: Random-T duplicate or count mismatch at {w} T={t} q={q} seed={sd}")
                        top10 = rerank_by_ce(comb, ce_by_q[q])
                        nd_seeds[sd] = ndcg_at_k(top10, qrels[q], k=10)
                        rc_seeds[sd] = recall_at_k(top10, qrels[q], k=10)
                        random_provenance_records.append(
                            {
                                "window": w,
                                "query_id": q,
                                "T": t,
                                "seed": sd,
                                "key": rkey,
                                "sha256": rdig,
                                "entropy": str(rent),
                                "selected_doc_ids": [c["doc_id"] for c in rand_m],
                            }
                        )
                    nd_vals = [nd_seeds[s] for s in RANDOM_SEEDS]
                    rc_vals = [rc_seeds[s] for s in RANDOM_SEEDS]
                    random_metrics[(w, t, q)] = {
                        "ndcg10_per_seed": nd_seeds,
                        "recall10_per_seed": rc_seeds,
                        "ndcg10_mean": statistics.mean(nd_vals),
                        "recall10_mean": statistics.mean(rc_vals),
                        "ndcg10_seed_sd": statistics.stdev(nd_vals),
                    }

    # Verify Random seeds 0-4 do not produce identical selections across all combinations
    for w in ("W50", "W100"):
        for t in (15, 20, 30):
            by_seed_all = {
                sd: tuple(
                    tuple(rec["selected_doc_ids"])
                    for rec in random_provenance_records
                    if rec["window"] == w and rec["T"] == t and rec["seed"] == sd
                )
                for sd in RANDOM_SEEDS
            }
            if len(set(by_seed_all.values())) < 5:
                raise SystemExit(f"STOP: Random seeds collapsed for {w} T={t}")

    # Step 5: Level 2 statistical comparisons (W50 primary family & W100 exploratory family)
    split_queries = {
        "ALL": qorder_str,
        "TRAIN": [q for q in qorder_str if split_by_query[q] == "TRAIN"],
        "VALIDATION": [q for q in qorder_str if split_by_query[q] == "VALIDATION"],
    }
    preflight_map = {(r["split"], r["window"], r["rule"], r["budget_T"]): r for r in preflight_rows}

    def build_rule_comparison_table(window: str, level_id: int) -> tuple[list[dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        all_primary_raw_p: list[float] = []
        all_primary_keys: list[tuple[str, str, int]] = []
        computed: dict[tuple[str, str, int], dict[str, Any]] = {}

        # Order rules & budgets cleanly; RNG streams follow addendum §8.1.B exact item mapping
        for sp_name in ("ALL", "TRAIN", "VALIDATION"):
            sp_qs = split_queries[sp_name]
            sp_idx = SPLIT_INDEX[sp_name]
            for rule in RULES:
                for t in BUDGETS:
                    pf = preflight_map[(sp_name, window, rule, t)]
                    rule_nd = np.asarray([rule_metrics[(window, rule, t, q)]["ndcg10"] for q in sp_qs], dtype=np.float64)
                    rule_rc = np.asarray([rule_metrics[(window, rule, t, q)]["recall10"] for q in sp_qs], dtype=np.float64)
                    fp_nd = np.asarray([ndcg_at_k(fixed_prefix_top10[t][q], qrels[q], k=10) for q in sp_qs], dtype=np.float64)
                    rand_nd = np.asarray([random_metrics[(window, t, q)]["ndcg10_mean"] for q in sp_qs], dtype=np.float64)
                    mean_pairs = statistics.mean(rule_metrics[(window, rule, t, q)]["reranked_pairs"] for q in sp_qs)

                    d_fp = rule_nd - fp_nd
                    d_rand = rule_nd - rand_nd
                    obs_fp = float(np.mean(d_fp))
                    obs_rand = float(np.mean(d_rand))

                    if rule in RULE_ITEM_INDEX and t in BUDGET_ITEM_INDEX:
                        item_idx = RULE_ITEM_INDEX[rule] * 3 + BUDGET_ITEM_INDEX[t]
                        rng_b = spawn_rng(level_id, 1, sp_idx, item_idx, used_spawn_keys)
                        rng_p = spawn_rng(level_id, 2, sp_idx, item_idx, used_spawn_keys)
                        rng_r = spawn_rng(level_id, 3, sp_idx, item_idx, used_spawn_keys)
                        ci_lo, ci_hi = paired_bootstrap_ci(d_fp, rng_b)
                        raw_p = paired_sign_flip_pvalue(d_fp, obs_fp, rng_p)
                        r_ci_lo, r_ci_hi = paired_bootstrap_ci(d_rand, rng_r)
                        sd_fp = float(np.std(d_fp, ddof=1))
                        mde_val = MDE_CONST * sd_fp / math.sqrt(len(sp_qs))
                        if sp_name == "ALL":
                            all_primary_raw_p.append(raw_p)
                            all_primary_keys.append((sp_name, rule, t))
                    else:
                        ci_lo = ci_hi = raw_p = r_ci_lo = r_ci_hi = mde_val = ""

                    computed[(sp_name, rule, t)] = {
                        "split": sp_name,
                        "window": window,
                        "rule": rule,
                        "budget_T": t,
                        "mean_ndcg10": float(np.mean(rule_nd)),
                        "mean_recall10": float(np.mean(rule_rc)),
                        "mean_reranked_pairs": mean_pairs,
                        "fallback_count": pf["fallback_slots"],
                        "overall_fallback_rate": pf["overall_fallback_rate"],
                        "mean_query_fallback_rate": pf["mean_query_fallback_rate"],
                        "degenerate_flag": pf["degenerate_flag"],
                        "delta_vs_fixed_prefix": obs_fp,
                        "ci95_lower": ci_lo,
                        "ci95_upper": ci_hi,
                        "raw_p": raw_p,
                        "holm_p": "",
                        "delta_vs_random": obs_rand,
                        "delta_vs_random_ci95_lower": r_ci_lo,
                        "delta_vs_random_ci95_upper": r_ci_hi,
                        "mde_preliminary": mde_val,
                        "decision_status": "",
                    }

        # Apply Holm across the exact 9 tests on ALL (retaining any DEGENERATE cells!)
        assert len(all_primary_raw_p) == 9
        holm_vals = holm_adjust(all_primary_raw_p)
        for key, hp in zip(all_primary_keys, holm_vals):
            computed[key]["holm_p"] = hp

        # Evaluate 4 registered decision criteria for W50 primary (and record NOT_IN_PRIMARY_DECISION for W100)
        criteria_summary: dict[tuple[str, int], dict[str, Any]] = {}
        for rule in ("R1", "R2", "R3"):
            for t in (15, 20, 30):
                rec_all = computed[("ALL", rule, t)]
                rec_tr = computed[("TRAIN", rule, t)]
                rec_va = computed[("VALIDATION", rule, t)]
                if window == "W100":
                    for sp_n in ("ALL", "TRAIN", "VALIDATION"):
                        computed[(sp_n, rule, t)]["decision_status"] = "EXPLORATORY_W100_NOT_IN_CRITERIA"
                    continue
                c1 = (not rec_all["degenerate_flag"]) and (rec_all["delta_vs_fixed_prefix"] > 0) and (rec_all["holm_p"] < ALPHA)
                c2 = rec_all["delta_vs_random"] > 0
                c3 = (rec_tr["delta_vs_fixed_prefix"] > 0) and (rec_va["delta_vs_fixed_prefix"] > 0)
                c4 = rec_all["delta_vs_fixed_prefix"] >= rec_all["mde_preliminary"]
                retained = c1 and c2 and c3 and c4
                status_str = "RETAINED" if retained else ("DEGENERATE_FAIL_C1" if rec_all["degenerate_flag"] else "REJECTED")
                for sp_n in ("ALL", "TRAIN", "VALIDATION"):
                    computed[(sp_n, rule, t)]["decision_status"] = status_str
                criteria_summary[(rule, t)] = {
                    "c1_non_degenerate_pos_holm_lt_005": bool(c1),
                    "c2_pos_vs_random_mean": bool(c2),
                    "c3_pos_train_and_validation": bool(c3),
                    "c4_ge_mde_preliminary": bool(c4),
                    "retained": bool(retained),
                    "degenerate": bool(rec_all["degenerate_flag"]),
                }

        for sp_n in ("ALL", "TRAIN", "VALIDATION"):
            for rule in RULES:
                for t in BUDGETS:
                    if not computed[(sp_n, rule, t)]["decision_status"]:
                        computed[(sp_n, rule, t)]["decision_status"] = "CONTROL_R4" if rule == "R4" else "BASELINE_T10"
                    rows.append(computed[(sp_n, rule, t)])
        return rows, criteria_summary

    w50_rows, w50_criteria = build_rule_comparison_table("W50", 2)
    w100_rows, _ = build_rule_comparison_table("W100", 3)

    # Also build per_query_deltas.csv (query_id strictly str, sorted cleanly)
    per_query_rows: list[dict[str, Any]] = []
    for w in ("W50", "W100"):
        for rule in RULES:
            for t in BUDGETS:
                m = t - 10
                for q in qorder_str:
                    rm = rule_metrics[(w, rule, t, q)]
                    fp_nd = ndcg_at_k(fixed_prefix_top10[t][q], qrels[q], k=10)
                    rand_info = random_metrics[(w, t, q)]
                    per_query_rows.append(
                        {
                            "split": split_by_query[q],
                            "query_id": q,
                            "window": w,
                            "rule": rule,
                            "budget_T": t,
                            "rule_ndcg10": rm["ndcg10"],
                            "rule_recall10": rm["recall10"],
                            "fixed_prefix_ndcg10": fp_nd,
                            "delta_vs_fixed_prefix_ndcg10": rm["ndcg10"] - fp_nd,
                            "random_seed0_ndcg10": rand_info["ndcg10_per_seed"][0],
                            "random_seed1_ndcg10": rand_info["ndcg10_per_seed"][1],
                            "random_seed2_ndcg10": rand_info["ndcg10_per_seed"][2],
                            "random_seed3_ndcg10": rand_info["ndcg10_per_seed"][3],
                            "random_seed4_ndcg10": rand_info["ndcg10_per_seed"][4],
                            "random_mean_ndcg10": rand_info["ndcg10_mean"],
                            "random_seed_sd_ndcg10": rand_info["ndcg10_seed_sd"],
                            "delta_vs_random_mean_ndcg10": rm["ndcg10"] - rand_info["ndcg10_mean"],
                            "reranked_pairs": rm["reranked_pairs"],
                            "fallback_count": rm["fallback_count"],
                            "fallback_rate": (rm["fallback_count"] / m) if m > 0 else 0.0,
                            "selected_doc_ids": json.dumps(rm["selected_ids"]),
                            "fallback_doc_ids": json.dumps(rm["fallback_ids"]),
                        }
                    )

    # Also build Random baseline summary rows for report (mean & cross-seed SD separate from query SD)
    random_summary_rows: list[dict[str, Any]] = []
    for w in ("W50", "W100"):
        for t in BUDGETS:
            for sp_name in ("ALL", "TRAIN", "VALIDATION"):
                sp_qs = split_queries[sp_name]
                seed_means = [
                    statistics.mean(random_metrics[(w, t, q)]["ndcg10_per_seed"][sd] for q in sp_qs)
                    for sd in RANDOM_SEEDS
                ]
                seed_rec_means = [
                    statistics.mean(random_metrics[(w, t, q)]["recall10_per_seed"][sd] for q in sp_qs)
                    for sd in RANDOM_SEEDS
                ]
                random_summary_rows.append(
                    {
                        "split": sp_name,
                        "window": w,
                        "budget_T": t,
                        "random_mean_ndcg10": statistics.mean(seed_means),
                        "random_cross_seed_sd_ndcg10": statistics.stdev(seed_means) if t > 10 else 0.0,
                        "random_mean_recall10": statistics.mean(seed_rec_means),
                    }
                )

    any_retained = any(v["retained"] for v in w50_criteria.values())
    registered_conclusion = (
        "At least one rule satisfied all four pre-registered retention criteria."
        if any_retained
        else "Within SciFact Development, the registered sparse–dense features and candidate-level rules did not identify candidates that outperform Fixed Prefix under the same reranking budget."
    )

    # Build cs_d_summary.json & improvement_2b_cs_d_report.md
    summary_payload = {
        "protocol_version": PROTOCOL_VERSION,
        "frozen_protocol_sha256": artifact_hash_records["frozen_protocol"]["observed_raw_sha256"],
        "rng_addendum_sha256": artifact_hash_records["rng_addendum"]["observed_raw_sha256"],
        "owner_approval_date": "2026-12-09",
        "owner_confirmations": OWNER_CONFIRMATIONS,
        "split_counts": {"ALL": N_DEV, "TRAIN": N_TRAIN, "VALIDATION": N_VAL},
        "candidate_counts": {
            "total_pairs": TOTAL_PAIRS,
            "pool_size": POOL_SIZE,
            "non_terminal_margin_count": non_term_cnt,
            "terminal_missing_margin_count": term_cnt,
        },
        "feature_contract": ["rrf_rank", "bm25_rank", "dense_rank", "abs_disp", "signed_disp", "rrf_margin"],
        "windows": WINDOWS,
        "rules": {"R1": "+signed_disp", "R2": "-signed_disp", "R3": "abs_disp", "R4": "-rrf_rank"},
        "budgets": list(BUDGETS),
        "rng_stream_count": len(used_spawn_keys),
        "rng_spawn_keys_used": sorted(list(k) for k in used_spawn_keys),
        "holm_families": {
            "level1_primary_W50": {"size": 3, "features": list(LEVEL1_FEATURES)},
            "level2_primary_W50_ALL": {"size": 9, "note": "R1..R3 x T=15,20,30 including DEGENERATE cells"},
            "level2_exploratory_W100_ALL": {"size": 9, "note": "separate exploratory family"},
        },
        "level1_results": enrichment_strat_rows,
        "level2_w50_all_results": [r for r in w50_rows if r["split"] == "ALL" and r["rule"] in ("R1", "R2", "R3") and r["budget_T"] > 10],
        "decision_criteria_by_cell": {f"{k[0]}_T{k[1]}": v for k, v in w50_criteria.items()},
        "any_rule_retained": any_retained,
        "registered_conclusion": registered_conclusion,
        "execution_status": "COMPLETED_WITH_DEVIATIONS",
        "research_acceptance": "Exploratory diagnostic study on SciFact Development; not learned selector validation or external generalization",
    }

    # Failure cases: top negative deltas in W50 ALL for R1/R2/R3 at T=20
    t20_deltas = [
        (r["rule"], r["delta_vs_fixed_prefix"], r["holm_p"], r["overall_fallback_rate"], r["degenerate_flag"])
        for r in w50_rows
        if r["split"] == "ALL" and r["budget_T"] == 20 and r["rule"] in ("R1", "R2", "R3")
    ]
    worst_q_lines = []
    for rule in ("R1", "R2", "R3"):
        q_diffs = sorted(
            [(q, rule_metrics[("W50", rule, 20, q)]["ndcg10"] - ndcg_at_k(fixed_prefix_top10[20][q], qrels[q], k=10)) for q in qorder_str],
            key=lambda x: (x[1], int(x[0])),
        )[:5]
        worst_q_lines.append(f"- `{rule}` (`W50`, `T=20`) worst 5 queries vs Fixed Prefix-20: " + ", ".join(f"`q={q}` ({d:+.4f})" for q, d in q_diffs))

    l1_lines = [
        "| Feature | Window | Eligible Q | Eligible Pairs | Macro AUC(f) | Macro AUC(-rrf_rank) | Mean ΔAUC | 95% CI | Raw p | Holm p | Status |",
        "|:---|:---|---:|---:|---:|---:|---:|:---|---:|---:|:---|",
    ]
    for r in enrichment_strat_rows:
        l1_lines.append(
            f"| {r['feature']} | {r['window']} | {r['eligible_query_count']} | {r['eligible_pair_count']} | "
            f"{r['auc_strat_feature_macro']:.6f} | {r['auc_strat_rrf_reference_macro']:.6f} | "
            f"{r['mean_delta_auc']:+.6f} | [{r['ci95_lower']:+.6f}, {r['ci95_upper']:+.6f}] | "
            f"{r['raw_p']:.4g} | {r['holm_p']:.4g} | {r['status']} |"
        )

    l2_lines = [
        "| Rule | T | Mean nDCG@10 | Mean Recall@10 | Pairs/Q | Fallback Rate | Degenerate | Δ vs Fixed [95% CI] | Raw p | Holm p | Δ vs Random [95% Desc CI] | MDE | Decision |",
        "|:---|---:|---:|---:|---:|---:|:---:|:---|---:|---:|:---|---:|:---|",
    ]
    for r in w50_rows:
        if r["split"] != "ALL":
            continue
        if r["rule"] in ("R1", "R2", "R3") and r["budget_T"] > 10:
            l2_lines.append(
                f"| {r['rule']} | {r['budget_T']} | {r['mean_ndcg10']:.6f} | {r['mean_recall10']:.6f} | {r['mean_reranked_pairs']:.1f} | "
                f"{r['overall_fallback_rate']:.4f} | {r['degenerate_flag']} | "
                f"{r['delta_vs_fixed_prefix']:+.6f} [{r['ci95_lower']:+.6f}, {r['ci95_upper']:+.6f}] | "
                f"{r['raw_p']:.4g} | {r['holm_p']:.4g} | "
                f"{r['delta_vs_random']:+.6f} [{r['delta_vs_random_ci95_lower']:+.6f}, {r['delta_vs_random_ci95_upper']:+.6f}] | "
                f"{r['mde_preliminary']:.6f} | {r['decision_status']} |"
            )
        elif r["rule"] == "R4":
            l2_lines.append(
                f"| R4 (Fixed) | {r['budget_T']} | {r['mean_ndcg10']:.6f} | {r['mean_recall10']:.6f} | {r['mean_reranked_pairs']:.1f} | "
                f"0.0000 | False | +0.000000 | — | — | — | — | CONTROL_R4 |"
            )

    rand_lines = [
        "| Window | T | All-809 Random Mean nDCG@10 | Cross-Seed SD (seeds 0–4) | All-809 Random Mean Recall@10 |",
        "|:---|---:|---:|---:|---:|",
    ]
    for r in random_summary_rows:
        if r["split"] == "ALL":
            rand_lines.append(
                f"| {r['window']} | {r['budget_T']} | {r['random_mean_ndcg10']:.6f} | {r['random_cross_seed_sd_ndcg10']:.6f} | {r['random_mean_recall10']:.6f} |"
            )

    l2_diag_lines = [
        "| Bin / Window | Qrels Positives | Unique Queries | CE-Promoted (L1=1) | Promotion Rate |",
        "|:---|---:|---:|---:|---:|",
    ]
    for r in l2_rows:
        l2_diag_lines.append(
            f"| {r['bin_or_window']} | {r['qrels_positive_count']} | {r['unique_query_count']} | {r['ce_promoted_l1_count']} | {r['l2_promotion_rate']:.4f} |"
        )

    report_text = "\n".join(
        [
            "# PoolAdapt Improvement 2B — CS-D v4 Diagnostic Study Report",
            "",
            "## 1. Status & Governance",
            "- **Execution Status:** `COMPLETED_WITH_DEVIATIONS` (pre-execution RNG clarification addendum approved by owner on `2026-12-09`; zero change to hypotheses, features, windows, rules, statistical families, or decision criteria).",
            "- **Scope:** SciFact Development only (`ALL=809`, `TRAIN=647`, `VALIDATION=162`, `80,900` pairs). `TEST` (`300` queries) strictly locked and untouched. No CE inference, no model loading, no model training.",
            "- **Research Interpretation:** Diagnostic study only; does not establish learned selector effectiveness or external generalization (`VALIDATION` was used in CS1 and `K=20` selection).",
            "",
            "## 2. Protocol, Addendum & Input Provenance",
            f"- **Frozen Protocol:** `CS-D v4` (`cs_d_protocol.md`, SHA-256 `{artifact_hash_records['frozen_protocol']['observed_raw_sha256']}`).",
            f"- **RNG Addendum:** `cs_d_rng_addendum.md` (SHA-256 `{artifact_hash_records['rng_addendum']['observed_raw_sha256']}`, `APPROVED_BY_OWNER` on `2026-12-09`; `candidate_id == doc_id` string-preserved; `proc=3` descriptive CI enabled).",
            f"- **Candidate Features:** `candidate_features.csv` (SHA-256 `{cand_raw_sha}`, verified raw match). **`local_rrf_margin`:** verified against `experiments/run_candidate_logging.py:50` (`rrf_score[i] - rrf_score[i+1]`, `80,091` non-terminal / `809` terminal blank, `max_abs_err={max_margin_err:.3e}`). Provenance caveat: generating script commit/hash not recorded in `metadata.json`.",
            f"- **CE Cache:** `cs1_cross_encoder_cache_scores.csv` (`OBSERVED_ONLY`: raw `{ce_raw_sha}`, LF `{ce_lf_sha}`).",
            "",
            "## 3. Level 1 — Enrichment (`W50` Primary Bins: `11-20`, `21-30`, `31-50`)",
            "*(Interpretation: incremental discrimination of `L1` CE-promoted candidates beyond coarse RRF-rank bin stratification; L1 is Cross-Encoder behavior, not relevance ground truth.)*",
            "",
            *l1_lines,
            "",
            "### L2 Conditional Qrels-Positive Diagnostic (Descriptive Only)",
            *l2_diag_lines,
            "",
            "## 4. Level 2 — Matched-Budget Rule Comparison (`W50` Primary, `ALL=809`)",
            "*(Registered primary family: 9 tests `R1..R3 x T={15,20,30}` vs Fixed Prefix-T, Holm-adjusted across all 9 tests; `proc=3` Rule-vs-Random CI is descriptive only with no p-value or Holm adjustment.)*",
            "",
            *l2_lines,
            "",
            "### Random-T Baseline Summary (`ALL=809`, Seeds `0..4`, Seed SD Separate from Query Variability)",
            *rand_lines,
            "",
            "## 5. Failure Cases & Registered Decision Conclusion",
            f"**Registered Conclusion:** {registered_conclusion}",
            "",
            *worst_q_lines,
            "",
            "## 6. Limitations",
            "- SciFact Development only (`809` queries; `35` zero-positive pools: `29` TRAIN, `6` VALIDATION); `TEST=300` untouched.",
            "- Single Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`); CE cache hash `OBSERVED_ONLY`.",
            "- Qrels are positive-only; `UNJUDGED` candidates are never treated as verified negatives.",
            "- `L1` measures CE teacher promotion, not ground-truth relevance; `W50` and `VALIDATION` were previously inspected in CS1.",
            "- Coarse RRF bin stratification retains residual within-bin rank confounding; `MDE` (`2.8 * SD / sqrt(n)`) is a preliminary heuristic, not formal power analysis.",
            "- Reranked pairs/query is a cost proxy, not measured end-to-end latency.",
            "",
        ]
    )

    # Validate all 7 CSV tables in memory before writing ANY file
    csv_specs = [
        ("preflight_fallback.csv", preflight_rows),
        ("enrichment_stratified.csv", enrichment_strat_rows),
        ("enrichment_descriptive.csv", enrichment_desc_rows),
        ("rule_comparison.csv", w50_rows),
        ("rule_comparison_w100_exploratory.csv", w100_rows),
        ("per_query_deltas.csv", per_query_rows),
        ("l2_positive_diagnostic.csv", l2_rows),
    ]
    validated = [(name, rows, validate_csv_rows(name, rows)) for name, rows in csv_specs]

    # Exclusive directory creation and exclusive file writes
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    for name, rows, fields in validated:
        write_csv_exclusive(OUT_DIR / name, rows, fields)
    write_text_exclusive(OUT_DIR / "cs_d_summary.json", json.dumps(summary_payload, indent=2) + "\n")
    write_text_exclusive(OUT_DIR / "improvement_2b_cs_d_report.md", report_text)

    # Post-execution validation gates (Section 17)
    for name, _, _ in validated:
        assert (OUT_DIR / name).stat().st_size > 0
    assert (OUT_DIR / "cs_d_summary.json").stat().st_size > 0
    assert (OUT_DIR / "improvement_2b_cs_d_report.md").stat().st_size > 0
    assert len(used_spawn_keys) == (3 * 2) + (2 * 3 * 9 * 3)  # 6 (Level 1) + 162 (Level 2 W50 & Level 3 W100) = 168

    head_after = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    worktree_after = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
    script_path = Path(__file__).resolve()
    non_manifest_outputs = [name for name, _, _ in validated] + ["cs_d_summary.json", "improvement_2b_cs_d_report.md"]

    manifest_payload = {
        "protocol_version": PROTOCOL_VERSION,
        "frozen_artifacts": artifact_hash_records,
        "owner_confirmations": OWNER_CONFIRMATIONS,
        "deviations": [
            {
                "description": "Pre-execution RNG clarification for Random-T derivation and bootstrap/permutation stream mapping.",
                "scope": "RNG only",
                "impact": "no change to hypothesis, features, windows, rules, statistical families or decision criteria",
            },
            {
                "description": "Owner confirmation of doc_id as canonical candidate_id and string-preserving ID reads.",
                "scope": "Schema identifier mapping",
                "impact": "no change to hypothesis, features, windows, rules, statistical families or decision criteria",
            },
            {
                "description": "Owner confirmation to run proc=3 descriptive Rule-vs-Random-mean bootstrap 95% CI (delta_vs_random_ci95_lower/upper).",
                "scope": "Additive descriptive CI columns only; no p-value, no Holm, no criterion change",
                "impact": "no change to hypothesis, features, windows, rules, statistical families or decision criteria",
            },
        ],
        "repository": {
            "root": str(ROOT),
            "branch": branch_name,
            "head_before": head_before,
            "head_after": head_after,
            "worktree_status_before": worktree_before,
            "worktree_status_before_untracked_all_count": len(worktree_before_all),
            "worktree_status_after": worktree_after,
        },
        "inputs": {
            "candidate_features": {"path": str(cand_path), "raw_sha256": cand_raw_sha, "lf_sha256": cand_lf_sha, "status": "VERIFIED"},
            "ce_scores_cache": {"path": str(ce_path), "raw_sha256": ce_raw_sha, "lf_sha256": ce_lf_sha, "status": "OBSERVED_ONLY"},
            "canonical_table": {"path": str(canon_path), "raw_sha256": canon_raw_sha, "lf_sha256": canon_lf_sha, "status": "VERIFIED"},
            "train_query_ids": {"path": str(train_ids_path), "raw_sha256": sha256_bytes(train_ids_path)},
            "validation_query_ids": {"path": str(val_ids_path), "raw_sha256": sha256_bytes(val_ids_path)},
            "train_qrels": {"path": str(train_qrels_path), "raw_sha256": sha256_bytes(train_qrels_path)},
            "validation_qrels": {"path": str(val_qrels_path), "raw_sha256": sha256_bytes(val_qrels_path)},
        },
        "local_rrf_margin_verification": {
            "source": "experiments/run_candidate_logging.py:50; src/retrieval/rrf.py:34-37",
            "formula": "local_rrf_margin[i] = rrf_score[i] - rrf_score[i+1] (terminal rank 100 blank)",
            "non_terminal_count": non_term_cnt,
            "terminal_null_count": term_cnt,
            "max_abs_err": max_margin_err,
            "provenance_caveat": "metadata.json does not record generating script commit or SHA-256",
        },
        "script": {"path": str(script_path), "sha256": sha256_bytes(script_path)},
        "command": " ".join(sys.argv),
        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "counts": {"queries_read": N_DEV, "train_queries": N_TRAIN, "validation_queries": N_VAL, "candidate_rows_read": TOTAL_PAIRS, "qrel_positive_pairs": QREL_TOTAL_POS},
        "test_lock": "STRICTLY LOCKED — NO TEST DATA ACCESSED",
        "rng": {
            "root_seed": ROOT_SEED,
            "spawn_key_count": len(used_spawn_keys),
            "spawn_keys": [list(k) for k in sorted(used_spawn_keys)],
            "random_seeds": list(RANDOM_SEEDS),
            "random_key_formula": "cs_d_v4|random|window={W}|query={query_id}|T={T}|seed={seed}",
            "random_selections_count": len(random_provenance_records),
            "random_selections": random_provenance_records,
        },
        "validations": {
            **synth_status,
            "step0_parity_and_canonical_ndcg": True,
            "r4_w50_matches_fixed_prefix": True,
            "t10_identity_all_rules": True,
            "random_5_seeds_distinct": True,
            "holm_all_9_retained": True,
        },
        "outputs": {name: sha256_bytes(OUT_DIR / name) for name in non_manifest_outputs},
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_status": "COMPLETED_WITH_DEVIATIONS",
        "exit_code": 0,
    }
    write_text_exclusive(OUT_DIR / "manifest.json", json.dumps(manifest_payload, indent=2) + "\n")
    print(json.dumps({"status": "COMPLETED_WITH_DEVIATIONS", "output_dir": str(OUT_DIR), "rng_streams": len(used_spawn_keys), "any_rule_retained": any_retained}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
