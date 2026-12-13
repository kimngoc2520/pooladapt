# PoolAdapt CS2.4 — Evaluation & Leakage-Prevention Protocol (SciFact Development)

**Status:** **DRAFT FOR RESEARCH-OWNER REVIEW — NOT FROZEN / NOT APPROVED**  
**Scope:** Decision E for PoolAdapt CS2 (`improvement/improvement_2b/`), SciFact Development (`TRAIN=647`, `VALIDATION=162`).  
**Authority:** Proposed evaluation protocol awaiting research-owner sign-off.

---

## 1. Query-Level Split Separation & TEST Lock (`[VE]`)

- **Locked Development Split (`809` queries, `80,900` pairs)**:
  - `TRAIN = 647` queries (`64,700` pairs) — `data/scifact/splits/train_query_ids.txt`
  - `VALIDATION = 162` queries (`16,200` pairs) — `data/scifact/splits/validation_query_ids.txt`
  - `TEST = 300` queries — strictly locked and **inaccessible** throughout CS2 development, feature selection, calibration, and model selection (`data/scifact/splits/split_metadata.json`: `overlap_count=0`, `test_overlap_count=0`).
- **Rule**: No candidate-pair splitting; all splits, cross-validation folds, and paired evaluations operate strictly at the `query_id` level.

---

## 2. GroupKFold Development Policy (`[PROPOSAL]`)

- **CV Design on `TRAIN=647`**: Use deterministic 5-fold `GroupKFold` / `StratifiedGroupKFold` grouped by `query_id` (CS2.1 verified that a 5-fold query-level partition yields `134–143` in-pool positives and `120–127` positive queries per fold).
- **Hyperparameter & Feature Ablation Discipline**: All hyperparameter selection, ablation comparisons (`Candidate-only` vs `Candidate+Pool`), and early stopping **must** occur exclusively inside `TRAIN=647` GroupKFold OOF validation, **not** by iteratively tuning on `VALIDATION=162`.
- **Single-Pass `VALIDATION=162` Role**: After freezing candidate model configuration on `TRAIN` CV, fit once on `TRAIN=647` (without touching `VALIDATION` labels/features during fit) and evaluate once on held-out `VALIDATION=162`.

---

## 3. Preprocessing & Fitting Isolation (`[PROPOSAL]`)

1. **Global transformers (`SimpleImputer`, `StandardScaler`, feature encoders)**: Fit **exclusively** on the active `TRAIN` fold (`TRAIN_fold` during CV; `TRAIN=647` for final validation run). Apply `.transform()` unchanged to `VAL_fold` / `VALIDATION=162`.
2. **Within-pool transformers (`rrf_score_z_pool`, `bm25_score_z_in_present`, etc.)**: Computed **independently per query** using only that single query's $N=100$ candidate pool (`0` cross-query or cross-split dependence).
3. **Zero label leakage**: `qrels` and `ce_score` are never read by feature builders (`qrels_read_by_feature_extractor = false`).

---

## 4. Matched-Budget Comparison & Baselines (`[PROPOSAL]`)

For any candidate-level selector choosing subset $S$ of size $K$ (primary pilot `K=20`; sensitivity `K in {10, 30, 50}`):
- **Reranking Simulation (No New CE Inference)**: Rank the selected subset $S$ using the verified pointwise cache `improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv` with deterministic tie-break (`ce_score` desc, `rrf_rank` asc, `doc_id` asc) and evaluate the resulting top-10 (`@10`) using read-only `src/evaluation/retrieval_metrics.py` (`ndcg_at_k`, `recall_at_k`, `mrr_at_k`).
- **Mandatory Baselines (Exact Same `K` & Query Set)**:
  1. **Fixed `RRF Prefix-K`** (at matched $K$, e.g. `RRF Prefix-20` = `0.712397` dev `nDCG@10`).
  2. **Fixed `RRF Prefix-10`** (`0.705268` dev `nDCG@10`, minimum rerank cost baseline).
  3. **Full Rerank (`K=100`)** (`0.706328` dev `nDCG@10`, maximum rerank cost reference).
  4. **Random Selection (`K`)** (200 seeded draws, `seed=42`, reranked by CE).
  5. **Cost-matched random/unconditioned selector baseline** (at matched $K$ distribution).
  6. **`Oracle-Qrels(K)`** (reported strictly as a **non-deployable theoretical upper bound**, never as a model target/competitor).
- **2A Separation**: Do not alter or re-score 2A's query-level budget selector (`improvement/improvement_2/` or `src/pooladapt/selector.py`).

---

## 5. Paired Statistical Analysis & Failure Analysis (`[PROPOSAL]`)

- **Query Alignment**: Sort all per-query metrics in canonical numeric order (`sorted(query_ids, key=lambda q: int(q))`) and assert identical key sets and ordering before any paired test (`cs1_analysis.py` F3 convention).
- **Paired Bootstrap CI**: Report mean paired `nDCG@10` / `Recall@10` / `MRR@10` differences vs. matched `RRF Prefix-K` and `Full Rerank` with **10,000 paired bootstrap resamples**, percentile 95% CI, using a fresh `random.Random(42)` per comparison.
- **Preliminary MDE Context**: Report `SD_diff` and preliminary MDE context on `VALIDATION=162` / OOF without treating preliminary MDE as a post-hoc stop/go rule.
- **Mandatory Failure & Subgroup Diagnostics (Descriptive, All Queries Retained in Main Metrics)**:
  1. Performance on all `162` VALIDATION queries vs. the `156` positive-in-pool queries vs. `6` zero-positive queries.
  2. Promotion/displacement breakdown (`outside`, `promoted`, `lost`, `retained`, `net`, `nonrelevant_entering`, `nonrelevant_displaced` relative to `RRF Prefix-10` and `RRF Prefix-K`).
  3. Retriever-source subgroup breakdown (`bm25_only`, `dense_only`, `both_present`).
  4. Near-tie CE boundary audit (`gap < 1e-3`, verified `4` queries across full dev in CS1).

---

## 6. Inference-Time Availability, Reproducibility & Provenance (`[VE]` / `[PROPOSAL]`)

- **Inference-Time Check**: Verify selector consumes only `query_features` (excluding `entity_count`), `pool_features` (excluding collinear `sparse_dense_agreement` where applicable), and `candidate_features` (+ within-pool normalizations), and record selector overhead separately from CE latency.
- **Provenance Manifest Requirements (Matching CS1 Standards)**:
  - Record SHA-256 hashes (raw and LF-normalized where relevant) of all inputs (`candidate_features.csv`, `cs1_cross_encoder_cache_scores.csv`, split files, qrels, scripts) and outputs.
  - Record git `head_before`, `head_after`, `pre_existing_worktree_changes`, `git_dirty_before`, `git_dirty_after`, exact CLI command, in-process return code (plus external exit-code limitation note), random seeds (`42`), and pinned package versions (`sklearn 1.8.0`, `lightgbm 4.6.0`, `xgboost 3.1.2`, `numpy 2.3.5`, `pandas 2.3.3`).
- **No TEST Access**: Any script referencing `test.tsv`, `test_query_ids.txt`, or `results/phase2/evaluation/final_gpu/` is strictly forbidden during CS2.
