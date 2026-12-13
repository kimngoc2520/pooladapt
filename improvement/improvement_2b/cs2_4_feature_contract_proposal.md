# PoolAdapt CS2.4 — Proposed Inference-Time Feature Contract (SciFact)

**Status:** **DRAFT FOR RESEARCH-OWNER REVIEW — NOT FROZEN / NOT APPROVED**  
**Scope:** Decision D for PoolAdapt CS2 (`improvement/improvement_2b/`).  
**Constraint:** Proposal only. **Do NOT modify `results/phase2/01_candidate_logging/*.csv`, `src/pooladapt/features.py`, or `src/pooladapt/selector.py` (`FROZEN_FEATURES`).**

---

## 1. Existing Pre-Reranking Feature Inventory & Known Issues (`[VE]`)

All counts below are verified in CS2.1 read-only audit on `results/phase2/01_candidate_logging/{candidate_features,query_features,pool_features}.csv` (`809` queries, `80,900` rows; `metadata.json` confirms `qrels_read_by_feature_extractor = false`):

1. **`entity_count` (`query_features.csv`)**: Missing in `809/809` (`100.00%` blank) (`metadata.json`: `"unavailable; blank"`).
2. **`sparse_dense_agreement` & `sparse_dense_disagreement` (`pool_features.csv`)**: Exact linear complement across all `809` queries (`max |agreement + disagreement - 1.0| = 0.0`).
3. **Single-retriever missingness (`candidate_features.csv`)**:
   - `bm25_rank`, `bm25_score` missing in `29,006 / 80,900` (`35.85%` — Dense-only candidates).
   - `dense_rank`, `dense_score` missing in `28,821 / 80,900` (`35.63%` — BM25-only candidates).
   - `both_present = 23,073` (`28.52%`), `bm25_only = 28,821`, `dense_only = 29,006`, `neither = 0`.
4. **`rank_displacement` (`candidate_features.csv`)**: Missing in `57,827 / 80,900` (`71.48%` — blank whenever either BM25 or Dense rank is absent).
5. **`local_rrf_margin` (`candidate_features.csv`)**: Missing in `809 / 80,900` (`1.00%` — blank exclusively at `rrf_rank == 100`, where no `rrf_rank + 1` exists).
6. **Within-query constancy (`query_features.csv`, `pool_features.csv`)**: Zero variance across the 100 candidates inside every query (`0/809` queries vary); cannot score/rank candidates in linear models without candidate-level terms or explicit interactions.

---

## 2. Proposed Five-Group Inference-Time Feature Schema (`[PROPOSAL]`)

All features below are computable **strictly before Cross-Encoder reranking** from a single query and its $N=100$ hybrid pool.

### Group 1 — Candidate-Level Raw Features & Structural Missingness Flags
| Feature Name | Source | Missingness Handling (Linear / LR) | Missingness Handling (GBDT / LightGBM) |
|:---|:---|:---|:---|
| `rrf_rank` | `candidate_features.csv` (`1..100`, 0% missing) | Raw + global scaler (fit `TRAIN` only) | Raw |
| `rrf_score` | `candidate_features.csv` (0% missing) | Raw + global scaler (fit `TRAIN` only) | Raw |
| `bm25_rank` | `candidate_features.csv` (35.85% missing) | Pair with `is_missing_bm25`; impute sentinel (e.g., `101` or `TRAIN` median) + scaler | Native `NaN` + `is_missing_bm25` |
| `bm25_score` | `candidate_features.csv` (35.85% missing) | Pair with `is_missing_bm25`; impute `0.0` (consistent with RRF absent contribution) or `TRAIN` median + scaler | Native `NaN` + `is_missing_bm25` |
| `dense_rank` | `candidate_features.csv` (35.63% missing) | Pair with `is_missing_dense`; impute sentinel (`101` or `TRAIN` median) + scaler | Native `NaN` + `is_missing_dense` |
| `dense_score` | `candidate_features.csv` (35.63% missing) | Pair with `is_missing_dense`; impute `TRAIN` median (NOT `0.0` blindly since cosine min is `0.078`) + scaler | Native `NaN` + `is_missing_dense` |
| `local_rrf_margin` | `candidate_features.csv` (1.00% missing at rank 100) | Pair with `is_last_rrf_rank` (`rrf_rank==100`); impute `0.0` + scaler | Native `NaN` or `0.0` + `is_last_rrf_rank` |
| `rank_displacement` | `candidate_features.csv` (71.48% missing) | Pair with `is_missing_rank_displacement`; impute `TRAIN` median or `100` + scaler | Native `NaN` + `is_missing_rank_displacement` |
| `is_missing_bm25` | Derived (`bm25_rank is blank`) | Binary `{0, 1}` | Binary `{0, 1}` |
| `is_missing_dense` | Derived (`dense_rank is blank`) | Binary `{0, 1}` | Binary `{0, 1}` |
| `is_missing_rank_displacement` | Derived (`is_missing_bm25 or is_missing_dense`) | Omit if exactly `is_missing_bm25 + is_missing_dense` (since `neither=0` on $N=100$ pool: exact collinearity in LR!) | Binary `{0, 1}` (optional in trees) |
| `is_last_rrf_rank` | Derived (`rrf_rank == 100`) | Binary `{0, 1}` | Binary `{0, 1}` |

*Note (`[INF]`): Because `neither=0` in `candidate_features.csv`, `is_missing_bm25 + is_missing_dense == is_missing_rank_displacement` for every row; linear models must avoid including all three indicators simultaneously.*

### Group 2 — Within-Pool Normalized Candidate Features (`[PROPOSAL]`, Computed Per Single $N=100$ Pool)
*(CS2.1 confirmed these can be derived deterministically from `candidate_features.csv` with zero cross-query leakage.)*

| Proposed Feature | Definition (Strictly Within Query $q$'s $N=100$ Pool) | Missingness / Edge Case |
|:---|:---|:---|
| `rrf_score_z_pool` | `(rrf_score - mean_pool(rrf_score)) / max(std_pool(rrf_score), 1e-12)` | `0.0` if pool std $=0$ |
| `rrf_rank_rel` | `rrf_rank / 100.0` | None (`0%` missing) |
| `rrf_gap_prev` | `rrf_score(rank r-1) - rrf_score(rank r)` (gap to candidate immediately above) | `0.0` + `is_first_rrf_rank` at `rrf_rank == 1` |
| `bm25_score_z_in_present` | Z-score of `bm25_score` over BM25-present candidates in pool $q$ | `NaN` / `0.0` when `is_missing_bm25 == 1` or `<2` BM25 docs |
| `dense_score_z_in_present` | Z-score of `dense_score` over Dense-present candidates in pool $q$ | `NaN` / `0.0` when `is_missing_dense == 1` or `<2` Dense docs |
| `signed_rank_diff` | `bm25_rank - dense_rank` (captures which retriever ranked candidate higher, unlike unsigned `rank_displacement`) | Missing when either rank absent |
| `rrf_rank_vs_top1_gap` | `max_pool(rrf_score) - rrf_score` | `0.0` at `rrf_rank == 1` |

### Group 3 — Query-Level Features (`query_features.csv`, Constant Within Query)
- **Retained (`4`)**: `query_length`, `num_numeric_tokens`, `avg_idf`, `max_idf` (all 0% missing).
- **Dropped (`1`)**: `entity_count` (**100% missing** on all `809` queries; must be excluded, matching 2A amendment A1).

### Group 4 — Pool-Context Features (`pool_features.csv`, Constant Within Query)
- **Retained (`8`)**: `top1_top2_rrf_margin`, `top20_overlap`, `rank_correlation_union`, `score_entropy` *(note narrow range `4.478..4.581`, `std=0.0201`)*, `score_gini`, `redundancy`, `concentration`, `sparse_dense_disagreement` (all 0% missing).
- **Excluded for Linear Models (`1`)**: `sparse_dense_agreement` (exact linear complement `1 - sparse_dense_disagreement`, matching 2A's 12-feature amendment in `improvement/improvement_2/audit/CT2_Experiment_Protocol.md` while keeping 2A artifacts untouched).

### Group 5 — Candidate × Query/Pool Interaction Features
- **Tree models (`LightGBM` / `XGBoost`)**: Can exploit Group 1/2 × Group 3/4 interactions naturally via splits across trees (`Candidate + Pool` vs `Candidate-only` ablation).
- **Linear models (`Logistic Regression`)**: Query-only and Pool-only features have zero within-query gradient in candidate ranking; if context conditioning is tested in LR, **explicit** candidate × pool/query interaction terms (e.g., `rrf_score_z_pool * sparse_dense_disagreement`, `is_missing_bm25 * top20_overlap`) are required and must be pre-registered before fitting.

---

## 3. Explicit Leakage Blacklist (Strictly Prohibited as Scorer Inputs) (`[VE]`)

The following fields **must never** enter feature extraction, scaling, imputation, or selector scoring:
- **Post-reranking CE outputs**: `ce_score`, `ce_rank`, `rank10_minus_rank11`, or any Cross-Encoder logits/timings (`improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv`).
- **Teacher & baseline rerank rankings**: `full_rerank`, `fixed_prefix_{10,20,30,50,100}`, `teacher_top10` / Label B (`results/phase2/development_reranking/`).
- **Relevance & oracle labels**: `qrels` scores (`data/scifact/qrels/*.tsv`), `canonical_status`, `original_relevance_grade`, `M_star`, `Hard`, `Oracle-Qrels`, `Oracle-Teacher` (`results/baseline_verification/query_level_table.csv`; `cs1_oracle_by_query.csv`).
- **Post-reranking metrics & promotion outcomes**: `ndcg10_K*`, `recall10`, `mrr10`, `outside`, `promoted`, `lost`, `retained`, `net`.
- **Identifiers**: `query_id`, `doc_id`, `split` (used strictly for grouping, joining, and split isolation—never as model features).

---

## 4. Open Decisions on Feature Contract (`[BLOCK]`)
1. Approve exact ablation contrast set for CS2 (e.g., `Candidate-only` vs `Candidate + Within-Pool` vs `Candidate + Within-Pool + Query/Pool`).
2. Approve imputation/sentinel convention for missing `bm25_*`, `dense_*`, and `rank_displacement` in linear baselines.
3. Confirm whether explicit interaction terms are included in linear models or evaluated strictly via GBDT ablations.
