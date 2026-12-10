# PoolAdapt CS2.2 — Dataset-Independent Supervision Framework Specification

**Status:** Specification (CS2.2) — Methodology & Contracts Only (No model training, no objective selection, no TEST access)  
**Scope:** Improvement 2B (`improvement/improvement_2b/`), covering SciFact, FiQA, HotpotQA, and future datasets.

---

## 1. Purpose and Architectural Boundaries

This specification translates the approved CS2.2 research decisions into a formal, dataset-independent supervision framework for **candidate-level selective reranking** in PoolAdapt.

### 1.1 Approved Research Decisions (Binding)
1. **Single canonical supervision schema** across all datasets.
2. **Never automatically convert `UNJUDGED` into `NON_RELEVANT`.**
3. **Do not force one training objective across all datasets.**
4. **Preserve original relevance judgments and provenance** verbatim alongside canonical mappings.
5. **Select training objectives only after checking assumptions and data feasibility** (per dataset and split).
6. **Candidate-level selective reranking (`src/pooladapt/`) is the sole research contribution.**
7. **Agentic Router / Workflow (`src/agent/`) remains orchestration only** (invokes retrieval, calls PoolAdapt selector, passes selected subset $S$ of size $K$ to Cross-Encoder, feeds Top-K downstream).
8. **Do not modify the established 2A pipeline (`improvement/improvement_2/`) or `src/`.**

### 1.2 Five-Layer Framework Architecture

```
[Raw Dataset Artifacts]
        │
        ▼
(1) Dataset-Specific Judgment Adapter  ──► enforces Adapter Contract (§3) & provenance
        │
        ▼
(2) Canonical Supervision Schema       ──► RELEVANT | NON_RELEVANT | UNJUDGED | UNKNOWN
        │                                  (see cs2_2_canonical_judgment_schema.md)
        ▼
(3) Objective Feasibility & Routing    ──► checks assumptions before any objective is allowed
        │                                  (see cs2_2_objective_feasibility.md)
        ▼
(4) Dataset-Independent Feature Contract ──► strictly pre-reranking inputs (§4)
        │
        ▼
(5) Cross-Dataset Evaluation Protocols ──► Within-Dataset | Zero-Shot | Adaptation
                                           (see cs2_2_cross_dataset_protocol.md)
```

---

## 2. Deliverable Map

| Document | Scope |
|:---|:---|
| [cs2_2_supervision_framework.md](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs2_2_supervision_framework.md) | Overall architecture, Adapter Contract, Feature Contract, SciFact compatibility summary |
| [cs2_2_canonical_judgment_schema.md](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs2_2_canonical_judgment_schema.md) | Canonical status definitions, provenance fields, validation & invalid-record rules, dataset semantics |
| [cs2_2_objective_feasibility.md](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs2_2_objective_feasibility.md) | Assumptions, pair/list construction, bias/noise, rejection gates for 5 objectives (no objective selected here) |
| [cs2_2_cross_dataset_protocol.md](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs2_2_cross_dataset_protocol.md) | Within-dataset generalization, zero-shot cross-dataset transfer, and cross-dataset adaptation protocols |
| [cs2_2_assumption_register.md](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs2_2_assumption_register.md) | Verified evidence vs. assumptions, risks, and unresolved questions requiring research-owner approval |

---

## 3. Dataset Adapter Contract

Every dataset onboarded into CS2+ must implement a read-only **Judgment Adapter** that transforms raw dataset files into the Canonical Judgment Schema ([cs2_2_canonical_judgment_schema.md](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs2_2_canonical_judgment_schema.md)). Adapters **must not assume** that SciFact, FiQA, and HotpotQA share judgment semantics, grade scales, or negative-labeling completeness.

Each adapter specification **must explicitly document**:

1. **Input files and formats**: Exact relative paths, encoding, delimiter/JSONL schema, and SHA-256 digests of raw corpus, queries, qrels, and split-ID files.
2. **Query and document identifier mapping**: Canonical string normalization of `query_id` and `doc_id`, verification of 1-to-1 correspondence between split IDs, qrels IDs, and candidate-pool IDs, and rules preventing cross-split leakage (TRAIN / VALIDATION / TEST isolation).
3. **Original judgment semantics**: Domain meaning of a judgment (e.g., claim-evidence support vs. financial QA answer vs. multi-hop supporting passage) and whether explicit negative judgments exist in the source format.
4. **Relevance grade interpretation**: Whether raw scores are binary (`{1}` or `{0, 1}`), graded (`{0, 1, 2, 3}`), or ordinal, plus exact mapping from raw values to `canonical_status` and `original_relevance_grade`.
5. **Judgment completeness / coverage**: Whether qrels are sparse/positive-only or pooled/complete; fraction of positive qrels captured inside the $N=100$ candidate pool vs. outside the pool; count of queries with zero in-pool positives.
6. **Candidate-pool matching**: Exact join rule on `(query_id, doc_id)` against the fixed $N=100$ RRF pool; pool candidates absent from qrels **must** be emitted as `UNJUDGED`, never `NON_RELEVANT`.
7. **Duplicate and invalid-record handling**: Deterministic deduplication for identical duplicates, quarantine/flagging as `UNKNOWN` for conflicting duplicates or unparseable scores, and hard-fail on missing identifiers.
8. **Output canonical schema**: Strict conformance to the schema in `cs2_2_canonical_judgment_schema.md` (no dropped provenance columns).
9. **Provenance and reproducibility metadata**: Dataset name, split manifest, source file hashes, adapter identifier/version, extraction timestamp, and explicit statement that TEST files were untouched during development.

---

## 4. Dataset-Independent Feature Contract

### 4.1 Strict Pre-Reranking Boundary
Only features computable **strictly before Cross-Encoder reranking** from the query text and the retrieved $N=100$ hybrid candidate pool (`BM25` + `Dense` + `RRF`) may enter any PoolAdapt scorer or selector.

**Prohibited Inputs (Leakage Blacklist):**
- `ce_score`, `ce_rank`, or any Cross-Encoder activation/logit/latency signal.
- Teacher labels (`full_rerank` top-10, `fixed_prefix_*` rankings, Label B).
- Ground-truth `qrels` relevance, `canonical_status`, `original_relevance_grade`, IDCG, or oracle labels (`M_star`, `Hard`, `Oracle-Qrels`, `Oracle-Teacher`).
- Post-reranking evaluation metrics (`ndcg10_K*`, `recall10`, `mrr10`, promotion/loss counts).

### 4.2 Feature Groups

| Group | Level | Examples from Verified Inventory / Contract | Role in Scorer |
|:---|:---|:---|:---|
| **Query-level** | Constant per `query_id` | `query_length`, `num_numeric_tokens`, `avg_idf`, `max_idf` (note: `entity_count` is 100% blank on SciFact and must be dropped) | Cannot rank candidates within a query alone; useful only via interactions with candidate features (e.g., tree models or explicit interaction terms). |
| **Pool-context** | Constant per `query_id` | `top1_top2_rrf_margin`, `top20_overlap`, `rank_correlation_union`, `score_entropy`, `score_gini`, `redundancy`, `concentration`, `sparse_dense_disagreement` (drop collinear `sparse_dense_agreement = 1 - disagreement` for linear models) | Context conditioning only; constant within a pool. |
| **Candidate-level** | Varies per `(query_id, doc_id)` | `bm25_rank`, `bm25_score`, `dense_rank`, `dense_score`, `rrf_rank`, `rrf_score`, `local_rrf_margin`, `rank_displacement` | Primary candidate discrimination signals for linear and tree models. |
| **Within-pool normalized** | Derived per `(query_id, doc_id)` within its $N=100$ pool | Within-pool z-scores / min-max normalized scores (`bm25_score`, `dense_score`, `rrf_score`), relative rank (`rank / N`), gap to next/prev candidate in pool | **Feasible** from `candidate_features.csv` alone (verified in CS2.1); mitigates cross-query and cross-dataset scale shift when computed strictly per pool without cross-query leakage. |

### 4.3 Missingness and Imputation Contract
1. **Structural missingness must be explicitly encoded**:
   - Single-retriever missingness (`bm25_*` missing when candidate comes from Dense-only; `dense_*` missing when candidate comes from BM25-only) requires explicit binary missingness indicators (`is_missing_bm25`, `is_missing_dense`).
   - `rank_displacement` is structurally undefined whenever either retriever rank is missing; requires an indicator (`is_missing_rank_displacement`) and deterministic sentinel/imputation for models that do not support `NaN`.
   - `local_rrf_margin` is structurally undefined at the final pool rank (`rrf_rank == 100`); requires an explicit indicator (`is_last_rrf_rank`) or `0.0` + indicator.
2. **All-missing or zero-variance columns** (e.g., `entity_count` with 100% missingness on SciFact) must be dropped prior to model fitting.
3. **No cross-split preprocessing leakage**: Any imputer, scaler, or encoder fitted across queries **must** be fit exclusively on the active training fold (`TRAIN` / GroupKFold train partition) and applied unchanged to validation/target pools. Within-pool normalization uses only the 100 candidates of the single query $q$ and never aggregates across queries or splits.

---

## 5. SciFact Compatibility Summary (Grounded in CS1 & CS2.1 Evidence Only)

All facts below are taken directly from completed CS1 ([cs1_analysis_report.md](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs1_analysis_report.md), [cs1_cross_encoder_cache_validation.json](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs1_cross_encoder_cache_validation.json)) and CS2.1 audit outputs without recomputation or inference:

- **Development population**: `809` queries (`TRAIN=647`, `VALIDATION=162`), `80,900` candidate pairs (`N=100` per query).
- **Positive-only qrels (Label A)**: `919` total positive pairs (`730` TRAIN, `189` VALIDATION); **`875` in-pool positive pairs** (`694` TRAIN, `181` VALIDATION), all with raw `score=1`.
- **Unjudged candidates**: **`80,025` candidate pairs** in the $N=100$ pools lack a positive qrels entry (`64,006` TRAIN, `16,019` VALIDATION). Under this framework, they carry status **`UNJUDGED`**, **not** confirmed `NON_RELEVANT`.
- **Zero-positive pools**: **`35` development queries** (`29` TRAIN, `6` VALIDATION) have **zero** positive candidates inside their $N=100$ pool. Pairwise/listwise ranking objectives produce zero within-query positive/negative pairs for these queries.
- **Label B provenance & boundary**: `full_rerank` top-10 (`8,090` pairs, 10.00% positive; `756/875` overlap with in-pool Label A) is **teacher imitation only**. Per CS1, `Oracle-Teacher(K) - RRF prefix-K` is `+0.001060` (below preliminary MDE `0.016070`) at $K=10$ and negative (`-0.006069` to `-0.003261`) for $K \in \{20, 30, 50\}$.
- **Compatibility conclusion**: SciFact requires an objective and evaluation protocol that explicitly accounts for `UNJUDGED` status and zero-positive pools rather than silently treating the 80,025 `UNJUDGED` pairs as verified negatives.
