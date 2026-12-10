# PoolAdapt CS2.2 — Canonical Judgment Schema & Dataset Adapter Contract

**Status:** Specification (CS2.2) — Schema & Validation Rules Only  
**Scope:** SciFact, FiQA, HotpotQA, and future BEIR/IR datasets in PoolAdapt Improvement 2B.

---

## 1. Core Principle

Raw retrieval qrels are **not uniform ground truth**. Missing entries in sparse qrels files represent **absence of a judgment**, not confirmed irrelevance. Therefore:

> **Binding Rule:** Missing `(query_id, doc_id)` records in any qrels artifact **must map to `UNJUDGED`** and **must never be converted automatically into `NON_RELEVANT`**.

---

## 2. Canonical Status Taxonomy

Every `(dataset_id, split_id, query_id, doc_id)` judgment record **must** carry exactly one `canonical_status`:

| Canonical Status | Formal Definition | Permissible Raw Mapping | Prohibited Automatic Inference |
|:---|:---|:---|:---|
| **`RELEVANT`** | Explicit positive judgment recorded in an authoritative judgment source (`original_relevance_grade > 0` or source-defined positive code). | e.g., BEIR `score >= 1` (`score=1` in SciFact/FiQA/HotpotQA dev/train). | Never inferred from CE score or RRF rank. |
| **`NON_RELEVANT`** | Explicit negative judgment recorded in the judgment source confirming irrelevance (e.g., `score == 0` in datasets with explicit graded/negative annotations). | Explicit negative record present in source file (`score <= 0` where negative annotations exist). | **Never inferred from missing qrels records.** |
| **`UNJUDGED`** | Candidate present in the retrieved $N=100$ pool with **no** matching judgment record in the split's judgment artifact. | Absent `(query_id, doc_id)` key in qrels when both `query_id` and `doc_id` are valid IDs. | Must never be relabeled `NON_RELEVANT` in the canonical store; any objective-specific assumption (e.g., PU or treated negative) must be declared in the objective feasibility layer. |
| **`UNKNOWN`** | Judgment record exists (or candidate/judgment metadata is malformed) but cannot be unambiguously validated (e.g., conflicting duplicate grades, non-numeric/out-of-spec score, unmapped ID). | Invalid/conflicting raw records quarantined by the adapter. | Excluded from supervised training and primary metrics; logged in audit diagnostics. |

---

## 3. Canonical Record Fields

Each canonical supervision record preserves both the standardized status and verbatim source provenance:

| Field | Type | Required | Description |
|:---|:---|:---|:---|
| `dataset_id` | `string` | Yes | Lowercase dataset identifier (e.g., `scifact`, `fiqa`, `hotpotqa`). |
| `split_id` | `string` | Yes | Locked split identifier (`TRAIN`, `VALIDATION`, `DEV`, or `TEST` — TEST forbidden during CS2). |
| `query_id` | `string` | Yes | Canonical string query identifier matching the split file and candidate pool. |
| `doc_id` | `string` | Yes | Canonical string document identifier matching `corpus.jsonl` and candidate pool. |
| `canonical_status` | `enum` | Yes | One of `RELEVANT`, `NON_RELEVANT`, `UNJUDGED`, `UNKNOWN`. |
| `original_judgment_value` | `string \| null` | Yes | Exact raw judgment token from source file (e.g., `"1"`, `"0"`), or `null` when `UNJUDGED`. |
| `original_relevance_grade` | `float \| null` | Yes | Parsed numeric relevance grade (e.g., `1.0`, `2.0`, `0.0`), or `null` when `UNJUDGED` / unparseable. |
| `judgment_source` | `string` | Yes | Provenance type (e.g., `qrels_train_split`, `qrels_validation`, `teacher_full_rerank_top10`). **Qrels and teacher imitation records must never be merged into the same source tag.** |
| `in_candidate_pool` | `bool` | Yes | `true` if `(query_id, doc_id)` appears in the $N=100$ pool; `false` for out-of-pool qrels (needed for IDCG/Recall denominators). |
| `judgment_provenance` | `object` | Yes | Metadata object: `source_path`, `source_sha256`, `adapter_name`, `adapter_version`, `extracted_utc`, `split_manifest_ref`. |

---

## 4. Validation Rules and Invalid-Record Handling

Adapters must enforce all checks below **before** writing or returning canonical records:

1. **Identifier & Type Integrity**:
   - `dataset_id`, `split_id`, `query_id`, `doc_id`, `judgment_source` must be non-empty stripped strings.
   - Records with missing `query_id` or `doc_id` are **hard failures** (raise validation error; do not silently skip).
   - Every `query_id` in a split's candidate pool must belong strictly to that split's locked ID manifest (`TRAIN` $\cap$ `VALIDATION` $= \emptyset$; `DEV` $\cap$ `TEST` $= \emptyset$). Any cross-split query leakage is a **hard failure**.
2. **Duplicate Handling**:
   - **Exact duplicate** (identical `(query_id, doc_id, judgment_source, original_judgment_value)`): collapse to one record and increment `exact_duplicates_collapsed` counter in provenance metadata.
   - **Conflicting duplicate** (same `(query_id, doc_id, judgment_source)` with different `original_judgment_value`): do **not** arbitrarily take first/last; set `canonical_status = UNKNOWN`, preserve conflicting raw values in `judgment_provenance.conflict_values`, and quarantine from training.
3. **Invalid Score / Judgment Token Handling**:
   - Non-numeric, `NaN`, `inf`, or unexpected negative/non-integer tokens outside the adapter's declared score grammar: set `canonical_status = UNKNOWN`, preserve raw string in `original_judgment_value`, `original_relevance_grade = null`, and log count in provenance.
4. **Candidate-Pool Reconciliation**:
   - Every `(query_id, doc_id)` in the $N=100$ candidate pool must receive a canonical record (`in_candidate_pool = true`). If absent from qrels, emit `canonical_status = UNJUDGED`, `original_judgment_value = null`, `original_relevance_grade = null`.
   - Out-of-pool positive qrels (`in_candidate_pool = false`) must be retained in the canonical store (or coverage manifest) because standard `nDCG@10` ideal DCG and `Recall@10` denominators use all positive qrels, not only in-pool positives (e.g., SciFact `919` all vs. `875` in-pool).

---

## 5. Dataset Semantics Comparison (Do Not Assume Equivalence)

Adapters must treat SciFact, FiQA, and HotpotQA as **semantically distinct**:

| Dimension | SciFact (Verified via CS1/CS2.1) | FiQA (Verified non-TEST qrels only) | HotpotQA (Verified non-TEST qrels only) |
|:---|:---|:---|:---|
| **Task semantics** | Scientific claim verification against abstract evidence | Opinion-based financial question answering | Multi-hop (2-hop) Wikipedia passage retrieval |
| **Non-TEST qrels files observed** | `train_split.tsv` (647 Q, 730 rows), `validation.tsv` (162 Q, 189 rows) | `train.tsv` (5,500 Q, 14,166 rows), `dev.tsv` (500 Q, 1,238 rows) | `train.tsv` (85,000 Q, 170,000 rows), `dev.tsv` (5,447 Q, 10,894 rows) |
| **Observed scores in non-TEST qrels** | `{'1': 919}` (positive-only) | `{'1': 15404}` across train+dev (positive-only) | `{'1': 180894}` across train+dev (positive-only; exactly 2 passages/query) |
| **Explicit `NON_RELEVANT` in qrels** | None (`0` rows with `score=0`) | None observed in train/dev (`0` rows with `score=0`) | None observed in train/dev (`0` rows with `score=0`) |
| **Candidate pool ($N=100$) & coverage** | Verified: 80,900 pairs; 875/919 in-pool; 80,025 `UNJUDGED`; 35 zero-pos pools | **Unverified** — no RRF candidate pool logged in repo yet | **Unverified** — no RRF candidate pool logged in repo yet |
| **Semantic caution** | Single-claim evidence; positive-only | Multiple valid opinion answers; incomplete judgment coverage likely | Multi-hop dependency: finding 1 of 2 passages may be insufficient for downstream QA even if both have `score=1` |

*(TEST qrels for SciFact, FiQA, and HotpotQA were intentionally not opened or inspected.)*
