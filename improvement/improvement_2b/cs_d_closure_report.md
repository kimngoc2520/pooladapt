# Improvement 2B — CS-D v4 Closure Report

## 1. Closure status

**Disposition:** `CLOSED — REGISTERED DIAGNOSTIC SCOPE ONLY`  
**Execution status:** `COMPLETED_WITH_DEVIATIONS`  
**Protocol:** CS-D v4  
**Dataset:** SciFact Development  
**Closure date:** 2026-12-10

This closure records the completed registered diagnostic. It does not claim that PoolAdapt as a learned selector has been trained, validated, or shown effective.

## 2. Scope actually executed

- 809 Development queries: 647 TRAIN and 162 VALIDATION.
- 100 candidates/query; 80,900 candidate pairs.
- Candidate features: `rrf_rank`, `bm25_rank`, `dense_rank`, `abs_disp`, `signed_disp`, `rrf_margin`.
- Primary comparison: R1–R3 × T={15,20,30} against Fixed Prefix at the same T; Holm family size = 9.
- Random-T baselines used five seeds; Rule-vs-Random confidence intervals were descriptive only.
- No selector training, Cross-Encoder inference, model loading, or tuning in CS-D.
- TEST (300 queries) strictly locked and not accessed.

## 3. Registered decision outcome

No tested rule was retained: **0/9** primary matched-budget comparisons met all four registered criteria.

| Criterion | Successful cells |
|---|---:|
| C1: positive ΔnDCG@10 vs matched Fixed Prefix and Holm-adjusted p<0.05 | 0/9 |
| C2: positive Δ vs Random at same T | 9/9 |
| C3: positive direction in TRAIN and VALIDATION | 0/9 |
| C4: effect reaches preliminary detectable-effect reference | 0/9 |
| All four criteria jointly | 0/9 |

All nine point estimates were below matched Fixed Prefix. R2-T30 had Holm-adjusted p=0.1242; it is not statistically significant after correction.

Level-1 enrichment diagnostics also showed negative adjusted differences versus the registered `-rrf_rank` reference for `abs_disp`, `signed_disp`, and `rrf_margin`. These results concern discrimination of the Cross-Encoder promotion label, not relevance ground truth.

## 4. Input integrity and split checks

The four manifest-registered split/qrels inputs were checked against `results/cs_d/manifest.json`:

| Input | SHA-256 verification |
|---|---|
| `data/scifact/splits/train_query_ids.txt` | MATCH |
| `data/scifact/splits/validation_query_ids.txt` | MATCH |
| `data/scifact/qrels/train_split.tsv` | MATCH |
| `data/scifact/qrels/validation.tsv` | MATCH |

Additional structural checks on the supplied files:

- TRAIN IDs: 647 rows, 647 unique.
- VALIDATION IDs: 162 rows, 162 unique.
- TRAIN/VALIDATION ID intersection: 0.
- TRAIN qrels: 730 data rows, all 647 query IDs represented, all query IDs belong to TRAIN.
- VALIDATION qrels: 189 data rows, all 162 query IDs represented, all query IDs belong to VALIDATION.
- `split_metadata.json` reports `random_seed=42`, query-level 80/20 split, `overlap_count=0`, and `test_overlap_count=0`.

`split_metadata.json` is supplementary provenance supplied for this closure; it is not listed as a SHA-256-registered input in the CS-D execution manifest.

## 5. Important caveats

1. The CE score cache is `OBSERVED_ONLY`, not verified training supervision.
2. L1 is a Cross-Encoder promotion label, not qrels relevance.
3. Qrels are positive-only; unjudged candidates are not verified negatives.
4. VALIDATION was previously inspected in CS1 and K=20 selection; it is not an independent confirmation set.
5. The MDE reference is a preliminary heuristic, not a formal power analysis.
6. Reranked pairs/query is a cost proxy, not end-to-end latency.
7. The supplied repository ZIP has no `.git` directory. Branch, commit, and worktree state cannot be independently verified from that archive.
8. The patch includes the four split/qrels inputs and supplementary split metadata. It intentionally excludes TEST data and does not modify CS1, CS2.4, CS4-N, P4, or `src/`.

## 6. Closure decision

Close the registered CS-D v4 diagnostic and the current heuristic-rule investigation in Improvement 2B. Preserve the negative result and stop post-hoc feature/rule fishing on this SciFact Development set.

This finding does **not** prove that candidate-level selective reranking is generally infeasible, and it does **not** validate a learned PoolAdapt selector. A learned-selector experiment, if pursued, must be separately protocolized and evaluated without access to held-out TEST outcomes.
