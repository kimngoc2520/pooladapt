# Improvement 2B — Supervision Decision

**Decision status:** CLOSED FOR THE REGISTERED CS-D v4 DIAGNOSTIC SCOPE  
**Decision date:** 2026-12-10  
**Dataset/scope:** SciFact Development only

## 1. Decision

The registered CS-D v4 diagnostic study does not provide evidence to retain any of the three tested candidate-level heuristic rules (R1–R3) over Fixed Prefix at matched reranking budgets. Therefore:

1. Close the current registered heuristic-rule investigation in Improvement 2B.
2. Do not continue feature/rule fishing on the same SciFact Development observations.
3. Do not describe CS-D as evidence that a learned selector is effective or ineffective. No selector was trained or evaluated in CS-D.
4. Any future learned-selector study requires a separately specified protocol, leakage controls, and held-out evaluation. It must not reuse the observed CS-D results to tune against the held-out test set.

This is a scope-limited decision, not a claim that candidate-level selective reranking is generally infeasible.

## 2. Evidence supporting closure

CS-D v4 evaluated nine registered primary matched-budget comparisons: R1–R3 at T={15,20,30}, each against Fixed Prefix-T, with Holm correction across the nine tests.

- 0/9 comparisons met all four registered retention criteria.
- Criterion 1 (positive ΔnDCG@10 vs matched Fixed Prefix-T and Holm-adjusted p<0.05 in a non-degenerate W50/ALL cell): 0/9.
- Criterion 2 (positive Δ vs Random at the same T): 9/9.
- Criterion 3 (positive direction in both TRAIN and VALIDATION): 0/9.
- Criterion 4 (effect at least the registered preliminary detectable-effect reference): 0/9.
- All nine point estimates were below their matched Fixed Prefix comparison. The R2-T30 negative result is not Holm-significant (adjusted p=0.1242).

The result supports rejecting these registered rules under this protocol and dataset. It does not establish that all possible candidate-pool features or learned selectors would fail.

## 3. Supervision implications

CS-D was a diagnostic study, not a supervised-selector training experiment:

- No selector training or model fitting was performed.
- No Cross-Encoder inference, model loading, or tuning was performed in CS-D.
- The CE score cache was recorded as `OBSERVED_ONLY`; it must not be upgraded to verified training supervision.
- The L1 label represents Cross-Encoder promotion behavior, not qrels relevance ground truth.
- Qrels are positive-only; unjudged candidates must not be treated as verified negatives.

Accordingly, CS-D does not authorize constructing a training target from L1 alone or claiming that a learned selector has been validated.

## 4. Data governance

- The split is query-level: 647 TRAIN and 162 VALIDATION queries.
- TRAIN and VALIDATION query-ID files have no overlap.
- The supplied split metadata reports zero TRAIN/VALIDATION overlap and zero TEST overlap.
- The four manifest-registered split/qrels inputs match their registered SHA-256 values.
- The 300-query TEST set remains strictly locked and was not used in CS-D. No TEST file is included in this closure patch.

## 5. Limitations and interpretation

- The evidence is restricted to SciFact Development and the registered features/rules/windows/budgets.
- VALIDATION had already been inspected in CS1 and in K=20 selection; it is not independent confirmation.
- The study does not establish external generalization.
- `reranked pairs/query` is a cost proxy, not measured end-to-end latency.
- The CE cache remains `OBSERVED_ONLY`.
- This closure patch does not establish Git branch, worktree, or commit state because the supplied repository ZIP has no `.git` metadata.

## 6. Final disposition

**Improvement 2B / CS-D v4:** close the registered diagnostic and heuristic-rule investigation with `COMPLETED_WITH_DEVIATIONS`. Preserve the negative result. Do not continue post-hoc feature/rule selection on the same Development set. Any later learned-selector work is a separate experiment requiring a new protocol and independent held-out evaluation.
