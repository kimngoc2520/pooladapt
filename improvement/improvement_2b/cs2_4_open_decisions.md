# PoolAdapt CS2.4 — Open Decisions Register Requiring Research-Owner Approval

**Status:** **DRAFT FOR RESEARCH-OWNER REVIEW — NOT FROZEN / NOT APPROVED**  
**Scope:** Unresolved decisions blocking CS2.5 / CS2 training on SciFact Development (`improvement/improvement_2b/`).  
**Authority:** Only the research owners (user and ChatGPT) may resolve and freeze items marked `[BLOCK]`.

---

## 1. Summary of Unresolved Decisions

| Decision ID | Topic | Status | Impact if Unresolved |
|:---|:---|:---|:---|
| **OD-A** | Primary Pilot Budget ($K=20$) & Sensitivity Grid | `[PROPOSAL]` / `[BLOCK]` | Cannot lock primary evaluation contrast or cost target for CS2 runs. |
| **OD-B** | Choice of Supervision Objective (Options 1–6) | `[BLOCK]` | Blocks any model implementation or training (`cs2_4_supervision_decision_analysis.md` §2). |
| **OD-C1** | Policy for `80,025` `UNJUDGED` Pool Pairs | `[BLOCK]` | Pointwise/Pairwise/Listwise/PU all depend on an explicit, non-silent `UNJUDGED` decision. |
| **OD-C2** | Policy for `29` TRAIN / `6` VAL Zero-Positive Queries | `[BLOCK]` | Affects training sample weighting/skipping logs and diagnostic reporting. |
| **OD-D** | Inference-Time Feature Schema & Missingness/Interaction Rules | `[PROPOSAL]` / `[BLOCK]` | Blocks freezing feature transformation code and ablation configs. |
| **OD-E** | GroupKFold CV & Calibration / Tie-Break Freeze | `[PROPOSAL]` / `[BLOCK]` | Blocks running controlled CV and single-pass `VALIDATION=162` evaluation. |

---

## 2. Detailed Decision Prompts for Research Owners

### OD-A — Candidate Budget $K$
- **Evidence `[VE]`**: `RRF(20)` yields peak fixed-prefix `nDCG@10` (`0.712397`) at 20% rerank cost (`cs1_oracle_headroom.csv`), while `Oracle-Teacher(10) - RRF(10) = +0.001060` is `0.066x` preliminary MDE and `Oracle-Teacher(K) < RRF(K)` for $K \ge 20$.
- **Owner Question**: Approve **`K=20` as the primary pilot budget**, **`K in {10, 30, 50}` as sensitivity budgets**, and **`K=100` as Full Rerank reference** (with `@10` evaluation cutoff fixed)?

### OD-B — Supervision Objective Selection
- **Evidence `[VE]`**: Teacher imitation (Label B) cannot beat `RRF(K)` for $K \ge 20$ and has `+0.001060` ceiling at $K=10$. Label A (`qrels`) has `694` in-pool positives across `618/647` TRAIN queries (`1.07%` positive rate, `0` explicit `NON_RELEVANT`).
- **Owner Question**: Which option(s) from `cs2_4_supervision_decision_analysis.md` §2 are approved for CS2 training?
  - *(i)* Pairwise / Listwise ranking under explicit `UNJUDGED` gain-`0` / lower-preference working assumption (Option 2 or 3 + Option C1),
  - *(ii)* Weighted Pointwise LR / GBDT under explicit Option C1,
  - *(iii)* Gated PU learning (Option 4) — **requires pre-training SCAR/SAR propensity & $\pi_P$ verification study first**,
  - *(iv)* Multi-objective comparison (e.g., weighted LR vs LambdaMART under identical pre-registered `UNJUDGED` rules), OR
  - *(v)* Fallback to non-learned heuristics / RRF baseline (Option 6) if `UNJUDGED` assumptions are deemed unacceptable without human annotation (Option C4).

### OD-C1 — `80,025` `UNJUDGED` Pool Pairs
- **Evidence `[VE]`**: `0` explicit `score=0` negatives exist in `data/scifact/qrels/{train_split,validation}.tsv`; `80,025` pool pairs are `UNJUDGED`.
- **Owner Question**: Which `UNJUDGED` handling option (`C1` explicit treated-negative + sensitivity check, `C2` propensity/PU diagnostic study, `C3` rank-stratified sampling, `C4` targeted manual audit of high-CE `UNJUDGED` candidates, or `C5` no-training fallback) is approved?

### OD-C2 — `29` TRAIN and `6` VAL Zero-Positive Queries
- **Evidence `[VE]`**: `29/647` TRAIN and `6/162` VAL queries have zero in-pool positives (`cs1_initial_selection_recall.csv` / CS2.1 audit).
- **Owner Question**: Approve keeping all `162` VAL queries in primary paired metrics while logging the `29` zero-positive TRAIN queries explicitly (zero gradient in pairwise/listwise; unlabeled in pointwise/PU), plus reporting `156`-query positive-pool subgroup diagnostics?

### OD-D — Feature Contract & Ablations
- **Evidence `[VE]`**: `entity_count` is 100% blank; `sparse_dense_agreement + disagreement == 1.0`; `bm25_*` (`35.85%`), `dense_*` (`35.63%`), `rank_displacement` (`71.48%`), `local_rrf_margin` (`1.00%`) have structural missingness; query/pool features are constant within query.
- **Owner Question**: Approve the 5-group feature contract in `cs2_4_feature_contract_proposal.md` (dropping `entity_count` and collinear `sparse_dense_agreement` for linear models, adding explicit missingness flags + per-pool normalized features, and defining exact ablation pairs e.g. `Candidate-only` vs `Candidate+WithinPool` vs `Candidate+WithinPool+Query/Pool`)?

### OD-E — Evaluation, GroupKFold & Leakage Protocol
- **Owner Question**: Approve `cs2_4_evaluation_protocol.md`: 5-fold `GroupKFold` on `TRAIN=647` for tuning/ablations, `TRAIN`-only global preprocessing, single-pass `VALIDATION=162` evaluation, paired bootstrap (`10,000` resamples, `seed=42`, numeric `int(query_id)` order), and strict `TEST=300` lock?

---

## 3. Explicit Next-Step Gate (`[BLOCK]`)
No feature-engineering code, training script, retrieval run, Cross-Encoder inference, or `VALIDATION` model evaluation may begin in Improvement 2B until the research owners record formal written approval for **OD-A through OD-E**.
