# PoolAdapt CS2.2 — Supervision Objective Feasibility Matrix

**Status:** Specification (CS2.2) — Feasibility & Routing Rules Only (**No final training objective is selected in this document**)  
**Scope:** Evaluation of five supervision families under the Canonical Judgment Schema (`RELEVANT`, `NON_RELEVANT`, `UNJUDGED`, `UNKNOWN`).

---

## 1. Purpose

PoolAdapt **must not force one training objective across all datasets**. Before any objective is approved for a dataset or experiment (CS2.3+), its supervision prerequisites, treatment of `UNJUDGED` candidates, statistical assumptions, and failure modes must pass the feasibility gates defined below.

---

## 2. Objective Feasibility Matrix

| Criterion | 1. Pointwise Classification | 2. Pairwise Ranking | 3. Listwise Ranking | 4. Positive-Unlabeled (PU) Learning | 5. Weak Supervision / Teacher Imitation |
|:---|:---|:---|:---|:---|:---|
| **Required supervision** | Binary/ordinal labels per `(query_id, doc_id)` (`RELEVANT` + confirmed `NON_RELEVANT`, OR an explicitly justified negative-sampling assumption over `UNJUDGED`). | Within-query ordered preference pairs `(d+, d-)` where `grade(d+) > grade(d-)`. | Per-query candidate list with complete or validly modeled relevance distribution across pool. | Confirmed `RELEVANT` set ($P$) + unlabeled set ($U$ = `UNJUDGED`), **no** requirement that $U$ be pure `NON_RELEVANT`. | Teacher scores/rankings on identical candidate pools (e.g., Label B: `full_rerank` top-10 or CE logits). |
| **Valid pos/neg pair construction** | Positive = `RELEVANT`. Negative = `NON_RELEVANT` (strict) or explicitly logged pseudo-negative subset of `UNJUDGED` (if closed-world assumption holds). | `(d+, d-)` within the **same** `query_id` only (`d+` in `RELEVANT`, `d-` in `NON_RELEVANT` or explicitly justified `UNJUDGED` negative). Cross-query pairs invalid for ranking loss. | Full pool $S_{100}(q)$ for queries with $\ge 1$ `RELEVANT` (or graded items). Zero-positive queries contribute zero gradient. | Positive = `RELEVANT` ($y=1$, labeled $s=1$); Unlabeled = `UNJUDGED` (mixture of latent positives and negatives). | Positive/target = teacher top-10 or teacher `ce_score` (must verify teacher outperforms baseline prefix-K on target metric!). |
| **Treatment of `UNJUDGED` candidates** | Strict mode: excluded unless explicit pseudo-negative rule is approved & audited. Treating `UNJUDGED` as `NON_RELEVANT` introduces false-negative noise. | Same: cannot silently label `UNJUDGED` as confirmed `NON_RELEVANT`; requires explicit false-negative risk analysis and sensitivity check. | Softmax/ListNet/LambdaMART over pools with sparse positives treats `UNJUDGED` as gain `0` unless masked or propensity-weighted. | **Native**: treats `UNJUDGED` as unlabeled mixture $U$, estimating risk via class prior $\pi_P$ or propensity weighting rather than assuming all $U$ are negative. | Not reliant on qrels `UNJUDGED` status, **except** teacher itself only approximates qrels and may promote distractors (seen in SciFact CS1). |
| **Required statistical assumptions** | Calibration / class balance (or weighting); conditional independence of candidate errors given features (or post-hoc group calibration); low false-negative rate if `UNJUDGED` is used. | Within-query exchangeability of unjudged negatives (or unbiased sampling); sufficient queries with $\ge 1$ `RELEVANT` and $\ge 1$ negative/unjudged item. | Listwise loss assumes gains accurately reflect true utility ordering (unbiased across retrieved ranks); zero-positive queries provide no signal. | **SCAR** (Selected Completely At Random) or known/identifiable **propensity** $e(x) = P(s=1 \mid y=1, x)$ + estimable/bounded class prior $\pi_P$ (note: retrieval rank bias often **violates** SCAR!). | **Teacher superiority & realizability**: Teacher ($T_{100}$) must strictly exceed the RRF prefix-$K$ baseline at target $K$ by a detectable margin, and pre-rerank features must predict teacher preference. |
| **Selection bias & label noise** | Extreme class imbalance (1.07% on SciFact TRAIN); unjudged false negatives bias predicted probabilities downward, especially for Dense-only / tail candidates. | Retrieval-induced exposure bias: candidates at top RRF ranks are over-represented among judged positives, biasing pairwise weights if `UNJUDGED` includes missed positives. | High sensitivity to missing positives in top ranks; gain ties among `UNJUDGED` items dominate denominator in softmax losses. | Standard non-negative PU (nnPU) fails if $\pi_P$ is mis-specified or if labeling propensity strongly depends on BM25/Dense rank (MNAR rather than SCAR). | **SciFact CS1 evidence**: Teacher imitation ceiling (`Oracle-Teacher(K)`) equals Full Rerank, which is **below** RRF prefix-$K$ for $K \in \{20, 30, 50\}$ and only $+0.00106$ above RRF-10 ($0.066\times$ preliminary MDE). |
| **Suitable model families** | Logistic Regression (`class_weight` / sample weights), calibrated GBDT binary classifier, MLP (if scaled/imputed). | Pairwise Logistic/RankSVM, LightGBM (`rank_xendcg` / `lambdarank` pairwise), XGBoost (`rank:pairwise`). | LightGBM (`lambdarank`), XGBoost (`rank:ndcg`), ListNet / Softmax cross-entropy. | uPU / nnPU with linear or GBDT base learners, propensity-weighted / Elkan-Noto classifiers (**requires separate validation & approval**). | Regression/distillation on `ce_score` or binary/ranking on `teacher_top10` (LR, LightGBM, XGBoost). |
| **Mandatory rejection conditions** | (1) Zero confirmed `NON_RELEVANT` AND false-negative risk in `UNJUDGED` unquantified/unapproved; (2) severe class collapse on GroupKFold; (3) post-rerank features present. | (1) Too few queries with $\ge 1$ positive (e.g., majority zero-positive pools); (2) unjudged false-negative bias invalidates pairwise margin; (3) cross-query leakage. | (1) Majority queries lack positive/graded signal; (2) gain definition mixes `UNJUDGED` with `NON_RELEVANT` without explicit disclosure; (3) instability across folds. | (1) Class prior $\pi_P$ unidentifiable/unstable; (2) SCAR violated without valid propensity model (e.g. severe rank-dependent labeling); (3) **not yet approved by group**. | (1) **Oracle-Teacher($K$) $\le$ Baseline Prefix-$K$** (e.g., SciFact $K \ge 20$); (2) Teacher headroom $<$ MDE without path to improvement (e.g., SciFact $K=10$ headroom $+0.00106$ vs MDE $0.01607$); (3) used as a substitute for relevance when teacher underperforms. |

---

## 3. SciFact Feasibility Assessment (Using CS1 & CS2.1 Evidence Only)

- **Label B (Teacher Imitation)**: **Fails feasibility as primary objective for $K \ge 20$** on SciFact because CS1 proved `Oracle-Teacher(K) - RRF prefix-K` is negative (`-0.006069` at $K=20$, `-0.005003` at $K=30$, `-0.003261` at $K=50$). At $K=10$, `Oracle-Teacher(10) - RRF prefix-10 = +0.001060` (`0.0660x` preliminary MDE `0.016070`). Therefore, Label B is retained **strictly for imitation-ceiling / diagnostic analysis**, not as a deployable primary objective for $K \ge 20$.
- **Label A (Positive-Only Qrels: 694 in-pool positives / 647 TRAIN queries)**:
  - **GroupKFold feasibility**: Verified in CS2.1 (`134..143` positives and `120..127` positive queries per 5-fold query stride).
  - **Zero-positive constraint**: `29/647` TRAIN queries (`4.48%`) have zero positives in the $N=100$ pool; pairwise/listwise objectives skip these 29 queries during gradient updates.
  - **`UNJUDGED` constraint**: `64,006` TRAIN candidates are `UNJUDGED`. Any supervised use of Label A (Pointwise, Pairwise, Listwise, or PU) requires an **explicit, pre-registered group decision** on how `UNJUDGED` candidates are treated (e.g., explicit risk acknowledgment vs. PU assumption check), never silent conversion to `NON_RELEVANT`.

---

## 4. Routing Protocol (Pre-Training Gate)

Before selecting an objective for CS2.3+ on any dataset $D$:
1. Run Dataset Adapter $\rightarrow$ produce Canonical Judgment Store + coverage report.
2. Check **Teacher Ceiling Gate**: Is `Oracle-Teacher(K) - Baseline Prefix-K` positive and materially above MDE? If **No**, reject Teacher Imitation as primary training objective.
3. Check **Label Completeness Gate**: Are explicit `NON_RELEVANT` records present? If **No** (positive-only qrels), document the `UNJUDGED` fraction and require an explicit feasibility justification before allowing Pointwise/Pairwise/Listwise/PU.
4. Check **Query Coverage Gate**: Verify `queries_with_>=1_in_pool_positive` across all GroupKFold folds.
5. **Escalate for Group Decision**: Record the chosen objective, `UNJUDGED` policy, and rejection of alternatives in a frozen CS2.3 protocol before training. *(No objective is chosen or frozen in CS2.2.)*
