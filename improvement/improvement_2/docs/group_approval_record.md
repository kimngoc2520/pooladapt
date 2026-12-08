# PoolAdapt Improvement Phase 2 — Official Group Approval Record

## 1. Metadata and authority

| Field | Recorded value |
|---|---|
| Project | PoolAdapt |
| Research phase | Improvement Phase 2 |
| Document version | v1.0 |
| Approval date | 2026-12-08, based on user confirmation |
| Methodology approval status | **APPROVED** |
| Approval source | User-confirmed group methodology decisions |
| Repository branch | `mth/imp2_methodology_approval` |
| Repository commit | `13b8af728abf85fb9c4bfce9eb72d2cff9d4218b` |
| Dataset scope | SciFact Development, 809 queries: 647 TRAIN + 162 VALIDATION |
| Historical research evidence status | **Exploratory** |
| Current execution authorization | **Documentation only** |

The branch and full HEAD above were verified before evidence review. The working tree was clean and this document did not exist. The expected base `13b8af7` matches HEAD. Commit `cbbb0f1cd7bab091c489396e53be296ccfe5ff12` is the integrated Gate C equivalence audit/addendum change. Approval is recorded from the user's confirmation; no individual names, signatures, meeting minutes, or independent approval evidence were supplied or inferred.

This record approves the nine decisions below. It does not freeze the entire historical draft protocol, implement a configuration migration, resolve every verification gap, or authorize experiments. Earlier artifacts' statements that group approval was pending describe their historical state and remain unchanged. Previously observed A1, P4, P5a, and P5b results remain exploratory after this approval.

## 2. Official approved methodology decisions

| Decision ID | Decision | Approved Choice | Main Rationale | Implications of Alternative Choices | Approval Status |
|---|---|---|---|---|---|
| D1 | Gate C implementation | Closed-form cost-matched null; archive the legacy permutation implementation without rerunning it; recompute both allocation proportions and Fixed-K quality means in each bootstrap resample; retain the existing Gate C decision rule. | Exact expectation under uniform reassignment of the observed K multiset removes permutation simulation error; the saved OP1/OP2 arithmetic agrees to 12 decimal places. Resampling the complete estimand propagates query-sample variation. | Making permutation-null primary requires a separately approved specification and a locked primary analysis before examining any new results. Finite permutation noise and different treatment of the null can change uncertainty estimates. | **APPROVED** |
| D1b | Bootstrap resample count | `bootstrap_n = 10000`, confidence level 95%; retain locked paired query-level and specified P5 percentile methods. All new bootstrap-based reporting results use 10,000 draws. Historical 2,000-draw A1 results remain unchanged and exploratory. | More draws stabilize estimated bootstrap quantiles and reduce simulation error. | Fewer draws can produce less stable endpoints; more draws consume computation. Neither more draws nor this approval guarantees narrower CIs or greater statistical power. | **APPROVED** |
| D1c | Gate C benefit threshold | Retain exploratory `delta_C = 0.0025`: ABOVE if lower CI bound > delta_C; BELOW if upper CI bound < delta_C; otherwise INCONCLUSIVE. | Keeps the existing practical-benefit criterion explicit and separate from zero-effect testing and CT2.4. | Changing the threshold changes classifications and requires a new methodological decision; BELOW can still represent positive gain smaller than the threshold. | **APPROVED** |
| D2 | Cost-matching tolerance | Absolute Mean K tolerance ±0.1 at OP1 target 11 and OP2 target 20. | Gives a reproducible budget-comparability rule consistent with saved analysis and discrete allocations. | A relative tolerance or wider band admits different cost differences; a narrower band may make discrete targets unavailable. OP1 versus Fixed-10 is unmatched. Mean K remains a cost proxy. | **APPROVED** |
| D3 | Statistical configuration and allocation methods | alpha 0.05; power 0.80; bootstrap_n 10000; seed_root 20261205; Holm; Level B direct `p_hard_oof` ranking; Level C Ridge using 12 A1 features; outer CV 5 folds; inner CV 3 folds; `k_assignment_rule = rank_matched_budget_multiset`. | Fixes inferential settings and compares allocation targeting while preserving each OP's exact K workload distribution. | Different models, inference families, folds, seeds, or budget rules change the estimand, variability, or comparability; they require reassessment rather than selective substitution. | **APPROVED** |
| D4 | Operating point roles | OP1 primary; OP2 secondary and exploratory; retain targets and do not change roles based on outcomes. | Limits outcome-dependent choice of the main research comparison. | Promoting a favorable OP after seeing results introduces selection bias. This approval cannot make already observed results confirmatory. | **APPROVED** |
| D5 | Oracle-defined labels | Retain M_star at retention 0.99 over K={10,20,30,50,100}, fallback 100; Oracle-Easy iff M_star=10, Oracle-Hard iff M_star>10. | Preserves the existing operational label definition and conditional subgroup comparability: 757 Easy, 52 Hard, total 809. | Changing retention, grid, or label boundary changes supervised targets, subgroup membership, and downstream analyses. Labels require measured outcomes and are unavailable at deployment. | **APPROVED** |
| D6 | Existing A1 implementation | Retain actual `run.py` inner objective, hyperparameter selection/C tie-breaking, missing-class handling, OOF aggregation, probability treatment, and probability-to-K mapping; keep current A1 exploratory. | Preserves a concrete baseline whose current outputs have a documented verification chain, while retaining historical provenance limitations. | Future changes require reassessment of A1 and affected downstream P5 analyses, with reruns only after separate authorization. Approval does not repair historical linkage gaps. | **APPROVED** |
| D7 | Configuration naming and integrity | One authoritative statistical analysis configuration for future approved analyses; preserve historical configuration integrity and manifest references. | Prevents ambiguous settings without rewriting the historical record. | Editing historical configs or manifests to force a match destroys provenance. Recommended migration: preserve `statistical_config.yaml` and create `statistical_analysis_config.yaml` in a separately authorized P2 update after checking consumers. That strategy is not executed here and does not automatically resolve P3 criteria 3/21. | **APPROVED** |

### 2.1 D1, D1b, D1c: Gate C evidence and inference boundaries

Let Q(q,K) be saved nDCG@10 and K_q the selected budget. For a uniform random permutation of the observed K multiset, every query has marginal budget probability pi_K = count(K_q=K)/n. By linearity of expectation, the mean null quality is exactly sum_K pi_K mean_q Q(q,K). This identity concerns the expected quality of random assignments; it does not equate the distribution of a finite permutation estimator with a closed-form estimator.

The latest audit [E9] and its numerical addendum [E10] report:

| OP | Mean K | Policy quality | Closed-form null | Policy minus null | Agreement with saved A1 delta |
|---|---:|---:|---:|---:|---|
| OP1 | 10.988875154512 | 0.702496242502 | 0.705729387095 | -0.003233144593 | PASS to 12 decimal places |
| OP2 | 19.987639060569 | 0.708269559358 | 0.708111644933 | 0.000157914425 | PASS to 12 decimal places |

These are existing Development results, not newly executed Gate C results. The audit compares arithmetic with saved Full per-target `feature_ablation/frontier.csv` deltas. It did not execute the legacy permutation implementation or compare its simulated outputs. Thus the reported numerical agreement validates the saved closed-form identity at these two points; equivalence to the *expected* permutation null follows from the probability argument, not from a new permutation run. It establishes neither universal numerical agreement across all configurations/metrics nor confidence-interval equivalence.

The legacy code [E12] uses 1,000 permutations, fixes their scalar mean before a 10,000-draw query bootstrap, and supplies no ABOVE/BELOW/INCONCLUSIVE classification in that function. The current A1 endpoint code [E3] uses 2,000 bootstrap draws and recomputes the selected-K frequencies and quality sample on each draw. Its endpoint averages gains over feasible common targets; saved endpoint and configuration-comparison CSVs do not contain separate Full target-11/20 endpoint rows. The existing common-target aggregation is documented implementation context, not a new approval of an expanded primary reporting design.

An additional distinction in current source must be preserved: `stage_ct21`'s aggregate endpoint bootstrap calls `closed_form_difference(..., ix)` inside each resample. Its per-target frontier CI and configuration-contrast CI instead bootstrap precomputed difference vectors. Consequently, not every historical A1 CI propagates re-estimation of pi_K. D1's approved resample-specific estimand must guide any separately authorized implementation/reporting update; historical CIs must not be relabeled as if they already implement it everywhere.

For future authorized Gate C inference, resample query indices jointly, retaining each sampled query's K assignment and all Fixed-K outcomes; calculate pi_K and each Fixed-K mean on that sample, then calculate the null and policy gain. Do not refit the controller during this bootstrap unless separately specified. Use 10,000 resamples and the retained threshold rule. The audit's historical "pending group approval" wording is superseded for the nine decisions by this record; its exploratory numerical status and inference caveats remain valid. At OP2, the null 0.708111644933 is below Fixed-20 quality 0.712396753874 [E8/E9]; policy-versus-null and null-versus-Fixed-20 are different comparisons.

### 2.2 D2: verified budget deviations

Using the saved means in P3 [E2] and the audit/addendum [E9/E10]:

| Comparison | Absolute Mean K deviation | Status under ±0.1 |
|---|---:|---|
| OP1 versus target 11 | 0.011124845488 (approximately 0.011) | Matched |
| OP2 versus target 20 | 0.012360939431 (approximately 0.012) | Matched |
| OP1 versus Fixed-10 | 0.988875154512 (approximately 0.989) | **Unmatched** |
| OP2 versus Fixed-20 | 0.012360939431 (approximately 0.012) | Matched |

Matching a target mean does not mean matching a Fixed-K baseline at another mean. Equal Mean K alone also does not establish equal latency, memory use, or total system cost.

### 2.3 D3: explicitly approved settings and inherited locked P5 details

The explicitly approved settings are the D3 values in the decision table. The following details are inherited from the inspected locked P5 implementation [E5/E6/E13/E14], retained as implementation context rather than additional independent group approvals:

| Inherited detail | Verified implementation and qualification |
|---|---|
| Confidence and resampling | 95% percentile CIs; paired query-level resampling; 10,000 draws; paired-bootstrap helper aligns IDs and rejects invalid/nonfinite values by default. No independent-query expansion from repeated OOF records. |
| Root and stream assignments | `SeedSequence(20261205).generate_state(4)` assigns bootstrap=3203859712, CV=998588323, tie-break=2635407826, permutation=3015424831, in that order. Separate pseudorandom streams are intended; this is deterministic derivation, not proof of mathematical independence. |
| Bootstrap child streams | Level paired comparisons use indexed children from `SeedSequence(bootstrap_seed).spawn(100)`; Fixed-K comparisons use `.spawn(200)` and the continuing counter. Feature-to-error calls reuse BOOT across statistics, giving common draws; the permutation generator advances sequentially over the fixed feature/outcome order. Do not describe every test as using a unique seed. |
| Level C outer CV | 5 folds × 10 repetitions, stratified by binary Oracle-Easy/Oracle-Hard; `SeedSequence(cv_seed).spawn(10)` provides repeat states. Inner fold states are spawned from the relevant repeat child. |
| Level C inner selection | 3 stratified folds; minimize the unweighted mean of inner-fold MSEs; Ridge alpha grid `np.logspace(-3,3,7)` = {0.001,0.01,0.1,1,10,100,1000}. `np.argmin` selects the first grid value on an exact loss tie. |
| Level C preprocessing and target | `StandardScaler` fitted only on the current training fold, then Ridge predicts oracle gain. Refit on outer training data at selected alpha; average the 10 held-out predictions for each query. No Level C imputer appears in this pipeline; canonical features are required finite by the inspected analysis. |
| Primary feature-to-error tests | Spearman correlation; two-sided absolute-rho permutation test, 10,000 outcome permutations; p=(hits+1)/10001. Holm family exactly 24 tests: 12 A1 features × {Signed_OAE_OP1, Realized_Gain_OP1}. |
| Outcome definitions | Signed_OAE_OP1 = K_pred_op1 − M_star, measured in candidate pairs; Realized_Gain_OP1 = Q(q,K_pred_op1) − Q(q,10). The name OAE here does not mean ordinal-index error. |
| Other associations | Absolute OP1 error and OP2 outcomes are exploratory, outside the 24-test primary Holm family; no unregistered expansion of that family is implied. |
| Ranking and ties | Descending scores paired with descending reference K slots; stable sort after a seeded query permutation resolves equal scores. Level A sensitivity uses 200 children of the tie-break seed and reports variation, not a best-seed selection. |

The five allocation levels are:

| Level | Method | Interpretation |
|---|---|---|
| A | Oracle gain-ranked allocation | Non-deployable oracle reference; **not** a mathematical upper bound. |
| A* | Assignment-optimal allocation | Non-deployable global quality upper bound for the measured all-query objective under the fixed reference K multiset. |
| B | Direct ranking by p_hard_oof | Score-based batch rank-matched reference; not a standalone per-query controller. |
| C | Ridge-predicted oracle gain ranking | Score-based batch rank-matched reference using held-out predictions; not a standalone per-query controller. |
| D | Current PoolAdapt K_pred allocation | Saved current A1 policy at the OP; an implementable policy form, with exploratory pooled-OOF evaluation. |

Every level preserves the **exact OP-specific reference K multiset**, not merely Mean K. A* maximizes total/all-query mean quality over feasible assignments; it need not dominate every level on an individual query or Oracle-Hard subgroup. No oracle or batch reference is evidence that a deployable controller achieves its quality.

### 2.4 D5 and D6: oracle labels and exact retained A1 implementation

Define Q(q,K)=nDCG@10(q,K). The approved label is

\[
M_\star(q)=\min\{K\in\{10,20,30,50,100\}:Q(q,K)\geq0.99Q(q,100)\},
\]

with fallback 100 if the set is empty. Oracle-Easy means M_star=10 and Oracle-Hard means M_star>10. P3 [E2] reports 757/52 over 809 queries and 809 exact label matches, with no changes under its 1e-12 sensitivity check. The oracle audit [E15] reports the five counts 757/33/7/11/1, consistent with those totals. These are stored verification results, not reruns in this task.

The oracle producer [E16] uses an independently recorded `full_rerank` outcome as its reference, whereas the approved notation calls the reference Q(q,100). P3's reported empirical label agreement supports reuse; this record does not independently recheck equality of every Full ranking with every prefix-100 ranking. Quality can be non-monotonic in K, and if the reference quality is zero the inequality admits K=10. These are oracle-defined conditional subgroups, not intrinsic difficulty classes or inference-time labels.

Source inspection of current `run.py` and `protocol.py` [E3/E4] verifies the following retained choices:

| A1 component | Exact retained implementation |
|---|---|
| Model and features | Five-class `LogisticRegression`, `class_weight="balanced"`, `max_iter=1000`; ordered Full 12-feature schema (4 query + 8 pool). Query-only and Pool-only remain ablation configurations. |
| Preprocessing | Median `SimpleImputer` then `StandardScaler`, fitted inside each training pipeline. |
| Outer CV | `StratifiedKFold(5, shuffle=True, random_state=repeat)` for repeats 0…9. **A1 strata are {10}, {20,30}, {50,100}, unlike Level C's binary Easy/Hard strata.** |
| Inner objective | Three stratified folds on outer training data; maximize pooled inner-OOF Hard Average Precision using `average_precision_score(labels>10, hard_score)`. Multiclass log loss is diagnostic, not the selection objective. AP is a step-wise precision-recall summary, not trapezoidal PR-AUC. |
| C selection and tie-break | Grid {0.01,0.1,1,10}; select the smallest C among scores `np.isclose` to the maximum. Thus the tie rule includes numerical near-ties. Inner/model seeds are `repeat*100+fold`. |
| Missing classes | Align probabilities to [10,20,30,50,100], assign absent class probability 0 and record availability. Aggregate availability is logical AND over contributing models; a class absent in any repeat stays unavailable to the shifted policy for that query. The binary helper returns Hard probability 0 if class 1 is absent; current main CV uses the multiclass path. No general single-class fitting fallback is implemented. |
| OOF aggregation | Arithmetic mean of each query/configuration's 10 held-out class-probability vectors; one vector/query, not ten independent observations. |
| Hard probability | `p_hard_oof = p_20+p_30+p_50+p_100`, before any policy-target loop. It has no target-specific tie-break. |
| Probability calibration | No temperature fitting, isotonic regression, Platt fitting, or other probability-calibration stage occurs in these functions. Retain the uncalibrated model probabilities; class weighting means empirical probability calibration is not guaranteed. Lambda adjustment is budget matching, not probability calibration. |
| Probability-to-K rule | Maximize `log(max(p_K,1e-12)) + lambda*g(K)` over available classes, where `g(K)=−(K−mean(grid))/std(grid)` on the fixed grid. Absent classes receive −infinity. Exact score ties choose smaller K by ordered argmax. If the entire availability mask is empty the function returns K=10; no distinct per-row empty-mask branch is present. |
| Lambda search | One shared lambda for the pooled OOF batch; 80 bisection steps on [−100,100]. Among visited candidates choose by `(absolute cost deviation, mean K, abs(lambda), lambda)`. Feasible iff absolute deviation ≤0.1. No quality labels enter this cost search. |
| Historical numerical settings | A1 SEED=20261117, BOOTSTRAPS=2000, PERMUTATIONS=10000; target grid {11,12,14,17,20}. Historical settings remain recorded as-is, distinct from approved future bootstrap_n/seed_root. The two OP roles do not newly ratify every target as a primary endpoint. |

Current common-output provenance is supported: P3 records p_hard_oof from the Full aggregated probabilities and K_pred from Full `policy_K` at targets 11/20 in the same current output chain. `run.py:stage_ct21` computes both from `aggregate["full"]`. Some earlier P5 reports [E5/E13/E17] state that the same-model relationship was not established; retain that historical caveat and state the narrower current-source/P3 linkage rather than silently rewriting those reports. Level B versus D still compares different ranking/mapping rules, not a controlled isolation of probability-to-K mapping alone.

Historical A1 remains SUPERSEDED/UNRESOLVED: P3 reports identical historical/current hard scores despite a historical 13-feature schema, without an explanation. P1 runner/fold hash mismatches, unavailable expected split-ID hashes, absent authoritative statistical configuration, and undeclared thread settings remain limitations. Approval of D6 does not establish historical provenance. Any future change to these retained methodological choices requires reassessment and separately authorized reruns of A1 and affected P5 outputs.

### 2.5 D7: implementation boundary

The historical `improvement/improvement_2/configs/statistical_config.yaml` exists and still has null research settings and pending Gate C approval text [E1]. Those bytes are historical evidence, not the updated approved settings. The recommended future authoritative file is `improvement/improvement_2/configs/statistical_analysis_config.yaml`; its creation is **NOT_EXECUTED**. Before migration, inspect wrappers and all config consumers, register the mapping and version, and preserve old input hashes/manifests. Neither YAML file is created or modified here. A new configuration alone does not resolve the full provenance chain required by P3 criteria 3 and 21.

## 3. Outstanding research decisions and execution restrictions

| Item | Status |
|---|---|
| Methodology approval | **APPROVED** |
| Protocol/configuration implementation | **NOT_EXECUTED** |
| Primary CT2.4 improvement hypothesis | **PENDING** |
| Candidate improvement model | **PENDING** |
| delta_imp | **PENDING** |
| Candidate-specific MDE | **NOT_ESTABLISHED** |
| Gate E6 statistical feasibility | **NOT_ESTABLISHED** |
| Gate C rerun authorization | **NOT_GRANTED** |
| Gate E execution | **NOT_AUTHORIZED** |
| CT2.4 execution | **NOT_AUTHORIZED** |
| TEST access | **NOT_AUTHORIZED** |

delta_imp is a future minimum meaningful improvement for CT2.4, separate from the exploratory Gate C threshold delta_C. Do not select delta_imp merely to satisfy Gate E6. Candidate-specific feasibility needs a candidate contrast and justified variance/design assumptions; neither is established by this record.

Verified entries of `results/mde_analysis/preliminary_mde.csv` [E7] illustrate comparison dependence: OP1 A−D, All n=809: 0.012331349783; OP1 B−D, All: 0.002959024522; OP1 C−D, All: 0.004857893907; OP2 D−Fixed-20, All: 0.009966827932. The latter's Oracle-Hard n=52 MDE is 0.119344042282. These are preliminary, nonofficial, comparison-specific values, not candidate MDEs or delta_imp. Approximately 0.01 is not a universal CT2.4 MDE.

Approval does not automatically close P2/P3 gaps. In particular, P2 preparation history is PARTIAL; P3 is P3_PARTIALLY_VERIFIED with criteria 3 NOT_VERIFIABLE and 21 PARTIALLY_VERIFIED, plus input/source linkage caveats [E1/E2]. Historical A1, P4, P5a, and all P5b evidence remains exploratory, including analyses described historically as "locked primary" within exploratory work.

This task authorizes creation of this Markdown document only. No TEST data or TEST artifacts may be read, opened, listed, inspected, or used. Do not train models, generate controller predictions, retrieve/rerank, run Gate C, execute Gate E or CT2.4, or rerun A1/P4/P5a/P5b. Do not modify `run.py`, either statistical configuration, existing protocols, canonical tables, results, manifests, or audit artifacts. Do not create scripts, install dependencies, change approved choices, pull, merge, switch branches, commit, or push. Experimental execution needs separate authorization even after implementation is reviewed.

## 4. Internal evidence references and verification limits

Paths below are repository-relative and were actually inspected. References identify source symbols/sections where more useful than line numbers. Review was read-only, limited to methodology source and Development documentation/results; scripts were not executed. Historical claims of hash checks are attributed to the stored reports, not represented as a fresh full manifest audit. No TEST artifacts were accessed.

| ID | Inspected repository path and location | Supported claim and limits |
|---|---|---|
| E1 | `improvement/improvement_2/configs/statistical_config.yaml`; `improvement/improvement_2/reports/p2_preparation_report.md`, Configuration and approval state / Handoff | Existing config has null research values; P2 contracts and historical PARTIAL status. Approval in this record does not edit it or settle unrelated missing-value policies. |
| E2 | `improvement/improvement_2/audit/p3_baseline_verification/P3_FINAL_REPORT.md`, criteria table, Current A1 verification, Provenance; `improvement/improvement_2/audit/p3_baseline_verification/evidence/oof_status.json`; `improvement/improvement_2/audit/p3_baseline_verification/evidence/op_status.json` | Counts, OP means, current OOF pooling/joins and verification gaps. Reported historical hash checks were not rerun. |
| E3 | `improvement/improvement_2/scripts/run.py`, constants; `strata`, `make_model`, `select_c`, `run_cv`, `stage_ct21`, `main` | Exact current A1 objective, grids, seeds, folds, preprocessing, aggregation, probability treatment, and different endpoint/frontier CI paths. Static verification only. |
| E4 | `improvement/improvement_2/scripts/protocol.py`, `align_probabilities`, `hard_probability`, `shifted_budget`, `bisection_policy`, `closed_form_difference`, `holm_adjust` | Class alignment/mask, probability-to-K mapping, cost matching and resample null algebra. No experimental execution. |
| E5 | `results/level_bounds/level_rules.md`; `improvement/improvement_2/scripts/analyze_information_bound.py`, lines 67–107, 172–175, 212–246; `results/level_bounds/manifest.json`, seeds | Allocation levels, exact multiset, Ridge/nested CV, stream derivation, ties, paired comparisons and MDE formula. Older same-model uncertainty statement is retained as historical wording, qualified in section 2.4. |
| E6 | `improvement/improvement_2/scripts/shared_helpers.py`, `paired_bootstrap` lines 143–188 and located `adjust_p_values` / `assess_cost_target` signatures | Paired aligned query resampling and percentile method/default rejection of invalid pairs. Does not itself implement Gate C or approve every caller. |
| E7 | `results/mde_analysis/preliminary_mde.csv`; `results/mde_analysis/early_stop_report.md` | Quoted MDEs, sample sizes, paired SD assumptions; preliminary only, no candidate-specific feasibility or stop decision. |
| E8 | `results/cost_matched_analysis/p5a_report.md`; `results/pareto_analysis/pareto_analysis.md`; `results/pareto_analysis/updated_after_p5b/pareto_analysis_updated.md` | Saved policy/fixed quality-cost points; strict descriptive dominance; batch/oracle distinctions. Initial missing-null-point statement is historical and followed by E10. |
| E9 | `results/cost_matched_analysis/gate_c_equivalence_audit.md`, side-by-side and OP numerical tables; `improvement/improvement_2/scripts/analyze_gate_c_audit.py`, arithmetic identity check / generated report | Latest audit introduced by `cbbb0f1`; equality of null expectations, 12-decimal saved arithmetic agreement, bootstrap differences and reporting limits. Legacy null was not rerun. |
| E10 | `results/cost_matched_analysis/addendum_null_points.csv`; `results/pareto_analysis/updated_after_p5b_null_addendum/pareto_frontier_with_null.csv` | OP1/OP2 arithmetic null values and subsequent frontier addendum; expected-null points are not deployable policies. No inference rerun. |
| E11 | `improvement/improvement_2/audit/CT2_Experiment_Protocol.md`, sections 2, 3.3, 6–9, 12–15 and A1 change history | Governing historical draft, feature amendment, oracle/CV definitions, pending design and authorization boundaries. Old pending statements remain in that draft; this record ratifies only the listed decisions. |
| E12 | `improvement/improvement_2/scripts/legacy/run_previous.py`, `gate_c`, lines 259–290 | Finite 1,000-permutation null, fixed scalar null during query bootstrap; archival source, not an executed comparator in this review. Legacy bootstrap draw count is corroborated by E9. |
| E13 | `improvement/improvement_2/scripts/analyze_feature_error.py`, lines 13, 20–23, 38–46; `results/feature_to_error/missingness_provenance.md` | Exact 24-test family, Spearman, 10,000 permutations, shared seed streams, Holm, and reported no missing primary features/outcomes. Earlier same-model caveat is not silently removed. |
| E14 | `improvement/improvement_2/configs/query_level_schema.yaml`, feature_columns / feature_groups / leakage_forbidden_predictors | Exact ordered A1 12-feature schema and separation of outcomes from predictors. Historical 13-feature checkpoint is not current A1. |
| E15 | `improvement/improvement_2/audit/oracle_mstar_audit.md`, counts/definition; `improvement/improvement_2/audit/feature_extraction_audit.md`, feature table | Stored M_star distribution and feature semantics/missingness. Feature audit includes historical 13-feature context; select the 12 names in E14. No referenced TEST evidence was followed. |
| E16 | `src/analysis/oracle_mstar.py`, `compute_mstar_labels`; `src/evaluation/retrieval_metrics.py`, `ndcg_at_k`; `src/evaluation/phase2_inputs.py`, `frozen_features` lines 23–47 | Actual oracle full-reference handling, linear-gain nDCG, feature calculations including Pearson rank correlation. Source inspection does not revalidate every stored input. |
| E17 | `results/allocation_analysis/allocation_error_analysis.md`; `results/targeting_analysis/mis_targeting/mis_targeting_report.md`; `improvement/improvement_2/scripts/analyze_targeting.py`, output/report locations and resampling calls | P4 conditional allocation decomposition and P5b-2 distinction between allocation error, targeting and realized loss. High thresholds were chosen after observing K distribution; descriptive/exploratory. |
| E18 | `improvement/improvement_2/README.md`; `improvement/improvement_2/reports/protocol_complement_report.md` | Historical run/layout context and pooled-OOF limitations. Some paths and historical TEST-isolation wording refer to earlier runner versions; current source and P3 qualify them. No referenced TEST data were opened. |

Evidence was available for each required topic. Remaining limitations are provenance/configuration completeness, historical schema/source discrepancies, distinct historical CI estimands, and the difference between theoretical null expectation identity and validation of a finite permutation procedure. None changes the APPROVED status of D1–D7 (including D1b/D1c); none authorizes an experiment.

## 5. Parameter glossary and methodological explanations

Status key: **Approved** means explicitly recorded in section 2. **Inherited** means an inspected implementation/protocol detail retained as context, without inventing a separate group decision. **Pending** means unresolved research design. For each entry, changing the value or method can affect comparability and requires documented reassessment; this record grants no execution authorization.

### 5.1 Evaluation parameters

**nDCG@10 — normalized Discounted Cumulative Gain at rank 10 (inherited metric).** Measures how relevant the first ten returned documents are, discounting lower ranks. The repository uses linear relevance gain: DCG@10 = sum_{r=1}^{10} rel_r/log2(r+1), IDCG uses the ten largest qrel relevances, and nDCG=DCG/IDCG (0 when IDCG=0). It supports quality comparisons across queries; mean nDCG is the measured allocation objective. Higher is better under the available judgments. Incomplete judgments and the gain convention limit interpretation; it does not measure answer correctness. Changing cutoff, gain, or qrels changes outcomes and invalidates direct reuse of labels/quality analyses [E16].

**K — reranking budget / selected subset size (approved domain context).** K is the number of candidates sent to the reranker, from {10,20,30,50,100}; the underlying candidate pool has size **N=100**. Thus K is not the original full pool size except at K=100. A Fixed Prefix-K reranks the first K RRF candidates. Larger K costs more pairs but need not improve nDCG monotonically. Changing the grid or selection rule changes measured outcomes, M_star, and allocation feasibility.

**Mean K (mean reranked pairs/query).** Defined as n^{-1} sum_q K_q. It summarizes workload and supports OP matching; a distribution is also needed to describe heterogeneity. It is a proxy because token lengths, batching, padding, accelerator utilization, model choice, retrieval, feature computation, routing, and generation contribute different costs. Equal Mean K does not imply equal P50/P95 latency or total compute. Changing the cost metric requires direct measurement and a new matching specification.

**Fixed-K baseline.** Assigns the same K to every query using the saved RRF prefix/reranking procedure. It is a reproducible deployable reference that isolates adaptive allocation's value. It lacks query-specific budgets; it is not generally matched to arbitrary target means. Changing K moves both quality and cost and must not be selected retrospectively to favor a comparison.

**Cost matching and tolerance ±0.1 (approved D2).** Compare mean workloads with absolute rule |Mean K−target|≤0.1, or the stated baseline's Mean K for a direct comparison. It is an allowance of 0.1 pair/query, not 10% or the historical calibrator's 5%. It accommodates discrete steps while restricting workload differences. It does not preserve the entire distribution; allocation-level experiments additionally require exact multiset equality. A tighter rule can make targets unavailable; a looser rule weakens cost comparability.

**OP1 and OP2 — operating points (approved D4).** OP1 target Mean K=11 is primary; OP2 target=20 is secondary and exploratory. They locate policy behavior along the quality-cost curve rather than define class labels or supervised regression targets. Retaining roles limits outcome-dependent promotion of a favorable result. Both historical observations remain exploratory; primary designation alone is not confirmatory registration. Changing targets/roles changes the research contrast and requires advance justification.

**Pareto dominance and Pareto frontier (inherited descriptive analysis).** Point a dominates b if cost_a≤cost_b and quality_a≥quality_b with at least one strict inequality. The frontier contains undominated points among the included set. P5 uses raw mean cost and quality with no dominance tolerance [E8]. The ±0.1 matching tolerance does not change this strict dominance rule. The frontier helps inspect trade-offs, not choose a utility-optimal point or establish statistically reliable dominance. Changing included oracle/batch/null points changes the frontier; label their availability and deployability explicitly.

### 5.2 Gate C parameters

**Gate C and adaptive allocation (approved D1).** Gate C compares current query-specific K assignment with a reference that preserves its budget distribution but removes query targeting. It asks whether mapping particular budgets to particular queries adds quality. It differs from candidate-versus-current CT2.4 and from oracle headroom. It does not establish that pool features cause benefits or that the whole pipeline is faster. Changing the comparison or null changes the research question.

**Cost-matched null / closed-form null (approved).** Under uniform reassignment of the observed K multiset, each query can receive any observed K with its empirical frequency. Its exact expected mean quality is available without simulating permutations:

\[
\pi_K=\frac{\text{Number of queries assigned }K}{\text{Number of queries}},\qquad
Q_{\mathrm{null}}=\sum_K\pi_K\,\operatorname{mean}_q[\mathrm{nDCG@10}(q,K)],
\]
\[
\Delta_C=Q_{\mathrm{policy}}-Q_{\mathrm{null}}.
\]

pi_K is the **allocation proportion**, not a model class probability for a particular query. Its sum is one; Q_policy averages the outcomes at actual query-specific budgets. Delta_C is adaptive allocation gain in absolute nDCG units. A positive gain means better targeting than this expected null, not necessarily better quality than a Fixed-K baseline. A different reassignment scheme (for example subgroup-restricted assignment) defines a different null and cannot inherit the same identity without checking it.

**Hypothetical example (not repository evidence).** Suppose 100 queries have 80 K=10 slots and 20 K=20 slots. Mean Fixed-10 quality is 0.700 and mean Fixed-20 quality is 0.720. Then pi_10=0.8, pi_20=0.2, Mean K=12, and Q_null=0.8×0.700+0.2×0.720=0.704. If the targeted policy's mean is 0.710, Delta_C=0.006. Every permutation still allocates exactly 80 ten-slots and 20 twenty-slots, but removes the original query-budget association. The closed-form null is the mean over such assignments, not a particular deployable allocation or fractional reranking action.

**Legacy permutation-null (archival).** Approximates expected reassignment quality by averaging finite permutations. It makes the same expectation explicit computationally but adds Monte Carlo error; the inspected archived version also fixes its estimated scalar null before bootstrapping [E12]. Retain it for history; do not rerun it. Switching to it as primary requires a separately approved, locked specification before new results are viewed.

**Bootstrap recomputation of pi_K and Fixed-K means (approved).** In each query resample, derive proportions from sampled assignments and means from the sampled outcomes, then recompute Delta_C. Their covariance matters because both come from the same queries. Freezing proportions or baseline means conditions on different quantities and can change the CI. This is not controller retraining. The expectation identity by itself determines neither an uncertainty model nor a CI; section 2.1 records historical implementation differences.

**delta_C=0.0025 and decision labels (approved exploratory threshold).** This is an absolute benefit threshold of 0.0025 nDCG, not a relative percent. ABOVE requires L>0.0025; BELOW requires U<0.0025; otherwise INCONCLUSIVE, including equality at a bound. It retains the existing benefit rule. BELOW does not imply negative Delta_C, and INCONCLUSIVE does not establish equivalence or zero effect. Changing the threshold changes classifications. delta_C is distinct from the pending delta_imp for CT2.4.

### 5.3 Statistical parameters

**Bootstrap and bootstrap_n=10000 (approved D1b).** A nonparametric bootstrap repeatedly samples queries with replacement and recomputes a statistic to approximate sampling variation. Ten thousand is the number of simulated resamples, chosen for numerical stability of quantiles, not the independent sample size. Historical A1's 2,000 draws remain unchanged. More resamples reduce simulation error but cannot add queries, remove design bias, guarantee narrower CIs, or ensure greater power. Query dependence, rare outcomes, and nonsmooth statistics may limit validity; changing the resampling unit changes the inference.

**Paired query-level bootstrap (approved where applicable).** Use the same sampled indices and multiplicities for both policies, features/outcomes, and all relevant K outcomes. This preserves within-query covariance and estimates a paired contrast. Independent resampling of two policy vectors destroys pairing. IDs must be aligned explicitly, and ten OOF repetitions do not create ten independent queries. Dependency across queries would require additional design consideration beyond this retained method.

**Percentile bootstrap and 95% confidence interval (inherited method, approved retained confidence level).** Use empirical 2.5th and 97.5th percentiles of the bootstrap statistic as bounds. A confidence interval expresses repeated-sampling uncertainty under assumptions; it is not a 95% posterior probability that the fixed parameter lies in the realized interval. Percentile intervals can have poor coverage with skewness, ties, rare subgroups, or bias. Switching to studentized or bias-corrected intervals changes the procedure and requires justification; do not silently reinterpret old intervals.

**Significance level alpha=0.05 (approved D3), Type I error and Type II error.** Type I error is rejecting a true null; alpha is the nominal false-positive rate for a valid pre-specified test (with multiplicity controlled as specified). Type II error is failing to reject a false null. alpha=0.05 provides a conventional error budget, not a probability the null is true or the result will replicate. Changing alpha changes rejection thresholds and MDE; outcome-dependent changes invalidate nominal guarantees.

**Statistical power=0.80 (approved D3).** Power is the probability of detecting a specified effect under a specified alternative/design; 0.80 corresponds to beta=0.20 at that alternative. It is a planning assumption for sensitivity/MDE, not an observed property guaranteed by having 809 queries. It depends on variance, subgroup size, testing family, and analysis. Higher target power generally demands more observations or a larger detectable effect.

**seed_root=20261205 and independent random streams (approved root; inherited derivation).** A seed initializes reproducible pseudorandom operations. Separate bootstrap/CV/tie/permutation states prevent incidental consumption by one operation from shifting another. The recorded four states and child-stream rules are in section 2.3; preserve software versions and operation order as well as seeds. A seed does not make evidence unbiased, and independence is an intended pseudorandom separation rather than a mathematical proof. Changing streams can shift finite-simulation results and must be recorded; never search seeds for favorable outcomes. Historical A1 uses its own retained seeds.

**Permutation test (inherited P5 primary association method).** Randomly permute outcome labels across queries to approximate an exchangeable null association distribution. The locked feature analysis uses two-sided |Spearman rho|, 10,000 permutations and (exceedances+1)/10001 [E13]. It differs from Gate C's budget permutation and from a bootstrap. Exchangeability and the statistic must be justified; changing them changes the null. The plus-one rule prevents a reported zero p-value from finite simulation.

**Multiple testing, Holm correction and the exact 24-test family (approved correction; inherited family).** Testing many hypotheses increases the chance of false positives. Holm orders m raw p-values, compares successive p_(i) with alpha/(m−i+1), and yields monotone adjusted p-values; it controls family-wise error under valid individual p-values without requiring independent tests. Here m=24: each of the 12 A1 features crossed with Signed_OAE_OP1 and Realized_Gain_OP1. Exploratory OP2/absolute-error associations are outside this family, not extra primary tests. Holm reduces false-positive risk and can reduce sensitivity; changing the family after viewing p-values undermines the registered interpretation.

**Spearman correlation (inherited).** Pearson correlation of rank-transformed variables, with tied values receiving ranks per the library method. It measures monotonic association, not causation or necessarily a linear relation in raw values. It is used for feature-to-error/gain relationships and descriptive score-budget agreement. Many tied/zero gains limit resolution; a constant variable makes correlation undefined. Distinguish it from A1's `rank_correlation_union` feature, which is calculated with Pearson correlation on retrieval ranks [E16]. Changing association measures changes sensitivity and requires a documented family specification.

**MDE — Minimum Detectable Effect (preliminary planning calculation).** The approximate two-sided paired-comparison formula is

\[
\mathrm{MDE}\approx(z_{1-\alpha/2}+z_{\mathrm{power}})
\frac{\mathrm{SD}(\text{paired differences})}{\sqrt{n}}.
\]

Here n is independent query count (809 overall or 52 in Oracle-Hard), not full candidate-pool N=100 or bootstrap_n. P5 uses sample SD with ddof=1, alpha=.05, power=.80 [E5/E7]. The normal approximation assumes suitable sampling/variance behavior and a specified contrast; it is not an exact power analysis for a bootstrap decision rule, rare subgroup, multiplicity-adjusted family, or a newly selected candidate. Each comparison has its own variance and hence MDE. Changing candidate, sample size, family, or test requires reassessment.

**delta_imp — minimum meaningful improvement (PENDING).** This would encode the smallest practically worthwhile candidate-versus-current improvement for CT2.4. It is a scientific/operational criterion, whereas MDE describes design sensitivity and delta_C specifies benefit relative to Gate C's null. Statistical significance can occur for a practically trivial effect; a meaningful effect may be statistically inconclusive in a small sample. No delta_imp value is approved; do not choose it to fit the preliminary MDE or pass Gate E6. Statistical alpha=.05 is also entirely distinct from Ridge regularization alpha.

### 5.4 Machine learning parameters

**Ridge Regression and Ridge alpha (approved Level C model; inherited grid).** Ridge predicts continuous oracle gain using a squared-error objective with L2 coefficient penalty, conventionally ||y−Xb||²+alpha||b||². Larger regularization alpha shrinks coefficients more; it is not statistical significance alpha. The seven values 0.001 through 1000 span weak to strong shrinkage with a compact fixed search. Standardization makes the penalty more comparable across feature scales. Ridge is linear and can miss nonlinear interactions; a wider grid or different learner changes model selection and requires reassessment.

**Twelve A1 features (approved retained schema).** The table uses the exact order in `query_level_schema.yaml` [E14], with calculations verified against source/audit [E15/E16]. Their shared purpose is to summarize query or pre-reranking pool characteristics without using qrels/outcomes as predictors. Retaining the schema preserves baseline comparability; individual feature inclusion is not proof of independent predictive value or causal effect. Changing definitions, order, tokenizer, index, corpus, or candidate-pool construction changes the learned input representation and requires validation/reassessment.

| Ordered feature / full description | Definition and purpose | Interpretation, limitations, and change consequence |
|---|---|---|
| 1. `query_length` — token count | Number of BM25-tokenized query tokens; query-size signal. | Larger means more tokens, not necessarily harder queries. Tokenization affects counts and fitted coefficients. |
| 2. `num_numeric_tokens` — numeric token count | Number of tokens for which `isnumeric()` is true; numeric specificity signal. | Unicode/tokenization rules matter; not an entity count. Redefinition changes the signal. |
| 3. `avg_idf` — average inverse document frequency | Mean indexed BM25 IDF over in-vocabulary query tokens; rarity signal. | Missing when no token has IDF; depends on corpus/index. A different index changes scale and meaning. |
| 4. `max_idf` — maximum inverse document frequency | Maximum of the same valid query-token IDFs; rarest-term signal. | Missing if none valid; one rare token can dominate. Changing IDF/index changes model inputs. |
| 5. `top1_top2_rrf_margin` — leading RRF score gap | First minus second RRF score; leading-candidate separation. | Scale depends on retrieval/fusion; does not directly estimate relevance confidence. Changing fusion changes margins. |
| 6. `top20_overlap` — sparse/dense top-20 overlap | Intersection size of BM25/Dense top-20 divided by 20; retrieval agreement. | Range 0–1 under ordinary unique lists; ignores deeper ordering. Different cutoff changes definition. |
| 7. `rank_correlation_union` — shared-document rank correlation | Pearson correlation of BM25/Dense ranks for documents present in both lists despite the name “union.” | Undefined for fewer than two pairs or zero variance; ignores missing-list documents. Replacing it with Spearman changes the feature. |
| 8. `score_entropy` — RRF score entropy | −sum_i p_i log(p_i), p_i=RRF_i/sum RRF; pool score dispersion. | Larger means more even normalized scores; assumes positive finite scores and depends on pool size. Changing normalization changes interpretation. |
| 9. `score_gini` — RRF score Gini coefficient | For sorted scores s, 2 sum_i i*s_i/(100 sum_i s_i)−101/100; concentration signal. | Larger means greater inequality, not necessarily quality. Positive-score N=100 assumptions matter; changing N requires formula review. |
| 10. `redundancy` — top-20 lexical redundancy | Mean pairwise token-set Jaccard similarity of title+text in RRF top-20. | Larger suggests lexical overlap; not semantic equivalence. No valid pairs yields missing; changing text fields/tokenization changes it. |
| 11. `concentration` — top-10 RRF score share | sum(top-10 scores)/sum(all pool scores); head concentration. | Larger means more fused score mass near the top; does not guarantee relevance. Zero totals/cutoff changes require explicit handling. |
| 12. `sparse_dense_disagreement` — normalized mean rank gap | Mean absolute BM25/Dense rank gap divided by 99 over shared candidates in the pool. | Larger indicates rank disagreement; no shared candidate yields missing. Normalization assumes N=100; list/pool changes affect comparability. |

`sparse_dense_agreement` is excluded as the historical complementary feature; `entity_count` is excluded. Do not mix the historical 13-feature inventory with current A1. Historical input missingness is handled by A1's fold-local imputer; the inspected canonical P5 feature analysis reports no missing values. That fact is not a general guarantee for future data or a newly approved global missing-value policy.

**Oracle gain prediction target (inherited Level C target).** g_q=max_K Q(q,K)−Q(q,10) measures available measured improvement over Fixed-10. It supplies supervised training targets for Ridge, not inference-time inputs. A zero gain does not imply zero relevance or intrinsic easiness. It differs from realized gain at K_pred and from M_star retention. Changing it changes what Level C learns.

**Feature standardization (inherited).** Fit means/scales on training rows, transform validation/held-out rows with those values. It stabilizes penalized fitting and prevents held-out feature distribution from entering fitted preprocessing. A1 additionally fits training-only median imputation. Using full-data preprocessing leaks held-out information; changing scaling affects regularization and coefficients.

**Nested cross-validation: outer 5 folds × 10 repetitions, inner 3 folds (approved fold counts, inherited repetitions/procedures).** Inner CV selects hyperparameters using only outer training data; the outer held-out fold generates predictions on queries excluded from fitting. Five folds balance training size and evaluation coverage; repetitions assess partition sensitivity and permit aggregation; three inner folds keep selection cost manageable. Level C uses binary Easy/Hard stratification; A1 uses three M_star groups and seeds 0…9. Stratification balances label groups but cannot create more rare-class examples. Different folds/repeats alter training sets, selection and variability. Nested CV reduces leakage from tuning but does not eliminate dataset contamination, repeated researcher selection, preprocessing errors, calibration/batch-selection dependence, or research overfitting.

**MSE — Mean Squared Error and hyperparameter selection (inherited Level C).** MSE=mean((predicted gain−observed gain)²). It penalizes larger gain-prediction errors and provides a fixed inner selection objective; its unweighted fold average and first-minimum Ridge tie rule are in section 2.3. MSE is not nDCG or the final assignment objective. Changing to rank loss or quality-based tuning changes the learning problem. A1 instead selects LR C by pooled Hard AP, with smallest-C `np.isclose` tie-breaking; LR C is inverse regularization strength, unlike Ridge alpha.

**Missing-class handling (approved retained A1 choice).** Some training folds may not contain each budget label. Align predicted columns by class labels, fill missing classes with zero and mask unavailable classes for budget selection, retaining the AND-across-repeats availability rule. This avoids pretending a missing class was learned but can suppress a class present in other repeats. The pipeline does not implement a general one-class training remedy. Changing masking/aggregation changes possible budgets and requires A1/downstream reassessment.

**Out-of-fold (OOF) prediction and aggregation (approved retained A1; inherited Level C).** Each query's prediction is generated when it is held out of model training; A1 averages ten probability vectors and Level C averages ten gain predictions. This yields one analysis unit/query. Averaging reduces partition noise but is not an independent final deployment evaluation. If a held-out query affects a later shared batch lambda, that policy-selection dependence remains; model OOF alone does not validate the entire selection pipeline. Changing pooling changes scores and allocations.

**Probability calibration (approved retention of existing behavior).** Calibration means agreement between predicted probabilities and observed frequencies. The inspected A1 code applies no separate probability calibrator, temperature fit or recalibration after OOF aggregation. Its class-weighted LR scores must not be called empirically calibrated without assessment. Adding Platt/isotonic/temperature fitting would be a methodological change and needs an appropriately isolated fitting population and reassessment.

**p_hard_oof, K_pred and probability-to-K mapping (approved retained A1).** p_hard_oof sums the held-out averaged probabilities of M_star>10; it estimates a model Hard score, not oracle truth. K_pred is the available discrete budget selected by the log-probability/lambda rule in section 2.4. Lambda favors smaller budgets as it increases and is shared to match batch Mean K; this is cost matching, not probability calibration. Level B ranks p_hard_oof, whereas D uses the multiclass shifted choice; their assignments can differ even with common probability provenance. Changing the mapping, absent-class masks, search bounds/ties or pooling changes K_pred and all dependent analyses.

### 5.5 Oracle and allocation parameters

**M_star, Oracle-Easy and Oracle-Hard (approved D5).** M_star is the smallest grid budget retaining at least 99% of measured Full reference nDCG, with fallback 100. The 0.99 threshold retains the historical quality criterion; it is not a difficulty probability. Oracle-Easy/Hard split at 10 gives 757/52 stored Development queries. Because outcomes define these groups, conditional results cannot establish intrinsic difficulty or be directly used at deployment. Changing tau, Full-reference handling or the budget grid changes labels and requires renewed validation.

**Oracle gain (inherited definition).**

\[
g_q=\max_{K\in\{10,20,30,50,100\}}[\mathrm{nDCG@10}(q,K)]-\mathrm{nDCG@10}(q,10).
\]

It measures optimistic available headroom over Fixed-10 and is the ranking score for A and target for C. It uses relevance outcomes and hence is an oracle quantity. It does not identify which K best uses each scarce slot; changing the baseline/grid changes gains.

**K multiset and rank_matched_budget_multiset (approved assignment rule).** A multiset records each budget with multiplicity. Preserve the OP's exact 809 saved K slots; sort scores descending and assign the largest slots to the highest scores. This holds the distribution and total workload fixed while varying targeting. It is stronger than matching Mean K; it does not match real latency or subgroup costs. Changing slot counts changes the feasible assignment problem and the bound.

**Rank-based allocation (inherited operational method).** Levels A/B/C apply that rank-matching rule using oracle gain, Hard score, or Ridge gain respectively. It is simple and interpretable but ignores each query's detailed utility at each individual K and depends on the full batch. High score need not mean that every larger slot helps; this limits deployment and optimality claims.

**Assignment-optimal allocation and Linear Sum Assignment (inherited A* implementation).** Form one column per available K slot and one row per query, with cost −Q(q,K_slot), then use `scipy.optimize.linear_sum_assignment` to minimize total cost. With one slot/query and the exact fixed multiset, this maximizes total measured nDCG. It is an upper bound for that all-query objective within the observed grid/quality matrix, not for unmeasured methods, another pool, or every subgroup. Multiple optimal assignments may exist. Changing constraints, objective or missing-quality handling changes the bound; missing assigned outcomes are rejected in P5.

**Why A is not A*.** Ranking queries by their maximum attainable gain loses information about which budget attains that gain. **Hypothetical example:** two queries have Q10=0.50 each; query X has Q20=0.50 and Q100=0.90, while query Y has Q20=0.80 and Q100=0.80. With slots {10,20}, gain ranking gives K20 to X (gain score .40 versus .30) for total quality 1.00; assignment optimization gives K20 to Y for total 1.30. Thus even perfect oracle gain ranks need not optimize the available slots.

**Tie-breaking and tie-breaking sensitivity (inherited).** Equal ranking scores are resolved by a seeded permutation followed by stable sorting. Level A uses 200 independently derived seed states to summarize how its quality changes across ties, not to select the best seed. Fixed deterministic seeds make reproduction possible but do not remove substantive ambiguity; no guarantees are made for query/subgroup allocations. Changing ties may move assigned budgets and quality without changing cost. A1's smaller-K and smallest-C rules are separate tie mechanisms.

**Levels A, A*, B, C, D and deployment categories.** A is gain-ranked oracle; A* is assignment-optimal oracle; B ranks p_hard_oof; C ranks held-out Ridge gain; D retains saved current K_pred. A/A* require unavailable outcomes at inference and are non-deployable. B/C avoid direct held-out outcome use in their scores but depend on full-batch ranks and a reference slot multiset, so they are not directly deployable per-query controllers. D's mapping and Fixed-K have deployable policy forms; pooled-OOF measurements still remain exploratory and are not a final independent deployment test. Treating oracle/batch references as deployable exaggerates attainable performance; changing category/constraints requires a new method specification.

### 5.6 Reproducibility and research integrity

**SHA-256 — Secure Hash Algorithm, 256-bit.** A deterministic digest of file bytes used to detect changed inputs/outputs. An input hash identifies what was consumed; an output hash identifies what was produced. A hash supports integrity but does not prove correctness, authorization, or source provenance by itself. CRLF/LF differences change raw hashes; use explicitly labeled normalization comparisons rather than silently treating bytes as identical. Changing files requires new hashes and a new artifact/version, not retroactive replacement of old records.

**Artifact manifest.** A structured record of run identity, source/config/protocol references, input/output hashes, commands, environment, seeds and status. Its purpose is traceability from inputs through code to results. Missing fields or matching output hashes alone cannot establish a complete provenance chain; P3 records such limitations. A future run must preserve prior manifests and register its own configuration and outputs.

**Git commit SHA.** Identifies a repository object/version; the full SHA in section 1 identifies this review's HEAD. Working-tree state matters because uncommitted and ignored inputs may differ from that commit. A commit does not prove that a given historical run used every referenced input. Changes require recording the new commit and dirty state; no commit or push is authorized here.

**Configuration versioning (approved D7).** Maintain one authoritative configuration for future approved analyses while preserving prior versions, hashes, consumer references and manifests. The proposed new filename is an unexecuted migration strategy, not an already authoritative artifact. Inspect wrapper compatibility first. Changing a historical configuration without versioning breaks linkage; creating a new file does not automatically satisfy all P3 provenance criteria.

**Input and output provenance.** Provenance links each dataset split/query ID, feature schema, source revision, fitted procedure, prediction and result to its producer and recorded inputs. Current common-output linkage is narrower than full historical execution verification. Missing expected hashes, mismatched runner/fold hashes, or unexplained schema changes must remain marked; numerical equality alone does not establish common origin. Future corrections require explicit lineage and reassessment, not invented records.

**Historical artifact integrity.** Preserve original results/configuration/manifests even if settings are now superseded or incomplete. Modifying old manifests merely to match newly edited configurations falsely implies those inputs were used historically and destroys the ability to audit discrepancies. Append a new version/record that explains the mismatch and affected outputs instead. This documentation task changes no historical artifact.

**Exploratory versus confirmatory evidence.** Exploratory work supports diagnosis and hypothesis formation after or alongside observation of outcomes; confirmatory work evaluates a pre-specified design with controlled analysis choices and appropriate validation. A locked test family within historical exploratory work does not retrospectively make it confirmatory. New methodology approval cannot erase prior observation or researcher selection. Future confirmatory status requires a separately registered candidate/design and execution authorization.

**Methodology approval versus execution authorization.** Approval records which methods the group accepts; authorization grants permission to run a specified scope. The nine entries are APPROVED based on user confirmation, with no fabricated member signatures. The only current authorization is this documentation task. Protocol/configuration implementation is NOT_EXECUTED; Gate C rerun is NOT_GRANTED; Gate E and CT2.4 are NOT_AUTHORIZED; TEST access is NOT_AUTHORIZED; delta_imp remains PENDING. Changing that status requires explicit subsequent authorization and the outstanding research decisions, not an inference from this glossary.
