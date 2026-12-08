# H4 budget-specific utility — bounded feasibility pilot

**Status: COMPLETE; exploratory Development-only pilot.** The user approved the candidate, A1-matched conditional protocol, offline calibration, delta_imp=0.005, planning effect=0.01 and staged E6 exception. This is not formal Gate E activation or independent confirmatory CT2.4.

**Primary OP1 candidate decision: BELOW_REQUIREMENT. Approximate E6 screen: SATISFIED. Gate E readiness: NOT_READY_FOR_ACTIVATION_ON_THIS_PILOT.** Candidate performance and statistical sensitivity are separate outcomes; OP2 cannot rescue OP1.

## Training and validation

Exactly 809 unique queries: 647 TRAIN and 162 VALIDATION. All 50 outer memberships matched saved Current before fitting. Exactly 1100 real pipeline fits and 8,090 held-out vectors; each query is held out ten times and has one aggregated gain vector. Synthetic tests passed: 8. Inner/outer partitions are disjoint; preprocessing is training-fold-only. Four signed targets are Q(K)-Q(10); K=10 prediction is exactly zero. No target clipping or monotonicity projection. Existing 12 ordered A1 features only.

The model is four-output Ridge with a shared alpha. Seven fixed alphas, three inner folds, unweighted mean inner-fold MSE and smallest-alpha exact tie-breaking were used. Outer folds are 5×10 with seeds 0…9; inner seed is repeat*100+fold, using A1's three M_star strata. No Current fitting, alternate models, new retrieval or Cross-Encoder inference occurred.

Selected alpha distribution across 50 outer refits: `{"1000": 50}`. Fold CSV includes selected alpha and all seven inner-CV losses; OOF/fold predictions can be reused without repeating this training.

## Quality and cost

| OP / role | lambda | H4 Mean K | Current Mean K | Matched | H4 nDCG | Current nDCG | Difference | Relative difference | 95% CI | Decision |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| OP1 / PRIMARY | 0.00122785568237 | 11.001236094 | 10.988875155 | True | 0.702869546 | 0.702496243 | 0.000373304 | 0.0531% | [-0.002346196, 0.003267928] | BELOW_REQUIREMENT |
| OP2 / SECONDARY_EXPLORATORY | 0.000296977258534 | 20.000000000 | 19.987639061 | True | 0.707757069 | 0.708269559 | -0.000512491 | -0.0724% | [-0.006658383, 0.005730918] | INCONCLUSIVE |

Both individual target deviations and the direct candidate−Current Mean K deviation must be <=0.1. Utility is predicted gain−lambda*(K−10); ties favor smaller K. Calibration uses predictions/cost only, brackets [−100,100], 80 bisection steps and the locked lexicographic cost rule. No quality-based repair, random mixing, online updates or post-hoc grid expansion. Full count/proportion distributions and all cost deviations are in evaluation_results.csv.

| OP | Improved / harmed / unchanged | Oracle-Easy mean difference (n=757) | Oracle-Hard mean difference (n=52) |
|---|---|---:|---:|
| OP1 | 12 / 14 / 783 | 0.001349728 | -0.013841180 |
| OP2 | 37 / 46 / 726 | -0.002061559 | 0.022038371 |

Oracle-Easy/Hard are outcome-defined conditional groups, not deployment labels. These are descriptive subgroup decompositions, not additional primary tests.

### Fixed-K references (descriptive)

| OP | Fixed K | H4−Fixed | Current−Fixed | H4 cost-matched | Current cost-matched |
|---|---:|---:|---:|---|---|
| OP1 | 10 | -0.002397961 | -0.002771265 | False | False |
| OP1 | 20 | -0.009527208 | -0.009900511 | False | False |
| OP1 | 30 | -0.008461505 | -0.008834808 | False | False |
| OP1 | 50 | -0.006719507 | -0.007092811 | False | False |
| OP1 | 100 | -0.003458295 | -0.003831598 | False | False |
| OP2 | 10 | 0.002489562 | 0.003002052 | False | False |
| OP2 | 20 | -0.004639685 | -0.004127195 | True | True |
| OP2 | 30 | -0.003573982 | -0.003061491 | False | False |
| OP2 | 50 | -0.001831985 | -0.001319494 | False | False |
| OP2 | 100 | 0.001429228 | 0.001941719 | False | False |

OP1 versus Fixed-10 is not cost-matched. Fixed-K differences are separate descriptive questions, without additional hypothesis tests. Mean K is a cost proxy, not end-to-end latency.

## Candidate-specific feasibility

OP1 sample SD(d), ddof=1: 0.04041049028404532; MDE_0: 0.003980372307555391. MDE_0=(z_0.975+z_0.80)*SD(d)/sqrt(809), estimating detectability against zero. Detectability above delta_imp instead depends on planning_effect−0.005. The primary planning margin is 0.005; screen satisfied iff MDE_0<=0.005 for a matched OP1. This does not estimate a true candidate effect or guarantee bootstrap power.

| Planning effect | Margin above delta_imp | MDE_0 | Approximate screen |
|---|---:|---:|---|
| 0.0075 | 0.0025 | 0.003980372307555391 | NOT_SATISFIED |
| 0.0100 | 0.0050 | 0.003980372307555391 | SATISFIED |
| 0.0150 | 0.0100 | 0.003980372307555391 | SATISFIED |

## Interpretation and limitations

SUCCESS requires lower 95% CI>0.005; BELOW_REQUIREMENT requires upper CI<0.005; otherwise INCONCLUSIVE. Matching/integrity/protocol failures mean INVALID/UNAVAILABLE. A BELOW_REQUIREMENT result can still have positive gain; upper CI<0 additionally indicates degradation. Evidence of OP1 degradation under that rule: False.

Shared paired-bootstrap helper: 10,000 query resamples, percentile 95% CI, root 20261205, bootstrap stream 3203859712, common draws across OP1/OP2. Predictions/policies are fixed: no refitting or lambda recalibration within draws. Ten repetitions/four outputs do not increase independent n. The approximation omits full training/selection uncertainty and does not guarantee bootstrap power.

The comparison is conditional on saved pooled-OOF Current evaluation: both policies calibrate offline on the full Development batch. It is not an independent deployment evaluation. Nested candidate CV matches Current outer folds, but repeated training sets overlap; fixed-policy query CIs do not capture the whole learning pipeline. Historical Current provenance limitations remain; existing P1/P3 gaps were not reopened or repaired. This is a joint target/model/inner-objective/decision-rule change, not causal isolation of learning objective alone. Budget-specific utility differs from P5 Level C's maximum-gain ranking.

No thresholds or grids were changed after observing outcomes. This one pilot stops here; group review must consider primary performance, E6 sensitivity and practical benefit separately before any formal Gate E activation or further experiment. No automatic alternative-model search is authorized. No TEST access, other experiments, changes to Improvement 2B, historical modifications, dependency installation, commit, merge or push occurred. Exact inputs/configuration freeze, fold memberships, seeds, commands, environment and output hashes are in manifest.json.
