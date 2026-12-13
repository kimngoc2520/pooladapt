# Improvement 2A — Final Research Decision

Date: 2026-12-08. Authority: user-directed closure of the current investigation. Scope: existing exploratory evidence from 809 SciFact Development queries. **The current Improvement 2A investigation is closed without further experiments. Gate E activation is NOT APPROVED. H4 is not accepted as a replacement controller.**

## Decision and supporting evidence

- **Current Full controller — Gate C primary OP1: BELOW.** At Mean K=10.988875, gain over its closed-form cost-matched null is −0.003233, with 95% CI [−0.005853, −0.000741], relative to the approved benefit threshold delta_C=0.0025. This does not support the required adaptive-allocation benefit for this controller and protocol.
- **H4 — primary OP1: BELOW_REQUIREMENT.** At Mean K=11.001236, H4−Current quality gain is +0.000373, with paired 95% CI [−0.002346, +0.003268]. Both policies and their direct Mean K difference satisfy the approved 0.1 tolerance. The upper bound is below delta_imp=0.005; the observed gain does not meet the approved improvement requirement. The interval includes zero, so this is not evidence of degradation relative to Current.
- **Candidate-specific MDE_0: 0.003980** (unrounded 0.003980372307555391), using paired sample SD=0.04041049028404532, n=809, alpha=0.05 and target power=0.80. The approximate **E6 feasibility screen is SATISFIED** at planning effect 0.01 because MDE_0 is below the margin 0.01−0.005=0.005. This is a sensitivity screen, **not evidence of improvement**, a guarantee of bootstrap power, or formal Gate E activation.
- OP1 remains primary. OP2 remains secondary/exploratory and cannot rescue the primary result; H4 OP2 is INCONCLUSIVE. No endpoint, threshold or hyperparameter grid is changed in response to these outcomes.

P4 separates allocation errors from actual quality gains and harms; over-allocation alone does not establish waste or mis-targeting. P5 identifies oracle assignment headroom, but its score-based references do not establish that the existing features can recover it. H4 selected Ridge alpha=1000, the strongest value in its fixed grid, in all 50 outer refits. Strong regularization, sparse gains and limited predictive signals are **possible explanations**, not established causal findings. H4 changed the learning target and necessary decision rule jointly, so its result does not isolate the causal effect of either component.

These findings concern Current and this particular H4 candidate under the saved pooled-OOF Development protocol. They **do not establish that all adaptive allocation methods are ineffective**. H1 (ordinal/cost-sensitive Logistic Regression), H2 (nonlinear models) and H3 (Hard-probability thresholding) remain **untested improvement alternatives**; this closure neither rejects them empirically nor authorizes their execution.

## Evidence preservation and research priority

Preserve **Fixed-K, Current and H4** results, predictions, configurations, manifests and negative/inconclusive findings as research evidence. Keep the approved thresholds unchanged: delta_C=0.0025, delta_imp=0.005, cost tolerance=0.1, and the registered pilot planning parameters. Do not relabel these exploratory results as independent confirmatory or deployment evidence. Fixed-10 comparisons at OP1 remain unmatched in cost; Mean K remains a cost proxy. Existing historical provenance caveats and the limits of fixed-policy bootstrap inference remain applicable.

**Prioritize Improvement 2B and subsequent controlled integration.** This is a research-priority decision, not authorization to modify the parallel worktree or begin another experiment. Any future integration should have a separately approved, locked comparison that distinguishes candidate selection from budget allocation and evaluates their interaction without attributing a joint result to one component. Reuse retained evidence where appropriate; new training or evaluation requires separate authorization.

No retraining, experiment rerun, TEST access, modification of the Improvement 2B worktree, historical artifact changes, commit or push is authorized or performed by this closure task. Only this decision document is created.

## Existing evidence references

- `results/cost_matched_analysis/approved_gate_c/gate_c_report.md` and `gate_c_results.csv` in the same directory: Current primary/secondary Gate C results and interpretation.
- `results/ct2_4/h4_pilot/h4_pilot_report.md`, `evaluation_results.csv` and `statistical_feasibility.csv` in the same directory: H4 outcome, alpha selection, matched costs, candidate-specific MDE and approximate E6 screening.
- `results/allocation_analysis/failure_case_summary.md` and `realized_quality_loss.md` in the same directory: P4 distinctions between allocation error and realized quality.
- `results/level_bounds/level_rules.md` and `paired_comparisons.csv` in the same directory: P5 oracle versus score-based references and their limitations.
- `improvement/improvement_2/docs/ct2_4_candidate_design.md`: H1–H4 comparison, joint-method rationale and conditional evaluation limitations.
