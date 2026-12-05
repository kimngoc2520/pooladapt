# P5a exploratory cost-matched-null summary

Gate C selection: owner-locked `closed_form`, exploratory only; the config file still records `gate_c.implementation: null` and pending group approval. This is a read-only summary/copy, not a Gate C rerun or an implementation choice.

`cost_matched_results.csv` preserves the A1 endpoint schema and values with source provenance appended. `statistical_analysis.csv` preserves the separate A1 comparison schema and values with source provenance appended; the schemas were not merged. A1 labels are reported by the A1 closed-form implementation, exploratory, and not Gate-C-approved.

Implemented estimand: `run.py:stage_ct21` (lines 200-249) evaluates policy-minus-closed-form-null nDCG differences across feasible common targets. `protocol.py:closed_form_difference` (lines 64-78) computes the null as `quality @ empirical_selected_budget_frequencies`. Target matching uses lambda/bisection policies and a feasibility rule of absolute mean-K deviation at most 0.1. Inference uses 2,000 query bootstrap draws with the null recomputed in each resample; frontier/contrast p-values use 10,000 sign flips. The A1 endpoint decision compares a 95% CI to its own `delta_C=0.0025`; this report does not treat that value as `delta_imp`.

Not established as an approved procedure: group designation/approval, a registered null choice, registered seeds/repeats and inference, common-level aggregation, and an approved Gate-C decision rule. The endpoint file does not supply per-target expected-null mean nDCG and mean K for Full at targets 11 and 20, so no null Pareto points were created.
