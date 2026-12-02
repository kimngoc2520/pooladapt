# P2 shared API handoff

Run from the repository root:

```powershell
python -m improvement.improvement_2.scripts.run_ct2_4_preparation
```

Import `improvement.improvement_2.scripts.shared_helpers` from P3/P4/P5 code. The stable functions are:

- `validate_feature_columns(columns)` enforces the exact ordered A1 12-feature predictor list.
- `validate_rows(rows, table=...)` validates development-only query, OOF, or operating-point records, keys, domains, provenance, and synthetic markers.
- `validate_join_cardinality(left, right, selected, right_key)` requires explicit selection and prevents selected joins from multiplying query rows.
- `validate_synthetic_output(rows, output_path)` rejects missing/mixed synthetic markers and synthetic writes outside `tests/`.
- `paired_bootstrap(query_ids_a, values_a, query_ids_b, values_b, statistic, *, n_resamples, seed, ci_method=None, ...)` aligns by ID and preserves paired resampling. CI is not calculated unless a method is explicitly supplied. Current available software CI is percentile; this does not approve it for research.
- `adjust_p_values(test_ids, p_values, *, method)` requires explicit `holm` or `bh` selection and preserves the test mapping.
- `assess_cost_target(policy_id, query_ids, predicted_k, *, target_mean_k, tolerance=None)` validates K and reports realized cost. A null tolerance yields `NOT_ASSESSED`.

Select one `oof_config` and `oof_target`, and one `policy_id` and `operating_point`, before joining. Do not aggregate repeated fold rows as independent queries. Keep `M_star`, labels, outcomes, IDs and predictions outside `feature_columns`. Research CI, alpha, power, multiplicity family/method, cost tolerance, and Gate C method remain unconfigured or pending; obtain separate approval before research inference. P2 does not build the canonical research table or implement/run Gate C.
