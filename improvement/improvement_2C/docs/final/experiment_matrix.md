# Experiment matrix / Ma trận thực nghiệm

| Model | Learner | Raw features | Transformed | Fold fits | Weights zero / + / − | Σ fit+preprocess s | Model files | Bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | GBDT | 1 | 1 | 5 × grouped | 1 | 2.257 | 10 | 495576 |
| M1 | Ridge | 23 | 46 | 5 × grouped | 1 | 3.384 | 5 | 24902 |
| M2 | GBDT | 8 | 16 | 5 × grouped | 1 | 2.171 | 10 | 549440 |
| M3 | GBDT | 23 | 46 | 5 × grouped | 1 | 4.516 | 10 | 565940 |
| W-M2 | GBDT | 8 | 16 | 5 × grouped | 1 / 5 / 5 | 6.867 | 10 | 544395 |
| W-M3 | GBDT | 23 | 46 | 5 × grouped | 1 / 5 / 5 | 4.208 | 10 | 574683 |

| LightGBM explicit parameter | Frozen value |
| --- | --- |
| objective | "regression" |
| n_estimators | 80 |
| num_leaves | 15 |
| max_depth | 4 |
| learning_rate | 0.05 |
| min_child_samples | 80 |
| reg_lambda | 1.0 |
| max_bin | 63 |
| subsample | 1.0 |
| colsample_bytree | 1.0 |
| n_jobs | 2 |
| random_state | 20261205 |
| deterministic | true |
| force_col_wise | true |
| verbosity | -1 |
| device_type | "cpu" |

| Ridge parameter | Actual value |
| --- | --- |
| alpha | 1.0 |
| fit_intercept | True |
| copy_X | True |
| max_iter | None |
| tol | 1e-4 (inactive stopping tolerance for SVD) |
| solver | svd |
| positive | False |
| random_state | None; deterministic SVD |

Folds0/1:130 held-out queries,517 training; folds2/3/4:129 held-out,518 training.80 candidates/query. Standard20 fits plus weighted10 fits; no final full-TRAIN fit.

| Family | Comparison | Mean Δ nDCG | 95% CI | Raw p | Holm p | Improved / harmed / same |
| --- | --- | --- | --- | --- | --- | --- |
| 2C.4 | M3 − FixedPrefix20 | 0.002416200 | [-0.002759755, 0.007950510] | 0.383562 | 0.767123 | 13/12/622 |
| 2C.4 | M3 − M2 | 0.001698582 | [-0.003310346, 0.007050237] | 0.545345 | 0.767123 | 10/12/625 |
| 2C.4B | W-M3 − FixedPrefix20 | 0.003096679 | [-0.002454218, 0.009065634] | 0.304370 | 0.608739 | 15/12/620 |
| 2C.4B | W-M3 − M3 | 0.000680480 | [-0.002861067, 0.004505002] | 0.731727 | 0.731727 | 5/3/639 |
| 2C.4B | W-M3 − W-M2 | 0.002931893 | [-0.000991793, 0.007528485] | 0.189881 | 0.569643 | 10/9/628 |

Explicit schemas/configuration: [standard config](../../configs/2c_pilot_config.yaml), [weighted config](../../configs/2c_weighted_config.yaml). Explicit settings are retained here; complete serialized parameters remain in the original fold models indexed by the [model inventory](../../../../results/improvement_2C/2c_5/model_file_inventory.csv). Serialized files are inventoried in results/improvement_2C/2c_5/model_file_inventory.csv; no fitted deployment model exists.
