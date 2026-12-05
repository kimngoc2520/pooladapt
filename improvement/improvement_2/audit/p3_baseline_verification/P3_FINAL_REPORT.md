# PoolAdapt P3 — Final Reconciliation

## Decision

**P3_PARTIALLY_VERIFIED.** The original P3 specification supplied on 2026-12-04 is the acceptance authority. Seventeen criteria are verified, three are partially verified, and one is not verifiable. The OP join is owner-authorized; group approval remains pending. Current A1 is a baseline candidate; historical A1 remains **SUPERSEDED/UNRESOLVED**.

## Original acceptance criteria reconciliation

| # | Original wording | Status | Evidence / missing item |
|---|---|---|---|
| 1 | Canonical table có đúng một row/query. | VERIFIED | `results/baseline_verification/query_level_table.csv`: 809 unique rows. |
| 2 | Schema tuân thủ `configs/query_level_schema.yaml`. | VERIFIED | `shared_helpers.validate_rows` passed against the 12-feature P2 schema. |
| 3 | Statistical config sử dụng `configs/statistical_analysis_config.yaml`. | NOT_VERIFIABLE | That exact file is absent; only `configs/statistical_config.yaml` exists. |
| 4 | Development-only được xác minh. | VERIFIED | 647 TRAIN + 162 VALIDATION; no non-Development table split. |
| 5 | TRAIN/VALIDATION/Easy/Hard counts được báo cáo và đối chiếu. | VERIFIED | 647 / 162 / 757 / 52; all match the plan. |
| 6 | Label definition được xác minh hoặc đánh dấu chưa xác minh. | PARTIALLY_VERIFIED | Verified empirical rule: Hard <=> M_star > 10 (809/809). Labels are outcome-defined (Oracle-derived); an approval record for this definition is still absent. |
| 7 | Oracle M_star được xác minh theo tolerance 1e-12. | VERIFIED | `evidence/oracle_check.csv`: 809 exact stored-label matches; 1e-12 sensitivity changes 0 labels. |
| 8 | Oracle Average K thực tế được báo cáo và so với 11.2361. | VERIFIED | 11.2360939431; absolute difference 0.0000060569 over 809 queries. |
| 9 | Không chỉnh dữ liệu để ép khớp giá trị tham chiếu. | VERIFIED | Immutable run hashes passed 16/16; table was derived from saved Development artifacts only. |
| 10 | Input hashes được so sánh với P1. | PARTIALLY_VERIFIED | Three run inputs match P1; TRAIN/VALIDATION IDs have no P1 expected hash; runner/fold P1 comparisons mismatch. |
| 11 | Hash mismatch được đánh dấu Unverified. | VERIFIED | `evidence/p3_manifest.json:p1_named_artifact_hash_audit` records runner and fold MISMATCH, not verified. |
| 12 | OOF fold-level và pooled OOF được phân biệt. | VERIFIED | 24,270 fold rows and 12,135 pooled rows; rebuilt pooling exactly matches 12,135 rows. |
| 13 | Ý nghĩa 5 targets được xác minh từ source. | VERIFIED | `run.py:TARGETS, stage_ct21`: 11/12/14/17/20 are policy cost targets, not supervised targets. |
| 14 | A1 Full 12-feature configuration được xác minh. | VERIFIED | Manifest and `run.py:CONFIGS`: `full` has the ordered 12 P2 features. |
| 15 | Checkpoint 13 features không được trộn vào A1. | VERIFIED | Canonical fields use current `full` only; historical 13-feature evidence is excluded. |
| 16 | p_hard_oof chỉ lấy từ A1 Full 12-feature và Hard target đã xác minh. | VERIFIED | Derived with `protocol.py:hard_probability` from Full pooled probabilities; exact match to saved hard_score for all 809 queries. |
| 17 | n_oof_predictions, aggregation_method, oof_config, oof_target có provenance phù hợp. | VERIFIED | Table records 10, mean over held-out repeats, `full`, and target-independent hard probability. |
| 18 | K_pred OP1/OP2 có nguồn rõ ràng hoặc được đánh dấu chưa xác minh. | VERIFIED_CURRENT_A1 | Order-preserving one-to-one query-ID join from manifested Full `policy_K`: target 11 → OP1 and target 20 → OP2. Owner-authorized; group approval pending. |
| 19 | Synthetic guard PASS. | VERIFIED | `shared_helpers.validate_synthetic_output` was invoked by Phase A on real-only canonical rows. |
| 20 | Lệnh python -m scripts.run_phase_a thực sự hoạt động. | VERIFIED | Run from `improvement/improvement_2/`; exit code 0. |
| 21 | Manifest đầy đủ. | PARTIALLY_VERIFIED | `evidence/p3_manifest.json` has all supported chain fields; required statistical-config file is absent. |

## Current A1 verification

Execution `a1_development_20261204T075823Z` records HEAD `7cd3aea`, `dirty=false`, and runner SHA-256 `2100d5d6…94e79d86`. `scripts/verify_oof.py` passed: 16/16 output hashes and 5/5 run-input hashes matched; pooled OOF rebuilt by `run.py:run_cv` as the mean of 10 held-out repeat probabilities matched all 12,135 rows exactly (0 mismatches, max absolute difference 0). Coverage passed: 24,270 fold rows, 809 IDs/configuration, no duplicates/missing repeat assignments, and 0 reconstructed held-out membership failures. All 36,405 probabilities were finite and bounded; hard scores exactly followed `protocol.py:hard_probability` (sum p_20…p_100; no tie-break). The maximum probability-sum floating-point error was 4.44e-16.

The canonical table is `results/baseline_verification/query_level_table.csv`, SHA-256 `645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f`. It has 809 one-per-query Development records. `K_pred_op1` is the Full target-11 `policy_K` (mean 10.9888751545117) and `K_pred_op2` is the Full target-20 `policy_K` (mean 19.9876390605686), each joined one-to-one by query ID. Its `p_hard_oof` was computed by calling the runner's `hard_probability` on each aggregated Full 12-feature probability vector; `hard_score` is computed before the policy-target loop, so the five `target_average_K` values are target-independent duplicates of that probability.

## Provenance, boundaries, and limitations

P1 exact hashes match current pool features, query features, Oracle labels, current pooled OOF, and the protocol. P1 has no expected hashes for the two split-ID files. Its recorded runner hash (`af2339…0e350e`) and fold hash (`691e8f…64ca330`) do not match the current runner/fold artifacts and are explicitly MISMATCH/Unverified in `evidence/p3_manifest.json`; the current run manifest independently matches its own runner, inputs, and outputs.

Commit `1382550` is runner-patch evidence. Commit `7cd3aea` removed `qrels/test.tsv` from `run.py`; current TEST isolation is supported by static inspection only, not runtime file-access instrumentation. No TEST content was read in this work. No experiment, training, inference, retrieval, reranking, A1 re-execution, commit, or push occurred.

Historical A1's 12,135 stored hard-score values equal current values, but the historical schema is recorded as 13 features. Available artifacts do not explain that equality; it remains an open provenance question. Historical A1 is not combined with current A1 and stays **SUPERSEDED/UNRESOLVED**. The outer CV remains repeated StratifiedKFold (5 × 10, seeds 0–9); thread settings are not declared.

## Deliverable mapping

| Original deliverable | Final location / status |
|---|---|
| `results/baseline_verification/query_level_table.csv` | Created canonical table. |
| `oof_provenance_audit.md` | Compact report “Current A1 verification” plus `evidence/p3_manifest.json`; no duplicate standalone report. |
| `data_frame_validation.md` | Compact report criteria 1, 4–6 and manifest counts; no duplicate standalone report. |
| `oracle_verification.md` | `evidence/oracle_check.csv` and report criteria 7–8. |
| `input_hash_audit.csv` | `evidence/p3_manifest.json:inputs,p1_named_artifact_hash_audit`; no duplicate standalone report. |
| `validation_report.md` | This report and the successful Phase-A command. |
| Provenance/reproducibility manifest | `evidence/p3_manifest.json` (not self-hashed). |

The compact report-plus-evidence package is intentionally retained; the absent exact statistical configuration and unavailable label-approval metadata prevent a fully verified P3 decision.
