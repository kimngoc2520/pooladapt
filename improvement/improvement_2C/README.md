# PoolAdapt Improvement 2C — final research navigation

**Closed with inconclusive findings. No learned selector is accepted.** Technical implementation, labeling, feasibility and bounded standard/weighted pilots are complete. All learned-selector results are TRAIN OOF evidence; independent VALIDATION, TEST and cross-domain evaluation were not executed. Improvement 2C.5 consolidates evidence only.

## Read the research package

- [Complete English report — 20 chapters](docs/final/improvement_2c_final_report_en.md)
- [Báo cáo tiếng Việt đầy đủ — 20 chương](docs/final/improvement_2c_final_report_vi.md)
- [Seminar handoff: bilingual prose, equations, tables, figures, claims and 15 defense questions](docs/final/seminar_report_handoff.md)
- [Final decision and intended strategy handoff](docs/final/final_research_decision.md)
- [Machine-readable closure](docs/final/research_closure.json)
- [Feature dictionary](docs/final/feature_dictionary.md) and [experiment matrix](docs/final/experiment_matrix.md)
- [Claims-to-evidence matrix](docs/final/claims_evidence_matrix.md)
- [Artifact inventory](docs/final/artifact_inventory.md)
- [Reproduction guide and historical guard limitations](docs/final/reproduction_guide.md)
- [Source retention candidates — nothing staged](docs/final/git_retention.md)
- Small durable evidence: [all ranking results](docs/final/verified_results.csv), [registered comparisons](docs/final/registered_comparisons.csv)

Detailed closure outputs, integrity checks and reproducibility manifest are in `results/improvement_2C/2c_5/`, subject to the existing results ignore policy. Historical phase directories remain unchanged.

## Research interpretation

M3 versus Prefix gains 0.002416 nDCG@10; W-M3 versus Prefix gains 0.003097. Both are below the practical point threshold 0.005 and statistically inconclusive. Registered pool-aware comparisons do not establish an advantage. Weighting mostly adds neutral swaps. Oracle headroom justified a bounded pilot; it did not demonstrate learnability. No configuration advances by post-result model selection.

Intended separate-plan S0/S1/S3 can proceed without an accepted learned selector. S2/S4 remain unavailable; AG5.2 integration is not authorized. No parallel Improvement 3 worktree was accessed or verified.

## Historical README and immutable freeze guards

The exact previous README is preserved in [historical_readme_pre_2c5.md](docs/final/historical_readme_pre_2c5.md). This explicitly requested navigation update changes a path hashed by historical manifests. Those manifests were not edited. Historical freeze guards can reject the current README; do not blindly execute archived reproduction commands or bypass guards. The reproduction guide explains the requirements of a separately authorized isolated historical replay.

No new training, inference, labels, predictions, bootstrap or statistical tests were performed in 2C.5. No install, staging, commit, push, merge or ignore-policy change was performed. Stop at this documentation closure.
