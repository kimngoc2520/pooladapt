# Retention and Git readiness / Lưu giữ và Git

No files were staged, committed, pushed or merged. Ignore policies were not modified. The source package is a retention candidate, not a commit instruction. Numerical evidence under results remains subject to the existing ignore policy; local existence does not establish durable version control.

## Exact source retention candidates

The following scoped list preserves source, frozen protocols/configurations, historical tests, closure reports, the pre-update README archive and small durable evidence copies. A later owner review must distinguish pre-existing untracked work from this documentation addition; do not stage other improvements.

```text
improvement/improvement_2C/README.md
improvement/improvement_2C/README_pilot.md
improvement/improvement_2C/configs/2c_config.yaml
improvement/improvement_2C/configs/2c_pilot_config.yaml
improvement/improvement_2C/configs/2c_weighted_config.yaml
improvement/improvement_2C/docs/2c_research_protocol.md
improvement/improvement_2C/docs/2c_training_protocol.md
improvement/improvement_2C/docs/2c_weighted_protocol.md
improvement/improvement_2C/docs/final/artifact_inventory.csv
improvement/improvement_2C/docs/final/artifact_inventory.md
improvement/improvement_2C/docs/final/claims_evidence_matrix.md
improvement/improvement_2C/docs/final/experiment_matrix.md
improvement/improvement_2C/docs/final/feature_dictionary.md
improvement/improvement_2C/docs/final/final_git_retention_audit.md
improvement/improvement_2C/docs/final/final_research_decision.md
improvement/improvement_2C/docs/final/git_retention.md
improvement/improvement_2C/docs/final/git_retention_staging_paths.txt
improvement/improvement_2C/docs/final/historical_readme_pre_2c5.md
improvement/improvement_2C/docs/final/improvement_2c_final_report_en.md
improvement/improvement_2C/docs/final/improvement_2c_final_report_vi.md
improvement/improvement_2C/docs/final/registered_comparisons.csv
improvement/improvement_2C/docs/final/report_refactor_summary.json
improvement/improvement_2C/docs/final/reproduction_guide.md
improvement/improvement_2C/docs/final/research_closure.json
improvement/improvement_2C/docs/final/seminar_report_handoff.md
improvement/improvement_2C/docs/final/verified_results.csv
improvement/improvement_2C/scripts/analyze_feasibility.py
improvement/improvement_2C/scripts/build_utility_labels.py
improvement/improvement_2C/scripts/closure_finalize.py
improvement/improvement_2C/scripts/closure_handoff.py
improvement/improvement_2C/scripts/closure_package.py
improvement/improvement_2C/scripts/closure_precheck.py
improvement/improvement_2C/scripts/closure_reports.py
improvement/improvement_2C/scripts/closure_support.py
improvement/improvement_2C/scripts/common.py
improvement/improvement_2C/scripts/condense_final_reports.py
improvement/improvement_2C/scripts/consolidate_research.py
improvement/improvement_2C/scripts/evaluate_pilot.py
improvement/improvement_2C/scripts/pilot_core.py
improvement/improvement_2C/scripts/run_bounded_pilot.py
improvement/improvement_2C/scripts/train_pilot.py
improvement/improvement_2C/scripts/verify_artifacts.py
improvement/improvement_2C/scripts/weighted_pilot.py
improvement/improvement_2C/scripts/weighted_reporting.py
improvement/improvement_2C/tests/test_feasibility.py
improvement/improvement_2C/tests/test_pilot.py
improvement/improvement_2C/tests/test_utility_labels.py
improvement/improvement_2C/tests/test_weighted_pilot.py
```

## Keep outside ordinary source staging

Do not stage `.pilot-deps`, shared numerical environments, retrieval/CE caches, large candidate/label/OOF CSVs, serialized fold models, raw data, credentials or unrelated improvement work. Keep an owner-controlled immutable artifact archive indexed by phase manifests and closure inventory. The 2C.5 results directory is ignored by current policy. No force-add or ignore-policy change was performed or is necessary for the Markdown source package.

Figures are linked to existing ignored result artifacts. A future public package should copy only owner-approved figures/small evidence into a durable destination or archive; no such policy exception was applied here. An authorized future retention decision must address missing external raw dependencies and cache provenance. Báo cáo nguồn có thể lưu trong Git sau khi chủ sở hữu xét duyệt; dữ liệu và mô hình lớn cần kho hiện vật riêng, không coi các tệp bị bỏ qua là đã được lưu bền vững.
