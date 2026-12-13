# Improvement 2B — Directory & Artifact Structure

**Root Path:** `improvement/improvement_2b/`  
**Physical Directory Layout:** Preserved (`improvement/improvement_2b/`, `cs1_cross_encoder_cache_checkpoints/`, `results/cs_d/`) to retain `Path(__file__).resolve().parents[2]` root resolution across scripts while eliminating all `stage*`, `step*`, and `v1..v4` identifiers from filenames and directory names.

---

## 1. Final Directory Tree

```text
improvement/improvement_2b/
├── cs1_initial_selection_recall.py            # Renamed from cs1_stage0_selection_recall.py
├── cs1_initial_selection_recall.csv           # Renamed from cs1_stage0_selection_recall.csv (SHA-256 unchanged)
├── cs1_intermediate_promotion_check.py        # Renamed from cs1_stage05_promotion_check.py
├── cs1_intermediate_promotion_by_query.csv    # Renamed from cs1_stage05_promotion_by_query.csv (SHA-256 unchanged)
├── cs1_intermediate_promotion_summary.csv     # Renamed from cs1_stage05_promotion_summary.csv (SHA-256 unchanged)
├── cs1_build_cross_encoder_cache.py           # Renamed from cs1_stage1_build_ce_cache.py
├── cs1_cross_encoder_cache_scores.csv         # Renamed from cs1_stage1_ce_scores.csv (SHA-256 unchanged)
├── cs1_cross_encoder_cache_metadata.json      # Renamed from cs1_stage1_metadata.json
├── cs1_cross_encoder_cache_validation.json    # Renamed from cs1_stage1_validation.json (SHA-256 unchanged)
├── cs1_cross_encoder_cache_checkpoints/       # Renamed from cs1_stage1_checkpoints/ (82 files untouched)
├── cs1_analysis.py                            # Renamed from cs1_step12_analysis.py
├── cs1_analysis_manifest.json                 # Renamed from cs1_step12_manifest.json
├── cs1_analysis_parity_checks.json            # Renamed from cs1_step12_parity_checks.json
├── cs1_analysis_report.md                     # Renamed from cs1_step12_report.md
├── cs1_candidate_characteristics.csv          # Renamed from cs1_step1_candidate_characteristics.csv (SHA-256 unchanged)
├── cs1_promotion_by_query.csv                 # Renamed from cs1_step1_promotion_by_query.csv (SHA-256 unchanged)
├── cs1_promotion_summary.csv                  # Renamed from cs1_step1_promotion_summary.csv (SHA-256 unchanged)
├── cs1_teacher_recall.csv                     # Renamed from cs1_step1_teacher_recall.csv (SHA-256 unchanged)
├── cs1_oracle_by_query.csv                    # Renamed from cs1_step2_oracle_by_query.csv (SHA-256 unchanged)
├── cs1_oracle_headroom.csv                    # Renamed from cs1_step2_oracle_headroom.csv (SHA-256 unchanged)
├── cs1_preliminary_mde.csv                    # Renamed from cs1_step2_preliminary_mde.csv (SHA-256 unchanged)
├── cs2_2_assumption_register.md               # CS2.2 dataset-independent specification package (5 files)
├── cs2_2_canonical_judgment_schema.md
├── cs2_2_cross_dataset_protocol.md
├── cs2_2_objective_feasibility.md
├── cs2_2_supervision_framework.md
├── cs2_4_evaluation_protocol.md               # CS2.4 DRAFT decision package — NOT FROZEN / NOT APPROVED (5 files)
├── cs2_4_feature_contract_proposal.md
├── cs2_4_open_decisions.md
├── cs2_4_protocol_decision_matrix.md
├── cs2_4_supervision_decision_analysis.md
├── cs4n_analysis.py                           # CS4-N controlled baseline evaluation (10 files; PENDING GROUP REVIEW)
├── cs4n_baseline_matrix.csv
├── cs4n_by_query.csv
├── cs4n_cost_latency.csv
├── cs4n_failure_cases.csv
├── cs4n_manifest.json
├── cs4n_paired_comparisons.csv
├── cs4n_preliminary_mde.csv
├── cs4n_report.md
├── cs4n_zero_positive.csv
├── PoolAdapt_CS_D.md                          # [NEEDS_MANUAL_REVIEW: original owner-supplied source doc]
├── cs_d_protocol.md                           # Renamed from cs_d_protocol_v4_frozen.md
├── cs_d_protocol_manifest.json                # Renamed from cs_d_protocol_v4_manifest.json
├── cs_d_implementation_plan.md
├── cs_d_rng_addendum.md
├── cs_d_analysis.py
├── cs_d_input_provenance.md                   # Renamed from cs_d_input_provenance_addendum.md
├── cs_d_closure_report.md                     # Renamed from improvement_2b_cs_d_closure.md
├── supervision_decision.md                    # Renamed from improvement_2b_supervision_decision.md
├── results/
│   └── cs_d/                                  # Preserved intact (7 CSVs + summary JSON byte-identical)
│       ├── preflight_fallback.csv
│       ├── enrichment_stratified.csv
│       ├── enrichment_descriptive.csv
│       ├── rule_comparison.csv
│       ├── rule_comparison_w100_exploratory.csv
│       ├── per_query_deltas.csv
│       ├── l2_positive_diagnostic.csv
│       ├── cs_d_summary.json
│       ├── improvement_2b_cs_d_report.md      # [NEEDS_MANUAL_REVIEW: keyed in manifest.json & PoolAdapt_CS_D.md]
│       └── manifest.json
├── improvement_2b_naming_audit.md             # Complete naming & provenance audit report
├── improvement_2b_structure.md                # This structure guide
└── improvement_2b_file_map.csv                # Exhaustive 144-file inventory & SHA-256 map
```
