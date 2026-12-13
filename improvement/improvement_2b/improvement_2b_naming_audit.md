# Improvement 2B — Naming Convention & Provenance Audit (Complete)

**Date:** 2026-12-10  
**Scope:** `improvement/improvement_2b/` (`141` active research/doc/script/checkpoint files + `3` governance/audit deliverables = `144` files; `2` stale `.pyc` files removed from `__pycache__/`)  
**Principle Priority:** Research integrity > Dependency integrity > Reproducibility > Naming consistency > Directory aesthetics.

---

## 1. Summary of Completed Normalization

- **Zero remaining process-stage or version identifiers:** Every `stage0`, `stage05`, `stage1`, `step1`, `step2`, `step12`, and `v1..v4` identifier has been removed from all filenames and directory names in `improvement/improvement_2b/`. Data identifiers (`chunk_000.csv`–`chunk_080.csv`) are preserved unchanged.
- **Total files/directories refactored across passes (`25` file renames + `1` directory rename + `2` stale bytecode removals):**
  - **Prior safe doc renames (`3` files, byte-identical):** `improvement_2b_cs_d_closure.md` → `cs_d_closure_report.md`, `improvement_2b_supervision_decision.md` → `supervision_decision.md`, `cs_d_input_provenance_addendum.md` → `cs_d_input_provenance.md`.
  - **CS1 Analysis renames (`11` files):** `cs1_step12_analysis.py` → `cs1_analysis.py`, `cs1_step12_manifest.json` → `cs1_analysis_manifest.json`, `cs1_step12_parity_checks.json` → `cs1_analysis_parity_checks.json`, `cs1_step12_report.md` → `cs1_analysis_report.md`, `cs1_step1_*` (`4` CSVs) → `cs1_*`, `cs1_step2_oracle_by_query.csv` → `cs1_oracle_by_query.csv`, `cs1_step2_oracle_headroom.csv` → `cs1_oracle_headroom.csv`, `cs1_step2_preliminary_mde.csv` → `cs1_preliminary_mde.csv`. All `7` CS1 result CSVs kept **100% byte-identical SHA-256**.
  - **CS1 Initial Selection Recall (`2` files, `stage0` → `initial`):** `cs1_stage0_selection_recall.py` → `cs1_initial_selection_recall.py`, `cs1_stage0_selection_recall.csv` → `cs1_initial_selection_recall.csv` (CSV bytes untouched).
  - **CS1 Intermediate Promotion Check (`3` files, `stage05` → `intermediate`):** `cs1_stage05_promotion_check.py` → `cs1_intermediate_promotion_check.py`, `cs1_stage05_promotion_summary.csv` → `cs1_intermediate_promotion_summary.csv`, `cs1_stage05_promotion_by_query.csv` → `cs1_intermediate_promotion_by_query.csv` (verified by content: pre-cache saved top-10 promotion audit; both CSVs untouched byte-for-byte).
  - **CS1 Cross-Encoder Cache (`4` files + `1` directory, `stage1` → `cross_encoder_cache`):** `cs1_stage1_build_ce_cache.py` → `cs1_build_cross_encoder_cache.py`, `cs1_stage1_ce_scores.csv` → `cs1_cross_encoder_cache_scores.csv`, `cs1_stage1_metadata.json` → `cs1_cross_encoder_cache_metadata.json`, `cs1_stage1_validation.json` → `cs1_cross_encoder_cache_validation.json`, and `cs1_stage1_checkpoints/` → `cs1_cross_encoder_cache_checkpoints/` (`82` checkpoint files untouched byte-for-byte).
  - **CS-D Protocol & Manifest (`2` files, `v4` removed):** `cs_d_protocol_v4_frozen.md` → `cs_d_protocol.md` (protocol logic & `CS-D v4` freeze history preserved verbatim; upstream CE cache ref updated to `cs1_cross_encoder_cache_scores.csv` with pre-refactor `9bfa8f70...` recorded in manifests) and `cs_d_protocol_v4_manifest.json` → `cs_d_protocol_manifest.json`.
  - **Stale runtime cache cleanup (`2` `.pyc` files removed):** Deleted obsolete `__pycache__/cs1_stage1_build_ce_cache.cpython-313.pyc` and `__pycache__/cs1_step12_analysis.cpython-313.pyc` plus empty `__pycache__/`.
- **Remaining non-canonical prefix files intentionally kept (`2` files: `NEEDS_MANUAL_REVIEW`):**
  - `PoolAdapt_CS_D.md` (no `stage`/`step`/`v*` identifier; original owner-supplied source protocol).
  - `results/cs_d/improvement_2b_cs_d_report.md` (no `stage`/`step`/`v*` identifier; cited in `PoolAdapt_CS_D.md` and keyed under `outputs` in `results/cs_d/manifest.json`).

---

## 2. Updated Rename Table (Stage / Step / Version Normalization)

| Original path | Final path | Workstream | Action | Provenance & Dependency Notes |
|---|---|---|---|---|
| `cs1_stage0_selection_recall.py` | `cs1_initial_selection_recall.py` | `cs1_initial` | `RENAME_WITH_REFERENCE_UPDATE` | Updated default output & doc refs in `cs1_analysis.py`, `cs4n_analysis.py`, CS2.4 docs. |
| `cs1_stage0_selection_recall.csv` | `cs1_initial_selection_recall.csv` | `cs1_initial` | `RENAME_WITH_REFERENCE_UPDATE` | CSV SHA-256 unchanged; updated CS2.4 refs. |
| `cs1_stage05_promotion_check.py` | `cs1_intermediate_promotion_check.py` | `cs1_intermediate` | `RENAME_WITH_REFERENCE_UPDATE` | Updated internal default CSV paths. |
| `cs1_stage05_promotion_summary.csv` | `cs1_intermediate_promotion_summary.csv` | `cs1_intermediate` | `RENAME_SAFE` | CSV SHA-256 unchanged. |
| `cs1_stage05_promotion_by_query.csv` | `cs1_intermediate_promotion_by_query.csv` | `cs1_intermediate` | `RENAME_SAFE` | CSV SHA-256 unchanged. |
| `cs1_stage1_build_ce_cache.py` | `cs1_build_cross_encoder_cache.py` | `cs1_cache` | `RENAME_WITH_REFERENCE_UPDATE` | Updated `unique_prefix` base to `cs1_cross_encoder_cache` & `_scores.csv`. |
| `cs1_stage1_ce_scores.csv` | `cs1_cross_encoder_cache_scores.csv` | `cs1_cache` | `RENAME_WITH_REFERENCE_UPDATE` | CSV SHA-256 unchanged (`17537af3...`); updated CS1/CS2/CS4-N/CS-D refs. |
| `cs1_stage1_metadata.json` | `cs1_cross_encoder_cache_metadata.json` | `cs1_cache` | `RENAME_WITH_REFERENCE_UPDATE` | Updated `execution.command`, `artifacts`, manifests; saved pre-refactor SHA-256 (`bfb0b3b4...`). |
| `cs1_stage1_validation.json` | `cs1_cross_encoder_cache_validation.json` | `cs1_cache` | `RENAME_WITH_REFERENCE_UPDATE` | JSON SHA-256 unchanged (`9416c550...`); updated CS1/CS2/CS4-N/metadata refs. |
| `cs1_stage1_checkpoints/` (`82` files) | `cs1_cross_encoder_cache_checkpoints/` | `cs1_cache` | `RENAME_WITH_REFERENCE_UPDATE` | All `chunk_000.csv`–`chunk_080.csv` & `manifest.json` unchanged byte-for-byte. |
| `cs1_step12_*`, `cs1_step1_*`, `cs1_step2_*` (`11` files) | `cs1_analysis*`, `cs1_*.csv` (`cs1_oracle_headroom.csv`, etc.) | `cs1_analysis` | `RENAME_WITH_REFERENCE_UPDATE` | All `7` CS1 CSVs unchanged byte-for-byte; updated CS1/CS2/CS4-N refs & `refactoring_history`. |
| `cs_d_protocol_v4_frozen.md`, `cs_d_protocol_v4_manifest.json` | `cs_d_protocol.md`, `cs_d_protocol_manifest.json` | `cs_d` | `RENAME_WITH_REFERENCE_UPDATE` | Protocol logic & version history intact; updated CS-D refs & `refactoring_history` (`9bfa8f70...` recorded). |
| `improvement_2b_cs_d_closure.md`, `improvement_2b_supervision_decision.md`, `cs_d_input_provenance_addendum.md` | `cs_d_closure_report.md`, `supervision_decision.md`, `cs_d_input_provenance.md` | `cs_d` / `2b` | `RENAME_SAFE` | Bytes unchanged. |
| `__pycache__/*.pyc` (`2` files) | Deleted | `non_evidence` | `CLEANED_STALE_CACHE` | Obsolete bytecode for renamed modules; empty `__pycache__/` removed. |
| `PoolAdapt_CS_D.md`, `results/cs_d/improvement_2b_cs_d_report.md` | Unchanged | `cs_d` | `NEEDS_MANUAL_REVIEW` | Contain no `stage`/`step`/`v*` tokens; kept for source/output provenance. |
| `cs2_2_*.md`, `cs2_4_*.md`, `cs4n_*`, `cs_d_*` (others) | Keep filenames as-is | `cs2` / `cs4n` / `cs_d` | `KEEP_AS_IS` | Clean names; all `7` CS4-N CSVs & `7` CS-D CSVs unchanged byte-for-byte; draft/review statuses intact. |
