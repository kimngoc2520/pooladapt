# Reproduction guide / Hướng dẫn tái lập

**Report edition update:** The current eight-section reports are the retained reading editions. `condense_final_reports.py` is retired: its prerequisites were removed during owner-requested documentation cleanup, so it must not be run. The script is retained unchanged under the prohibition on source-code changes. Older `closure_reports.py`, `closure_handoff.py` and `closure_finalize.py` commands below describe the historical closure only; do not run them over the current reports. Maintain the reading documents directly and preserve the saved numerical evidence and decisions.

This guide distinguishes historical experimental reproduction from documentation reconstruction. **No experimental command below was executed in 2C.5.** Existing experimental tests are recorded as 8 early, 9 standard and 7 weighted tests; closure checks inspect saved artifacts and documentation only.

## Roots and existing environment

WORKTREE: `D:\NAM 4\pooladapt-2c`; branch `mth/improvement_2C`. SHARED_ROOT: `D:\NAM 4\pooladapt` is read-only for this scope. The existing interpreter is `D:\NAM 4\pooladapt\.task-report-env\Scripts\python.exe`; historical numerical packages are in the shared `.venv\Lib\site-packages`, and LightGBM 4.6.0 was already installed in the isolated `.pilot-deps` during the approved earlier pilot. No installation or environment repair was performed in closure.

Recorded versions: Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, LightGBM 4.6.0, matplotlib 3.11.2. Exact frozen configurations and fold models are authoritative; versions are not a promise of bit-identical results on other hardware. Use CPU, two training threads and recorded seed 20261205. No GPU, search, new weights or thresholds.

## Required retained inputs and outputs

Use [artifact inventory](artifact_inventory.csv), [experiment matrix](experiment_matrix.md), [feature dictionary](feature_dictionary.md), [full English report](improvement_2c_final_report_en.md) and original phase manifests. Required inputs include saved TRAIN IDs, feature/label schemas, candidate rank/score features, cached CE scores, known TRAIN qrels, and the frozen protocols. Required comparison outputs include five-fold assignments, unweighted and weighted OOF predictions, per-query metrics, exact random expectation, full-pool reference, statistical tables, saved models and fold preprocessing states. Ignored raw artifacts and external shared-root dependencies must be archived separately by the owner; source documentation alone cannot regenerate absent data.

## Historical entry points — do not run inside this completed closure

These are actual scripts, in chronological order; inspect each frozen protocol and path before any separately authorized historical reproduction:

```powershell
$python2c = 'D:\NAM 4\pooladapt\.task-report-env\Scripts\python.exe'
# Historical 2C.0–2C.2 only; these originally include isolated validation label construction:
& $python2c -B improvement/improvement_2C/scripts/verify_artifacts.py
& $python2c -B improvement/improvement_2C/scripts/build_utility_labels.py
& $python2c -B improvement/improvement_2C/scripts/analyze_feasibility.py
# Historical bounded pilots, TRAIN only:
& $python2c -B improvement/improvement_2C/scripts/run_bounded_pilot.py
& $python2c -B improvement/improvement_2C/scripts/weighted_pilot.py
```

The first two commands are **incompatible with this closure's prohibition on validation contents** and were not rerun. Do not call `src/data/scifact_phase2.py prepare_split`: it reads TEST. Do not regenerate retrieval, embeddings, CE scores, qrels, labels, predictions, bootstrap or permutation results in 2C.5. The pilot entry point imports training/evaluation modules and enforces artifact guards; it is not a documentation verifier.

## Immutable history and the README guard exception

The explicitly authorized navigation update to `improvement/improvement_2C/README.md` changes a file included in old frozen manifests. Its exact previous bytes are saved in [historical_readme_pre_2c5.md](historical_readme_pre_2c5.md). Old protocols/manifests remain unchanged. `pilot_core.check_freeze` and the weighted history verification can therefore reject the current navigation README. This is disclosed, not silently repaired.

Historical replay requires a **separately authorized isolated historical snapshot** with original README bytes restored from the archive, compatible absolute paths and dependencies, and an empty output destination satisfying existing no-repeat guards. Never delete/overwrite the original outputs, change old hashes, bypass guards or repair manifests merely to make a rerun pass. Path/layout portability and an end-to-end replay after closure were not tested.

## Documentation reconstruction

`consolidate_research.py` performed the initial snapshot and TRAIN artifact audit. It assumes the historical README: do not rerun it after the authorized navigation update. Saved `results/improvement_2C/2c_5/evidence_bundle.json` is the frozen documentary input for the following existing standard-library-only builders:

```powershell
& $python2c -B improvement/improvement_2C/scripts/closure_reports.py
& $python2c -B improvement/improvement_2C/scripts/closure_package.py
& $python2c -B improvement/improvement_2C/scripts/closure_handoff.py
& $python2c -B improvement/improvement_2C/scripts/closure_finalize.py
```

These builders write only new closure documents/results (finalizer audits the authorized README state). They do not fit models, regenerate OOF/labels or conduct statistical tests. Run the finalizer last to refresh closure output fingerprints after any authorized documentation correction. It is a documentation integrity check, not an experimental reproducibility certification.

## Limits / Giới hạn

Cache provenance is OBSERVED_ONLY: recorded hashes, revision metadata and baseline parity do not independently establish complete model lineage. Historical embedding revision, CE activation and baseline version provenance are incomplete. Validation file fingerprints here are prior recorded metadata, not a fresh content audit. No held-out model evaluation or cross-domain evidence was executed. These limitations must accompany any research reuse.

Tái lập thí nghiệm cần một bản lịch sử cô lập được cho phép riêng, môi trường và dữ liệu gốc, README nguyên bản và đầu ra trống theo cơ chế bảo vệ. Không sửa manifest cũ, không ghi đè kết quả, không mở TEST hoặc chạy lại suy luận. Các lệnh dựng tài liệu chỉ sử dụng gói bằng chứng đã lưu; 2C.5 không tạo kết quả khoa học mới.
