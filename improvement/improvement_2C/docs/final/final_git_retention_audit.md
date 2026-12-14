# Improvement 2C — final Git retention audit

> **Current staging note:** Owner-requested documentation cleanup removed both comprehensive reports and their redundant README. The current allowlist contains **48 files**, including the two eight-section reports and the unchanged retired condensation script. Earlier counts and link statistics below describe the original audit snapshot; experimental exclusions are unchanged. See the [revision record](report_refactor_summary.json).

Workspace: `D:\NAM 4\pooladapt-2c`. Verified branch: `mth/improvement_2C`. Research status remains **CLOSED_WITH_INCONCLUSIVE_FINDINGS**; advancement **NOT_ACCEPTED**, final deployment selector **UNAVAILABLE**. This audit prepares a reviewable source package; it does not authorize staging, commit, push, merge or further experiments.

## Audit outcome

**Ready for owner review and scoped staging.** Before this audit, all 44 files under `improvement/improvement_2C/` were untracked and eligible, with no tracked 2C modifications. They occupy 869,348 bytes (about 0.83 MiB): 21 Python files (17 scripts and 4 tests), 3 YAML configurations, 16 Markdown documents, 3 lightweight evidence CSVs and 1 closure JSON. No source file exceeds 131 kB. The index was empty when checked. Nothing has been staged.

This audit adds only this Markdown file and the exact staging allowlist, bringing the recommendation to **46 files**. Existing 2C.5 reports, source, configurations, frozen protocols, experimental artifacts and manifests are unchanged. All 23 source/document entries covered by the saved 2C.5 manifest still match their recorded SHA-256 fingerprints; the final allowlist exactly matches all 46 current source-package files. The old 2C.5 manifests describe the earlier closure snapshot; they were not regenerated to incorporate this later audit.

Reviewed the previous [retention recommendations](git_retention.md), current root ignore policy, scoped Git status including ignored files, source contents, source file sizes and report/evidence structure. Current exclusions were checked using `git check-ignore -v --no-index`. No files were deleted; no experiment or historical test was run. Validation and TEST outcomes were not opened. Improvement 3 was not accessed, modified or interrupted.

## What the proposed commit retains

- Both README files, including current final navigation and the historical pilot instructions.
- All three configurations and all three research/training/weighted protocols.
- All 17 implementation, reporting and audit scripts, plus all four focused test source files. The small `closure_precheck.py` is a source audit utility, not a generated result or scratch data file.
- Complete equivalent English/Vietnamese eight-section research reports; bilingual Seminar handoff with equations, table/figure inventories, 43 evidence claims and 15 defense questions.
- Full feature dictionary, experiment matrix, final research decision, closure JSON, reproduction guide, artifact inventory and archived pre-navigation README.
- Small durable evidence: `verified_results.csv` (2,315 bytes; 10 policy result rows), `registered_comparisons.csv` (957 bytes; 5 registered comparison rows), and `artifact_inventory.csv` (68,511 bytes; metadata/fingerprints, not raw query data).
- This audit and the [exact staging allowlist](git_retention_staging_paths.txt).

No broad CSV exception is needed: these three curated CSVs are already eligible. Excluding them merely because of their extension would remove the machine-precision evidence preserved for Git retention.

## What remains excluded

Existing root `results/*` excludes all **156 local 2C result files (22,712,625 bytes)** across 2C.0, 2C.1, 2C.2, 2C.3, 2C.4, 2C.4B and 2C.5. Their listing and file-size inspection used filesystem metadata; no isolated validation outcome content was read. The local `.pilot-deps/.gitignore` currently excludes all **29 dependency files**, including itself. Neither ignored location has tracked files.

Keep excluded: isolated dependencies and virtual environments, datasets and qrels, candidate/label/OOF CSV or Parquet data, model/checkpoint/cache files, generated figures, Matplotlib caches, logs and temporary outputs. No such files exist among the 44 source candidates. Root policy also covers environments, raw data, common model formats, logs, bytecode, temporary files and local environment secrets.

A bounded scan of all 44 source candidates found no private-key headers or common AWS/GitHub/OpenAI credential-token patterns. It did not print possible credential values or inspect ignored dependencies/data for secrets. This is a scoped content check, not a certification that every possible secret syntax is detectable. Configured local absolute paths and model identifiers are provenance metadata, not authentication credentials.

## Standalone usefulness of retained reports

**Pass for reading and reviewing research findings; not a self-contained computational reproduction bundle.** Both final reports have all eight sections and include the population, utility-label distribution, feature/model contracts, ranking metrics, swap diagnostics, inference method, registered comparisons, failure analysis, resource caveats and closure inline. The handoff independently includes key findings and the full claims matrix. The two result CSVs preserve exact numerical summaries, and `research_closure.json` preserves the decision in machine-readable form.

Across the two reports and handoff, 56 local link occurrences point inside the retained 2C package. Another 18 local occurrences reference 8 existing tracked project files (2A/2B decisions, retrieval/data/evaluation source and candidate-logging source); Git confirms all 8 are already tracked. There are 102 links/image references into ignored result artifacts, plus literature links and section anchors. Those raw evidence links and generated figures will be unavailable in a source-only checkout. Their absence does not remove the inline tables, numerical conclusions or method definitions. The [artifact inventory](artifact_inventory.csv) identifies their paths and fingerprints for archive lookup. Do not describe those ignored references as bundled or independently accessible after cloning.

The retained reproduction guide discloses the README freeze-guard exception: the exact original README is archived; old manifests remain unchanged, and historical experimental runners cannot be blindly replayed against the updated navigation README. Existing absolute-path/environment assumptions and OBSERVED_ONLY cache provenance remain limitations.

Git currently has `core.autocrlf=true`. Among the 44 pre-audit files, 33 use CRLF and 11 have mixed line endings. Git text normalization/recheckout can therefore change raw-byte fingerprints even when text and numbers are unchanged. Preserve an exact-byte source snapshot with the separate experimental archive if historical freeze guards must be replayed. No `.gitattributes` or line-ending normalization was applied in this audit; do not treat a fresh checkout alone as an exact-byte historical snapshot.

## Separate durable backup required

Back up these assets to an owner-controlled immutable research artifact store, indexed by existing manifests and hashes. No backup upload/copy was performed or implied by this audit.

1. `results/improvement_2C/2c_0/`: artifact verification, original manifest and protocol freeze.
2. `2c_1/`: TRAIN labels, supervision audit, label schema/manifests and integrity metadata. Preserve the already isolated validation directory separately under its existing access boundary; any owner backup should copy it opaquely without opening or evaluating its outcomes. This audit does not authorize evaluating it.
3. `2c_2/`: oracle/headroom outputs, supervision and feature diagnostics, feasibility decision, runtime and integrity records.
4. `2c_3/`: exact fold assignments, OOF predictions, selections, timing, environment/freeze/leakage/test metadata, and unweighted serialized models/preprocessing states.
5. `2c_4/`: per-query evaluations, registered comparisons, exact random/matched-cost baselines, diagnostics, decisions, runtime and original reports/figure.
6. `2c_4b/`: weighted OOF predictions, fold assignments/training metadata, weighted model/preprocessing files, per-query results, selection transitions, comparisons, diagnostics, tests, decisions and figure. Across 2C.3 and 2C.4B, preserve all 55 serialized files representing 30 fold fits.
7. `2c_5/`: evidence bundle, initial preservation snapshot, complete inventories, numerical summaries, contribution/decision records and final manifest. This documentary input is required by the closure builders even though the curated source reports remain readable without it.
8. The 17 external shared-root dependencies described in `artifact_inventory.csv`: candidate/pool features and metadata; existing CE score cache, metadata, validation/checkpoint/manifests; canonical baseline table; query split metadata/IDs; existing TRAIN qrels and saved reranking results. Preserve isolated held-out dependencies opaquely under their access restrictions. Do not fetch or read TEST, regenerate caches, or assume the shared root is part of the 2C Git commit.

Do not archive disposable environments, installed dependency binaries or Matplotlib caches as the scientific evidence of record; retain package/version metadata instead. Generated figures stay outside Git but may be preserved with their original evidence archive. The owner still needs to select the backup destination and verify completion; local ignored files alone are not durable retention.

## Proposed narrowly scoped ignore update — not applied

No ignore update is required to stage the present 46-file allowlist safely. Recommended policy hardening for owner review is this single root `.gitignore` addition:

```gitignore
# Improvement 2C isolated local dependencies
/.pilot-deps/
```

The current exclusion depends on an ignored, untracked nested `.pilot-deps/.gitignore`; a root rule makes that exclusion part of repository policy. No global `*.csv`, `*.json`, `*.txt` or broad 2C-directory rule is recommended. Existing `results/*` already excludes models, figures and bulk data in their current locations. Do not add result-directory exceptions or force-add experimental artifacts. Do not add a parallel Improvement 3 rule or change its retention policy.

If the owner approves and manually applies the single root rule, review its diff and stage `.gitignore` separately; it is deliberately absent from the current source allowlist because no edit was made.

## Exact recommended staging commands — NOT executed

Run only after owner approval, from PowerShell:

```powershell
Set-Location -LiteralPath 'D:\NAM 4\pooladapt-2c'
git branch --show-current
# Must be mth/improvement_2C; stop if not.
git diff --cached --name-only
# Expected empty before this package is staged.
git status --short --untracked-files=all -- improvement/improvement_2C
git add --pathspec-from-file=improvement/improvement_2C/docs/final/git_retention_staging_paths.txt
git diff --cached --stat
git diff --cached --name-status
git diff --cached --check
```

The allowlist contains exactly 48 repository-relative file paths, including itself and this audit. Review it before use; there are no wildcard directory additions, no `git add .` and no `-f`. Expected staged changes are 48 additions under `improvement/improvement_2C/`, with zero `results/`, environment, dependency, data/model, image or unrelated improvement paths. If the index was not empty initially or the staged list differs, stop and review ownership; do not reset or unstage somebody else's work automatically.

Only if the proposed ignore rule is separately approved and applied:

```powershell
git diff -- .gitignore
git add -- .gitignore
```

Suggested commit message:

```text
research(2c): retain bounded utility-learning research and inconclusive closure

Retain protocols, implementations, tests and complete bilingual reports.
Preserve curated numerical evidence, Seminar handoff and closure decisions.
Keep raw experimental artifacts and dependencies out of Git; document backup needs.
```

No commit or push command has been executed. Owner approval of this recommendation is not evidence that the separate artifact backup has been completed. The audit ends here; research remains closed.
