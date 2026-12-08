# P2/P3 finalization after group methodology approval

Date: 2026-12-08. Branch: `mth/imp2_methodology_approval`. HEAD: `f9ed25db1103e417970019ec0b449a968fadb22c`. Initial working tree: clean. The three requested output paths were absent before creation.

**Task: COMPLETE within the authorized preparation/verification scope. P2 statistical configuration: FINALIZED for future approved analyses; automatic consumer integration remains deferred. P3: P3_PARTIALLY_VERIFIED, 18 verified / 3 partially verified / 0 not verifiable. Gate C readiness: BLOCKED.** Historical research evidence remains exploratory.

## Authority and configuration migration

`improvement/improvement_2/docs/group_approval_record.md` is the authority for all nine approved decisions. Its raw-byte SHA-256 exactly matches `ab32c94079012f43e4618207039feb949c76c7019c330eeb92859b8a0bc155f6`. HEAD has advanced since that record's documented review commit; this is permitted by the task. The approval record remains unchanged.

Created `improvement/improvement_2/configs/statistical_analysis_config.yaml` as the authoritative configuration for future approved statistical analyses. It uses JSON-compatible YAML, matching existing consumers' `json.loads` convention. Existing key names are retained: `research.bootstrap_resamples` represents approved bootstrap_n; `research.seed` is explicitly labeled seed_root; `research.multiple_comparison_method` represents the approved Holm correction. Settings are defined once and referenced by dependent sections. Historical A1 values are separately labeled context, never defaults for future statistics.

| Scope | Configuration values |
|---|---|
| Approved statistical settings | alpha=0.05; power=0.80; bootstrap_resamples=10000; confidence_level=0.95; seed/root=20261205; multiple_comparison_method=holm |
| Approved cost/OP settings | K domain {10,20,30,50,100}; absolute tolerance 0.1; OP1 target 11, primary; OP2 target 20, secondary/exploratory |
| Approved Gate C settings | closed_form; delta_C=0.0025; recompute allocation proportions and Fixed-K means in every paired query resample; ABOVE if L>delta_C, BELOW if U<delta_C, otherwise INCONCLUSIVE; no legacy rerun |
| Approved labels/allocation | Oracle retention 0.99, fallback 100; Easy iff M_star=10; Hard iff M_star>10; B ranks p_hard_oof; C uses Ridge and the 12-feature schema; outer 5 / inner 3 folds; rank_matched_budget_multiset |
| Inherited details, not additional approvals | Percentile bootstrap; recorded seed derivation/streams; exact 24-test Holm family; 10,000 Spearman outcome permutations; Level C outer 10 repetitions, binary stratification, training-only standardization, MSE selection, seven Ridge alphas 0.001…1000, held-out averaging; rank tie-breaking and 200-seed Level A sensitivity |
| Preserved historical A1 context | Seed 20261117; 2,000 bootstraps; three-group strata and 5×10 outer CV; 3-fold inner Hard-AP selection; LR C grid/ties; missing-class masks; OOF probability averaging; no separately fitted probability calibrator; existing lambda-to-K mapping |
| Unresolved/null | delta_imp, primary CT2.4 hypothesis, candidate model, candidate-specific MDE, Gate E6 feasibility, Gate C primary endpoint; no newly approved global missing-value policy |

Consumer compatibility was checked in `scripts/run_ct2_4_preparation.py`, `run_p3_preparation.py`, `run_phase_a.py`, `run_phase_a_allocation.py`, and config references in `analyze_pareto.py`, `analyze_feature_error.py`, and `analyze_targeting.py`. These paths are relative to `improvement/improvement_2/`.

The additive configuration is compatible with the parsing format, K-domain/target contracts and explicit helper arguments. **It is not automatically consumed by historical wrappers.** `run_ct2_4_preparation.py` lines 46–56 explicitly reads the old filename and requires null research settings and an unconfigured Gate C. Redirecting that wrapper unchanged to this approved config would fail its historical guard. Other wrappers retain old paths; `run_phase_a.py` refers to the new path but contains hardcoded old absence/pending statements. Therefore no wrapper was redirected or run, and no operational migration is claimed. Future consumer integration needs an explicitly scoped update; this task preserves historical code and evidence. This is a known integration boundary, not a parsing blocker to creating the future configuration.

The historical `configs/statistical_config.yaml`, draft protocol, canonical table and historical manifests are preserved byte-for-byte. Old manifests continue to reference what they historically recorded. The new finalization manifest links this approval/configuration assessment without changing their provenance claims.

## Targeted P3 reassessment

Acceptance authority remains the original 21 criteria reproduced in `audit/p3_baseline_verification/P3_FINAL_REPORT.md`. All 17 previously verified criteria, including VERIFIED_CURRENT_A1 criterion 18, are retained without rerunning their audits. Only criteria 3, 6, 10 and 21 are reassessed.

| Criterion | Previous status | New evidence | Updated status | Remaining limitation |
|---|---|---|---|---|
| 3 — required statistical configuration used | NOT_VERIFIABLE | The exact required path now exists, parses as YAML and JSON, and passes approved-value checks; approval record D7 establishes authority for future analyses. | **PARTIALLY_VERIFIED** | Current configuration readiness is verified. No evidence shows historical executions consumed this new configuration, and historical wrappers were not migrated. File creation cannot prove past use. |
| 6 — oracle label definition | PARTIALLY_VERIFIED | Approval D5 explicitly ratifies the existing M_star=smallest grid K retaining 0.99 of Full-reference quality, fallback 100, Easy/Hard boundary; reuse P3's existing 809 label matches and 757/52 counts. | **VERIFIED** | Approval provenance is user-confirmed group decisions, without fabricated individual signatures. Labels remain oracle-defined conditional subgroups. No label experiment or full-reference equivalence audit was repeated. |
| 10 — input hashes / P1 provenance | PARTIALLY_VERIFIED | Approval document integrity and protected artifact byte stability verified; existing P3 source/input comparison evidence retained. | **PARTIALLY_VERIFIED** | P1 lacks expected TRAIN/VALIDATION ID hashes; recorded runner/fold mismatches remain. A new config does not repair missing historical linkage or the unexplained historical/current hard-score equality across schema versions. |
| 21 — manifest completeness | PARTIALLY_VERIFIED | New finalization manifest records current approval/config hashes, commands, validation outcomes, HEAD and worktree snapshots. Required config is now available for future use. | **PARTIALLY_VERIFIED** | Historical P3 manifest's absent-config statement was historically accurate and remains unchanged. The new manifest is a dated supplement, not proof of historical approved-config use or a repaired historical run chain. |

Counts: **18 VERIFIED, 3 PARTIALLY_VERIFIED (3,10,21), 0 NOT_VERIFIABLE, total 21.** Criterion 6 adds one verified criterion; criterion 3 moves from not-verifiable to partial. No 21/21 pass is asserted. Existing historical A1 remains SUPERSEDED/UNRESOLVED. Current common-output provenance of p_hard_oof and K_pred remains distinct from historical provenance uncertainty.

## Gate C endpoint and readiness

The approval record section 2.1 states that historical feasible-common-target aggregation is implementation context and is not a new approval of an expanded primary reporting design. D4 designates OP1 primary and OP2 secondary but does not explicitly select a Gate C endpoint. The historical protocol section 6.3 leaves common-level aggregation pending. Existing approved documents therefore **do not resolve the primary Gate C endpoint**.

**Recommendation — PENDING CONFIRMATION, not approved or implemented:** designate Full current A1 policy-minus-closed-form-null mean nDCG@10 gain at OP1 (target Mean K=11, absolute tolerance 0.1, all 809 Development queries) as the sole primary Gate C endpoint. Retain observed query-specific assignments and all Fixed-K outcomes together in 10,000 paired query resamples; recompute pi_K and Fixed-K means each time, without refitting the controller or retuning lambda in each bootstrap. Report a 95% percentile CI and apply the approved strict delta_C rule. Report OP2 target-20 gain/CI as secondary exploratory evidence with no independent confirmatory success claim. Retain the historical common-feasible-target aggregate as a separately labeled exploratory sensitivity summary, without replacing its old artifacts. If an OP is cost-infeasible, report it unavailable rather than selecting another primary target after seeing quality. Confirm this endpoint, unavailable-target handling, and any additional inferential family before a run; these reporting recommendations are not inferred approvals.

Gate C readiness is **BLOCKED**, rather than READY_FOR_AUTHORIZATION: primary endpoint confirmation and a verified consumer/inference implementation are still required, followed by separate execution authorization. Historical `run.py` uses 2,000 draws; its aggregate endpoint recomputes the null per resample, whereas per-target frontier and configuration-contrast CIs bootstrap precomputed differences. Merely creating this config does not make all code paths compliant with D1/D1b. Existing closed-form helpers can be reused in a separately authorized update; no alternative bootstrap, code patch, Gate C rerun or legacy permutation execution was performed here.

Before CT2.4, decide/register the primary improvement hypothesis, candidate model/formulation, delta_imp, candidate-specific sensitivity/MDE and Gate E6 feasibility, along with candidate-specific evaluation/search/decision rules. Resolve relevant provenance/integration gaps and obtain Gate E/CT2.4 authorization. Preliminary P5 MDE is comparison-specific, not a universal 0.01 target or an approved delta_imp. Do not choose delta_imp merely to pass feasibility.

## Minimal validation and artifact integrity

1. Approval raw SHA-256 matched; all nine APPROVED decision IDs were verified against the authority record.
2. Inline validation (no script file) loaded the new file with both `yaml.safe_load` and `json.loads`; checked approved settings, inherited grid/CV/ties/family, deterministic recorded seed states, 12-feature schema/helper agreement, pending nulls, historical A1 separation, false execution guards and P3 count arithmetic. **PASS, exit 0.** This validates configuration, not a research procedure or end-to-end runner.
3. Inspected `tests/test_shared_helpers.py` before execution: all nine unit tests use constructed synthetic dictionaries/arrays and path checks; a synthetic string split="TEST" exercises rejection without accessing held-out artifacts. No dataset files are loaded or written. Ran exactly that module, avoiding full discovery and research wrappers: **9 passed, exit 0**.

Validation/test runtime setup and test command (repository root):

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH=(Resolve-Path '.venv/Lib/site-packages').Path
& .task-report-env/Scripts/python.exe -B -m unittest improvement.improvement_2.tests.test_shared_helpers -v
```

The initial `py -3.11` probe failed (exit 1) because its WindowsApps base interpreter could not launch. The pre-existing `.task-report-env` runtime with existing `.venv` site-packages, already documented in the P2 preparation report, succeeded: Python runtime path `.task-report-env/Scripts/python.exe`; PyYAML 6.0.3, NumPy 2.4.6, pytest 9.1.1 available. Tests used unittest, not pytest. No environment was created, dependency installed or interpreter repaired. Bytecode writes were disabled.

Before/after SHA-256 snapshots cover 31 protected existing files: the approval, historical config, schema, protocol, canonical table, reviewed source/test files, P2/P3 reports and named P2/P3/A1/P4/P5 manifests. All protected hashes match; Git reports no staged or unstaged tracked-file changes. Ordinary status shows the new config; the new report is ignored by the existing `reports/` rule and is verified separately with exact-path status including ignored files and byte hashes. The finalization manifest records its own actual status at creation along with concrete input/output hashes and validation commands. No file was force-added. Git status complements the targeted hash checks; no broad TEST artifact inventory or full historical manifest audit was performed. Only the three requested deliverables were written.

No TEST artifacts were accessed; no model training, predictions, retrieval/reranking, Gate C, Gate E, CT2.4 or A1/P4/P5 experiment ran. No historical report, protocol, result, manifest, config or canonical data was modified. No commit or push was performed.
