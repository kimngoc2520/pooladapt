# P2 preparation report

## Status

**PARTIAL.** The preparation command and requested P2 tests pass when run with the available `.task-report-env` Python 3.11 interpreter and the repository `.venv` site-packages on `PYTHONPATH`. The requested `.venv` executable itself still cannot launch because its configured WindowsApps base interpreter is unavailable. See the generated manifest for the successful preparation run and test exit code.

## Scope and source hierarchy

P2 defines software contracts only. The canonical protocol at `improvement/improvement_2/audit/CT2_Experiment_Protocol.md` is the governing source. It is a draft overall, while A1’s 12-feature amendment is user-confirmed as group-approved; the approver name, minutes, approval ID, and signature are absent. This schema approval does not resolve other pending methods. No protocol, P1 output, historical result, TEST artifact, or Gate C implementation was modified or executed.

## P1 artifacts reviewed

All four exact paths exist and their complete contents were read:

| Path | SHA-256 | Git status |
|---|---|---|
| `ct2_4_preparation/evidence_provenance_status.md` | `238f63f66c6b7b72e0f9b67eeceb4a0e7bed9f36c24ae72d9f2af3bd46905402` | Untracked (`??`) |
| `results/evidence_audit/artifact_inventory.csv` | `2d82407d53cd79f0ba184eafd899cbe1f992021716d4542a1505adb8e8697bd9` | Ignored by `.gitignore:44` (`results/*`), not tracked |
| `results/evidence_audit/blockers.md` | `0fcd22c463030582262b39bb96d64eaeaa119ecf723ca397ee64b9710114836b` | Ignored by `.gitignore:44` (`results/*`), not tracked |
| `results/evidence_audit/gate_c_locator.md` | `84d9982c0219af8bdf45a831f7bf98270db3837c631b86042b085be4ca487ab8` | Ignored by `.gitignore:44` (`results/*`), not tracked |

The P1 files remain unchanged. All four `git ls-files --error-unmatch` checks failed as untracked/not tracked; `git status --short` confirms the first as `??`, while the three `results/` files are ignored by `.gitignore` and therefore do not appear in ordinary status. The preparation script records these hashes and statuses when it runs successfully.

### P1 conclusions incorporated

- Verified evidence includes the checked-in feature implementation and oracle implementation, and development feature/label inputs whose hashes match the cited development manifest. Such verification is local provenance evidence, not blanket approval for confirmatory research inference.
- Partially verified evidence includes the untracked A1 runner/protocol and development run bundle, fold OOF records (24,270 rows; 809 IDs × 3 configs × 10 repeats), pooled OOF (12,135 rows; 809 × 3 × 5, aggregated as mean over 10 repeats), metrics, and Gate C outputs. Pooled records require the fold artifact as supporting evidence; neither should be represented as fully provenance-verified.
- Historical 13-feature selector artifacts remain historical and cannot be relabeled as current A1. Current A1 order is query features first, then pool features, exactly as encoded in `configs/query_level_schema.yaml`.
- The P1 inventory lists development query/pool features, M* labels, fold and pooled OOF records, metrics, and Gate C outputs. Development inputs have locally matched hashes, but untracked run artifacts and incomplete execution-source linkage limit reuse. PACE-EF and SAGE-SLO implementations exist, but P1 found no provenance-linked CT2.4 baseline result.
- Unresolved blockers are CT2.4 authorization and registered design, Gate C method approval, incomplete execution provenance, partially verifiable OOF, missing `results/baseline_verification/query_level_table.csv`, historical/current schema boundary, and TEST provenance limitations.
- Gate C candidates are located at `improvement/improvement_2/scripts/run.py` lines 193–242 (current closed-form endpoint path), `improvement/improvement_2/scripts/protocol.py` lines 42–79 (current numerical primitives), and `improvement/improvement_2/scripts/legacy/run_previous.py` lines 259–290 (archived permutation null). Current and archived approaches differ; the draft leaves approval items pending. These are locator facts only; P2 does not choose or run a method.

P1’s cited A1 and development artifacts are untracked in this worktree (the current A1 runner and draft protocol). No conflict with A1 feature order was found. The earlier historical 13-feature schema is explicitly not the current schema. The protocol’s approved K domain is `{10,20,30,50,100}`; the OP1/OP2 means 11 and 20 are planning inputs, not thresholds or policy approval.

## Schema and normalized contract

The schema file defines exactly 12 ordered predictors: `query_length`, `num_numeric_tokens`, `avg_idf`, `max_idf`, `top1_top2_rrf_margin`, `top20_overlap`, `rank_correlation_union`, `score_entropy`, `score_gini`, `redundancy`, `concentration`, `sparse_dense_disagreement`. Query-only has the first four; pool-only has the last eight. `sparse_dense_agreement` and `entity_count` are excluded.

`query_level` is keyed by `query_id`; `oof_predictions` by `(query_id, oof_config, oof_target)`; and `operating_point_predictions` by `(query_id, policy_id, operating_point)`. Joins require explicit configuration/policy selection and many-to-one cardinality. Final query-level uniqueness is the downstream owner’s responsibility; P2 does not build the actual research table. Identity, labels, outcomes, and predictions are excluded from predictor columns. Only TRAIN/VALIDATION are valid and TEST is prohibited.

## Configuration and approval state

The statistical config sets explicit software-test seed/count only. Research resample count, seed, CI method, alpha, power, multiple-comparison method, missing-value policy, and cost tolerance remain null. K targets are recorded as OP1=11 and OP2=20. Gate C implementation and method are null with approval pending. No null value is defaulted silently.

## Fixtures, safety, helpers, and tests

Three deterministic synthetic CSV fixtures use invented `SYNTH-Q*` IDs, TRAIN/VALIDATION rows, both labels, K-domain outcomes, multiple OOF configs, verified/unverified provenance examples, pooled nullable fold/repeat IDs, and multiple policy records. Fixture values are software-only and not research evidence. The common marker guard rejects missing/mixed provenance and synthetic output outside `tests/`.

`shared_helpers.py` provides schema and row validation, explicit cardinality-checked joins, a generic paired bootstrap, explicitly selected Holm/BH adjustment, cost-target assessment, and synthetic write protection. It contains no Gate C implementation. Tests cover schema/leakage, split/identity/labels, OOF provenance and keys, join selection/cardinality, safety guard, bootstrap alignment/pairing/reproducibility/missing values/explicit CI, correction mappings and values, and cost target behavior.

The exact requested command `& .\.venv\Scripts\python.exe -m improvement.improvement_2.scripts.run_ct2_4_preparation` was attempted and could not start because `.venv` references a missing WindowsApps base interpreter. The preparation command then completed successfully using `.task-report-env\Scripts\python.exe` with `.venv\Lib\site-packages` on `PYTHONPATH`; its 9 helper tests passed and it generated `audit/statistical_preparation/manifest.json` with exit code 0. The requested pytest suite was run through that same working interpreter and passed all 13 tests (including 4 methodology tests); exact pytest command and result are recorded in the handoff below. The safety guard accepted both test roots and rejected results, audit, repository root, and unrelated paths. No output file was written by validation; the checked destination was under `improvement/improvement_2/tests/output/`.

## Created files

- `configs/query_level_schema.yaml`
- `configs/statistical_config.yaml`
- `scripts/shared_helpers.py`
- `scripts/run_ct2_4_preparation.py`
- `tests/fixtures/ct2_4_query_level_fixture.csv`
- `tests/fixtures/ct2_4_oof_predictions_fixture.csv`
- `tests/fixtures/ct2_4_operating_point_predictions_fixture.csv`
- `tests/test_shared_helpers.py`
- `docs/p2_shared_api.md`

## Handoff and remaining blockers

- **P3:** Build and verify the actual canonical query-level research table; resolve OOF provenance and retain verified/unverified distinctions; do not invent missing records.
- **P4:** Reuse schema/K domain; complete baseline verification because no provenance-linked current baseline result was located.
- **P5a:** Reuse generic helpers and P1 locator only; wait for separate Gate C procedure approval and do not treat either candidate as approved.
- **P5b:** Reuse normalized keys/helpers; preserve one observation/query and explicit selection; wait for research inference settings and approvals.

No P3, P4, P5a, P5b, CT2.4, TEST access, research analysis, or Gate C execution was performed. P2 remains PARTIAL until the preparation command runs, all tests pass, and the generated manifest records actual hashes, timestamps, and exit codes.
