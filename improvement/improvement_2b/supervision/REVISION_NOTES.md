# PoolAdapt 2B revision notes

## What changed

1. Reconciled S01 in Protocol, Decision Register and Config: 2A and 2B are parallel complementary branches; neither is preassigned as primary. 2A outputs `K(q)`; 2B outputs `S(q)` with `|S(q)|=K(q)`. Agentic Router/Workflow remains orchestration-only. Supervisor confirmation remains pending.
2. Kept the owner-approved 11-feature whitelist and structural missing-value policy unchanged.
3. Updated the whitelist audit note: feature builder and tests exist in the supplied files; they were not previously present on the checked GitHub branch.
4. Hardened `features_2b.py`: rank integer/range/uniqueness checks, rank-score monotonicity and deterministic tie-break checks, BM25/Dense rank-score pair checks, RRF score recomputation (k=60), and RRF rank consistency.
5. Expanded synthetic unit tests.
6. Added `feature_schema_manifest.json`; schema-order SHA-256: `151df13785dcdcc8ab3a9aa30ee75aa99c335e22ef95860b843c115ed940142f`.
7. Kept B1 as `B1_PENDING_FREEZE_AUDIT`; `b2_authorized=false`; D08 and Supervisor confirmation remain pending.

## Verification run

- Command: `pytest -q` in this extracted bundle.
- Result: **26 passed**.
- YAML parse: passed with PyYAML.
- Scope: these checks validate the supplied feature builder and config syntax only. They do not establish repo integration, retrieval/CE artifact regeneration, D08 completion, runtime provenance, full B1 completion, or B2 authorization.

## Still outstanding before B1 freeze

- Copy/merge files into the existing `improvement/improvement_2b/` structure and run tests from the actual branch. No GitHub changes were made.
- Add/run B1 tests for prediction tie-break, final CE tie-break, deterministic RNG, split-half aggregation/coverage, and the utility/noise-gate/Ridge/evaluation contracts.
- Complete Dense runtime manifest (revision, max_length, device, dtype, search implementation/parameters), BM25 dependency pin/runtime version, corpus/index fingerprint, and all file hashes.
- Regenerate TRAIN+VALIDATION retrieval and CE artifacts; verify alignment, completeness, finite scores and parity.
- Complete D08 historical TEST access audit and obtain Supervisor/group S01 confirmation.
- Freeze commit/tag and only then reconsider B2 authorization.

## Safety of scope

No utility labels were generated; no Ridge model was trained; no TEST qrels/CE cache was accessed; no P4 files were touched; no commit or push was made.
