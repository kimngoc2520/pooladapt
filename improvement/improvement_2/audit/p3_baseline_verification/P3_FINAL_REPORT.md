# PoolAdapt P3 Baseline Verification — Final Report

## Overall status

**P3_INCOMPLETE_BLOCKED.** This is the sole P3 report and the source of truth for the disposition of the preserved baseline evidence. The package was consolidated from the 129-file pre-consolidation snapshot `42b99b6` without conducting an experiment, training, inference, or TEST inspection.

## Verified

- The canonical Development query-level table has 809 unique query IDs: 647 `TRAIN` and 162 `VALIDATION`. It contains no TEST split rows and has no missing required identity, label, or Oracle fields.
- The P2 A1 schema is structurally available: 12 current features (4 query-only and 8 pool-only). The historical 24-column Development table contains the required query-level fields; the separate 33-column reconstructed candidate was not promoted to canonical evidence.
- Oracle M* is numerically consistent with saved Development nDCG values. Using `nDCG@10(q,K) >= 0.99 * nDCG@10(q,100)`, all 809 stored labels match a direct recomputation; mean Oracle K is `11.2360939431`. The `1e-12` sensitivity check changes no label.
- Current OOF artifacts have structural Development coverage for the expected configuration/repeat/target layout. Historical fold and pooled artifacts remain distinct from current evidence.
- The P3 audit operated on Development-only evidence. It did not open TEST queries, qrels, relevance, predictions, labels, or features. This claim is limited to the documented audit operations; the historical access log does not prove absolute non-access before instrumentation.
- The historical archive cited in the prior material was readable and recorded as SHA-256 `29e7c4b5ae5ebb15c66cc94ae8b812ed40c715957d06ec9cb3143439055b0c24`.
- P1 evidence locates traceable Development material, and the statistical configuration is available. However, research inference, Gate C, and execution approval remain pending. Historical/current schema distinctions (13/9/4 versus 12/8/4) are retained as historical context rather than treated as the current 12/8/4 A1 schema.

## Unresolved / not verifiable

- The authoritative A1 approval record, identity, date, and experiment linkage were not found. The locally located protocol material is draft, so it cannot establish approved requirement authority or the official Oracle tolerance.
- A provenance-complete current A1 execution cannot be verified. The required chain is missing: approved protocol, versioned runner, input/configuration/checkpoint/environment hashes, raw fold prediction values, aggregation record, and linked pooled outputs.
- Current `fold_predictions.csv` identifies folds and selected C values but has no prediction/probability values. Its pooled OOF values therefore cannot be independently recomputed. Historical evidence has the same decisive gap: `prediction_value` is blank on all 24,270 fold rows while pooled `p_hard_oof` values are populated on 12,135 rows.
- OP1 and OP2 executed-output provenance is unverified. Their canonical K-prediction fields are blank for all 809 rows, no valid execution/output linkage was found, and allocation-error recomputation is not feasible.
- P3 cannot itself determine whether OP1/OP2 are mandatory because protocol authority is not approved.
- The repository access log has limited historical coverage. It is evidence of the documented audit access only, not proof that no earlier access occurred.

## Limitations and reconstruction boundary

The canonical table is reconstructed from saved Development evidence, and Oracle M* is recomputed from saved metrics. Neither establishes original retrieval/reranking execution provenance. Numeric consistency is not approval or execution proof. Synthetic fixtures and helper tests mentioned by prior material establish deterministic schema behaviour only; they do not demonstrate an experiment execution.

No new execution may be used to fill the provenance gap without separately approved authority. The minimum additional evidence for closure is an immutable, approved A1 run bundle linking the approved protocol, runner revision, configuration/input/checkpoint/environment hashes, raw fold predictions, aggregation method, and pooled outputs for one execution.

## Compact evidence index

- `evidence/oracle_check.csv` — 809 query-level direct Oracle checks.
- `evidence/table_checks.json` — canonical table/schema/split checks.
- `evidence/oof_status.json` — structural coverage and the fold-to-pooled verification boundary.
- `evidence/op_status.json` — OP1/OP2 provenance disposition.
- `evidence/file_map.csv` — every pre-consolidation P3 path, its SHA-256, and its final disposition.

The named files supersede prior P3 reports, matrices, manifests, inventories, and historical report copies. `file_map.csv` preserves their exact source hashes and mapping. The full original package remains reachable at Git ref `snapshot/p3-pre-consolidation` (commit `42b99b6`).
