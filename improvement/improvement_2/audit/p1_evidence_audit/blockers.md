# CT2.4 Preparation blockers

1. **CT2.4 authorization gate is unresolved.** The governing draft protocol requires Gate E plus a group-approved, registered CT2.4 hypothesis, method, grid/tie-break, folds/seeds/calibration, endpoint family, cost matching, inference, and decision criteria. None is located as resolved.
2. **Gate C method is not frozen.** The draft marks null type, seeds/repeats, inference, common-target aggregation, and decision procedure pending. The archived implementation is budget-multiset permutation, whereas the current endpoints use a closed-form expected null; they are not interchangeable.
3. **Execution provenance is incomplete.** Current runner, protocol, manifests, and result files are untracked. The manifest references an external protocol path and omits the executing runner’s source hash/commit. Historical execution cannot be reproduced to provenance standard from the available record.
4. **OOF evidence is only partially verifiable.** The fold file supports 5×10 repeated structure and the pooled file is a mean over repeats, but no fully versioned run bundle links source, environment, folds, and all input outputs through a committed manifest. `fold_id` by itself is not treated as proof of repeated OOF.
5. **Canonical query-level table is missing.** `results/baseline_verification/query_level_table.csv` was not found. No alternative is designated canonical by this audit.
6. **Historical/current schema boundary must remain enforced.** Historical selector/checkpoint evidence is 13/9/4. Current A1 is 12/8/4 (exclude `sparse_dense_agreement` and `entity_count`). Historical 13-feature outputs cannot support claims about the current schema.
7. **TEST provenance remains limited.** Only TEST provenance metadata was inspected. The protocol itself records unresolved historical source/hash caveats; TEST cannot be used for CT2.4 selection or tuning.

These blockers prevent treating existing artifacts as sufficient approval to begin CT2.4 analysis. They do not require or authorize a new Gate C implementation in this audit.
