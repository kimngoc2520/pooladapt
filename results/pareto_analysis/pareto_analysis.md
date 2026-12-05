# Initial Pareto (pre-P5b)

Technical execution status: COMPLETE for the authorized exploratory summary. Research acceptance: exploratory_owner_authorized_group_approval_pending; group approval remains pending.

| Point | Mean K | Mean nDCG@10 | Status | Strict-dominance result |
|---|---:|---:|---|---|
| Fixed Prefix-10 | 10 | 0.705267507061 | AVAILABLE | FRONTIER |
| Fixed Prefix-20 | 20 | 0.712396753874 | AVAILABLE | FRONTIER |
| Fixed Prefix-30 | 30 | 0.711331050805 | AVAILABLE | DOMINATED |
| Fixed Prefix-50 | 50 | 0.709589053619 | AVAILABLE | DOMINATED |
| Fixed Prefix-100 | 100 | 0.706327840841 | AVAILABLE | DOMINATED |
| Current PoolAdapt OP1 | 10.9888751545 | 0.702496242502 | AVAILABLE | DOMINATED |
| Current PoolAdapt OP2 | 19.9876390606 | 0.708269559358 | AVAILABLE | FRONTIER |

Strict frontier members: Fixed Prefix-10, Fixed Prefix-20, Current PoolAdapt OP2. Dominated points: Fixed Prefix-30 <- Fixed Prefix-20; Fixed Prefix-50 <- Fixed Prefix-20; Fixed Prefix-100 <- Current PoolAdapt OP2; Current PoolAdapt OP1 <- Fixed Prefix-10.

OP2 and Fixed Prefix-20 have nearly equal costs; this is descriptive only and declares neither a winner nor a matched-budget conclusion. OP1 has no cost-matched Fixed-K; its deviation from target 11 is descriptive only. No utility function is approved, so this report makes no optimal-operating-point claim.

Current PoolAdapt OP outputs are labeled exploratory because P3 records their provenance as owner-authorized with group approval pending. Levels A, A*, B, C, and D are PENDING for P5b and are not estimated here. Candidate-pair cost and latency are unavailable for Development because the known artifact is TEST-derived and was not opened.
