# Updated Quality-Cost Pareto after P5b

Technical execution status: COMPLETE for this read-only, exploratory aggregation. Research acceptance remains exploratory_owner_authorized_group_approval_pending; group approval is pending.

| Point | Mean K | Mean nDCG@10 | Flag | All-points frontier | Non-oracle frontier |
|---|---:|---:|---|---|---|
| Fixed Prefix-10 | 10 | 0.705267507061 | deployable | FRONTIER | FRONTIER |
| Fixed Prefix-20 | 20 | 0.712396753874 | deployable | DOMINATED | FRONTIER |
| Fixed Prefix-30 | 30 | 0.711331050805 | deployable | DOMINATED | DOMINATED |
| Fixed Prefix-50 | 50 | 0.709589053619 | deployable | DOMINATED | DOMINATED |
| Fixed Prefix-100 | 100 | 0.706327840841 | deployable | DOMINATED | DOMINATED |
| Current PoolAdapt OP1 | 10.9888751545 | 0.702496242502 | deployable | DOMINATED | DOMINATED |
| Current PoolAdapt OP2 | 19.9876390606 | 0.708269559358 | deployable | DOMINATED | DOMINATED |
| Level A OP1 | 10.9888751545 | 0.731605526482 | oracle (uses realized nDCG) | DOMINATED | EXCLUDED |
| Level A* OP1 | 10.9888751545 | 0.734695925192 | oracle (uses realized nDCG) | FRONTIER | EXCLUDED |
| Level B OP1 | 10.9888751545 | 0.703412915939 | score-based, batch rank-matched | DOMINATED | DOMINATED |
| Level C OP1 | 10.9888751545 | 0.702231226728 | score-based, batch rank-matched | DOMINATED | DOMINATED |
| Level A OP2 | 19.9876390606 | 0.730213218978 | oracle (uses realized nDCG) | DOMINATED | EXCLUDED |
| Level A* OP2 | 19.9876390606 | 0.741199334553 | oracle (uses realized nDCG) | FRONTIER | EXCLUDED |
| Level B OP2 | 19.9876390606 | 0.709259134549 | score-based, batch rank-matched | DOMINATED | FRONTIER |
| Level C OP2 | 19.9876390606 | 0.708563232165 | score-based, batch rank-matched | DOMINATED | DOMINATED |

Strict dominance uses lower mean K and higher mean nDCG@10, with at least one strict inequality and no tolerance. The all-points frontier is: Fixed Prefix-10, Level A* OP1, Level A* OP2. The non-oracle frontier (deployable plus score-based points) is: Fixed Prefix-10, Fixed Prefix-20, Level B OP2. This report makes no optimal-operating-point claim.

Level A and A* are oracle points using realized nDCG. Levels B and C are score-based, batch rank-matched: their assignments depend on the ranking of the whole batch and they are not directly deployable per query. Current PoolAdapt and Fixed-K are deployable. No cost-matched null point is present.
