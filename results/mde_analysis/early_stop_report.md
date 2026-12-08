# Preliminary MDE and early-stop report

Technical execution status: COMPLETE. Research acceptance: exploratory_owner_authorized_group_approval_pending; no stop decision and no confirmatory claim.

Criterion A (A-B; A*-B extra information):
- OP1 All: A-B=0.0281926, 95% CI [0.0198679, 0.0372196], half-width=0.00867585, n=809; CI excludes 0. A*-B=0.031283, 95% CI [0.0226464, 0.0406753].
- OP1 Oracle-Hard: A-B=0.346569, 95% CI [0.260819, 0.43572], half-width=0.0874503, n=52; CI excludes 0. A*-B=0.373341, 95% CI [0.29242, 0.45677].
- OP2 All: A-B=0.0209541, 95% CI [0.0135597, 0.02891], half-width=0.00767515, n=809; CI excludes 0. A*-B=0.0319402, 95% CI [0.0245174, 0.0400145].
- OP2 Oracle-Hard: A-B=0.223591, 95% CI [0.147891, 0.302969], half-width=0.0775389, n=52; CI excludes 0. A*-B=0.23176, 95% CI [0.157763, 0.312182].

Criterion B (headroom / matching preliminary MDE):
- OP1 All A-D: headroom=0.0291093, MDE=0.0123313, ratio=2.36059.
- OP1 All A*-D: headroom=0.0321997, MDE=0.0126383, ratio=2.54778.
- OP1 Oracle-Hard A-D: headroom=0.345572, MDE=0.12628, ratio=2.73655.
- OP1 Oracle-Hard A*-D: headroom=0.372344, MDE=0.119945, ratio=3.1043.
- OP2 All A-D: headroom=0.0219437, MDE=0.0116724, ratio=1.87997.
- OP2 All A*-D: headroom=0.0329298, MDE=0.0116068, ratio=2.8371.
- OP2 Oracle-Hard A-D: headroom=0.256934, MDE=0.118714, ratio=2.16432.
- OP2 Oracle-Hard A*-D: headroom=0.265103, MDE=0.118114, ratio=2.24446.

Assumptions: paired query differences; 95% percentile bootstrap CIs from the shared helper (10,000 resamples); MDE uses alpha=0.05, power=0.80, and ddof=1. All results are development-only and exploratory. Oracle-Hard (n=52) is conditional on the Oracle-defined label. This report does not use a Gate C half-width or delta_imp.
