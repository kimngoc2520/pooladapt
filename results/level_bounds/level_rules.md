# P5b level rules

Technical execution status: COMPLETE. Research acceptance: exploratory_owner_authorized_group_approval_pending. All OP-dependent outputs are exploratory because P3 records K-pred provenance as `VERIFIED_CURRENT_A1_OWNER_AUTHORIZED_PENDING_GROUP_APPROVAL`.

`g_q = max_K ndcg10(q,K) - ndcg10(q,10)` over K={10,20,30,50,100}. Zero gains: 744; positive gains: 65. Each level uses the OP-specific 809-value K-pred reference multiset exactly. Scores are ranked descending; a seeded random query permutation is stable-sorted as the tie break, and descending K slots are paired to that order. Missing nDCG at an assigned K is rejected, never imputed.

Level A is **oracle-ranked, distribution-matched**, ranked by `g_q`; it is not an upper bound. Level A* is the assignment optimum for the same multiset via `scipy.optimize.linear_sum_assignment` on `-ndcg10(q,K_slot)`. B ranks P3 `p_hard_oof`; C uses repeated nested CV (5 folds x 10 repeats), fold-local standardization and Ridge selection among seven log-spaced alphas 1e-3..1e3; D is the saved current policy. A* dominance was validated after checking identical IDs, one K/query, exact multiset equality, and finite assigned nDCG.

Tie counts (queries / groups): {"OP1": {"D": [0, 0], "A": [797, 12], "B": [0, 0], "C": [0, 0], "A*": [0, 0]}, "OP2": {"D": [0, 0], "A": [797, 12], "B": [0, 0], "C": [0, 0], "A*": [0, 0]}}. A sensitivity across 200 independently derived tie-break seeds: {"OP1": [0.731605526482462, 0.7316596967554395, 0.7316596967554395], "OP2": [0.7253760712631554, 0.7285513390514636, 0.7321066331722256]}.

Source check: the saved Full OOF target rows carry both `policy_K` and class probabilities. Spearman(K_pred, p_hard_oof) is 0.4152 at OP1 (agree with 0.4152) and 0.8168 at OP2 (agree with 0.8168). The p_hard ranges overlap across K groups; whether both derive from one model output is not established by P3, so B-D is not a score-to-K mapping test.
