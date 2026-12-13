# Approved Gate C — SciFact Development

Research evidence: **exploratory**, 809 queries (647 TRAIN + 162 VALIDATION). Endpoint authority: user-confirmed Full OP1 primary, Full OP2 secondary; Query-only/Pool-only exploratory. The finalized statistical configuration is consumed directly and remains unchanged.

## Primary conclusion

**Full OP1: BELOW.** The primary result does not support the required benefit threshold. Gain=-0.003233144593, 95% CI [-0.005853115687, -0.000741155318], relative to delta_C=0.0025. BELOW need not mean negative gain; INCONCLUSIVE does not mean equivalence.

## All approved endpoints

| Configuration | OP / role | Mean K | Policy | Null | Gain | 95% CI | Cost | Gate C |
|---|---|---:|---:|---:|---:|---|---|---|
| full | OP1 / PRIMARY | 10.988875154512 | 0.702496242502 | 0.705729387095 | -0.003233144593 | [-0.005853115687, -0.000741155318] | MATCH | BELOW |
| full | OP2 / SECONDARY | 19.987639060569 | 0.708269559358 | 0.708111644933 | 0.000157914425 | [-0.005237743425, 0.005629832915] | MATCH | INCONCLUSIVE |
| query_only | OP1 / EXPLORATORY | 11.001236093943 | 0.705267507061 | 0.705576123867 | -0.000308616807 | [-0.002024342281, 0.001649165530] | MATCH | BELOW |
| query_only | OP2 / EXPLORATORY | 19.987639060569 | 0.704158086457 | 0.707888776983 | -0.003730690526 | [-0.008979292383, 0.001644775274] | MATCH | BELOW |
| pool_only | OP1 / EXPLORATORY | 10.988875154512 | 0.705806474501 | 0.705861073558 | -0.000054599057 | [-0.003215564979, 0.003775346192] | MATCH | INCONCLUSIVE |
| pool_only | OP2 / EXPLORATORY | 20.000000000000 | 0.712014524632 | 0.708299387635 | 0.003715136996 | [-0.001577840180, 0.009123508717] | MATCH | INCONCLUSIVE |

## Method and validation

Saved assignments and Fixed-K outcomes were joined by query ID; no new predictions were made. pi_K=count(K_q=K)/809; null=sum_K pi_K*mean_q Q(q,K); gain=policy minus null. Each of 10,000 paired query resamples recomputes the full estimand via protocol.closed_form_difference. The shared paired_bootstrap helper resamples two identical row-index vectors, preserving query multiplicities and alignment with all Fixed-K outcomes. No precomputed difference vector or fixed null is bootstrapped. The 95% percentile CI uses the derived bootstrap stream from root 20261205. The same query draws are used across all six endpoints for common resampling; no additional hypothesis tests or Holm family are invented. Assignments/lambda remain fixed; models are not refitted. Cost feasibility requires absolute Mean K deviation <=0.1; infeasible targets receive INFEASIBLE, withholding the threshold verdict. Synthetic tests check recomputation with duplicated queries, constants, pairing, arithmetic and boundary equality.

Full OP1/OP2 point components match the saved null-points addendum within 5e-13. Historical aggregate-across-common-target endpoints remain reference-only, not the newly approved primary. Historical A1 used 2,000 draws and some paths froze precomputed differences; these new CIs need not match. Expected-null identity does not establish CI equivalence; no legacy permutation implementation was executed.

## Fixed-K comparisons — separate descriptive question

| Configuration | OP | Fixed-K reference | Policy minus Fixed-K | Absolute cost deviation | Cost match |
|---|---|---|---:|---:|---|
| full | OP1 | Fixed-10 | -0.002771264558 | 0.988875154512 | OUT_OF_TOLERANCE |
| full | OP2 | Fixed-20 | -0.004127194516 | 0.012360939431 | MATCH |
| query_only | OP1 | Fixed-10 | 0.000000000000 | 1.001236093943 | OUT_OF_TOLERANCE |
| query_only | OP2 | Fixed-20 | -0.008238667417 | 0.012360939431 | MATCH |
| pool_only | OP1 | Fixed-10 | 0.000538967440 | 0.988875154512 | OUT_OF_TOLERANCE |
| pool_only | OP2 | Fixed-20 | -0.000382229242 | 0.000000000000 | MATCH |

OP1 versus Fixed-10 is not cost-matched at the approved tolerance. These differences are descriptive, without new Fixed-K hypothesis tests or confidence intervals. Mean K is a workload proxy, not direct latency.

## Next hypothesis-selection stage and limitations

Use the Full OP1 result without promoting a favorable secondary/ablation result. Existing P4 allocation decompositions and P5 level bounds motivate examining whether Hard-probability/label learning targets misalign with realized marginal quality gain and budget targeting. That is a direction for an explicitly registered hypothesis, not approval of a new model. Review the existing feature-to-error associations as descriptive evidence; over-allocation alone is not proof of waste or mis-targeting. Select the candidate hypothesis and meaningful delta_imp on research grounds, then assess candidate-specific MDE and Gate E6; neither is established here. Gate E, CT2.4 and Improvement 2B remain unauthorized.

Current A1 output provenance is supported by its manifest/P3 chain, but historical P1 runner/fold mismatches and unexplained historical schema/score identity remain unresolved. Saved pooled-OOF lambda selection is batch-dependent; these CIs condition on saved policies and do not estimate retraining or full policy-selection uncertainty. Query-level bootstrap assumes suitable query sampling; secondary/ablation CIs are exploratory pointwise intervals. Approval after observing historical evidence does not confer confirmatory registration. No TEST artifacts, training, retrieval/reranking or other experiments were used. Historical files are unchanged. Exact inputs, component counts/proportions, seeds, commands, checks and output hashes are in the manifest/CSV.

Sources: improvement/improvement_2/docs/group_approval_record.md; improvement/improvement_2/reports/p2_p3_finalization_report.md; results/cost_matched_analysis/gate_c_equivalence_audit.md; results/cost_matched_analysis/addendum_null_points.csv; results/allocation_analysis/allocation_error_analysis.md; results/level_bounds/level_rules.md; results/feature_to_error/missingness_provenance.md; results/targeting_analysis/mis_targeting/mis_targeting_report.md.
