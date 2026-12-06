# Gate C equivalence audit and exploratory null-points addendum

Technical status: COMPLETE read-only audit. Research acceptance: exploratory, owner-authorized, group approval pending. P3 records K_pred OP provenance as `VERIFIED_CURRENT_A1_OWNER_AUTHORIZED_PENDING_GROUP_APPROVAL`.

| Aspect | Current closed-form | Archived permutation-null |
|---|---|---|
| Null definition | `protocol.py:closed_form_difference` lines 47-61: each query's policy quality minus that query's quality averaged over empirical selected-K frequencies. | `legacy/run_previous.py:gate_c` lines 274-286: mean quality after 1,000 random permutations of the selected K multiset across queries. |
| Cost matching | `run.py:stage_ct21` lines 209-213 uses bisection to choose a policy near each target; the null uses that policy's empirical K frequencies, not a realized random assignment. | Lines 266-278 tune lambda near each target then explicitly permute that selected K multiset. |
| K distribution in bootstrap | Recomputed in every resample because `closed_form_difference(..., ix)` subsets both selected K and quality (lines 234-240; protocol lines 53-59). | Not recomputed: one 1,000-permutation null mean is fixed before bootstrapping `actual - null_mean` (lines 274-282). |
| CI / resampling unit | 2,000-draw percentile bootstrap of query-resampled mean differences (`run.py` lines 71-74, 234-241); unit is a query. | 10,000-draw percentile paired bootstrap of per-query `actual - fixed_null_mean` (`legacy` lines 115-119, 281-282); unit is a query. |
| Decision | Endpoint: `delta_C=.0025`, `above` if lower CI > .0025, `below` if upper CI < .0025, else `inconclusive` (`run.py` line 241). | No Gate-C Above/Below/Inconclusive decision is written by `gate_c`; it writes estimates/CIs (lines 283-286). |
| Saved endpoint columns | `configuration`, `common_targets`, mean `primary_gain`, percentile `ci95_low/high`, `delta_C`, implementation `decision` (`run.py` lines 233-242). | Not produced by archived `gate_c`. |
| Saved comparison columns | `contrast`, primary/secondary `family`, mean difference of configuration frontier gains, percentile `ci95_low/high`, sign-flip `raw_p`; secondary rows also get Holm adjustment in memory before write (`run.py` lines 243-248). | Not produced by archived `gate_c`. |


The A1 `gate_c_endpoints.csv` contains aggregate common-target endpoint rows only, and `gate_c_comparisons.csv` contains configuration contrast rows only; neither file contains Full target-11 or target-20 rows. The saved Full per-target rows used for the requested arithmetic comparison are in manifest-recorded `feature_ablation/frontier.csv` (`gain_vs_closed_form_null`).

| OP | Mean K | Policy quality | Arithmetic null | Arithmetic delta | Saved A1 delta | Policy - saved delta | Agreement |
|---|---:|---:|---:|---:|---:|---:|---|
| OP1 | 10.988875154512 | 0.702496242502 | 0.705729387095 | -0.003233144593 | -0.003233144593 | 0.705729387095 | PASS |
| OP2 | 19.987639060569 | 0.708269559358 | 0.708111644933 | 0.000157914425 | 0.000157914425 | 0.708111644933 | PASS |

The legacy permutation-null was not executed. The equality of its null expectation with the closed-form arithmetic expectation is verified numerically for the two saved Full points; any differences lie in inference: simulated 1,000 permutations versus closed form, fixed versus resample-recomputed K frequencies, and 10,000 versus 2,000 bootstrap draws. This does not establish equivalence for every metric, target, configuration, random seed, or decision process, nor does source reading establish which approach should be preferred.

At OP2, the arithmetic null (about 0.708112) is below Fixed Prefix-20 (about 0.712397). The policy-versus-null comparison (delta about +0.000158) and the null-versus-Fixed-K comparison are separate descriptive comparisons.

Reported A1 endpoint labels (`below` for Full and Query-only; `inconclusive` for Pool-only) are reported by the A1 closed-form implementation; exploratory; not Gate C approved. This audit makes no Above/Below verdict. The group must still ratify closed_form, its CI method, and the decision rule/constants.
