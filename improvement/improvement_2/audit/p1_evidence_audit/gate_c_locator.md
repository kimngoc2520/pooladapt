# Gate C locator

**Status: FOUND** — source files implementing both the archived permutation-null and the current development closed-form null were located.  The governing specification is present, but is explicitly a draft and leaves Gate C approval items pending; therefore these files do not establish an approved confirmatory Gate C procedure.

Repository HEAD at audit: `3c90f224c52b8927222339b2f7df888b5655e706` (2026-11-19).  Files under `improvement/improvement_2/` are currently untracked, so their commit is recorded as **Not in Git** rather than attributed to HEAD.

| Role | Path | Commit | SHA-256 |
|---|---|---|---|
| Governing Gate C specification (draft) | `improvement/improvement_2/audit/CT2_Experiment_Protocol.md` §§6.3, 11–13 | Not in Git | `47E612C0B85FA40ADAF1CD94AA6781B3FF215A22DE79C203A4E0421726E6B146` |
| Current development implementation | `improvement/improvement_2/scripts/run.py` lines 193–242 | Not in Git | `AF233977A9CF3D9BF603CF45C9DC08B9912224B51F359D614950E4A8AF0E350E` |
| Current numerical primitives | `improvement/improvement_2/scripts/protocol.py` lines 42–79 | Not in Git | `D4A90CCB485CF2665D65089B4F0808F1AA83373928DBD6C52768C8EBBA663183` |
| Archived permutation-null implementation | `improvement/improvement_2/scripts/legacy/run_previous.py` lines 259–290 | Not in Git | `FEACC78621A3141D717C41E9C4C0C42E067DBE9567EABA70BC1170872A64DA07` |
| Current endpoint output | `improvement/improvement_2/results/latest_development/feature_ablation/gate_c_endpoints.csv` | Not in Git | `7A56BC7DF1219D19C72236AA2322687FB7A1A5D73ECB887C396CBEA9A211737E` |
| Archived permutation output | `improvement/improvement_2/results/historical_baseline/feature_ablation/cost_matched_null_gate_c_results.csv` | Not in Git | `6AFB2D349FEA409481C5F49CC33D013357944DBD24D2569EDFA9298C4D4CEF5B` |

## Located protocols and implementations

The draft specification records `delta_C = 0.0025`, proposed targets `{11,12,14,17,20}`, and absolute Average-K tolerance `±0.1`.  It defines the desired null as preserving the budget distribution while breaking the query-feature-budget mapping, with `nDCG_null(q) = sum_k p_k nDCG(q,k)`.  Critically, it labels the randomization/expectation choice, seeds, repeats, inference, common-level aggregation, and decision rule as **Pending verification/group approval**.  Sections 9 and 13 also require Gate E and a registered/approved CT2.4 design before CT2.4 starts.

`legacy/run_previous.py::gate_c` is the located permutation-null implementation: it calibrates a lambda to each target, permutes the selected budget multiset across queries 1,000 times, obtains the mean null quality, then computes query-level actual-minus-null differences and a 10,000-draw percentile paired-bootstrap 95% CI.  This is a historical implementation; its archive manifest identifies the method as “lambda workload match then 1000 budget-multiset permutations.”

`run.py::stage_ct21` is materially different.  It uses `protocol.py::closed_form_difference`: for every selected-budget vector it recomputes its empirical budget frequencies and calculates the expectation null (`quality @ frequencies`).  It uses 2,000 query bootstrap draws, recalculating that null inside each resample; `sign_flip` uses 10,000 sign flips for frontier and contrast p-values.  Its Gate-C endpoint averages all feasible common targets and classifies **above** only if the CI lower bound exceeds 0.0025, **below** if the upper bound is below 0.0025, otherwise **inconclusive**.  This is not the archived budget-multiset permutation null.

## Retrieved current Gate C endpoints

These are development-only results from the current closed-form-null artifact, not TEST results and not an approved confirmation.

| Configuration | Common targets | Gain | 95% CI | delta_C | Decision |
|---|---|---:|---:|---:|---|
| Full | 11, 12, 14, 17, 20 | -0.001371 | [-0.004668, 0.002218] | 0.0025 | below |
| Query-only | 11, 12, 14, 17, 20 | -0.003049 | [-0.006182, 0.000140] | 0.0025 | below |
| Pool-only | 11, 12, 14, 17, 20 | 0.001771 | [-0.002017, 0.005805] | 0.0025 | inconclusive |

The historical permutation output exists at targets 11, 12, 14, 17, and 20 (nDCG@10, Recall@10, MRR@10); for nDCG@10 all displayed historical CIs include zero.  It does not report the above three configuration-specific Full/Query-only/Pool-only endpoints and must not be substituted for them.

## Searched locations

Searched recursively (case-insensitive) for `Gate C`, `permutation`, `null`, `cost-matched`, `0.0025`, `bootstrap`, and `confidence interval` in `src/`, `experiments/`, `docs/`, `improvement/`, and `tests/`.  Relevant hits were found in the files above, historical manifests/results, CT2 protocol/audits, and reports.  No separate frozen, approved Gate C specification or committed execution source was found.

## Audit conclusion

Gate C implementation artifacts are locatable, including a permutation-null implementation.  Their provenance and methodological status block their use as approved CT2.4 dependency evidence: the governing protocol remains draft, the current run and artifacts are untracked, and the current endpoint uses a different null from the archived permutation implementation.
