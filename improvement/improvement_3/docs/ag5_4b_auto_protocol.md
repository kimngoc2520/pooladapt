# AG5.4B experimental AUTO protocol proposal v2

Date: 2026-12-15. **OWNER_APPROVAL_REQUIRED; TEST LOCKED; NOT DEPLOYED.**
This is a new proposal alongside preserved AG5.4 v1 documents/configuration,
not retrospective approval or a replacement of their historical evidence.
Configuration: `../configs/ag5_4b_evaluation.json`; policy artifact:
`../configs/ag5_4b_auto_policy.json`. AG5.1B/AG5.3B remain complete. Improvement
2C remains closed with inconclusive findings; AG5.2 unauthorized, S2/S4 unavailable.

## Runtime policy

AUTO is its own AgentEngine branch with a request-local stopping policy, not S3
aliasing or a best-of-strategies procedure. It reuses hybrid retrieval, RRF k=60,
the original candidate features, prefix selector, CE adapter/cache, budget manager,
evaluator and trace/storage infrastructure. S0/S1/S3 retain their own policies.

Begin with 10 RRF candidates; expand by disjoint 10-document blocks, preserving
previous CE scores. Observe ordered Top-10 document IDs only after a fully
successful, finite-scored completed round. Compare consecutive completed rounds;
identical IDs in identical order increment the consecutive stability count;
a change resets it to zero. Initial RRF -> first CE round is not a stability
transition. A failed/late/invalid round never supplies stability evidence.

The existing `ct2.4-p2-a1-v1` field `top20_overlap` is **I/20**, not set Jaccard.
For two complete unique Top-20 source sets, convert exactly by `r/(2-r)` to
obtain `I/(40-I)`. Do not rename or change historical feature extraction.
Nonfinite, out-of-range, non-integer-intersection-compatible, missing or degraded
features disable pool-dependent early stopping, with an explicit reason.

The median Jaccard of all **647 locked SciFact TRAIN** feature rows is
**0.17647058823529413**. The source feature hash, split files, split metadata,
feature schema and frozen extractor hashes are recorded in the policy artifact.
Threshold derivation used no qrels, CE outcomes or validation scores; the artifact
was written before validation replay. No alternate thresholds were evaluated.

- AUTO Pool-aware (`AUTO`): Jaccard >= threshold requires **one** stable transition;
  lower overlap requires **two consecutive** stable transitions.
- AUTO Stability-only (`AUTO_STABILITY`): requires **one** stable transition
  irrespective of overlap, including when overlap is unavailable.
- Missing pool information in Pool-aware mode disables that heuristic stop and
  execution continues only while another bounded 10-document block is admissible.

Always check logical allowance, cache-aware attempted-pair affordability, rounds,
actions, eligible candidates and cooperative deadline. No smaller forced block,
rewrite, skip, full fallback, automatic retry, selector training or provider switch.
The adapter still authoritatively charges before dispatch, preserves cached hits
as logical work, and never refunds uncertain attempts. Runtime service caps can
be stricter than benchmark settings and are reported as such.

Ranking finalization is separate from evidence sufficiency. Leave the observable
evaluator unchanged (`minimum_coverage=null`, minimum documents=1, context top-10).
UNKNOWN/insufficient evidence yields abstention with the terminal ranking and
retrieved evidence available for inspection. It never authorizes LLM generation.
The existing sufficient-evidence and separately authorized provider path remains.
AUTO traces use `ag5.4b-trace-v1`; baseline traces keep their previous schema.

## Development replay performed once

Use original locked TRAIN/VALIDATION IDs (647/162), existing development candidate
features, CPU CE cache and validation qrels only. Verify 100 unique ordered
candidates/query, score-to-query/document/rank alignment, finite scores, split
identity and cache model revision. Recompute stored fixed-prefix and full-rerank
Top-10s as a compatibility check before evaluating AUTO.

This run verified 972 stored validation rankings (six methods x162) and executed
2,430 cold-cache policy trials (15 methods x162), entirely by saved-score lookup.
It does not execute retrieval or models and does not measure GPU latency/cloud
cost. Adapter attempt counters in replay are counterfactual work; actual new
model inference calls and actual new CE inference dispatches are zero.
Paired query differences and 10,000-draw bootstrap CIs are exploratory.

Historical CE provenance records CPU/batch32, revision
`233902d25c440f23af6f7d6e94d2946bac0bee0a`, default truncation and unavailable
activation identity. The cache matches its historical observed hash and saved
rankings, but has no original signed reference hash. Do not claim that those
scores equal current GPU/batch8 scores or fully pinned current preprocessing.
Historical development reuse is not independent TEST evidence.

At cap20 there is no work-saving opportunity before the cap: the first possible
stable transition already requires 20 candidates. Distinguish a heuristic stop
that happens at the cap from a stop strictly before the cap. Preserve failed
requests and unknown work; do not select only successful matched cases.

Matched realized work is a conditional comparison with a prefix of the same L,
including non-grid L such as40. Reuse verified fixed-prefix results when available;
otherwise reconstruct from the same saved pointwise scores. It is an algebraic
same-prefix check, not a new model execution or independent latency estimate.

## Pending TEST methodology

The existing immutable eligible SciFact/FiQA TEST cohorts remain unopened and
require owner release. Cohort IDs/counts/hashes and total budget remain pending.
No FiQA threshold fitting or target adaptation; the SciFact TRAIN threshold is
the proposed cross-domain policy, without any established transfer claim.

Per query and cache condition, propose **15 arms**:

- S0 prefixes K=10,20,30,50,100, each with sufficient corresponding allowance.
- S1 full100 as an unmatched-cost reference.
- S3, AUTO Stability-only and AUTO Pool-aware, each at caps20,50,100.

Equal-cap comparisons retain S0's actual fixed K as well as its cap. S1 is
infeasible below100, not partial. The fixed-prefix grid forms the quality/cost
frontier; S1 is not a quality oracle. Matched-L results remain conditional.

Freeze benchmark limits at10 selection rounds,24 policy actions, one retrieval,
120s cooperative engine deadline, batch8 CE, FP32/no TF32, one T4/2 cores/8GiB,
one resident corpus and concurrency1. Keep generation/tools/rewrites off.
Studio's existing service round/action caps remain unchanged, so a service stop
can precede this proposed benchmark limit.

Reuse v1's separate cold and warm regimes, one measured repetition, one warm
seed per arm/query, isolated owned pair caches, deterministic seed5401 and
sequential datasets. Freeze dataset ordering and exact cohort before TEST.
Do not mix development, synthetic, live and TEST populations.

Primary proposed family: AUTO Pool-aware minus Stability-only and minus S3,
at caps50/100 in each dataset: **eight cold-cache nDCG@10 contrasts**. Cap20 is
diagnostic. Two-sided paired sign-randomization (10,000 draws,+1 correction),
Holm family adjustment, proposed alpha=.05; paired query bootstrap10,000 draws,
seed5401, pointwise95% percentile CIs. Disclose exchangeability assumptions and
do not interpret pointwise intervals as simultaneous. Recall/MRR, pair work,
warm runs, frontier and matched replays are secondary descriptive analyses.

Report macro nDCG@10 (linear gain), Recall@10 and MRR@10; logical/unique/
attempted/successful/uncertain pairs and hits; L/100, compression, realized depth,
strict early-stop rate, all budget violations and per-query quality differences.
Keep all failure/abstention and missingness rules from v1. No calibrated evidence
or correctness score, inferred live nDCG, quality-preservation margin, superiority,
equivalence or noninferiority claim is approved.

**Scientific quality/cost acceptance remains an owner decision.** Current replay
point estimates empirically dominate Pool-aware AUTO with fixed-prefix20 and
with stability-only at caps50/100. Passing software tests is not scientific
acceptance, deployment validation or a reason to retune on validation outcomes.

## Workload, reuse and compute proposal

Conservative full measurement:15 arms x2 cache regimes =30 measured trials/query,
plus15 warm seeds =**45 executions/query**. At cap exhaustion, cold pair work is
`(10+20+30+50+100)+100+3*(20+50+100)=820`; cold plus warm seeds is at most
**1,640 new CE attempts/query** in a successful fully cached-repeat schedule.
Warm measured repeats add logical work but no new attempts under that schedule.
AUTO may stop earlier. There are45 query embeddings/query, plus one admission
probe per batch (<=10 CE pairs and one authored query embedding).

Reuse verified historical scores/rankings for exploratory development; do not
rerun those models. S0-K100/S1 and S3 cap-K/fixed-K may share verified offline
quality/score reconstruction where identical; do not reuse one arm's measured
latency as another arm's timing or silently warm a cold experimental arm.
Conditional matched-L analysis adds no model dispatch when compatible scores exist.

For unknown TEST counts Qs,Qf, minimum full-work batches are
`ceil(Qs/10)+ceil(Qf/10)`, but1200s admission/initialization/execution limits can
require extra approved continuations. Reserve <=$0.25/batch under verified rates,
plus the separately approved lifecycle check (~$0.0466 base), build/startup/storage/
network/premium/tax overhead. Inherited frozen base rate is$0.00019396/s;
1260s is$0.2443896, a planning estimate rather than an invoice ceiling.
No exact total is justified before cohort and throughput release. Merely sizing
162 development queries at10/batch would imply at least17 batches/$4.25
reservations, not a measured cost or authorization to rerun development on GPU.

AUTO source/Studio changes are not deployed. Existing v1 cloud launcher remains
bound to its v1 protocol and must not be used to label a run as v2. Before AG5.5,
owner scientific review, approval of v2 methodology/cohort/compute, and an
explicitly version-bound v2 cloud batch adapter are prerequisites. No deployment,
cloud execution, TEST release or LLM call is authorized by this proposal.
