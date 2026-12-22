## AG5.4 amendment ? 2026-12-14

AG5.4 implementation and fixture validation are authorized. The final methodology
is proposed in [AG5.4 protocol freeze](ag5_4_protocol_freeze.md), with a hash-bound
configuration and [execution instructions](ag5_4_execution.md). Owner approval is
still required before frozen TEST release or AG5.5. AG5.2 is NOT_AUTHORIZED;
S2/S4 remain unavailable following the closed inconclusive Improvement 2C work.
AG5.1B and AG5.3B remain COMPLETE. Historical plans below are preserved.
Cloud lifecycle source is implemented; deployment/live validation remains a
separate cost-authorized step. External generation stays disabled.

---

# AG5 final RQ6 system evaluation protocol

## Current-status amendment ? AG5-AMENDMENT-2026-12-14

- **AG5.1B: COMPLETE**, as recorded by the authorized fictional Groq recovery.
- **AG5.2: DEFERRED_PENDING_IMPROVEMENT_2C**. S2/S4 remain unavailable until an
  accepted genuine learned-selector artifact passes the existing admission gates.
- **AG5.3A** implements corpus-only inventory, lazy factories and registration;
  **AG5.3B** real resource admission/probes remain separately authorized work.

See [AG5.3A implementation and amendment](ag5_3a_resource_registration.md).
The original objectives and historical planning decisions below are preserved;
planning-era pending statuses and Improvement 2B handoff references do not override
this amendment. No independent Improvement 2C worktree is accessed or modified.


AG5.0 planning only, 2026-12-11 (Asia/Saigon). Refines the existing
[AG1 protocol](evaluation_protocol.md), preserving its RQ6, ranking rule and split
boundaries. No benchmark access, execution, threshold choice or research result is
authorized here. All numerical design choices marked proposed must be approved
and frozen in AG5.4 before evaluation; outcomes may favor any arm or be inconclusive.

## Arms, estimands and cost controls

S0: one hybrid retrieval and one Fixed Prefix-K pass. S1: one full rerank of all
100 candidates. S2: one genuine frozen learned selection at S0's fixed K. S3:
bounded agentic Prefix-K. S4: the same bounded loop using S2's frozen scorer.
Use the same evidence gate, final tiered ranking, context top-10, generation
model/prompt/language/safety checks in every arm. S0–S2 answer or abstain after
their fixed pass; they do not receive a weaker gate to increase answer coverage.

- S2 versus S0 estimates candidate-level selection at fixed K and the same pool.
- S3 versus S0 estimates orchestration with the prefix family unchanged.
- S4 versus S2 estimates additional orchestration with the scorer unchanged.
- S4 versus S0 estimates the total integrated system difference, without assigning
  that difference to a single mechanism.
- S4 versus S3 is a useful secondary selector-within-orchestration contrast.
- S1 is the full-reranking quality/cost reference, not an oracle or guaranteed
  upper bound on retrieval/answer quality.

AG1 proposed K=20, whereas the current service default is K=10. AG5.4 must choose
one explicitly; proposed primary K=20 preserves AG1's design and is not a change
made in AG5.0. Freeze any secondary grid before outcomes are observed. Equal
maximum logical/attempt caps, deadlines and retrieval/round caps enable a bounded
system comparison but do not match realized work. S1 requires allowance for 100;
below that, report infeasible rather than calling partial reranking S1.

For S2/S0, cold one-pass K with identical successful dispatch counts can match CE
work while selector overhead still differs. Include all assigned query failures;
do not post-select successful/cost-matched cases. For agentic arms report paired
quality/cost differences and cohort-specific Pareto points under common caps.
If a cost-matched analysis is desired, preregister a fixed schedule/K replay with
identical pools and actions, or a development-selected budget sweep/interpolation
rule, before TEST access. A replay is a conditional ablation, not the full policy.
No post-hoc binning on realized costs or equal-cap claim substitutes for matching
CE attempts, total latency or monetary cost. A learned budget controller is a
separate ablation and must not confound the primary fixed-controller comparisons.

## Frozen populations, execution and uncertainty

Freeze corpus/model/preprocessing hashes, BM25/dense Top-100, RRF k=60, N=100,
K/controller, policy/assessor thresholds, retry plans, fallback/skip capabilities,
generator/context/decoding/language, software/source/config, hardware, worker count,
concurrency, cache condition and evaluation implementation. Query IDs/split/cohort
digests and original-intent relevance identity accompany every result. With a
retrieval rewrite, assess final ranking against original-intent qrels; never
replace the target with a more convenient rewritten-query target.

Keep training, explicitly authorized development/calibration and locked TEST
partitions distinct. SciFact TEST cannot become development; no FiQA fitting or
calibration. Teammate frozen test results may document an artifact but cannot tune
this system's policy. Qrels/references enter only the later isolated evaluator,
never runtime features, evidence gates, query rewrites or prompts. Do not combine
synthetic, development, live, pilot and benchmark rows. A resource registration is
not permission to read benchmark queries. Unavailable S2/S4 cells remain missing
capabilities, not prefix substitutes or zero-quality model evaluations.

Assign the same predeclared eligible queries to all feasible arms, retaining an
external run ledger including pre-admission rejects and missing traces. Record
attempted, rejected, admitted, durably completed, failed, timed-out, abstained and
answered counts separately. No silent rerun of failures; retries within a request
count as policy work, while any repeated trial is a separately labeled replicate.
Freeze repetition count and balanced/randomized run order on development data.

Primary retrieval endpoint proposed: macro nDCG@10 difference by dataset. Primary
cost endpoint proposed: mean actual CE attempts/query, with logical pairs and
end-to-end latency alongside it. Freeze primary contrasts, meaningful quality-loss
margin if claiming preservation, sample size/power feasibility, seeds and
multiplicity rule before TEST. Proposed family: the four requested S2/S0, S3/S0,
S4/S2, S4/S0 contrasts with Holm adjustment for confirmatory tests. Use the
existing paired-query bootstrap with 10,000 draws for confidence intervals only
after these decisions; cluster repeated trials by query and preserve arm pairing.
Report per-dataset effects, intervals, n and raw distributions. A descriptive
macro average across datasets must be labeled and must not hide domain differences.
No significance, power or noninferiority result is established by this plan.

## Metric definitions and missingness

Report each aggregate with population/cohort, numerator or summed quantity,
denominator, observed n, missing n, units and definition/version. Query means are
macro means; totals and ratios of totals are separately labeled. Undefined
denominators yield null, never zero. Failures do not disappear from overall rates.

**Retrieval quality.** Reuse `src/evaluation/retrieval_metrics.py`: nDCG@10 uses
linear graded gain divided by log2(rank+1) and ideal top-10 relevance gain;
Recall@10 is distinct positive-relevance documents in top-10 divided by all known
positive-relevance documents; MRR@10 is reciprocal rank of the first positive in
top-10, otherwise zero. Report MRR as explicitly truncated MRR@10 for continuity;
full-ranking MRR, if approved, is a separately named metric. Freeze positive
relevance mapping. Existing helper returns zero when no positive qrels/IDCG exist;
report that count and predeclare whether such queries are eligible, rather than
silently changing the population after evaluation.

Evaluate the terminal available ranking, including when answer generation
abstains. Empty rankings and requests with no obtainable ranking receive zero in
the assigned-population effectiveness endpoint; disclose missing-ranking causes
and also give observed-ranking-only results. A missing/corrupt qrel reference is
an evaluator integrity error requiring a visible incomplete run, not a zero score.
No qrels are read to prepare this document.

**CE and selection cost.** Per request, L is cumulative logical admitted/scored
pair work including compatible hits; U is unique compatible pair keys; A is newly
dispatched CE pair attempts, including uncertain attempts; H is served cache hits.
Keep successful and uncertain pair counts separate. Report mean and total L/U/A/H,
and compression `1 - L/100` only for the declared N=100 reference, allowing negative
values for multi-retrieval work. H/L is the cache-hit rate for L>0; give both mean
per-query rates and total H/total L with their valid counts. Do not assume A=L-H
under every failure path; reconcile against the actual ledger invariants and
explain discrepancies. Cache namespace includes query/document/model/preprocessing
identity. Rewrites create different pair keys. Selector overhead includes feature
projection/preprocessing, inference, sorting and eligibility checks; existing
selector timing alone may not include feature extraction, so measure scopes
separately. Do not double-count nested stages.

**Latency.** Measure client end-to-end monotonic elapsed time from submission to
validated response/error; include admission rejection and any actual waiting.
Also report backend service time, setup/model/index preload, retrieval, feature
extraction, selector, policy, CE, assessment, generation and persistence with
explicit timer boundaries. AG4 backend `end_to_end` excludes final metrics commit,
serialization and transport; it must not be relabeled as full client latency.
Report P50/P95 using sorted-sample linear interpolation at `(n-1)*p`, observed n,
missing n and small-sample limitations. Show all attempted-request observed times
and completed/answered-only subsets separately. Timeouts are censored terminal
observations, not evidence that inference finished at the timeout. No unmeasured
stage is zero, and overlapping timers must not be summed into a fabricated total.

**Behavior and constraints.** Selection rounds count admitted selection actions;
retry means retrieval_iterations>1, not a transport retry. Full fallback means an
executed `FULL_FALLBACK` selection, not any abstention. Report per-request mean
rounds and fraction with retry/fallback, over admitted requests, and over assigned
attempts with reject counts shown. Abstention rate counts terminal `abstained`;
error rate counts failed/timed-out requests plus separately identified rejects in
the all-attempt population. Report overlap conventions rather than summing
incompatible rates. Answer coverage is answered/assigned attempts and
answered/admitted. Budget violations include logical/attempt caps, iteration,
round/action limits and token/spend caps when implemented. Report each category
as count/evaluable n plus missing n; zero violations requires complete relevant
accounting. Deadline overrun/cancellation is a separate observable, not proof that
cooperative timeouts enforce hard runtime limits. L/cap utilization is null at
zero cap; report zero-work/zero-cap behavior separately. Attempt-cap utilization
is separately defined A/attempt_cap.

**Answer quality and citation support.** Freeze rubric, reference availability,
language, rater count, blinding and adjudication before the run. Proposed pilot
rubric: correctness 0/0.5/1 for incorrect/partially correct/correct against an
authorized reference or expert judgment; do not manufacture references from
retrieval qrels. Report mean correctness over assigned answer tasks with
unanswered tasks scored zero for overall answer success, and answered-only mean
with n. Faithfulness is supported factual claims/all factual claims in answers;
citation support is supported claim-citation links/all assessed links; citation
coverage is factual claims with a supporting citation/all factual claims. Citation
ID validity is valid distinct cited IDs/all distinct cited IDs. A syntactically
valid ID is not evidence that its passage supports a claim. Unsupported,
contradictory and unassessable links are separately labeled; unassessable support
counts as not demonstrated in the conservative score with its count disclosed.
No answer or no factual claims yields N/A for faithfulness/support ratios, not
perfect support. Give macro per-answer scores and micro claim/link ratios, rater
agreement and adjudicated results; do not use the generator as its own sole judge.
If task references are unavailable, correctness is unavailable for that population.

**LLM usage and money.** Sum known input/output/cached/billed tokens and calls per
request, including every generator/rewrite/assessor call if separately enabled.
An intentional no-dispatch request has zero calls/tokens; a dispatched request with
missing provider usage has null token cost, not zero. Record attempted/failed calls
and possible remote charges after timeout. Calculate currency cost as sum of
billable units times the frozen applicable price schedule, including billing
categories; report price/version/date, usage coverage and unknown-cost counts.
Separate reservations/upper bounds, computed estimates and invoice-reconciled
charges. CE pairs, latency, token costs and monetary spend are distinct axes.

## Cold and warm conditions

Use separate owned stores/cache namespaces per arm, with identical predeclared
starting conditions. Cold pair-cache runs disable shared hits or start with empty
owned caches without deleting scientific caches. Warm runs follow a frozen seed
workload and repetition schedule within each arm; report both seed cost and
measured reuse, and avoid one arm warming another. A matched compatible snapshot
ablation can be separate. Do not pool cold and warm observations. Model/index
preloaded versus process-cold startup is another independent label; pair reuse
does not prove model warmth. Record hardware, batch size, concurrency, warm-up
and query order. No best-of repetitions or dropping slow failures.

## Three practical scenarios and exploratory pilot

Use permitted non-benchmark authored tasks and evidence, fixed before execution.
Capture requested/effective strategy, evidence verdict, selected IDs, budget
ledger, actions, terminal reason, answer/citations and scoped timings for each.
Compare the observed trajectory with the task rubric; do not force a learned win.

1. Straightforward sufficient evidence: an explicitly supported fact with little
   ambiguity. Observe whether a single admitted pass suffices, whether any extra
   work is justified and whether the answer/citations are supported. Failure:
   unsupported claim, unnecessary loop, invalid citation or missing terminal record.
2. Complex incremental selection: a multi-constraint task with relevant evidence
   distributed among distractors and enough allowance for more than one round.
   Observe initial insufficiency, new eligible selections, changed coverage and
   stop behavior. Success is correct bounded behavior and a supported answer when
   attainable, otherwise a justified abstention; neither extra rounds nor learned
   quality improvement is mandatory. Test S2/S4 only with genuine admitted models.
   Failure: duplicate/foreign IDs, shrinking-pool feature drift, reused incompatible
   scores, unaccounted work or answers unsupported by the final evidence.
3. Insufficient evidence or binding allowance: include an unsupported question
   and a predeclared constrained-budget variant. Observe explicit abstention/no
   provider call when support is insufficient, and distinct authorized retry only
   if affordable/enabled. Failure: cap overrun, identical retry loop, invented
   answer or treating provider failure as evidence insufficiency.

Add controlled failure-injection checks for citation rejection, provider timeout,
cache mismatch and missing trace durability during implementation, separately
from scenario outcome measurements. These are functional evidence, not benchmark
quality measurements. Use zero constraint violations and reconciled terminal
records as engineering acceptance; answer-quality expectations come from each
authored task's rubric.

Proposed user pilot: 5–8 consenting target users, three tasks each, short neutral
orientation, no personal/secret inputs, anonymous IDs and permission for retained
feedback. Final recruitment/consent/retention and task texts require owner approval.
Counterbalance task order; if comparing interfaces, predeclare assignment and
counterbalance it rather than adding a new UI now. Ask participants to submit a
task, judge evidence/answer usefulness, locate selected candidates, explain an
agent action/stop reason and identify an abstention or budget limit. Record
unassisted completion (rubric-defined goal achieved), assisted completion/failure,
time to completion, errors/help requests, and accuracy of selection/decision
explanations. Collect 1–5 ease/usefulness/interpretability ratings plus anchors,
open feedback and concrete confusion points. Report task-level counts, medians,
rating distributions and anonymized themes; label missing responses and learning
effects. Do not call ad-hoc ratings a validated SUS score. Small convenience
sampling and repeated tasks do not support population-level or causal claims.
Functional scenario success and exploratory usability feedback remain separate
from paired benchmark RQ6 evidence.

## Research dashboard artifact contract

AG5.8 admits only reviewed immutable aggregates into the existing read-only
catalog; no arbitrary path loader, automatic discovery or frontend modification
is planned in AG5.0. Existing schema fields are `id`, `dataset`, `split`,
`sample_count`, `method`, `budget`, `comparison_cohort_id`, `hardware`,
`execution_regime`, `cost_unit`, `cost_definition`, `models`, `quality`, `cost`,
`budget_utilization`, `provenance` and `frontier`. Provenance contains artifact ID,
SHA-256, source commit and approval_status=approved. Use exact metric keys expected
by the current components; validate mapping in AG5.8 before publishing records.

Each source manifest must additionally preserve query-cohort digest, protocol and
config hash, corpus/feature/selector/controller/generator identity, cache starting
condition, timer scope, observed/missing counts, error/abstention populations,
K/cap versus realized cost definition, units, seeds/repetitions and approval owner.
Existing UI models do not represent every one of these details; keep a linked
reviewed provenance manifest and isolate cohorts, or block unsupported mappings
pending an explicit later schema change. Do not discard identity to make a chart.

- V09 Quality–Cost Pareto: use comparable cohort points with finite quality and
  chosen cost definition/unit, maximize quality/minimize cost, strict dominance,
  ties preserved. Freeze frontier flags per cost axis; no mixing CE and money or
  dataset/split/cache/hardware cohorts. Null points are unavailable, not zero.
- V10 Retrieval Quality Comparison: same query cohort/metric gain/cutoff, with
  sample/missing counts and explicit arm/config IDs; no unlabeled live quality.
- V11 Benchmark Latency Comparison: P50/P95 and observed n for identical hardware,
  concurrency, timer boundaries and cache/setup regime. Means cannot stand in for
  quantiles; cold and warm series remain distinct.
- V12 Cross-domain Comparison: separately labeled SciFact and FiQA datasets/splits
  with the same frozen SciFact-trained artifact and no target adaptation. Match
  metric definitions, report per-domain cohorts, and do not treat domain means as
  query-paired observations or infer transfer success from missing CS5 evidence.
- V13 Budget Utilization: declared logical/attempt cap and observed numerator,
  mean-of-ratios versus ratio-of-totals definition, zero-cap/missing counts and
  violation counts; equal utilization is not equal realized computation.

Keep CS4/CS5 offline artifacts, RQ6 system aggregates and live operational history
as different provenance populations. Admission checks reject wrong hashes,
unapproved results, incompatible units, nonfinite values and mixed cohorts. Verify
populated charts against approved aggregates in future AG5.8; current empty
states remain until real data are available. No synthetic measurements fill gaps.
