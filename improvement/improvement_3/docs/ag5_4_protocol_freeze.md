# AG5.4 policy and evaluation protocol proposal v1

Date: 2026-12-14. Status: **IMPLEMENTED_OFFLINE / OWNER_APPROVAL_REQUIRED**.
This document and `configs/ag5_4_protocol.json` supersede conflicting prospective
AG5.0 choices, without changing historical records. Approval freezes their exact
SHA256 and the source/resource identities. No TEST release or AG5.5 execution is
authorized by the existence of these files.

AG5.1B and AG5.3B are COMPLETE. Improvement 2C is
CLOSED_WITH_INCONCLUSIVE_FINDINGS; no accepted learned selector exists.
AG5.2 is NOT_AUTHORIZED. S2/S4 are unavailable, never prefix substitutes.
There is no selector training, learned-selection contrast or feature-superiority
claim in this protocol. Existing AG5.1B provider/citation code is preserved.

## Questions, hypotheses and interpretation

RQ-A: How does bounded S3 incremental prefix execution change retrieval quality
and cost relative to S0's single prefix under identical maximum CE allowances?
Primary endpoint: paired query macro nDCG@10 difference, S3 minus S0, separately
for SciFact and FiQA at caps 20, 50 and 100 in the cold CE-cache condition.
Six two-sided null hypotheses are difference=0; alternatives allow either sign.
No noninferiority margin or quality-preservation claim is registered. No effect,
power or statistical significance follows from operational smoke tests.

RQ-B: At matched realized logical CE counts, what remains attributable to the
incremental execution path rather than the size of the scored prefix? Replay
S0 once with K equal to that query's S3 realized L, same original pool and cache
condition. This is a **conditional computational ablation**, not an independent
deployable stopping policy or a replacement primary comparison. Failed,
unsupported-K or uncertain S3 trials remain in primary rates; matched/unmatched
counts accompany the replay subset. No post-hoc cost binning. L equality alone
does not imply equal attempted pairs, latency, or money.

RQ-C: What is the trade-off relative to S1 scoring all 100 candidates? S1 is an
unmatched-cost reference, not a quality oracle. Report paired descriptive quality
and cost differences with S0/S3. Below 100 available candidates or allowance,
S1 is infeasible, never silently partial. Warm/cold and domain effects are
secondary descriptive results, not additional unadjusted confirmatory claims.

The accepted observable evidence assessor has `minimum_coverage=null`, which
returns UNKNOWN for usable text. Freeze that behavior rather than selecting a
threshold using TEST. It is neither a calibrated correctness predictor nor a
semantic verifier. In ordinary N=100 successful trials S3 will consequently
expand until its cap, making this a bounded orchestration/prefix-depth study,
not evidence of adaptive early-stop savings. A new assessor requires a separate
protocol and authorized development work before any later confirmatory use.

## Populations and split governance

Use only existing immutable SciFact and FiQA split declarations. No fitting,
calibration, or target-domain adaptation. Corpus admission does not authorize
query access. No historical evaluation-query CE score cache enters the worker.
Queries and qrels remain unopened in AG5.4.

After protocol approval, the owner/custodian releases an exact cohort manifest
and separately approves each bounded batch: dataset, split, exact input path,
SHA256, query IDs/order, count, positive-qrel policy, and source/resource/protocol
hashes. The primary population is all eligible queries in the existing frozen
TEST split; use no outcome-based subsampling. If budget prevents completion,
label incomplete and do not generalize the evaluated prefix to the full cohort.
Queries without positive relevance must be excluded by the custodian's declared
eligibility rule before execution, with counts; missing/corrupt qrels stop the
evaluator. No TEST query is reassigned to development. Counts and achievable
precision remain unknown until authorized cohort release; do not invent power.

The release receipt is an explicit audit control, not a cryptographic owner
identity service. Editing a status string is not approval. `authorize()` checks
the separate receipt before reading/hashing the named input. TEST additionally
requires `frozen_test_release=true`. Owner-approved development cohorts use the
same controls and are never pooled with TEST, synthetic or operational results.
Input JSON has exactly `cases` (query_id/query only) and `qrels` (ID -> doc ->
nonnegative linear relevance). Only cases cross into the cloud worker; qrels
stay in the isolated local evaluator, never runtime policy/LLM input.

## Strategies and frozen engineering settings

- Same BM25 Top-100 and Dense Top-100, RRF k=60, candidate N=100, verified corpus
  order, model revision, preprocessing, embeddings and tiered ranking as AG5.3B.
- K=10 preserves the deployed service setting, explicitly replacing historical
  proposed K=20. S0 selects the first 10 RRF candidates once at every common cap.
- S3 admits disjoint 10-document prefixes up to logical/attempt caps 20,50,100,
  at most 10 selection rounds, 24 policy actions, one retrieval (no rewrite).
  Existing evidence-sufficient, budget, exhaustion, error and deadline stops
  remain effective. Skip, full fallback, retries and learned controller disabled.
- S1 scores all 100 once with caps 100. Context top-10; CE-scored documents first
  by descending CE score, original rank then ID; unscored tail retains RRF order.
- Cooperative engine deadline 120 s; no hard-cancellation claim. Per-request
  GPU CE batches <=8, query embedding batch=1, FP32, TF32 off, concurrency=1.
  GPU owner resources T4, 2 CPU cores, 8 GiB; single active corpus.
- This is a separate benchmark configuration; it does not alter Studio's current
  five-round service defaults or AG5.1B generation limits.
- External generation, query reformulation, tools and external LLM assessment
  remain disabled. No retrieval, feature extraction or reranking algorithm tuning.

## Assignment, cache and numerical controls

One measured repetition per query/arm/cache condition. Sort query IDs; use seed
5401 to shuffle the seven non-replay arms within each query/condition. Replays
follow their S3 dependencies and are labeled accordingly. Cold then warm is fixed
and disclosed, not interpreted as a randomized cache causal effect. Run datasets
sequentially, with no co-resident index assumption. Freeze this order before TEST.

Cold means a fresh arm/query owned CE pair cache with no research/shared scores.
Warm means a fresh cache, one identical arm/query seed run, then one measured
repeat. Record seed usage separately, including seed errors/uncertain charges;
never call warm work free. Models/indexes stay loaded within a batch. Process
cold initialization is a separate batch-level measure. Cache hits still consume
logical CE allowance. Warm seed costs and lifecycle admission probes are outside
measured-request cost and must also be disclosed in total job usage.

GPU outputs are not claimed bitwise equal to CPU. Preserve pinned weights,
tokenizer, length, normalization and float32 contract; record package/CUDA/GPU
versions, device and actual artifact hashes. CPU/GPU parity is NOT_VERIFIED and
results remain separate hardware cohorts. A future authorized paired numerical
check must report score tolerance, max errors and ranking/tie disagreements;
it cannot retrofit benchmark policy decisions. No CPU baseline inference here.

## Endpoints, accounting and failures

Use `src/evaluation/retrieval_metrics.py`: nDCG@10 uses linear graded gain and
log2(rank+1); Recall@10 uses distinct positive-relevance hits/all positive docs;
MRR@10 is the reciprocal first positive rank through 10. Evaluate terminal
available ranking even on abstention; unavailable ranking scores zero in the
assigned population. Also disclose observed-ranking-only sensitivity summaries.
Missing qrels are evaluator integrity failures, not quality zero.

Record L logical pairs (including hits), U unique pair keys, A newly attempted
pairs (including uncertain), successful/uncertain pairs and H hits; totals and
macro distributions with missing counts. Report logical reranking ratio L/100,
compression 1-L/100 and H/L for L>0, separately from A/100. Matched replay checks
L equality, never presumes physical equality. Preserve conservative pre-dispatch
charges and no refund after an uncertain model call.

Report retrieval, reranker, selector, policy, evidence and engine-end-to-end
P50/P95 (linear quantile interpolation) with n/missing. Engine elapsed begins
immediately before `AgentEngine.run` and ends on returned trace/result; it excludes
warm seed, checkpoint fsync/Volume commits, network, initialization and final
serialization. It is **not** the normal API service end-to-end timer or per-query
HTTP client latency. Whole batch client elapsed and billed-container elapsed are
separate scopes. Per-query transport latency is unavailable in this batch runner;
do not fill it with engine timings. Explicitly report missing timers as null.

Batch records include host peak/current RSS, available RAM, GPU peak allocation/
reservation, device, model devices and inference totals. Estimate compute using
frozen per-second rates; label estimates separately from invoice charges and
unknown billing. Setup, probes, warm seed, commits, scale-down tail and image
builds are not hidden in per-request estimates. Record timeout, error, unavailable,
abstention, trace-incomplete and cap-violation counts/evaluable denominator, with
unknown accounting counts. Cooperative overruns are separately reported.

Started and completed records are fsynced/committed. An interrupted/uncertain
dispatch halts, with no automatic retry. Resume skips completed trials with exact
identity; an unknown dispatch requires owner reconciliation and remains unknown,
not reset or overwritten. Fresh approved continuation receipts authorize only
remaining work under another bounded budget. No best-of runs or failure removal.

## Paired inference and multiplicity

Macro query means per dataset. Use paired query-level bootstrap, seed 5401,
10,000 resamples, percentile 95% CIs for differences. Keep each query's arms
together; any later approved repetitions must first be averaged within query.
No pooling datasets as paired observations. Small-n/degenerate intervals are
disclosed, not evidence of precision or normality.

Six primary cold-cache nDCG contrasts form one Holm family (two datasets x three
caps). Compute two-sided paired sign-randomization p-values with 10,000 draws and
+1 correction, Holm-adjusted including unavailable family slots. CIs are
pointwise, not simultaneous. Recall/MRR, physical pairs, latency, warm results and
matched replay are descriptive secondary endpoints; do not select a winning cap
and call its uncorrected p-value confirmatory. No significance claim is possible
from synthetic fixture tests.

The sign-randomization test assumes within-query arm-label exchangeability under
the null (equivalently symmetric paired differences for this fixed-system
comparison); it is not justified by random query ordering alone. Report that
assumption and retain descriptive intervals if it is scientifically untenable.

## Answer generation is a separate protocol

This protocol evaluates retrieval and orchestration only. All generated answer,
semantic faithfulness, claim-level citation support and correctness endpoints
are unavailable. Future answer evaluation requires separate provider-call and
spend authorization, fixed rubric/references, blinded raters and adjudication.
Valid citation IDs/spans establish structural grounding, not correctness. Do not
use the generator or the provisional assessor as its own sole judge.

## Approval and execution gates

Before AG5.5: owner approves this exact protocol/config/source proposal; lifecycle
deployment change and small live check need separate compute authorization;
custodian releases split/cohort hashes; owner approves a fresh bounded batch
receipt with current billing balance. No execution is implied by preparation.
See `ag5_4_execution.md` for commands and receipt fields. Changing policy after
outcomes requires a new version and new study, never post-hoc tuning.
