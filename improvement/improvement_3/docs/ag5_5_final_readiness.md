# AG5.4B closure and final AG5.5 execution proposal

2026-12-15. Technical implementation accepted by owner; policy development CLOSED.
**Protocol/cohort/compute approval pending; TEST LOCKED; no deployment authorized.**
This amendment supersedes v2's proposed primary AUTO family without rewriting
the v1/v2 documents, policy artifact or development findings. Configuration:
`../configs/ag5_5_execution.json`. It verifies predecessor byte hashes on load.

## Frozen decisions and interpretation

AUTO Pool-aware and AUTO Stability-only remain experimental execution modes.
S0, S1 and S3 are independent baselines. The median TRAIN Jaccard threshold
**0.17647058823529413** and `auto-top20-jaccard-stability-v1` policy are unchanged.
No further thresholds, selector training, validation-driven optimization or
Improvement 2 reopening. AG5.2 NOT_AUTHORIZED; S2/S4 unavailable. AG5.1B and
AG5.3B are preserved. No learned-selector superiority or candidate-feature
superiority claim is accepted.

Observed SciFact VALIDATION replay (162 queries, 2,430 policy trials) remains
development evidence, not independent TEST or physical inference measurement:

- Fixed Prefix-20: mean nDCG@10 .75434933, logical pairs 20.
- Stability-only cap50: .74228149 / 42.46913580 pairs; cap100:
  .74168060 / 47.22222222 pairs.
- Pool-aware cap50: .74159676 / 43.95061728 pairs; cap100:
  .74065528 / 56.54320988 pairs.
- Both AUTO modes at cap20 equal Fixed Prefix-20 in these means, with no saving.

Thus Fixed Prefix-20 and Stability-only empirically dominate Pool-aware at
caps50/100 on mean quality versus logical work. This is not a declaration of
statistical significance. Historical pointwise bootstrap intervals and negative
findings remain available; no post-hoc promotion rule is introduced.

## Four separate evaluation tracks

1. Technical feasibility: actual admissions, budget enforcement, cache ownership,
   failures, deadlines, trace consistency and zero external generation.
2. Static versus incremental: S0 prefix-K versus S3 at equal caps20/50/100.
   S1 full100 is an unmatched-cost reference, not a quality oracle.
3. Experimental AUTO quality/cost: compare both AUTO modes with the full fixed
   prefix frontier, S3 and S1. All AUTO comparisons are exploratory.
4. Candidate-pool feature ablation: frozen Pool-aware versus Stability-only,
   without threshold adjustment. A favorable outcome does not promote the policy.

Prioritize the **complete immutable eligible SciFact cohort**, not a favorable
subset. FiQA is a separate, subsequently approved bounded cross-domain cohort;
the SciFact threshold transfers unchanged with no accepted transfer claim.
Custodian must supply exact eligible IDs, counts, split, source/cohort digest,
exclusions established before evaluation and exact per-batch hashes. Do not infer
counts or construct batches by reading frozen TEST before release. Development,
synthetic and TEST results remain separate. No new development model reruns.

Fifteen arms per query/cache: S0 K=10,20,30,50,100; S1=100; S3, AUTO_STABILITY,
AUTO at caps20,50,100. Pool100, BM25/Dense100, RRF60; initial/expansion10 for
incremental modes; 10 selection rounds,24 actions,one retrieval,120s engine,
CE batch8,FP32,no TF32,T4/2 CPU/8GiB,concurrency1. S0 reranks its entire fixed
prefix in one selection; S1 requires100. S3 retains its original evidence-based
policy; it does not inherit AUTO's stability rule. Studio's existing stricter
service limits are disclosed and are not benchmark settings.

AUTO uses ordered consecutive Top-10 equality after fully successful rounds.
Pool-aware requires one stable transition at Jaccard >= threshold, otherwise two;
Stability-only always requires one. First round is not a transition. Missing or
invalid pool features disable Pool-aware early stopping. No rewrite/retry/skip/
full fallback/tools; affordability, attempted pairs, logical pairs, rounds,
actions, eligible candidates and deadline all still gate admission. UNKNOWN
evidence abstains; no relaxed assessor or correctness probability is introduced.

Equal-cap comparisons report both the allowance and realized logical work.
Matched-realized-L reconstructs the exact RRF prefix from each trial's recorded
pool order and its own finite CE scores, checks the terminal Top-10, includes
non-grid L, and records unavailable/failed cases. It is a conditional same-prefix
check, not an independently deployable policy or a second latency measurement.
There are zero extra model calls for this analysis.

Cold arm/query trials have isolated empty owned CE caches. Warm trials use a
fresh isolated adapter, one separately accounted identical seed, then one measured
repeat. Models and corpus indexes may already be resident: "cold cache" does not
mean a cold model/container. Do not silently warm one arm from another. Record
startup and owner initialization separately. Sequential corpus ownership remains.
Pin models, tokenizer/truncation, corpus/order, dtype and revisions through the
verified resource manifest. CPU and GPU are separate numerical regimes: report
score deviations and rank agreement on an approved development sample before
claiming interchangeability. No bitwise equivalence or unapproved tolerance is
assumed. Do not mix historical CPU replay with live GPU latency distributions.

Reuse existing **verified development replay outputs** rather than executing them
again. Historical CPU scores have an observed digest, incomplete truncation/
activation provenance and no established current-GPU equivalence. They are not
a verified final TEST cache. New TEST score replay is allowed only after separate
review of exact cohort/pool/order/model/preprocessing hashes and saved-rank parity;
the prepared cloud runner never silently imports such a cache. Compatible replay
can replace quality/counterfactual-work computations, not physical attempts,
warm-cache experiments, GPU latency or billing. Approve a revised reduced schedule
before substituting a new replay cohort. No unsupported replay-readiness claim.

Primary quality is macro linear-gain nDCG@10; secondary Recall@10,MRR@10.
Report logical/unique/attempted/successful/uncertain pairs, hits, L/100, depth,
remaining budget, strict-before-cap stops, cache ratios, retrieval/rerank/engine
P50/P95, initialization/client wall time, GPU/RAM, estimates, failures/timeouts/
abstentions and violations. Keep all assigned failures and missingness visible;
empty ranking scores zero, corrupt/missing qrels are integrity errors, incomplete
cohorts cannot support a complete-cohort claim. No generation-quality experiment
or external LLM request is included.

Paired query bootstrap:10,000 draws,seed5401,pointwise95% percentile intervals.
Static/incremental planned family: six cold nDCG contrasts (two datasets x three
caps), paired two-sided sign randomization with10,000 draws,+1 correction,Holm
alpha .05; missing contrasts retain family size. AUTO's12 cold contrasts against
Stability-only,S3,Fixed20 at50/100 across both datasets form a separate exploratory
Holm family. Warm,Recall/MRR,cost/frontier and ablations are descriptive; no
uncorrected significance or simultaneous-CI claim. Exchangeability assumptions,
single repetitions, deterministic reuse and CPU/GPU differences limit inference.
Technical acceptance requires no budget breach, coherent complete traces, no LLM
calls and transparent failed/uncertain work. **No AUTO scientific promotion,
noninferiority/equivalence margin or calibrated evidence criterion is approved.**

## Workload and compute reservation

For owner-attested counts Qs (SciFact), Qf (separately authorized FiQA), Q=Qs+Qf:
30 measured trials +15 warm seeds =45 engine executions/query; at successful
cap exhaustion,820 cold attempts +820 warm-seed attempts =1,640 new CE attempts/
query (measured warm repeats add zero attempts only when all scores are cached).
Measured logical work <=1,640Q; including warm seeds <=2,460Q. Logical work is
not physical work. Minimum batches B=ceil(Qs/10)+ceil(Qf/10); initialization adds
<=10 CE attempts and one authored query embedding/batch. Query embeddings45Q+B.
AUTO may stop earlier. Failures retain uncertain work, not assumed refunds.

Inherited planning rates, verified in the historical proposal on2026-12-14:
T4 .000150/s +2 CPU x .0000131/s +8GiB x .00000222/s = **.00019396 USD/s**.
These are not a fresh workspace price quote. At1200s active +60s tail the base
estimate is **$0.2443896**, reservation <=**$0.25/batch**. Active owner
initialization is included in this deadline; container startup/image builds,
storage,network,premiums and tax require a separately verified allowance H.
One minimal lifecycle/AUTO check reserves **$0.15** (600s at base rate estimates
$0.116376; includes tail, no guaranteed invoice ceiling).

**Total initial planning reservation = $0.25B + $0.15 + H.** Counts and H are not
approved; a numerical grand total would be invented. Owner supplies current
credits, enabled billing, verified combined rate and H before execution.
1200s throughput can require additional continuations: each needs a new approved
reservation, never an automatic extension. This is not guaranteed total cost.
No new compute has been authorized or consumed in this closure.

## Exact execution sequence after separate approvals

Run from `D:\NAM 4\pooladapt` in PowerShell. Use the existing environment; do not
install packages, download models or change global Modal profiles:

```powershell
$py = '.\.task-report-env\Scripts\python.exe'
$env:PYTHONPATH = '.;results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages;results/improvement_3/ag5/ag5_3b_modal/sdk'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $py -B -m improvement.improvement_3.evaluation.closure_plan --output results/improvement_3/ag5/ag5_4b/owner_templates
# Counts and overhead below must be supplied by the custodian/owner, not guessed.
& $py -B -m improvement.improvement_3.evaluation.final_protocol --scifact-queries $Qs --fiqa-queries $Qf --overhead-usd $H
```

Templates are deliberately UNAPPROVED. Owner completes fresh dated receipts;
source/protocol/resource hashes must still match. Regenerate into a new directory
after any code change. Keep credentials out of receipts. Do not hand-edit a
receipt to infer owner approval. Each target/cohort/compute release is independent.
If the supplied `ag5_4b/owner_templates` directory already exists, use its files
instead of rerunning the exclusive-create generator; regenerate into a new
directory when source identity changes.

1. Owner approves protocol and frozen policy closure; custodian attests exact
   cohorts. TEST stays locked until a matching explicit release receipt exists.
2. Owner separately approves one deployment, current credits/billing and overhead
   H, expected existing PoolAdapt app ID, and no active requests. Quiesce only
   PoolAdapt. The launcher verifies workspace/app/main, stops only that app's old
   writer and replaces it once; no resource uploads,volume deletion,token rotation
   or AI Tutor change. Existing resource/runtime volumes and proxy auth remain.

```powershell
& $py -B -m improvement.improvement_3.cloud.redeploy --receipt owner/deployment.json
```

3. After owner approves $0.15 live scope and verifies deployment, run exactly one
   readiness action plus AUTO/AUTO_STABILITY cap20 for the authored SciFact query
   "How do immune cells respond to inflammatory signals?". At most50 CE attempts
   (10 admission +20+20), three query embeddings,three POSTs,two trace GETs,zero LLM
   calls. Consume a ledger before dispatch. A timeout/error stops without retry.

```powershell
& $py -B -m improvement.improvement_3.cloud.live_validate --receipt owner/lifecycle.json --output results/improvement_3/ag5/ag5_4b/live_once
$env:POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED = '0'
& $py -B -m improvement.improvement_3.cloud.studio --port 3103
```

Open `http://127.0.0.1:3103/`. On a cold owner, explicitly initialize the chosen
corpus in Overview and wait for READY. Changing corpus evicts the previous owner;
never assume both resident. Each later initialization/query is billable and must
fit a current owner grant. The supplied startup keeps initialization disabled:
only after a separate interactive compute grant, set
`$env:POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED = '1'` before starting Studio.
Disable the flag when that grant ends. The one-shot live receipt does not grant
unlimited Studio initialization or query executions. No continuous
polling keeps containers alive. Default Playground AUTO requires corpus/query/
max inference budget only; mode switching and independent baselines remain.
Observe actual actions, features, stability, stop/evidence state and cost counters.

4. Stop interactive traffic, allow scale-to-zero and release the single owner
   before each benchmark job. Separate exact batch receipt: approved owner/time
   (<1h), targetmain/workspace/app,source/protocol/resource hashes,exact resolved
   input path+SHA,full-cohort-manifest SHA,exact query IDs,count<=10,split,TEST
   release,scientific protocol approval,AUTO exploratory flag,no generation,
   deadline<=1200s,reservation<=.25,current credits/enabled billing and rate.
   A FiQA receipt additionally needs `separate_fiqa_authorization=true`.
   Input JSON is exactly `{cases:[{query_id,query}],qrels:{query_id:{doc_id:gain}}}`;
   custodian prepares it only after cohort release. Qrels stay local.

```powershell
& $py -B -m improvement.improvement_3.evaluation.final_launch --receipt owner/scifact_batch_001.json
# Repeat only for separately approved remaining SciFact batches/continuations.
# FiQA is deferred until its separate bounded grant:
& $py -B -m improvement.improvement_3.evaluation.final_launch --receipt owner/fiqa_batch_001.json
& $py -B -m improvement.improvement_3.evaluation.final_merge --receipt owner/scifact_merge.json --output results/improvement_3/ag5/ag5_5_final/scifact_complete.json
```

Each cloud batch is version-bound to the image source and final configuration,
single-flight under the existing Linux owner lock,CPU/GPU bounded,zero automatic
retries. Durable start/completion and outer running markers prevent silent
redispatch after an unknown outcome. Completed trials resume only under exact
identities; unknown dispatch requires owner reconciliation, not ledger deletion.
Aggregation checks approved output hashes and rejects mixed/conflicting sources.
Complete execution is not scientific acceptance. Do not use the preserved v1
launcher to label an execution as the final protocol.

Deployment/live/TEST/AG5.5 commands above are **prepared, not executed**.
