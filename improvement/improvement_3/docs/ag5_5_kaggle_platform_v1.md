# AG5.5 versioned execution-platform amendment v1

2026-12-15,Asia/Saigon. **OWNER_APPROVAL_REQUIRED. No private TEST transfer or
GPU execution is authorized by preparing this amendment.** Frozen research
protocol `ag5.5-closure-proposal-v1` remains byte-identical; this is a platform
amendment,not a new research phase or policy proposal.

Configuration:`../configs/ag5_5_kaggle_platform_v1.json`.
Research protocol SHA256:
`1089717aed19b84bc089bccd32729f16421b49d97d618973faefa020c06ebe77`.
Verified300-query cohort SHA256:
`54f41afea9e4d8d84a4f046483eaf05c68f3101ecd63def35ffbcf2289116c6b`.
Ordered eligible-ID hash:
`baa4c5ec793edbb5173815db5afbca79aca7f32c9498be84b4de3363f7e82d71`.
300 eligible,339 qrels,zero exclusions. Sources remain those verified by the
custodian metadata procedure. The query source includes1109 total records;
only the frozen300 are eligible for later authorized transfer.

## Established research decisions, preserved

All fifteen arms/cache,S0/S1/S3 definitions,AUTO Pool-aware/Stability-only rules,
threshold0.17647058823529413,prefix ranking/tie semantics,caps20/50/100,fixed
grid10/20/30/50/100,one retrieval,blocks10,10 rounds,24 actions,120s engine,
FP32,no TF32,CE batch8,cache isolation,warm seeds,metrics,bootstrap/permutation
procedures,Holm families and missingness rules remain unchanged. Both AUTO modes
remain experimental; negative development findings remain. S2/S4 unavailable,
AG5.2 unauthorized,FiQA separately gated. No historical outcomes enter execution.

## Platform change requiring owner approval

-Full benchmark moves from paid Modal jobs to private free-tier Kaggle GPU.
  Modal remains solely the application and separately approved minimal live checks.
  No Modal benchmark command should be used for this campaign after approval.
-Use one visible Tesla T4. If Kaggle assigns T4x2, set CUDA_VISIBLE_DEVICES=0
  before importing torch; no distributed execution or silent GPU substitution.
-Use the exact numeric software profile observed in the successful AG5.3B Kaggle
  output:Python3.13,NumPy2.1.3,torch2.11.0+cu130,ST5.7.0,transformers5.20.2,
  tokenizers0.23.3. Rank-BM25 source0.2.2 is bundled with its license/metadata.
  Pin dense/CE revisions1110a243fdf4706b3f48f1d95db1a4f5529b4d41 and
  233902d25c440f23af6f7d6e94d2946bac0bee0a and every packaged model file.
  Missing/mismatched software or hardware stops before query loading. No automatic
  pip upgrades,model downloads or repair. Other required preinstalled imports and
  all measured versions are recorded in the execution environment manifest.
-Kaggle's host CPU/RAM allocation differs from Modal's2-core/8GiB allocation.
  Keep torch threads2 and original memory gates/batches; record actual host RAM,
  peak RSS,CUDA runtime,VRAM and package versions. Do not claim allocation equality
  or bitwise/numerical equivalence with Modal. Compatible checkpoint continuation
  requires the same recorded environment identity. An environment change needs
  owner review/amendment,not automatic acceptance.
-Stage/engine latencies are **Kaggle GPU measurements**,never Modal production
  latency. Initialization/session time is recorded separately. No transfer/startup
  time is relabeled as engine latency. GPU synchronization remains in the existing
  guarded inference wrapper. Cold CE cache does not mean cold models/container.
-Keep the existing <=10-query,<=1200s batch settings. One approved session is
  <=3 named batch indices and<=3600s from before owner/model initialization.
  Bootstrap/verification overhead is additional notebook wall time. Quota and
  session availability are checked manually in the owner's Kaggle dashboard.
  No automatic session restart or quota extension. Initialization can cause a
  clean partial third batch; continue only with a new approved session receipt.
-The factory initializes original CPU BM25 once per Kaggle owner and hydrates the
  existing dense cache. No corpus embedding generation. No separate full resource
  audit or repeated operational suite/admission queries is added to the benchmark.

The inherited15x2 schedule remains9000 measured trials +4500 seeds =13500 engine
executions. Successful cap-exhausted work is<=492000 new CE attempts before any
optional separately approved operational probes; measured logical work<=492000,
including seeds<=738000. This wrapper adds no admission query; therefore there
are13500 query embeddings. This changes operational overhead only,not research
arms. Thirty initial batches require at least ten <=3-batch sessions,possibly more
for clean continuations. Worst-case1200s/batch is10 GPU hours plus bootstrap and
initialization overhead; this is a bound/estimate,not measured throughput.

## Privacy, authorization and cost

Base resource ZIP/notebook contains no TEST queries or TEST IDs. The cohort/ID
hashes are included as commitments. Qrels remain local. Only an explicit fresh
`private_transfer` receipt may create the separate300-case private query ZIP.
It is bound to source/cohort/protocol/amendment/input hashes,private dataset and
notebook,Internet OFF,no LLM,FiQA excluded. Query source hashes are rechecked and
exact original text/order retained; no qrels or extra queries are exported.

Each GPU session requires a fresh<=1h owner receipt naming exact batch indices,
cases digest,source/input/protocol/amendment/cohort identities and quota/time scope.
Private dataset/notebook state and Internet OFF are owner attestations plus a
runtime socket guard,not claims that offline code can authenticate Kaggle sharing.
Output import/local qrel evaluation requires another explicit owner permission.
These are audit controls,not cryptographic owner identity. Editing a status flag
alone is not approval. All templates start unapproved.

Kaggle benchmark cash compute estimate is$0 if free quota is available; availability
and quota are not guaranteed. Do not purchase compute or silently fall back to
Modal. Estimated Modal benchmark spend becomes$0. Existing proposed Modal-only
allowances remain$0.15 deployment/minimal live plus up to$2 overhead:<=**$2.15**,
subject to separate fresh approval/current credits. This does not authorize spend
or change billing limits. Last owner-confirmed credits:$22.65; actual billed cost
is not inferred from engine time or logical pairs. FiQA has no allocation.

## Reproducible execution/export contract

The same AgentEngine,EngineWorker,run_batch,FinalTrial and aggregate_final are
used. The only worker extension is optional full-trace capture; default behavior,
selection,scoring,budgeting and stopping are unchanged. Input closure is statically
allowlisted. Resources reuse checksum-verified AG5.3B transfer files,restricted to
SciFact and the two pinned models. No credentials,pickles,selector artifacts,
historical TEST predictions or performance files enter the ZIP.

Durable trial start/completion ledgers are preserved across sessions. A clean
checkpoint skips already completed keys. Unknown trial/session or owner lock
blocks automatic retry and requires owner reconciliation; never delete a lock or
ledger to resume. Output ZIPs contain checkpoint metadata,rankings,CE ledgers,
stage timings,full sanitized traces and session hardware/peak memory,not raw
query text,qrels,model files or corpus passages. Download and keep every session
export/checksum. Each cumulative checkpoint contains all earlier completed trials.

Local import verifies trusted archive hash,sidecar,every member hash,size and
path,source/input/cohort/environment identity,trial uniqueness,coverage,document
IDs,trace hashes/semantics and accounting. Unknown work blocks evaluation. Clean
partial imports remain INCOMPLETE. Full status requires all9000 trial keys.
It reads verified local qrels only after local-evaluation approval and a1.5GiB
available-RAM gate. Full traces stream one at a time; raw ledgers remain private,
compact records feed the existing aggregator. Failed trials remain represented.

Complete local import produces a private evaluation plus a **pending-owner-review
aggregate catalog candidate** for Experiments:quality/cost frontier,strategy and
CE reduction,P50/P95,stopping analysis and feature ablation/statistics. No query
text,query/document IDs,qrels or raw traces enter that candidate. It is not
automatically admitted to the public app; existing approved-catalog safeguards
remain. No fabricated benchmark results are produced during preparation.

Official platform references:
[private datasets](https://www.kaggle.com/docs/datasets),
[notebooks/offline dependencies](https://www.kaggle.com/docs/notebooks),
[GPU quota controls](https://www.kaggle.com/docs/efficient-gpu-usage).
