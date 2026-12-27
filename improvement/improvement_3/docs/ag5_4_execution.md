# AG5.4 lifecycle and future AG5.5 execution

## Studio startup and cold corpus admission

From PowerShell in `D:\NAM 4\pooladapt`, use the existing protected connection
file and native Python launcher (no execution-policy change or credential output):

```powershell
$env:PYTHONPATH='.;results/improvement_3/ag5/ag5_3b_modal/sdk;results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE='1'
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.cloud.studio --port 3103
```

If port 3103 is already serving Studio, reuse that process. Open
http://127.0.0.1:3103/ and inspect readiness once. After the AG5.4 lifecycle code
has been approved and deployed, select SciFact or FiQA in Overview and click
**Initialize selected cloud corpus**. This is an explicit billable action,
not part of page refresh. It verifies artifacts and memory, builds that corpus's
BM25, hydrates verified vectors, reuses pinned models and performs one authored
retrieval + at most 10 attempted CE pairs. No LLM or benchmark query is used.
Switching evicts the other corpus. The old SciFact-first full qualification
procedure remains unchanged; the new small lifecycle admission can select either
already deployment-qualified corpus and still performs fresh checks.

The action is disabled by default in both UI and server proxy. Only after the
deployment and compute scope is approved, set the server-only variable
`$env:POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED='1'` in the authorized launcher
terminal and restart Studio with the command above. This setting does not itself
constitute owner authorization; leave it unset for the current unapproved
deployment. No credential is exposed through this boolean capability.

Wait for completion; then use Playground, whose default selects the operational
corpus and whose Run action is disabled for a selected nonoperational corpus.
Initialization displays initializing, ready-at-completion, or unavailable/outcome
unknown. On transport timeout, do not resubmit: refresh readiness once and inspect
the owner's ledger. POST has no retry. A failed probe is sticky in that owner.
After idle scale-to-zero, readiness becomes registered again on the new owner;
repeat an explicit authorized initialization. There is no heartbeat, focus
refetch, or readiness polling. A displayed state is the last observation, not a
claim that an idle container remains resident.

Server credentials remain in Next only. The localhost origin check, closed
`cloud/ready/{scifact|fiqa}` allowlist, empty JSON body, request size limits,
fixed HTTPS Modal target and proxy authentication protect the action. Existing
outer admission gate serializes it with query/eviction; no simultaneous corpus
residency is assumed. Direct arbitrary init/validate routes are not proxied.

**Deployment state:** AG5.4 changes are fixture-validated source, not yet deployed.
The existing AG5.3B backend is unchanged and does not yet have `/cloud/ready`.
Do not click the new action against that deployment. A minimal update is needed
after owner authorization, not another resource upload/recovery or full audit.
Proposed live check: one selected-corpus initialization, <=10 CE pairs plus one
query embedding, <=180 active seconds +60 seconds tail, estimated ~$0.0466 at
base rates before builds/storage/network. Cold startup can be longer; this is a
planning estimate, not a billing cap. No live check was executed in AG5.4.

## Offline fixture commands (no model/API inference)

```powershell
$env:PYTHONPATH='.;results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.evaluation.runner plan
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.evaluation.runner fixture --output results/improvement_3/ag5/ag5_4/synthetic_run
```

The fixture path is reserved for synthetic rows. Do not relabel it as measured
research. Rerunning the same fixture command verifies completed-trial resume.

## Future authorized AG5.5 batch command

Do not run until owner protocol approval, cohort release and fresh batch compute
approval. No receipt is supplied by AG5.4. The launcher validates release before
invoking Modal or building an image. The exact command will be:

```powershell
$env:PYTHONPATH='.;results/improvement_3/ag5/ag5_3b_modal/sdk;results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE='1'
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.evaluation.launch --receipt results/improvement_3/ag5/ag5_5/approvals/scifact_batch_001.json
```

For FiQA substitute `fiqa_batch_001.json`. This command targets only workspace
mth1805/environment main/app pooladapt-api; no AI Tutor application or production
environment is modified. It runs an ephemeral batch function; it does not
redeploy the web backend. Wait for the existing API GPU owner to scale down;
the shared runtime owner lock rejects overlapping ownership, never kills it.

The receipt must contain: approved=true, named owner, approved_at UTC (<=1h old),
protocol_sha256 (exact config file), source_sha256 (exact source allowlist),
resource_sha256 (existing transfer manifest), absolute input_path, input_sha256,
dataset=scifact|fiqa, split=development|TEST, frozen_test_release=true for TEST,
external_generation=false, workspace=mth1805, environment=main, app=pooladapt-api,
billing_enabled=true, current available_credit_usd, verified_rate_usd_per_second
(workspace-specific combined GPU/CPU/RAM rate, at least the public base), max_queries<=10,
max_seconds<=1200 and max_estimated_usd<=0.25. These are not credentials. The owner
must approve the actual cohort and source identities; do not populate fake
approval metadata. Cohort input contains `cases` and `qrels` as defined in the
protocol; only cases are submitted to GPU workers.

Source identity can be computed offline with the dedicated Modal SDK on PYTHONPATH:

```powershell
.\.task-report-env\Scripts\python.exe -B -c "from improvement.improvement_3.evaluation.launch import source_identity; print(source_identity())"
```

After approved batches, combine immutable results without reopening queries/qrels:

```powershell
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.evaluation.merge --approval results/improvement_3/ag5/ag5_5/approvals/scifact_aggregate.json --output results/improvement_3/ag5/ag5_5/scifact_final.json
```

Aggregation approval specifies approved=true, owner, protocol/source/resource
SHA256, dataset, split, complete expected_query_ids and files (absolute path and
SHA256 for each approved result). It rejects conflicting duplicate continuation
rows, incompatible provenance and unknown cohort IDs. Partial runs remain
INCOMPLETE. Full-cohort bootstrap must use merged query rows, never means of batch
CIs. Query metrics are saved locally by the isolated authorized evaluator.

Each query has 10 arms x 2 cache conditions =20 measured trials, plus one seed
for each warm trial. At successful UNKNOWN-gate cap exhaustion, each query uses
940 attempted CE pairs including warm seeds. The formula is
2 * (3*10 +20+50+100 +100 +20+50+100) =940 pairs:
470 cold +470 warm-seed; warm measured hits add logical work but no new CE pairs.
There are 30
query-embedding retrieval calls/query including seeds, plus one lifecycle probe
per batch (<=10 CE pairs). No embeddings of documents are regenerated.

Batch bounds: <=10 queries, one T4/2 cores/8 GiB, <=1200 s active job, 60 s tail
reservation. Admission/initialization/probes and 30 s checkpoint reserve reduce
the workload window; runner reserves up to two 120 s engine calls before each
warm trial. No automatic retry after timeout or uncertain dispatch. Completed
trials are checkpointed to `/runtime/ag55/<cohort>-<protocol>-<dataset>`; a newly
approved continuation can skip exact completed trials. Unknown dispatch requires
owner reconciliation; do not delete the `running` marker or reset trial records.
Never reuse a receipt to authorize extra work. Results are downloaded to
`results/improvement_3/ag5/ag5_5/<dataset>/<input_sha256>/result-<receipt_sha>.json`.

## Cost and capacity estimates

Official https://modal.com/pricing checked 2026-12-14: T4 $0.000150/s,
CPU $0.0000131/core/s, RAM $0.00000222/GiB/s. At 2 cores/8 GiB,
base estimate $0.00019396/s ($0.698256/h). 1,260 s is $0.2443896.
This excludes image builds, storage, network, regional premiums, tax and billing
uncertainty; verify workspace-specific rates and credits before each approval.
The old $2 authorization was for AG5.3B, not an open-ended AG5.5 grant.

From prior operational timings only, 10-query batches may take roughly 3–20
minutes including setup/commits, giving ~$0.035–$0.245 at base rates. This is unverified
extrapolation, not throughput evidence; a batch can instead reach its 20-minute
limit and cost near its reservation. Remaining work requires fresh approval.
For Q eligible queries, reserve `ceil(Q/10)*$0.25` per dataset plus separately
approved build/storage overhead. Q is deliberately unknown until TEST release;
no fabricated total benchmark cost. Local runner/aggregator uses bounded chunks;
no local model inference or full FiQA BM25 reconstruction is involved.
