# AG5.5 private Kaggle execution instructions

Preparation only; TEST remains locked. Read the versioned amendment
`ag5_5_kaggle_platform_v1.md` and approve its configuration before proceeding.
The active prepared bundle is
`results/improvement_3/ag5/ag5_5_kaggle/package_v2/`.
`package_v1` is retained as an earlier preparation snapshot; do not mix versions.
No Kaggle benchmark or Modal deployment has been executed by these instructions.

## Approval sequence

1. Owner approves the final scientific protocol and platform amendment, the
   verified 300-query cohort, the exact base ZIP/input manifest/source hashes,
   and **private Kaggle transfer of those 300 TEST query texts and IDs**.
   Qrels always remain local. FiQA, external generation, tuning and paid compute
   are excluded. The resource-only ZIP can be inspected before TEST release.
2. After that approval, record it in a copy of
   `private_transfer.receipt.draft.json`. Set the approved owner/time and the
   approved Boolean attestations; retain every bound hash. Save as
   `private_transfer.receipt.json`. Receipts must be used within one hour (UTC).
   Editing a template without owner approval does not grant authorization.
3. Authorize each bounded GPU session separately using a copy of
   `gpu_session.receipt.draft.json`: exact batch indices, at most three, no
   more than 3600 seconds including initialization. Confirm free GPU quota,
   private Dataset/Notebook and Internet OFF. Record the exported cases hash.
   Never authorize already completed work for redispatch. Fresh receipts are
   required for clean partial continuations. No automatic restart or retries.
4. After downloading verified outputs, obtain a separate fresh
   `local_evaluation` approval for local qrels/quality/statistical computation.
   Bind the exact output archive SHA and cases hash. No relevance data goes to
   Kaggle or the public Studio. Publication of aggregate candidates is another
   owner catalog review, not automatic admission.
5. Modal deployment and minimal live validation retain their separate gates.
   No full benchmark is run on Modal; do not use the old Modal benchmark commands.

All three receipt templates start unapproved. Private-sharing, Internet OFF and
quota checks are owner attestations, not something a local script can verify
against Kaggle's account settings. Preserve the receipts with the private outputs.

## Local resource verification and authorized query export

Run PowerShell from `D:\NAM 4\pooladapt`. No package install, model load,
embedding inference or BM25 reconstruction is needed locally.

```powershell
$bundle = 'results/improvement_3/ag5/ag5_5_kaggle/package_v2'
$env:PYTHONDONTWRITEBYTECODE = '1'
$expected = (Get-Content "$bundle/input.sha256.json" -Raw | ConvertFrom-Json).archive_sha256
if ((Get-FileHash "$bundle/scifact_benchmark_inputs.zip" -Algorithm SHA256).Hash.ToLower() -ne $expected) { throw 'Input ZIP SHA256 mismatch' }
```

**Only after explicit private-transfer approval**, create the protected package:

```powershell
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.kaggle.package release --manifest "$bundle/input_manifest.json" --receipt "$bundle/private_transfer.receipt.json" --output results/improvement_3/ag5/ag5_5_kaggle/private_queries_v1
```

This rechecks frozen source/cohort hashes, retains exact original query text and
ordering, and exports only cases plus their manifest/approval. The output
`private.sha256.json` supplies `cases_sha256` for every GPU/local-evaluation
receipt. Never upload the local cohort-ID file, qrels, original queries.jsonl,
credentials, historical results or unrelated resources. Do not run `release`
while TEST is locked. Existing outputs are never overwritten.

## Kaggle upload and notebook setup — manual execution required

1. Create a **private** Kaggle Dataset containing only the base input ZIP. If
   Kaggle automatically extracts it, the notebook also accepts the extracted
   exact manifest/member tree. Keep the original ZIP/checksum locally.
2. After transfer approval, create a separate **private** Dataset containing
   `scifact_private_queries.zip`. Keep this ZIP intact; the notebook expects it
   as a file. If Kaggle auto-extracts it, upload it with automatic extraction
   disabled. Never attach qrels or publicize the Dataset/Notebook/output.
3. Import `package_v2/ag5_5_scifact_kaggle.ipynb` as a **private** notebook.
   Attach the two private Datasets. Select GPU T4; if the option is T4 x2,
   only device 0 is used. A P100 or CPU-only assignment stops; no substitution.
   Set **Internet OFF**. Check available free quota and session limits before
   enabling the GPU; do not purchase credits or fall back to Modal.
4. Select the successful AG5.3B numeric environment if available: Python 3.13,
   NumPy 2.1.3, torch 2.11.0+cu130, sentence-transformers 5.7.0,
   transformers 5.20.2, tokenizers 0.23.3. Rank-BM25 0.2.2 is bundled.
   Pydantic, PyYAML, JSON Schema, SciPy, scikit-learn, psutil and threadpoolctl
   must be preinstalled; versions are recorded. There is no pip/download cell.
   An unavailable profile stops before TEST loading; request owner review of a
   versioned compatibility change rather than silently installing/upgrading.
5. Attach a private Dataset containing exactly one approved, fresh
   `session_receipt.json`. For the first session its approved indices can be
   `[0,1,2]`, `max_session_seconds=3600`, and `resume_archive_sha256=null`.
   These values are proposals until the owner approves that specific session.
   Copy the cases SHA from the local private sidecar, not notebook query output.
6. Run the first verification cell, then the authorized execution cell once.
   Initialization builds only SciFact CPU BM25 on Kaggle, hydrates the verified
   embeddings and loads the two pinned local models on GPU. FP32, CE batch8,
   torch/BLAS threads2, no TF32. No corpus embeddings are regenerated, no LLM
   is called, and no FiQA owner is initialized. Original benchmark/engine code
   performs all research operations; the wrapper only owns lifecycle/export.
7. Download `ag55_session_output.zip` and `ag55_session_output.sha256.json`
   from `/kaggle/working/`. Keep them private. Also retain notebook/environment
   records and owner receipts. Do not use notebook displayed output as results.
   If interrupted before normal export, use the commented export-only cell
   with a fresh output filename; it does not rerun any trial. If the kernel was
   lost before checkpoint export, report that loss; do not fabricate or replay
   unknown work.

GPU allocation/bootstrap have overhead before the runtime's session clock.
The runtime reserves full cold/warm deadlines before each dispatch and stops
admitting work at the approved boundary; it does not kill an in-flight kernel.
Monitor Kaggle's session/quota controls and stop on incompatible configuration.

## Checkpoint continuation

Thirty original batches contain ten cohort queries each. Each query has fifteen
arms in cold/warm conditions: 9000 measured trials, 4500 separate warm seeds.
A session runs up to three named batches; initialization can leave a clean
partial batch. At least ten sessions are needed, potentially more continuations.
No automatic continuation is approved.

Verify the previous ZIP SHA locally. Upload a private copy with the filename
`checkpoint_previous.zip` and bind its SHA in the next fresh session receipt's
`resume_archive_sha256`. Attach it with the same exact base/query Datasets.
Start a fresh notebook session and run the same notebook. The importer verifies
all checkpoint members/identity, then skips completed trial keys. Select the
remaining/partial batch indices explicitly. Cumulative exports include earlier
results; use the newest verified cumulative archive for final local evaluation.

An unfinished dispatch, incomplete session marker, owner lock, environment
change, hash mismatch, OOM or uncertain outcome requires owner reconciliation.
Never remove locks, reset ledgers, edit results or retry to make progress. No
concurrent owners or notebooks may share this campaign's active checkpoint.

## Download verification and local evaluation — separately authorized

Place the final output ZIP and sidecar in a new private local download directory.
Check its SHA against the sidecar and record the trusted hash in the approved
`local_evaluation.receipt.json` along with `cases_sha256`. Allow at least 1.5 GiB
available RAM; the evaluator has a safety gate and streams full private traces.
It imports no models and performs no inference or BM25 rebuilding.

```powershell
$env:PYTHONPATH = '.;results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.kaggle.results --archive results/improvement_3/ag5/ag5_5_kaggle/downloads/ag55_session_output.zip --sidecar results/improvement_3/ag5/ag5_5_kaggle/downloads/ag55_session_output.sha256.json --manifest "$bundle/input_manifest.json" --receipt "$bundle/local_evaluation.receipt.json" --output results/improvement_3/ag5/ag5_5_kaggle/local_evaluation_v1
```

The output directory must be new. Partial coverage stays INCOMPLETE. Unknown
outcomes block evaluation. Full import requires all 9000 unique expected keys,
cohort/document identities, traces and accounting. Metrics use only authorized
local qrels via the existing aggregator/statistics. Failed trials retain their
denominators. Matched-realized-prefix comparisons reuse captured scores without
extra model calls and do not acquire independent physical latency.

`local_evaluation.private.json` and raw ledgers stay private. Only complete imports
create `studio_aggregate_candidate.json`, with no query text, IDs, qrels or raw
traces; its approval status remains pending owner catalog review. The existing
Experiments contract can consume reviewed aggregate items. Do not copy private
evaluation files into public web assets. Kaggle latency remains explicitly
distinct from Modal production latency and score replay.

## Cost and execution stop

The proposed benchmark cash compute cost is $0 using available free Kaggle GPU
quota, not a guarantee of quota or availability. Successful schedule bounds:
492000 measured logical pairs, 738000 logical pairs including seeds,
492000 physical CE attempts under complete warm reuse, and 13500 query
embeddings. Failed/uncertain work must be reported separately; these are workload
bounds, not measured performance. Thirty 1200-second batch bounds total ten GPU
hours plus bootstrap/initialization/continuation overhead. Actual elapsed GPU
time remains unmeasured until authorized execution.

Modal benchmark allocation becomes $0. The earlier proposed separate $0.15
deployment/minimal live plus up to $2 overhead remains a $2.15 planning allowance,
not new spending authorization. Do not change its existing app/volumes or AI Tutor.
This preparation stops before TEST export, uploads, GPU execution or deployment.
