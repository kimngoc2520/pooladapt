# AG5.3B Modal owner and Studio cloud mode

The dedicated app is `pooladapt-api`, workspace `mth1805`, environment `main`. AI Tutor and the active production environment are outside this deployment. A fresh reviewed billing receipt and <=USD2 estimate gate transfer and deployment. External generation has no adapter/key in the cloud owner and remains disabled.

## Local tooling and release

From repository root in PowerShell:

```powershell
$env:PYTHONPATH='.;results/improvement_3/ag5/ag5_3b_modal/sdk;results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE='1'
# Already prepared and verified; do not repeat preparation or force overwrite:
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.cloud.transfer verify
# Run only once after reviewing fresh billing evidence; no rolling replacement:
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.cloud.launch
```

The transfer allowlist contains only corpus JSONL, complete dense caches, pinned model/tokenizer/pooling files and a portable owner declaration. It contains no queries, qrels, frozen TEST, evaluation CE scores, experimental selectors, credentials or backups. Local hashes are checked before upload. A manifest SHA256 pinned in the image verifies the mounted member set and hashes before registration; AG5.3A verification then checks corpus/order/model/cache compatibility at initialization. The resource Volume is mounted read-only. Runtime storage uses a separate dedicated Volume.

## Ownership and inference

T4, two physical CPU cores, 8192 MiB requested and capped, min0/max1, idle60s. The ASGI input limit is one; a process lock and single request gate serialize Volume-backed SQLite writes. Redeployment is refused while an existing PoolAdapt app is present; stop and verify the old owner is gone before a replacement, never overlap SQLite writers. A durable pre-dispatch ledger is committed before expensive requests; completed requests commit trace/cache metadata afterward. Unmatched dispatch records mean uncertain outcomes, not zero work. No score values are persisted or loaded from historical evaluation caches. Owned CE cache has an admission cap of 10,000 entries; runtime data has a 256MiB cap and rejects further writes instead of deleting evidence.

Models load from local pinned snapshots once per container, on CUDA only, float32, TF32 disabled, batches <=8. Query-only embedding refuses corpus inference. CE pairs are split into bounded batches before dispatch. OOM fails closed and records the uncertain batch; no adaptive post-OOM retry or CPU fallback occurs. Physical per-batch GPU evidence is separate from the existing conservative logical/attempt reservation ledger. Cache namespace binds corpus, weights, preprocessing and numerical configuration. CPU/GPU bitwise parity is NOT_VERIFIED; no speedup or benchmark claim follows from smoke validation.

SciFact is initialized and validated before FiQA. Only one full corpus resource is active at a time; switching evicts the previous owner resource while preserving traces and shared models. BM25 initialization retains the existing >=3GiB gate and original tokenization/scoring. A new scale-to-zero lifecycle starts registered but not operational; it requires explicit owner initialization and validation. A historical successful probe is not silently used as fresh runtime readiness.

## Endpoint and local Studio

After the actual endpoint is recorded, create one dedicated workspace proxy token using `cloud.connect --endpoint ACTUAL_URL`. The command never prints credentials. Connection values are stored only in the ignored private `results/improvement_3/ag5/ag5_3b_modal/private/connection.json`. Treat that file as a secret and never upload/catalog its contents. Restrict its Windows ACL to the current user.

```powershell
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.cloud.connect --endpoint ACTUAL_DEPLOYED_URL
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.cloud.smoke
.\improvement\improvement_3\start_cloud.ps1 -Port 3103
```

Cloud startup starts only Next.js on localhost. Existing local mode is separate. The proxy accepts only fixed allowlisted routes and an exact configured HTTPS *.modal.run destination, attaches Modal-Key/Modal-Secret server-side, refuses redirects, bounds bodies/responses and keeps all secrets out of NEXT_PUBLIC values and browser requests. Existing Overview, Playground, Candidate Inspector, Agent Trace, Experiments and Logs routes are retained. Automatic polling is disabled; Overview has explicit Refresh. Cloud-mode browser and API validation must still use actual endpoint results before claiming Studio compatibility.

`cloud.smoke` uses independently authored demo prompts, not dataset queries or qrels. It checks unauthenticated rejection, initializes/validates each corpus sequentially once, and saves safe evidence. The server probe exercises actual hybrid retrieval, disjoint incremental CE subsets, repeated cache-only scoring, budget rejection, S0/S1/S3 API results and trace/accounting consistency. An abstention remains an abstention, not a generated answer. No external LLM is invoked. Synthetic tests verify plumbing only; live GPU evidence establishes operational status.

## Inspect usage and stop only PoolAdapt

```powershell
.\.task-report-env\Scripts\python.exe -B -m modal billing summary --json
.\.task-report-env\Scripts\python.exe -B -m modal billing report --for today --show-resources --json
.\.task-report-env\Scripts\python.exe -B -m modal app logs pooladapt-api --env main --tail 100 --timestamps
.\.task-report-env\Scripts\python.exe -B -m modal app stop pooladapt-api --env main --yes
```

Stopping preserves dedicated resource/runtime Volumes. Do not stop applications or remove volumes by wildcard. Billing summaries may lag and include unrelated workspace usage; filter PoolAdapt object IDs when attributing cost. Public planning rates checked 2026-12-14: T4 $0.000150/s, CPU $0.0000131/core/s, memory $0.00000222/GiB/s; 1800s at 2CPU/8GiB/T4 is $0.349128 plus build/storage/egress if applicable. The initial estimate reserves $0.60 including build allowance. This is an estimate, not actual billed cost or a platform-enforced billing ceiling. Sources: https://modal.com/pricing and https://modal.com/docs/cli/latest/billing.

AG5.1B is COMPLETE; Improvement 2C CLOSED_WITH_INCONCLUSIVE_FINDINGS, learned selector NOT_ACCEPTED, AG5.2 NOT_AUTHORIZED. S2/S4 unavailable. S0/S1/S3 supported. AG5.4/AG5.5 are not started.
