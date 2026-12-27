# AG5.3B SciFact GPU cache preparation

2026-12-14, Asia/Saigon. This procedure prepares a corpus-only GPU job and
verifies its downloaded cache. It does not run a historical experiment. Consult
`results/improvement_3/ag5/ag5_3b_scifact_kaggle/preparation_manifest.json` for
the final preparation status and exact checksums. Preparation READY does not
mean GPU execution, real output import, or operational resource acceptance.

AG5.1B and AG5.3A remain preserved. AG5.2 remains
`DEFERRED_PENDING_IMPROVEMENT_2C`; S2/S4 remain unavailable. The other worktree
is outside this procedure.

## Prepared files

All local commands run from `D:\NAM 4\pooladapt` on
`mth/imp3_agentic_system`. The final preparation directory is:

```text
results/improvement_3/ag5/ag5_3b_scifact_kaggle/
  scifact_inputs.zip
  scifact_kaggle.ipynb
  input_manifest.json
  package_receipt.json
  preparation_manifest.json
  validation_results.json
  preparation_report.md
```

Upload only the input ZIP as a **private** Kaggle Dataset and import the paired
notebook as code. Retain the original local `input_manifest.json` for import.
The ZIP has exactly 13 members: the unmodified SciFact `corpus.jsonl`, standalone
`scifact_portable.py`, ten pinned dense-model runtime files, and the input
manifest. It contains no queries, qrels, frozen TEST data, CE model or evaluation
scores, FiQA artifacts, credentials, environment files, or unrelated sources.
No model download is needed.

The notebook requires installed `numpy`, `torch`, `sentence-transformers`,
`transformers`, `tokenizers`, and `psutil` in the Kaggle image. It has no pip or
download cell. If a dependency is missing, stop and retain the error; dependency
provisioning would need a separately reviewed environment/package change. The
GPU path has been exercised with authored offline fixtures, not an actual GPU.

## Exact encoding contract

- Corpus: 5,183 unique original IDs in original JSONL order; SHA-256
  `dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6`.
- Ordered-ID identity:
  `01003c58416b1433a4468feb7b1b337d71e6929772ba8cca8f470770fa4852b5`.
- Model: `sentence-transformers/all-MiniLM-L6-v2`, exact revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Weight SHA-256:
  `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`.
- Original title + single space + text, without stripping, cleaning, filtering
  or reordering. Original tokenizer/config/modules/Pooling files are hashed.
- Persisted maximum sequence length 256, original tokenizer truncation behavior,
  384-dimensional float32 vectors and original NumPy L2 normalization with
  floor `1e-12`. No quantization, mixed precision, TF32, or custom prompts.
- CUDA required; batch size 32, chunks/checkpoints of 256, one encoder process,
  two Torch CPU threads. No CPU fallback or model substitution.
- Cooperative stop between chunks after 1,800 seconds or when
  `STOP_AFTER_CHECKPOINT` exists in the output directory. This is not hard OS
  cancellation. No automatic retry/resume and no overwriting an existing job.

Pinned files establish local model identity; they do not resolve every older
historical baseline revision. CPU/GPU bitwise equivalence is **NOT_VERIFIED**.
Package/library versions, hardware, synchronized encoding latency, and total
job time before ZIP export are recorded by the real future run.

## Manual Kaggle upload and execution

1. Create a private Kaggle Dataset and upload `scifact_inputs.zip`. Do not upload
   the repository, API keys, query/qrel files, CE caches, or other datasets.
   Kaggle may keep the ZIP or extract its files; the notebook validates either
   layout using its embedded trusted hashes.
2. Create/import a Python notebook from the paired `scifact_kaggle.ipynb`.
   Attach only the private input Dataset from step 1.
3. In Settings / Session options, enable an available NVIDIA **GPU** accelerator
   and turn **Internet OFF**. A GPU must actually be available; selecting a
   setting alone is not acceptance. If multiple GPUs are offered, this job uses
   the default CUDA device only. See [Kaggle's notebook settings documentation](https://www.kaggle.com/docs/notebooks).
4. Run the **verify-input** cell once. It verifies the ZIP or extracted manifest,
   checks the runner hash before importing it, and prepares the local model
   files. It does not load a model or encode documents.
5. Run the **encode-gpu** cell once. It blocks network access, checks every input
   checksum and corpus ordering, requires CUDA, and encodes only the corpus.
   Do not change the model, preprocessing, source, input files, or device.
6. On success, record the printed output ZIP SHA-256. Inspect
   `/kaggle/working/scifact_dense_gpu/resource_manifest.json`: COMPLETE,
   CUDA hardware, 5,183 rows, encoding time, package versions and file hashes.
   Failures retain partial files and do not produce an admissible completed
   export. Preserve them and report the error; do not retry automatically.
7. Download both files from the notebook's output/file browser:
   `scifact_dense_gpu.zip` and `scifact_dense_gpu.sha256.json`.
   Avoid any save/version action that starts a second execution. Stop the GPU
   session after downloads are secured. No Kaggle run has been started locally.

The runtime calls SentenceTransformer with the packaged local snapshot,
`local_files_only=True`, `trust_remote_code=False`, float32 output, and its
persisted sequence-length setting. See the [official model/encode reference](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html).

## Manual download verification and local import

Place downloaded files in:

```text
D:\NAM 4\pooladapt\results\improvement_3\ag5\ag5_3b_scifact_kaggle\downloads\
```

Use your printed Kaggle SHA-256 below, not an invented value. The command verifies
that the downloaded sidecar agrees, then the importer hashes the ZIP itself.
These commands do **not** run any model or rebuild BM25:

```powershell
Set-Location -LiteralPath 'D:\NAM 4\pooladapt'
$env:PYTHONPATH='.;results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
$recordedKaggleSha256 = '<paste the exact SHA256 printed by the Kaggle cell>'
$downloadedReceipt = Get-Content -Raw -LiteralPath 'results/improvement_3/ag5/ag5_3b_scifact_kaggle/downloads/scifact_dense_gpu.sha256.json' | ConvertFrom-Json
if ($downloadedReceipt.sha256 -ne $recordedKaggleSha256) { throw 'Kaggle receipt SHA256 mismatch' }
& '.\.task-report-env\Scripts\python.exe' -B -m improvement.improvement_3.resources.scifact_transfer import `
  --archive 'results/improvement_3/ag5/ag5_3b_scifact_kaggle/downloads/scifact_dense_gpu.zip' `
  --input-manifest 'results/improvement_3/ag5/ag5_3b_scifact_kaggle/input_manifest.json' `
  --expected-sha256 $recordedKaggleSha256 `
  --destination 'results/improvement_3/ag5/resources/scifact_dense_gpu_v1'
if ($LASTEXITCODE -ne 0) { throw 'Cache import rejected; preserve the downloaded files' }
```

Import requires exactly the four allowed export members, checks bounded sizes,
rejects duplicate/path/symlink tricks, and verifies the input/code identity, GPU
execution metadata, all hashes, exact ordered IDs, shape, dtype and finite/unit
vectors. It also calls the unchanged AG5.3A `verified_inputs` against original
local corpus and model files. Work occurs in owned staging; invalid imports do
not install a cache. Existing destinations are rejected, never repaired or
overwritten. No generic archive extraction or pickle loading is used.

The installed directory contains `embeddings.npy`, `document_ids.json`,
`metadata.json`, `resource_manifest.json` and a local `import_receipt.json`.
The result is `VERIFIED_IMPORTED_NOT_OPERATIONAL`: import does not overwrite
historical registrations, instantiate a retriever/model, activate a strategy,
or make a research corpus operational. Later owner registration must explicitly
point a new spec at this verified cache. Hash checks bind the received bytes to
the recorded job/input; they are not independent hardware attestation.

## Prepared CPU-only BM25 procedure — not executed

The existing `bm25_owner.py` keeps the original BM25 object in one long-lived
owner process. It requires explicit approval and at least **3 GiB currently
available RAM**, checked before reading the full corpus and before construction.
That is a conservative gate, not a hard allocator limit or measured peak.
No present approval authorizes running the following construction commands.
Wait for sufficient RAM and a separately approved execution slot:

```powershell
# FUTURE EXECUTION ONLY, after explicit approval and sufficient live RAM:
& '.\.task-report-env\Scripts\python.exe' -B -m improvement.improvement_3.resources.bm25_owner `
  --dataset scifact --approve-bm25-initialization
# A separate owner/approval may later prepare FiQA:
# & '.\.task-report-env\Scripts\python.exe' -B -m improvement.improvement_3.resources.bm25_owner `
#   --dataset fiqa --approve-bm25-initialization
```

The procedure uses unchanged full-corpus BM25Okapi defaults and tokenization,
single-flight admission, and original IDs/order. It never loads dense/CE models,
scores a query, activates the registry, or serializes an unsafe pickle. Keep the
interactive owner alive if its index is to be reused; exiting discards the
object. Imported SciFact vectors are not attached automatically. Model loading,
exact runtime spec wiring and bounded operational probes remain later work.

## Reproduce preparation and offline validation

The existing ready directory is intentionally not overwritten. For a deliberate
new preparation, choose a **new** owner output directory:

```powershell
& '.\.task-report-env\Scripts\python.exe' -B -m improvement.improvement_3.resources.scifact_transfer prepare `
  --output 'results/improvement_3/ag5/ag5_3b_scifact_kaggle_new'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& '.\.task-report-env\Scripts\python.exe' -B -m improvement.improvement_3.tests.run_offline_tests `
  improvement/improvement_3/tests/test_scifact_transfer.py `
  improvement/improvement_3/tests/test_research_resources.py -q -p no:cacheprovider
```

Validation uses authored fake weights, vectors, GPU records and BM25 builders;
no real local model or BM25 constructor runs. The final preparation report
records actual checks, counts, checksums and preservation results. Stop before
actual Kaggle execution.
