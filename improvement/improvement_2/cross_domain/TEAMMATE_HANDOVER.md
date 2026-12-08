# FiQA Task A teammate handover

Task A is complete. Reuse the complete cache; do not generate embeddings or run CS5 during setup.

## Source version and checkout

Branch: mth/cross_domain_preparation. Retrieval/preparation implementation source:
328af17da33956eac396cbdbd9bb2cc07e660b8f. The finalization revision is the commit
containing this document (record it with git rev-parse HEAD); it adds evidence and handover instructions.

```bash
git clone --branch mth/cross_domain_preparation https://github.com/kimngoc2520/pooladapt.git
cd pooladapt
git pull --ff-only origin mth/cross_domain_preparation
git rev-parse HEAD
```

## Minimum separate transfer: three files

The source owner paths below are actual local paths. Teammates may use another
workspace root, retaining the relative paths used by the commands. Skip a transfer
only when the recipient already has a byte-identical copy.

- D:\NAM 4\pooladapt\results\cross_domain\fiqa_task_a_handover.zip
  - Size: 82507739 bytes.
  - SHA-256: c50f6593eb1062eb626d3399ea39123838424fccfd2b2fe3a64931eef71dff2f
  - Purpose: Complete verified dense cache plus original Kaggle report/manifest; newly packaged from verified contents.

- D:\NAM 4\pooladapt\results\cross_domain\fiqa_transfer\fiqa_models.zip
  - Size: 167562757 bytes.
  - SHA-256: 9f53167d69bf9e897ff36d7d8335d9ef75b6a6ce2f4e66ac8b282d787709b174
  - Purpose: Both exact pinned local model snapshots, tokenizer/config files and model_lock.json.

- D:\NAM 4\pooladapt\data\fiqa\corpus.jsonl
  - Size: 47949497 bytes.
  - SHA-256: ff593e4df9933955dc3af83be0c3fa28ac7465f627e08c2e53593e734d506517
  - Purpose: Original corpus bytes and document ordering; no queries or qrels.

The original fiqa_cache_complete.zip (previously verified hash 56efb3d4412b971a91f9a207fd002495ef2f42c8e34a02364ebc288a637ff94b) is currently absent. The new handover ZIP is a distinct archive; its complete-cache bytes and original Kaggle documents are verified. If someone already retains the original verified ZIP, it can replace the handover ZIP; do not send both.

No CPU checkpoint, fiqa_checkpoint.zip, fiqa_task_a_overlay.zip, extracted cache
duplicates or local virtual environment is required. These are obsolete or
redundant for teammate cache reuse and remain preserved locally. The Git source
replaces the old overlay. Lightweight evidence/model lock are committed; do not
send a second copy unless requested. There is no Task A notebook to transfer.

## Environment and pinned models

Python >=3.10; project dependencies from pyproject.toml: NumPy, SciPy,
scikit-learn, rank-bm25, sentence-transformers, tqdm, plus psutil and PyTorch.
An existing compatible environment is sufficient. The owner validation used
Python 3.11 / NumPy 2.4.6 / CPU Torch 2.14.0; Kaggle evidence records Python
3.13.16 / NumPy 2.1.3 / Torch 2.11.0+cu130 / sentence-transformers 5.7.0 / Tesla T4.
GPU is unnecessary for import/validation. Future GPU inference needs compatible
CUDA Torch. No environment, package install or training was performed for publication.

```bash
python -m pip install -e . psutil
```

Run that install only on the teammate environment if dependencies are missing.
Exact model files, including tokenizers and configurations, are in fiqa_models.zip:

- Dense: sentence-transformers/all-MiniLM-L6-v2, revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41; persisted max_seq_length=256, dimension 384.
- CE: cross-encoder/ms-marco-MiniLM-L-6-v2, revision 233902d25c440f23af6f7d6e94d2946bac0bee0a.

No replacement models or downloads are needed. Preserve title + single space +
text without stripping, corpus order, float32 and L2 normalization floor 1e-12.
Historical exact linkage of these pinned snapshots to earlier SciFact weights
remains unestablished; no stronger provenance claim is implied.

## Import and validate without document encoding

Place the three files at their listed relative paths. Verify byte sizes and
SHA-256 against the committed artifact_manifest.json before extraction. For
example, PowerShell Get-FileHash -Algorithm SHA256 or Linux sha256sum. Then:

```bash
python -m zipfile -e results/cross_domain/fiqa_transfer/fiqa_models.zip models/fiqa_pinned
```

Create a machine-local config by rebinding only model snapshot locations; leave
the committed historical config unchanged. Run this Python cell in the repo:

```python
import json, pathlib, sys
sys.path.insert(0, 'improvement/improvement_2/cross_domain/scripts')
from fiqa_kaggle import portable_config
from argparse import Namespace
cfg = portable_config(Namespace(config=pathlib.Path('improvement/improvement_2/cross_domain/configs/fiqa_preparation.yaml'), models=pathlib.Path('models/fiqa_pinned'), batch_size=8))
path = pathlib.Path('results/cross_domain/fiqa_teammate_config.json')
path.parent.mkdir(parents=True, exist_ok=True)
assert not path.exists(), 'Preserve an existing local config; choose a new filename'
path.write_text(json.dumps(cfg, indent=2) + chr(10), encoding='utf-8')
```

portable_config verifies pinned revision and all transferred model files. It
loads no neural model and does not require CUDA. Then run:

```bash
python -B improvement/improvement_2/cross_domain/scripts/fiqa_kaggle.py --config results/cross_domain/fiqa_teammate_config.json import --archive results/cross_domain/fiqa_task_a_handover.zip
python -B improvement/improvement_2/cross_domain/scripts/fiqa_kaggle.py --config results/cross_domain/fiqa_teammate_config.json validate --cache results/cross_domain/fiqa_cache/dense/ff593e4df9933955dc3af83be0c3fa28ac7465f627e08c2e53593e734d506517/14140360f409a20890fbe0f01e9b58e9c661eb11289e947dd38a53777f13b99e
```

Import checks archive member hashes, corpus/model semantics, document ID order,
all 57,638 float32 rows (384 dimensions), finiteness and unit norms. It refuses
to overwrite an existing destination; validate and reuse an existing compatible
cache instead. The cache remains a read-only memory map at retrieval time. The
runner hydrates DenseRetriever from it; no corpus encoder call is needed. Future
authorized query inference still needs the pinned encoder. Do not invoke prepare
or the old CPU/GPU preparation procedure for this completed cache.

The local model folder models/fiqa_pinned is non-Git; never stage it. The importer
requires the unchanged corpus, but never opens FiQA queries/qrels.

## Evidence, exclusions and remaining CS5 prerequisites

See results/cross_domain/fiqa_task_a_release/ for completion evidence, Kaggle
report/manifest, model lock, source/published hashes and exact excluded local
artifact inventory. Workstation paths are redacted only in new shareable copies;
original historical files are untouched. No credentials/tokens are needed.

The original Kaggle BM25 index was built and validated in memory, not serialized.
If local RAM is insufficient, perform the entire later evaluation on Kaggle or
another sufficiently provisioned machine, rebuilding full-corpus BM25 there
only after separate authorization. Do not build it locally during this handover.

CS5 requires an explicit authorization matching actual runtime config/corpus
hashes, approved query/qrels access, genuine frozen SciFact deployment artifacts
for C1/C2/C3, trusted provenance, and SciFact-frozen preprocessing, lambda and
thresholds. No FiQA fitting or recalibration. C1/C3 remain experimental. No CS5
authorization or trained 2B artifacts are supplied by Task A.
