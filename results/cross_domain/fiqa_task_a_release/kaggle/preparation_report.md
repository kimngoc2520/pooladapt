# FiQA cross-domain preparation

**Task A status: COMPLETE. CS5 benchmark evaluation was not executed.**

Corpus-only validation: VALID_WITH_WARNINGS; 57,638 documents; SHA-256 `ff593e4df9933955dc3af83be0c3fa28ac7465f627e08c2e53593e734d506517`. Empty text: 38; blank lines: 0. IDs, text and metadata preserved. Original source revision/download history is unavailable; existing local provenance only.

BM25: **BUILT_VALIDATED_IN_MEMORY**. Existing BM25Okapi defaults/tokenizer, no new normalization or cleaning. Estimated index bytes 793,977,859; available RAM 30,911,279,104. The implementation has no persistence API; no unsafe pickle index was introduced. A full index must be initialized at runtime, with FiQA-only corpus IDF. Smoke subset indexing is separate and is not a full-corpus index.

Dense embeddings: **COMPLETE**; shape=[57638, 384]; committed rows=57638; file bytes=88532096; cache path=`results/cross_domain/fiqa_cache/dense/ff593e4df9933955dc3af83be0c3fa28ac7465f627e08c2e53593e734d506517/14140360f409a20890fbe0f01e9b58e9c661eb11289e947dd38a53777f13b99e`. Existing all-MiniLM-L6-v2 local weights, original title-space-text encoding, float32 and original L2 normalization. Metadata binds corpus/model/config/order, dimensions, dtype, device and batch size. Committed chunks flush before checkpoint updates. Complete caches are fully verified and reused; partial caches require --resume. No valid cache is overwritten.

Feature compatibility: existing eight candidate feature definitions and approved A1 12-feature projection are implemented. Undefined ranks/scores/margins remain None and undefined pool/query values remain NaN. No FiQA learned preprocessing was fitted. The candidate feature adapter is necessary because the logging producer has no corpus-only callable; rank gaps reuse characterize_candidates. A1 projection reuses frozen_features (historical extractor also emits the excluded agreement column).

Smoke: **PASS**; 5 synthetic unit tests passed. Actual local dense/CE inference status and measurements are recorded below; mock scorer scores are interface tests only. No FiQA benchmark query or relevance judgment was used.

```json
{
  "status": "PASS",
  "query_origin": "Invented preparation query, not queries.jsonl",
  "corpus_subset_n": 128,
  "pool_n": 100,
  "candidate_feature_count": 8,
  "a1_feature_count": 12,
  "a1_nonfinite_fields": [],
  "missing_features": "Preserved as None/NaN; no learned imputation fitted",
  "idf_scope": "Smoke subset only; future full evaluation requires full-FiQA BM25 index",
  "dense_dimension": 384,
  "ce_new_synthetic_pairs": 3,
  "ce_cache_hits_on_reload": 3,
  "ce_cache_path": "results/cross_domain/fiqa_cache/cross_encoder/af7483c386b7de8c9b0246feb45080354fbc5a657aace1bf8320e1166e8deb6a.sqlite3",
  "ce_cache_sha256": "e6a331e3fdef5badf1352082600e3ef0505cf14526f9943f8216fce76ebaf39a",
  "ce_model": {
    "model_id": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "local_snapshot": "/kaggle/working/fiqa_models/cross_encoder/233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "local_snapshot_directory_revision": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "files": {
      "model.safetensors": "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
      "config.json": "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
      "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
      "tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
      "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
    },
    "revision_limit": "Local snapshot identity; historical SciFact exact weight-revision linkage is not independently established here"
  },
  "ce_device": "cuda:0",
  "ce_max_length": 512,
  "ce_scores": [
    -2.8436625003814697,
    -4.683956146240234,
    -10.983819961547852
  ],
  "scorer": "MOCK_INTERFACE_ONLY_EQUAL_SCORES_NOT_TRAINED",
  "no_benchmark_quality": true
}
```

Runner: C0 fixed prefix, C1 experimental adaptive prefix, C2 fixed learned selection, C3 experimental adaptive learned selection, and K=100 Reference paths are prepared. C1/C2/C3 remain PENDING_INTEGRATION until genuine frozen SciFact artifacts and sidecar training provenance satisfy the contract. Existing exploratory OOF tables and historical 13-feature checkpoints are not silently accepted as deployable A1 models. Mock scores cannot substitute for trained selection. No Improvement 2B scorer was implemented.

Future authorized runner supports original quality metrics, Mean K/pairs, selector overhead, P50/P95 measured retrieval/reranking latency, strict quality-cost Pareto and shared-helper 10,000 paired query bootstraps. CE cache keys include dataset, corpus version, query/document IDs and content, exact local model identity, and preprocessing. Cache-aware latency and logical reranked pairs are reported separately from new CE inference pairs. Mean K is not measured latency.

Benchmark execution is disabled without an explicit authorization file matching the configuration/corpus and zero-shot scope. This file must freeze configuration names, fixed K, model artifacts and trusted-loading consent. All learned preprocessing, lambda and thresholds must be frozen on SciFact; no FiQA recalibration is provided. Full evaluation and pending frozen models remain separate requirements for CS5.

Resume after resolving the recorded resource/runtime limitation (same corpus/model cache):

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH=(Resolve-Path '.venv/Lib/site-packages').Path
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
.task-report-env/Scripts/python.exe -B improvement/improvement_2/cross_domain/scripts/prepare_fiqa.py --resume --report-dir results/cross_domain/fiqa_preparation_resume
```

Full BM25 initialization check on a machine with sufficient RAM:

```powershell
.task-report-env/Scripts/python.exe -B improvement/improvement_2/cross_domain/scripts/prepare_fiqa.py --bm25-only --report-dir results/cross_domain/fiqa_bm25_preparation
```

Use a new report directory if either example destination already exists. These preparation commands do not authorize CS5. No data download, held-out queries/qrels access, model training/tuning, real benchmark evaluation, historical modification, Improvement 2B worktree access, installation, commit, merge or push occurred.
