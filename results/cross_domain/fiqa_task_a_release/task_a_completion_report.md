# Task A completion report

**Status: COMPLETE — corpus preparation and cache finalization only. CS5 was not executed.**

Branch: `mth/cross_domain_preparation`; local HEAD: `328af17da33956eac396cbdbd9bb2cc07e660b8f`.

The downloaded `results/cross_domain/fiqa_cache_complete.zip` matches the expected
SHA-256 `56efb3d4412b971a91f9a207fd002495ef2f42c8e34a02364ebc288a637ff94b`.
The existing `fiqa_kaggle.py import` and `validate` commands succeeded.

All **57,638 embeddings** passed corpus/model contract, document ID/order, file
hash, shape `(57638, 384)`, float32, finite-value and L2-normalization checks.
Maximum absolute L2 norm error: `1.1920928955078125e-07`.
The embedding file occupies **88,532,096 bytes**, including its NumPy header.
The original corpus remains unchanged, including its 38 empty text fields.

Imported cache directory:

```text
results/cross_domain/fiqa_cache/dense/ff593e4df9933955dc3af83be0c3fa28ac7465f627e08c2e53593e734d506517/14140360f409a20890fbe0f01e9b58e9c661eb11289e947dd38a53777f13b99e
```

The dense model remains `sentence-transformers/all-MiniLM-L6-v2`, pinned to
revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, with the 256-token limit,
original title-space-text construction and float32 L2 normalization. Recorded
execution history confirms CUDA batch 64 resumed at row 4,352; inherited
top-level CPU/batch-8 fields describe the original checkpoint.

**Runner cache reuse: PASS.** The production runner's cache lookup, verification
and hydration helpers reused the same read-only memory-mapped array and original
document ordering. The complete-cache preparation fast path returned
`VERIFIED_COMPLETE_CACHE`; an encoder that raises on any call recorded **zero
calls**. The runner's benchmark entry point and retrieval were not invoked.

The verified Kaggle manifest records full BM25 construction/validation in memory,
successful synthetic smoke testing and five passing interface tests. BM25 has no
persisted index; future evaluation must rebuild it on a machine with sufficient
RAM, such as Kaggle. No full BM25 index was built locally during finalization.

The original CPU checkpoint and prior local preparation reports retain their
baseline SHA-256 values. All 4,352 committed CPU rows exactly match the complete
cache. The downloaded archive and its embedded Kaggle reports are preserved.

CS5 requires separate authorization and genuine frozen SciFact artifact
integration for C1/C2/C3. Historical exact linkage between the pinned snapshot
and earlier SciFact weights remains unestablished. No embeddings were regenerated,
queries/qrels or SciFact TEST accessed, models trained, 2B worktree modified,
or commits/pushes performed.

Validation details, commands, hashes and preservation evidence are in
[manifest.json](manifest.json) and
[preservation_baseline.json](preservation_baseline.json).
