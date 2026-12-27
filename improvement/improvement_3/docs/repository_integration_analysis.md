# Repository integration analysis

## Verified scope

Clean starting branch/HEAD match the task. Directory differs from the attachment:
the user authorized the current `D:/NAM 4/pooladapt` checkout. Only public source,
configuration and completed Task A provenance were inspected; no teammate worktree,
benchmark queries/qrels or model/cache payload was opened for AG1.

The following signatures are existing code, not proposed AG2 implementations.
Paths are relative to the repository root.

## Retrieval and ranking

- `src/retrieval/bm25.py`: `tokenize(text: str) -> list[str]` uses lowercase
  `\w+`. `BM25Retriever(corpus: Mapping[str, Mapping[str, Any]])` builds BM25Okapi
  in memory; `retrieve(query: str, top_n: int = 100) -> list[dict[str, Any]]`
  returns `id, score, rank`, sorted by descending score then ID. Title-space-text,
  corpus order and full-corpus IDF must remain unchanged. Dependency: rank-bm25.
  No safe persistence API; full FiQA indexing exceeds the owner's local RAM.
- `src/retrieval/dense.py`: `DenseRetriever(corpus, model_name=DEFAULT_MODEL,
  model=None, batch_size=32)` **encodes the corpus** and is not a cache-loading
  constructor. `retrieve(query: str, top_n: int = 100)` encodes the query and uses
  a full dot-product scan plus deterministic score/ID sort. NumPy float32 and
  `_normalize(embeddings)` divide by `max(L2 norm, 1e-12)`. Title-space-text is
  unstripped. Model loading is lazy through sentence-transformers.
- `improvement/improvement_2/cross_domain/scripts/prepare_fiqa.py`:
  `verify_dense_cache(cache, corpus_info, model_info, ids, max_length)` returns a
  read-only NumPy memory map and metadata after exact semantic/file/row checks.
  `cache_location(config, corpus_info, model_info)` ignores execution-only batch,
  device and snapshot path. `run_cross_domain.py::hydrate_dense(corpus, model,
  embeddings, model_id)` attaches that map without document encoding; its use of
  `object.__new__`/private attributes is a brittle adapter seam, not a stable API.
- `src/retrieval/rrf.py`: `fuse_ranked_lists(ranked_lists: Mapping[str,
  Sequence[Mapping[str, Any]]], top_n=100, k=60)` retains source ranks/scores and
  returns RRF score/ID order. `run_cross_domain.py::build_pool(query, corpus,
  bm25, dense)` obtains sparse/dense Top-100, joins document data, fills absent
  source ranks/scores with `None`, and requires 100 unique documents.
- `src/reranking/cross_encoder.py`: `CrossEncoderReranker(model_name=..., top_k=10,
  model=None, device=None)`; `rerank(query, candidates, top_k=None)` returns copied
  rows with `score`/`reranker_score`. `_document_text` prioritizes `text`, then
  `contents`, then a title/document fallback. Request `top_k=len(selected)` to
  retain all selected results; `None` otherwise uses instance default 10. Equal
  scores preserve input order; the adapter must impose the contract tie-break.
  GPU timing synchronizes; `warm_up()` performs inference and is not run in AG1.

## Features, budgets, selection and caching

- `src/pooladapt/features.py::characterize_candidates(candidates)` preserves rows,
  adding source agreement and absolute rank gap. It is not the eight-feature
  learned selector or a correctness estimator.
- `src/evaluation/phase2_inputs.py::frozen_features(query, pool, sparse, dense,
  corpus, bm25)` produces the legacy 13 features and requires exactly 100 unique
  label-free candidates. It accesses `bm25._index.idf`; missing statistics can be
  NaN. `run_cross_domain.py::a1_features(query, pool, sparse, neural, corpus,
  bm25, feature_order)` projects the approved 12-feature order from
  `improvement/improvement_2/configs/query_level_schema.yaml`.
- `run_cross_domain.py::candidate_features(query_id, pool)` provides the eight
  pre-CE fields: BM25 rank/score, dense rank/score, RRF rank/score, local RRF margin,
  rank displacement. Last margin and unavailable source values are `None`.
- `src/pooladapt/selector.py`: `select_rrf_prefix(candidates, budget)` supports
  `{10,20,30,50,100}`; `PoolAdaptSelector(model, feature_names=FROZEN_FEATURES)`
  validates the **legacy 13-feature** order and exposes `logits(query_features)`
  and `predict(query_features, temperature=1.0, budget_bias_lambda=0.0)`.
  `src/pooladapt/policy.py` only re-exports prefix selection. This is not evidence
  that a deployable approved A1 12-feature controller exists.
- `improvement/improvement_2/scripts/protocol.py`: `align_probabilities(classes,
  probabilities)` and `shifted_budget(probabilities, available, lam)` support
  frozen policy inference. `bisection_policy(...)` calibrates and must not be
  called online or on FiQA to invent a replacement deployment controller.
- `run_cross_domain.py`: `CandidateScorer.score(query_id, features) -> CandidateScores`
  binds IDs and scores; `select_exact(query_id, pool, k, scorer, learned)` returns
  exactly K original rows, with score/RRF-rank/ID ties. A missing learned artifact
  raises; fixed budget and learned selection are separable. `FrozenArtifact`
  requires trusted pickle consent, frozen preprocessing and hashed SciFact-only
  provenance. It is an interface, not a supplied trained 2B artifact.
- `ScoreCache(cache_path, namespace).rerank(query_id, query, selected, reranker)`
  binds corpus/model/preprocessing, IDs and query/document content hashes and
  exposes `last_new_pairs`. Its constructor creates tables/metadata and commits:
  **never open a shared read-only historical cache through this constructor**.
  Its counters do not implement a cumulative request ledger or deadline.

## Workflow, metrics and environment

`src/agent/state.py::PipelineState` has query/candidates/features/selected/reranked/
context/answer fields only. `AgenticRouter(workflow).run(query)` calls
`HybridRAGWorkflow(retrieve, characterize, select, rerank, generate=None,
top_k=10).run(state)` in one fixed sequence. There is no agent policy, retry,
budget manager, evidence gate, API, token ledger or cancellation implementation.

Reuse `src/evaluation/retrieval_metrics.py::{ndcg_at_k, recall_at_k, mrr_at_k}`
(default k=10; nDCG uses the existing linear graded gain),
`efficiency_metrics.py::latency_summary`, `cost_metrics.py` pair/compression
helpers and `latency_metrics.py` stage summaries. Existing cost helpers describe
single-pass counts, not multi-iteration cache/attempt accounting.
`src/evaluation/statistical_tests.py` is a placeholder; bootstrap reuse belongs
to `improvement/improvement_2/scripts/shared_helpers.py`, not that placeholder.
Existing `statistical_config.yaml` / `statistical_analysis_config.yaml` and the
A1 schema are historical analysis contracts; do not overwrite their thresholds
or automatically apply their endpoint decisions to RQ6.

`src/data/loader.py::load_beir_dataset` always opens queries even when
`qrels_split=None`. AG1 must not call it. Later corpus-only resource resolution
can reuse `load_jsonl(path)` and Task A validation without query access. The
cross-domain script's `ROOT`-relative corpus/config validation requires a thin
external-resource adapter for another checkout; changing a local YAML path alone
is not sufficient to reuse every helper unmodified.

Inspected metadata only: existing Python 3.11.15 with `.venv/Lib/site-packages`
visible through the existing `.task-report-env` interpreter. NumPy 2.4.6, SciPy
1.17.1, scikit-learn 1.9.1, rank-bm25 0.2.2, sentence-transformers 6.1.0, Torch
2.14.0, psutil 7.2.2, pytest 9.1.1, PyYAML 6.0.3 and httpx 0.28.1 metadata are
present. **FastAPI, Pydantic, Streamlit, Plotly and jsonschema metadata are missing
in this environment.** Runtime imports and cross-version compatibility are not
established by metadata. No dependencies/environment were created or installed.

## Machine-local read-only resource design

The following are owner-machine examples, not portable defaults or permission to
open data during AG1:

- `POOLADAPT_CORPUS_PATH=D:/NAM 4/pooladapt/data/fiqa/corpus.jsonl`.
- `POOLADAPT_DENSE_CACHE_DIRECTORY=D:/NAM 4/pooladapt/results/cross_domain/fiqa_cache/dense/ff593e4df9933955dc3af83be0c3fa28ac7465f627e08c2e53593e734d506517/14140360f409a20890fbe0f01e9b58e9c661eb11289e947dd38a53777f13b99e`.
- Dense snapshot: the existing HF hub snapshot directory ending in
  `models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- CE snapshot: the existing directory ending in
  `models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`.

An eventual resolver accepts exact absolute paths from an untracked local file
or environment, verifies identity and opens shared inputs read-only; it does not
copy/symlink/rebuild/repair them. A different checkout can point at the same
immutable resources without containing its own dataset/cache. Do not scan data
directories or call a wrapper that loads queries. Reject a writable owned runtime
directory that resolves inside shared resource roots, including aliases/symlinks.
Use mmap `r`, no flush, and SQLite URI read-only access. Missing/incompatible
resources disable capabilities; they do not trigger embedding generation, model
downloads or a full local BM25 build. For full FiQA retrieval, plan a separately
authorized sufficiently provisioned runtime such as Kaggle. Trace/new-score
storage belongs to the deployment, never the shared source-artifact directories.

The expected Improvement 2A final-decision document is not present at this
starting checkout. Its closure and negative controller/H4 findings are accepted
as user-provided research context, not independently reaudited evidence. No new
approval status is inferred from a stale path or an available model interface.
