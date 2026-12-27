# AG5.3A resource registration implementation

## Amendment AG5-AMENDMENT-2026-12-14

This dated amendment updates execution status without replacing the original
AG5 research objectives, historical planning decisions, comparison arms or
scientific acceptance criteria. Historical text remains below the amendment in
the roadmap, integration contract and evaluation protocol.

- **AG5.1B COMPLETE**: authorized fictional Groq smoke and deterministic quote
  resolution passed. Provider remains Groq `openai/gpt-oss-20b`, low reasoning,
  strict JSON Schema. Existing reports and consumed authorizations are immutable.
- **AG5.2 DEFERRED_PENDING_IMPROVEMENT_2C**: S2/S4 stay unavailable until an
  accepted genuine learned-selector package meets provenance and parity gates.
  Earlier references to a future Improvement 2B handoff are historical. No 2C
  worktree is accessed, changed or used as a live resource dependency.
- **AG5.3A** covers local corpus/cache inventory, factories, registration states
  and authored-fixture tests. **AG5.3B** is a separate, not-yet-authorized runtime
  admission/probe stage. No change to retrieval, feature, selector or CE policies.

## Resource contract and current inventory

Machine-local declarations and exact paths are recorded in
`results/improvement_3/ag5/ag5_3a/resource_registration.json`; verified hashes,
dimensions, model revisions and limitations are in `resource_inventory.json`.

The inventory streams only `data/scifact/corpus.jsonl` (5,183 documents) and
`data/fiqa/corpus.jsonl` (57,638 documents), preserving document IDs/order and empty
text. No BEIR query-loading wrapper, queries, qrels or frozen TEST is opened.
The bounded legacy-cache search reads filenames only and does not inspect score
files. SciFact has no compatible document cache in those reviewed declarations
and search roots. Absence in this bounded inventory is not a whole-disk claim.

FiQA's complete Task A dense cache passes corpus/order/model/file hashes, exact
ID alignment, 57,638 by 384 float32 layout, 256-token preprocessing and finite/L2
checks. It is opened with read-only mmap; validation uses blocks of 512 rows.
Original title-space-text construction and all 38 empty-text rows are preserved.
Pinned dense and CE weight/tokenizer/config files are hashed without loading.
Historical exact linkage to earlier SciFact weights is still unestablished;
local verified identities do not establish scientific historical equivalence.

The FiQA SQLite cache is inspected only through `SELECT value FROM metadata
WHERE id=1`, using immutable read-only access and an authorizer that denies
score/query-table reads and writes. Namespace identity matches the recorded
corpus/model. No scores are read or attached to runtime; research/evaluation CE
scores cannot be used to admit corpus resources. New runtime CE scores use the
existing owned in-memory cache and corpus/model/preprocessing namespace.

Neither corpus has a persisted supported BM25 index. The existing implementation
has no persistence API. The historical Kaggle manifest estimates **793,977,859
bytes (about 757 MiB)** for the full FiQA index alone; corpus objects, models,
vectors and process overhead are additional. The old local zero estimate meant
not measured. No full FiQA index is constructed here. A 512 MiB free-memory gate
before explicit initialization is an additional headroom check, not a complete
process budget or a guarantee that FiQA fits locally.

## Factory and registration behavior

`api/research_resources.py` implements `scifact_factory`, `fiqa_factory`, strict
corpus/cache/model verification and an explicit pinned-runtime loader. Factory
creation and `create_research_registry(config_path)` perform no corpus/model
initialization. Inputs are owner declarations, never HTTP-selected paths.

States are deliberately separate:

1. **registered**: a declaration exists; no model/index is loaded and queries are
   unavailable. Missing BM25, cache and loading authority are explicit blockers.
2. **initialized**: the owner explicitly supplied compatible preloaded BM25 and
   a model-loader callback, and verification/loading completed once. This does
   not make the corpus operational or prove a successful real query.
3. **operational**: an explicitly authorized owner probe succeeded and the
   registry admitted the initialized resource into `corpora`.

Missing/foreign resources fail closed with fixed codes. Failed initialization
does not retry automatically. Index construction, unsafe index pickle loading,
downloads, document encoding and artifact repair have no factory fallback.
BM25 admission requires original ID order and the declared existing
BM25Okapi/tokenizer/preprocessing/default-parameter contract.

Initialization, activation and service queries share one nonblocking admission
semaphore. Health and strategy endpoints never initialize resources. Closing the
registry releases its resource references. Shared corpus/cache/model roots are
automatically added to the existing owned SQLite-store exclusion checks.
Source symlinks must resolve within approved roots, including approved HF model
repositories for snapshot-to-blob links. Owned storage must remain separate.

`/health` preserves existing fields and adds `resource_readiness`, with sanitized
registered/initialized/operational states, blockers, memory estimate and active
strategies. S0/S1/S3 become active only for admitted operational resources; S2/S4
remain disabled. Registered names do not imply query readiness.

The opt-in `api.research_app:create_research_app` reads
`POOLADAPT_RESEARCH_CONFIG` and `POOLADAPT_RESEARCH_STORAGE`, both restricted to
this checkout. It registers descriptors without models, grants no external
generation authority and never falls back to the fictional demo.
`start_local.ps1` remains the separate explicitly fictional AG4 launcher.
No server is started as part of AG5.3A.

## AG5.3B prerequisites and proposed bounded execution scope

AG5.3B is **not authorized by AG5.3A**. Before it can run:

1. Approve the exact corpus/cache/model declarations and owned storage location.
   Supply a complete compatible SciFact cache or keep SciFact unavailable.
   Embedding generation requires separate authorization; it is not a repair step.
2. Supply compatible preinitialized BM25 resources and identity sidecars. Full
   FiQA BM25 provisioning/construction needs separate explicit approval and
   adequate RAM; no downsampling or altered full-corpus IDF is substituted.
3. Freeze a CPU/RAM/time budget accounting for other workloads. The runtime
   loader uses CPU and two Torch threads. Confirm pinned-model provenance limits
   and retain S2/S4 as unavailable pending the accepted 2C artifact.
4. Authorize local model loading and an operational probe separately from
   registration. Research text egress and LLM calls remain disabled; the consumed
   fictional Groq authorization does not authorize research-corpus generation.

Proposed first probe, subject to fresh approval: **at most one authored,
non-benchmark, evidence-only S0 query per admitted corpus**, fixed K=10,
one retrieval, one selection round, at most 10 new CE pairs, 30-second cooperative
request deadline, one process/worker, CPU/two Torch threads, no retries. Verify
retrieval/CE identities, original-pool membership, budget conservation, safe
termination and API/trace/SQLite consistency. S1/S3 fixture capability is retained;
an expensive full-100-pair real S1 run is outside this proposed first probe.

No frozen TEST or evaluation queries/qrels, learned training, new embeddings,
index builds, external LLM calls, benchmark evaluation or AG5.4+ work is included.
Unavailable resources remain unavailable. Record the probe and only then call
the owner-only activation method; initialization alone never implies readiness.
