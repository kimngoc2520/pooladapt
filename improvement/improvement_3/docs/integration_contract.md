# Proposed integration contracts (not implemented)

## Shared data and boundary rules

`QueryContext`: request ID, immutable original query (RAM only), active retrieval/
reranking query, query-content digest, rewrite-plan ID, corpus/model identities,
deadline and permitted capabilities. `CandidatePool`: pool ID, ordered unique
document IDs, read-only document references, RRF rank/score and optional source
rank/score. Full feature extraction expects N=100; a short/empty pool is an
explicit degraded retrieval result, not padded, duplicated or silently fed to
the 100-document extractor.

`FeatureBundle`: schema IDs and ordered query/pool values plus one candidate row
per pool ID. Candidate missing fields stay `None`; query/pool NaNs become JSON
`null` with missingness reasons at API/log boundaries. No qrels, labels, oracle
budgets, answers, post-CE outcomes or ID-derived predictors enter a learned
selector/controller. IDs remain alignment keys only. Frozen learned preprocessing
must explicitly support missingness; do not fit imputation online.

Existing 12-feature A1 and 13-feature Phase 2 schemas are different capabilities.
Reject a mismatch before model loading. Learned artifact admission requires exact
feature order, model/hash/corpus identities, trusted provenance, frozen training
preprocessing and inference rule. An OOF table or a mock scorer is not a model.

All proposed calls receive request-scoped context with a monotonic deadline and
typed errors: `InvalidInput`, `UnavailableCapability`, `ResourceExhausted`,
`DeadlineExceeded`, `IntegrityError`, `ProviderError`, `TraceWriteError`. Do not
silently change strategies/models or repair corrupt scientific caches. Adapter
exceptions are mapped to these errors while preserving a safe diagnostic code.

## Eight interfaces

### Retriever

`retrieve(context: QueryContext, plan: RetrievalPlan) -> RetrievalResult`

Input: explicit active query, fixed model/corpus versions, sparse/dense Top-100,
RRF k=60. Output: ordered pool, both source lists, diagnostics and timings.
Invariants: unique original corpus IDs; metadata aligned; same preprocessing;
query encoding only from the pinned dense model, no document re-encoding. Reuse
BM25/Dense `retrieve`, RRF and `build_pool` through a resource-aware adapter.
Empty/short results carry `SHORT_POOL`; unavailable RAM/model or invalid cache
fails closed. No implicit BM25 build or dataset/model download on request.

### BudgetController

`choose(context, features: FeatureBundle, allowance: BudgetView) -> BudgetProposal`

Output includes supported K, controller ID, provenance and reason. Initial real
controller is fixed K=20 (proposed config); supported K is `{10,20,30,50,100}`.
BudgetManager independently admits the proposal; the controller cannot reserve or
spend resources. No valid K under remaining allowance yields `NO_ADMISSIBLE_K`,
not negative K or an unregistered intermediate budget. Fixed K does not depend
on a learned selector. Optional future adaptive adapters wrap a verified artifact;
legacy `PoolAdaptSelector.predict` requires 13 features, whereas `FrozenArtifact`
expects its declared approved schema. Neither is accepted by default.

### CandidateSelector

`select(context, pool: CandidatePool, features: FeatureBundle, k: int) -> SelectionResult`

Output: ordered `selected_document_ids`, strategy ID, optional genuine scorer
identity, alignment digest and selection reasons. Require exactly K distinct IDs
from this pool, integer admissible K, one aligned feature row per document and no
pool mutation. Reject duplicates, foreign IDs, mismatched query/pool IDs,
nonfinite learned scores or unavailable model. No partial selection passed as
success. Fixed Prefix-K reuses `select_rrf_prefix` / fixed `select_exact`; the
adapter takes the query even though prefix selection does not use it.
A future learned adapter calls the frozen scorer and sorts by descending finite
prediction, then original RRF rank, then string document ID. The orchestrator
does not change when the adapter is registered. A missing learned model is
`UnavailableCapability`, never mock predictions or an unlabeled prefix fallback.

### Reranker

`score(context, selected_document_ids, pool, reservation: BudgetReservation) -> RerankResult`

Output: complete aligned finite CE scores for selected IDs, pair keys, cache
hits/misses, dispatched/uncertain pair attempts and timings. Use original CE text
construction and `CrossEncoderReranker.rerank(..., top_k=len(selected))` so its
default top-10 truncation cannot drop score records. Infer only admitted cache
misses and validate all scores/IDs before publishing a successful action.
Shared caches use read-only readers; any new scores go to request/deployment-owned
storage. `ScoreCache` is a key/ordering reference, not a read-only shared adapter.
Timeout/partial output retains conservative spend and marks the action failed;
do not rank an incomplete arbitrary subset as the requested K.

### EvidenceEvaluator

`assess(context, pool, ranking: RankedEvidence, features) -> EvidenceAssessment`

Output: `SUFFICIENT | INSUFFICIENT | CONFLICTING | UNKNOWN`, reason codes,
observable support/coverage/conflict indicators, evidence IDs and assessor
version. Source/text availability, original-intent coverage and conflicting
passages may be assessed by provisional rules; exact thresholds are undecided.
Scores/agreement are signals, not calibrated correctness probabilities.
No qrels/oracle labels/benchmark answers. Missing text, failed assessor or an
unvalidated rule yields UNKNOWN. A proposed LLM assessor would need its own
token/deadline reservation; it is not initially enabled.

### AnswerGenerator

`generate(context, supported_evidence: RankedEvidence, allowance) -> GenerationResult`

Provider-independent input carries original user intent, bounded context, allowed
citation IDs and a fixed prompt/version. Output: answer, citation spans/document
IDs, provider/model/revision, finish reason, usage and measured/unknown cost.
Require SUFFICIENT evidence and time/token allowance. Validate citation IDs
against supplied evidence and quoted spans against documents; syntactic citation
validity is not semantic faithfulness. Never invent a citation or turn UNKNOWN
evidence into a factual answer. Timeout, malformed output, unsupported citations
or insufficient tokens yields structured abstention/error. Provider credentials
come from a secret resolver, never config/trace fields.

### AgentPolicy

`decide(state: AgentState, capabilities, allowance: BudgetView) -> ActionProposal`

Output is one enumerated action plus typed arguments/reasons. It does not execute
tools, select IDs, alter budgets or tune thresholds. BudgetManager/state-machine
guards revalidate the proposal. Illegal/unknown actions, unsupported capabilities
and exhausted limits produce deterministic fallback/abstention, not an LLM-driven
unbounded loop. Reuse existing fixed workflow as S0/S1 structural reference;
bounded state/decision logic is new AG2 work.

### TraceStore

`append(request_id, expected_sequence, event: TraceEvent) -> TraceReceipt` and
`get(request_id, access_context) -> ExecutionTrace`

Owned SQLite transaction or JSONL append with monotonically increasing sequence,
schema version, idempotent event identity and terminal outcome. Reads are
access-controlled and privacy-filtered. Concurrent writers must reject sequence
conflicts; trace failure cannot be represented as a durable successful trace.
If persistence fails, return a safe 503/`TRACE_WRITE_FAILED` with an ephemeral
request ID and no claim of stored evidence. `get` must not expose a different
request's data. Existing `PipelineState`/logging has no such implementation.

## Final ranking rule

For the current active query and current pool, collect **only compatible complete
CE scores** from admitted current/prior actions or valid cache hits. Order those
documents by `(-CE score, original RRF rank, document ID)`; append remaining pool
documents in original RRF rank/ID order. Never add, normalize together or compare
CE and RRF score magnitudes. Return score provenance per document and a ranking
rule ID. Selected/unselected form a disjoint partition for each action; the
current CE-scored set can include earlier actions on the same query/pool.

No reranking means the original RRF order. A rewritten query invalidates the
active CE score view, even for previously seen document IDs. Old scores remain
historical but cannot enter the new ordering. Generation takes the first ten
eligible current-pool documents after the evidence gate. For single-pass K>=10
this is the selected CE prefix; the appended RRF tail is mainly for inspection.
This tiered rule is a design choice to freeze/evaluate, not a quality guarantee.
On a failed action, discard its partial scores and use only a complete earlier
ranking or an explicitly reported RRF fallback; never relabel it as learned S2/S4.
