# Frontend API contract and gap register

## AG4 implementation addendum (2026-12-11)

The original AG4.0 inspection/gap register below is preserved as baseline evidence.
E0–E3 and an empty E4 read-only catalog are now implemented within Improvement 3.
Actual nested shapes are mirrored by `../ui/lib/api/schemas.ts`; Python sidecar
validation is `../api/inspection_schema.py`. No original trace schema was changed.

Implemented GET additions: `/inspection/{request_id}`, `/requests`, `/experiments`,
`/experiments/{id}`. Health adds corpus_capabilities; metrics adds
`extensions.schema_version="ag4-metrics-v1"`. Old traces receive an empty pools
array and SNAPSHOT_NOT_RECORDED_OR_EXPIRED; no retrospective computation occurs.

Sidecar differences from the proposal: actual ranking rows expose score_status
available/unavailable/unselected and cache_status hit/miss/unknown/not_applicable;
unavailable never claims a particular pair failed when only the batch is known.
score_context_id binds the HMAC query/pool references and CE namespace. Candidate
selector_score/selector_identity remain null. Query features use only registered
ct2.4-p2-a1-v1 schema keys; all candidate-eight-v1 values are copied, not recalculated.
local_rrf_margin is this row's RRF score minus the next row's (last row null);
rank_displacement is absolute sparse/dense rank gap, null if a source is absent.
Ranks retain 1-based and native-score semantics from existing producers.

History query keys: limit (1..100, default25), opaque cursor, strategy_id, status,
from_time/to_time (ISO dates normalized UTC), exact request_id and logical budget.
Rows are newest insertion first (single-flight service), rather than the proposed
timestamp/ID cursor. The index covers new AG4 admitted executions, not rejected
requests or backfilled legacy history. Stored limits/service reason/created_at
come from actual execution. Sidecars capped at 4 MiB each/latest100; metadata index
latest10,000. Existing AG3 traces are preserved; time-based trace retention is not
introduced. Request IDs remain identifiers, not authentication.

Metrics extensions contain action_counts/action_denominator/action_definition,
metadata_n/missing_metadata, budget_violations n/count/missing, cache regimes and
UTC hourly time_buckets (start_utc/n/status_counts/retry_count). The same latest
10,000 service observations are selected before strategy/record-kind filtering.
Legacy metadata is counted missing. Cache cohorts are no_reuse/all_reused/mixed/
unknown based on observed logical pairs/hits/attempts; execution_regime stays
unknown, not inferred cold/warm startup. Only observed buckets are returned;
missing periods are not zero-event periods. No live retrieval-quality calculation.

E4's catalog is intentionally empty, with NO_APPROVED_AGGREGATES and 404 for an
unknown ID. It has no arbitrary path reader or benchmark loader. The backend
Pareto helper is tested for metric direction/ties/invalid values; no frontier has
been calculated for unavailable real research results. Any future approved record
must satisfy the typed provenance/cohort schema before charts can use it.

The engine trace's source_commit continues to describe its legacy AG3 baseline;
the AG4 checkpoint manifest identifies the instrumented implementation included
in this commit. Existing config/model hashes preserve their original semantics.

AG4.0 freeze, 2026-12-10. Verified from the local uncommitted AG3 implementation
on `mth/imp3_agentic_system`, HEAD
`13a24d1be0d1d13fec65e1c373a8b9c5be225871`. This is documentation, not an API change.
Paths below are relative to `improvement/improvement_3/` unless stated otherwise.
Actual endpoints and proposed E1-E4 are deliberately separate contracts.

## Verification basis

Read `api/{schemas,routes,service,dependencies,app,local_resources}.py`, engine
state/orchestrator/budget/evidence, retrieval/reranker adapters, trace/metrics/
storage, AG1 schema plus additive AG3 schema, README, AG3 report/manifest and saved
real-model response, warm response, trace and metrics. No inference was run.
AG3 reports 106 unique passing tests; this task inspected existing evidence,
not a new test run. The real-model smoke used 100 fictional documents and pinned
offline dense/CE weights, with 20 logical/attempted pairs in two rounds; its warm
request reused 20 scores with zero new attempts. These establish engineering
behavior, not benchmark quality or production performance.

Live smoke response has 100 final-pool candidates. It does not expose all pool
features: candidate dictionaries contain only `id`, original `rank`, `rrf_score`
and optional `reranker_score`. `evidence[]` contains richer metadata/text for at
most the context top-K, only on engine completion. Never extrapolate it to the
whole pool. `selection_rounds[]` contains cumulative round/action/reason/raw IDs,
without pool IDs. On retrieval retry, `candidates[]` retains only the final pool.

## Implemented HTTP routes

- `POST /query`: strict QueryRequest; 200 QueryResponse for evidence_only,
  answered and planned abstention. Execution failure returns full QueryResponse
  with HTTP 503, timeout with 504. Decode these useful bodies even on non-2xx.
- `GET /trace/{request_id}`: SQLite store envelope `{schema_version:
  "ag3-service-v1", engine_trace, service}`; service can be null before finishing.
  404 `{"detail":"TRACE_NOT_FOUND"}`, 503 `TRACE_UNAVAILABLE`.
- `GET /metrics?strategy_id=S0..S4&record_kind=measured|mock|illustrative`:
  record_kind defaults measured. Strategy optional. Latest 10,000 persisted
  observations are selected BEFORE filtering, not 10,000 per strategy.
- `GET /strategies`: version `ag3-strategies-v1`, server_limits and entries.
- `GET /health`: liveness/readiness, registered_corpora and deployment notes.

There are no implemented `/corpora`, `/requests`, `/inspection`, `/experiments`,
streaming, cancellation or idempotency endpoints. FastAPI's generated OpenAPI is
not a replacement for inspecting nested `dict[str, Any]` response shapes.

Admission errors are `{request_id:string, trace_id:null, status:"error",
detail:safeCode}`; this ID need not identify a persisted trace. Generic failures
can omit request_id. Validation is 422 `{detail:"INVALID_REQUEST",fields:
(string|number)[][]}`; no raw rejected values. Other envelopes include 403
`CROSS_ORIGIN_DISABLED`, 413 `REQUEST_TOO_LARGE`, 409 capability unavailable,
422 `SERVER_LIMIT_EXCEEDED`, 503 `ADMISSION_LIMIT`/`TRACE_WRITE_FAILED`/
`RESOURCE_UNAVAILABLE`. Do not render arbitrary exception text or HTML.

## Request contract and control ownership

All request models forbid extras and enforce strict types. JSON booleans are not
integers; numeric strings are invalid. Query is 1..4096 characters, not all
whitespace; preserve exact text submitted (cache identity uses exact query).
`corpus_id`: 1..64 characters, `^[A-Za-z0-9_-]+$`, default `local`.
`strategy_id`: S0..S4, default S3. `generation_mode`: evidence_only (default) or
answer. `allow_fallback`: boolean, default false.

`limits` is optional and can contain only:

- `logical_ce_pairs`: integer 0..1000, schema default 100; cumulative logical
  selections including compatible cache hits. UI label: Maximum logical CE pairs.
- `ce_attempt_pairs`: integer 0..1000, schema default 100; maximum new dispatched
  CE pair attempts, including failed/uncertain work. UI label: Maximum CE attempts.
- `retrieval_iterations`: integer 1..10, schema default 2; includes initial retrieval.
- `selection_rounds`: integer 1..20, schema default 5; cumulative across pools.
- `duration_ms`: integer 1..120000, schema default 30000; cooperative duration.

IMPORTANT: omitted limit fields are replaced by deployment limits in service.py;
the Pydantic defaults do not override a deployment's omitted-field values. An
explicit value may only reduce the server cap. Effective maximum is the lesser
of schema bound and `/strategies.server_limits.<name>`. Default ServiceLimits are
100 logical/attempt pairs, 2 retrieval iterations, 5 selection rounds, 30000ms.

Read-only server settings: `fixed_k` (default 10, unlike standalone engine's 20),
`policy_actions` (default 20), `full_fallback_enabled` (false),
`external_generation_authorized` (false). Corpus retriever/models/evaluator,
reformulations, generator, CE namespace and resource initialization are also
server-owned. Context top-K=10 is not request-configurable. No client thresholds,
model paths, API keys, selector weights or arbitrary rewritten query controls.

Corpus IDs already come from `/health.registered_corpora`, so a new `/corpora`
endpoint is unnecessary for the basic picker. Strategies' active flag is global
registration readiness, not per-corpus provider/rewriter readiness. Proposed E0
below supplies those conditional capability details. Before E0, answer mode stays
disabled; retrieval rounds explain retries may not be configured.

## TypeScript specification (not generated or implemented)

Pydantic's `dict[str, Any]` is represented as unknown at the wire boundary;
the narrower observed shapes below require Zod validation before rendering.
Absence is distinct from explicit null. Do not mark observed nested fields as
guaranteed by Pydantic merely because an example has them.

```ts
type StrategyId = 'S0' | 'S1' | 'S2' | 'S3' | 'S4';
type RecordKind = 'measured' | 'mock' | 'illustrative';
type ExecutionStatus = 'evidence_only' | 'answered' | 'abstained' | 'failed' | 'timed_out';
type JsonMap = Record<string, unknown>;
interface RequestLimits {
  logical_ce_pairs?: number; ce_attempt_pairs?: number;
  retrieval_iterations?: number; selection_rounds?: number; duration_ms?: number;
}
interface QueryRequest {
  query: string; corpus_id?: string; strategy_id?: StrategyId;
  limits?: RequestLimits; generation_mode?: 'evidence_only' | 'answer';
  allow_fallback?: boolean;
}
interface QueryResponseWire {
  request_id: string; trace_id: string | null; status: ExecutionStatus;
  answer: string | null; citations: string[];
  evidence: JsonMap[]; candidates: JsonMap[]; selection_rounds: JsonMap[];
  requested_strategy_id: string; effective_strategy_id: string | null;
  actions: JsonMap[]; usage: JsonMap; latency_ms: Record<string, number | null>;
  evidence_assessment: JsonMap; termination_reason: string; fallback_used: boolean;
  generation: JsonMap; models: JsonMap; config_sha256: string; record_kind: string;
}
interface CandidateObserved {
  id: string; rank: number; rrf_score: number; reranker_score?: number;
}
interface EvidenceObserved extends CandidateObserved {
  title?: string; text?: string; score?: number;
  bm25_rank?: number | null; bm25_score?: number | null;
  dense_rank?: number | null; dense_score?: number | null;
}
interface SelectionRoundObserved {
  round: number; action: string; reason: string; document_ids: string[];
}
interface BudgetSnapshot {
  logical_limit: number; logical_spent: number; logical_reserved: number;
  logical_remaining: number; ce_attempt_limit: number;
  ce_attempts_dispatched: number; ce_attempts_reserved: number;
  ce_attempts_remaining: number; unique_pairs: number; successful_pairs: number;
  uncertain_pairs: number; retrieval_iterations: number;
  retrieval_iteration_limit: number; policy_actions: number; llm_calls: number;
  llm_tokens_reserved: number; remaining_duration_ms: number;
}
interface UsageObserved extends BudgetSnapshot {
  cache_hits: number; selection_rounds: number;
  stage_latency_ms: Record<string, number>;
  input_tokens: number | null; output_tokens: number | null; monetary_cost: null;
}
interface ModelIdentity {
  model_id: string; revision: string | null; weights_sha256: string | null;
  identity_status: 'config_declared' | 'verified_loaded' | 'unavailable';
  feature_schema_id: string | null;
}
interface Models {
  dense: ModelIdentity; cross_encoder: ModelIdentity;
  budget_controller: ModelIdentity | null; candidate_selector: ModelIdentity | null;
  generator: ModelIdentity | null;
}
interface MetricValue {
  value: number | null; status: RecordKind | 'unavailable'; unit: string;
  source: string; currency?: string | null; price_date?: string | null;
}
interface TraceEvent {
  event_id: string; sequence: number; elapsed_ms: number;
  phase: 'admitted' | 'dispatched' | 'completed' | 'failed' | 'internal' | 'terminal';
  state_before: string; state_after: string; action: string | null;
  reason_codes: string[]; pool_id: string | null; pool_document_ids: string[];
  query_reference: string; selected_document_ids: string[]; requested_k: number | null;
  ranking_rule_id: string;
  feature_schema_ids: { query_pool: string | null; candidate: string | null };
  budget_before: BudgetSnapshot; budget_after: BudgetSnapshot;
  stage_latency: MetricValue;
  evidence: {status: string; assessor_version: string | null; reason_codes: string[];
    document_ids: string[]; indicator_provenance: string};
  error: {safe_code: string; stage: string; retryable: boolean} | null;
}
interface EngineTrace {
  schema_version: 'ag1-trace-v1' | 'ag3-trace-v1'; request_id: string;
  record_kind: RecordKind; id_encoding: 'hmac_sha256' | 'public_approved';
  source_commit: string; config_sha256: string; corpus_sha256: string;
  requested_strategy_id: StrategyId; effective_strategy_id: StrategyId | null;
  models: Models; state: string; outcome: string; termination_reason: string | null;
  ranking_rule_id: string; events: TraceEvent[]; final_budget: BudgetSnapshot;
  metrics: Record<string, MetricValue>; citation_document_ids: string[];
  fallback_used: boolean; trace_complete: boolean;
}
type Stage = 'retrieval' | 'selector' | 'reranker' | 'generation' | 'end_to_end';
type Counter = 'logical_spent' | 'unique_pairs' | 'ce_attempts_dispatched' |
  'successful_pairs' | 'uncertain_pairs' | 'cache_hits' | 'selection_rounds' |
  'retrieval_iterations' | 'llm_calls';
interface ServiceObservation {
  record_kind: RecordKind; status: ExecutionStatus; strategy: StrategyId;
  retry: boolean; fallback: boolean; usage: Record<Counter, number>;
  latency_ms: Record<Stage, number | null>; budget_utilization: number | null;
  input_tokens: number | null; output_tokens: number | null;
  generation_status: 'evidence_only' | 'answered' | 'error' | 'not_requested';
}
interface TraceResponse {
  schema_version: 'ag3-service-v1'; engine_trace: EngineTrace;
  service: ServiceObservation | null;
}
interface ServerLimits extends Required<RequestLimits> {
  fixed_k: number; policy_actions: number; full_fallback_enabled: boolean;
  external_generation_authorized: boolean;
}
interface StrategiesResponse {
  schema_version: 'ag3-strategies-v1'; server_limits: ServerLimits;
  entries: {id: StrategyId; active: boolean; budget_mode: string; selector_id: string;
    experimental: boolean; unavailable_reasons: string[]; conditions: string[]}[];
}
interface HealthResponse {
  liveness: boolean; readiness: boolean; registered_corpora: string[];
  worker_status: string; dependency_status: string; resource_identity_status: string;
  reason_codes: string[];
}
interface Quantiles {n: number; missing: number; p50: number | null; p95: number | null}
interface Rate {numerator: number; denominator: number; value: number | null}
interface MetricsResponse {
  population: {n: number; record_kind: RecordKind; strategy_id: StrategyId | null; window: string};
  strategy_distribution: Partial<Record<StrategyId, number>>;
  status_counts: Partial<Record<ExecutionStatus, number>>;
  usage_totals: Record<Counter, number>; latency_ms: Record<Stage, Quantiles>;
  rates: Record<'retry' | 'fallback' | 'error' | 'abstention', Rate>;
  budget_utilization: {n: number; mean: number | null};
  retrieval_quality: {status: 'unavailable'; reason: string}; monetary_cost: null;
  latency_scope: string; admission_and_validation_rejections: Record<string, number>;
}
type ApiError = {detail: string; status?: 'error'; request_id?: string;
  trace_id?: null; fields?: (string | number)[][]};
```

Future implementation must constrain enum values to the checked-in JSON schema
where applicable, enforce finite numbers and integer bounds, and tolerate additive
response keys while rejecting malformed known fields. Requests remain strict.
Nested optional values are parsed into a display model with `null` plus availability
reason, retaining the distinction in the validated wire object. Unknown schema
versions produce a compatibility state, not silently reinterpreted charts.

## Field dictionary and component mapping

Conventions: Q = POST response, T = trace response, M = metrics, H = health,
S = strategies. `[]` denotes array elements. All Q fields are live-only; T/M are
privacy-filtered durable data. Nullability below describes implemented semantics;
Q nested dictionaries are structurally untyped in Pydantic as noted above.

### Execution controls, readiness and identity

- Corpus picker: H.`registered_corpora[]`, string, non-null, ID/no units,
  registered aliases only. H.`readiness`/`liveness`: boolean, non-null; readiness
  means at least one registered corpus, not a GPU probe. H status strings and
  `reason_codes[]`: non-null strings, informational, no private paths.
- Strategy controls: S.`entries[].id/active/budget_mode/selector_id/experimental/
  unavailable_reasons[]/conditions[]`: string/bool/string/string/bool/string[]/
  string[], non-null, unitless. Source is declared availability; never infer
  learned model readiness from a selector_id label. S2/S4 currently say prefix
  in that metadata but remain inactive; the inactive reason takes precedence.
- Limits: S.`server_limits` fields as interface above; integer counts or ms,
  booleans for permission flags, non-null, public deployment metadata. Q request
  controls as defined above. No per-corpus capability fields exist (E0).
- Request links: Q.`request_id`, T.`engine_trace.request_id`: string non-null
  opaque request IDs; Q.`trace_id`: nullable string (currently equal to request_id
  on completed persisted execution). Never use an admission ID as a trace ID.
- Strategy badges: Q.`requested_strategy_id` string, `.effective_strategy_id`
  string|null; T.`engine_trace` equivalents; M population filter strategy nullable.
- Status and termination: Q.`status/termination_reason/fallback_used`: enum/string/
  boolean non-null; T.`service.status/fallback` for actual service outcome;
  T.`engine_trace.state/outcome/termination_reason/fallback_used` describes engine
  only. Trace termination may be null while running. Engine fallback_used has
  broader legacy meaning; use service fallback for executed full fallback.
- Provenance: Q.`record_kind/config_sha256/models`, T.`engine_trace.record_kind/
  source_commit/config_sha256/corpus_sha256/models`: strings/identity maps, hashes
  unitless; model revision/weights/schema IDs nullable, optional component identities
  nullable. Do not upgrade config_declared to verified_loaded in the UI.

### Playground result and Inspector fields

- Answer: Q.`answer`, string|null, raw text, live transient only; evidence_only
  must render null honestly. Q.`citations[]`: string IDs, non-null array possibly
  empty, live; no inline span/factuality guarantee. Durable `citation_document_ids`
  are HMAC references, not an answer recovery mechanism.
- Evidence: Q.`evidence[]`, object array, empty if engine did not complete;
  `.id` string, `.title/.text` optional strings (corpus-dependent), live sensitive
  content only; optional ranks/scores follow the Observed interface. Q evidence
  is top-context subset, not pool-wide data.
- Candidate ID: Q.`candidates[].id`, string non-null, raw registered document ID,
  live only. T.`engine_trace.events[].pool_document_ids[]` and
  `.selected_document_ids[]`: non-null strings, HMAC, durable; no raw join exists.
- Original rank: Q.`candidates[].rank`, integer non-null, 1-based original RRF
  rank, NOT final rank. Final rank is Q array index+1, backend's final order.
  T event `.pool_document_ids[]` order supplies original RRF order; no final
  score/rank snapshots exist in T. E1 required for durable slopes.
- RRF: Q.`candidates[].rrf_score`, finite number non-null, native RRF units,
  not a probability. CE: Q.`candidates[].reranker_score`, optional finite number,
  absent if no compatible score; native CE units, signed values valid. Both
  live-only. Selector scores absent everywhere until actual integration.
- Sparse/dense: Q.`evidence[].bm25_rank/bm25_score/dense_rank/dense_score` may be
  absent or null; rank integers 1-based, score native units. No corresponding
  fields in Q candidates or T. E1 required for all retained candidates.
- Features: T event `.feature_schema_ids.candidate/query_pool` strings|null
  indicate schema identity only. Candidate eight numeric feature values and
  query_pool values exist internally but are NOT exposed; E1 required.
- Pool identity: T event `.pool_id` string|null and `.query_reference` string,
  HMAC references unitless; a context is `(pool_id,query_reference,CE identity)`.
  Q candidates and selection rounds have no pool identity. Never join across
  retries by raw ID alone. Retrieval count from event budget iterations is integer.
- Selection round: Q.`selection_rounds[].round/action/reason/document_ids[]`:
  integer/string/string/string[], non-null, request-global ordinal and raw IDs;
  trace admitted rerank events yield derived ordinals with HMAC IDs and pool.
- Cache status per candidate: absent; E1 required. Q.`usage.cache_hits` is an
  aggregate integer, not permission to label any particular document reused.
- Score failures: Q CE absence cannot distinguish unselected, failure or late
  discarded output. T event error is stage-level. E1 adds per-candidate state
  when actually observed, otherwise unknown; no fabricated failure attribution.

### Budget, trace and latency

- Q.`usage` BudgetSnapshot keys, T.`engine_trace.final_budget` and each event's
  `budget_before/budget_after`: non-null nonnegative integers for count/limit/
  remaining fields, `remaining_duration_ms` nonnegative number in ms. Logical
  spent charges all selected pairs, even cache reuse. `unique_pairs` counts exact
  pair identities within request; it is not unique raw documents across rewrites.
- `ce_attempts_dispatched` = new physical pair attempts, not batched HTTP calls
  or successful computations; `successful_pairs` and `uncertain_pairs` are separate.
  No refunds for failed uncertain work. At termination successful+uncertain = attempts.
- Q.`usage.cache_hits/selection_rounds` non-null integer counts;
  `.stage_latency_ms.<stage>` optional numeric measured ms; `.input_tokens/
  output_tokens` nullable integers; `.monetary_cost` null. Service observation
  usage contains only Counter keys, no limits or remaining fields.
- Trace aggregate cache hits = logical_spent - attempts in this no-hidden-retry
  implementation. Event deltas require contiguous snapshots; do not sum repeated
  cumulative values or count selected IDs in both admitted and completed events.
- Graph T.`engine_trace.events[]`: fields exactly as TraceEvent above, event IDs
  and sequence non-null, elapsed_ms numeric ms, action nullable, reason arrays,
  state/phase non-null. `.evidence` status/version/reasons/IDs/provenance includes
  nullable assessor_version; no calibrated numerical correctness score exists.
- Event `.stage_latency.{value,status,unit,source}`: value number|null, unit ms;
  null if not collected. `.error`: nullable safe_code/stage/retryable object.
  Never render internal exceptions. Terminal reason comes from engine and service
  sources separately; per-service termination reason is NOT in stored summary.
- Q.`latency_ms` and T.`service.latency_ms`: retrieval/selector/reranker/generation/
  end_to_end in ms, number|null. Null = unexecuted/unavailable, zero = measured
  zero. Service end-to-end includes admission through engine persistence and
  generation, excludes final metrics commit/serialization/network. Engine metrics
  end earlier; do not substitute without a scope label. No actual queue duration
  available. Browser wall time may be shown separately as browser elapsed.
- Q.`generation.status/provider/model_id/input_tokens/output_tokens/error_code`:
  status string non-null, others nullable strings/integers; actual provider identity
  only if configured, no credentials. T service retains only generation_status,
  token counts and llm_calls; no answer/provider errors. Use generation identity
  in Q rather than assuming engine `.models.generator` records service generation.

### Overview and Live Metrics

- M.`population.n/record_kind/strategy_id/window`: integer/string/string|null/
  string, non-null except strategy. n is persisted executed observations in bounded
  window, not all received requests; no timestamp or lifetime total.
- M.`usage_totals.<Counter>`: non-null integer, pairs/counts; mean logical =
  logical_spent/n if n>0. Cache ratio = cache_hits/logical_spent if >0. Counter
  gaps are compatibility errors, not zero. Absent keys in partial count maps
  (`status_counts`, `strategy_distribution`) mean 0 within a valid population.
- M.`latency_ms.<Stage>.n/missing/p50/p95`: integer/integer/number|null/number|null,
  ms for quantiles, linear interpolation at `(n-1)*p` over present values.
- M.`rates.<retry|fallback|error|abstention>.numerator/denominator/value`: int/int/
  number|null; fractions. Retry means >1 retrieval iteration, not >1 selection
  round. Error means failed or timed_out. Denominator = executed population n.
- M.`budget_utilization.n/mean`: integer and number|null, fraction, arithmetic
  mean of per-request logical_spent/limit, excludes zero-limit requests.
- M.`admission_and_validation_rejections`: safe code -> integer; separate
  process-local counters, not strategy/population-filtered persisted counts.
- M.`retrieval_quality.status/reason` explicitly unavailable; `.monetary_cost`
  null; `.latency_scope` string. No live retrieval quality, action counts, violation
  count, dated trends, cache-regime cohort or request history exists (E2/E3).

## Minimal proposed extensions (not implemented)

### E0 — Add corpus capabilities to existing health response

Add optional `corpus_capabilities: Record<corpus_id,{generation_ready:boolean,
retry_ready:boolean,reason_codes:string[]}>`, plus optional deployment/config
identity. No paths, prompts or credentials. Generation_ready means both owner
authorization AND generator registered, not merely a global flag. Basic picker
continues using existing registered_corpora; do not create a redundant endpoint.

### E1 — Versioned sanitized inspection sidecar

Propose `GET /inspection/{request_id}` returning `schema_version:
"ag4-inspection-v1"`, request_id, record_kind, models/config/corpus hashes,
ranking_rule_id, availability reasons and `pools[]`. New executions only: existing
records return metadata-unavailable, never reconstructed scores or another inference.
Preserve the strict AG1/AG3 trace schema unchanged; save a separately validated
whitelist sidecar alongside the trace. This is bounded metadata instrumentation,
not reranking or selector logic changes. Existing responses remain unchanged.

Proposed JSON paths and types (all public metadata is pseudonymized):

- `pools[].pool_id/query_reference`: non-null HMAC strings matching T references;
  `retrieval_iteration`: integer >=1; `candidate_schema_id/query_pool_schema_id`:
  string|null; `query_pool_features`: record of finite number|null, schema names
  allowlisted (no query text); `degraded`: boolean.
- `pools[].candidates[].document_id`: request-local HMAC string, not a raw ID;
  `original_rrf_rank`: integer 1..100; `rrf_score`: finite native number;
  `bm25_rank/dense_rank`: integer|null, with absent-source membership flags
  `in_bm25/in_dense`: boolean|null to distinguish unknown from absent;
  `bm25_score/dense_score`: finite number|null in native units.
- Candidate `features`: whitelisted schema name -> finite number|null;
  `selector_score`: number|null and `selector_identity`: model|null (null until
  genuine integration). No selector score fabricated for prefix selection.
- `pools[].rounds[]`: `round` request-global integer, `event_sequence` integer,
  `action/reason`: strings, `selected_document_ids`: HMAC string[],
  `budget_before/budget_after`: BudgetSnapshot, `ranking[]` with `document_id`,
  `final_rank` integer, `ce_score` finite number|null, and score context identity.
- Per selected candidate round outcome: `score_status` enum unselected/available/
  failed/unavailable/unknown; `cache_status` hit/miss/unknown/not_applicable;
  `score_source` new/reused/unknown|null. Derive only from actual adapter outcomes;
  a batch failure may leave individual outcome unknown. No private exception text.

CE compatibility binds exact active query, actual document content, corpus,
model revision/weights, tokenizer and preprocessing namespace. Expose a safe
opaque `score_context_id` per context, not raw query or document-text digests
intended for public lookup. Historical rank snapshots must cover all actual pool
members (<=100) and <=20 selection rounds/request, with bounded sidecar size.
Use the same engine HMAC mapping before its key is discarded; do not persist the
key or raw-ID mapping. No join via positional guesses between raw Q and T IDs.
Live raw evidence remains transient and separate from durable inspection.

E1 requires explicit implementation and privacy-schema tests during later work;
it is not achievable by adding an endpoint over current SQLite content alone.
No retroactive data backfill. New feature export is schema-allowlisted and omits
any text-bearing feature; access control/retention applies like traces.

### E2 — Bounded request index and service summary metadata

Propose `GET /requests?cursor=&limit=25&strategy_id=&status=&from=&to=` with
opaque cursor, maximum 100, consistent reverse timestamp/request-ID ordering.
Response `{schema_version:"ag4-requests-v1",items:RequestSummary[],next_cursor:
string|null}`. Store safe metadata at execution time, not extracted from raw logs.

Each item: `request_id/trace_id` string, `created_at` ISO UTC string|null,
`requested_strategy_id/effective_strategy_id` strategy/string|null,
`status` ExecutionStatus, `logical_limit/ce_attempt_limit` integer|null,
`logical_spent/ce_attempts_dispatched/cache_hits` integer,
`latency_ms` number|null, `termination_reason` safe code|null,
`record_kind` enum. Bounds/counts units pairs; latency ms. Old records may have
null timestamp/service reason; never replace engine reason with a false service
reason. Add these as a versioned summary extension; current strict
validate_observation rejects extra keys, so extend validator/storage intentionally
or keep a separate metadata table. No raw query/answer/document fields.

Index only admitted persisted executions; do not imply coverage of rejected or
lost responses. Requests require access authorization before multi-user/cloud
use; local single-user can retain current boundary. Historical sessions become
searchable only when metadata supports them. Existing trace route remains lookup.

### E3 — Add bounded, explicitly scoped operational metrics

Extend GET metrics additively with `extensions` version `ag4-metrics-v1`:

- `action_counts`: admitted action -> count, explicit counting rule/denominator;
  derived from traces, not strategy distribution. Terminal admitted actions included;
  null actions excluded. Keep bounded window consistent with population.
- `budget_violations:{n,count,missing}`: validated observations vs limits, count
  is observed inconsistencies, not rejected cap escalation; null count when not
  evaluated. Do not assume zero because enforcement is designed to prevent it.
- `regimes[]:{regime,definition,n,usage_totals,latency_ms}`: cold/warm/mixed/unknown
  with explicit model/index lifecycle and cache-condition metadata. No post-hoc
  cold assignment from cache hits or elapsed time. Unknown valid for old records.
- `time_buckets[]:{start_utc,end_utc,n,status_counts,retry_count}` and population
  scope: UTC timestamps, integer counts, empty rates null. Add bounded time range
  and bucket parameters only with a defined maximum response size/retention.

These additions require timestamp/regime instrumentation and schema changes to
the separate summary, not just frontend aggregation. No latency percentiles
estimated from percentile-of-percentiles. Current snapshot remains available.

### E4 — Approved aggregate experiment catalog

Propose GET `/experiments` (bounded manifest index) and `/experiments/{id}` (one
validated aggregate). Optional smaller first implementation: an explicitly reviewed
server-only static aggregate manifest instead of endpoints, using the same schema.
No generic path parameter, directory walker or browser filesystem access. The
initial allowlist is EMPTY; no artifact was approved or benchmark file opened here.

Required record fields: `id`, `schema_version`, `source_stage`, `dataset`, `split`,
`sample_count`, `method`, `budget`, `models` with revisions/hashes,
`cost_definition/cost_unit`, `hardware`, `execution_regime`, `metric_definitions`,
`quality` (nullable nDCG@10/Recall@10/MRR@10), `cost` (nullable pair/latency measures),
`budget_utilization` nullable, optional selection overhead/answer quality with
definitions, `provenance:{artifact_id,sha256,source_commit,approval_status}`.
Missing values explicit null with reason; no invented CI, domain or run date.
Record units/ranges validated per metric; counts integer, times ms, fractions
0..1. Dataset/split/model/regime/hardware/sample/evaluation protocol define
comparison cohorts; differences require separate panels or explicit annotation.

Backend/catalog preparation supplies a verified `comparison_cohort_id` and Pareto
membership for each selected cost/quality pair (or a read-only backend computation
over approved aggregates). Browser only filters/displays; it does not become the
authority for research computations. Dominance maximizes quality/minimizes cost,
one strict improvement, ties retained. Vitest fixtures test display compatibility;
Pytest tests authoritative dominance/provenance ingestion when implemented.

## Request identity and privacy rules

One explicit Playground submit -> one POST. Store the response under
`['execution', request_id]` in a root TanStack Query cache; route links carry only
request_id. Cache raw answer/evidence in memory, at most 10 executions/30 minutes,
with explicit Clear; no localStorage, persistence plugin, browser analytics,
SSR shared cache, URLs containing query text or server request-body logs. On hard
reload raw content is unavailable by design. Fetch T/E1 metadata by GET; never
rerun inference to rebuild a lost result. Without E1, show restricted inspection
instead of silently joining HMAC and raw identifiers. Direct trace links work
with pseudonymous event data and no query recovery.

SQLite owned files contain traces and strict numerical summaries. No raw prompts,
passages, answers, citation text, credentials or stacks in logs/exports. Engine
HMAC keys are ephemeral per execution, so identical documents across requests do
not have stable pseudonyms. A random request ID is NOT authentication. Preserve
this distinction in proxy, UI and future access controls. E1/E2/E3 are new metadata
retention surfaces needing explicit allowlists and future tenancy enforcement.
