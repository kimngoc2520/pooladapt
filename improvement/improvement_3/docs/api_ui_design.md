# Proposed API, UI and observability

These are contracts for AG3/AG4, not implemented endpoints or dashboards.
FastAPI/Pydantic and Streamlit/Plotly remain provisional pending compatibility.

## REST boundary

All endpoints are authenticated/authorized according to the eventual deployment;
request IDs do not confer trace access. Validate lengths, enums and caps; reject
unknown fields. No user-supplied model paths, credentials, arbitrary corpus paths,
or unrestricted tool names. Request query text exists in RAM only by default.

**POST /query** JSON request:

```json
{
  "query": "user content, not logged by default",
  "strategy_id": "S0",
  "limits": {"logical_ce_pairs": 100, "ce_attempt_pairs": 100, "retrieval_iterations": 2, "duration_ms": 30000},
  "allow_fallback": false
}
```

Required: nonblank query (max 4,096 characters), registered strategy ID. Limits
are optional positive integer reductions of server caps; CE caps may be zero to
request a no-CE path. Fixed budget/learned model names are deployment strategy
configuration, not arbitrary query overrides. A zero CE cap may produce
abstention if no approved skip rule applies. Query length is a validation limit,
not a performance-tuned threshold.

Response fields (required unless nullable): `request_id`, nullable durable
`trace_id`, `status` (`answered|abstained|failed|timed_out`), nullable `answer`,
`citations` (document ID, evidence reference, answer code-point span and optional
document code-point span), `requested_strategy_id`, `effective_strategy_id`,
`reason_codes`, `termination_reason`, `usage` (logical/unique/attempt/successful/
uncertain CE pairs, iterations, LLM calls and nullable measured tokens/cost),
`latency_ms` and `metric_provenance`. No CE/RRF correctness probability.
Answer/citation bodies are returned to the authorized caller, not persisted in
the default trace. Errors expose safe codes, not stack traces or local paths.

HTTP semantics: 200 answered or planned abstention; 422 malformed input/cap
escalation; 409 registered but inactive strategy/artifact capability; 503 transient
resource/provider/trace unavailability; 504 enforced timeout; 401/403 access
failure. Errors carry request ID, nullable trace ID, reasons and retryability.
Client retries create new requests and cannot bypass global admission/budgets.

**GET /trace/{id}:** access-checked trace-schema response; 404 missing/expired,
403 unauthorized. Pseudonymized IDs remain pseudonymized unless an explicit
authorized in-memory mapping is available; do not promise raw content recovery.

**GET /metrics:** `{window_start, window_end, population, strategy_id, counts,
rates, quantiles, usage, metric_provenance}`; support a bounded registered
strategy/window filter. Include denominators, missing counts, cache regime and
hardware/version labels. Insufficient/no samples yield null, not fabricated
P50/P95/quality. Offline answer correctness requires provenance and is unavailable
for ordinary live requests without authorized evaluation.

**GET /strategies:** schema/version plus entries `{id, budget_mode, selector_id,
active, experimental, required_artifacts, unavailable_reasons, server_limits}`.
Initially fixed-prefix is active only once actual implementations/resources pass
later readiness checks. S2/S4 and adaptive capabilities remain pending genuine
artifacts; AG1 alone makes no strategy executable.

**GET /health:** `{liveness, readiness, dependency_status, resource_identity_status,
worker_status, reason_codes}`. No filesystem secrets or credentials. Readiness
must not construct BM25, encode a corpus, download models or run benchmarks.

## Four UI pages

1. **Chat:** strategy availability, effective caps, answer/citations or abstention,
   explicit fallback and termination reason. No implementation details in the
   ordinary answer flow; advanced trace view is optional.
2. **Interactive Dashboard:** filter strategy/date/cache regime; quality versus
   logical/actual cost, latency distributions, actions, retry/abstention/errors,
   budget violations and overhead. Display measured/illustrative/mock/unavailable
   badges, sample counts and missingness. Never render demo numbers as measured
   scientific improvements or aggregate incompatible hardware/cache regimes.
3. **Candidate Inspector:** current-pool rank, selected flag, reason, compatible
   CE score versus RRF score in separate columns, missing features and source
   schema. CE-free candidates show unavailable CE, not zero. Raw passages are
   visible only with separate authorization and RAM-resident context.
4. **Execution Logs:** ordered transitions/actions/reasons, ledger deltas,
   cancellations, retry progress, evidence statuses, timings and terminal state.
   Pseudonymized IDs and safe errors; no raw prompts, answers or secret fields.

## Trace and privacy contract

The authoritative structural schema is
`../schemas/execution_trace.schema.json`; all traces carry `record_kind` and
every metric carries status/source/unit. Record request/strategy/model/config
identity, ordered state transitions/actions, reason codes, candidate selection
IDs and ranking rule, budget snapshots, per-stage latency, evidence verdict,
citations, errors, fallback and terminal reason. Semantic checks must additionally
reconcile counters and enforce transition/deadline rules; JSON Schema cannot
prove them or verify factual correctness.

Default logging omits raw query, document passages, prompts, answers and citation
text. Use keyed HMAC pseudonyms for query/doc/request correlation, scoped by
deployment/key version; do not log the key or pretend a plain hash of short
queries prevents dictionary attacks. Use a separate cache-content digest for
scientific identity; the trace never substitutes its HMAC for a CE cache key.
Model IDs/revisions and config digests are safe identifiers; no model filesystem
paths, API keys or environment dumps. Sanitize provider exceptions before logging.

Proposed retention is seven days with explicit access control and deletion in
deployment-owned trace storage only; this never authorizes deleting historical
research caches/reports. Raw-content logging requires opt-in policy, purpose,
consent/access/retention review and a separate schema version. Export only
privacy-filtered summaries. Candidate IDs and feature metadata can still be
sensitive; minimize by default. Store event sequence atomically in owned SQLite
or JSONL; persistence/concurrency/durability choices remain implementation gates.
