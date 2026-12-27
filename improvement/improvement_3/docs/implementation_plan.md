# Implementation plan and decision gates

## AG1: this delivery

Specify components, eight integration contracts, the bounded state/action model,
RQ6 protocol, REST/UI/trace contracts and read-only resource configuration. Inspect
source and installed distribution metadata only. Validate design syntax, internal
references and schema structure; these checks are not system execution or pilot
evidence. See the repository-root AG1 report/manifest for actual checks and hashes.

## AG2: decision engine, only after separate authorization

1. Verify machine-local resource paths and model/corpus/cache identities without
   calling `DenseRetriever.__init__` or a query-loading dataset wrapper.
2. Introduce thin typed adapters and the state machine under existing `src/agent/`
   and `src/pooladapt/` responsibilities. Reuse retrieval/reranking source; do not
   replace it. Freeze contract tests with invented IDs and injected deterministic
   components, explicitly marked as tests rather than trained models.
3. Implement atomic per-request/global budget reservations, cache-aware pair keys,
   monotonic deadlines and deadline-capable worker isolation. Test timeout,
   concurrent requests, cache hits/misses, rewritten queries and uncertain calls.
4. Implement fixed K/prefix first. Keep learned-selector and adaptive-controller
   registration independent. Missing artifacts make those capabilities inactive.
5. Implement evidence/reason codes, one bounded retrieval retry and abstention;
   threshold choices need a later Development protocol. Do not enable a learned
   strategy merely to complete an interface test.

AG2 exit: all policy and ledger invariants hold on synthetic contract tests;
timeout containment and read-only sharing are demonstrated. A synchronous timeout
wrapper alone does not meet the hard-deadline criterion.

## Later stages, not authorized here

- **AG3:** provisional FastAPI/Pydantic contracts, provider-independent generation,
  citation validation, cancellation and owned trace persistence; verify installed
  dependency compatibility before selecting versions or installing anything.
- **AG4:** provisional Streamlit/Plotly four-page UI, safe trace views and measured
  metric provenance; no benchmark-driven dashboard claims.
- **AG5:** independently authorized integration, three-scenario functional pilot,
  then locked Development/final evaluation as specified in the evaluation protocol.
  Learned-selector comparisons require genuine frozen 2B artifacts; CS4/CS5 need
  their own approvals. Final held-out data are not a threshold-development source.

## Decisions still open

Evidence rules and operating thresholds; retriever rewrite provider and safety;
worker cancellation architecture and supported deployment hardware; generation
provider/model, prices and retention controls; dependency versions; learned model
availability; pilot quality margins and statistical endpoint hierarchy. Proposed
limits in the YAML are engineering examples, not approved scientific thresholds.
