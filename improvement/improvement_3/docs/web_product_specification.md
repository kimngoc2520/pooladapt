# PoolAdapt Studio: web product specification

AG4.0 planning freeze, 2026-12-10 (Asia/Saigon). Status: specification complete;
implementation approval pending. No UI exists yet. This document supersedes the
provisional Streamlit/four-page proposals in AG1 for frontend planning only.
The [API contract](frontend_api_contract.md) owns field semantics and gaps;
the [architecture](frontend_architecture.md) owns implementation design; the
[roadmap](ag4_implementation_plan.md) owns delivery and tests.

## Product and scope

PoolAdapt Studio is an English-language AI Research & Evaluation Platform for
candidate-level selective reranking in Agentic Hybrid RAG. Its primary research
view is the candidate pool, followed by recorded agent decisions and quality-cost
comparisons. It must explain same-pool incremental selection, cumulative budgets,
compatible CE score reuse and retrieval retries without claiming demonstrated
quality gains. The router invokes retrieval, selection and reranking; it does not
implement candidate selection. All research computation remains in Python.

Required: six routes, actual completed execution data, explicit unavailable
states, all 17 specified visualization slots, reproducible provenance, and safe
navigation between views of one request. A conditional chart is complete as an
honest unavailable state until its dependency is satisfied. Optional: sanitized
export, cross-domain/answer-quality charts when verified, and recent executions
after a listing endpoint exists. Streaming, training, benchmark execution,
deployment and real external generation validation are outside AG4.

S0 is static prefix, S1 is full reranking conditional on a 100-row pool and
sufficient budgets, S3 is bounded prefix orchestration. S2/S4 are disabled pending
genuine Improvement 2B selector integration. S3 must not be labeled a learned
selector or a proven adaptive-budget method. Small actual pools show their actual
size; never pad a grid to 100 fictional documents.

## Sitemap and textual wireframes

Every page shares `[collapsible sidebar | header: title, readiness, theme]`.
Request-specific views share `?request_id=<32 lowercase hex characters>`; Inspector
also accepts a non-sensitive pool reference. Links issue GETs only.

### Overview `/`

Wireframe: `[research introduction + Playground/Experiments links] -> [static
architecture diagram] -> [backend/resource and strategy readiness] -> [V14 KPI
cards] -> [V15 actions | V16 reuse] -> [V17 trends] -> [recent executions]`.

Explain BM25 Top-100 + dense Top-100 -> RRF(k=60), pool <=100 -> PoolAdapt subset
-> CE -> evidence/optional generation. Clearly label this diagram as architecture,
unlike the recorded graph on Agent Trace. Cards include observed request count,
mean logical pairs, P50/P95, cache ratio, retry/fallback/abstention/error rates and
an unavailable budget-violation card until measured. Registration readiness does
not prove every model or generation provider is ready. Keep heavy charts collapsed
or lazy loaded. Recent executions need the proposed request index.

### Playground `/playground`

Wireframe: `[query + registered corpus + strategy] -> [logical budget | advanced:
attempt budget, rounds, duration, fallback, generation] -> [Run, execution state]
-> [answer OR evidence OR abstention/error] -> [usage, latency, reason, identity]
-> [Inspect candidates | View trace]`.

Use health corpus IDs, strategy conditions and server limits. Fixed initial batch
`fixed_k` is read-only deployment configuration. Selection/retrieval round limits
are configurable reductions; retries also require registered reformulations.
Show answer mode only when corpus capability is known, otherwise disable it with
an explanation. Fallback requires both server and client permission. S2/S4 remain
visible disabled with reasons. An evidence-only result has no generated answer;
render returned evidence safely as text. Citations are supplied IDs, not invented
URLs or proof of factual support. Always show status, request/trace identity,
logical/attempt/success/uncertain counts, cache hits, rounds, remaining budget,
service latency and termination reason. Show no trace link for null `trace_id`.
Validation errors preserve the editable form in memory without logging its query.

### Candidate Inspector `/inspector`

Wireframe: `[request identity + pool/retrieval-context selector] -> [V01 pool grid
and round scrubber | selected candidate detail drawer] -> [sortable/filterable
candidate table] -> [V02 movement | V03 overlap] -> [V04 distributions | V05
features] -> [pool/query feature schema and values]`.

Grid order is original RRF rank, independent of table sorting and final rank.
Use actual pool membership. State has separate dimensions: selected round,
previously scored at the chosen round, score availability, and compatible cache
reuse. A null CE score cannot distinguish unselected from failed; label unknown
where provenance is absent. Rounds are cumulative request rounds grouped within
retrieval contexts, never treated as new pools. Candidate details show only
available ID/pool, sparse/dense ranks and scores, RRF rank/score, features, selector
score, CE score, final rank, selection round and cache status. Missing stays N/A.
Do not reconstruct features from document text. A score distribution never shares
a numerical axis across RRF, sparse, dense, selector and CE domains. Final ranking
is the compatible CE tier followed by the original RRF tail, not a fully CE-scored
pool. Historical pools and per-document cache outcomes require extension E1.

### Agent Trace `/agent-trace`

Wireframe: `[request + engine/service outcome badges] -> [V06 event graph | node
detail drawer] -> [V07 budget timeline] -> [V08 latency breakdown] -> [event list]`.

Construct one node per recorded event and chronological sequence edges. Group by
retrieval context; show repeated actions as distinct occurrences. Display admitted,
completed, internal and terminal phases. Node details include state transition,
action, reason codes, retrieval/selection counts or derived ordinals, selected
pseudonymous IDs, budget snapshots, attempt counts, derived aggregate cache hits,
evidence status/provenance, latency and safe error. Mark derived values as derived.
An admitted `GENERATE_ANSWER` event can precede evidence-only completion: it is not
proof of an external LLM call. Show the service generation outcome separately;
do not fabricate an unrecorded generation event. Policy explanations use recorded
reason codes only; lexical heuristics are not correctness probabilities.

### Experiments `/experiments`

Wireframe: `[Offline Benchmark Results tab | Live System Metrics tab] -> Offline:
[dataset/split/method/budget/metric/cohort filters] -> [V09 Pareto] -> [V10 quality |
V11 latency] -> [V12 cross-domain | V13 budget] -> [provenance drawer]; Live:
[record-kind/strategy filters + population label] -> [measured usage/rates/latency]`.

Offline data must come from a reviewed aggregate allowlist, potentially Improvement
1, 2A, 2B, CS4, CS5 or Improvement 3/RQ6. None is approved by this planning task.
Preserve dataset, split, n, method, model revision, hardware/cache regime, cost
definition and artifact hash. Compare only compatible cohorts. Selection overhead
and answer quality appear only if actually supplied with definitions. No qrels,
benchmark queries or dataset scanning. Live requests have no nDCG/Recall/MRR.
Live and offline charts must not share an unlabeled population or frontier.

### Execution Logs `/logs`

Wireframe: `[status/strategy/date filters] -> [request table: ID, timestamp,
strategy, outcome, limits, logical/actual usage, latency, reason] -> [pagination]
-> [Inspect | Trace | optional sanitized export]`.

The existing API cannot enumerate executions. Until E2, show an explicit request-ID
lookup and current-session result, labeled as such, with unsupported list filters
disabled. Full required logs completion depends on E2. Never recover query history
or passages from traces. Timestamp cannot be inferred from elapsed time. Exports
contain only approved numeric metadata and pseudonymous references; no raw content.

## Design system and reusable components

Dark default: background #0B1220, panel #111C2E, raised panel #1E293B,
text #F1F5F9, muted #94A3B8, primary #60A5FA. Light: background #F8FAFC,
panel #FFFFFF, text #0F172A, muted #475569, primary #1D4ED8. Success #34D399,
warning #FBBF24, error #FB7185 on dark; use darker contrast-checked variants on
light. Color always accompanies text/icon/pattern. Final contrast is verified,
not assumed from tokens. Geist with a system sans fallback; monospaced IDs and
tabular numbers. Body 14-16px, headings 20-28px, 8px spacing rhythm, modest borders.

Sidebar 240px expanded/64px collapsed; on narrow screens use an accessible drawer.
Desktop two-column panels at >=1280px; single-column below 1024px. Tables scroll
within their container; page content remains usable at 375px. Charts include
text/table alternatives, unit labels, sample/missing counts and focusable tooltips.
Keyboard grid navigation, visible focus, labeled controls, dialog focus restoration,
reduced motion, and polite status announcements are required. No decorative motion.

Reusable components: AppShell, ReadinessBadge, StrategyBadge, RequestLink,
ExecutionSummary, BudgetMeter, MetricCard, MetricDefinitionTooltip, ProvenanceBadge,
AvailabilityPanel, ChartFrame, CandidateGrid, CandidateTable, CandidateDrawer,
PoolContextPicker, RoundPicker, ScoreFacet, EventGraph, EventDrawer, BudgetTimeline,
StageLatencyChart, BenchmarkFilters, ProvenanceDrawer, RequestTable and SafeError.

## Visualization specification conventions

Readiness applies to the complete stated research view, not merely an empty slot.
READY WITH EXISTING API permits deterministic display calculations over actual
fields. E1-E4 are proposed, unimplemented extensions defined in the API contract.
Priority order is V01, V02, V06, V07, V09; other slots follow their page milestone.

All visualizations use ChartFrame: loading skeleton with no numeric placeholders;
empty population with n=0; unavailable data with an explicit reason; error with
safe code and manual GET retry. Keep existing data only with a stale badge. Missing
numbers are null/N/A and excluded with a missing count, never coerced to zero.
Below, each visualization additionally defines its specific empty/missing behavior.

### V01 — Interactive Candidate Pool Grid (priority)

- Purpose/type/library: explain subset coverage and incremental selection; native
  accessible CSS grid/buttons, shadcn detail drawer, no chart dependency.
- Fields/source: E1 `pools[].candidates[]` original rank, pseudonymous document ID,
  round memberships and score/cache outcome; trace events supply ordered membership
  and selected HMAC IDs now; live `candidates[]` supplies only the final pool.
- Definition/units: one cell per actual document, ranks 1-based; rounds/counts are
  integers. Grid order remains original RRF. Pool identity includes query context.
- Interaction: pool/round picker, selected-state filter, keyboard navigation,
  linked table selection, click details; selecting a round issues no inference.
- Support/extension/readiness: membership-only stored grid is possible today;
  full score/reuse states require E1. REQUIRES MINIMAL API EXTENSION.
- States/missing: empty actual pool shows 0 documents; older records display
  membership-only mode; failed/unknown scores have distinct badges, no guessed hits.
- Acceptance: <=100 actual cells per pool, no repeated IDs, original order stable,
  round subsets match recorded selections and no cross-pool score joins.

### V02 — Ranking Movement / Slope Chart (priority)

- Purpose/type/library: show rank changes after selective reranking; Recharts
  two-position line/scatter rendering with accessible rank table.
- Fields/source: live `candidates[].id`, `.rank`, `.reranker_score`, array index+1
  gives final position for the current final pool; E1 supplies prior pool/round
  snapshots and shared pseudonymous identity for durable navigation.
- Definition/units: original and final ordinal ranks, 1 at top; delta = original
  minus final, positive means rise. CE tier and unscored tail are labeled separately.
- Interaction: pool/round, top-N (default 20), scored-only, selected candidate hover.
- Support/extension/readiness: final live slope is ready; full durable multi-pool
  round-aware view needs E1. REQUIRES MINIMAL API EXTENSION.
- States/missing: no saved rank snapshot -> unavailable, not flat zero movement;
  missing CE excludes score annotation but does not erase known ordinal rank.
- Acceptance: final order exactly matches backend ranking, ties unchanged, no
  implicit CE score for tail, no comparison across rewritten-query contexts.

### V03 — Sparse–Dense Overlap

- Purpose/type/library: reveal agreement within the retained pool; Recharts bars
  for both/sparse-only/dense-only/unknown with optional rank scatter.
- Fields/source: E1 candidate sparse/dense ranks; current evidence rows contain
  some ranks but are a biased top-evidence subset, unsuitable for full-pool overlap.
- Definition/units: counts and fractions among retained pool candidates with known
  membership; not the intersection of the entire two original Top-100 lists.
- Interaction: pool, candidate highlight, membership category toggle.
- Support/extension/readiness: REQUIRES MINIMAL API EXTENSION (E1).
- States/missing: unknown membership is separate; unavailable full pool suppresses
  percentages. Empty pool has counts 0, ratios N/A.
- Acceptance: categories reconcile to actual pool size and caption names scope;
  absence from a source Top-100 is distinct from metadata not captured.

### V04 — Candidate Score Distribution

- Purpose/type/library: inspect score concentration and selected-vs-tail coverage;
  Recharts histogram facets, never a shared cross-score numerical axis.
- Fields/source: live candidate RRF/optional CE now; E1 adds sparse/dense scores,
  score availability, optional genuine selector score and pool/round identity.
- Definition/units: x raw native score units per facet; y candidate count;
  CE sample includes only compatible available scores, not all 100 candidates.
- Interaction: score-family facet, fixed visible bin rules, selection/round filter.
- Support/extension/readiness: RRF/CE subset ready, complete inventory needs E1;
  REQUIRES MINIMAL API EXTENSION. Selector facet remains unavailable until 2B.
- States/missing: show observed n and missing n; all-null facet unavailable;
  constant-score facet uses one bucket, not fabricated variance.
- Acceptance: bin counts equal observed finite n; no zero imputation, mixed model
  cohorts or plotted selector placeholders.

### V05 — Candidate Feature Explorer

- Purpose/type/library: explain observable selection inputs; TanStack Table plus
  Recharts scatter of two chosen features, with a feature-schema detail panel.
- Fields/source: E1 `candidate-eight-v1` values, query/pool features and schema IDs;
  current traces expose schema IDs only, no values.
- Definition/units: raw ranks, scores, local RRF margin and rank displacement;
  feature units/definitions must accompany the registered schema. No browser
  recomputation of research features or heuristic-to-probability conversion.
- Interaction: pool/candidate, feature axes, sort/filter, null-only filter.
- Support/extension/readiness: REQUIRES MINIMAL API EXTENSION (E1); learned
  scores conditional on genuine artifacts, not required to populate base features.
- States/missing: schema-only state explains missing values; unavailable features
  stay null, short-pool degradation visible; no guessed query feature names.
- Acceptance: values match backend schema and aligned ID, nulls preserved,
  unrecognized schema disables plotting and exposes a safe compatibility message.

### V06 — Interactive Agent Workflow Graph (priority)

- Purpose/type/library: explain observed orchestration; React Flow event graph.
- Fields/source: `/trace/{id}` `engine_trace.events[]` sequence/event_id, phase,
  states, action/reasons, pool/query references, IDs, budgets, evidence, stage
  latency and error; `service` supplies final service/generation outcome.
- Definition/units: nodes are event occurrences, edges chronological sequence;
  retrieval ordinal from budget iterations, selection ordinal from admitted rerank
  actions; both labeled derived. Durations ms, pair counters cumulative.
- Interaction: fit/zoom, event click, reason/pool filters, synchronized V07 cursor.
- Support/extension/readiness: READY WITH EXISTING API. No generation node unless
  recorded; service outcome is a separate sourced annotation.
- States/missing: trace 404 is no saved trace; null service means finalization
  unknown; absent latency shows N/A, never duration inferred from adjacency.
- Acceptance: each event represented once, no imagined branch, phases retained,
  heuristic provenance visible and engine completion distinguished from answer.

### V07 — Cumulative Budget Timeline (priority)

- Purpose/type/library: demonstrate cumulative spending; Recharts step lines.
- Fields/source: trace events elapsed_ms, budget_before/after logical/attempt
  limits and spent/remaining, successful/uncertain/unique pairs; final_budget.
- Definition/units: x elapsed ms or event sequence, y pairs; logical includes
  cache hits; dispatched attempts are new misses, not guaranteed successful CE.
  Aggregate cache hits = logical_spent - ce_attempts_dispatched in this backend.
- Interaction: event hover synchronizes graph; show limits, logical/actual lines,
  final remainder and selection markers grouped by pool.
- Support/extension/readiness: READY WITH EXISTING API. No per-document hit claims.
- States/missing: missing event snapshots -> incomplete chart; equal timestamps
  retain sequence order. Cumulative totals never summed across repeated snapshots.
- Acceptance: terminal totals match ledger; remaining + spent = limit, monotonic
  charges and cache reuse never refunds logical cost.

### V08 — Stage-level Latency Breakdown

- Purpose/type/library: identify measured stage costs; Recharts horizontal bars.
- Fields/source: `service.latency_ms` or live `.latency_ms` retrieval/selector/
  reranker/generation/end_to_end; trace `.events[].stage_latency` for individual
  retrieval/CE/evidence transitions. Engine metrics have a different scope.
- Definition/units: ms; independent aggregate bars, no forced sum to 100%.
  Evidence event timings are additional detail, not double-counted stage totals.
- Interaction: aggregate/event toggle and pool filter for event bars only.
- Support/extension/readiness: READY WITH EXISTING API.
- States/missing: generation null -> not executed/unavailable; measured zero
  remains zero. Null service allows labeled engine timings, not service estimates.
- Acceptance: measured stages match source, timings not double counted, service
  latency exclusions visible; residual is not called queue time.

### V09 — Quality–Cost Pareto Frontier (priority)

- Purpose/type/library: compare verified trade-offs; Recharts scatter/frontier.
- Fields/source: E4 verified aggregates: dataset, split, n, method, budget,
  nDCG@10, cost mean/unit/definition, models, regime, hardware, provenance/hash.
- Definition/units: maximize quality (0..1) and minimize one chosen cost (pairs
  or ms). A dominates B iff no greater cost, no lower quality and one strict
  improvement; identical points remain tied. Backend supplies frontier membership.
- Interaction: compatible cohort filters, cost axis choice, point provenance.
- Support/extension/readiness: WAITING FOR VERIFIED RESEARCH ARTIFACTS (E4).
- States/missing: no approved artifacts -> unavailable research results; points
  missing either axis excluded with reasons, never connected by interpolation.
- Acceptance: no cross-split/model/cache-regime frontier, ties and dominance
  tested, artifact provenance opens, no fabricated superiority claim.

### V10 — Retrieval Quality Comparison

- Purpose/type/library: compare labeled retrieval quality; Recharts grouped bars.
- Fields/source: E4 method, dataset/split/n, metric ID/cutoff, aggregate value,
  uncertainty when actually available, models and provenance.
- Definition/units: nDCG@10, Recall@10, MRR@10 as supplied (0..1), not live values.
- Interaction: metric/dataset/split/method/budget/cohort filters and detail table.
- Support/extension/readiness: WAITING FOR VERIFIED RESEARCH ARTIFACTS (E4).
- States/missing: missing metric -> omit bar with N/A, no invented confidence
  intervals; empty filter explains no compatible observations.
- Acceptance: exact aggregate values/n and cutoff visible, no unlabeled requests
  or incomparable evaluation samples pooled into a bar.

### V11 — P50/P95 Latency Comparison

- Purpose/type/library: compare offline latency tails; Recharts paired bars.
- Fields/source: E4 stage/scope, p50/p95 ms, n/missing, hardware, model and regime;
  live metrics appear only in the separate Live tab, not these offline bars.
- Definition/units: measured percentiles ms; percentile procedure retained.
- Interaction: method/budget/stage and explicit cold/warm regime filters.
- Support/extension/readiness: WAITING FOR VERIFIED RESEARCH ARTIFACTS (E4).
- States/missing: absent percentile -> N/A; missing regime prevents pooled
  comparison; no estimate from means or synthetic smoke results.
- Acceptance: p50<=p95 for compatible samples, scope/hardware/n visible, live
  interpolated quantiles never mislabeled benchmark results.

### V12 — Cross-domain Comparison

- Purpose/type/library: expose transfer behavior; Recharts small multiples.
- Fields/source: E4 training/source domain, evaluation dataset/split, method,
  budget, n, quality/cost, feature/model identities and provenance.
- Definition/units: selected actual metric, separate panel per domain; no
  unweighted cross-domain average without a documented aggregation definition.
- Interaction: source/target domain, method, metric, budget and provenance.
- Support/extension/readiness: WAITING FOR VERIFIED RESEARCH ARTIFACTS; 2B/CS4/CS5
  are potential sources only, not evidence of completed results.
- States/missing: missing domain pairs remain explicitly unavailable cells.
- Acceptance: no assumed transfer result, domain/split/sample identity shown,
  incomplete matrix never filled with zero.

### V13 — Budget Utilization Comparison

- Purpose/type/library: compare offline admitted vs used cost; Recharts grouped
  bars/distributions only if supplied, separate logical and attempted measures.
- Fields/source: E4 logical/attempt caps, mean usage and utilization, n,
  denominator/cost definition and cohort; live budget mean is separate.
- Definition/units: logical usage / logical cap (fraction), N/A for zero cap;
  attempted CE and cache hits remain distinct. Distribution needs actual samples
  or verified bins; no histogram reconstructed from a mean.
- Interaction: budget/method/dataset/regime filters, pair vs fraction toggle.
- Support/extension/readiness: WAITING FOR VERIFIED RESEARCH ARTIFACTS (E4).
- States/missing: cap absent/zero -> N/A fraction, available counts still shown.
- Acceptance: mean-of-ratios vs ratio-of-means labeled correctly, no cache-hit
  discount applied to logical cost, no false 100% for zero-budget runs.

### V14 — Live KPI Cards

- Purpose/type/library: quick operational readiness and usage; shadcn cards.
- Fields/source: `/health`, `/strategies`, `/metrics`: population n, usage_totals,
  latency quantiles, rates and rejections; E3 adds measured budget-violation count.
- Definition/units: n is persisted service observations (last 10,000 window),
  mean logical = total logical/n, latency ms, rates fractions with denominators,
  cache ratio = hits/logical for nonzero denominator. Not lifetime requests.
- Interaction: strategy/record-kind filters, definitions and GET refresh.
- Support/extension/readiness: most cards ready; complete inventory including
  violations REQUIRES MINIMAL API EXTENSION (E3).
- States/missing: n=0 yields N/A means/rates, violation count unavailable rather
  than assumed zero, failed readiness distinct from network error.
- Acceptance: numbers reconcile to selected population; rejections separate from
  executed errors; no quality or monetary estimate for live requests.

### V15 — Agent Action Distribution

- Purpose/type/library: describe executed orchestration mix; Recharts bars.
- Fields/source: E3 action counts from admitted trace events in the same metrics
  population; `/metrics.strategy_distribution` is not an action distribution.
- Definition/units: admitted action occurrences, counts/fractions of admitted
  actions, with an explicit terminal-action counting rule. Per-request graph
  counts are not the global population.
- Interaction: strategy/record-kind/action filter and numerator/denominator.
- Support/extension/readiness: REQUIRES MINIMAL API EXTENSION (E3).
- States/missing: no action aggregation -> unavailable; no substitution of
  strategy counts or double counting completed events.
- Acceptance: admitted phases counted once, explicit action=null excluded,
  population window and action denominator visible.

### V16 — Cache Hit / Cold-Warm Comparison

- Purpose/type/library: reveal physical compute savings without hiding logical
  cost; Recharts cache fraction plus cohort latency/usage bars.
- Fields/source: existing metrics usage_totals for aggregate hit ratio; E3 regime
  tags/cohort n, latency distributions and usage. Regime means model/index lifecycle
  and cache conditions, not an inference from cache_hits alone.
- Definition/units: hits/logical fraction, actual attempts in pairs and ms latency;
  mixed cache reuse distinct from explicitly measured warm/cold regimes.
- Interaction: strategy/regime selector, sample count and definition tooltip.
- Support/extension/readiness: ratio ready; comparison REQUIRES MINIMAL API
  EXTENSION (E3) and explicitly instrumented regime metadata.
- States/missing: unknown regime shown separately; no hits does not prove cold.
- Acceptance: no cold/warm attribution from timing or request order, equal logical
  charges can coexist with fewer physical attempts, zero denominator N/A.

### V17 — Error, Retry & Abstention Trends

- Purpose/type/library: inspect reliability over time; Recharts time-bucket lines.
- Fields/source: E3 timestamped buckets with status/retry counts and executed n;
  existing `/metrics.rates` supplies only an aggregate snapshot, not history.
- Definition/units: UTC bucket start and rates per executed observation; retry =
  retrieval_iterations>1, error = failed or timed_out; admission rejections separate.
- Interaction: bounded date range/bucket width, strategy/record-kind, numerator
  tooltip and explicit timezone display.
- Support/extension/readiness: REQUIRES MINIMAL API EXTENSION (E3).
- States/missing: no timestamps -> trends unavailable; empty buckets have n=0
  and null rates, missing buckets are gaps, not zero error periods.
- Acceptance: bucket counts reconcile to population, no differencing rolling
  aggregate polls into fake historical trends, no raw-query drill-down.
