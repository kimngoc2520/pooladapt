# AG4 implementation milestones and acceptance plan

Implementation status (2026-12-11): AG4.0 was approved by the subsequent user
request, and AG4.1–AG4.7 were executed continuously. The plan below is preserved
as the original baseline; its approval/STOP statements are historical. See
`../ui/README.md` and repository-root results/improvement_3/ag4/ag4_report.md for
actual source files, tests and remaining data/deployment dependencies. No AG5/AG6
or external generation was performed. Functional demonstrations used the existing
fictional corpus/pinned offline models and an owned AG4 SQLite store only.

AG4.0 planning is COMPLETE. AG4.1-AG4.7 remain NOT STARTED and require review and
approval of this specification before implementation. This file is the actionable
roadmap, not authorization to continue. Product/visualization definitions are in
[product specification](web_product_specification.md); exact wire shapes and E0-E4
in [API contract](frontend_api_contract.md); folders, versions, proxy/security and
caching in [architecture](frontend_architecture.md). Preserve uncommitted AG3 work;
do not mix it into a frontend commit. No commits are part of AG4.0.

## Delivery dependencies and defaults

Smallest useful path: AG4.1 foundation -> AG4.2 one completed execution ->
AG4.3 inspector -> AG4.4 trace -> AG4.5 verified-data/empty experiments ->
AG4.6 overview/logs -> AG4.7 integration. These are internal milestones, not
repeated repository-wide audit cycles. Use one focused contract verification,
then checks targeted to actual changes. Do not rerun historical experiments.

E0 is a small per-corpus capability addition; E1 is required to complete durable
full Inspector views; E2 is required for real history/logs; E3 enables full
operational chart inventory; E4 needs approved aggregates. They are proposed
backend work requiring adoption in the implementation scope, NOT implemented by
AG4.0. A frontend-only approval can deliver restricted views and honest unavailable
slots but cannot claim full E1/E2/E3 functionality. Keep API extensions additive,
strictly validated, and isolated from policy/selector changes or threshold tuning.

Genuine 2B integration blocks S2/S4 activation and learned score plots, not
foundation/static prefix/trace. External generation readiness blocks real answered
demonstrations, not evidence-only UI. A cold/warm chart requires explicit regime
metadata, not simply zero vs nonzero cache hits. Default evidence evaluator has
UNKNOWN without an owner-approved gate; a registered corpus alone does not ensure
an evidence-only success. No artifact verification expands into benchmark access.

## AG4.1 — Frontend Foundation

- Prerequisites: review approval; existing Node 24/npm.cmd; existing AG3 API can
  start with empty registry; confirm dependency patch/engine/peer matrix once.
- Tasks: initialize planned ui/ application only after approval; exact lock;
  six page shells, theme, responsive sidebar/header, shared availability/error/
  provenance components; server-only env validation and explicit five-route
  proxy; strict request/validated response schemas, query keys/providers.
- Files: `ui/package.json`, lock/config/env-example files; `app/layout.tsx`,
  `app/globals.css`, six `page.tsx`; `components/layout/*`, `components/shared/*`,
  `components/ui/*`; `lib/api/*`, `lib/server/{environment,backend,route-policy}.ts`,
  `lib/providers.tsx`, implemented five `app/api/pooladapt/**/route.ts`.
- Output: navigable English dark/light shell, backend status and real read-only
  health/strategy/metric requests; no automatic query or synthetic live KPIs.
- Focused tests: tsc, separate ESLint, Vitest env/proxy/error/schema tests, Next
  production build; allowlist/path injection/body limits/origin tests, secret
  import boundary. No Playwright/model download without environment permission.
- Complete when: all six routes load without resources, secrets absent from client
  bundle, unavailable schemas/resources explained, no inference on page load.

## AG4.2 — Playground

- Prerequisites: foundation; registered authorized corpus/resources for live test;
  E0 preferred for per-corpus generation/retry readiness.
- Tasks: actual server-limit controls, strict query validation, explicit submit
  mutation with no retry/double-submit, result/status/usage/evidence view, trace
  links and transient execution cache. Disable S2/S4 and unavailable answer mode.
- Files: `features/playground/{query-form,execution-result,evidence-list}.tsx`,
  `app/playground/page.tsx`, `lib/api/schemas.ts`, query client/key helpers,
  `components/shared/{execution-summary,budget-meter,request-link}.tsx`.
- Output: one POST per deliberate valid run, evidence_only/abstained/failed/
  timed_out rendering, ready for answered when a real provider is authorized.
- Tests: strict min/max/blank/query types; omit vs explicit caps; fallback
  permissions, S1 conditions/S2/S4 disabled; 200/409/422/503/504 bodies; answered
  synthetic contract (labeled mock), evidence-only no fabricated answer, unsupported
  citations handled, double-click/Enter/navigation produce exactly one POST.
- Complete when: actual response identity drives links/cache, no POST retry on
  timeout/transport failure, null stages stay N/A and Stop waiting is honest.

## AG4.3 — Candidate Inspector

- Prerequisites: Playground; adopt and implement E1 with focused backend tests
  for full durable views. Existing-API restricted mode can be built first.
- Tasks: V01/V02 first, then V03/V04/V05; table/details, request/pool/round
  navigation, multi-dimensional score/cache badges; original RRF and final CE-tier
  views; schema-defined feature values, null and short-pool support.
- Files: `features/inspector/{candidate-grid,candidate-table,candidate-drawer,
  ranking-movement,overlap-chart,score-distribution,feature-explorer,pool-picker,
  round-picker}.tsx`, `lib/display/candidate-view.ts`, `app/inspector/page.tsx`,
  future inspection proxy/schema. E1 backend: existing `api/routes.py` plus a
  dedicated inspection schema/serializer and owned sidecar storage module in
  `monitoring/`; no changes to research selection/policy behavior.
- Output: faithful actual-pool explorer, reloadable sanitized inspection for new
  E1 executions and explicit restricted/legacy state for earlier traces.
- Tests: all 100 actual rows plus short/empty pools; no fabricated cells; null
  signed CE values; original rank vs final array position; ties/backend order;
  rounds 10+10 and fallback 10+90; retry contexts with same raw document identity
  but incompatible query/CE identity; aggregate hit count cannot color a candidate;
  HMAC joins, feature schema validation and sidecar privacy.
- Complete when: grid/table/plots agree with backend IDs/order/counters, round
  filters issue no inference, no CE/RRF numerical mixing, full E1 coverage tested.
  Without E1 this milestone is explicitly PARTIAL, not complete with fake values.

## AG4.4 — Agent Trace

- Prerequisites: foundation and saved trace; may proceed independently of E1.
- Tasks: V06 actual event graph first, V07 budget step timeline, V08 stage bars;
  detail drawer, event list alternative, reason-code glossary; separate engine
  and service/generation outcomes. No real-time streaming.
- Files: `features/trace/{event-graph,event-node,event-drawer,budget-timeline,
  stage-latency,event-list}.tsx`, `lib/display/trace-view.ts`,
  `app/agent-trace/page.tsx` and trace schemas.
- Output: navigable completed event history with cumulative budget evidence.
- Tests: event sequence/phase preserved; no hardcoded happy-path nodes; retry
  group boundaries; admitted/completed not double-counted; logical/attempt/hit
  identity and terminal ledger; evidence heuristic label; generation action with
  evidence-only terminal status; null service, missing latency and 404 trace.
- Complete when: each recorded event is represented, reason/source visible,
  final ledger reconciles, service generation never fabricated as an engine event.

## AG4.5 — Experiments Dashboard

- Prerequisites: foundation; E4 schema/catalog contract; approval of each aggregate
  before exposing values. No research-result source is approved by AG4.0.
- Tasks: separate Offline/Live tabs; V09 first then V10-V13 conditional slots;
  cohort filters, explicit cost/metric definitions, sample and provenance details;
  read-only server catalog, no raw dataset/benchmark paths.
- Files: `features/experiments/{benchmark-filters,pareto-chart,quality-chart,
  latency-comparison,cross-domain,budget-comparison,provenance-drawer,live-metrics}.tsx`,
  `lib/server/experiment-catalog.ts`, optional catalog route handlers; backend
  aggregate validation/Pareto helper within existing evaluation/api boundaries
  only if adopted. No benchmark computation or artifact alteration.
- Output: honest empty research dashboard initially, actual verified charts only
  when approved; live metrics never become quality evidence.
- Tests: server allowlist/path containment/provenance hash, missing samples/models/
  splits/regime rejection; backend Pareto dominance/ties/metric direction/finite
  cost checks; frontend filters preserve cohort and don't calculate a new research
  frontier; null metrics/CI unavailable, live unlabeled quality never displayed.
- Complete when: slots and state behavior work; unavailable results remain
  clearly unavailable. Data-populated acceptance is conditional on actual approved
  artifacts, distinct from completion of UI empty-state behavior.

## AG4.6 — Overview & Execution Logs

- Prerequisites: foundation/trace; adopt E2 for history and E3 for full chart
  inventory, including explicit timestamp/cache-regime instrumentation.
- Tasks: lightweight introduction/architecture/readiness, V14-V17 with proper
  population/denominators; request list, filters/cursor pagination, request links,
  optional metadata export. Reuse existing health corpus list (no extra endpoint).
- Files: `features/overview/{research-intro,architecture-diagram,kpi-cards,
  action-distribution,cache-regimes,reliability-trends,recent-requests}.tsx`,
  `features/logs/{request-table,request-filters,safe-export}.tsx`, root/logs pages,
  request routes/schemas; future backend summary/index/metrics additions in
  existing `api/` and `monitoring/` modules with versioned validators.
- Output: operational overview and sanitized real history; current-session/ID
  lookup only until E2. No private query history, time series invented from polls
  or cold/warm labels guessed from hits.
- Tests: n=0 null rates, correct selected-window/strategy/record-kind denominators,
  mean logical vs total pairs, rejection counts separate, action occurrence rule,
  zero caps, cursor boundaries/filter stability, null historical timestamp/reason,
  export whitelist, unknown regime and empty time buckets. GET-only navigation.
- Complete when: full list and conditional metric slots reflect adopted data
  extensions; without E2/E3 mark unavailable functions and milestone partial.

## AG4.7 — Integration Testing & UI Polish

- Prerequisites: preceding implemented scope; E1/E2/E3 as adopted, actual approved
  resources; no new model/dataset/embedding preparation. No deployment required.
- Tasks: browser->Next proxy->FastAPI->trace->Inspector/Trace end-to-end; exact
  schema fixture drift checks, accessibility/responsive polish, error/readiness
  paths, private content handling and bounded polling. Fix findings in scope.
- Files: `tests/unit/*`, `tests/integration/*`, `tests/e2e/{query,inspection,trace,
  navigation,availability,privacy}.spec.ts`, sanitized fixtures, Playwright/Vitest
  config, concise implementation report and README status update.
- Output: verified local engineering application with honest conditional blockers;
  no RQ6 effectiveness or cloud readiness claim from UI checks.
- Checks: npm typecheck/lint/test/build separately, Playwright supported browser
  against local production build and FastAPI; focused Pytest for any adopted
  extension plus regression tests warranted by those backend changes. No repeated
  full historical experiment runs or benchmark loading.
- Complete when: all required functional checks pass, all 17 slots have accurate
  support/availability states, request identity/cost/privacy invariants hold,
  remaining data/deployment constraints documented and UI review accepted.

## Cross-cutting acceptance cases

Functional acceptance applies to the real source definitions, not test doubles
passed off as models. Unit/UI fixtures are explicitly mock; sanitized saved AG3
examples may be adapted without persisting raw content or treating smoke latency
as benchmark output.

1. API/schema: request extras/type errors rejected, response nested finite-number/
   null shape checked, unknown version safe state, strict error-envelope union;
   503/504 execution body remains usable, rejected requests have no false trace.
2. Research: original RRF position distinct from final CE-tier rank; one score
   context per rewrite/model namespace; selector scores unavailable until genuine;
   full fallback selects only eligible remainder; pool sizes and rounds reconcile.
3. Accounting: spent+remaining=limit for logical/attempts; cache hits charge logical
   cost, attempted successful/uncertain work distinguished; counter snapshots not
   summed twice; zero cap ratios N/A; service/engine llm_calls distinguished.
4. State/navigation: double submit produces one POST, route/filter/back/refresh
   produce GET only; memory eviction/reload does not trigger inference; lost
   transport outcome is unknown, not a fabricated cancellation/success.
5. Explainability: graph includes only actual events; reasons point to recorded
   codes/evidence provenance, no correctness probabilities or invented signals;
   stages with no measurement show N/A and service timing scope is labeled.
6. Privacy/security: no secrets in bundle/NEXT_PUBLIC; fixed proxy destinations,
   origin/host/header constraints, path/body limits, untrusted text escaping,
   sanitized errors/logs/export; cross-request identity not inferred from HMACs.
   Shared deployment tests later add authorization/ownership and rate limits.
7. Metrics/artifacts: live/offline populations separate; no live nDCG/Recall/MRR;
   null vs zero preserved, sample counts/quantile definitions visible; unknown
   regimes stay unknown; no benchmark artifact exposed without approval/hash.
8. UX/reliability: 375/768/1280/1440px layouts, keyboard and screen-reader labels,
   focus restoration, contrast, chart table alternatives; offline/backend unavailable,
   empty registry, stale cache, timeout, rate/admission failure, error recovery;
   health/metrics timers bounded and paused while hidden, graph lazy loaded.

## Five future functional demonstrations

Use only the existing authorized handcrafted synthetic corpus, pinned local
dense/CE models and isolated owned trace store. Reuse existing smoke harness
patterns; do not load benchmark queries/qrels/SciFact TEST or regenerate existing
indexes/embeddings. New AG4 execution needs implementation approval; no smoke
was run for planning. A smoke-only explicit evaluator is labeled as such and
never tuned against results or written into research policy.

- Static prefix S0: supplied fixed_k and adequate budget; confirm one prefix
  selection, actual ranked evidence/abstention and consistent Inspector/Trace ID.
- Multi-round S3: existing smoke fixture requires 20 compatible CE rows; show
  10+10 same-pool selections and cumulative 20 logical pairs, no duplicates.
- Insufficient/budget-limited: a declared synthetic evidence condition and low
  logical/attempt cap; assert actual abstention/reason/no answer and no overspend,
  rather than requiring every cap to produce the same termination code.
- Warm reuse: repeat exact query/model/corpus context against same adapter cache;
  expect existing 20-hit/zero-new-attempt behavior when fixture conditions match,
  logical remains 20. Label cache warm explicitly; model lifecycle regime separate.
- Full fallback: owner enables fallback, client permits it, 100-row pool and
  sufficient cumulative logical/attempt/action/round/time budgets; demonstrate
  10+90 eligible rows if recorded conditions invoke it, otherwise explain actual
  stopping reason. Never force a fallback with hidden thresholds.

These are local functional demonstrations, NOT CS4/CS5/Experiment C/RQ6 benchmark
evaluations, latency conclusions or evidence of learned-selector superiority.
Answered UI is covered by a labeled synthetic contract until separate external
provider authorization/validation; do not call a provider solely to finish AG4.

## AG5 and future deployment readiness

AG4 completion yields a transparent engineering application, not complete research
evaluation. AG5 still depends on genuine Improvement 2B artifacts, approved RQ6
protocol/data, reproducible identities/cost definitions and external generation
validation if answer-quality evaluation requires it. No unavailable experiment is
marked complete. Cloud AG6 remains proposed: Vercel frontend, separate Modal
`pooladapt-api`, isolated PoolAdapt resources, no AI Tutor changes, and explicit
authentication/authorization/distributed admission/timeouts/storage/retention
decisions before exposure. See architecture security gates for the open decisions.

Planning exit: review the four specifications and E0-E4 proposals. STOP here.
No Next scaffold, dependency install, source change, deployment or commit follows
until the specification is reviewed and implementation explicitly approved.
