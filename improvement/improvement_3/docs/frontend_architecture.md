# PoolAdapt Studio frontend architecture

Implementation note (2026-12-11): the design below is the preserved AG4.0 baseline.
The scoped `ui/` now exists and is verified locally; see `../ui/README.md` and
the AG4 completion report for exact installed versions/commands. No shadcn CLI
was needed: the selected Button/Slot/CVA source pattern is owned locally, with
components.json retaining the standard shadcn configuration. Native panels/grid
and accessible controls cover the remaining small component surface.

Actual deviations: npm/lockfile pins are in package.json; ESLint 9.39.5 is needed
by Next's transitive plugin peer ranges (10 was tested then removed). TypeScript
5.9.3 also respects Next config's actual <6.1 peer bound. Playwright uses installed
Chrome after bundled Chromium DLL extraction failed. The local proxy deliberately
rejects non-loopback targets; remote authenticated configuration remains AG6.
Origin checks use the validated inbound Host, since Next normalizes 127.0.0.1 in
nextUrl. No browser Origin is forwarded to FastAPI. These adjustments were checked
through a real production-build browser → proxy → FastAPI execution.

AG4.0 design freeze, 2026-12-10. Planning only; every `ui/` file below is proposed,
not created. Product behavior lives in [product specification](web_product_specification.md),
wire shapes and extension contracts in [API contract](frontend_api_contract.md),
and execution sequence in [implementation plan](ag4_implementation_plan.md).

## Stack and environment decision

Use one Next.js App Router application at `improvement/improvement_3/ui/` in this
repository. TypeScript strict mode, Tailwind CSS, shadcn/ui, Lucide React, Recharts,
TanStack Table, React Flow (`@xyflow/react`), TanStack Query, Zod, Vitest and
Playwright retain the approved stack. Backend remains existing FastAPI/Pydantic
and Python state machine/SQLite trace store; backend verification stays Pytest.
No Streamlit, Gradio, n8n, LangGraph, CrewAI, Redux, new vector store or separate repo.

Read-only local checks: Node `v24.18.0`; `npm.cmd --version` -> `11.16.0`;
Corepack `0.35.0`; pnpm and Yarn commands unavailable. `npm --version` hits the
PowerShell script-policy restriction; use `npm.cmd`, preserving system policy.
Choose existing npm and a future package-lock.json; do not enable/download
Corepack managers. No package install or UI initialization occurred in AG4.0.

Recommended dependency baseline (stable versions/lines, not an installed lock):

- Next.js `16.5.1`, React and React DOM `19.3.1` matched, and eslint-config-next
  matching Next. Registry metadata confirms Next requires Node >=20.9 and permits
  React ^19. Node 24.18 satisfies that minimum.
- TypeScript `5.9.x`, deliberately conservative versus registry latest `7.0.2`;
  the established compiler API avoids an unnecessary major migration during UI
  foundation. Confirm chosen patch/peer support before pinning. No requirement
  to use the newest TypeScript release.
- Tailwind `4.3.5` and matching `@tailwindcss/postcss`; PostCSS `8.x` compatible
  patch. shadcn/ui generated source uses its Tailwind-v4/React-19 recipe, with
  exact CLI version recorded when run in AG4.1. shadcn/ui is copied component
  source, not one runtime dependency to treat as a black box.
- TanStack Query `5.x`; TanStack Table `8.x` mature API as a deliberate baseline
  although current latest Table docs show v9. Verify v8 React-19 peer range at
  lock time; if unsupported choose stable v9 and document its API differences.
  Query and Table are independent packages, not a requirement to match majors.
- Recharts `3.x`; `react-is` matched to React if required by the chosen Recharts
  patch; React Flow `12.x` mature event graph API (current docs also offer v13).
  No advanced v13 feature is required. Validate React-19 peers before locking;
  a stable v13 fallback changes no research or endpoint semantics.
- Zod `4.6.x` (official docs identify Zod 4 stable and TS >=5.5 supported),
  Lucide React current stable `0.x` exact patch pinned at scaffold approval.
- Vitest `5.1.2` with compatible Vite `8.x`, explicit matching coverage plugin
  only if needed; published Vitest peer/engine metadata accepts Node ^24.0.0 and
  Vite ^8. Use Playwright stable `1.x` exact patch with its matching browsers.
- Supporting dependencies only when used: @types/react/@types/react-dom 19.x,
  @types/node 24.x, ESLint compatible with chosen Next config, clsx,
  tailwind-merge, class-variance-authority and selected accessible shadcn
  primitives; React Testing Library/jsdom compatible with Vitest/Node 24.

These are compatibility recommendations, not a claim that all packages were
resolved together. AG4.1 must resolve exact stable patches once, inspect peer and
engine ranges, record package versions/lockfile, run typecheck/lint/build and
focused browser tests. Do not bypass peer failures with `--force` or
`--legacy-peer-deps`; adjust within the approved stack. No stack deviation is
currently necessary. Core version pins were read from primary registry metadata;
other entries intentionally specify stable release lines, not invented patch pins.
Next build does not automatically run lint in Next 16: keep lint a separate check.

Primary references checked during planning:

- [Next installation and Node minimum](https://nextjs.org/docs/app/getting-started/installation),
  [Next package metadata](https://registry.npmjs.org/next/latest),
  [React metadata](https://registry.npmjs.org/react/latest).
- [TypeScript metadata](https://registry.npmjs.org/typescript/latest),
  [Tailwind metadata](https://registry.npmjs.org/tailwindcss/latest),
  [Tailwind Next guide](https://tailwindcss.com/docs/installation/framework-guides/nextjs),
  [shadcn manual guide](https://ui.shadcn.com/docs/installation/manual).
- [Query installation](https://tanstack.com/query/latest/docs/framework/react/installation),
  [Table installation](https://tanstack.com/table/latest/docs/installation),
  [Recharts installation](https://recharts.github.io/en-US/guide/installation/),
  [React Flow guide](https://reactflow.dev/learn), [Zod requirements](https://zod.dev/).
- [Vitest package metadata](https://registry.npmjs.org/vitest/latest).

References are planning-time snapshots, not immutable locks or claims that
recommended packages remain the latest after this freeze date.

## System boundaries

```mermaid
flowchart LR
  Browser[PoolAdapt Studio browser] --> Proxy[Next server route allowlist]
  Proxy --> API[Existing FastAPI service]
  API --> Registry[Owner registered resources]
  API --> Engine[Python state machine]
  Engine --> Retrieval[Hybrid retrieval]
  Retrieval --> Selection[PoolAdapt selector]
  Selection --> CE[Cross encoder selected subset only]
  CE --> Evidence[Evidence assessment]
  Evidence --> Engine
  API --> Store[Owned sanitized trace store]
  Catalog[Approved aggregate catalog only] --> Proxy
```

The frontend renders completed executions. No inference, feature recomputation,
model loading, indexing, retrieval, reranking, tuning, qrels or evaluation labels
enter browser code. Static architecture on Overview is illustrative architecture;
Agent Trace is generated from actual events. E1-E4 require later backend/catalog
work, not a frontend patch pretending missing data exists.

## Proposed source structure

```text
improvement/improvement_3/ui/
  app/
    layout.tsx                   # root providers, shell
    page.tsx                     # Overview
    globals.css
    playground/page.tsx
    inspector/page.tsx
    agent-trace/page.tsx
    experiments/page.tsx
    logs/page.tsx
    api/pooladapt/
      health/route.ts
      strategies/route.ts
      metrics/route.ts
      query/route.ts
      trace/[requestId]/route.ts
      inspection/[requestId]/route.ts  # only after E1
      requests/route.ts               # only after E2
      experiments/route.ts            # E4 catalog adapter
      experiments/[id]/route.ts
    error.tsx
    not-found.tsx
  components/
    ui/                          # selected shadcn source
    layout/                      # AppShell, sidebar, header
    shared/                      # metric, provenance, availability, safe errors
  features/
    overview/                    # KPI, actions, reuse, trends
    playground/                  # controls, result, evidence
    inspector/                   # grid, table, detail, rank/feature/score plots
    trace/                       # graph, event drawer, timeline, latency
    experiments/                 # cohorts, benchmark plots, provenance
    logs/                        # table and filters
  lib/
    api/{client,schemas,types,errors,query-keys}.ts
    server/{backend,route-policy,environment,experiment-catalog}.ts
    display/{candidate-view,trace-view,metric-format}.ts
    providers.tsx
  tests/
    fixtures/                    # sanitized synthetic contract examples
    unit/
    integration/
    e2e/
  package.json
  package-lock.json
  tsconfig.json
  next.config.ts
  postcss.config.mjs
  eslint.config.mjs
  vitest.config.ts
  playwright.config.ts
  components.json
  .env.example
  .gitignore
```

This scoped structure does not alter the required repository `src/` layout.
Future backend extension files stay in the existing api/monitoring boundaries;
do not create a new agent framework to support UI graphs.

## Components, server and client responsibilities

Root layout provides QueryClient, theme and shell; route Server Components contain
light page framing. Interactive forms/tables/charts are Client Components. Import
backend credentials only from server-only modules. Avoid fetching private execution
content into static HTML, shared React caches or build-time data. Sanitize any
server-rendered content and set private no-store cache headers.

Feature modules own their page views and use shared schemas/adapters. `display/`
may compute ordinal position, counter differences, histogram bins and graph edges
from verified values; these are presentation transforms. It must not compute new
research features, quality judgments, learned scores, evidence thresholds or
authoritative Pareto membership. Backend/catalog owns those definitions/results.

Inspector table sorts/filters <=100 rows client-side. Grid retains original order.
Separate CandidateState dimensions for selection round, score outcome and cache
outcome, instead of mutually exclusive colors that hide combinations. Trace
adapter preserves chronological event IDs, phases and separate service status.
Graph grouping never changes the raw event record.

## State and network policy

TanStack Query is the only server-state cache; React local state manages form,
candidate drawer, sidebar and filters. URL search params contain only request_id,
safe pool references and non-sensitive filters. No Redux is needed.

Query keys: `health`, `strategies`, `metrics(record_kind,strategy_id)`,
`execution(request_id)`, `trace(request_id)`, `inspection(request_id)`,
`requests(filters,cursor)` and `experiments(cohort,id)`. Execution POST uses an
explicit mutation with `retry:false`; disable submission while pending and guard
Enter/double-click in the same handler. Never infer idempotency from a local guard.
Backend does not accept idempotency keys; do not invent server deduplication.

Health poll 30s, metrics poll 30s only on visible Overview/Live tab, strategies
stale 60s with manual refresh and invalidation on capability rejection. Pause
polling when tab hidden/offline; one active timer per query key, no background
retry loop. GET retries at most one for transient network/503 with bounded delay;
no automatic retry for 404/409/422. Terminal trace/inspection has staleTime Infinity
and manual retry; if `service=null`, label incomplete and offer manual refresh,
not unbounded polling. Successful execution invalidates metrics/request index.

Keep raw execution results in root memory for 30 minutes/max 10 requests, clear
explicitly and on session end. Do not persist QueryClient or raw form text.
Metadata GETs restore inspection/trace after navigation or reload without POST.
If raw response is lost, show evidence unavailable after reload, with the retained
sanitized trace; do not promise durable raw answer recovery. Without E1 direct
Inspector links display only supported metadata, with a stated limitation.

Lazy import React Flow, Recharts feature panels and closed advanced tabs. Overview
must not import graph code. Reserve chart dimensions to avoid layout shifts;
memoize adapters by request/pool/round. No virtualization dependency for 100 cells.
Responsive layout and keyboard navigation are more useful here than animation.

Timeout labels distinguish browser wait, proxy transport timeout, backend
cooperative timed_out, and execution status unknown after disconnect. AbortController
stops browser waiting only; it does not terminate Python/remote computation. Disable
automatic resubmission after transport failure, explain possible ongoing work,
and allow lookup only if an actual trace identity was received. No fake Cancel
backend button; a Stop waiting control must use that exact meaning. Backend holds
single-flight slot until synchronous inference returns even after deadline.

## Next.js proxy and local configuration

Proposed server-only environment: `POOLADAPT_BACKEND_URL=http://127.0.0.1:8000`,
`POOLADAPT_BACKEND_TOKEN` optional for future authenticated backend,
`POOLADAPT_PROXY_TIMEOUT_MS=40000` for default 30s backend duration. Validate URL,
numeric ranges and target at startup; no credentials in NEXT_PUBLIC variables.
Local UI binds localhost:3000, backend binds 127.0.0.1:8000, one worker.
No cloud resources or env files containing actual secrets are created in AG4.0.

Use explicit handlers for the five implemented methods/routes. Added E1-E4
handlers exist only after extension adoption. Validate request ID regex and metric
query enums, encode path segments, reject unsupported methods/parameters, reject
oversize request bodies <=32768 bytes before forwarding and use bounded output
limits. No arbitrary URL/path/host supplied by users. Fetch redirect:error, fixed
server base URL, no filesystem pass-through or generic catch-all proxy.

Browser calls same-origin Next route. Validate browser Origin against configured
UI origin for POST and enforce JSON content type before forwarding. Backend
currently rejects ANY Origin header; construct a fresh allowlisted upstream
header set (content-type, optional server-auth header), do not forward browser
Origin/Host/Cookie/Authorization/X-Forwarded-* headers. Node sets upstream Host
from the configured base URL; local host is allowed by TrustedHostMiddleware.
This bridge keeps the backend's local boundary intact and needs explicit proxy
tests. Origin checking supplements access controls; it is not authentication.

Preserve full typed 503/504 execution response bodies and safe error codes;
sanitize transport failures to a fixed code without base URL, stack or secrets.
No request/response body logging, third-party analytics or shared response caching.
Mark private responses `Cache-Control: no-store`; GET efficiency comes from the
bounded client cache, not CDN-caching private traces. Server-only aggregate catalog
may be cached separately by verified manifest hash.

Proxy timeout must exceed allowed backend duration plus transport/persistence
margin. For any requested duration beyond configured hosting support, cap/disable
that option or require a suitable deployment configuration; never silently claim
120s support from Pydantic alone. A proxy 504 without typed execution response
means outcome unknown, not proven backend timeout. Never retry its POST.

## Security and future deployment

Evidence and generated text are untrusted. Render as escaped text; if Markdown
is later needed, sanitize HTML and restrict link protocols. No remote script,
tool execution or unsafe HTML from evidence. Export whitelisted metadata only.
Keep local dev single-user, localhost, no public tunnel. Request IDs and HMAC
references do not authorize access. Authentication, per-request ownership and
authorization are unresolved prerequisites before shared/public use.

Future: Next frontend on Vercel -> authenticated server-side proxy -> a separate
Modal App `pooladapt-api` for existing FastAPI. Dedicated PoolAdapt model/data
resources, secrets, storage and GPU admission; do not modify or share the existing
AI Tutor Modal App's service. Plan resource lifecycle once per worker, verified
read-only scientific caches, owned writeable trace/score stores, explicit worker
limits and model identity checks. No frontend model weights or mounted datasets.

Deployment gates still unresolved: identity provider/session model, request-level
authorization/retention, per-user quotas/rate limits, distributed single-flight or
isolated inference workers, Modal web timeout/concurrency, Vercel plan-specific
proxy duration, disconnect semantics/hard cancellation, persistent secrets and
HMAC-key policy, encrypted backups, storage capacity and retention/deletion.
Local SQLite remains current default. Cloud durable volume with safe writer
coordination or managed DB is chosen only after justified concurrency/durability
needs; ephemeral local SQLite is not silently assumed durable across Modal workers.
Cloud host/origin/auth settings need an explicit backend deployment configuration;
the current localhost middleware does not already permit a remote Modal hostname.
No deployments, external LLM calls, new databases or model/data preparation are
authorized by this plan.
