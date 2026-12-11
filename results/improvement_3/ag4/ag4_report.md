# PoolAdapt Studio — AG4 local implementation report

2026-12-11, Asia/Saigon. **AG4 status: COMPLETE for local development.**
AG4.1–AG4.7 were implemented continuously after approval of AG4.0. The actual
FastAPI connection, candidate snapshots and recorded agent graph were exercised
through the production Next.js application in an installed Chrome browser.
Accepted as **PoolAdapt Studio v0.1 (Functional MVP)** for local development.
This report accompanies the AG4 Git checkpoint. AG5/AG6 were not started.

## Implemented pages

- Overview `/`: research architecture, actual backend/corpus/strategy readiness,
  scoped operational KPIs/actions/cache evidence/trends and recent request links.
- Playground `/playground`: strict query/budget validation, server-derived limits,
  corpus/strategy/generation/fallback controls, one explicit POST with app-root
  duplicate guard, actual status/evidence/usage/latency and request navigation.
  S2/S4 stay disabled; evidence-only does not display an invented answer.
- Candidate Inspector `/inspector`: actual HMAC pool grid in original RRF order,
  retrieval-pool and round selection (including before selection), synchronized
  detail/table selection, ID search, sortable/visible columns and bounded scrolling;
  actual ranking movement, retained-pool overlap, separate score distributions and
  existing candidate/query/pool feature values. No GET causes inference.
- Agent Trace `/agent-trace`: React Flow graph built one node per recorded event,
  chronological edges, phase/state/reason/budget/evidence/error details, budget
  timeline and independently measured latency bars. Engine and service outcomes
  remain distinct; a GENERATE_ANSWER action does not prove an LLM provider call.
- Experiments `/experiments`: separate Offline/Live tabs, cohort/dataset/split/
  method/budget/quality/cost filters, five chart components and provenance view.
  Approved catalog is empty, so offline charts honestly show artifacts pending.
- Execution Logs `/logs`: bounded paginated metadata history; exact request ID,
  strategy/status/budget/date filters; counts, latency, reason and Inspector/Trace
  links; sanitized current-page JSON export. No raw query history is stored.

All pages use an English navy/slate dashboard, blue accents, dark/light modes,
collapsible responsive sidebar, native accessible controls, chart data alternatives,
loading/empty/unavailable/safe-error states and local/system font fallbacks.

## Visualization status

Implemented with actual recorded runtime data and verified browser rendering:

- V01 Interactive Candidate Pool Grid: actual 100-row fixture, per-round selection,
  previous/new scoring and compatible cache markers. Short pools tested in Python.
- V02 Ranking Movement: original RRF ranks versus backend final ordinal ranks,
  keeping the CE tier and unscored RRF tail separate.
- V03 Sparse–Dense Overlap: source Top-100 membership among retained candidates;
  intersection, union and Jaccard with an explicit retained-pool scope.
- V04 Candidate Score Distribution: separate BM25/dense/RRF/CE native domains,
  observed/missing counts; selector domain remains unavailable.
- V05 Candidate Feature Explorer: existing candidate-eight-v1 and registered
  query/pool feature values, schema names, nulls and native units preserved.
- V06 Interactive Agent Workflow Graph: only recorded event occurrences; zoom,
  pan and node selection; no hardcoded unexecuted actions.
- V07 Cumulative Budget Timeline: logical/attempt/cache-derived counts and cap,
  reconciled to the terminal backend ledger.
- V08 Stage-level Latency Breakdown: actual independent stage measurements,
  null generation preserved, no forced partition or overlapping interval sum.
- V14 Live KPI Cards: bounded executed population, mean logical pairs, actual
  attempts, observed quantiles, budget utilization/violations and rate denominators.
- V15 Agent Action Distribution: admitted non-null action occurrences, not
  mutually exclusive request outcomes; completed events not counted twice.
- V16 Cache Hit / Cold-Warm Comparison: measured pair-cache reuse cohorts and
  usage; model/index startup regime explicitly unknown, no guessed cold/warm times.
- V17 Error, Retry & Abstention Trends: actual UTC hourly observation buckets,
  counts/denominators, missing timestamp metadata and no zero-filled unknown periods.

Implemented functional components, with real research data unavailable:

- V09 Quality–Cost Pareto Frontier.
- V10 Retrieval Quality Comparison.
- V11 P50/P95 Latency Comparison.
- V12 Cross-domain Comparison.
- V13 Budget Utilization Comparison.

Their empty states were tested in Vitest and the browser. Backend Pareto direction,
strict dominance, ties and invalid-value rejection were tested. No real research
frontier, quality value, domain-transfer finding or selector score was fabricated.
Data-populated benchmark chart validation awaits approved comparable aggregates.

## Minimal backend changes

E0: `/health.corpus_capabilities` records actual per-corpus generation/retry
readiness. Existing corpus aliases and server strategy limits are reused.

E1: the optional engine InspectionRecorder copies bounded candidate/round/ranking
snapshots at actual state transitions, while the existing ephemeral HMAC mapping
is available. The CE adapter optionally returns observed hit/miss metadata after
successful compatible scoring. No selection, policy or threshold was redesigned.
Strict sidecar validation rejects extra fields, raw content, invalid identities,
foreign selections, wrong ranks and unregistered feature keys. GET
`/inspection/{request_id}` reads the saved sidecar; old/expired snapshots return
an explicit unavailable reason. The original strict AG1/AG3 trace schema is unchanged.

E2: an additive table in the existing owned SQLite store records only safe UTC
timestamps, caps, final service status/reason, identities and counters. GET
`/requests` supports bounded cursor pagination and applicable filters. It indexes
new AG4 admitted executions only; it does not invent legacy history or include
pre-admission rejections as executions. IDs are not authentication credentials.

E3: metrics add a versioned extension for admitted action counts, evaluated budget
violations, missing metadata, explicit pair-cache cohorts and timestamp buckets.
It uses the same latest-10,000 observation population before strategy/kind filtering.
Cache no_reuse/all_reused/mixed does not establish model/index cold/warm lifecycle.
Existing logical/unique/attempted/successful/uncertain/hit counters remain distinct.

E4: read-only `/experiments` and `/experiments/{id}` expose an empty approved
catalog and safe unavailable responses. There is no arbitrary path reader,
benchmark loader or automatic artifact discovery. Future records require reviewed
provenance/cohort data; no research aggregate was authorized or loaded in AG4.

New sidecars are max 4 MiB each, at most 100 retained sidecars; history metadata
retains 10,000 rows. Original AG3 trace retention is unchanged. Raw queries,
passages, prompts, answers, HMAC keys and credential/provider exception strings
are not added to durable storage. Cloud quotas/time-based retention remain open.

## Dependency and compatibility evidence

Actual Node 24.18.0 / npm 11.16.0; npm.cmd is used under PowerShell's script policy.
Exact direct/transitive dependencies are in ui/package.json/package-lock.json;
`dependencies.json` records the resolved direct tree.

Core pins: Next 16.5.1; React/DOM 19.3.1; TypeScript 5.9.3; Tailwind/PostCSS plugin
4.3.5; shadcn-style owned Button/Radix Slot 1.5.3/CVA 0.7.1; Lucide 0.577.0;
Recharts 3.11.3; TanStack Query 5.108.7/Table 8.21.3; React Flow 12.12.1;
Zod 4.6.7; Vitest 5.1.2/Vite 8.4.2; Playwright 1.65.2; ESLint 9.39.5 with matching
Next config. No unrelated application framework or new vector/database service.

ESLint 10 was checked then removed because Next's transitive plugin peers reject
it. The final v9 peer tree is valid, lint passes with no warnings, and npm install
reported zero vulnerabilities; npm still reports v9's support deprecation. The
conservative TS 5.9 pin satisfies the actual Next config <6.1 peer bound. No forced
peer bypass remains. No Python package or research environment was modified.

Playwright's bundled Chromium download hit Windows EPERM on a DLL during extraction.
The failed download was stopped. Installed Chrome was then used successfully with
an isolated temporary browser profile; no system execution policy was weakened.

## Verification results

- TypeScript: PASS, including fresh generated route types via `next typegen`.
- ESLint: PASS, final clean output in `lint.log`.
- Next production build: PASS; all six pages and nine allowlisted API handler
  patterns compiled/prerendered as appropriate. Evidence: `build.log`.
- Vitest: 14 tests PASS across request/response validation, safe transport failures,
  inspectable 503 execution bodies, no POST retry, route/parameter/origin allowlists,
  null/zero accounting, rank transforms and component unavailable states.
- Original AG2–AG3 regressions: all 106 PASS (`backend_regression.xml`).
- Combined regression/extensions run: 111 PASS (`backend_all_tests.xml`).
- Final focused extension run: 6 PASS (`backend_extensions_final.xml`), including
  the subsequently added failed-score/legacy-state case. This is **112 unique
  backend tests** (106 original + 6 new), not 111+6 separate tests.
- Real browser integration: 2 Playwright tests PASS (`browser_tests.xml`).
- Saved-view visual/responsive review: 1 Playwright test PASS
  (`visual_review_tests.xml` and `visual_review.json`), zero additional POSTs,
  unchanged observation count, 1440/375px layouts, light theme/sidebar/table checks.
- Screenshots: seven original captures covering all six pages/mobile, plus the
  light Overview capture. All were actually produced; all six primary page images
  were inspected. Final Inspector images were recaptured after bounded-table polish.

The known third-party Starlette/AnyIO and pinned model deprecations are warnings,
not test failures. No cloud/auth/load benchmark or external provider verification
is claimed. Browser page exceptions were captured: none in the successful flow.

Two browser-discovered integration defects were fixed before the successful run:
Next localhost normalization caused an overly strict origin comparison; delayed
strategy options caused an uncontrolled select to choose S0. Origin tuple checks
now use validated inbound Host and strategy selection is controlled, with regression
assertions. Earlier failed attempts are not reported as successful executions.

## Actual real-model five-scenario smoke

See `end_to_end_smoke.json`. This ran browser → production Next → local FastAPI →
existing pinned real dense/CE weights → owned SQLite → saved views. It used only
the existing 100 handcrafted fictional documents and in-RAM fixture vectors.
No scientific corpus embeddings/index were rebuilt, and no benchmark dataset,
queries/qrels/SciFact TEST, shared embedding cache or external LLM was accessed.
The existing smoke-only >=20 scored-row coverage gate was reused without tuning.

- S0 prefix: 10 logical selections, one round, 10 compatible hits/0 attempts;
  correctly abstained under the smoke-only >=20-row gate (ABSTAIN_NO_SUPPORT).
- S3 multi-round: 10+10 same-pool selections, evidence_only, 20 logical pairs,
  20 actual attempts, 0 hits, no fabricated answer.
- Budget-limited: cap10, 10 logical pairs, 10 hits/0 attempts, abstained with
  LOGICAL_BUDGET_EXHAUSTED and no overspend.
- Warm reuse: same exact query/model/corpus, 20 logical pairs, 20 hits/0 new
  attempts, two rounds, evidence_only.
- Full fallback: 10+90 eligible selections, 100 logical pairs, 20 hits/80 new
  attempts, two rounds, evidence_only. The fallback did not reselect the first10.

Final population: five persisted executions, 160 logical pairs, 100 actual
attempts, 60 hits and zero observed budget violations. These are functional smoke
observations, **not RQ6/CS4/CS5/Experiment C results or performance superiority**.
Navigation from the first Playground result to Inspector/Trace produced one POST
total; all subsequent navigation used GETs. Timeline terminal totals matched the
backend ledger, and metrics/history referred to the same request identities.

Pinned identities recorded by the smoke:
dense sentence-transformers/all-MiniLM-L6-v2 revision
1110a243fdf4706b3f48f1d95db1a4f5529b4d41; CE
cross-encoder/ms-marco-MiniLM-L-6-v2 revision
233902d25c440f23af6f7d6e94d2946bac0bee0a. Loaded identities include SHA-256 weights
in the smoke report. No real external answer generation was invoked.

## Screenshots and artifacts

- [Overview](screenshots/overview.png), [light Overview](screenshots/overview-light.png).
- [Playground](screenshots/playground.png).
- [Candidate Inspector](screenshots/inspector.png), [mobile Inspector](screenshots/inspector-mobile.png).
- [Agent Trace](screenshots/agent-trace.png).
- [Experiments: honest empty research state](screenshots/experiments.png).
- [Execution Logs](screenshots/logs.png).
- [Source/artifact manifest](manifest.json), [actual smoke evidence](end_to_end_smoke.json).
- Test XML/log records, dependencies.json, build.log and visual_review.json are
  in this same results/improvement_3/ag4 directory. Runtime SQLite, npm cache,
  partial browser download and browser temporary output are not source artifacts.

These screenshots contain only the explicitly fictional demonstration passages,
public model identities and sanitized/HMAC request metadata, not private content.

## Startup and reproduction

Full exact install/backend/dev/build/test/demo commands are in
[ui/README.md](../../../improvement/improvement_3/ui/README.md). In brief, from ui/:

```powershell
npm.cmd ci
npm.cmd run dev
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run test
npm.cmd run build
npm.cmd run start
$env:PLAYWRIGHT_CHANNEL='chrome'
npm.cmd run test:e2e
```

For actual resources use the existing backend serve module with an owner resource
factory. The explicit fictional model demo is a separate opt-in command; it is
never the default API registry. Use one localhost backend process and start with
a new owned store/adapter cache for a fresh five-scenario smoke. Browser credentials
are never read from NEXT_PUBLIC variables. The proxy remains loopback-only.

## Git checkpoints, file inventory and scope

Branch: mth/imp3_agentic_system.

- AG3 checkpoint: b83aa1c6a81d83806dea628480edf92ec3852154,
  `feat(imp3): implement iterative reranking and local API backend (AG3)`.
  Only 26 AG3 manifest-owned non-README files, after matching their hashes.
- AG4.0 preserved parent checkpoint: 02b62337f8b39fc1e5dbbc228befa04de7bf5727,
  `docs(imp3): finalize PoolAdapt Studio frontend specification (AG4.0)`.
  Four planning documents plus the explicitly permitted combined README update.
- AG4 checkpoint: this commit, with message
  `feat(imp3): complete PoolAdapt Studio v0.1 and local lifecycle management`.
  Destination: `origin/mth/imp3_agentic_system`. Git history supplies this commit's
  hash; it is intentionally not embedded in its own hashed manifest.
- Existing AG3 and AG4.0 commits remain ancestors. No merge or history rewrite.

Created: ui/ application/config/lockfile/proxy/components/features/tests/startup
documentation; api/inspection_schema.py and experiments.py; monitoring/inspection.py;
tests/test_studio.py and studio_local_models.py; this report, manifest and actual
verification/screenshot records. Modified within Improvement3: optional engine/
result/CE snapshot plumbing, routes/service/existing SQLite store, README and three
planning documents with actual implementation addenda. Full path/hash inventory
is in manifest.json. Product specification and original trace schemas preserved.

The checkpoint includes only reviewed Improvement 3 source, tests, documentation,
PowerShell lifecycle scripts and the explicit lightweight evidence inventory in
manifest.json. Reviewed report/manifest/verification files are added explicitly
from the otherwise ignored results tree; the existing research artifact exclusion
policy is unchanged. Raw lifecycle attempts, machine-specific verification scripts,
PID files, screenshots, runtime databases, installed dependencies, datasets, weights,
embedding caches, credentials and temporary files remain local and excluded.
Sanitized copies of the completed verification records are in `verification/`;
references elsewhere in this report to original records/screenshots describe the
local evidence and do not imply those original files are part of the checkpoint.
No Improvement 1/2, original src/ layout or historical research output was changed.

## Local startup, shutdown and verified lifecycle

`improvement/improvement_3/start_local.ps1` starts the authorized fictional demo
using installed dependencies and pinned offline models, waits for FastAPI and
Next.js proxy readiness, then opens the browser (`-NoBrowser` is available).
`stop_local.ps1` stops only its recorded process tree, checks process identity by
PID, creation time and executable, releases ports 3000/8000 and clears owned state.
Both scripts resolve paths relative to the repository and serialize lifecycle
operations with a lock. Duplicate starts do not create another managed instance;
occupied unmanaged ports fail explicitly and startup failure cleans up owned work.

Lifecycle fixes address Windows process-identity availability after launch,
listener/child discovery races during Next.js startup, and child shutdown races
where taskkill stderr previously interrupted cleanup. Snapshot creation times are
matched against live identities before managing descendants; endpoint ownership
is checked before and after readiness responses.

The existing completed verification report confirms **start -> stop -> start PASS**:
first and second starts returned Overview HTTP 200, ready/live backend and matching
direct/proxied health, strategies and metrics responses. Shutdown stopped all owned
processes and released both ports. Unrelated Python/Node processes were preserved.
The verification harness also checked duplicate-start identity stability. The
second start was left running at the time of verification. The compact sanitized
record is [local lifecycle summary](verification/local_lifecycle_summary.json).
No completed tests, build or lifecycle run was repeated during Git finalization.
UI/UX improvements and extra frontend features are deferred to separate changes.

## Remaining dependencies and AG5 readiness

Local AG4 is ready for review/use. Genuine 2B learned-selector artifacts, their
S2/S4 activation, verified research aggregates and final RQ6 evaluation remain
outside AG4. Real answered-generation validation is pending separate authorization;
UI answered/error states use labeled contract fixtures in tests only.

Stored evidence is intentionally sanitized: raw answers/passages cannot be
rehydrated after reload; legacy/expired candidate snapshots are unavailable.
Full retrieval-list overlap is unavailable; V03 correctly scopes membership to
the retained pool. Model/index cold/warm startup metadata is unknown. Snapshot/
index retention is bounded; full trace time retention/storage quotas are future work.

AG5 remains dependent on genuine Improvement2B integration and an approved research
evaluation protocol/artifacts. UI functional tests do not satisfy that evaluation.
Cloud/public deployment remains unimplemented: authentication/ownership, rate
limits/quotas, distributed admission/cancellation, Vercel/Modal timeout compatibility,
persistent storage/retention, resource isolation and cost controls need explicit
deployment work. Future backend App is separate pooladapt-api; AI Tutor untouched.

**STOP after the AG4 Git checkpoint. No AG5, cloud resources or public deployment performed.**
