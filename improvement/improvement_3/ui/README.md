## Modal cloud mode amendment (2026-12-14)

Run `../start_cloud.ps1` with server-only `POOLADAPT_BACKEND_URL`, `POOLADAPT_MODAL_KEY` and `POOLADAPT_MODAL_SECRET`. It starts Next.js only. The URL must be the actual deployed PoolAdapt endpoint; no endpoint is configured until deployment succeeds. Never put credentials in NEXT_PUBLIC variables. The server proxy preserves the existing page/API contracts and routes; Modal proxy authentication is attached server-side. Reads do not poll automatically; use Refresh on Overview. A cold-start failure is not operational readiness; recheck owner initialization. Existing local mode remains available through start_local.ps1.

Improvement 2C is CLOSED_WITH_INCONCLUSIVE_FINDINGS, no learned selector was accepted, and AG5.2 is NOT_AUTHORIZED in this scope. S0/S1/S3 remain supported; S2/S4 are unavailable. Earlier pending-2B/2C statements below are historical. No benchmark metrics are invented or populated by cloud smoke tests.

# PoolAdapt Studio

Local Next.js research console for the existing Improvement 3 FastAPI service.
English UI, six routes, saved HMAC candidate snapshots, event graph, separate
live/offline metrics. No external LLM or benchmark dataset is needed for UI use.

## Install and start

For convenient development with the existing installed dependencies and authorized
offline fictional demo, run from the repository root:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\improvement\improvement_3\start_local.ps1
# Later, stop only the processes owned by these scripts and their children:
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\improvement\improvement_3\stop_local.ps1
```

From this `ui/` directory, use `powershell.exe -NoProfile -ExecutionPolicy Bypass -File ..\start_local.ps1`
and `powershell.exe -NoProfile -ExecutionPolicy Bypass -File ..\stop_local.ps1`.
The execution-policy option applies only to that process and changes no saved policy.
Startup waits for backend readiness and the Next.js
health proxy before opening the default browser. Optional: `-NoBrowser` and
`-TimeoutSeconds 600`. No installation, build or model download is performed.
PIDs, creation times, executable paths and logs are recorded under
`results/improvement_3/ag4/local_dev/`; preserve the process state until shutdown.
Ports held by manually started servers cause a conflict; stop those in their
original terminals first. These scripts never adopt or stop unrelated processes.
See [lifecycle details](../README.md#ag4-local-pooladapt-studio-application).

The original individual setup/start commands are retained below for reference.

From this directory in PowerShell, use the existing Node 24/npm 11 environment:

```powershell
$env:npm_config_cache='D:\NAM 4\pooladapt\results\improvement_3\ag4\npm-cache'
npm.cmd ci
$env:POOLADAPT_BACKEND_URL='http://127.0.0.1:8000'
$env:POOLADAPT_PROXY_TIMEOUT_MS='125000'
$env:NEXT_TELEMETRY_DISABLED='1'
npm.cmd run dev
```

Open http://127.0.0.1:3000. The default backend may have no registered corpus;
the UI then shows readiness/unavailable states rather than inventing data.
Environment examples are in `.env.example`; actual `.env.local` is ignored.
Credentials are server-only. This proxy intentionally permits local destinations
only; public deployment needs explicit authentication/ownership and host policy.

Start the ordinary backend from repository root, in a separate terminal:

```powershell
$env:PYTHONPATH='results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE='1'
& .task-report-env/Scripts/python.exe -B -m improvement.improvement_3.api.serve --storage results/improvement_3/ag4/service/traces.sqlite3
```

Supply the existing `--resource-factory owner_module:create_registry` for trusted
preinitialized resources. A browser request cannot select paths or load models.
Do not point the trace store at research caches or a foreign SQLite file.

For the explicitly authorized fictional demonstration only, use this alternative
backend command (not both backend commands simultaneously):

```powershell
$env:PYTHONPATH='results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
$env:POOLADAPT_STUDIO_SMOKE_STORAGE='results/improvement_3/ag4/local_demo/traces.sqlite3'
& .task-report-env/Scripts/python.exe -B -m improvement.improvement_3.tests.studio_local_models
```

The explicit demo reuses the AG3 100 handcrafted documents and pinned local
weights, initializing only their in-RAM fixture vectors. It opens no scientific
corpus, benchmark queries/qrels or shared embedding cache. It uses the existing
smoke-only >=20 CE-scored rows/lexical-coverage gate, never a tuned research policy.
S0 may correctly abstain after its 10-row prefix under that gate. S3 reaches
evidence-only completion after 10+10. Fallback is owner-enabled for this demo.

## Verify

From ui/:

```powershell
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run test
npm.cmd run build
npm.cmd run start
# Separate terminal, with the explicit model demo and production Next server running:
$env:PLAYWRIGHT_CHANNEL='chrome'
npm.cmd run test:e2e
```

Playwright uses an isolated temporary Chrome profile, not the user's profile.
`PLAYWRIGHT_CHANNEL=msedge` can use installed Edge. Omitting the channel uses
Playwright's matching bundled browser if installed. The attempted Chromium
download on this machine hit Windows DLL extraction permissions; actual browser
verification used installed Chrome successfully. No system policy was changed.
For a fresh smoke run, restart the model process with a new owned storage path:
the five-scenario test expects a clean fixture adapter cache and five observations.
Existing reports/databases should be preserved, not overwritten as research data.

From repository root for backend tests:

```powershell
$env:PYTHONPATH='results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:PYTHONDONTWRITEBYTECODE='1'
& .task-report-env/Scripts/python.exe -B -m pytest improvement/improvement_3/tests -q -p no:cacheprovider --junitxml=results/improvement_3/ag4/backend_all_tests.xml
```

No Python packages were installed or research environment changed for AG4.
`package.json` and `package-lock.json` record exact frontend dependencies. ESLint
9.39.5 is retained because Next's transitive React/import/accessibility plugins
reject ESLint 10; npm reports the v9 support deprecation. No forced peer bypass
remains, and the final peer tree/lint checks pass. TypeScript 5.9.3 also satisfies
the actual Next config peer maximum (<6.1), unlike registry latest TypeScript 7.

## Data and privacy

- One explicit Run action sends one POST, with an app-root in-flight guard and
  no automatic retry. Navigation/filtering uses GETs only.
- Raw query/evidence/answers are transient browser memory only, at most ten
  results, with a 30-minute expiry sweep and explicit Clear. Reload restores
  sanitized metadata, never raw answer content or inference.
- Snapshots include <=100 actual candidates/pool, <=10 pools and <=20 rounds,
  numerical allowlisted existing features, HMAC references and actual score/cache
  outcomes. Historical missing/expired snapshots remain unavailable.
- The existing owned SQLite store adds an AG4 metadata table; no new database
  product/service. Retain 100 latest sidecars (max 4 MiB each) and 10,000 index
  rows. Original AG3 trace retention is unchanged; quota/time-based trace cleanup
  and cloud retention remain deployment work.
- Pair-cache no_reuse/all_reused/mixed is observed; model/index startup regime
  remains unknown. Live requests have no nDCG/Recall/MRR or monetary estimates.
- The approved research catalog is empty. V09-V13 render honest pending states;
  chart fixtures live only under tests. S2/S4 remain disabled pending genuine 2B.

See `results/improvement_3/ag4/ag4_report.md` and `manifest.json` at repository
root for actual verification evidence, screenshots, implementation limitations
and Git checkpoints. These results are ignored by existing repository rules.
# Optional Gemini backend integration

Gemini generation is disabled by default and configured only in the backend. See
[Gemini configuration](../docs/gemini_configuration.md) for the dedicated hidden
credential prompt, approval scope and token/spend limitations. No credential is
exposed through `NEXT_PUBLIC` or forwarded to the frontend process by local startup.
Playground follows backend readiness and displays answer/citations, generation
usage/estimated cost/latency and existing CE counters without changing the layout.
Real-provider validation remains pending explicit consolidated approval.
