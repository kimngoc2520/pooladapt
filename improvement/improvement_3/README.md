# Improvement 3: PoolAdapt agentic system and PoolAdapt Studio planning

**PoolAdapt Studio v0.1 (Functional MVP), accepted COMPLETE for local development.**

**AG1 design preserved; AG2 engine and AG3 local backend implemented.
AG4.0 web planning COMPLETE; AG4.1–AG4.7 implemented and verified locally;
AG5 pending research integration.**
Research: candidate-level selective reranking for large candidate pools in
Agentic Hybrid RAG. The question is whether bounded orchestration can control
cost, latency and output quality in practical usage, not whether an agent or
adaptive allocation has already demonstrated superiority.

## AG4.0: PoolAdapt Studio specification

The approved frontend direction is **Next.js App Router + TypeScript + Tailwind
CSS + shadcn/ui**, replacing the provisional AG1 Streamlit/Plotly proposal.
Use Lucide React, Recharts, TanStack Table/Query, React Flow and Zod, with
Vitest/Playwright; retain FastAPI, the existing Python state machine and local
AG3 trace store. At AG4.0 no frontend project or dependencies had been initialized.
The approved root, now implemented, is `improvement/improvement_3/ui/` in this repository.

Planning documents (authoritative for future frontend work):

- [Product specification: six pages and all 17 visualizations](docs/web_product_specification.md).
- [Frontend architecture, environment and dependency recommendations](docs/frontend_architecture.md).
- [Verified AG3 API contract and proposed minimal extensions](docs/frontend_api_contract.md).
- [AG4.1–AG4.7 file-level roadmap and acceptance plan](docs/ag4_implementation_plan.md).
- [AG4.0 completion report](../../results/improvement_3/ag4/ag4_planning_report.md).

Pages: Overview, Playground, Candidate Inspector, Agent Trace, Experiments and
Execution Logs. Completed traces/budget/latency can use existing APIs; complete
durable candidate inspection, request history and richer operational metrics
need proposed additive metadata extensions. Offline charts wait for approved
verified aggregates. S2/S4 and genuine learned scores remain unavailable pending
Improvement 2B integration. Evidence-only mode never implies a generated answer.

Node 24.18.0 and npm 11.16.0 are available; use `npm.cmd` under the current
PowerShell policy. AG4.0 changed documentation only, preserved uncommitted AG3
work and performed no inference, installations, benchmark access or deployment.
The AG4.0 baseline was subsequently approved and implemented. See the current
AG4 status below; the planning statements above describe the historical freeze.
Historical AG1 source references below remain historical; frontend planning
supersedes only their provisional UI/stack proposals, without rewriting them.

## AG4: local PoolAdapt Studio application

From the repository root in PowerShell, start the existing authorized fictional
demo and frontend (installed dependencies and pinned local models are required):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\improvement\improvement_3\start_local.ps1
```

The script waits for FastAPI readiness on port 8000, starts Next.js on port 3000,
verifies the frontend health proxy, then opens the default browser. It downloads
nothing and installs nothing. Use `-NoBrowser` to skip opening the browser, or
`-TimeoutSeconds 600` for slower model startup (default: 300 seconds per service).
Scripts resolve paths relative to themselves, so they also work from other directories.

To shut down the processes started by these scripts, including their children:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\improvement\improvement_3\stop_local.ps1
```

Process identities (PID, creation time and executable), logs and the lifecycle lock
live in `results/improvement_3/ag4/local_dev/`. Keep `processes.json` until shutdown.
`-ExecutionPolicy Bypass` applies only to the launched PowerShell process; it
allows these local scripts under this machine's existing restrictive policy
without changing the user or machine execution policy.
Duplicate starts leave managed processes running; use stop then start to restart.
Startup failures clean up owned processes. Concurrent start/stop operations are
rejected. Process-tree and port inspection must be available to the current user.
An existing manually started server is not adopted: occupied ports are reported
as conflicts, and unrelated Python/Node processes are never stopped. Stop those
manual servers from their original terminal before switching to these scripts.
Successful shutdown releases ports 3000/8000; any unrelated listener is reported
and left running. The scripts use the same offline demo environment and commands
documented in [the UI README](ui/README.md), with no research-policy changes.

All six routes are implemented in `ui/`: Overview, Playground, Candidate Inspector,
Agent Trace, Experiments and Execution Logs. All 17 visualization components exist;
V01–V08 and V14–V17 consume recorded execution metadata, with unknown/missing values
preserved. V09–V13 have functional chart components and honest empty states because
the approved aggregate catalog is empty. No benchmark result is fabricated.

Additive backend capabilities: per-corpus readiness; HMAC candidate sidecars captured
during execution; GET `/inspection/{request_id}`; bounded GET `/requests`; operational
action/budget/cache/timestamp metadata; read-only GET `/experiments` and
`/experiments/{id}`. Existing five AG3 endpoints and strict trace schema remain
compatible. No raw query, passage or answer was added to durable logs.

The frontend uses app-root submission protection, no POST retry, GET-only navigation,
runtime Zod validation, a server-side local route allowlist, bounded polling and
transient result caching. S2/S4 and real external generation remain unavailable.
Pair-cache reuse is measured; model/index cold-warm lifecycle remains unknown.

Use [UI startup and dependency instructions](ui/README.md). Actual tests, five-case
real offline-model browser smoke, screenshots, source hashes and limitations are
in [AG4 report](../../results/improvement_3/ag4/ag4_report.md) and
[manifest](../../results/improvement_3/ag4/manifest.json). The checkpoint includes
reviewed lightweight sanitized verification copies; runtime artifacts remain ignored.
AG3 and AG4.0 checkpoints are preserved in history. AG5 and cloud deployment were not
started. No benchmark queries/qrels, shared research caches or external LLMs used.

Source inspected: `328355c1e34f318d0ff0d0c2f0553d6ab6b19913`, branch
`mth/imp3_agentic_system`. The requested `D:/NAM 4/pooladapt-3` did not exist;
the user explicitly authorized the clean `D:/NAM 4/pooladapt` checkout instead.
No new worktree was created or teammate worktree inspected.

Start with [architecture](docs/architecture.md), then the authoritative
[integration contracts](docs/integration_contract.md) and
[policy/budget semantics](docs/agent_policy_design.md). Supporting documents:

- [Verified repository interfaces and dependency limitations](docs/repository_integration_analysis.md).
- [AG1–AG5 implementation roadmap](docs/implementation_plan.md).
- [RQ6 evaluation design and acceptance criteria](docs/evaluation_protocol.md).
- [API, UI and observability](docs/api_ui_design.md).
- [Proposed configuration](configs/agentic_config.yaml) and
  [trace schema](schemas/execution_trace.schema.json), both design artifacts.
- [AG1 report](../../results/improvement_3/ag1/ag1_report.md) is located at
  repository-root `results/improvement_3/ag1/ag1_report.md` (not a runtime result).

Fixed Budget + Fixed Prefix-K is the first real strategy. Fixed Budget + Learned
Selector is a separate plug-in combination, pending a genuine frozen artifact.
Adaptive budgets are optional, experimental, and disabled initially. Existing
controller/H4 findings do not justify accepting either as a replacement and do
not establish that all adaptive methods fail. Improvement 2B remains independent;
neither trained scorers nor unavailable deployment artifacts are invented here.

FiQA Task A completion evidence is reused as historical provenance, not rerun.
No shared cache is copied or modified. Machine-local resource overrides are
required before later implementation; benchmark queries/qrels and SciFact TEST
remain outside AG1. During AG1 no installation, model loading, inference,
training, CS4/CS5, commit, push or merge was performed.

## AG2 implementation

`agent/` contains typed request state/actions, an atomic request ledger, the
deterministic policy, observable evidence gate and orchestrator. `adapters/`
reuses preloaded BM25/dense retrieval, existing RRF/features, real fixed-prefix
selection and CE inference. `monitoring/trace.py` provides HMAC-filtered traces,
memory storage and exclusive request-owned JSONL storage. `tests/` contains only
clearly labeled synthetic fixtures and focused tests; no fixture is a trained
model or production strategy. No original `src/` implementation was duplicated
or modified. This scoped layout follows the AG2 request rather than moving AG1
or changing another improvement's code.

Working paths: S0 static prefix; S3 bounded prefix orchestration; S1 full rerank
only with a 100-document pool and sufficient admitted budget. S2/S4 reject absent
genuine frozen learned artifacts. Future selector/controller adapters are
independent; their presence is not proof of completed model integration.

There is no external generation provider. A sufficient evidence gate returns
`status="evidence_only"`, `answer=None`; insufficient/unknown evidence abstains.
The default rule has no approved threshold and returns UNKNOWN for otherwise
usable evidence. A caller can explicitly configure the provisional lexical
coverage rule; it is not a calibrated correctness probability or tuned result.
No default threshold was written back into the AG1 configuration.

```python
from pathlib import Path
from improvement.improvement_3.agent.state import EngineConfig
from improvement.improvement_3.agent.orchestrator import AgentEngine

# preloaded_hybrid / preloaded_ce are explicit caller-owned resource adapters.
# Resource loading, corpus indexing and model downloading are not request actions.
settings = EngineConfig.from_ag1(
    Path("improvement/improvement_3/configs/agentic_config.yaml"),
    allow_cooperative_deadlines=True,
)
engine = AgentEngine(preloaded_hybrid, preloaded_ce, config=settings)
result = engine.run("a permitted user query", strategy="S0")
# Default unapproved evidence rules abstain; no answer is fabricated.
```

Deadlines are **cooperative**: pre/post-stage monotonic checks, no subsequent
work after timeout, and late outputs discarded. In-flight synchronous model
calls cannot be interrupted. Hard mode is rejected; loading the AG1 design's
hard-worker requirement needs explicit cooperative opt-in. Atomic pair/action/
iteration caps are enforced. Deployment-wide queues, process cancellation and
provider/token execution remain AG3 prerequisites, not implemented services.

Reranker cache misses go to adapter-owned memory, never shared scientific files.
Pair identity includes exact active query and actual CE document text plus a
corpus/model/preprocessing namespace. Logical, unique, attempted, successful and
uncertain pairs are distinct. Cache hits are tracked separately in the ledger
and `result.usage`; unchanged AG1 trace budgets expose logical/attempt counts
from which hit counts are derivable for this no-hidden-retry implementation.

AG1 trace structure is preserved. Evidence-only completion uses `COMPLETED` /
`EVIDENCE_SUFFICIENT` internally and never `ANSWER_COMPLETE`; this is the explicit
AG2 evidence-only extension. End-to-end AG2 timing ends at trace assembly and
excludes final persistence; full API/service latency is not yet implemented.
Memory traces are not durable; JSONL access-ID matching is not service
authentication. HMAC keys are ephemeral to the engine instance. Structural
checks cover the schema vocabulary; optional full `jsonschema` validation is
used only if already available. No package is installed automatically.

Run the focused suite in an existing compatible environment:

```bash
python -B -m pytest improvement/improvement_3/tests -q -p no:cacheprovider
```

The optional `tests/smoke_local_models.py` uses existing pinned offline weights
and 100 handcrafted documents only, never dataset files. See repository-root
`results/improvement_3/ag2/ag2_report.md` and `manifest.json` for actual test and
model-smoke outcomes, deviations, examples and remaining limitations. No AG2
benchmark quality/cost improvement, API/UI readiness or learned-model completion
is claimed.

## AG3 local backend

AG3 adds opt-in **same-pool incremental selection**. S3 starts with Prefix-K,
assesses intermediate CE results, then selects only previously unreranked rows.
The original selector interface receives aligned remaining rows/features with
original RRF ranks; a future genuine 2B selector can implement that interface.
Compatible CE scores merge across rounds into one CE tier, sorted by CE score,
then original RRF rank and ID. The unscored tail stays in RRF order. No CE/RRF
score-domain mixing, duplicate pair selection or unnecessary CE recomputation.
Rewritten queries reset the active score view and use distinct pair keys.

Incremental behavior is disabled in `EngineConfig()` for AG2 compatibility and
explicitly enabled by the AG3 service. Selection, retrieval, action, logical-pair,
new-attempt and monotonic deadline limits are cumulative across the request.
Optional owner-enabled/client-permitted full fallback scores only the remaining
pool (e.g. 10+90), subject to actual cache-aware admission. A non-grid remainder
is recorded as its actual size. AG1 design/config/schema and AG1/AG2 historical
reports remain untouched; `ag3_trace_extension.json` documents the additive trace
version/reasons. This is an engineering capability, not evidence of quality gains.

The five endpoints are `POST /query`, `GET /trace/{request_id}`, `GET /metrics`,
`GET /strategies` and `GET /health`. S0, S1 (100 rows and adequate budget), and S3
are available for registered resources. S2/S4 explicitly reject absent genuine
learned artifacts. Default evidence rules remain UNKNOWN until the owner supplies
an explicit evaluator. No evidence threshold was tuned or approved by AG3.

Install the isolated API layer only after approval. For the current checkout the
approved installation used `uv` because `.task-report-env` has no pip:

```powershell
uv pip install --python .task-report-env/Scripts/python.exe --target results/improvement_3/ag3/runtime_deps -r improvement/improvement_3/requirements-ag3.lock.txt
$env:PYTHONPATH='results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE='1'
& .task-report-env/Scripts/python.exe -B -m improvement.improvement_3.api.serve
```

The same lock can be installed with `python -m pip install --target ... -r ...`
using an existing compatible interpreter with pip. The research environment's
model packages are reused, not replaced. No Streamlit/Plotly is installed.
Pinned API versions are recorded in `requirements-ag3.txt`; exact isolated
transitive versions are in `requirements-ag3.lock.txt`.

The default application has no corpus: `/health` is live but not ready and
`/query` rejects unavailable resources. No benchmark loader or synthetic demo is
silently substituted. Register owner-initialized resources once with a trusted
local factory, then start with `--resource-factory your_local_resources:create_registry`:

```python
from improvement.improvement_3.api.dependencies import CorpusResources, ResourceRegistry

def create_registry():
    # Obtain preinitialized owner resources here, once per lifespan.
    # Their construction/cache verification is explicit, never a /query action.
    return ResourceRegistry({'local': CorpusResources(preloaded_hybrid, preloaded_ce)})
```

`api/local_resources.from_verified_cache` also accepts an already initialized
BM25 object/corpus, owner-supplied pinned model specifications and cache path.
It reuses Task A's `verify_dense_cache`, `dense_model` and `hydrate_dense` without
document re-encoding. Missing/incompatible caches raise; they never start
preparation. Supply shared resource roots to `create_app(..., shared_roots=...)`
to guard deployment storage. The example local settings file contains placeholders,
not private paths or credentials. It is documentation, not an automatic loader.
The full FiQA index/cache route was not executed in AG3; use an appropriately
provisioned environment and separate authorization for benchmark work.

Example request (engineering caps may only reduce server limits):

```json
{"query":"a permitted user question","corpus_id":"local","strategy_id":"S3",
 "limits":{"logical_ce_pairs":30,"ce_attempt_pairs":30,"selection_rounds":3},
 "generation_mode":"evidence_only","allow_fallback":false}
```

The response includes evidence, candidate score columns, round selections,
actions/reasons, actual usage, timings, evidence verdict and identity/provenance.
`evidence_only`, `answered`, `abstained`, `failed` and `timed_out` are distinct.
Validation errors are 422; inactive capabilities 409; resource/admission failures
503; cooperative timeouts 504. Unknown/insufficient evidence never generates an answer.

Evidence-only mode requires no LLM. The optional provider-neutral structured JSON
gateway requires both explicit owner authorization and a configured generator;
API clients cannot enable it. Credentials come from an environment variable name,
never source, query bodies or traces. Retrieved text is untrusted data; no tools
are executed. Output is bounded, late/error/invalid responses are discarded, and
citation IDs must belong to supplied evidence. Membership is not factual or
faithfulness verification. Unknown tokens/cost stay null; there are no invented
usage estimates. External answer generation remains **PENDING, not called**.

Models/retrievers/cache live across requests. A process-wide single-flight limiter
rejects excess work immediately, covering retrieval and CE/GPU use. The slot is
held until an uncancellable synchronous call really returns. Deadlines are
cooperative, not hard cancellation; HTTP timeout does not cancel remote compute.
Run one worker on **127.0.0.1**. This localhost development service has no multi-user
authentication; request IDs and host/origin checks are not authentication. Remote
deployment needs authorization, process isolation/cancellation, distributed
admission, durable secret/key management, quotas and retention controls.

SQLite stores AG2-style privacy-filtered engine traces plus a separate AG3 service
envelope. The engine trace describes evidence completion; the envelope records
generation and service outcome. Raw queries, passages, answers, citation text,
keys and provider exception strings are not persisted. Trace IDs/documents are
HMAC-filtered; ephemeral per-engine keys do not provide stable cross-request/raw
content recovery. Default raw evidence is returned only in the live response.
Storage rejects foreign SQLite files/shared resource roots; persistence failures
never report durable success. Trace retention/quotas remain deployment work.

Metrics report observed pairs/cache hits/rounds/retries/fallbacks/errors, budget
utilization and latency P50/P95 with sample/missing counts. Populations separate
mock, illustrative and measured records and can filter by strategy. The window
is the last 10,000 persisted service observations; pre-admission rejections are
separate process-local counters. Unlabeled quality and monetary cost are unavailable.
End-to-end timing covers admission through engine persistence and generation,
excluding final metrics commit, response serialization and transport. Unexecuted
stages stay null. These are service observations, not RQ6 performance conclusions.

Run regression/API tests in the approved environment with:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& .task-report-env/Scripts/python.exe -B -m pytest improvement/improvement_3/tests -q -p no:cacheprovider
```

The optional real-model API smoke is
`python -B -m improvement.improvement_3.tests.smoke_api_local_models`.
It uses existing offline weights, 100 handcrafted documents and an invented query,
with a disclosed smoke-only observable evidence gate. It is an in-process ASGI
check, not benchmark evaluation or external answer generation. Actual outcomes,
test counts, examples, file hashes and AG4 prerequisites are recorded in
`results/improvement_3/ag3/ag3_report.md` and `manifest.json`.
