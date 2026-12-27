# AG5.6 implementation plan — authored scenarios and bounded end-to-end validation

Status: **PLAN ONLY; not implemented or executed**. Prepared 16 December 2026 after verified AG5.5A/B/C closure. No deployment, resource initialization, model/provider call, policy change, commit or push is authorized or performed by this plan.

## Purpose and acceptance boundary

Demonstrate the practical part of RQ6: a bounded Agentic Hybrid RAG workflow can retrieve, select/rerank, expose its decisions and costs, answer with supported citations when evidence is sufficient, and abstain otherwise. Engineering acceptance is correct behavior and accounting, including honest failure or abstention; it is not proof that AUTO outperforms fixed prefixes.

AG5.5 supplied 28,440 complete measured requests with no reported budget violations, but every request abstained under `minimum_coverage=null`. Pool-aware AUTO offered no Holm-significant nDCG advantage and used more pairs than stability-only at caps 50/100. AG5.6 must address the evidence/generation gap explicitly, preserve those findings, and never use TEST outcomes to tune a gate, selector or threshold. Keep S2/S4 unavailable. Keep AUTO labeled experimental.

Do not promise that a complex query will produce an AUTO win. If AUTO stabilizes before the necessary evidence arrives, capture that limitation and abstain rather than changing the frozen policy or searching for a favorable replacement query.

## Existing implementation and concrete gaps

- `agent/orchestrator.py` already has distinct AUTO/AUTO_STABILITY branches, disjoint prefix expansion, budgets and decision traces. `agent/auto.py` holds the frozen SciFact TRAIN policy. Reuse these branches and retain their identities; no AUTO redesign belongs to this milestone.
- `agent/evidence.py::ObservableEvidenceEvaluator` returns UNKNOWN with the current null threshold. Simply enabling a provider cannot make the sufficient-evidence branch reachable. Introduce an independently versioned **authored-scenario assessor**, leaving the frozen benchmark evaluator and configuration files unchanged.
- `api/service.py` already gates answer generation on a sufficient verdict, filters context to supported IDs and rejects invalid/foreign citations. `api/dependencies.py` defaults `external_generation_authorized=False`. `api/research_resources.py` registers real resources with `generator=None`. A real scenario resource and provider must be injected server-side and admitted explicitly; a client `generation_mode='answer'` is not authorization.
- `cloud/runtime.py` currently admits exactly SciFact and FiQA in its owner declaration and maps factories by those names. It creates the cloud app with generation disabled. Add a separate owner-controlled authored-scenario resource path; do not alias it to FiQA, alter a benchmark corpus, broaden arbitrary file access, or initialize FiQA for the demo.
- `cloud/modal_app.py` packages explicit sources/configurations, uses a read-only resource volume, one T4 owner, one concurrent input and an authenticated endpoint. Its existing contract excludes LLM credentials. Future provider integration therefore needs a narrow, explicit backend packaging/secret change, not an assumed existing capability. Do not import benchmark datasets/qrels/evaluation archives into the service image.
- `ui/components/auto-decisions.tsx` already implements `AutoDecisions`, `RecordedActions` and `InferenceCost`, including logical/actual pairs, cache hits and service timers. Extend and verify these components rather than creating a second dashboard. UI work must follow `ui/AGENTS.md` and installed Next.js documentation when implementation starts.
- Service defaults (five rounds, twenty actions; cloud duration currently 120 seconds) differ from the benchmark's ten rounds/twenty-four actions. A cap-100 scenario cannot be assumed to admit ten rounds. Record effective limits and stop reasons. Initial live cases below use at most five rounds; do not silently change service defaults to reproduce a benchmark.

## Work package 1 — freeze permitted authored tasks and references

Create a small, separate corpus, proposed ID `ag56-authored-v1`, with approximately 120 short, fictional public-style documents so N=100 is feasible. It must contain no SciFact/FiQA TEST texts, labels, answers or saved scores. Proposed theme: a fictional laboratory's opening hours, equipment returns and holiday procedures. Keep its corpus, indexes, embeddings and runtime cache under separate owned paths; never overwrite existing resource/benchmark files.

Before running any model, freeze the corpus SHA, question text/order, reference claims, source document IDs/spans, deliberately absent facts, strategy/cap assignments and rubric. Do not choose cases or rerun them to manufacture a successful adaptive trajectory. Generated synthetic score fixtures are for functional tests only and are never reported as measured retrieval quality.

Implement an owner factory for the small resource through the existing retrieval adapters (BM25 top100 + dense top100, RRF k=60, N=100), existing candidate features and CE identity. Preserve the architecture boundary: the router invokes retrieval and PoolAdapt/selectors; it does not select documents itself. Reuse verified model snapshots; any new authored document embeddings are a separately authorized one-time resource preparation cost, not a rerun of completed benchmarks. Fail on cache/identity mismatch; do not fetch new weights automatically.

Proposed authoring outputs: `scenarios.json`, `corpus_manifest.json`, `reference_claims.json`, `scenario_rubric.md` and resource identity metadata under a new AG5.6 directory. These files are to be created during later implementation, not supplied as executed evidence by this plan.

## Work package 2 — evidence and generation contracts

Separate two kinds of evidence:

1. Offline deterministic fixture tests may inject explicit sufficient/insufficient verdicts to test orchestration and generation gating. Mark these as synthetic; they cannot establish semantic sufficiency or real model quality.
2. For a live authored scenario, implement a narrow assessor with predeclared observable requirements (required entities/conditions and a returned source-span map). It may use only the query and retrieved evidence at runtime. Keep the reference answer and gold claim set in the evaluator, outside the policy/generator's inputs. A hand-authored task-specific rule is a transparent scenario mechanism, not a learned/general calibrated assessor. When it cannot verify all required conditions, return UNKNOWN/INSUFFICIENT and do not dispatch generation. Any later general assessor calibration requires separate development data and methodology, never TEST tuning.

Use the existing generator/provider factory, accounting contract and citation parser. Choose and pin one provider/model/prompt/language before execution; do not add provider fallback or automatic retries. Credentials stay server-side in an appropriately scoped secret and never enter the browser, traces, static assets, result archives or repository. Keep network disabled for retrieval/model resources; permit only the authorized provider transport in the answer-enabled scenario lane.

Generation context must contain only the supported retrieved snippets and their permitted IDs. Persist attempted/dispatched/successful/failed/uncertain calls and provider receipt usage, token counts and price-version estimates; absent provider usage remains null. No refund or replay after uncertain dispatch. Citation ID validity is necessary but not sufficient: a reviewer must check claim-to-span entailment, completeness, contradictions and unsupported statements against the frozen reference. Report per-case judgments; three examples do not estimate population efficacy.

## Work package 3 — three scenarios with explicit expected behavior

### A. Simple query with sufficient evidence

Proposed question: “At what time does fictional Lab A close on a normal weekday?” One frozen document explicitly states 18:00, with no conflicting document. Freeze a reference claim and exact supporting span.

- Fixture: place the supporting document in the initial prefix and supply an explicit sufficient verdict. Verify S0 single-pass behavior, context restriction and exactly one generation dispatch when answer mode is enabled.
- Measured authored run: use normal retrieval/CE on the separate resource; do not force ranks. Run S0 with the existing K=10 control, budget20. If the support is not retrieved/verified, record that failure/abstention; do not weaken the gate.
- Acceptance: supported answer with at least one valid, entailing citation, correct 18:00 claim, one retrieval, no unnecessary extra round, complete trace and reconciled cost. A valid ID with an unsupported answer fails the semantic rubric.

### B. Complex query requiring additional evidence

Proposed question: “Compare the return deadline and packaging requirements for unused Lab A equipment ordered online versus collected on site.” Two or more independently sourced conditions must be combined; no initial prefix is assumed sufficient.

- Fixture: predeclare necessary condition documents in later prefix blocks (for example ranks11–20 and31–40) and test disjoint expansion, CE-score retention and no duplicate charge. This deliberately controlled fixture is not evidence that real retrieval placed those documents there.
- Measured authored runs: S3 cap50, AUTO cap50 and AUTO_STABILITY cap50, with five-round/twenty-action service bounds. Same authored query, resource and starting cache regime. Context remains top10. Do not introduce query rewriting or fallback to repair a case.
- Acceptance: expansion only when admissible; all required claims supported before answer generation; correct termination/accounting. If AUTO stops at an apparently stable Top10 before all conditions are supported, the correct output is abstention with a visible early-stop limitation. Preserve any fixed-prefix advantage and any additional-cost finding.
- The S3 answer-enabled run can generate once if sufficient; both AUTO controls initially use evidence-only mode. This separates the evidence/selection demonstration from provider variation and limits spending.

### C. Insufficient evidence requiring abstention

Proposed question: “Is fictional Lab A open on New Year's Day?” The corpus explicitly lacks a holiday schedule; ordinary weekday hours alone are not sufficient evidence.

- Fixture tests: UNKNOWN and INSUFFICIENT verdicts, exhausted budget, missing spans, and contradictory records. Each must block generation. A provider stub should fail the test if called.
- Measured authored run: AUTO cap20 with `generation_mode='answer'` to verify that requesting an answer cannot override the evidence gate. Do not infer holiday hours from regular weekday hours.
- Acceptance: explicit abstention, no fabricated answer/citation, zero provider dispatches/tokens, valid stop reason and complete accounting. Abstention should explain missing evidence rather than claim the absence of a fact has been proved.

## Work package 4 — traces and inference-cost visualization

Extend the existing trace/inspection/response path only where fields are missing. Keep prior schema versions readable and add a versioned scenario extension if needed. Verify requested/effective strategy, corpus/model/config/policy identities, observed overlap, threshold, required/observed stable transitions, ordered Top10, round/depth, proposed action, actual admission, final stop reason and evidence verdict separately.

Show a round timeline and cumulative **logical** pairs, **actual** CE attempts, cache hits and remaining caps as different series. Proposed cache misses must not be relabeled as actual dispatches. Use N=100 only when the pool actually contains 100 candidates; otherwise report the actual denominator/unavailability. Show generation attempts, provider usage and monetary estimates separately from CE work.

Display retrieval, feature/selector, policy, reranker, evidence, generation and service timers with scope labels. Record client submission-to-response timing separately from server/engine time; include initialization/setup and persistence as separate scopes. Do not sum overlapping stages. A tiny live set supports individual observations, not a reliable production P95; show n and do not call a single maximum P95.

UI assertions: display matches the persisted trace and accounting exactly; empty/missing values stay unavailable; feature-unavailable behavior is explicit; loaded traces do not require repeating a model call. Link each answer claim to its permitted source span. Avoid displaying raw protected benchmarks or secrets.

## Work package 5 — Modal backend updates before any deployment

1. Add the isolated scenario resource factory/manifest and readiness state without changing SciFact/FiQA resource bytes. Record its corpus/dense/index/model identities and reserve its one-time setup cost. Keep one active owner and one writer; do not co-load FiQA or interfere with another app.
2. Add a server-owned scenario assessor/generator binding and per-lane capability readiness. Preserve evidence-only defaults on existing corpora. Answer mode must reject unavailable/unapproved providers, not silently substitute a test double.
3. Package all newly used sources, schemas, scenario metadata and provider configuration in `cloud/modal_app.py::source_files`; add only the narrowly scoped credential binding required by the chosen provider. Update source hashes, configuration identity and any CORS/proxy timeout dependencies deliberately. Do not assume the currently deployed app equals local source; live revision parity is unknown until separately verified.
4. Keep authenticated proxy access, read-only scientific resources, separate owned runtime storage, sticky failed admission and no automatic recovery/retry. Add any authored-resource readiness endpoint behind the same authorization/admission controls; it must not accept arbitrary file paths or query-selected model IDs.
5. Extend the existing minimal validation harness with a new AG5.6-specific action/receipt, exact source/resource/provider identities and a consumed-before-dispatch ledger. The old `scifact_lifecycle_auto_once` harness is restricted to two evidence-only20-pair queries and cannot authorize scenario resources or LLM calls.

Offline implementation work and mocks can be prepared after a later AG5.6 implementation request. Deployment, resource/model preparation and paid/provider calls remain separate future execution scopes. Obtain current workspace rates/credits and explicit finite reservations then; historical planning prices or old receipts are not spending authority.

## Work package 6 — bounded minimal live validation proposal

Freeze and review a concrete request list before execution. Proposed maximum: **six engine requests**, one active authored corpus, concurrency1, no automatic retries:

1. Simple S0 K10, cap20, answer enabled.
2. Complex S3 cap50, answer enabled.
3. Same complex AUTO cap50, evidence only.
4. Same complex AUTO_STABILITY cap50, evidence only.
5. Insufficient AUTO cap20, answer requested but expected zero dispatch.
6. One predeclared repeat of request3 in its isolated owned cache namespace, evidence only. It is a cache diagnostic, not a population latency experiment. If readiness evicted its cache, record misses rather than claim a warm hit.

This list has at most **230 logical/attempted CE pairs** before cache savings (10+50+50+50+20+50), plus at most one separately counted readiness probe of up to10 CE pairs. One proposed 120-document authored embedding preparation and at most seven query embeddings (six cases plus one readiness probe) must be budgeted separately. Actual preparation batching, loaded models and factory probes must be inspected during implementation; stop rather than exceed an unapproved bound. Do not initialize any full benchmark corpus for this list.

Propose at most **two LLM dispatches**, one for each sufficient simple/complex case, with per-call input/output token caps fixed at implementation review (initial proposal: input≤4096, output≤256), one pinned provider/model and no retry/fallback. The provider-specific tokenizer/transport must support the caps or the implementation must stop before dispatch. A failure or uncertain call consumes its slot. Semantic support failures do not authorize another attempt. The insufficient case and all evidence-only controls must show zero calls.

Before deployment: complete offline fixture tests, valid/foreign/unsupported-citation injection, provider failure/timeout accounting, trace durability failure, auth rejection, cap/round/action limits, cache-namespace isolation and packaging checks. Do not run a second benchmark suite. A later deployment request should name the exact existing PoolAdapt app/workspace/environment and a finite deployment/build/startup reservation; no other app or volume may be modified. Preserve a rollback artifact/revision and never erase scientific data as recovery.

After the one separately authorized deployment: validate source/config/schema/resource hashes, health and owner readiness, then dispatch each approved case once. Report CPU/GPU device/inference evidence where relevant, cold start separately, engine/service/client timing boundaries, traces, provider receipts, supported citations, actual versus reserved costs and every failure. Halt on an unknown outcome, unexpected source identity, OOM, exhausted credit/budget or trace mismatch; reconcile before any future action. Do not call success from process health alone.

## Expected implementation deliverables and stop point

- Versioned authored resource/task/reference/rubric manifest and a separate scenario assessor identity.
- Reviewed backend, packaging, provider and UI changes, offline test results and exact bounded live-validation request/reservation artifacts.
- Per-scenario expected-versus-observed report, claim/citation support judgments, trace/round and cost visuals, errors and unknowns, and a concise English/Vietnamese scenario report after future execution.
- A clear RQ6 statement separating functional feasibility, individual-case answer support and retrieval-policy effectiveness; no promotion of AUTO based on three examples.

**Current readiness:** AG5.5 closes and provides immutable evidence plus 60 pending Studio candidates. The next authorized activity can be AG5.6 implementation/design work. Evidence-assessor design, an isolated scenario resource, provider readiness, revision packaging and finite live budgets are still prerequisites. **Nothing in AG5.6 has been executed by this plan.**
