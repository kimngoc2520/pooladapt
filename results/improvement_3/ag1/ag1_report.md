# AG1 architecture and integration report

**Status: COMPLETE for AG1 design only. No agentic system or pilot was run.**

The inspected checkout is `D:/NAM 4/pooladapt`, branch
`mth/imp3_agentic_system`, HEAD
`328355c1e34f318d0ff0d0c2f0553d6ab6b19913`, initially clean. The requested
`pooladapt-3` directory was absent; the user explicitly approved this checkout.
No worktree creation or teammate private-worktree access occurred.

## Delivered design

Verified reusable source includes BM25/dense/RRF, CE reranking, Task A dense-cache
verification/hydration, candidate/A1 feature adapters, prefix and candidate-scorer
seams, frozen-artifact admission and existing quality/latency/cost metrics. The
fixed router/workflow is not already a bounded decision engine. Legacy 13-feature
budget models must not be confused with the approved 12-feature A1 projection.

The proposed lightweight Python state machine separates orchestration, decision
policy, budget management, budget controller and candidate selector. Eight typed
contracts define inputs/outputs, invariants and failures. Fixed Budget + Prefix-K
is initial; Fixed Budget + Learned Selector is independently supported by design,
pending a real model. Adaptive allocation remains optional and disabled.

The policy defines eight actions, absorbing terminal states, distinct retrieval
opportunities, non-oracle evidence gates, abstention and explicit reasons. It
separates logical, unique and actual dispatched CE pairs, includes cache/rewrite
identity and conservative uncertain-work accounting, and proposes pair, action,
iteration, token, concurrency and duration caps. These are unapproved engineering
examples, not tuned scientific thresholds. CE scores form a separate ranking tier
from the appended RRF tail; incomparable score magnitudes are never mixed.

RQ6 specifies S0–S4, retrieval/answer/cost/latency/behavior metrics, cold/warm
conditions, matched versus unequal realized costs, Development/final/demo
separation and a future three-scenario feasibility pilot. Acceptance requires
valid selections, bounded execution, reconciled budgets, complete privacy-aware
traces and explicit fallback behavior; pilot success is not statistical proof.

REST endpoints, four UI pages and the trace schema are proposed. Missing metrics
remain unavailable, not zero. Shared corpus/models/maps and historical CE caches
are read-only; new traces/scores belong to isolated deployment storage.

## Validation and limits

The accompanying manifest records the actual design consistency checks, source
hashes, dependency metadata and output hashes. Checks cover JSON/YAML parsing,
local schema references, declared object fields/enums, action/reason consistency,
config limits, document links and required output inventory. They do not execute
policy, inference, retrieval, API/UI, pilot scenarios, CS4 or CS5.

FastAPI, Pydantic, Streamlit, Plotly and jsonschema distribution metadata are
missing in the inspected existing environment. No full JSON Schema meta-schema
validation or Mermaid rendering is claimed. Future runtime compatibility remains
unverified. No dependencies were installed or environment created.

The legacy synchronous model calls do not establish hard deadline enforcement;
AG2 needs a verified deadline-capable worker/provider mechanism. Existing
ScoreCache construction writes SQLite and cannot open immutable shared caches as
is. Cross-domain helpers' ROOT/private-attribute assumptions need thin adapters.
The expected 2A closure document is absent in this snapshot; closure is accepted
as task-provided context, not independently reaudited. No conclusion of universal
adaptive-method ineffectiveness is drawn.

## Outputs and next step

Ten design files are under `improvement/improvement_3/`: README; seven documents
(implementation plan, repository analysis, architecture, integration contracts,
policy, evaluation, API/UI); proposed config; trace schema. This report and
`manifest.json` are the two repository-root result files. Results are ignored by
existing Git rules and remain local; no ignore rule was changed.

Next, separately authorize AG2: resource/contract adapters, fixed-prefix state
machine, atomic ledger, cancellation and synthetic failure-path tests. Resolve
evidence/rewrite/provider thresholds and compatibility later; do not wait for or
fabricate 2B models. AG3–AG5 and experimental evaluation remain separate gates.

Only new AG1 design/report files were created. No tracked source, historical
artifact or other improvement was modified. No benchmark query/qrel or SciFact
TEST access, cache copy/modification, full BM25 build, embedding generation,
model loading/training/tuning, installation, commit, push or merge occurred.
