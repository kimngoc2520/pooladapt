# Improvement 3: AG1 architecture and integration contract

**AG1 design preserved; AG2 decision engine implemented. AG3–AG5 are not implemented.**
Research: candidate-level selective reranking for large candidate pools in
Agentic Hybrid RAG. The question is whether bounded orchestration can control
cost, latency and output quality in practical usage, not whether an agent or
adaptive allocation has already demonstrated superiority.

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
