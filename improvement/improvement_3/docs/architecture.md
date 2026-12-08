# Proposed architecture

All components below are a design. Verified source reuse and limitations are in
[repository integration analysis](repository_integration_analysis.md).

```mermaid
flowchart TD
  UI[Streamlit UI: Chat / Inspector] --> API[FastAPI REST boundary]
  API --> O[Agentic Orchestrator: Python state machine]
  O --> P[Decision Policy]
  O --> B[Budget Manager: atomic reservations / deadline]
  O --> H[Hybrid Retrieval: BM25 + dense + RRF]
  H --> F[Candidate Pool + query/pool/candidate features]
  F --> O
  P --> BC[Pluggable Budget Controller: fixed first]
  P --> S[Pluggable Candidate Selector: prefix first]
  O --> CE[Cross-Encoder Reranker worker]
  CE --> E[Evidence Assessment]
  F --> E
  E --> O
  O --> G[Provider-independent Answer Generator]
  G --> V[Citation validation]
  V --> API
  O --> A[Fallback / Abstention]
  A --> API
  O --> T[Logging + Explainability / TraceStore]
  B --> T
  T --> D[Interactive Monitoring Dashboard: Plotly]
  D --> UI
  R[Read-only corpus / pinned models / dense map] --> H
  R --> CE
```

The orchestrator invokes adapters; it does not score or choose documents itself.
Decision Policy chooses an allowed action, BudgetController proposes K, and
CandidateSelector supplies IDs. BudgetManager may reject the proposal before any
work is dispatched. A frozen learned selector can be combined with fixed K even
if no adaptive controller is available. No multi-agent framework is needed for
this finite, auditable control loop.

```mermaid
sequenceDiagram
  actor U as User
  participant API
  participant O as State machine
  participant B as Budget manager
  participant R as Hybrid retriever/features
  participant P as Policy/controller/selector
  participant CE as CE adapter/worker
  participant E as Evidence evaluator
  participant G as Generator
  participant T as Trace store
  U->>API: POST /query (strategy, safe limit overrides)
  API->>O: validated request + monotonic deadline
  O->>R: INITIAL_RETRIEVAL
  R-->>O: versioned pool + feature bundle
  O->>E: assess observable evidence (no labels)
  E-->>O: status + reasons, not correctness probability
  O->>P: decide within capabilities and remaining budget
  alt bounded reranking is admissible
    P-->>O: action + K + selected IDs
    O->>B: reserve logical K and cache-miss attempts
    B-->>O: grant or reject
    O->>CE: score selected pairs under deadline
    CE-->>O: scores, hit/miss/attempt ledger, errors
    O->>E: assess current-query ranked evidence
    E-->>O: evidence status
  end
  opt one distinct authorized retrieval opportunity remains
    O->>R: RETRIEVE_AGAIN with changed query plan
    R-->>O: replacement pool, new query identity
    O->>E: reassess; repeat bounded decision, not an unbounded loop
  end
  alt sufficient supported evidence and time/tokens remain
    O->>G: GENERATE_ANSWER with cited evidence and original intent
    G-->>O: answer + citations + measured usage
  else insufficient evidence / exhausted resources / failure
    O->>O: ABSTAIN or explicit allowed fallback
  end
  O->>T: terminal trace with actual outcome
  O-->>API: answer or structured abstention/error + trace ID
  API-->>U: bounded response
```

Reuse existing `src/retrieval/`, `src/pooladapt/`, `src/reranking/` and
`src/evaluation/` responsibilities. Future orchestration/adapters remain under
`src/agent/`; future UI assets can live under `improvement/improvement_3/`.
No source tree is reorganized in AG1.

FastAPI/Pydantic, Streamlit/Plotly and SQLite/JSONL are provisional. Prefer one
state-machine process with a resource-limited model worker; durable request-owned
trace writes are separate from immutable shared scientific caches. Cancellation,
provider SDKs, dependency compatibility and concurrency must be verified in AG2/3.
Use structured retrieval data and document IDs as evidence boundaries; retrieved
content is untrusted data and cannot override system policy or invoke tools.
