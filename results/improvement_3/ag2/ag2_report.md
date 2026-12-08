# AG2: Agentic Decision Engine

**Status: COMPLETE for AG2.** No AG3–AG5, benchmark evaluation or quality/cost
improvement is claimed. Branch: `mth/imp3_agentic_system`; unchanged base HEAD:
`328355c1e34f318d0ff0d0c2f0553d6ab6b19913`.

## Implementation

The implementation is scoped to `improvement/improvement_3/`: `agent/` holds
state/actions, the atomic request ledger, deterministic policy, evidence evaluator,
fallback and orchestrator; `adapters/` holds preloaded hybrid retrieval, fixed/frozen
budget-controller seams, prefix/frozen-selector seams, CE and generation interface;
`monitoring/trace.py` holds privacy-filtered structured tracing and owned stores.
Twenty-one Python files were added, including package markers and four test/smoke
files. README was updated; AG1 contracts, YAML, schema and results are preserved.
The manifest contains the exact source/output inventory and hashes.

Reuse includes existing BM25/Dense retrieval, RRF k=60, candidate-eight and A1
12-feature adapters, `select_rrf_prefix`, and `CrossEncoderReranker`. Models and
retrievers must be preloaded explicitly; CE admission rejects an unloaded model
instead of triggering a download. The engine never constructs a benchmark index
or encodes a benchmark corpus. Compatible cached CE scores can be supplied through
a read-only mapping; misses go to adapter-owned memory only.

**Working:** S0 static Fixed Prefix-K; S3 bounded prefix orchestration with optional
explicit owner-supplied reformulation maps; S1 full rerank only for a complete
100-document pool with sufficient budget. **Unavailable by default:** S2/S4,
genuine learned selection, adaptive model integration and external generation.
Future learned-selector and budget adapters are independent and require real
verified frozen artifacts, not OOF tables or test fixtures.

## Validation

The authoritative suite is **52 passed, 0 failed, 0 errors**:

```text
python -B -m pytest improvement/improvement_3/tests -q -p no:cacheprovider
```

`unit_tests_verified.xml` records the final run. Earlier 45/48/51-test development
runs are retained separately and are not added to the final count. Tests cover
all requested functional areas: real prefix selection, tiered ranking/ties,
zero/cumulative budgets, atomic admission, duplicate/cache hits, query/document
identity changes, iteration/action/deadline limits, empty/short pools, malformed
features/selections, pool mutation, missing artifacts, retrieval/CE/trace failures,
insufficient evidence, finite retries, static/agentic paths, privacy, JSONL
round-trip, test-double labeling and no implicit model loading.

Logical pairs, unique full pair keys, cache hits, dispatched attempts, successful
inference and uncertain failures are separate counters. Admission precedes CE;
failed/partial calls consume conservative spend and publish no scores. Rewritten
queries reset the active score view. Selected compatible CE scores form one tier;
unscored documents remain in original RRF order, with no score-domain mixing.

**Real local inference smoke: PASS.** `model_smoke_final.json` records offline CPU
inference with existing pinned dense revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41` and CE revision
`233902d25c440f23af6f7d6e94d2946bac0bee0a`. It uses 100 handcrafted fictional
documents, 100 new in-RAM synthetic document vectors, one invented query and
10 real CE pairs; response is evidence-only, with no generated answer. No dataset
files or existing embedding caches are opened. The first smoke was retained;
the final repeat verifies the corrected event-timing instrumentation. Neither
run computes benchmark quality or constitutes a performance experiment.

## Traces and examples

- `synthetic_execution_trace.json` / `synthetic_example_summary.json`: explicitly
  **mock** two-round S3 demonstration: INITIAL_RETRIEVAL -> PREFIX_RERANK ->
  RETRIEVE_AGAIN -> PREFIX_RERANK -> GENERATE_ANSWER request, ending evidence-only.
  L=20, U=20, attempts=20, successes=20, cache hits=0, uncertain=0; 2 retrievals,
  5 policy actions and 0 LLM calls. Fixture scores are not learned predictions.
- `model_smoke_final_trace.json`: **measured real-model execution on synthetic
  content**, not benchmark results. Corrected completed-stage timings are measured;
  uncollected transition timings are unavailable/null, not default zero.

Traces validate against the unchanged AG1 schema vocabulary and additional
sequence/ledger/privacy invariants. Full `jsonschema` validation is unavailable
in the existing environment; nothing was installed. Raw queries, passages,
prompts, exception strings and credentials are excluded from default traces.

## Explicit deviations and remaining AG3 work

1. **Cooperative deadlines only:** monotonic pre/post-stage checks and discarded
   late results; synchronous calls cannot be cancelled. No hard wall-clock bound
   is claimed. Hard mode is rejected; reading AG1's hard-worker design requires
   explicit cooperative opt-in. Process/provider cancellation remains AG3 work.
2. **Evidence-only completion:** the AG2 request permits useful evidence without a
   generator. Internal trace outcome COMPLETED/EVIDENCE_SUFFICIENT means engine
   completion, never ANSWER_COMPLETE or a fabricated answer. `answer=None` and
   `generation_status=unavailable_ag2` are explicit.
3. **Synchronous accounting:** admission charges immediately; reserved fields are
   zero after atomic admission. Cache hits are separate in ledger/result usage;
   the unchanged AG1 trace has no explicit hit field. Hits are derivable as
   logical minus attempts for this no-hidden-retry implementation.
4. **Latency scope:** request timing ends at trace assembly, excluding final
   persistence. Full API/service end-to-end latency is not implemented. Global
   service queues/concurrency admission and worker isolation remain pending;
   CE calls are single-flight within each adapter.
5. **Persistence/security:** memory storage is not durable. JSONL writes are new,
   exclusive and request-owned. Access-ID matching is not service authentication;
   HMAC keys are ephemeral per engine. Authentication, durable secret/key
   management, retention/quota controls and deployment resource resolution await AG3.
6. **Evidence rules:** default usable evidence is UNKNOWN without an approved
   threshold. Explicit lexical coverage is provisional and is not semantic
   correctness, calibrated confidence, conflict detection or tuned performance.
   No AG1 threshold/configuration was changed.

The AG2 foundation is ready for separately authorized AG3 planning/implementation,
not production deployment. Missing FastAPI/Pydantic and full-schema tooling,
generation/citation validation, cancellation, service admission and genuine frozen
model integration remain unresolved. No REST endpoint, UI or dashboard was built.

Final Git status: original tracked files unchanged; AG1 plus AG2 files remain
untracked under Improvement 3, and results remain ignored by existing rules.
No benchmark queries/qrels, SciFact TEST, CS4/CS5/Experiment C, training/tuning,
dependency installation, historical/shared-cache modification, commit/push/merge
or other improvement/worktree modification occurred. Only the small handcrafted
smoke corpus was indexed/encoded in RAM; no full FiQA BM25 index or existing
corpus embeddings were regenerated.
