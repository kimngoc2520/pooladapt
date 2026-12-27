# Proposed bounded state machine and budget policy

## State

`AgentState` contains immutable original intent and request ID; active query and
its digest; retrieval plan and seen plan/query digests; corpus/model versions;
current ordered pool and schema-versioned query/pool/candidate features; current
ranking and active-query CE score map; request-wide pair-key set and pair-attempt
ledger; remaining logical/actual CE allowances; retrieval/action/LLM-call counters;
evidence status/reasons; action history; stage/queue/total monotonic timings;
token/resource measurements with provenance; deadline; typed errors/fallbacks;
terminal outcome and reason. Query/text remain in request RAM, not default logs.
BudgetManager is the sole writer of budget reservations/counters.

States: `NEW`, `RETRIEVING`, `ASSESSING`, `DECIDING`, `RERANKING`, `GENERATING`,
`COMPLETED`, `ABSTAINED`, `FAILED`, `TIMED_OUT`. Evidence assessment is an internal
transition, not an additional agent action. Terminal states are absorbing.

## Action preconditions and transitions

- **INITIAL_RETRIEVAL:** NEW only, resources admitted, iteration count zero.
  NEW -> RETRIEVING -> ASSESSING -> DECIDING. Empty pool assesses insufficient;
  integrity/model errors fail closed. A short pool bypasses full-N feature models.
- **SKIP_RERANK:** DECIDING, allowed by strategy and enough observable evidence
  to propose a no-CE ranking; set RRF order, append reason, reassess -> DECIDING.
  It spends zero CE pairs and cannot be repeated on the unchanged pool. Initial
  config disables discretionary skipping until Development rules are approved.
- **PREFIX_RERANK:** DECIDING, supported K and selector, at least K pool items,
  and atomic reservation granted. -> RERANKING -> ASSESSING -> DECIDING.
- **SELECTIVE_RERANK:** same guards plus admitted genuine learned selector and
  exact feature alignment. Fixed K is valid independently of adaptive budgeting.
  Missing artifact returns `SELECTOR_UNAVAILABLE`; do not pretend prefix is learned.
- **FULL_RERANK:** same guards, full current N=100 unique pool, K=N and remaining
  allowance for all logical pairs (including hits). A partial leftover budget
  cannot authorize FULL_RERANK. Complete -> ASSESSING -> DECIDING.
- **RETRIEVE_AGAIN:** DECIDING after insufficient/conflicting/unknown evidence,
  enabled distinct plan, remaining iteration/time/token allowance. -> RETRIEVING
  -> ASSESSING -> DECIDING. Replace the current pool; retain prior history only.
  A new plan must materially change the query (bounded clarification/rewrite or
  one decomposition subquery preserving original intent), not a new random ID.
  If the query/plan is repeated or returns the same ordered pool with no new
  opportunity, emit `NO_RETRIEVAL_PROGRESS` and abstain. Deterministic same-input
  retrieval is not a retry strategy. No rewrite model is enabled initially.
- **GENERATE_ANSWER:** DECIDING, evidence SUFFICIENT, nonempty validated context,
  generation capability and deadline/token reservations. -> GENERATING ->
  COMPLETED only after citation/output validation. Provider/error/unsupported
  citations -> ABSTAINED or FAILED, never an unsupported factual completion.
- **ABSTAIN:** NEW/DECIDING or failure-resolution path, with explicit reason;
  -> ABSTAINED. An abstention is a valid product response, not a correct answer
  for quality calculations. Timeout from any running state -> TIMED_OUT;
  integrity/trace failures -> FAILED. Abort and record cancelled/uncertain work.

Policy precedence: cancellation/deadline -> limit guard -> fatal integrity/trace
error -> sufficient evidence/generation -> an allowed untried rerank -> a single
distinct retrieval opportunity -> abstain. Selector/model failures may use prefix
only if an explicit request-approved fallback capability is configured; record
requested and effective strategies separately. S2/S4 scientific comparisons do
not permit silently substituted observations. Initially fallback is abstention.

An untried rerank is keyed by active query, pool, action, K and selected-ID digest.
Do not repeat an identical successful action or an all-hit selection just to
reassess unchanged evidence. Any explicit recovery attempt is recorded separately
and must pass new reservations and the action/deadline limits.

## Hard resource semantics

Proposed engineering examples: logical CE pair cap 100, dispatched CE attempt cap
100, retrieval calls including the first at most 2, total policy actions 12,
request deadline 30,000 ms including queue time, LLM calls at most 2 and aggregate
token reservation 4,096. Fixed K=20, context top-10. These are **not tuned or
approved scientific operating points**. Deployment may lower limits; clients
cannot raise server caps. No adaptive acceptance or quality threshold follows.

- **Logical pairs L:** sum of requested valid K over admitted reranking actions,
  including cache hits and repeated selections; not unique document count.
- **Unique pairs U:** request-wide cardinality of full compatible query/document
  pair keys. A changed query creates different pairs for the same document.
- **New inference attempts A:** number of uncached pairs dispatched to the CE,
  including redispatches after failures. A miss reported before a failed call is
  not a proven successful score. Also track successful pairs and uncertain
  dispatched pairs; actual finished work may be unknown after timeout.

Before dispatch, atomically reserve logical K and a conservative miss/attempt
bound under both per-request caps and global worker admission. A read-only cache
hit reduces new attempts, not logical spend. Cache races use worker-owned
single-flight synchronization; reserve a miss until a validated hit is certain.
After dispatch, never refund uncertain work; distinguish reservation from known
physical completion. Internal unmetered inference/provider retries are disabled.
A retry must pass a fresh reservation. Unique and attempt counters must never
be substituted for logical selection cost or latency. Ledger reconciliation is
an AG2 semantic invariant beyond JSON Schema's expressiveness.

Pair identity includes corpus/content identity, model weights/tokenizer and CE
preprocessing/max length, actual query text digest and document ID/actual CE text
digest. Existing ScoreCache also uses query ID; an adapter may derive a canonical
query ID from exact query content under a versioned identity scheme. Whitespace
normalization is not silently introduced. Rewriting changes both query-content
identity and the active score view; matching document IDs alone is never a hit.

Stage admission requires remaining time; all calls receive the absolute monotonic
deadline. Existing synchronous BM25/CE/LLM calls cannot be preempted safely just
by checking time afterward. AG2 must use deadline-capable provider calls and a
killable/isolated model worker or verified cancellation. If that cannot be
provided, fail capability admission; do not claim hard wall-clock enforcement.
Timeout response never schedules further work, late results are discarded, and
queued/uncertain compute stays accounted. Global queue/concurrency ceilings are
independent of a request's budget and require multi-request tests.

## Evidence and reason codes

Evidence can use available passages, missing text, original-intent coverage and
conflict indicators without benchmark truth. Sparse/dense agreement, RRF score
or CE score is not `P(correct)`. SUFFICIENT is a provisional assessor judgment,
not ground-truth correctness; offline faithfulness/correctness remain separate.
No qrels, oracle labels, benchmark answers or online calibration are allowed.

Canonical reasons (also in trace schema): `INITIAL_QUERY`, `FIXED_BUDGET`,
`PREFIX_SELECTED`, `LEARNED_SELECTED`, `FULL_SELECTED`, `SKIP_SUPPORTED`,
`EVIDENCE_SUFFICIENT`, `EVIDENCE_INSUFFICIENT`, `EVIDENCE_CONFLICTING`,
`EVIDENCE_UNKNOWN`, `RETRIEVAL_REWRITE`, `NO_RETRIEVAL_PROGRESS`, `SHORT_POOL`,
`NO_ADMISSIBLE_K`, `LOGICAL_BUDGET_EXHAUSTED`, `CE_BUDGET_EXHAUSTED`,
`ITERATION_LIMIT`, `ACTION_LIMIT`, `DEADLINE_EXCEEDED`, `TOKEN_LIMIT`,
`SELECTOR_UNAVAILABLE`, `CONTROLLER_UNAVAILABLE`, `INVALID_SELECTION`,
`CACHE_INTEGRITY_ERROR`, `RERANK_FAILED`, `PROVIDER_FAILED`,
`UNSUPPORTED_CITATION`, `TRACE_WRITE_FAILED`, `RESOURCE_UNAVAILABLE`,
`CANCELLED`, `ANSWER_COMPLETE`, `ABSTAIN_NO_SUPPORT`.
Thresholds/rule weights remain null/unapproved in configuration.
