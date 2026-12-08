# RQ6 system evaluation design (no execution)

RQ6: Is integrating candidate-level selective reranking into Agentic Hybrid RAG
feasible for controlling computational cost, latency and output quality in
practical usage scenarios? Functional feasibility and general quality gains are
different questions. The three-scenario pilot is not statistical proof.

## Comparisons

- **S0:** Static Hybrid RAG + Fixed Prefix-K. One retrieval and one prefix action;
  provisional K=20. Establishes the executable simple control.
- **S1:** Static Hybrid RAG + Full Reranking, K=100. Quality/cost reference, not
  cost-matched to S0 merely because both use the same corpus.
- **S2:** Static Hybrid RAG + genuine frozen Learned Candidate Selector, fixed
  K=20. S2–S0 isolates candidate selection with the same one-shot opportunity
  and cold CE work. Pending a real compatible model; no mock substitution.
- **S3:** Agentic Hybrid RAG + Prefix-K. S3–S0 studies orchestration, evidence
  gating/retrieval retry and abstention with unchanged selection family.
- **S4:** Agentic Hybrid RAG + genuine frozen Learned Candidate Selector. S4–S3
  studies selective ranking within orchestration; S4–S2 studies orchestration
  with learned selection. Policy trajectories may differ, so realized costs
  need not match. Fixed budget remains available without an adaptive controller.

Freeze dense/BM25/CE identities and preprocessing, corpus/version, sparse/dense
Top-100, RRF k=60, pool N=100, context top-10, generation model/revision/prompt,
decoding/seed where supported, assessor version, worker concurrency/hardware and
evaluation population. Use the integration contract's tiered final ranking rule
consistently. Server caps, adaptive status and fallback settings must be explicit
per configuration. S1 needs a cap admitting 100 pairs; lower-cap infeasibility is
reported rather than disguising a partial rerank as S1.

All arms use the same answer/citation safety checks and evidence-assessor version.
Static S0–S2 perform their one predefined retrieval/rerank pass and then answer
or abstain at that common gate; they do not retry or adapt the action schedule.
S3/S4 add the bounded decision loop. Do not confound orchestration with a different
generator, citation rubric or silently weakened static safety requirement.

## Cost and latency comparability

Distinguish **equal budget ceilings**, **equal realized logical/unique/actual
pairs**, and **equal total system cost**. A common cap does not match realized
cost when an agent skips, retries, abstains or consumes LLM rewrite calls.
S0/S2 single-pass fixed-K cold-compute comparisons can match CE work; keep the
full paired population, report failures and verify counts. Never select a
post-hoc subset by realized cost or favorable outcomes to claim cost matching.

For S3/S4, report paired quality/cost vectors and a Pareto frontier under the
same caps; label unequal-cost comparisons explicitly. A separately preregistered
replay with identical query/pool/action schedule and K can isolate selector cost
and quality, but is a conditional controlled ablation, not the full agentic
evaluation. Adaptive budgets require their own controlled ablation; do not
attribute a joint selector/policy/rewrite change to one component.

Report cold CE inference and warm compatible-cache conditions separately using
request-owned cache views, not deleting/flushing scientific caches. Fix shared
cache starting state across methods or disable its reads for the cold condition.
Distinguish model warm-up from cache warmth; record queueing, preload, hardware,
timeouts and concurrency. Primary end-to-end latency includes queueing through
validated response/abstention and trace completion; separately report setup,
retrieval, selector, policy/orchestration, CE, assessment, LLM and persistence.
Synchronize GPU timing using existing CE support. A cached speedup is not a
reduction in logical reranking pairs.

## Metrics and populations

- Retrieval: nDCG@10 with existing linear gain, Recall@10 and MRR@10 using
  `src/evaluation/retrieval_metrics.py` in a later authorized offline evaluator.
  Qrels may enter evaluation only, never runtime features/evidence/policy.
- Answers: blinded reference-based correctness where authorized references
  exist; human-reviewed factual claim support/faithfulness, citation coverage,
  citation-ID validity and cited-span support. Freeze rubric, rater count and
  adjudication before final evaluation; do not let the generator grade itself.
  Syntactically valid citations alone do not establish faithfulness.
- Efficiency: logical CE pairs L, unique pair keys U, new dispatched inference
  attempts A, successful/uncertain pairs, hit/miss rates; selection and
  orchestration overhead; P50/P95 end-to-end and stage timings; peak measured
  RAM/GPU memory if available.
- Generation: provider-reported input/output tokens, rewrite/evaluator tokens if
  used, total calls; monetary cost only with recorded price date/currency and
  billed units. Missing usage/prices are unavailable/null, not zero or assumed
  savings. Distinguish reserved tokens from measured/billed tokens.
- Behavior: action distribution, retry/no-progress/fallback/abstention rates,
  answer coverage, error/timeout rates and budget violation rate over **all**
  attempted requests. Report failures/abstentions explicitly; retrieval with no
  results scores zero. Unanswered correctness is zero for overall success,
  faithfulness of nonexistent answers is N/A; also report answered-only quality
  with its denominator to expose coverage tradeoffs.

Separate frozen Development requests (future rule decisions), locked final
evaluation requests (future authorization) and invented illustrative demo
requests. No demo is a benchmark result. No FiQA threshold calibration or reuse
of SciFact TEST for Development. A larger later evaluation should preregister
primary endpoints, meaningful margins, multiplicity and feasibility/power design;
reuse the existing paired query bootstrap helper with 10,000 draws only after
method/pairing/seed decisions are fixed. No CI/MDE is estimated from AG1.

## Future three-scenario pilot

1. **Simple sufficient evidence:** invented direct fact request over permitted
   fixture documents with explicit support. Expect one retrieval, prefix baseline
   or an explicitly enabled skip, supported citations and terminal answer.
2. **Complex selection:** invented multi-constraint request with distractors.
   Expect correct pool/feature alignment and exact K selection. Use real learned
   S2/S4 only if a verified artifact is supplied; otherwise mark those cells
   unavailable and test the interface separately with clearly labeled fixtures.
3. **Insufficient/constrained:** unsupported request or low admitted allowance.
   Expect one materially distinct retry if enabled and affordable, otherwise
   structured abstention; no identical-retrieval loop or unsupported answer.

Each scenario includes failure injections: cache mismatch, duplicate/foreign IDs,
provider timeout, malformed citations and trace write failure. These are future
functional tests, not experiments performed during AG1.

## Acceptance before AG5 feasibility claims

For every pilot request: selected IDs are unique/in-pool and exactly admitted K;
no forbidden feature leakage; ranking uses a documented score domain; no shared
artifact writes; no unavailable strategy presented as learned; citations only
reference supplied evidence. All three pair counters reconcile, zero limit
violations occur, terminal state is reached within configured limits with
cancellation/uncertain work accounted, and no late action runs after termination.

Every request has contiguous trace sequence, requested/effective strategy,
model/config/schema identities, reasons, selection IDs, budgets before/after,
measured stage timings or explicit unavailable values, evidence and terminal
reason. Fallback/abstention is deterministic under injected failures; trace-store
failure produces an explicit non-durable error instead of a success claim.
An enforced hard deadline needs worker/provider cancellation evidence, not just
an HTTP timeout. Answer-quality margins and statistical success criteria remain
unapproved. Passing the pilot supports feasibility only.
