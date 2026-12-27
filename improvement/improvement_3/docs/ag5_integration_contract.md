## AG5.4 amendment ? 2026-12-14

AG5.4 implementation and fixture validation are authorized. The final methodology
is proposed in [AG5.4 protocol freeze](ag5_4_protocol_freeze.md), with a hash-bound
configuration and [execution instructions](ag5_4_execution.md). Owner approval is
still required before frozen TEST release or AG5.5. AG5.2 is NOT_AUTHORIZED;
S2/S4 remain unavailable following the closed inconclusive Improvement 2C work.
AG5.1B and AG5.3B remain COMPLETE. Historical plans below are preserved.
Cloud lifecycle source is implemented; deployment/live validation remains a
separate cost-authorized step. External generation stays disabled.

---

Current AG5.3B result: Modal deployment and sequential SciFact/FiQA operational validation COMPLETE; S0/S1/S3 and authenticated Studio verified. Scale-to-zero releases the explicit owner; new owners remain registered until initialized/probed. Local runtime readiness is not verified. See the consolidated Modal report for evidence, costs and limits.

## Current scope amendment ? AG5-MODAL-2026-12-14

This amendment supersedes earlier pending-Improvement-2C language while preserving the original plan below as historical documentation. AG5.1A and AG5.1B are COMPLETE. Improvement 2C concluded at `aa9f5de4ae0493c81edc9b9c59d5769e9d85ccdd` with `CLOSED_WITH_INCONCLUSIVE_FINDINGS`; learned selector `NOT_ACCEPTED`, deployment selector `UNAVAILABLE`, AG5.2 `NOT_AUTHORIZED` and not executed under the current research scope. No future 2C result is a dependency. No post hoc M1 promotion, rejected model integration or retraining is authorized. S0 Static Fixed Prefix, S1 Static Full Reranking and S3 Agentic Incremental Prefix are the supported strategies. S2/S4 remain explicitly unavailable because no accepted learned selector exists.

Reference: [final documentary handoff](https://github.com/kimngoc2520/pooladapt/blob/aa9f5de4ae0493c81edc9b9c59d5769e9d85ccdd/improvement/improvement_2C/docs/final/seminar_report_handoff.md), read through GitHub without accessing the independent worktree. This is a final scope decision, not evidence of operational runtime success.

AG5.3B now includes early Modal cloud deployment because local RAM is insufficient. Cloud and local readiness must be reported separately. Corpus generation/import must not be repeated. Cloud initialization, CUDA float32 inference and S0/S1/S3 smoke validation require recorded live evidence; configuration and fixture tests alone do not establish operational readiness. External LLM generation remains disabled. AG5.4/AG5.5 are outside this scope. See `../cloud/` and the current `results/improvement_3/ag5/ag5_3b_modal_deployment_report.md`.

---

# AG5 integration and teammate handoff contract

## Current-status amendment ? AG5-AMENDMENT-2026-12-14

- **AG5.1B: COMPLETE**, as recorded by the authorized fictional Groq recovery.
- **AG5.2: DEFERRED_PENDING_IMPROVEMENT_2C**. S2/S4 remain unavailable until an
  accepted genuine learned-selector artifact passes the existing admission gates.
- **AG5.3A** implements corpus-only inventory, lazy factories and registration;
  **AG5.3B** real resource admission/probes remain separately authorized work.

See [AG5.3A implementation and amendment](ag5_3a_resource_registration.md).
The original objectives and historical planning decisions below are preserved;
planning-era pending statuses and Improvement 2B handoff references do not override
this amendment. No independent Improvement 2C worktree is accessed or modified.


AG5.0 planning only, 2026-12-11 (Asia/Saigon). Baseline:
`3e9245c506f15c31c2950b923087c22a10c0d1c8`. No artifact is admitted, strategy
activated or provider called by this document. Reuse the
[AG1 integration contract](integration_contract.md); this document specifies the
remaining deployment handoff and implementation gaps, not a new research method.

## Current readiness and boundaries

The frozen engine has `LearnedCandidateSelector` and `FrozenBudgetController`
adapters. Those interfaces do not establish that compatible trained artifacts
exist. The AG3 service explicitly rejects S2/S4, `CorpusResources` has no selector
field, and service construction does not inject a learned selector. AG5.2 must
wire verified resources, capability discovery, strategy admission and engine
construction together. Removing the rejection alone is insufficient.

`ResourceRegistry` supports owner-injected corpora; the fictional `local` demo is
not SciFact/FiQA registration. Existing FiQA preparation/handover evidence describes
resource preparation, not permission to load evaluation queries, rebuild indexes,
run CS5 or calibrate on FiQA. Resource availability and machine capacity must be
confirmed during separately authorized AG5.3, without repeating completed audits.

The approved research catalog in `api/experiments.py` is empty. Live operational
metadata, synthetic demonstrations and completed functional tests do not supply
research aggregates. Genuine selector integration, research resource registration,
provider integration and evaluation configuration are distinct capabilities.

## Required Improvement 2B handoff package

The teammate supplies a versioned, immutable package and a file inventory with
relative paths, byte sizes and SHA-256 checksums. Suggested filenames below are
handoff conventions, not files asserted to exist.

- `selector.pkl` and adjacent `selector.json`: genuine trained deployment pipeline
  and metadata, model class/library versions, model ID, training source commit,
  artifact version, output meaning/direction and supported pool sizes. Identify
  serialization format and its trust boundary; hashes alone do not make pickle
  safe. Only explicitly trusted local artifacts may be deserialized.
- `feature_schema.json`: exact ordered feature names, schema/version, equations,
  units, rank bases, score domains, producer commit and missing-source semantics.
  The current candidate-eight-v1 order is `bm25_rank`, `bm25_score`, `dense_rank`,
  `dense_score`, `rrf_rank`, `rrf_score`, `local_rrf_margin`, `rank_displacement`.
  Confirm these against training rather than assuming name equality implies
  equivalent definitions. Last-row margin and absent-source displacement require
  explicit treatment.
- Frozen preprocessing inside the pipeline, plus a readable specification:
  missingness representation, imputation/scaling/transforms, fitted parameters,
  numeric types and operation order. No online fitting or FiQA recalibration.
  Current `FrozenArtifact.score` projects the declared order, converts `None` to
  NaN and calls `pipeline.predict`; the pipeline must support that contract.
- `training_manifest.json`: SciFact source/version, approved training/development
  partitions and ID-set digests, labels/targets, leakage controls, CV/OOF versus
  final-refit distinction, seeds, hyperparameter-selection procedure, software
  environment, training configuration and `fiqa_used: false`. No benchmark query
  text or qrels need to be copied into the handoff. State whether any frozen TEST
  outcome influenced selection; an unapproved influence blocks admission.
- Validation and frozen evaluation evidence: evaluated artifact hash, dataset and
  split identity, cohort/sample count, metric definitions, paired result provenance,
  uncertainty where available, known failures and approval status. Predictions,
  OOF tables or a report are not a deployable model. Evaluation labels/results
  remain offline and never enter runtime features or decision rules.
- A small non-benchmark compatibility fixture with ordered input rows, expected
  finite predictions and selected IDs at supported K, numerical tolerance and
  deterministic tie cases. Include undefined-feature and short-pool behavior.
  These fixtures test implementation parity, not generalization.
- Relevant CS4 and CS5 outputs when completed: each run's protocol/config/source
  hash, scorer hash, dataset/split/cohort, baselines, K/cost definitions, model/cache
  identities, results and limitations. Do not infer the scope of a CS label from
  its name: attach the approved protocol identifier. Mark pending outputs pending;
  do not execute them to satisfy this handoff. Missing CS4/CS5 evidence can block
  corresponding scientific claims without automatically blocking fixture-level
  adapter integration if model/provenance admission is otherwise complete.

For compatibility with the existing loader, `selector.json` must include
`kind: candidate_scorer`, `source_dataset: scifact`, exact `feature_names`,
`frozen: true`, `deployment_artifact: true`, `preprocessing_frozen: true`,
`weights_sha256`, `training_manifest` and `training_manifest_sha256`. The referenced
training manifest must satisfy the existing SciFact-only/no-FiQA checks. If the
teammate's genuine model uses a different format/interface, treat adaptation as
an explicit implementation decision with parity tests; do not relabel incompatible
metadata, retrain a substitute or silently redefine its features.

## Candidate-scoring and strategy semantics

Preserve the existing interface:

```python
score(query_id: str, features: list[dict[str, Any]]) -> CandidateScores
# CandidateScores(query_id, document_ids, scores)
select(context, pool, features, k: int) -> list[str]
```

IDs are alignment keys, not predictors. Require one finite scalar per input row,
the same query identifier and document order, exact original-pool membership,
unique output IDs and exactly admitted K. Reject missing/nonfinite/foreign/duplicate
outputs before CE dispatch. Sort by descending learned score, original RRF rank,
then document ID, as already specified. No qrels, oracle budgets, answers, ID-derived
signals or post-CE outcomes may enter inference features.

S2 is one retrieval and one learned selection at the same frozen K as S0. S4 uses
the same frozen scorer/preprocessing within the existing bounded agent loop.
Incremental rounds currently pass only eligible, unscored candidates and aligned
feature rows; features retain original-pool values. Verify parity for this usage.
If a learned model requires all 100 rows jointly, do not recompute distributions
on a shrinking subset: define and test full-pool scoring followed by an eligible-ID
mask, or block S4 until its scientific semantics are approved. Partial-pool support
must be explicit; never pad or duplicate candidates.

Keep the fixed budget controller for the primary selector comparison. A learned
budget controller is a separate artifact/ablation, not a prerequisite for S2/S4.
Do not confuse its 12-feature A1 schema with candidate-eight-v1 or the legacy
13-feature Phase 2 schema. CE scores and the unscored RRF tail retain the existing
tiered ranking rule; no mixed-domain arithmetic or implicit prefix substitution.

Admission sequence for AG5.2: verify trusted package/checksums/provenance; validate
feature and prediction parity on fixtures; load once in an owner resource factory;
inject the selector and its identity; expose accurate corpus strategy capabilities;
enable only verified S2/S4; run focused negative/parity and existing affected
regressions. Missing capability remains `SELECTOR_UNAVAILABLE`. Preserve original
AG1–AG4 checkpoints and strict trace/privacy behavior; extensions require explicit
versioned contracts during implementation.

## Provider-independent generation plan

Reuse `adapters/generator.py`, `adapters/generation_provider.py` and the service
evidence gate. `ConfigurableAnswerGenerator` supplies a transport seam, bounded
input/output and deadline checks; `HTTPJSONAnswerGenerator` targets an owner-chosen
HTTPS JSON gateway, not every provider's native API. A provider-specific transport
may translate native schemas without changing the shared generator protocol.

Current safeguards include explicit adapter authorization, server-side generation
authorization, a registered generator, explicit request `generation_mode=answer`,
nonempty supported evidence, original user intent, no automatic retries/tools,
bounded responses, citation-ID membership/uniqueness checks and safe error codes.
Evidence-only remains the default. The frozen service reports provider failures
as failed/timed-out execution; it does not silently turn them into successful
evidence-only answers. Retaining evidence for inspection is compatible with that
status. Any future explicit evidence-only fallback must preserve the failure and
usage record and be separately specified/tested.

AG5.1 implementation requirements:

1. Freeze provider/model/revision when available, transport/schema, prompt version,
   context top-10/truncation, decoding/seed support, generation timeout and limits.
   Require a sufficient-evidence verdict; insufficient/unknown/conflicting evidence
   yields structured abstention without dispatch. Evidence-only mode uses no LLM.
2. Separate trusted instructions from untrusted query/document content. Delimit
   passages, allow no tool/URL/credential actions from evidence, and test embedded
   instruction/exfiltration attempts. Prompt wording is a mitigation, not proof of
   resistance. Do not add a second LLM assessor implicitly.
3. Add a structured claim-to-citation/span contract if needed, validate IDs against
   supplied evidence and quoted spans against the actual passages. Keep semantic
   faithfulness/citation support as independent evaluation. Current ID checks alone
   do not validate claims. Reject malformed, unsupported or truncated output with
   an explicit reason, retaining no invented answer.
4. Enforce transport timeouts and request deadline; bound response bytes and output
   tokens. Record dispatch even for ambiguous failures and no hidden retry. An HTTP
   timeout cannot prove remote cancellation or absence of billing. Prevent a new
   local operation from overlapping unfinished synchronous work under current
   single-flight semantics; hard cancellation needs separate worker/provider proof.
5. Capture provider-reported input/output and cached/billed token categories when
   supplied, request identity, finish reason and actual call count in an approved
   sanitized usage sidecar. Preserve observed usage on invalid-output/error paths
   when known; current failure results may lose returned usage. Unknown is null.
   Enforce a pre-dispatch token/spend allowance with a conservative reservation,
   reconcile actual usage, and retain uncertain charges. Current character/output
   limits alone are not a complete token or monetary budget manager.
6. Compute cost only from recorded billed units and an owner-approved versioned
   price schedule (currency, effective date, units, discounts/cache pricing).
   Freeze prices when execution is authorized; AG5.0 chooses no provider/prices.
   Current result/live metrics schemas do not store a real monetary amount. Plan
   additive accounting without claiming current Studio supports populated costs.
7. Resolve a server-side credential variable/secret handle at execution, never
   `NEXT_PUBLIC`, query inputs, source, traces or persisted exceptions. Redact
   headers/endpoint secrets; no key belongs in the handoff. No dependency install
   or credential inspection is necessary for AG5.0.
8. Proposed language policy for approval: answer in the user's explicit requested
   language, otherwise the query language; preserve names, units and citation IDs.
   Freeze the language policy across arms, record evaluation language and supported
   languages, and test translated claims. The existing adapter has no dedicated
   language-policy setting; this is a future prompt/config requirement.

Actual provider calls require separate owner authorization covering provider and
account, endpoint/model, permitted corpus/text egress, retention/data policy,
maximum calls/tokens/spend, price schedule and test population. Then supply the
secret by name, register the generator, set both adapter `authorized=True` and
`ServiceLimits.external_generation_authorized=True`, and explicitly request answer
mode. Browser switches cannot grant these permissions. AG5.0 grants none of them.

## Research resources and approved aggregates

AG5.3 factories must register `scifact` and `fiqa` only after corpus/version/order
hashes, BM25 configuration, dense vector-ID alignment, embedding/model revision,
CE text preprocessing and read-only cache namespace checks pass. Hydrate verified
document embeddings rather than silently regenerating them; use query encoding
only at runtime. Missing/foreign caches fail clearly. FiQA full-corpus BM25 may
require a larger-memory environment; provisioning/rebuild needs later authority.
No request chooses filesystem paths. Keep owned trace/CE writes separate from
shared research artifacts. Registration checks can use non-benchmark fixtures;
benchmark query/qrels access belongs only to authorized AG5.5 offline evaluation.

Aggregate admission and V09–V13 mapping are defined in the
[evaluation protocol](ag5_evaluation_protocol.md#research-dashboard-artifact-contract).
Verified aggregates require an approved run/provenance manifest, not a live history
export. CS4/CS5 results remain separately identified from RQ6 system results.
