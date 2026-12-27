# AG5.4B owner closure amendment ? 2026-12-15

Technical implementation is accepted. Policy development is CLOSED. AUTO and
AUTO_STABILITY remain experimental; AUTO Pool-aware has no accepted scientific
promotion criterion. The policy artifact, overlap threshold and v2 configuration
are frozen without further tuning. S0/S1/S3 remain independent baselines.
AG5.2 remains NOT_AUTHORIZED; S2/S4 unavailable; Improvement 2C stays closed with
inconclusive findings. TEST remains LOCKED. Final execution proposal and gates:
`ag5_5_final_readiness.md`, `../configs/ag5_5_execution.json`. This amendment
supersedes the v2 proposed primary AUTO family, preserving its historical text.
No deployment, cloud workload or TEST release is granted by technical closure.

## AG5.4B current amendment ? 2026-12-15

Experimental AUTO and its stability-only ablation are implemented and offline
validated. The frozen TRAIN-median rule has completed exploratory VALIDATION
score replay; pool-aware AUTO is empirically dominated by simpler baselines in
that cohort and is not scientifically accepted. See [AUTO protocol v2](ag5_4b_auto_protocol.md)
and the AG5.4B report. AG5.4 v1 proposals/evidence remain historical and unchanged.
TEST stays locked, AG5.2 unauthorized, S2/S4 unavailable; no deployment or AG5.5
execution is authorized here.

---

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

# AG5 implementation roadmap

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


AG5.0 COMPLETE as planning only, 2026-12-11 (Asia/Saigon). Frozen AG4:
`3e9245c506f15c31c2950b923087c22a10c0d1c8`, branch
`mth/imp3_agentic_system`. PoolAdapt Studio v0.1 remains the accepted local MVP.
This roadmap does not authorize implementation, external calls or evaluation.

Reuse [AG1 evaluation protocol](evaluation_protocol.md),
[AG1 integration contract](integration_contract.md) and AG2–AG4 implementation
contracts. Detailed handoff/provider/resource requirements are in
[AG5 integration contract](ag5_integration_contract.md); metrics, comparisons,
scenarios/pilot and dashboard mapping are in
[AG5 evaluation protocol](ag5_evaluation_protocol.md). These files extend the
baseline without rewriting completed plans or repeating audits.

## Integration readiness and dependency paths

Available: bounded AG2 engine and selector/controller seams; AG3 local API,
provider-neutral generation seam and explicit resource registry; AG4 six-page
Studio, inspection/history metadata and an empty approved research catalog.
Functional/local lifecycle verification is already complete and is not rerun.

Pending: trusted genuine Improvement 2B scorer/provenance; API selector injection
and S2/S4 activation; authorized real generator transport and complete usage/cost
accounting; verified SciFact/FiQA resource factories; frozen evaluation settings
and authorized query/reference access; approved aggregate results. No conclusion
about learned selection or orchestration performance follows from readiness.

Independent of frozen 2B artifacts: AG5.1 implementation against a labeled local
transport and later authorized provider smoke; AG5.3 resource factory/identity
checks with permitted corpus/cache inputs; AG5.4 protocol/config scaffolding;
AG5.6 authored scenario design; AG5.7 task/rubric/consent preparation; AG5.8 aggregate
validation/mapping design. Independence from 2B is not authority to access data,
call providers, rebuild indexes or recruit participants. Those actions require
their own applicable scope and authorization.

Blocked by 2B: real S2/S4 capability admission and parity in AG5.2; freezing those
arm identities in AG5.4; their benchmark/scenario runs; learned-selection and
cross-domain claims, corresponding populated chart cells and complete RQ6 report.
CS4/CS5 outputs are needed when the claim depends on those experiments; they do
not have to be rerun as a generic integration audit. S0/S1/S3 engineering work can
proceed independently but must not be presented as the completed five-arm study.

## Milestones

### AG5.1 — Real LLM Answer Generation

Prerequisites: reviewed generation plan, chosen provider/endpoint/model and
explicit text-egress/call/token/spend authorization before real calls; server-side
secret handle. Work on the transport/validation seam can begin with non-network
fixtures and no 2B dependency.

Outputs: provider transport, versioned grounded prompt/language policy, claim and
citation validation, explicit evidence-only/abstention/failure behavior, measured
usage/cost sidecar and allowance handling. Preserve no-dispatch default and
distinguish timeout/unknown charge from zero cost.

Tests: focused transport contract, input/response/token caps, invalid citations,
insufficient evidence/no dispatch, injection attempts, late/failed provider and
redaction checks; reuse unaffected AG3 evidence rather than rerunning everything.
Actual provider smoke follows only explicit authorization with bounded calls.

Acceptance: supported answers only after the common evidence gate; safe structured
failure otherwise; known/unknown token/cost accounting and explicit timer scope;
no secrets/raw content newly persisted. Blockers: provider/model choice, spending
and egress approval, credential availability, cancellation and usage guarantees.

### AG5.2 — Learned Candidate Selector Integration

Prerequisites: trusted genuine frozen 2B package meeting the handoff contract,
including feature and eligible-subset semantics. No substitute learned selector.

Outputs: verified resource-loaded scorer injection, accurate S2/S4 capability
admission/health metadata, model identities and deterministic selection parity.
Keep fixed K/controller primary; no method, feature, preprocessing or threshold
redesign. Update only necessary backend contracts in this future milestone.

Tests: checksum/schema/provenance rejection, training/pipeline prediction parity,
finite aligned scores, deterministic ties/exact K, no mutation or invalid IDs,
short/eligible-pool behavior, incremental non-reselection and API activation.
Run affected engine/API regressions once after changes.

Acceptance: genuine S2 one-pass and S4 bounded-loop behavior uses the same frozen
scorer; unavailable/incompatible corpora remain disabled; no scientific artifact
writes. Blockers: missing/incompatible handoff and unresolved full-pool versus
eligible-subset semantics; CS4/CS5 evidence for dependent claims.

### AG5.3 — Research Corpus and Resource Registration

Prerequisites: permission for specific corpus/cache inputs, manifests/model locks,
adequate CPU/RAM/GPU and safe owned stores. Independent of 2B for S0/S1/S3.

Outputs: owner factories for SciFact/FiQA, hydrated verified embeddings, compatible
BM25/dense/CE resources and per-corpus capability/readiness. Explicitly document
FiQA index capacity/provisioning; do not silently rebuild or re-embed on a request.

Tests: ID/order/dimension/model/cache namespace checks, missing/foreign resource
failure, factory lifecycle/reuse, single-flight and no implicit downloads/writes.
Use authored query fixtures; benchmark queries/qrels require AG5.5 authority.

Acceptance: correct registered identities and fail-closed readiness with read-only
research artifacts. Blockers: unverified/missing local resources, insufficient
capacity or unapproved rebuild/provisioning. Existing preparation evidence is reused.

### AG5.4 — Policy and Evaluation Configuration Freeze

Prerequisites: AG1/AG5 protocol agreement and authorized development population for
any calibration. Final complete freeze needs AG5.1–AG5.3 identities/capabilities;
drafting and S0/S1/S3 settings do not depend on 2B.

Outputs: immutable run/config manifest, K choice resolving engine 20 versus service
10 defaults, caps/rounds/retries/fallback/evidence rule, primary endpoints/contrasts,
cache regimes, repetition/order/seed, annotation rubric and price schedule.
Explicitly freeze policy settings rather than tuning them on frozen TEST outcomes.

Tests: configuration/schema/cap compatibility, identical non-treatment settings,
split isolation, feasibility of S1's 100-pair allowance and manifest completeness.

Acceptance: signed/versioned freeze with unresolved choices resolved, no TEST or
FiQA calibration. Blockers: absent trained artifact identity, unauthorized dev
data, unapproved statistical/quality margins or incomplete provider/resource setup.

### AG5.5 — System Evaluation

Prerequisites: frozen AG5.4; compatible resources/models; explicit dataset, split,
query/qrels/reference and compute/call/spend authorization. Full study needs S2/S4.

Outputs: immutable assigned-request ledger, paired per-query results, failure/
missingness accounting, separate cold/warm summaries, uncertainty and approved
aggregates for all feasible arms. No hidden reruns or hand-picked successes.

Tests: evaluator metric/cutoff/gain parity, ledger reconciliation, original-intent
qrel alignment, no leakage, cache isolation and provenance/hashes; integrity checks
on outputs are part of execution, not mandatory separate audit milestones.

Acceptance: complete declared populations or explicit incomplete status, resolved
integrity errors, observed constraint accounting and honest quality/cost findings.
Blockers: any required authorization, missing 2B, infeasible resources or unresolved
freeze. No CS4/CS5/Experiment C is implicitly authorized by this milestone.

### AG5.6 — Three Practical Scenarios

Prerequisites: authored permitted tasks/rubrics and relevant integrated capabilities.
Design and S0/S1/S3 evidence-only variants can proceed before 2B; answer and S2/S4
variants wait for their respective readiness and authorization.

Outputs: sufficient, complex incremental and insufficient/budget-constrained
scenario records with expected-versus-observed actions, evidence/answer support,
costs and failure cases. Use the protocol's measurement checklist.

Tests: exact/in-pool selection, accounting, termination, supported citations,
abstention and controlled failure cases. Acceptance: correct bounded behavior,
even when no extra round or no answer is appropriate; no claimed statistical
generalization. Blockers: unavailable requested capabilities or unsafe task inputs.

### AG5.7 — Task-based User Pilot

Prerequisites: owner-approved recruitment/consent/retention and tasks, stable local
application and scenario rubric. Draft protocol is independent of 2B; actual
learned-selection tasks require it. No frontend polish is bundled here.

Outputs: anonymous task completion/time/help counts, ease/usefulness ratings,
candidate/agent explanation accuracy and qualitative feedback with missingness.

Tests: task/rubric dry-run, privacy of captured feedback, counterbalanced order
and separation of help from unassisted completion. Acceptance: reproducible
exploratory report with sampling/learning limitations, not an efficacy claim.
Blockers: participant availability, consent/retention decisions and any unavailable
capability necessary for the chosen tasks.

### AG5.8 — Research Dashboard Integration

Prerequisites: approved immutable research aggregates/provenance, compatible schema
and metric-key mapping; empty-state functional checks from AG4 are reused.
Mapping/validator preparation can precede 2B; learned/cross-domain data cannot.

Outputs: reviewed catalog records for V09–V13, cohort/identity/cost preservation,
strict-dominance frontier flags and missing-data rejection. No arbitrary result
directory scan or fabricated values. Any needed frontend/schema work is a later
explicitly scoped implementation change, not AG5.0 activity.

Tests: schema/hash/approval, wrong-cohort/unit/nonfinite rejection, chart values
against aggregates and cold/warm separation. Acceptance: populated views reflect
only verified comparable data and retain unavailable cells. Blockers: absent
approved results or unrepresentable provenance/metric definitions.

### AG5.9 — Final Report and RQ6 Analysis

Prerequisites: AG5.5–AG5.8 outputs or an explicit scope/missingness statement.

Outputs: paired quality/cost effects and uncertainty, comparison-specific claims,
failure/abstention/coverage analysis, separate scenario/pilot evidence, provenance,
limitations and reproducible run inventory. No assumption of quality improvement.

Tests: traceability from every claim/chart to approved population/config/artifact,
cost and denominator consistency, split integrity and separation of scientific
results from usability/functional observations. Acceptance: complete RQ6 analysis
or explicitly incomplete conclusions, with no concealed missing arms. Blockers:
missing runs, provenance, annotations, uncertainty design or required 2B evidence.

## Recommended next task and stop condition

Recommend AG5.1 as the next separately requested implementation milestone: extend
and validate the existing provider seam and accounting with local contract fixtures
while provider/model/egress/spend choices are resolved. Actual provider calls wait
for explicit authorization. Request the 2B handoff in parallel as a human/team
dependency; no message is sent by AG5.0. AG5.3 resource factory work is another
independent path when resource access/capacity scope is available.

These milestones are implementation deliverables with focused checks, not nine
mandatory audit cycles. **STOP after AG5.0 documentation. No commit, push, merge,
provider call, benchmark execution or deployment.**
