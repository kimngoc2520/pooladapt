# Groq generation integration — AG5.1B

2026-12-14, Asia/Saigon; reviewed December 13-14. Implemented for offline verification. **Groq workflow
smoke approval is pending; external generation remains disabled by default.**
The owner's successful standalone Groq test is context, not proof of PoolAdapt's
grounding, citation, usage or API/trace acceptance.

## Provider selection and credentials

`configs/generation_provider.json` selects `groq` and records disabled external
generation/no automatic switching. The resource factory reads the selected
provider; it never chooses one based on which key exists and never tries Gemini
after Groq failure. Gemini remains explicitly selectable through
`POOLADAPT_GENERATION_PROVIDER=gemini` and retains its adapter and historical files.
Old Gemini enablement flags alone do not enable the default Groq provider.

Groq uses only `POOLADAPT_GROQ_API_KEY`. No key file, SDK install or environment scan
is needed. A key alone is insufficient: enabling requires
`POOLADAPT_GENERATION_ENABLED=1` (or selected-provider `POOLADAPT_GROQ_ENABLED=1`),
`POOLADAPT_GROQ_LIMITS_ACKNOWLEDGED=1`, the existing server authorization, and an
explicit answer request. The generic enablement variable, when set, takes priority
over the selected-provider legacy flag. Default absent/zero flags keep generation
off. Startup strips both dedicated provider keys before launching the frontend
and restores the caller's environment on success/failure; only the backend inherits
them. No credential value is printed or included in an approval scope.

## Verified request and schema contract

Official sources reviewed:

- [Model identity and on-demand pricing](https://console.groq.com/docs/model/openai/gpt-oss-20b)
- [Strict structured outputs and required fields](https://console.groq.com/docs/structured-outputs)
- [GPT-OSS reasoning options](https://console.groq.com/docs/reasoning)
- [Chat request/usage API reference](https://console.groq.com/docs/api-reference)

The direct REST request is one POST to
`https://api.groq.com/openai/v1/chat/completions`, with model
`openai/gpt-oss-20b`, `reasoning_effort=low`, `include_reasoning=false`,
`response_format.type=json_schema`, `strict=true`, one nonstreaming choice,
`max_completion_tokens=1024`, `service_tier=on_demand`, `tools=[]` and
`tool_choice=none`. `reasoning_format` is not sent: GPT-OSS uses
`include_reasoning`. No Search, browser, code execution or compound tools are
enabled. There is no automatic downgrade to best-effort JSON, retry, provider
fallback or model substitution if strict mode fails.

All strict-schema properties are required and all objects are closed. Groq's
wire schema requires `citation_spans` as an array; `[]` expresses no exact spans.
An empty list is removed during normalization before the existing optional-span
validator. Nonempty wire entries now contain only `document_id` and `quote`.
The backend finds the unique, case-sensitive literal occurrence in that exact
request document and constructs Python code-point, half-open offsets before the
unchanged generic validator runs. Empty, missing and repeated/overlapping quotes
are rejected; there is no trimming, Unicode normalization or guessed match.
Model-authored offset fields are not accepted by the closed quote-only schema.
The ID-only/no-span option remains supported by the preexisting contract;
omitting spans does not bypass ID membership, duplicates or request/context checks.
Answer/citation membership, duplicate citation rejection and request/context
echo validation remain unchanged. User/evidence data stays separate from system
instructions. Structural success is not proof of semantic faithfulness.

## Usage, cost and latency

Native `usage.prompt_tokens` maps to input, `completion_tokens` to normalized
output, and `total_tokens` to total. Completion totals are never increased by
reasoning counts. If native `completion_tokens_details.reasoning_tokens` is
reported, retain it and derive answer-only output as completion minus reasoning;
if absent, the breakdown is null, not zero. Optional cached-token details are
retained only when reported. Missing/inconsistent native usage prevents successful
smoke acceptance and monetary claims. Known usage survives invalid answer,
citation, tool, finish-reason or late-response rejection. A response declaring a
different model is rejected and does not receive the selected-model cost estimate.

The reviewed rates are **USD 0.17 per million input and 0.36 per million output**.
`configs/groq_pricing_2026_12.json` binds model/provider/tier/date and source. Its
SHA-256 is saved with estimates. December 31 is a local re-review expiry, not an
announced Groq pricing guarantee. The estimate uses full uncached prompt cost,
so a provider cache discount may make actual billing lower; no free tier or
discount is assumed. There is no invoice reconciliation or billing-plan change.

The proposed one-attempt planning reservation is
`(3000*0.17 + 1024*0.36)/1000000 = USD 0.00087864`, below USD 0.05. There is no
countTokens or model-discovery call. **3000 input tokens is a planning estimate,
not a counted preflight.** The exact serialized request is checked against a
12000-byte local cap; this is not a token-count guarantee. Returned input above
3000 or completion above 1024 is rejected after the fact, retaining native usage.
Neither the reservation nor a timeout guarantees a provider-side spend ceiling.
Prior Gemini charges remain unknown and are not credited or assumed free.

The transport uses 120-second I/O/cooperative deadlines, the generator wrapper
130 seconds, and the proposed smoke API/engine 180 seconds. Late work is discarded,
not claimed cancelled remotely. Client generation and end-to-end latency remain
in the existing API/trace/SQLite accounting. Raw reasoning, exception messages,
provider error bodies, headers and credential values are never persisted.

## Original bounded smoke: consumed, citation validation failed

`tests/groq_smoke.py` prepares the complete fictional question, ten garden-note
passages, system instruction, strict schema, model/tariff and limits in
`results/improvement_3/ag5/ag5_1b/groq_1/approval_request.json`.
Only runtime request/context correlation fields vary. The query/evidence reuse
the previously approved fictional garden content; no benchmark/private text is
submitted. Retrieval/CE use existing synthetic fixtures, not physical benchmarks.

The proposed scope permits **one Chat Completions attempt, zero counting/discovery,
no retries or provider/model switching**. A new exclusive ledger reserves before
I/O and blocks further dispatch on success, HTTP error, timeout or crash. No old
Gemini ledger is reset or reused. Before a future approved answer, local controls
exercise evidence-only and zero-budget abstention without provider I/O. The full
result would preserve usable evidence, native usage/cost/latency, CE fixture
counters, trace and SQLite records. Explicit evidence-only remains available;
failed generation returns the existing failed/timed-out status with evidence and
no fabricated answer. No new agentic fallback policy was introduced.

The owner approved and executed `groq_1`: provider HTTP 200, 804 input and 151
completion tokens (955 total), 1.016 s generation, USD 0.00019104 inference
estimate; actual billed cost is unknown. The local API rejected the response with
`INVALID_CITATION_SPAN` (HTTP 503); no validated answer was exposed. Raw rejected
text/spans were not retained, so the exact cause is unknown. The original frozen
scope, raw result, SQLite and consumed ledger remain unchanged. The current
quote-only schema does not retroactively alter that attempt or authorize a retry.

## Fresh citation recovery scope: approval pending

`tests/groq_citation_recovery_smoke.py` prepares the separate scope at
`results/improvement_3/ag5/ag5_1b/groq_citation_recovery_1/approval_request.json`.
It reuses the same fictional corpus/query, Groq model, low reasoning, strict
schema, token/byte limits, 120/130/180-second deadlines, reservation and no-retry
controls. Only the citation wire contract/prompt and diagnostic metadata differ.
The separate ledger is created only on a newly approved dispatch. All previous
ledgers stay consumed. No provider calls are authorized by preparation.

For this exact synthetic-only runner, opt-in citation diagnostics are limited to
`status`, `span_count` (0-100), `span_index` (0-99), `match_count_capped` (0/1/2,
where 2 means multiple), fixed `reason` enums and fixed `error_code` enums.
They reveal omission/resolution/rejection and whether a quote was missing or
ambiguous, without saving provider text, quote, document ID, offset, credentials,
headers or private research data. Diagnostics are off in ordinary configuration;
the recovery gate compares the entire request to the frozen fictional body.

A future owner approval must cover the exact new prepared digest and the
no-counted-preflight/billing caveat. The USD 0.00087864 reservation is still an
estimate, not a billing ceiling; the original attempt's estimate is not a refund.
Do not execute a scope merely because a standalone test succeeded. AG5.1B remains
incomplete until actual grounded/cited provider acceptance passes.

Historical Gemini reports/results/ledgers are preserved. The pre-Groq AG5.1B report
and manifest are archived under `groq_1/history/`; the current report/manifest add
this provider work. No research retrieval/selection/CE/agentic policy changes,
AG5.2, stage, commit, push or deployment are included.
