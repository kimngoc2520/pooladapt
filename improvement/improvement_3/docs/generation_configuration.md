# AG5.1A grounded generation configuration

Status: offline provider integration implemented; AG5.1 remains pending real-provider
validation. No provider/model, credentials, prices or external use are approved by
this document. The existing evidence-only default and S2/S4 unavailability remain.

## Owner configuration and execution

Use the existing `ConfigurableAnswerGenerator(transport, provider=..., model_id=...,
authorized=False, config=GenerationConfig(...), pricing=None)` boundary. Provider
and model labels are required bounded owner values; none is selected by the user
request or inferred from an installed package. Gemini is one possible future
transport; no Gemini schema, model or capability is assumed here.

`GenerationConfig` owns maximum output tokens (256), evidence/query characters
(24000, excluding fixed instructions), answer characters (8192), evidence documents
(10), timeout seconds (5), optional answer language and request-context echo
requirement (true). These are engineering defaults, not scientific thresholds.
Input over the bound fails rather than silently changing ranked evidence.
Explicit owner language takes precedence; otherwise the prompt asks for an explicit
user language when supported, then the query language. This is a prompt instruction,
not a verified multilingual capability. No request field or frontend change is added.

Create the generator once in the existing owner `CorpusResources` factory. For
fixtures, use `is_test_double=True`, `record_kind='mock'` and explicitly authorize
the fixture adapter and server. Actual provider use additionally requires the owner
authorization specified in [AG5.1B instructions](ag5_1b_provider_smoke.md).
Both adapter `authorized=True` and `ServiceLimits.external_generation_authorized=True`
are necessary. The request must explicitly use `generation_mode='answer'`; the
common evidence gate must return sufficient supported evidence. None of those
conditions can be escalated by model output. Evidence-only and abstained executions
never dispatch generation or consume a CE pair on its behalf.

The optional existing `HTTPJSONAnswerGenerator` accepts only an owner HTTPS gateway
without URL credentials/query/fragment, with no redirects, hidden retries or
environment proxy inheritance. `api_key_env` is a variable NAME, not a key. A named
but missing/empty credential makes readiness false and answer requests unavailable;
an unauthenticated gateway may omit the reference only when explicitly authorized.
Native provider APIs need a concrete transport translating their payload and usage;
this generic JSON gateway is not a universal provider client. Do not publish a key,
endpoint secret, raw prompt/response, exception text or private corpus content.

## Transient transport contract and validation

`transport(payload: dict, timeout_seconds: float) -> dict` receives bounded
`query`, ordered admitted `evidence: [{id, text}]`, `model`, `max_output_tokens`,
`answer_language`, `prompt_version='ag5-grounded-v1'`, trusted `instruction`,
`request_id` and a fresh `context_id`. The nonce-backed context digest binds the
original question, request and exact evidence to that invocation. The query and
passage strings remain separate untrusted data, never instructions/tool arguments.
The prompt requests evidence-only claims, uncertainty where appropriate, valid
citations and no execution or disclosure of prompts/configuration/credentials.
It does not change retrieval, selection, reranking, evidence thresholds or policy.

Expected provider-normalized response:

```json
{
  "answer": "SYNTHETIC FORMAT EXAMPLE ONLY",
  "citation_document_ids": ["an-admitted-evidence-id"],
  "request_id": "echo-the-payload-request-id",
  "context_id": "echo-the-payload-context-id",
  "input_tokens": null,
  "output_tokens": null,
  "total_tokens": null
}
```

The adapter requires a nonblank bounded answer, unique nonempty citation IDs
belonging to the supplied set, and matching request/context echoes by default.
Do not disable context echoes for future real-provider validation. The compatibility
configuration switch exists only for explicit owner legacy transports; an echo
present in a response is always checked, even in that mode.

The AG3 public response continues to expose `citations: list[str]`; it has no span
requirement. If normalized output supplies `citation_spans`, it must be a nonempty
bounded list of exact `{document_id, start, end, quote}` objects. Offsets are
zero-based, half-open Unicode character indices into the corresponding evidence
text, including spaces/punctuation. Reject booleans/noninteger/reversed/out-of-range
offsets, uncited documents, extra span keys and quotes that do not match exactly.
Spans are validated transiently and not newly persisted. Structural membership,
context and substring validity do not prove semantic support, correctness or
resistance to prompt injection; those remain AG5 evaluation tasks.

Malformed/unknown citations, mismatched contexts, invalid spans, bad token counts,
truncated/content-filter output or malformed provider objects produce safe errors
and no published answer. Evidence remains in the existing response where allowed.
Timeout maps to `timed_out`/HTTP 504; other generation failures map to `failed`/503.
Evidence-only and planned abstention remain distinct 200 outcomes. There is no
fabricated fallback answer, automatic retrieval/rerank or provider retry.

## Accounting, pricing and compatibility

The additive `generation.accounting` response object and trace-level
`generation_accounting` use `ag5-generation-v1`. An owned SQLite sidecar stores
only closed numerical/identity metadata, at most 10000 records; original strict
AG3 engine traces/service summaries are unchanged. Legacy/expired sidecars are
null, not zero-cost history. Raw answers, queries, evidence, spans, nonce/context
IDs, credentials and exception strings are absent from this sidecar.

- `invocation_attempts`: dispatched transport attempts, at most one per request.
- `successful_provider_responses`: transport returned a response, including a
  response whose answer later fails validation; this is not answer success.
- `valid_answers`: adapter accepted an answer; `failed_invocations`: dispatched
  calls ending in rejection/error; `uncertain_invocations`: exceptions/timeouts
  without a completed transport result. A known returned late response is rejected
  but retains its observed usage; remote billing/cancellation may still be unknown.
- `input_tokens`, `output_tokens`, `total_tokens`: valid reported nonnegative
  integer fields, or null. Total is derived only if both components are reported;
  `total_tokens_source` distinguishes derived totals from provider totals.
  `usage_status` identifies valid, partial, invalid or unavailable usage; inconsistent
  totals are invalid and excluded from aggregate known sums. These are not local
  token estimates. Known usage survives invalid citations and late-response rejection.
- Provider/model identity, measured adapter latency and synthetic provenance are
  separate from CE logical pairs, unique keys, actual attempts and cache hits.
  Current backend end-to-end timing retains its documented scope; no hard deadline
  or remote cancellation is claimed. A custom owner generator that throws without
  a result is conservatively recorded as an uncertain invocation.

Optional `VerifiedPricing` requires owner verification, configuration ID, currency,
effective date, provenance SHA-256 and decimal per-million input/output rates.
Only attach it when those two reported token categories completely match the
applicable tariff; cached/reasoning/tiered billing needs a separately specified
transport/accounting extension. No current provider price is embedded. With valid
reported input/output, cost is a decimal `usage_based_estimate`, including when
answer validation fails. Missing/invalid usage or absent pricing yields null;
dispatch exceptions/timeouts are not assumed free. A nondispatch is labeled
`not_dispatched` with null monetary cost, rather than inventing a billed amount.
Pricing details/currency accompany each computed amount. This is not invoice
reconciliation or a global monetary-cap enforcer; AG5.1B needs an approved call
budget and an owner-controlled spend limit before real use.

`GET /metrics` adds `generation_accounting` over the same latest-10000 persisted
service observations and strategy/record-kind population. It reports known token
sums plus observed/missing counts, invalid usage, invocation counters and separate
tariff/currency cost groups. Known sums are not complete totals when usage is
missing. Do not blend mock outputs or synthetic tariffs into measured research.

AG3 request fields/statuses and all existing endpoints remain compatible. Studio's
Zod objects accept the additive fields and still distinguish answered/evidence-only/
abstained/failed/timed-out outcomes. Existing `usage.monetary_cost` and legacy live
metrics monetary fields remain null for AG4 frontend compatibility; actual optional
computed amounts live in the additive accounting object. No frontend file changes
or UI accounting display are included. `/health` generation readiness now checks
adapter authorization, configured credentials and test-double provenance as well
as server enablement. It does not call the provider or guarantee remote availability.

## Offline reproduction

From the repository root using the existing environment only:

```powershell
$env:PYTHONPATH='results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.tests.run_offline_tests improvement/improvement_3/tests -q
```

The runner blocks DNS and IPv4/IPv6 outbound connects before test collection. Its
only connection exception is the synchronous per-thread stdlib `socketpair`
operation needed by Windows asyncio's local wakeup mechanism, not arbitrary
localhost/gateway traffic. Fixtures inject local transports, fabricated answers
and explicitly synthetic tariff arithmetic. No real model/provider verification,
benchmark access, installation, lifecycle audit or external request is implied.
