# Gemini configuration ? active Gemini 3.6 Flash

2026-12-13, Asia/Saigon. The owner authorized a fixed switch to `gemini-3.6-flash`
and one new fictional-only smoke. The two Gemini 3.8 attempts and their halted
ledgers are historical and preserved. AI Tutor is not accessed or modified.

The official [model page](https://aistudio.google.com/docs/models/gemini-3.6-flash)
confirms structured output; the [GenerateContent thinking guide](https://aistudio.google.com/docs/thinking?generate-content=true)
supports LOW (also MINIMAL/MEDIUM/HIGH). Keep LOW, `includeThoughts=false`, the existing
JSON MIME/schema and citation validation, one candidate and no tools. There is no
fallback/substitution. Response modelVersion must match Gemini 3.6 Flash.

The active [standard tariff](https://aistudio.google.com/docs/pricing#gemini-3.6-flash)
through 2026-12-31 is USD 0.75/M input and 3.75/M output including thinking. The new
`configs/gemini_3_6_pricing_2026_12.json` binds model, provider, date, tier and sources;
the original 3.8 pricing file is unchanged. Model/date mismatches fail closed.
Reservation is calculated from that file: (3000*0.75 + 1024*3.75)/1,000,000 =
**USD 0.00609**, unchanged from each prior attempt. Three reservations total
USD 0.01827, below the preexisting USD 0.05 constraint. Unknown original charges,
count-call pricing and the previously disclosed counting/billing uncertainties
remain; this is not a guaranteed aggregate bill or remote cancellation promise.
No billing plan or limit is changed.

Active transport timeout is 120 s shared by countTokens/generateContent; the
wrapper allows 130 s and the new smoke's API/engine allowance is 180 s. The local
Studio demo server also allows 180 s. Explicit lower client durations still
shorten its request. No retrieval/selection/CE rule is changed. Generation is
disabled unless the dedicated process key and both opt-in flags are present.

The new owned directory is
`results/improvement_3/ag5/ag5_1b/gemini_3_6_recovery_1/`. Its approval records the
exact unchanged fictional question/evidence/schema, the new model/tariff, both
historical attempt hashes and the one-count/one-generation allowance. An unused
ledger can be prepared offline; existing counters are never reset. Execution
rejects a consumed/halted allowance or existing result before running controls,
so a rerun cannot overwrite the recorded attempt.

The agent process cannot inherit the owner's PowerShell key. After the recorded
owner approval and successful offline verification, execute in that existing
terminal (the key is never printed or requested):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\NAM 4\pooladapt\improvement\improvement_3\tests\run_approved_gemini_36_recovery.ps1'
```

This child-only launcher enables the authorized new runner, then disables its
flags on exit. No automatic retries, old-ledger reset, tools/Search, model changes,
benchmark/private text or billing-plan changes. Output files are
`real_provider_smoke.json`, `smoke_ledger.json`, and `owned_smoke/traces.sqlite3`
in the new directory. Do not reuse the older 3.8 commands.

PoolAdapt Studio reads the actual model label from API/accounting metadata; its
Gemini fixture now verifies `gemini-3.6-flash` and the existing usage/cost/CE display.
A real response must still pass citation, native usage, cost, latency, CE and
API/trace/SQLite checks before AG5.1B can be COMPLETE. Offline success is not real
provider success. Consult the report/manifest for current execution status.

## Historical Gemini 3.8 configuration and diagnosis (superseded)

# Gemini Developer API integration — AG5.1B

2026-12-12 (Asia/Saigon). **Implemented; real-provider validation pending explicit
consolidated approval.** Existing AG5.0/AG5.1A work is retained. External generation
is disabled by default; no new dependency or SDK is required.

## Verified API scope

The selected identifier is exactly `gemini-3.8-flash`. Google's
[model page](https://aistudio.google.com/docs/models/gemini-3.8-flash) lists
structured output and low/medium/high thinking; minimal is unsupported. The
transport uses REST `v1beta/models/gemini-3.8-flash:generateContent`, JSON MIME/schema,
one candidate, `thinkingLevel=LOW`, no thought summaries and `tools=[]`. It sets no
temperature/top-p/top-k, Search, functions, URL context or other tools. It never
substitutes a model. Reported modelVersion is recorded; a different model is rejected.

References: [REST generation](https://aistudio.google.com/api-reference/generate-content),
[structured JSON](https://aistudio.google.com/docs/structured-output?generate-content=true),
[thinking](https://aistudio.google.com/docs/thinking?generate-content=true),
[token counting](https://aistudio.google.com/api-reference/tokens/count-tokens).
Payload/model strings and native usage metadata are parsed separately. Model-written
token estimates are not accepted as provider usage. The shared AG5.1A context,
citation-membership and optional exact-span validation remains authoritative.

The reviewed [standard price](https://aistudio.google.com/docs/pricing#gemini-3.8-flash)
through December 31, 2026 is USD 0.75/million input and 3.75/million output including
thinking. The source/date/expiry are frozen in `configs/gemini_pricing_2026_12.json`;
its bytes are SHA-256 referenced in every pricing snapshot. The preset expires
rather than silently applying the announced January rates. Estimates use full
input at the uncached rate; implicit cache discounts or free-tier billing are not
assumed. This can overestimate cached input and is not invoice reconciliation.

## Credential setup — PowerShell, no credential file required

Use a dedicated PoolAdapt credential, never an AI Tutor credential. Enter it only
into the local hidden prompt; do not paste it in chat or a command literal.

```powershell
Set-Location 'D:\NAM 4\pooladapt'
$env:POOLADAPT_GEMINI_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'PoolAdapt Gemini API key' -AsSecureString)).Password
```

This sets the current PowerShell process variable and child-process inheritance;
it does not print the value or write a file. No environment scan or unrelated
credential store is used. Do not run `Get-ChildItem Env:` or echo the key. For a
future owner-managed `.env`, verify its exact path is ignored with `git check-ignore`
before writing a credential; no dotenv loading or secret file is required here.

Secret-free configuration example (defaults are the safe state):

```powershell
$env:POOLADAPT_GEMINI_ENABLED = '0'
$env:POOLADAPT_GEMINI_LIMITS_ACKNOWLEDGED = '0'
# POOLADAPT_GEMINI_API_KEY comes only from the hidden prompt above.
```

Only after consolidated approval, set both flags to `'1'` in the owner terminal.
The second acknowledges that local token-count/reservation controls are not a
proven provider billing cap. A key alone does not enable generation. `GET /health`
reports false readiness if enablement, acknowledgement or credential is missing.
The adapter/server permissions and explicit answer request are still required.

## Local lifecycle and Studio

The existing demo factory optionally attaches Gemini when enabled and retains its
offline fictional corpus and fixed evidence rule. No benchmark corpus/selector is
registered. `start_local.ps1` passes the dedicated credential only to the backend,
temporarily removes it before spawning the frontend, and restores the owner
environment. `stop_local.ps1` ownership semantics are unchanged. Do not restart
services or rebuild embeddings merely to run the controlled provider smoke.

After a separately authorized configuration, normal local use remains:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\improvement\improvement_3\start_local.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\improvement\improvement_3\stop_local.ps1
Remove-Item Env:\POOLADAPT_GEMINI_API_KEY -ErrorAction SilentlyContinue
$env:POOLADAPT_GEMINI_ENABLED = '0'
$env:POOLADAPT_GEMINI_LIMITS_ACKNOWLEDGED = '0'
```

Real generation stays off during unapproved local use. The existing Playground
answer option follows corpus readiness. Its result now minimally displays native
model identity, input/output/total/thinking usage, optional estimated currency cost
and generation latency alongside existing CE counters. Output includes thinking;
thinking is not added a second time. Unknown fields show unavailable. The answer,
citations and status continue using existing components; no redesign is included.

## Usage, errors and enforceable versus estimated limits

Gemini native `promptTokenCount` maps to input, `candidatesTokenCount` is retained
as answer output, and `thoughtsTokenCount` is retained separately. Normalized output
is candidate plus thinking when both are reported, otherwise provider total minus
prompt when determinable with no tools. The derivation basis is recorded. Missing
thinking stays null rather than an invented zero. Provider total is not increased
again. Unknown/inconsistent usage prevents a cost claim and stops further smoke work.

Before each generation, the transport submits the exact `generateContentRequest`
to `:countTokens`, including instructions and JSON schema/configuration, and rejects
missing/invalid counts or counts above 3000. It then requests at most 1024 output
tokens. The dedicated owned ledger persists at
`results/improvement_3/ag5/ag5_1b/smoke_ledger.json`, reserves before I/O, permits at
most 1 generation attempt and 1 count call across restarts, and never releases
reservations after uncertain work. At current rates the local worst-case generation
reservation is USD 0.00609/call, USD 0.00609 for the authorized single attempt, below the requested USD 0.05.
There are no retries or model-discovery requests. Do not delete/reset the ledger
to bypass an allowance; a fresh allowance needs a new explicit owner decision.

**Limits of that estimate:** reviewed public sources do not prove that token
counting includes every schema overhead, that `maxOutputTokens=1024` bounds all
billable thinking on this route, or the price/error billing of count calls. LOW
thinking is not a numeric cap. No local client can cancel remote billing merely
by timing out. Therefore the code enforces local dispatch/reservation bounds and
checks returned usage, but cannot guarantee the requested provider-side USD/token
ceiling. Count-call cost stays null. If a hard ceiling is required, do not authorize
generation until Google/account controls establish it. A post-response limit check
cannot undo already performed/billed work.

Authentication/rate-limit/server failures are safe enum errors, never copied body
text. Safety blocks, malformed/invalid JSON, truncated answers, unexpected tools,
wrong-model output and invalid citations publish no answer. Usable evidence remains
available with the existing failed/timed-out response; evidence-only mode is an
explicit no-provider path, not a fabricated fallback answer. Known usage survives
rejection; ambiguous failures are not assumed free. Deadlines remain cooperative.

## Review and execute the controlled smoke

Prepare mode is offline and writes the complete, secret-free content/instruction/
schema approval payload plus call/token scope:

```powershell
$env:PYTHONPATH='results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE='1'
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.tests.gemini_smoke
```

Review `results/improvement_3/ag5/ag5_1b/approval_request.json`. The exact question is
“According to these fictional garden notes, what do amber flowers need?” It uses
AG4's invented garden-note passages 0–9, each stating water and sunlight and marking
itself handcrafted fiction. The file includes all ten strings. Only ephemeral
32-hex request and 64-hex context correlation fields vary at runtime. No private,
SciFact, FiQA, qrels or research payload is transmitted.

The smoke uses existing synthetic retrieval/CE fixtures with the authorized garden
text, so only Gemini generation is real. Its local CE counts demonstrate accounting
invariants, not physical CE benchmarking or scientific cost savings; no embeddings
are generated. It first checks evidence-only and zero-budget abstention without
dispatch, then plans one real answer through the existing FastAPI service. The authorized allowance is one counting call and one generation attempt across
restarts, with no automatic retries. The native body
is compared to the prepared scope before any call. No second generation is needed
after success. No actual provider output is fabricated if it fails.

After explicit consolidated approval and owner hidden-prompt/flags setup only:

```powershell
.\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.tests.gemini_smoke --execute --approved
```

This command is not executed by AG5.1B offline verification. It writes only approved
fictional answer/evidence, safe request correlation, statuses, provider usage/cost/
latency, CE fixture accounting and the call ledger to `real_provider_smoke.json`.
Secret values/headers/error bodies are absent. Existing runtime stores are not
published. Structural citations do not establish semantic faithfulness.

The owner must also review [Google's data terms](https://aistudio.google.com/docs/terms):
free-tier inputs/outputs may be used to improve products; paid-tier treatment differs.
Do not send private material under this fictional-only approval. Disable flags and
remove the process credential after the smoke. Real-provider validation remains
pending until the authorized result is examined and the report is updated.


## Owner authorization follow-up, 2026-12-13

The owner authorized the existing fictional payloads and exact model with a maximum
of one countTokens and one generateContent call, 3000 input tokens and 1024
requested output tokens. The persistent ledger is tightened to that allowance.
The prepared content, instructions and schema are unchanged. Earlier pending
approval and three-call descriptions are superseded by this authorization.
The agent process could not inherit POOLADAPT_GEMINI_API_KEY; zero real calls
were made. Run in the existing PowerShell terminal that contains the key:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\NAM 4\pooladapt\improvement\improvement_3\tests\run_approved_gemini_smoke.ps1'
```

This enables only the bounded smoke in a child process and disables its flags
on exit. It does not change billing plans or start services. Do not reset the
ledger or rerun after uncertain dispatch. Inspect the saved real result before
marking AG5.1B complete; AG5.2 remains outside the authorized scope.


## Timeout recovery preparation ? 2026-12-13, not authorized to execute

The original smoke ended in a local deadline error mapped to FastAPI HTTP 504.
The original ledger remains halted with one count and one generation attempt;
its unknown usage and charge are preserved. Do not retry its earlier command.

Gemini 3.8 Flash already used LOW, its lowest supported thinking level.
[Official model documentation](https://aistudio.google.com/docs/models/gemini-3.8-flash)
excludes MINIMAL; keep LOW, no thought summaries, and the unchanged JSON schema.
Recovery uses a 120-second transport budget shared by countTokens/generateContent,
a 130-second generator wrapper, and a 180-second smoke API/engine allowance.
Only the recovery runner selects these overrides; service defaults are unchanged.

The offline-prepared request is
`results/improvement_3/ag5/ag5_1b/recovery_1/approval_request.json`.
It requires fresh explicit approval of at most one countTokens and one
 generateContent call, 3000 input tokens and 1024 requested output tokens, under
the same billing/counting uncertainties. It binds the original artifact hashes.
No new ledger is created in prepare mode. A future approved execution uses the
separate recovery_1 directory; it never resets or restores the original allowance.
The runner is `improvement.improvement_3.tests.gemini_recovery_smoke` (default mode
prepares offline; execution additionally requires --execute --approved and owner
credential/enablement flags). No provider execution is authorized by preparation.

New safe diagnostics retain per-stage HTTP statuses, elapsed times and failure
origin plus a successful preflight count even after generation timeout. They do
not expose headers, error bodies, credentials or exception messages. Actual
unknown generation usage stays null; a preflight count is not billed usage.
See the AG5.1B report for the distinction between the completed evidence engine
trace and the later timed-out service generation.
