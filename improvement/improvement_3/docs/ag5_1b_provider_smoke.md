# AG5.1B real-provider smoke instructions — NOT EXECUTED

AG5.1A validates local transports only. AG5.1 overall remains pending real-provider
validation. These instructions are a preparation checklist, not authorization to
contact Gemini or any other provider. No provider/model/price has been selected.

## Owner decision before any call

Approve the provider/account, actual model/version, endpoint/transport, permitted
retention and text-egress policy, credential variable NAME and verified pricing
configuration. Resolve native response/usage mapping against the chosen provider's
current official documentation during that separately requested task. Do not infer
capabilities or silently use a different model. Provide secrets through owner
environment/secret management, never chat artifacts or the browser.

Approve the exact small authored synthetic question and evidence payloads. For
example, invented garden notes stating that amber flowers need water and sunlight;
these must be visibly labeled fictional and contain no benchmark/private text,
research queries, qrels or personal data. Freeze payload digests, prompt version,
language, response schema, evidence IDs, provider parameters and timeout.

Set the maximum external call count, total input/output tokens and monetary amount
in the selected currency explicitly. No live calls are permitted while any bound
is unset. Proposed limited smoke: at most three calls, no automatic retries; the
owner must set the actual token/spend bounds after choosing a model. Confirm the
provider/account can enforce a spend ceiling or use a conservatively bounded
manual dispatch ledger; the current adapter alone does not enforce a global bill.
Each actual dispatch consumes the call allowance even on timeout, malformed output
or unknown billing. Stop on an unresolved charge or unexpected invocation.

## Bounded execution after separate authorization

1. Use the existing owner resource factory with only approved synthetic evidence.
   Register the concrete provider transport under the existing generator interface;
   do not enable S2/S4 or change research resources/policy. Keep one local worker.
2. Verify missing credentials/disabled server/adapter configuration fails closed
   without dispatch. Verify evidence-only and insufficient-evidence cases locally
   with zero provider calls before starting the approved call ledger.
3. Enable the authorized adapter and server only for the smoke session. Explicitly
   request answer mode. Record remaining allowance before each dispatch. Require
   exact request/context echoes, an admitted citation ID, bounded nonblank answer
   and valid evidence offsets/quote if spans are returned.
4. Validate native usage categories and finish reasons before normalization. Preserve
   measured token usage on rejected output; absence is null. Compute a monetary
   estimate only for a verified matching tariff, recording version/date/currency.
   Reconcile provider usage/invoice evidence where available; do not call estimates
   billed totals or infer that a timeout was free.
5. Exercise provider timeout/error behavior using bounded local fault injection
   first. Actual fault calls, if required, must be included in the authorized count;
   do not induce uncontrolled retries or depend on an external outage. No hard
   cancellation claim follows from an HTTP timeout or a discarded late response.
6. Compare API and saved trace status/usage, valid citations and no raw content in
   durable metadata. Preserve usable evidence on failure and no fabricated answer.
   Check the UI accepts the actual response without redesigning it.
7. Disable real generation after the session and remove the temporary process
   credential reference/value according to owner practice. Do not persist secrets
   or reset machine-wide policies. Report any incomplete/unknown usage explicitly.

## Secret-safe evidence and acceptance

Save only the approved synthetic example, redacted provider/model identity,
prompt/config/artifact hashes, statuses, HTTP class, safe reason codes, request
correlation, elapsed times, call/token ledger and pricing/currency provenance.
Exclude credential values, headers, secret endpoints, exception bodies and private
queries/passages. Synthetic outputs remain labeled; separately identify real
provider-generated outputs from local fixtures.

AG5.1B passes only if the authorized concrete provider path produces a structurally
valid cited answer, safety/no-dispatch cases and failure paths behave as specified,
known/unknown costs reconcile honestly, bounds are respected and artifacts contain
no secrets. Structural citation success is not semantic faithfulness or RQ6 evidence.
Unapproved provider choice/configuration, missing credentials, unknown pricing/
limits or unauthorized data egress blocks dispatch. No AG5.1B call occurs in AG5.1A.
