# AG5.5 approved full-cohort execution-scope amendment v1

Owner explicitly authorized the entire remaining verified300-query SciFact
cohort using free Kaggle GPU quota, replacing repeated30-query approvals.
Session01 is verified complete for30 queries/900 measured trials. Its records
are retained; only270 queries/8100 measured trials remain dispatchable.

The immutable original research protocol/source/input/cohort identities remain
unchanged. All experimental policies, threshold,15 arms, per-trial caps,
120s engine deadline,10-query/1200s runner segments, ranking/cache semantics,
metrics and statistical procedures remain frozen. No FiQA, training, policy
tuning, external generation, local qrel evaluation or Modal deployment is added.

The approved execution controller is version `ag55-kaggle-full-cohort-v1`.
One receipt covers all remaining batches3–29, automatic clean continuation of
undispatched keys, and clean checkpoint resume without manual batch approvals.
The operational safety reservation is10800 cumulative controller seconds,
including initialization, with a24h launch/clean-resume authorization window.
Unknown dispatches are never retried, and original baseline ledger hashes must
remain exact. A separate controller SHA and amendment SHA are bound to the
receipt; the original3-batch session validator and its historical receipts are
preserved rather than misused or bypassed.

The full-cohort notebook reuses existing resource/private-query Datasets. Only a
small standalone controller and byte-identical `.bin` checkpoint transport are
added. Actual session01 runtime504.513s projects approximately4493s remaining
(74.9min), subject to query/hardware variability. Cash estimate$0 conditional on
free quota; no paid fallback or inferred billed cost. Kaggle timings are not
Modal production latency or retrieval quality evidence.

Current approved receipt, complete file list, source/checkpoint/receipt hashes,
verification evidence and Run All/resume instructions:
`results/improvement_3/ag5/ag5_5_kaggle/full_cohort_v1/README.md`.
Machine execution amendment:
`results/improvement_3/ag5/ag5_5_kaggle/full_cohort_v1/inputs/full_cohort_execution_amendment_v1.json`.
This supersedes the earlier orchestration limits only. No new research phase is
introduced and no new cloud work was launched while preparing the continuation.
