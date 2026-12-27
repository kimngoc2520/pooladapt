# FiQA Router F1

Isolated preparation and execution for 5,500 FiQA TRAIN queries. No code here changes the R1/R2 research conclusions or the production agent. Local preparation performs no real neural inference and builds no full corpus BM25 index.

The concrete reviewed package, notebook, resource audit and Vietnamese instructions are in `results/pooladapt_router/fiqa/f1/`. Read `FINAL_UPLOAD_README.md` before any external transfer. The current receipt records the owner's explicit seven-day approval, including checkpoint continuation. Its UTC activation and expiration are in `execution_receipt.json`; the runner checks validity on start/resume and at safe query boundaries.

Use `local.py` to select the available project Python dependencies without using the stale `.venv` launcher:

```powershell
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/local.py test
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/local.py package
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/local.py validate-package
```

`package` regenerates this F1 package from the frozen local resources, resets its receipt to pending approval and changes notebook/input identities when sources change. Never rebuild a package mid-campaign. Use the saved exact package for continuation.

`audit` is a one-time cohort extraction and resource audit; it rejects an existing audit rather than overwriting it. `test` uses tiny synthetic fixtures only. `validate-package` streams every packaged member and tests the extracted source closure. `import` reads downloaded research artifacts without rerunning inference or evaluation.
