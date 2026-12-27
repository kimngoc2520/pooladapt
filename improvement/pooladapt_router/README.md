# PoolAdapt Router — Phase R1

Isolated, TRAIN-only counterfactual replay and Oracle feasibility. No model inference, training, shared-code changes or service integration. Configuration is JSON-compatible YAML. See `docs/` for definitions and adaptations. Outputs live in `results/pooladapt_router/r1/`, with bilingual reports, resource/feature inventories, protocol freeze, raw matrices, paired bootstrap results and seven PNG/PDF figures.

Run from `D:\NAM 4\pooladapt` in PowerShell:

```powershell
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/scripts/run_r1.py --stage audit
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/scripts/run_tests.py
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/scripts/run_r1.py --stage freeze
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/scripts/run_r1.py --stage run
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/scripts/run_r1.py --stage verify
```

The existing `.venv` launcher points to a removed interpreter. Entry points use the working `.task-report-env` interpreter and append the existing `.venv/Lib/site-packages` numerical packages, without installation. Versions are saved in manifest.json. Single-thread CPU; no model libraries are imported for inference. The historical `cs1_analysis` module import supplies ranking only and has no inference side effects.

Do not rerun over the original outputs. For numerical reproduction, append `--output-dir results/pooladapt_router/r1_reproduction_01` to each `run_r1.py` command, retaining the same frozen source/input files. Stages reject existing audits/freezes/outcomes. Tests use synthetic inputs only and save JUnit results into the selected output directory via `run_tests.py --output-dir ...`. The verification stage checks frozen source/input hashes, all output hashes, TRAIN action counts and preservation of pre-existing source changes and Git state. Selection timings vary; selected IDs and quality/reward outcomes should reproduce.

The selected-ID file records all selections before CE/qrels are opened. Candidate policies accept immutable pre-CE objects, never labels or scores. Historical CE provenance remains OBSERVED_ONLY. Imported document embeddings are verified under their own pinned contract, without asserting equivalence to historical retrieval. The mixed TRAIN/TEST query-text file is never opened. Full100 remains a reference. R1 ends with a recommendation only; R2 is not executed.
