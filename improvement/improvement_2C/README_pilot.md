# Bounded utility learning pilot: 2C.3-2C.4

This is a separately frozen TRAIN-only extension. Existing 2C.0-2C.2 files are preserved. Read `docs/2c_training_protocol.md` and `configs/2c_pilot_config.yaml` for fixed methods and decisions. Do not rerun old stages: their loaders include Development VALIDATION artifacts, which this pilot does not evaluate.

Run from `D:\NAM 4\pooladapt-2c`:

```powershell
& 'D:\NAM 4\pooladapt\.task-report-env\Scripts\python.exe' -B improvement/improvement_2C/scripts/run_bounded_pilot.py
```

The runner verifies the freeze, runs nine focused synthetic tests, freezes exact implementation fingerprints, audits feature construction before opening targets, fits four fixed models in five query-grouped folds, then evaluates only TRAIN OOF policies. It refuses a repeated fit if OOF outputs/implementation freeze already exist. No final full-TRAIN refit is performed. All processing uses K=20; Full Rerank is an unmatched 100-pair offline reference.

The owner explicitly approved an isolated installation of LightGBM 4.6.0 in `.pilot-deps/`. Existing NumPy/SciPy/scikit-learn/matplotlib are reused read only from the original workspace's `.venv/Lib/site-packages` through the working `.task-report-env` Python interpreter. No shared package/cache configuration was changed. Version and binary fingerprints are recorded. CPU only, two training threads, no new CE/embedding/LLM inference or Kaggle.

Outputs: `results/improvement_2C/2c_3/` contains freeze records, feature/leakage audits, fold models/preprocessing, OOF predictions, label-free selection decisions, timings and manifest. `2c_4/` contains actual per-query results, matched-budget and ablation CSVs, paired bootstrap/Holm comparisons, sparsity/failure diagnostics, scientific `quality_cost.png`, runtime, decisions, manifest and English/Vietnamese reports.

Selection receives only predicted utility and alignment IDs/ranks, never CE/true utility/qrels. Evaluator loads TRAIN cached scores and TRAIN qrels after decisions. Shared combined CSVs are filtered by TRAIN membership before interpreting values; VALIDATION outcomes are not retained or evaluated. Historical VALIDATION artifacts are checksummed only to prove preservation. No frozen TEST files are opened.

No independent VALIDATION evaluation or integration is authorized here. Any future evaluation requires frozen policy and separate owner authorization. STOP after 2C.4. No commit, push or merge.
