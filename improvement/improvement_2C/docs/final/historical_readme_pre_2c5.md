# PoolAdapt Improvement 2C

Execute only 2C.0 (protocol/integrity), 2C.1 (signed single-swap labels), and 2C.2 (TRAIN-only feasibility). No training, model loading, inference, TEST access, or 2C.3. Historical 2A/2B decisions remain intact. Improvement 3 is untouched.

Worktree: `D:\NAM 4\pooladapt-2c`, branch `mth/improvement_2C`. Shared artifacts: `D:\NAM 4\pooladapt` (read only). Because that branch was already checked out in the original workspace, this worktree was created with `git worktree add --force`; both checkouts remain on the same branch. No commit, push, merge or checkout switch was performed. Do not commit concurrently from the two checkouts.

## Reproduce

Run from the 2C worktree with the existing shared report Python environment. The original `.venv` launcher is broken; no environment was repaired, copied or installed. `-B` prevents bytecode writes. Scripts prepend the new worktree and assert imported project source locations. Only standard-library Python plus optional existing psutil telemetry is needed.

```powershell
$python2c = 'D:\NAM 4\pooladapt\.task-report-env\Scripts\python.exe'
& $python2c -B -m unittest discover -s improvement/improvement_2C/tests -v
& $python2c -B improvement/improvement_2C/scripts/verify_artifacts.py
& $python2c -B improvement/improvement_2C/scripts/build_utility_labels.py
& $python2c -B improvement/improvement_2C/scripts/analyze_feasibility.py
```

The JSON-compatible YAML config is parsed without installing PyYAML. Scripts write only `results/improvement_2C/`. Repeating a stage refreshes its outputs deterministically; the freeze file rejects protocol/config changes. Verify and label stages read explicitly named Development artifacts; analysis reads only TRAIN labels/audits and whitelisted pre-CE features. Original rankings/qrels are never regenerated. No large artifact copies or cache symlinks were added.

## Artifacts

- `docs/2c_research_protocol.md` and `configs/2c_config.yaml`: protocol fixed before utility outcomes, including the proposed 0.005 threshold and minimum support convention.
- `results/improvement_2C/2c_0/`: protocol freeze, artifact verification, input/provenance hashes and stage manifest.
- `results/improvement_2C/2c_1/train/` and `validation/`: 51,760/12,960 CSV labels, separate top-10 audits, validation reports and manifests. Root validation and label manifests contain counts/integrity only.
- `results/improvement_2C/2c_2/`: TRAIN distribution, per-query oracle headroom, supervision and feature diagnostics, decision, report, English/Vietnamese summaries, runtime and manifest.

The final screen is `GO_FOR_BOUNDED_TRAINING_PILOT`: TRAIN restricted oracle mean gain 0.019288456, paired 95% CI [0.012195212, 0.026993983], with 37/647 positive-opportunity queries (frozen minimum 33). This is exploratory proxy headroom under incomplete qrels, not evidence of learnability or model quality. The CE cache remains OBSERVED_ONLY. No VALIDATION utility outcome enters the screen. Stop after 2C.2.

All result paths above are relative to the 2C worktree. They may be ignored by inherited repository Git rules; files exist locally and no staging or commits are performed.
