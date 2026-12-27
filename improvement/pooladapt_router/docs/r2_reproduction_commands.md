# Exact R2 reproduction commands

Working directory: `D:\NAM 4\pooladapt`. Existing interpreter `.task-report-env/Scripts/python.exe` appends existing `.venv/Lib/site-packages`; no installation. Source/configuration hashes and package versions are in the output manifests. Default output is `results/pooladapt_router/r2`; all stages reject unsafe overwrites. For reproduction use a fresh directory with `--output-dir results/pooladapt_router/r2_reproduction_01` on every runner command.

The original campaign's pre-R2 snapshot was saved before new source changes. A fresh reproduction requires its own read-only preservation snapshot, without claiming that newly added R2 code existed before the original campaign:

```powershell
$r2Snapshot = @'
import json
from improvement.pooladapt_router.src.io import ROOT,BASE,OUT,snapshot,digest
destination=ROOT/'results/pooladapt_router/r2_reproduction_01/shared'
destination.mkdir(parents=True,exist_ok=True)
path=destination/'workspace_before.json'
assert not path.exists()
state=snapshot()
state['r1_output_hashes']={str(p.relative_to(ROOT)):digest(p) for p in OUT.rglob('*') if p.is_file()}
frozen=json.loads((OUT/'protocol_freeze.json').read_text())
state['existing_router_source_hashes']={name:sha for name,sha in frozen['source_hashes'].items() if name.startswith('improvement/pooladapt_router/')}
path.write_text(json.dumps(state,indent=2),encoding='utf-8')
'@
.task-report-env/Scripts/python.exe -B -c $r2Snapshot
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/scripts/run_r2.py --stage prepare --output-dir results/pooladapt_router/r2_reproduction_01
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/scripts/run_r2.py --stage test --output-dir results/pooladapt_router/r2_reproduction_01
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/scripts/run_r2.py --stage train --output-dir results/pooladapt_router/r2_reproduction_01
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/scripts/run_r2.py --stage analyze --output-dir results/pooladapt_router/r2_reproduction_01
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/scripts/run_r2.py --stage verify --output-dir results/pooladapt_router/r2_reproduction_01
```

Original campaign commands use the same five runner stages with the default output and omit `--output-dir`. Do not run the R1 entry point over its historical outputs: its broad source discovery includes newly added R2 files. R2 instead verifies R1's exact frozen source/output set, without altering old guards. Run R1 regression tests through the R2 `test` stage so JUnit output goes to R2. Checkpoints are trusted local research-only artifacts; no final all647 model is trained. Stage `analyze` reads saved OOF predictions and does not refit models. Missing LightGBM remains explicitly blocked unless a future separately frozen campaign changes the environment.
