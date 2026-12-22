"""Import only packaged application code in isolation, without models or data."""
from __future__ import annotations

import hashlib
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main() -> None:
    """Detect omissions hidden by imports from the full development checkout."""
    from .modal_app import ROOT, source_files
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/improvement_3/ag5/ag5_3b_modal')
    args = parser.parse_args()
    folder = args.output.resolve()
    if not folder.is_relative_to(ROOT/'results/improvement_3/ag5'):
        raise ValueError('VALIDATION_OUTPUT_OUTSIDE_AG5')
    folder.mkdir(parents=True, exist_ok=True)
    files = source_files(ROOT)
    with tempfile.TemporaryDirectory(dir=folder, prefix='source-import-check-') as temporary:
        stage = Path(temporary).resolve()
        for source in files:
            target = stage/source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        dependencies = [ROOT/'results/improvement_3/ag3/runtime_deps', ROOT/'.venv/Lib/site-packages']
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(stage), *(str(p) for p in dependencies)]))
        code = ('from improvement.improvement_3.api.app import create_app; '
                'from improvement.improvement_3.evaluation.worker import EngineWorker; '
                'from improvement.improvement_3.evaluation.aggregate import aggregate; '
                'from improvement.improvement_3.evaluation.protocol import proposal; '
                'assert proposal()["external_generation"] is False; '
                'from improvement.improvement_3.evaluation.final_protocol import configuration, arms; '
                'from improvement.improvement_3.evaluation.final_analysis import aggregate_final; '
                'assert len(arms(configuration())) == 15; '
                'from improvement.improvement_3.agent.auto import load_policy; '
                'assert load_policy()["source_split"] == "TRAIN"; '
                'from improvement.improvement_3.cloud.runtime import create_cloud_app; '
                'from improvement.improvement_2.cross_domain.scripts.run_cross_domain import hydrate_dense; '
                'from improvement.improvement_3.monitoring.trace import trace_schema; '
                'assert trace_schema("ag3-trace-v1")["properties"]["schema_version"]["const"] == "ag3-trace-v1"; '
                'print("ISOLATED_PACKAGED_IMPORT_PASS")')
        result = subprocess.run([sys.executable, '-B', '-c', code], cwd=stage, env=env,
                                capture_output=True, text=True, timeout=60)
        evidence = {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr,
                    'files': len(files), 'models_loaded': False, 'corpus_loaded': False}
        (folder/'isolated_source_validation_v2.json').write_text(json.dumps(evidence, indent=2)+'\n')
        if result.returncode:
            raise RuntimeError(result.stderr)
    items = {}
    for path in files:
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        items[path.relative_to(ROOT).as_posix()] = {'bytes': path.stat().st_size, 'sha256': digest}
    (folder/'source_manifest_deployment_v3.json').write_text(json.dumps({'files': items, 'isolated_import': 'PASS'}, indent=2)+'\n')
    print('ISOLATED_PACKAGED_IMPORT_PASS', len(files), 'allowlisted files')


if __name__ == '__main__':
    main()
