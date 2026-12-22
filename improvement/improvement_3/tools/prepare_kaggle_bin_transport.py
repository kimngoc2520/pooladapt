"""Adapt notebook transport only; keep approved ZIP and benchmark bytes intact."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from ..kaggle.portable import read, sha, write

TRANSPORT_VERSION = 'ag55-kaggle-private-bin-v1'
ORIGINAL_PRIVATE_SHA = 'af5f24b53bd5a708233d0ef0404fcb8fddb30192490cb00cc994ad006126ee9e'
ORIGINAL_NOTEBOOK_SHA = 'e22f6f490e4a93af8cbe6b641a8939c06f2c21856fd5f4a87f0b52ce02037a12'


def binary_copy(original: Path, destination: Path, expected: str) -> None:
    """Copy unchanged ZIP bytes under another extension; never reserialize it."""
    if sha(original) != expected:
        raise ValueError('ORIGINAL_PRIVATE_ARCHIVE_SHA256_MISMATCH')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with original.open('rb') as source, destination.open('xb') as target:
        shutil.copyfileobj(source, target, 1024 * 1024)
    if destination.stat().st_size != original.stat().st_size or sha(destination) != expected:
        raise ValueError('BINARY_COPY_SHA256_MISMATCH')


def transport_notebook(original: dict[str, Any], private_sha: str) -> dict[str, Any]:
    """Change discovery and archive verification, retaining all original gates."""
    if len(private_sha) != 64 or any(c not in '0123456789abcdef' for c in private_sha):
        raise ValueError('PRIVATE_ARCHIVE_SHA256_REQUIRED')
    result = copy.deepcopy(original)
    cells = [c for c in result['cells'] if c['id'] == 'execute-authorized-session']
    if len(cells) != 1:
        raise ValueError('EXPECTED_EXECUTION_CELL_REQUIRED')
    cell = cells[0]
    before = "queries=list(Path('/kaggle/input').rglob('scifact_private_queries.zip'))"
    source = ''.join(cell['source'])
    if source.count(before) != 1:
        raise ValueError('ORIGINAL_TRANSPORT_SOURCE_MISMATCH')
    source = source.replace(before,
        "queries=(list(Path('/kaggle/input').rglob('scifact_private_queries.bin'))\n"
        "    +list(Path('/kaggle/input').rglob('scifact_private_queries.zip')))")
    gate = "receipt=portable.read(receipts[0]);portable.approval(receipt,manifest,'gpu_session')\n"
    if source.count(gate) != 1:
        raise ValueError('ORIGINAL_AUTHORIZATION_GATE_REQUIRED')
    source = source.replace(gate, gate +
        f"EXPECTED_PRIVATE_ARCHIVE={private_sha!r}\n"
        f"assert receipt.get('notebook_transport_version')=={TRANSPORT_VERSION!r},'Transport receipt binding mismatch'\n"
        "assert receipt.get('private_archive_sha256')==EXPECTED_PRIVATE_ARCHIVE,'Private archive receipt binding mismatch'\n"
        "assert sha(queries[0])==EXPECTED_PRIVATE_ARCHIVE,'Original private ZIP SHA256 mismatch'\n")
    cell['source'] = source.splitlines(keepends=True)
    result['cells'][0]['source'].append(
        'Transport v1: attach the byte-identical scifact_private_queries.bin; loose cases are not accepted.\n')
    result['metadata']['pooladapt_transport'] = dict(version=TRANSPORT_VERSION,
        private_archive_sha256=private_sha,resource_input_manifest_unchanged=True,
        fresh_gpu_session_approval_required=True)
    for c in result['cells']:
        if c['cell_type'] == 'code':
            if c['outputs'] or c['execution_count'] is not None:
                raise ValueError('UNEXECUTED_NOTEBOOK_REQUIRED')
            compile(''.join(c['source']), '<transport-notebook>', 'exec')
    return result


def prepare(output: Path) -> dict[str, Any]:
    """Create additive transport artifacts without touching the frozen bundle."""
    root = Path(__file__).resolve().parents[3]
    base = root / 'results/improvement_3/ag5/ag5_5_kaggle'
    bundle, prior = base / 'package_v2', base / 'authorized_kaggle_v1'
    source = base / 'private_queries_v1/scifact_private_queries.zip'
    original_nb = prior / 'ag5_5_scifact_kaggle.ipynb'
    if output.exists():
        raise ValueError('TRANSPORT_OUTPUT_EXISTS')
    if sha(original_nb) != ORIGINAL_NOTEBOOK_SHA:
        raise ValueError('ORIGINAL_NOTEBOOK_SHA256_MISMATCH')
    m = read(bundle / 'input_manifest.json')
    if sha(bundle / 'input_manifest.json') != '794b086aa9f8a38de1c817f74fc8019877361adba958dc0d342fb35fb728cf28':
        raise ValueError('ORIGINAL_RESOURCE_MANIFEST_CHANGED')
    output.mkdir(parents=True)
    binary = output / 'scifact_private_queries.bin'
    binary_copy(source, binary, ORIGINAL_PRIVATE_SHA)
    notebook = output / 'ag5_5_scifact_kaggle_bin.ipynb'
    write(notebook, transport_notebook(read(original_nb), ORIGINAL_PRIVATE_SHA))
    session = read(prior / 'gpu_session_01.receipt.draft.json')
    if session['approved'] or session['kaggle_gpu_execution_authorized']:
        raise ValueError('UNAPPROVED_SESSION_TEMPLATE_REQUIRED')
    session.update(notebook_transport_version=TRANSPORT_VERSION,
        notebook_sha256=sha(notebook), notebook_filename=notebook.name,
        private_archive_sha256=ORIGINAL_PRIVATE_SHA,
        private_archive_filename=binary.name,
        resource_dataset='maithuhuong/pooladapt-scifact-resources',
        resource_mount_reported_by_owner='/kaggle/input/datasets/maithuhuong/pooladapt-scifact-resources/',
        resource_mount_remotely_verified=False,
        gpu_execution_authorized=False,
        authorization_status='OWNER_REVIEW_REQUIRED_TRANSPORT_CORRECTED_NO_GPU_EXECUTION_AUTHORIZED')
    receipt = output / 'gpu_session_01.receipt.draft.json'
    write(receipt, session)
    manifest = dict(format='ag55-kaggle-transport-only-v1', version=TRANSPORT_VERSION,
        status='PREPARED_GPU_EXECUTION_NOT_AUTHORIZED',
        resource_dataset_unchanged=True, resource_dataset_remotely_verified=False,
        resource_verification='Unchanged verify-input cell checks manifest SHA and every extracted member before use.',
        original_resource_archive_sha256='274182d653e9c4e4e775a01f9be6178ee6d4d857620a3ea73c7792ef74573646',
        original_notebook_sha256=ORIGINAL_NOTEBOOK_SHA, notebook_sha256=sha(notebook),
        original_private_zip_sha256=ORIGINAL_PRIVATE_SHA, binary_sha256=sha(binary),
        byte_identical_private_zip=True, zip_regenerated=False,
        private_cases_sha256=session['cases_sha256'],
        input_manifest_sha256=sha(bundle / 'input_manifest.json'),
        **{k: m[k] for k in ('protocol_sha256', 'amendment_sha256', 'cohort_manifest_sha256', 'source_identity')},
        files={p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in (binary, notebook, receipt)},
        gpu_session_approved=False, local_qrels_evaluation_authorized=False,
        modal_deployment_authorized=False, research_changes=False)
    write(output / 'transport_manifest.json', manifest)
    return dict(status=manifest['status'], output=str(output), binary_sha256=sha(binary),
        notebook_sha256=sha(notebook), receipt_sha256=sha(receipt))


def main() -> None:
    """Prepare the transport correction locally without any inference or uploads."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.output), indent=2))


if __name__ == '__main__':
    main()
