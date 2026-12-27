"""Local corpus-only packaging and transactional verification/import; no inference."""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from ..api.research_resources import (ResearchSpec, checked_path, corpus_only,
    verified_inputs, verify_model)
from . import scifact_portable as portable

WORKSPACE = Path(__file__).resolve().parents[3]
CONFIG = Path('results/improvement_3/ag5/ag5_3a/resource_registration.json')
RUNTIME_EXTRAS = ('config_sentence_transformers.json', 'special_tokens_map.json')


def local_spec(workspace: Path = WORKSPACE, dataset: str = 'scifact') -> ResearchSpec:
    """Read the existing declaration without changing registration/readiness."""
    config = portable.read_json(workspace / CONFIG)
    if Path(config['workspace']).resolve() != workspace.resolve():
        raise ValueError('WRONG_WORKSPACE')
    entry = next(x for x in config['corpora'] if x['dataset'] == dataset)
    return ResearchSpec(workspace=workspace, **{**entry,
        'corpus_path': Path(entry['corpus_path']),
        'dense_cache': Path(entry['dense_cache']) if entry['dense_cache'] else None,
        'model_roots': tuple(Path(p) for p in entry['model_roots'])})


def input_manifest(spec: ResearchSpec, extras: dict[str, str]) -> tuple[dict[str, Any], dict[str, Path]]:
    """Create an exact allowlist: corpus, encoder code and dense model only."""
    if spec.dataset != 'scifact' or spec.dimension != 384:
        raise ValueError('SCIFACT_ONLY')
    info, ids, _ = corpus_only(spec.corpus_path)
    if (info['sha256'] != spec.corpus_sha256 or info['document_order_sha256'] != spec.document_order_sha256
            or len(ids) != spec.documents):
        raise ValueError('CORPUS_IDENTITY')
    verify_model(spec.dense_model, spec.model_roots)
    model = spec.dense_model
    if set(extras) != set(RUNTIME_EXTRAS):
        raise ValueError('MODEL_RUNTIME_EXTRAS_REQUIRED')
    runtime = {**model['files'], **extras}
    sources = {'corpus.jsonl': spec.corpus_path, 'scifact_portable.py': Path(portable.__file__)}
    for name, sha in runtime.items():
        path = checked_path(Path(model['local_snapshot']) / name, spec.model_roots)
        if portable.digest(path) != sha:
            raise ValueError('MODEL_RUNTIME_IDENTITY')
        sources[f"model/{model['revision']}/{name}"] = path
    contract = {'dataset': 'scifact', 'corpus_sha256': spec.corpus_sha256,
        'document_order_sha256': spec.document_order_sha256, 'rows': spec.documents,
        'model': {'model_id': model['model_id'], 'local_snapshot_directory_revision': model['revision'],
                  'files': model['files']}, 'max_seq_length': 256, 'dtype': 'float32',
        'text_construction': portable.TEXT, 'normalization': portable.NORMALIZATION}
    manifest = {'format': 'pooladapt-scifact-input-v1', 'contract': contract,
        'model': {'model_id': model['model_id'], 'revision': model['revision']},
        'runtime_model_files': runtime,
        'files': {name: {'bytes': path.stat().st_size, 'sha256': portable.digest(path)} for name, path in sources.items()}}
    return manifest, sources


def notebook(bundle_sha256: str, manifest_sha256: str) -> dict[str, Any]:
    """Generate a real notebook with trusted upload hashes and no installation cell."""
    setup = f'''from pathlib import Path
import hashlib, zipfile, sys, json, os
EXPECTED_BUNDLE_SHA256 = {bundle_sha256!r}
EXPECTED_MANIFEST_SHA256 = {manifest_sha256!r}
# Attach exactly one private input Dataset containing scifact_inputs.zip.
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()
matches = list(Path('/kaggle/input').rglob('scifact_inputs.zip'))
assert len(matches) <= 1, 'Attach exactly one prepared input Dataset'
if matches:
    archive = matches[0]
    assert sha(archive) == EXPECTED_BUNDLE_SHA256, 'Wrong/corrupt upload'
    with zipfile.ZipFile(archive) as z:
        raw = z.read('input_manifest.json')
        assert hashlib.sha256(raw).hexdigest() == EXPECTED_MANIFEST_SHA256
        manifest = json.loads(raw)
        source = z.read('scifact_portable.py')
else:
    # Kaggle may extract uploaded ZIPs into the read-only Dataset directory.
    candidates = [p for p in Path('/kaggle/input').rglob('input_manifest.json')
                  if p.stat().st_size < 2 * 1024**2 and sha(p) == EXPECTED_MANIFEST_SHA256]
    assert len(candidates) == 1, 'Prepared ZIP or its exact extracted payload required'
    package = candidates[0].parent
    manifest = json.loads(candidates[0].read_text())
    source = (package / 'scifact_portable.py').read_bytes()
assert len(source) < 128 * 1024
assert hashlib.sha256(source).hexdigest() == manifest['files']['scifact_portable.py']['sha256']
bootstrap = Path('/kaggle/working/scifact_job_code')
assert not bootstrap.exists(), 'Use a fresh session; no automatic retry'
bootstrap.mkdir()
(bootstrap / 'scifact_portable.py').write_bytes(source)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(bootstrap))
import scifact_portable as job
if matches:
    package = Path('/kaggle/working/scifact_job_inputs')
    job.unpack_bundle(archive, package)
assert job.digest(package / 'input_manifest.json') == EXPECTED_MANIFEST_SHA256
print('Verified corpus-only input bundle; no inference yet')'''
    run = '''# MANUAL: enable a GPU accelerator before running this cell.
# This makes exactly one job invocation, requires CUDA and has no CPU fallback.
output = job.generate(package, Path('/kaggle/working/scifact_dense_gpu'), batch=32)
print(output)
print('SHA256:', job.digest(output))
print((output.with_suffix('.sha256.json')).read_text())'''
    return {'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                     'language_info': {'name': 'python'}, 'accelerator': 'GPU'},
        'cells': [
            {'cell_type': 'markdown', 'metadata': {}, 'id': 'scope', 'source': [
                '# PoolAdapt AG5.3B SciFact GPU cache\n',
                'Private corpus-only inputs. Internet OFF. No pip/model downloads. No TEST, queries, qrels, CE or LLM.\n',
                'Enable GPU manually. Requires installed numpy, torch, sentence-transformers, transformers, tokenizers and psutil.\n',
                'If a dependency/GPU is unavailable, stop; do not switch model or device.\n',
                'Do not rerun a failed job automatically. Preserve its partial directory.\n',
                'Download scifact_dense_gpu.zip and its .sha256.json; record printed SHA256. CPU/GPU bitwise equivalence is not claimed.']},
            *[{'cell_type': 'code', 'metadata': {}, 'id': name, 'execution_count': None,
               'outputs': [], 'source': code.splitlines(keepends=True)} for name, code in [('verify-input', setup), ('encode-gpu', run)]]]}


def prepare(destination: Path, *, workspace: Path = WORKSPACE) -> dict[str, Any]:
    """Package reviewed sources by stream; never include CE, FiQA or credentials."""
    destination = checked_path(destination, (workspace / 'results/improvement_3/ag5',))
    if destination.exists():
        raise ValueError('PACKAGE_DESTINATION_EXISTS')
    spec = local_spec(workspace)
    # Reuse the already verified runtime-extra identities from the completed audit.
    audit = portable.read_json(workspace / 'results/improvement_3/ag5/ag5_3b_audit/verified_resources.json')
    recorded = {x['path']: x['sha256'] for x in audit['qga_metadata']['dense_snapshot']['files']}
    manifest, sources = input_manifest(spec, {name: recorded[name] for name in RUNTIME_EXTRAS})
    destination.mkdir(parents=True)
    portable.write_json(destination / 'input_manifest.json', manifest)
    archive = destination / 'scifact_inputs.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name, source in sources.items():
            z.write(source, name)
        z.write(destination / 'input_manifest.json', 'input_manifest.json')
    # Verify streamed ZIP members, without creating another copy of model weights.
    with zipfile.ZipFile(archive) as z:
        for name, expected in manifest['files'].items():
            h = __import__('hashlib').sha256()
            with z.open(name) as f:
                for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
            if h.hexdigest() != expected['sha256']:
                raise ValueError('PACKAGE_POSTWRITE_CHECKSUM')
    sha = portable.digest(archive)
    portable.write_json(destination / 'scifact_kaggle.ipynb', notebook(sha, portable.digest(destination / 'input_manifest.json')))
    receipt = {'status': 'PREPARED_NOT_EXECUTED', 'input_zip': str(archive), 'bytes': archive.stat().st_size,
               'sha256': sha, 'input_manifest_sha256': portable.digest(destination / 'input_manifest.json'),
               'files': list(manifest['files']), 'local_inference_calls': 0, 'bm25_builds': 0}
    portable.write_json(destination / 'package_receipt.json', receipt)
    return receipt


def import_cache(archive: Path, trusted_manifest: Path, destination: Path, *,
                 expected_archive_sha256: str, workspace: Path = WORKSPACE) -> dict[str, Any]:
    """Validate in owned staging; install atomically, no repair/activation/inference."""
    spec = local_spec(workspace)
    destination = checked_path(destination, (workspace / 'results/improvement_3/ag5/resources',))
    if destination.exists():
        raise ValueError('CACHE_DESTINATION_EXISTS')
    trusted_manifest = checked_path(trusted_manifest, (workspace / 'results/improvement_3/ag5',))
    expected_input = portable.read_json(trusted_manifest)
    extras = {name: expected_input['runtime_model_files'][name] for name in RUNTIME_EXTRAS
              if name in expected_input['runtime_model_files']}
    current_input, _ = input_manifest(spec, extras)
    if current_input != expected_input:
        raise ValueError('TRUSTED_INPUT_NO_LONGER_MATCHES_LOCAL_APPROVAL')
    if portable.digest(archive) != expected_archive_sha256:
        raise ValueError('EXPORT_ZIP_CHECKSUM')
    expected_names = {'cache/' + name for name in portable.OUTPUT_FILES}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.scifact-import-', dir=destination.parent) as temporary:
        staging = Path(temporary) / 'cache'
        staging.mkdir()
        with zipfile.ZipFile(archive) as z:
            if len(z.namelist()) != 4 or set(z.namelist()) != expected_names:
                raise ValueError('EXPORT_MEMBERS_INVALID')
            for name in portable.OUTPUT_FILES:
                info = z.getinfo('cache/' + name)
                maximum = spec.documents * 384 * 4 + 4096 if name == 'embeddings.npy' else 2 * 1024 * 1024
                if info.file_size > maximum or (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError('EXPORT_SIZE_OR_SYMLINK')
                with z.open(info) as src, (staging / name).open('xb') as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
        execution = portable.read_json(staging / 'resource_manifest.json')
        if (execution.get('format') != 'pooladapt-scifact-output-v1' or execution.get('status') != 'COMPLETE'
                or execution.get('contract') != expected_input['contract']
                or execution.get('input_manifest_sha256') != portable.digest(trusted_manifest)
                or execution.get('runner_sha256') != current_input['files']['scifact_portable.py']['sha256']
                or execution.get('hardware', {}).get('device') != 'cuda'
                or execution.get('fixture_backend') is not False):
            raise ValueError('EXPORT_PROVENANCE_OR_GPU_INVALID')
        for key in ('encoding_seconds', 'total_job_seconds_before_export'):
            value = execution.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError('EXPORT_LATENCY_INVALID')
        if (execution['total_job_seconds_before_export'] < execution['encoding_seconds']
                or not execution['hardware'].get('gpu')
                or execution.get('cpu_gpu_bitwise_equivalence') != 'NOT_VERIFIED'
                or not all(isinstance(execution.get('packages', {}).get(name), str) for name in
                           ('numpy', 'torch', 'sentence-transformers', 'transformers', 'tokenizers'))):
            raise ValueError('EXPORT_EXECUTION_METADATA_INVALID')
        for name in portable.CACHE_FILES:
            actual = {'bytes': (staging / name).stat().st_size, 'sha256': portable.digest(staging / name)}
            if execution.get('files', {}).get(name) != actual:
                raise ValueError('EXPORT_ARTIFACT_CHECKSUM')
        info, ids, _ = corpus_only(spec.corpus_path)
        portable.validate_cache(staging, current_input['contract'], ids)
        candidate = dataclasses.replace(spec, dense_cache=staging)
        _, vectors, _ = verified_inputs(candidate)
        del vectors  # release Windows mmap before rename
        receipt = {'status': 'VERIFIED_IMPORTED_NOT_OPERATIONAL', 'cache_path': str(destination),
                   'archive_sha256': expected_archive_sha256, 'corpus_sha256': info['sha256'],
                   'document_order_sha256': info['document_order_sha256'], 'documents': spec.documents,
                   'factory_verification': 'PASS', 'cpu_gpu_bitwise_equivalence': 'NOT_VERIFIED',
                   'registered': False, 'initialized': False, 'operational': False}
        portable.write_json(staging / 'import_receipt.json', receipt)
        # os.rename refuses an existing destination on Windows; explicit check elsewhere.
        if destination.exists():
            raise ValueError('CACHE_DESTINATION_EXISTS')
        os.rename(staging, destination)
    return receipt


def main() -> None:
    """Expose packaging and checksum-required import, never generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    pack = sub.add_parser('prepare')
    pack.add_argument('--output', type=Path, required=True)
    imp = sub.add_parser('import')
    imp.add_argument('--archive', type=Path, required=True)
    imp.add_argument('--input-manifest', type=Path, required=True)
    imp.add_argument('--expected-sha256', required=True, help='SHA256 recorded from the completed Kaggle cell')
    imp.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    result = (prepare(args.output) if args.action == 'prepare' else import_cache(args.archive, args.input_manifest,
        args.destination, expected_archive_sha256=args.expected_sha256))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
