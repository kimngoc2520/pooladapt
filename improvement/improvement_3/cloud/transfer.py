"""Exact corpus/model allowlist, content-addressed staging and verified upload."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path, PurePosixPath
import shutil
from typing import Any

from ..api.research_resources import file_hash, verified_inputs
from ..resources.scifact_transfer import local_spec

ROOT = Path(__file__).resolve().parents[3]
STAGING = ROOT/'results/improvement_3/ag5/ag5_3b_modal/transfer'
EXTRAS = ('config_sentence_transformers.json', 'special_tokens_map.json')


def safe_target(name: str) -> Path:
    """Accept only explicitly constructed POSIX resource member paths."""
    p = Path(name)
    if PurePosixPath(name).is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
        raise ValueError('TRANSFER_PATH_INVALID')
    return p


def prepare() -> dict[str, Any]:
    """Copy only approved corpus, cache and pinned model files; never infer."""
    if STAGING.exists():
        raise ValueError('TRANSFER_ALREADY_PREPARED_VERIFY_EXISTING')
    entries: dict[str, Path] = {}; specs = []
    for dataset in ('scifact', 'fiqa'):
        spec = local_spec(dataset=dataset)
        if dataset == 'scifact':
            spec = replace(spec, dense_cache=ROOT/'results/improvement_3/ag5/resources/scifact_dense_gpu_v1')
        _, vectors, _ = verified_inputs(spec)
        vectors._mmap.close()
        entries[f'data/{dataset}/corpus.jsonl'] = spec.corpus_path
        for name in ('metadata.json', 'document_ids.json', 'embeddings.npy'):
            entries[f'cache/{dataset}/{name}'] = spec.dense_cache/name
        entry = asdict(spec)
        entry.update(workspace='/resources', corpus_path=f'/resources/data/{dataset}/corpus.jsonl',
                     dense_cache=f'/resources/cache/{dataset}', model_roots=['/resources/models'])
        for kind in ('dense_model', 'ce_model'):
            model = dict(entry[kind]); revision = model['revision']
            original = Path(model['local_snapshot'])
            for name in model['files']:
                entries[f'models/{revision}/{name}'] = original/name
            for name in EXTRAS:
                if (original/name).is_file():
                    entries[f'models/{revision}/{name}'] = original/name
            model['local_snapshot'] = f'/resources/models/{revision}'
            entry[kind] = model
        specs.append(entry)
    STAGING.mkdir(parents=True)
    files = {}
    for name, source in entries.items():
        target = STAGING/safe_target(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = file_hash(source)
        shutil.copyfile(source, target)
        if file_hash(target) != expected:
            raise ValueError('TRANSFER_COPY_HASH_FAILED')
        files[name] = {'bytes': target.stat().st_size, 'sha256': expected}
    config = STAGING/'registration.json'
    config.write_text(json.dumps({'workspace': '/resources', 'corpora': specs}, indent=2)+'\n')
    files['registration.json'] = {'bytes': config.stat().st_size, 'sha256': file_hash(config)}
    manifest = {'format': 'pooladapt-modal-resources-v1', 'status': 'LOCAL_VERIFIED_NOT_UPLOADED',
                'files': files, 'queries_qrels_ce_scores_credentials_included': False,
                'total_bytes': sum(x['bytes'] for x in files.values())}
    (STAGING/'transfer_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


def verify(directory: Path) -> dict[str, Any]:
    """Check exact member set and bytes before upload and inside the container."""
    manifest = json.loads((directory/'transfer_manifest.json').read_text())
    if manifest['format'] != 'pooladapt-modal-resources-v1':
        raise ValueError('TRANSFER_FORMAT_INVALID')
    expected = set(manifest['files']) | {'transfer_manifest.json'}
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()}
    if actual != expected or any(p.is_symlink() for p in directory.rglob('*')):
        raise ValueError('TRANSFER_MEMBER_SET_INVALID')
    for name, item in manifest['files'].items():
        path = directory/safe_target(name)
        if path.stat().st_size != item['bytes'] or file_hash(path) != item['sha256']:
            raise ValueError('TRANSFER_HASH_FAILED')
    return manifest


def upload() -> None:
    """Upload verified allowlist only; billing preflight is mandatory beforehand."""
    from .preflight import require_billing_receipt
    require_billing_receipt()
    import modal
    manifest = verify(STAGING)
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != 'mth1805':
        raise ValueError('MODAL_WORKSPACE_MISMATCH')
    volume = modal.Volume.from_name('pooladapt-resources', environment_name='main', create_if_missing=True)
    with volume.batch_upload(force=False) as batch:
        for name in [*manifest['files'], 'transfer_manifest.json']:
            batch.put_file(str(STAGING/safe_target(name)), '/'+name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'verify', 'upload'))
    args = parser.parse_args()
    if args.action == 'prepare':
        print(json.dumps(prepare(), indent=2))
    elif args.action == 'verify':
        print(json.dumps(verify(STAGING), indent=2))
    else:
        upload()
