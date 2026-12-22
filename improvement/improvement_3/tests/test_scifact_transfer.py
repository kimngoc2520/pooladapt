"""Authored GPU-output fixtures only: no real model, BM25 construction or network."""
from __future__ import annotations

import dataclasses
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ..api.research_resources import verified_inputs
from ..resources import scifact_portable as job
from ..resources import scifact_transfer as transfer
from ..resources.bm25_owner import prepare_owner
from .test_research_resources import fixture


def inputs(tmp_path, monkeypatch):
    spec, _, _ = fixture(tmp_path)
    extras = {}
    for name in transfer.RUNTIME_EXTRAS:
        path = Path(spec.dense_model['local_snapshot']) / name
        path.write_text('{}')
        extras[name] = job.digest(path)
    manifest, sources = transfer.input_manifest(spec, extras)
    package = tmp_path / 'results/improvement_3/ag5/package'
    package.mkdir(parents=True)
    for name, source in sources.items():
        target = package / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    job.write_json(package / 'input_manifest.json', manifest)
    config = tmp_path / transfer.CONFIG
    config.parent.mkdir(parents=True, exist_ok=True)
    entry = dataclasses.asdict(spec)
    entry.pop('workspace')
    config.write_text(json.dumps({'workspace': str(tmp_path), 'corpora': [entry]}, default=str))
    monkeypatch.setattr(job, 'offline', lambda: None)  # outer test runner blocks network
    monkeypatch.setattr(job.importlib.metadata, 'version', lambda _: 'fixture')
    return spec, package, manifest


class FakeGPU:
    """Authored vectors/hardware, explicitly marked fixture_backend in output."""
    calls = []
    def __init__(self, path):
        self.path = path
    def encode(self, texts, batch):
        self.calls.extend(texts)
        result = np.zeros((len(texts), 384), dtype=np.float32)
        result[:, 0] = 1
        return result
    def sync(self):
        pass
    def hardware(self):
        return {'device': 'cuda', 'gpu': 'AUTHORED_FIXTURE_NO_GPU'}


def gpu_export(tmp_path, monkeypatch):
    spec, package, manifest = inputs(tmp_path, monkeypatch)
    FakeGPU.calls = []
    archive = job.generate(package, tmp_path / 'output', backend_factory=FakeGPU)
    return spec, package, manifest, archive


def rewrite(archive, edit):
    with zipfile.ZipFile(archive) as z:
        contents = {n: z.read(n) for n in z.namelist()}
    edit(contents)
    archive.unlink()
    with zipfile.ZipFile(archive, 'w') as z:
        for n, b in contents.items():
            z.writestr(n, b)


def simulated_gpu_receipt(contents):
    """Test the importer with simulated remote metadata; never real research data."""
    m = json.loads(contents['cache/resource_manifest.json'])
    m['fixture_backend'] = False
    contents['cache/resource_manifest.json'] = json.dumps(m).encode()


def destination(tmp_path):
    return tmp_path / 'results/improvement_3/ag5/resources/imported'


def test_corpus_only_preprocessing_export_and_ag53a_factory(tmp_path, monkeypatch):
    spec, package, manifest, archive = gpu_export(tmp_path, monkeypatch)
    assert FakeGPU.calls == ['Invented Amber flowers need water.', 'Invented ']
    output = tmp_path / 'output'
    job.validate_cache(output, manifest['contract'], ['n0', 'n1'])
    _, vectors, _ = verified_inputs(dataclasses.replace(spec, dense_cache=output))
    assert vectors.dtype == np.float32 and not vectors.flags.writeable
    del vectors
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == {'cache/' + n for n in job.OUTPUT_FILES}
    assert job.read_json(output / 'resource_manifest.json')['fixture_backend']


def test_import_atomically_and_preserve_existing_registration(tmp_path, monkeypatch):
    spec, package, _, archive = gpu_export(tmp_path, monkeypatch)
    original_config = (tmp_path / transfer.CONFIG).read_bytes()
    rewrite(archive, simulated_gpu_receipt)
    result = transfer.import_cache(archive, package / 'input_manifest.json', destination(tmp_path),
        expected_archive_sha256=job.digest(archive), workspace=tmp_path)
    assert result['factory_verification'] == 'PASS' and not result['operational']
    assert (tmp_path / transfer.CONFIG).read_bytes() == original_config
    assert not list(destination(tmp_path).parent.glob('.scifact-import-*'))
    with pytest.raises(ValueError, match='DESTINATION_EXISTS'):
        transfer.import_cache(archive, package / 'input_manifest.json', destination(tmp_path),
            expected_archive_sha256=job.digest(archive), workspace=tmp_path)


@pytest.mark.parametrize('change', ['fixture', 'gpu', 'contract', 'input_identity', 'code', 'checksum',
                                   'ids', 'nan', 'norm', 'dtype', 'shape', 'latency', 'revision',
                                   'duplicate', 'traversal', 'oversize', 'partial'])
def test_fail_closed_import(tmp_path, monkeypatch, change):
    _, package, _, archive = gpu_export(tmp_path, monkeypatch)
    def edit(contents):
        simulated_gpu_receipt(contents)
        m = json.loads(contents['cache/resource_manifest.json'])
        if change == 'fixture': m['fixture_backend'] = True
        if change == 'gpu': m['hardware']['device'] = 'cpu'
        if change == 'contract': m['contract']['max_seq_length'] = 512
        if change == 'input_identity': m['input_manifest_sha256'] = 'bad'
        if change == 'code': m['runner_sha256'] = 'bad'
        if change == 'latency': m['encoding_seconds'] = -1
        if change == 'revision': m['contract']['model']['local_snapshot_directory_revision'] = 'wrong'
        if change == 'checksum': m['files']['embeddings.npy']['sha256'] = 'bad'
        if change == 'partial':
            metadata = json.loads(contents['cache/metadata.json'])
            metadata['status'] = 'INCOMPLETE'
            contents['cache/metadata.json'] = json.dumps(metadata).encode()
        if change == 'ids': contents['cache/document_ids.json'] = b'["n1", "n0"]'
        if change in ('nan', 'norm', 'dtype', 'shape'):
            import io
            values = np.zeros((2, 384), dtype=np.float32)
            values[:, 0] = 1
            if change == 'nan': values[:, 0] = np.nan
            if change == 'norm': values[:, 0] = 2
            if change == 'dtype': values = values.astype(np.float64)
            if change == 'shape': values = values[:, :383]
            b = io.BytesIO(); np.save(b, values)
            contents['cache/embeddings.npy'] = b.getvalue()
        if change in ('nan', 'norm', 'dtype', 'shape', 'ids', 'partial'):
            # Recompute outer hashes to reach inner structural validation.
            import hashlib
            metadata = json.loads(contents['cache/metadata.json'])
            metadata['embedding_sha256'] = hashlib.sha256(contents['cache/embeddings.npy']).hexdigest()
            metadata['document_ids_sha256'] = hashlib.sha256(contents['cache/document_ids.json']).hexdigest()
            contents['cache/metadata.json'] = json.dumps(metadata).encode()
            for n in job.CACHE_FILES:
                m['files'][n] = {'bytes': len(contents['cache/' + n]),
                    'sha256': hashlib.sha256(contents['cache/' + n]).hexdigest()}
        if change == 'traversal': contents['../escape'] = b'no'
        if change == 'oversize': contents['cache/metadata.json'] = b' ' * (2 * 1024 * 1024 + 1)
        contents['cache/resource_manifest.json'] = json.dumps(m).encode()
    rewrite(archive, edit)
    if change == 'duplicate':
        with zipfile.ZipFile(archive, 'a') as z: z.writestr('cache/metadata.json', '{}')
    with pytest.raises(ValueError):
        transfer.import_cache(archive, package / 'input_manifest.json', destination(tmp_path),
            expected_archive_sha256=job.digest(archive), workspace=tmp_path)
    assert not destination(tmp_path).exists()
    assert not list(destination(tmp_path).parent.glob('.scifact-import-*'))


def test_archive_checksum_and_foreign_destination(tmp_path, monkeypatch):
    _, package, _, archive = gpu_export(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='ZIP_CHECKSUM'):
        transfer.import_cache(archive, package / 'input_manifest.json', destination(tmp_path),
            expected_archive_sha256='bad', workspace=tmp_path)
    with pytest.raises(ValueError, match='OUTSIDE_APPROVED_ROOT'):
        transfer.import_cache(archive, package / 'input_manifest.json', tmp_path.parent / 'escape',
            expected_archive_sha256=job.digest(archive), workspace=tmp_path)


@pytest.mark.parametrize('change', ['norm', 'dtype', 'shape', 'exception', 'cpu'])
def test_encoder_rejection_leaves_incomplete_without_export(tmp_path, monkeypatch, change):
    _, package, _ = inputs(tmp_path, monkeypatch)
    class BadGPU(FakeGPU):
        def hardware(self): return {'device': 'cpu' if change == 'cpu' else 'cuda'}
        def encode(self, texts, batch):
            if change == 'exception': raise RuntimeError('AUTHORED FAILURE')
            v = super().encode(texts, batch)
            if change == 'norm': v *= 2
            if change == 'dtype': v = v.astype(np.float64)
            if change == 'shape': v = v[:, :2]
            return v
    with pytest.raises((ValueError, RuntimeError)):
        job.generate(package, tmp_path / 'failed', backend_factory=BadGPU)
    assert job.read_json(tmp_path / 'failed/metadata.json')['status'] == 'INCOMPLETE'
    assert not (tmp_path / 'failed.zip').exists()
    with pytest.raises(ValueError, match='OUTPUT_EXISTS'):
        job.generate(package, tmp_path / 'failed', backend_factory=BadGPU)


def test_bundle_allowlist_and_readonly_sources(tmp_path, monkeypatch):
    spec, package, manifest = inputs(tmp_path, monkeypatch)
    # Forbidden files exist but may not enter the source allowlist.
    (spec.corpus_path.parent / 'queries.jsonl').write_bytes(b'FORBIDDEN')
    before = spec.corpus_path.read_bytes()
    manifest, sources = transfer.input_manifest(spec, {n: job.digest(Path(spec.dense_model['local_snapshot']) / n)
                                                      for n in transfer.RUNTIME_EXTRAS})
    assert all('queries' not in n and 'qrels' not in n and 'ce/' not in n for n in sources)
    archive = tmp_path / 'input.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for n, p in sources.items(): z.write(p, n)
        z.write(package / 'input_manifest.json', 'input_manifest.json')
    unpacked = tmp_path / 'unpacked'
    assert job.unpack_bundle(archive, unpacked) == manifest
    assert spec.corpus_path.read_bytes() == before
    rewrite(archive, lambda c: c.update({'../escape': b'no'}))
    with pytest.raises(ValueError): job.unpack_bundle(archive, tmp_path / 'bad_unpack')
    assert not (tmp_path / 'bad_unpack').exists()


def test_notebook_cells_are_executable_syntax():
    n = transfer.notebook('a' * 64, 'b' * 64)
    for cell in n['cells']:
        if cell['cell_type'] == 'code': compile(''.join(cell['source']), '<notebook>', 'exec')
    assert 'pip install' not in json.dumps(n) and 'CUDA' in json.dumps(n)


@pytest.mark.parametrize('layout', ['zip', 'extracted'])
def test_notebook_bootstrap_both_upload_layouts(tmp_path, monkeypatch, layout):
    """Execute only the input-verification cell; never the GPU encoding cell."""
    _, package, manifest = inputs(tmp_path, monkeypatch)
    archive = tmp_path / 'scifact_inputs.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for name in ('input_manifest.json', *manifest['files']):
            z.write(package / name, name)
    n = transfer.notebook(job.digest(archive), job.digest(package / 'input_manifest.json'))
    setup = ''.join(n['cells'][1]['source'])
    # Keep the real cell intact except its Kaggle filesystem roots.
    mount = tmp_path / 'mounted'
    mount.mkdir()
    if layout == 'zip':
        (mount / archive.name).write_bytes(archive.read_bytes())
    else:
        import shutil
        shutil.copytree(package, mount / 'payload')
    setup = setup.replace("'/kaggle/input'", repr(str(mount)))
    setup = setup.replace('/kaggle/working/', tmp_path.as_posix() + '/working/')
    (tmp_path / 'working').mkdir()
    # Prevent a copied module from leaking across tests; imports use verified source.
    import sys
    monkeypatch.delitem(sys.modules, 'scifact_portable', raising=False)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(sys, 'dont_write_bytecode', True)
    ns = {}
    exec(compile(setup, '<notebook verification only>', 'exec'), ns)
    assert job.read_json(ns['package'] / 'input_manifest.json') == manifest
    assert not (tmp_path / 'working/scifact_dense_gpu').exists()


def test_preparer_builds_allowlisted_bundle_and_notebook(tmp_path, monkeypatch):
    spec, package, _ = inputs(tmp_path, monkeypatch)
    audit = tmp_path / 'results/improvement_3/ag5/ag5_3b_audit/verified_resources.json'
    audit.parent.mkdir()
    job.write_json(audit, {'qga_metadata': {'dense_snapshot': {'files': [
        {'path': n, 'sha256': job.digest(Path(spec.dense_model['local_snapshot']) / n)}
        for n in transfer.RUNTIME_EXTRAS]}}})
    output = tmp_path / 'results/improvement_3/ag5/prepared'
    receipt = transfer.prepare(output, workspace=tmp_path)
    assert receipt['local_inference_calls'] == receipt['bm25_builds'] == 0
    assert (output / 'scifact_kaggle.ipynb').is_file()
    with zipfile.ZipFile(output / 'scifact_inputs.zip') as z:
        assert set(z.namelist()) == {'input_manifest.json', *receipt['files']}
    with pytest.raises(ValueError, match='DESTINATION_EXISTS'):
        transfer.prepare(output, workspace=tmp_path)


@pytest.mark.parametrize('dataset', ['scifact', 'fiqa'])
def test_bm25_owner_no_build_until_approval_memory_and_identity(tmp_path, dataset):
    spec, _, _ = fixture(tmp_path, dataset)
    calls = []
    def build(corpus):
        calls.append(1)
        return SimpleNamespace(document_ids=list(corpus))
    for options in ({}, {'approved': True, 'memory_reader': lambda: 0}):
        with pytest.raises(ValueError): prepare_owner(spec, builder=build, **options)
    assert not calls
    registry = prepare_owner(spec, approved=True, memory_reader=lambda: 8 * 1024**3, builder=build)
    assert calls == [1] and not registry.corpora
    ready = registry.resource_readiness()[dataset]
    assert ready['bm25_available'] and not ready['initialized'] and not ready['operational']
    assert ready['unavailable_strategies'] == ['S2', 'S4']
