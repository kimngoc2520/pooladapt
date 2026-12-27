"""Standalone, offline CUDA-only SciFact corpus encoder for Kaggle.

This module is copied into the minimal input bundle. It never imports PoolAdapt,
loads queries, downloads a model, or builds retrieval resources.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import socket
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

TEXT = 'title + single space + text, without stripping'
NORMALIZATION = 'src.retrieval.dense.DenseRetriever._normalize, floor=1e-12'
CACHE_FILES = ('metadata.json', 'document_ids.json', 'embeddings.npy')
OUTPUT_FILES = (*CACHE_FILES, 'resource_manifest.json')


def digest(path: Path) -> str:
    """Hash without loading the whole file."""
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(value: Any) -> str:
    """Match the AG5.3A/Task A canonical JSON identity."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Atomically publish metadata in an owned output directory."""
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def read_json(path: Path) -> Any:
    """Bound metadata reads."""
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError('METADATA_TOO_LARGE')
    return json.loads(path.read_text(encoding='utf-8'))


def corpus(path: Path) -> tuple[list[str], list[str]]:
    """Read only corpus.jsonl, retaining original order and text construction."""
    if path.name != 'corpus.jsonl' or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError('CORPUS_PATH_OR_SIZE')
    ids: list[str] = []
    texts: list[str] = []
    seen: set[str] = set()
    with path.open('rb') as handle:
        while line := handle.readline(2 * 1024 * 1024 + 1):
            if len(line) > 2 * 1024 * 1024:
                raise ValueError('CORPUS_ROW_LIMIT')
            if not line.strip():
                continue
            row = json.loads(line)
            if (not isinstance(row, dict) or type(row.get('_id')) is not str
                    or not row['_id'] or row['_id'] in seen or type(row.get('text')) is not str
                    or type(row.get('title', '')) is not str or len(ids) >= 10000):
                raise ValueError('CORPUS_SCHEMA_OR_ID')
            ids.append(row['_id'])
            seen.add(row['_id'])
            texts.append(f"{row.get('title', '')} {row['text']}")
    return ids, texts


def offline() -> None:
    """Disable downloads and outbound sockets before heavy library imports."""
    for name in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE'):
        os.environ[name] = '1'
    os.environ['OMP_NUM_THREADS'] = '2'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError('RECONSTRUCTION_NETWORK_DISABLED')
    socket.create_connection = deny
    socket.getaddrinfo = deny
    socket.socket.connect = deny
    socket.socket.connect_ex = deny


def unpack_bundle(archive: Path, destination: Path) -> dict[str, Any]:
    """Extract only bounded, checksum-listed inputs; never generic extractall."""
    if destination.exists():
        raise ValueError('INPUT_DESTINATION_EXISTS')
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or len(names) > 32 or 'input_manifest.json' not in names:
            raise ValueError('INPUT_MEMBERS_INVALID')
        info = z.getinfo('input_manifest.json')
        if info.file_size > 1024 * 1024:
            raise ValueError('INPUT_MANIFEST_LIMIT')
        manifest = json.loads(z.read(info))
        allowed = {'input_manifest.json', *manifest['files']}
        if set(names) != allowed or manifest['format'] != 'pooladapt-scifact-input-v1':
            raise ValueError('INPUT_MEMBERS_INVALID')
        expected_names = {'corpus.jsonl', 'scifact_portable.py', *(
            f"model/{manifest['model']['revision']}/{n}" for n in manifest['runtime_model_files'])}
        if set(manifest['files']) != expected_names:
            raise ValueError('INPUT_ALLOWLIST_INVALID')
        for name in names:
            parts = name.split('/')
            if any(x in ('', '.', '..') for x in parts) or '\\' in name or ':' in name:
                raise ValueError('INPUT_PATH_INVALID')
            item = z.getinfo(name)
            limit = 128 * 1024 * 1024 if name.endswith('.safetensors') else 16 * 1024 * 1024
            if item.file_size > limit or (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('INPUT_SIZE_OR_SYMLINK')
        destination.mkdir(parents=True)
        for name in names:
            target = destination.joinpath(*name.split('/'))
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            if name != 'input_manifest.json':
                expected = manifest['files'][name]
                if target.stat().st_size != expected['bytes'] or digest(target) != expected['sha256']:
                    raise ValueError('INPUT_CHECKSUM')
    return manifest


class GPUEncoder:
    """Exact local snapshot on CUDA, float32, no CPU or model fallback."""
    def __init__(self, snapshot: Path) -> None:
        import torch
        from sentence_transformers import SentenceTransformer
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA_REQUIRED_NO_CPU_FALLBACK')
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.model = SentenceTransformer(str(snapshot), device='cuda', local_files_only=True,
                                         trust_remote_code=False).float()
        if (self.model.max_seq_length != 256 or self.model.get_sentence_embedding_dimension() != 384
                or self.model.device.type != 'cuda'):
            raise ValueError('MODEL_SETTINGS_INCOMPATIBLE')

    def encode(self, texts: list[str], batch: int) -> Any:
        """Encode documents only; normalize with the original NumPy formula."""
        import numpy as np
        with self.torch.inference_mode():
            values = np.asarray(self.model.encode(texts, batch_size=batch, convert_to_numpy=True,
                show_progress_bar=False, normalize_embeddings=False, precision='float32'), dtype=np.float32)
        return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)

    def sync(self) -> None:
        self.torch.cuda.synchronize()

    def hardware(self) -> dict[str, Any]:
        props = self.torch.cuda.get_device_properties(0)
        import psutil
        return {'device': 'cuda', 'gpu': props.name, 'gpu_memory_bytes': props.total_memory,
                'cuda_runtime': self.torch.version.cuda, 'cpu_logical': os.cpu_count(),
                'ram_total_bytes': psutil.virtual_memory().total,
                'ram_available_bytes': psutil.virtual_memory().available,
                'max_cuda_allocated_bytes': self.torch.cuda.max_memory_allocated()}


def validate_cache(directory: Path, expected: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    """Validate a completed cache without a model or inference."""
    import numpy as np
    m = read_json(directory / 'metadata.json')
    if (m.get('contract') != expected or m.get('status') != 'COMPLETE'
            or m.get('completed_rows') != len(ids) or m.get('shape') != [len(ids), 384]
            or read_json(directory / 'document_ids.json') != ids):
        raise ValueError('CACHE_CONTRACT_IDS_OR_COMPLETENESS')
    for name, key in (('embeddings.npy', 'embedding_sha256'), ('document_ids.json', 'document_ids_sha256')):
        if digest(directory / name) != m.get(key):
            raise ValueError('CACHE_CHECKSUM')
    vectors = np.load(directory / 'embeddings.npy', mmap_mode='r', allow_pickle=False)
    try:
        if (not isinstance(vectors, np.memmap) or vectors.shape != (len(ids), 384)
                or vectors.dtype != np.float32 or vectors.flags.writeable):
            raise ValueError('CACHE_LAYOUT')
        for start in range(0, len(ids), 512):
            block = vectors[start:start + 512]
            if not np.isfinite(block).all() or not np.allclose(np.linalg.norm(block, axis=1), 1, atol=2e-5, rtol=0):
                raise ValueError('CACHE_NORMALIZATION')
    finally:
        # Tracebacks retain locals/views. Close explicitly even on rejection so
        # the caller can remove its owned staging directory on Windows.
        if isinstance(vectors, np.memmap):
            vectors._mmap.close()
        elif hasattr(vectors, 'close'):
            vectors.close()
    return m


def generate(package: Path, output: Path, *, batch: int = 32,
             backend_factory: Callable[[Path], Any] | None = None) -> Path:
    """One explicit GPU job; failures retain INCOMPLETE, with no resume/retry."""
    if output.exists() or output.with_suffix('.zip').exists() or not 1 <= batch <= 64:
        raise ValueError('OUTPUT_EXISTS_OR_BATCH_INVALID')
    started = time.perf_counter()
    manifest = read_json(package / 'input_manifest.json')
    # Extra model files can change tokenizer/model loading even if not declared.
    model_root = package / 'model' / manifest['model']['revision']
    actual_model_files = {p.relative_to(model_root).as_posix() for p in model_root.rglob('*') if p.is_file()}
    if actual_model_files != set(manifest['runtime_model_files']):
        raise ValueError('UNDECLARED_OR_MISSING_MODEL_FILE')
    if manifest['files']['scifact_portable.py']['sha256'] != digest(Path(__file__)):
        raise ValueError('RUNNER_IDENTITY_MISMATCH')
    for name, expected in manifest['files'].items():
        path = package.joinpath(*name.split('/'))
        if digest(path) != expected['sha256'] or path.stat().st_size != expected['bytes']:
            raise ValueError('INPUT_CHECKSUM')
    ids, texts = corpus(package / 'corpus.jsonl')
    contract = manifest['contract']
    if (manifest['format'] != 'pooladapt-scifact-input-v1' or contract['dataset'] != 'scifact'
            or contract['rows'] != len(ids) or contract['document_order_sha256'] != identity(ids)
            or contract['corpus_sha256'] != digest(package / 'corpus.jsonl')
            or contract['max_seq_length'] != 256 or contract['dtype'] != 'float32'
            or contract['text_construction'] != TEXT or contract['normalization'] != NORMALIZATION):
        raise ValueError('INPUT_CONTRACT')
    offline()
    import numpy as np
    output.mkdir(parents=True)
    m = {'contract': contract, 'status': 'INCOMPLETE', 'completed_rows': 0,
         'shape': [len(ids), 384], 'device': 'cuda', 'batch_size': batch, 'checkpoint_rows': 256}
    write_json(output / 'metadata.json', m)
    backend = (backend_factory or GPUEncoder)(package / 'model' / manifest['model']['revision'])
    if backend.hardware()['device'] != 'cuda':
        raise ValueError('CUDA_REQUIRED_NO_CPU_FALLBACK')
    backend.sync()
    encoding_start = time.perf_counter()
    (output / 'document_ids.json').write_text(json.dumps(ids) + '\n', encoding='utf-8')
    vectors = np.lib.format.open_memmap(output / 'embeddings.npy', mode='w+', dtype=np.float32, shape=(len(ids), 384))
    try:
        for start in range(0, len(ids), 256):
            if time.perf_counter() - started > 1800 or (output / 'STOP_AFTER_CHECKPOINT').exists():
                raise RuntimeError('COOPERATIVE_JOB_STOP')
            stop = min(start + 256, len(ids))
            values = backend.encode(texts[start:stop], batch)
            if (values.shape != (stop - start, 384) or values.dtype != np.float32
                    or not np.isfinite(values).all()
                    or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=2e-5, rtol=0)):
                raise ValueError('ENCODER_OUTPUT_INVALID')
            vectors[start:stop] = values
            vectors.flush()
            m['completed_rows'] = stop
            write_json(output / 'metadata.json', m)
        backend.sync()
        encoding_seconds = time.perf_counter() - encoding_start
    finally:
        del vectors
    m.update(status='COMPLETE', embedding_sha256=digest(output / 'embeddings.npy'),
             document_ids_sha256=digest(output / 'document_ids.json'),
             file_size_bytes=(output / 'embeddings.npy').stat().st_size)
    try:
        write_json(output / 'metadata.json', m)
        validate_cache(output, contract, ids)
    except Exception:
        m['status'] = 'INCOMPLETE'
        write_json(output / 'metadata.json', m)
        raise
    execution = {'format': 'pooladapt-scifact-output-v1', 'status': 'COMPLETE', 'contract': contract,
        'input_manifest_sha256': digest(package / 'input_manifest.json'),
        'runner_sha256': digest(Path(__file__)), 'encoding_seconds': encoding_seconds,
        'total_job_seconds_before_export': time.perf_counter() - started,
        'hardware': backend.hardware(), 'python': platform.python_version(),
        'packages': {name: importlib.metadata.version(name) for name in
                     ('numpy', 'torch', 'sentence-transformers', 'transformers', 'tokenizers')},
        'cpu_gpu_bitwise_equivalence': 'NOT_VERIFIED', 'fixture_backend': backend_factory is not None,
        'files': {name: {'bytes': (output / name).stat().st_size, 'sha256': digest(output / name)} for name in CACHE_FILES}}
    write_json(output / 'resource_manifest.json', execution)
    archive = output.with_suffix('.zip')
    if archive.exists():
        raise ValueError('EXPORT_ALREADY_EXISTS')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name in OUTPUT_FILES:
            z.write(output / name, 'cache/' + name)
    write_json(archive.with_suffix('.sha256.json'), {'file': archive.name, 'sha256': digest(archive)})
    return archive


def main() -> None:
    """Standalone entry point, deliberately offering no CPU device option."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    print(generate(args.package, args.output, batch=args.batch_size))


if __name__ == '__main__':
    main()
