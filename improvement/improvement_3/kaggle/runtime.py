"""Offline CUDA-only platform wrapper around the existing benchmark engine."""
from __future__ import annotations
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import socket
import time
import zipfile
from .portable import sha,raw,read,write,approval,verify_tree,unpack


def offline() -> None:
    """Disable outbound sockets and automatic hub access before model imports."""
    for name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE'):os.environ[name]='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
    def blocked(*args,**kwargs):raise RuntimeError('KAGGLE_NETWORK_DISABLED')
    socket.socket.connect=blocked;socket.create_connection=blocked


def environment(profile: dict) -> dict:
    """Fail before TEST loading if the approved software/device is unavailable."""
    versions={}
    for name in profile['required_imports']:importlib.import_module(name)
    for name,expected in profile['required_versions'].items():
        versions[name]=importlib.metadata.version(name)
        if versions[name]!=expected:raise ValueError('ENVIRONMENT_VERSION_MISMATCH_'+name.upper().replace('-','_'))
    for name in ('pydantic','psutil','PyYAML','jsonschema','scipy','scikit-learn'):
        versions[name]=importlib.metadata.version(name)
    import torch
    import psutil
    from threadpoolctl import threadpool_limits,threadpool_info
    threadpool_limits(limits=2)
    if list(__import__('sys').version_info[:2])!=profile['python_major_minor']:raise ValueError('PYTHON_PROFILE_MISMATCH')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('SINGLE_VISIBLE_CUDA_REQUIRED')
    if torch.cuda.get_device_name(0)!=profile['gpu_name']:raise ValueError('APPROVED_GPU_UNAVAILABLE_NO_SUBSTITUTION')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    return dict(python=platform.python_version(),packages=versions,gpu=torch.cuda.get_device_name(0),
        gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,cuda_runtime=torch.version.cuda,
        visible_gpu_count=1,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),torch_threads=2,
        cpu_logical=psutil.cpu_count(logical=True),cpu_physical=psutil.cpu_count(logical=False),
        host_ram_total_bytes=psutil.virtual_memory().total,blas_threads=[p['num_threads'] for p in threadpool_info()],
        dtype='float32',tf32=False,platform='Kaggle GPU; not Modal production latency')


def private_cases(archive: Path,manifest: dict,receipt: dict) -> list[dict]:
    """Read only separately authorized cases in memory; qrels never enter Kaggle."""
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist())!=['cases.json','private_manifest.json']:raise ValueError('PRIVATE_QUERY_MEMBERS')
        if z.getinfo('cases.json').file_size>2*1024**2 or z.getinfo('private_manifest.json').file_size>1024**2:
            raise ValueError('PRIVATE_QUERY_LIMIT')
        private=json.loads(z.read('private_manifest.json'));data=z.read('cases.json')
    approval(private['transfer_receipt'],manifest,'private_transfer',fresh=False)
    expected=hashlib.sha256(data).hexdigest()
    if (private['input_manifest_sha256']!=hashlib.sha256(raw(manifest)).hexdigest()
        or receipt.get('cases_sha256')!=expected or private['files']['cases.json']['sha256']!=expected):
        raise ValueError('PRIVATE_CASES_IDENTITY')
    cases=json.loads(data)
    if (len(cases)!=300 or any(set(c)!={'query_id','query'} or not isinstance(c['query'],str)
        or not 0<len(c['query'])<=4096 or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',c['query_id']) for c in cases)
        or len({c['query_id'] for c in cases})!=300):raise ValueError('EXACT_COHORT_REQUIRED')
    ordered=[c['query_id'] for c in cases]
    ordered_sha=hashlib.sha256(json.dumps(ordered,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if ordered_sha!=manifest['eligible_ids_sha256']:raise ValueError('ORDERED_COHORT_MISMATCH')
    return cases


def resource(package: Path):
    """Reuse AG5.3A owner factory, pinned models, cache and original BM25 builder."""
    from ..api.research_resources import ResearchSpec
    from ..resources.bm25_owner import prepare_owner
    from ..cloud.gpu import SharedModels
    root=package/'resources';row=read(root/'registration.json')
    row.update(workspace=root,corpus_path=root/row['corpus_path'],dense_cache=root/row['dense_cache'],
        model_roots=tuple(root/p for p in row['model_roots']))
    for kind in ('dense_model','ce_model'):row[kind]=dict(row[kind],local_snapshot=str(root/row[kind]['local_snapshot']))
    spec=ResearchSpec(**row);owner=prepare_owner(spec,approved=True)
    models=SharedModels();factory=owner.registrations['scifact'];factory.model_loader=models.loader
    initialized=owner.initialize('scifact')
    return initialized,models,owner


def export(checkpoint: Path,destination: Path) -> dict:
    """Export only checkpoint/result metadata, never cases, qrels or resources."""
    allowed=re.compile(r'^(owner\.lock|checkpoint_identity\.json|session-[a-f0-9]{64}\.(started|completed)\.json|batch-\d{2}/(manifest\.json|trials\.jsonl))$')
    files={p.relative_to(checkpoint).as_posix():p for p in checkpoint.rglob('*') if p.is_file()}
    if not files or any(not allowed.fullmatch(name) for name in files):raise ValueError('CHECKPOINT_EXPORT_ALLOWLIST')
    identity=read(checkpoint/'checkpoint_identity.json')
    manifest=dict(format='pooladapt-ag55-kaggle-output-v1',identity=identity,
        files={n:dict(bytes=p.stat().st_size,sha256=sha(p)) for n,p in sorted(files.items())},
        private_queries_included=False,qrels_included=False,actual_billed_usd=None,
        latency_regime='Kaggle GPU; not Modal production latency')
    from .package import zip_files
    destination.parent.mkdir(parents=True,exist_ok=True)
    zip_files(destination,files,manifest,'output_manifest.json')
    sidecar=destination.with_suffix('.sha256.json')
    write(sidecar,dict(archive_sha256=sha(destination),output_manifest_sha256=hashlib.sha256(raw(manifest)).hexdigest()))
    return dict(archive=str(destination),archive_sha256=sha(destination),sidecar=str(sidecar))


def restore(archive: Path,destination: Path,expected_sha: str,input_manifest: dict) -> dict:
    """Verify a private previous export before any resume; no completed redispatch."""
    m=unpack(archive,destination,expected_sha,'output_manifest.json')
    if m['identity']['input_manifest_sha256']!=hashlib.sha256(raw(input_manifest)).hexdigest():
        raise ValueError('CHECKPOINT_INPUT_MISMATCH')
    # Extracted transport manifest is not part of the original checkpoint tree.
    (destination/'output_manifest.json').unlink()
    return m


def run(package: Path,private_archive: Path,receipt_path: Path,checkpoint: Path,output: Path) -> dict:
    """One fresh approved session, at most three bounded batches, no retries."""
    manifest=read(package/'input_manifest.json');receipt=read(receipt_path)
    approval(receipt,manifest,'gpu_session')  # Before protected cases or GPU initialization.
    verify_tree(package,manifest);offline();env=environment(manifest['environment'])
    cases=private_cases(private_archive,manifest,receipt)
    identity=dict(input_manifest_sha256=hashlib.sha256(raw(manifest)).hexdigest(),
        protocol_sha256=manifest['protocol_sha256'],amendment_sha256=manifest['amendment_sha256'],
        cohort_manifest_sha256=manifest['cohort_manifest_sha256'],source_identity=manifest['source_identity'],
        cases_sha256=receipt['cases_sha256'],environment=env)
    if checkpoint.exists() and (checkpoint/'checkpoint_identity.json').exists():
        if read(checkpoint/'checkpoint_identity.json')!=identity:raise ValueError('CHECKPOINT_EXECUTION_IDENTITY_MISMATCH')
    else:write(checkpoint/'checkpoint_identity.json',identity)
    started={p.name.replace('.started.json','') for p in checkpoint.glob('session-*.started.json')}
    completed={p.name.replace('.completed.json','') for p in checkpoint.glob('session-*.completed.json')}
    if started-completed:raise ValueError('UNCERTAIN_SESSION_REQUIRES_OWNER_RECONCILIATION')
    receipt_sha=sha(receipt_path);prefix=checkpoint/('session-'+receipt_sha)
    if prefix.with_suffix('.completed.json').exists():raise ValueError('SESSION_ALREADY_EXECUTED')
    with (checkpoint/'owner.lock').open('x') as lock:lock.write('SINGLE_FLIGHT_OWNER_NO_AUTOMATIC_RESET')
    write(Path(str(prefix)+'.started.json'),dict(receipt_sha256=receipt_sha,batches=receipt['batch_indices'],
        max_session_seconds=receipt['max_session_seconds']))
    before=time.monotonic();status='INCOMPLETE';error=None
    try:
        from ..evaluation.worker import EngineWorker
        from ..evaluation.runner import run_batch
        from ..evaluation.final_protocol import configuration
        initialized,models,owner=resource(package)
        init_seconds=time.monotonic()-before
        worker=EngineWorker(initialized,configuration(),capture_trace=True)
        for index in receipt['batch_indices']:
            remaining=receipt['max_session_seconds']-(time.monotonic()-before)-30
            if remaining<240:break
            batch=cases[index*10:(index+1)*10]
            rows=run_batch(batch,worker,checkpoint/f'batch-{index:02d}',dataset='scifact',split='TEST',
                identity=dict(platform='kaggle',checkpoint_identity_sha256=hashlib.sha256(raw(identity)).hexdigest(),
                    source_sha256=manifest['source_identity'],resource_sha256=manifest['files']['resources/registration.json']['sha256'],
                    input_sha256=hashlib.sha256(raw(batch)).hexdigest()),seconds=1200,
                remaining_seconds=min(1200,remaining),final_protocol=True)
            if any(r.status=='uncertain' for r in rows):raise ValueError('UNCERTAIN_TRIAL_NO_RETRY')
        import resource as system_resource
        import psutil,torch
        write(Path(str(prefix)+'.completed.json'),dict(status='CLEAN_CHECKPOINT',
            elapsed_seconds=time.monotonic()-before,initialization_seconds=init_seconds,
            host_peak_rss_bytes=system_resource.getrusage(system_resource.RUSAGE_SELF).ru_maxrss*1024,
            host_ram_total_bytes=psutil.virtual_memory().total,gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            actual_cuda_inference={m.kind:dict(m.totals) for m in models.models},
            environment=env,external_generation=False,actual_billed_usd=None))
        status='CLEAN_CHECKPOINT'
        (checkpoint/'owner.lock').unlink()
    except BaseException as exc:
        error=type(exc).__name__  # Do not serialize exception text or protected inputs.
    finally:
        result=export(checkpoint,output)
    return dict(status=status,safe_error_type=error,**result)
