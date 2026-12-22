"""Final closure proposal: future authorized one-batch GPU job; never called by metadata or Studio reads."""
from __future__ import annotations
import json
import os
from pathlib import Path

from .modal_app import app, image, resources, runtime, MANIFEST_SHA256


@app.function(image=image,gpu='T4',cpu=(2,2),memory=(8192,8192),
    volumes={'/resources':resources,'/runtime':runtime},timeout=1200,
    max_containers=1,retries=0)
def batch(cases: list[dict[str,str]], receipt: dict) -> dict:
    """Single writer with query-only inputs; qrels remain in local evaluator."""
    import fcntl
    import hashlib
    import importlib.metadata
    import platform
    import time
    from .runtime import CloudOwner,cloud_specs
    from ..evaluation.final_protocol import CONFIG,configuration as proposal
    from ..evaluation.protocol import sha
    from ..evaluation.runner import run_batch
    from ..evaluation.worker import EngineWorker
    if (receipt.get('approved') is not True
        or receipt.get('source_sha256')!=os.environ.get('POOLADAPT_SOURCE_SHA256')
        or receipt['protocol_sha256']!=sha(CONFIG) or receipt['resource_sha256']!=MANIFEST_SHA256
        or receipt['dataset'] not in ('scifact','fiqa') or receipt['external_generation'] is not False
        or not 0<len(cases)<=min(10,receipt['max_queries']) or not 0<receipt['max_seconds']<=1200):
        raise ValueError('BATCH_RELEASE_INVALID')
    batch_id=receipt['input_sha256']+'-'+receipt['protocol_sha256']+'-'+receipt['dataset']
    if len(batch_id)!=130+len(receipt['dataset']) or any(c not in '0123456789abcdef-' for c in batch_id[:130]):
        raise ValueError('BATCH_ID_INVALID')
    directory=Path('/runtime/ag55-final')/batch_id
    with Path('/runtime/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        directory.mkdir(parents=True,exist_ok=True)
        if sum(p.stat().st_size for p in Path('/runtime').rglob('*') if p.is_file())>256*1024**2:
            raise ValueError('RUNTIME_STORAGE_LIMIT')
        # A job interrupted even before trial dispatch needs owner reconciliation.
        if (directory/'running').exists():raise ValueError('UNCERTAIN_BATCH_NO_AUTOMATIC_RETRY')
        receipt_hash=hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest()
        completed_path=directory/('completed-'+receipt_hash+'.json')
        if completed_path.exists():return json.loads(completed_path.read_text())
        (directory/'running').write_text('attempt_started');runtime.commit()
        started=time.monotonic()
        owner=CloudOwner(cloud_specs(Path('/resources')),Path('/runtime'),runtime.commit)
        owner.ready(receipt['dataset'])
        worker=EngineWorker(owner.registry.corpora[receipt['dataset']],proposal())
        rows=run_batch(cases,worker,directory,dataset=receipt['dataset'],split=receipt['split'],
            identity={'source_sha256':receipt['source_sha256'],'resource_sha256':MANIFEST_SHA256,
                      'input_sha256':receipt['input_sha256']},
            seconds=receipt['max_seconds'],final_protocol=True,
            remaining_seconds=max(.001,receipt['max_seconds']-(time.monotonic()-started)-30),commit=runtime.commit)
        value={'trials':[r.model_dump() for r in rows],'memory':owner.memory(),
               'elapsed_seconds':time.monotonic()-started,'gpu':owner.evidence()['gpu'],
               'manifest':json.loads((directory/'manifest.json').read_text()),
               'python':platform.python_version(), 'packages':{p:importlib.metadata.version(p) for p in
                  ('torch','numpy','transformers','sentence-transformers','rank-bm25')},
               'receipt_sha256':receipt_hash}
        completed_path.write_text(json.dumps(value,allow_nan=False));runtime.commit()
        (directory/'running').unlink();runtime.commit()
        return value


@app.local_entrypoint()
def main() -> None:
    """Only the prevalidated launch command may supply a release receipt."""
    from ..evaluation.final_launch import prepare
    from ..evaluation.final_analysis import aggregate_final
    from ..evaluation.final_protocol import FinalTrial as Trial
    import time
    receipt,data=prepare(Path(os.environ['POOLADAPT_AG55_RECEIPT']))
    submitted=time.monotonic()
    value=batch.remote(data['cases'],receipt)
    client_elapsed=time.monotonic()-submitted
    rows=[Trial.model_validate(r) for r in value['trials']]
    expected=len(data['cases'])*30
    result={'execution':value,'aggregate':aggregate_final(rows,data['qrels']),
            'assigned_trials':expected,'completed_trials':len(rows),
            'status':'COMPLETE' if len(rows)==expected and not any(r.status=='uncertain' for r in rows) else 'INCOMPLETE',
            'batch_client_elapsed_seconds':client_elapsed,
            'estimated_compute_usd':receipt['verified_rate_usd_per_second']*(value['elapsed_seconds']+60),
            'estimate_scope':'worker_elapsed_plus_60s_tail; excludes container startup/build/storage/network',
            'actual_billed_usd':None}
    output=Path('results/improvement_3/ag5/ag5_5_final')/receipt['dataset']/receipt['input_sha256']
    output.mkdir(parents=True,exist_ok=True)
    with (output/('result-'+value['receipt_sha256']+'.json')).open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False)
