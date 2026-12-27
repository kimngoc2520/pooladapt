"""Authorized full-cohort lifecycle controller; original research engine is reused."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from .portable import read, raw, sha, write, verify_tree
from . import runtime

VERSION = 'ag55-kaggle-full-cohort-v1'


def authorize(receipt: dict, manifest: dict) -> None:
    """Explicit replacement of session-size approval only, never a narrowed proxy."""
    try:
        now=datetime.now(timezone.utc)
        approved=datetime.fromisoformat(receipt['approved_at'])
        expires=datetime.fromisoformat(receipt['expires_at'])
        valid=(receipt['approved'] is True and bool(receipt['owner'])
            and receipt['action']=='gpu_full_cohort' and receipt['controller_version']==VERSION
            and 0<=(now-approved).total_seconds()<=86400 and now<=expires
            and (expires-approved).total_seconds()==86400
            and receipt['platform']=='kaggle' and receipt['dataset']=='scifact' and receipt['split']=='TEST'
            and all(receipt[k] is True for k in ('protocol_approved','platform_amendment_approved',
                'full_cohort_execution_approved','kaggle_gpu_execution_authorized','frozen_test_release',
                'private_dataset','private_notebook','internet_disabled','free_gpu_only','free_quota_confirmed'))
            and all(receipt[k] is False for k in ('external_generation','fiqa_authorized',
                'local_qrels_evaluation_authorized','modal_deployment_authorized'))
            and all(receipt[k]==manifest[k] for k in ('protocol_sha256','amendment_sha256',
                'cohort_manifest_sha256','source_identity'))
            and receipt['input_manifest_sha256']==hashlib.sha256(raw(manifest)).hexdigest()
            and receipt['full_cohort_size']==300 and receipt['baseline_completed_trials']==900
            and receipt['maximum_new_measured_trials']==8100
            and receipt['batch_indices']==list(range(3,30))
            and receipt['max_session_seconds']==10800 and receipt['cumulative_runtime_limit_seconds']==10800
            and receipt['controller_sha256']==sha(Path(__file__)))
    except (KeyError,ValueError,TypeError):valid=False
    if not valid:raise ValueError('EXPLICIT_FULL_COHORT_AUTHORIZATION_REQUIRED')


def ledger_state(checkpoint: Path, cases: list[dict], manifest: dict) -> tuple[set[str],dict[int,int]]:
    """Stream completed keys; unknown dispatch, duplicates and changed identity stop."""
    from ..evaluation.final_protocol import arms, configuration
    frozen={a['id']:a for a in arms(configuration())}
    identity=read(checkpoint/'checkpoint_identity.json')
    if identity['input_manifest_sha256']!=hashlib.sha256(raw(manifest)).hexdigest():
        raise ValueError('CHECKPOINT_INPUT_IDENTITY')
    identity_sha=hashlib.sha256(raw(identity)).hexdigest()
    starts=Counter();completed=set();counts=Counter()
    for directory in sorted(checkpoint.glob('batch-*')):
        index=int(directory.name.removeprefix('batch-'))
        if not 0<=index<30 or directory.name!=f'batch-{index:02d}':raise ValueError('UNKNOWN_BATCH')
        meta=read(directory/'manifest.json')
        if (meta['checkpoint_identity_sha256']!=identity_sha or meta['platform']!='kaggle'
            or meta['protocol_sha256']!=manifest['protocol_sha256'] or meta['source_sha256']!=manifest['source_identity']
            or meta['resource_sha256']!=manifest['files']['resources/registration.json']['sha256']
            or meta['dataset']!='scifact' or meta['split']!='TEST' or meta['seconds']!=1200):
            raise ValueError('BATCH_IDENTITY_MISMATCH')
        allowed={c['query_id'] for c in cases[index*10:(index+1)*10]}
        if not (directory/'trials.jsonl').exists():continue
        with (directory/'trials.jsonl').open(encoding='utf-8') as f:
            while line:=f.readline(4*1024**2+1):
                if len(line)>4*1024**2:raise ValueError('TRIAL_SIZE_LIMIT')
                event=json.loads(line);key=event['key']
                if event['state']=='started':
                    starts[key]+=1
                    if starts[key]!=1:raise ValueError('REPEATED_DISPATCH')
                    continue
                if event['state']!='completed' or key in completed or starts[key]!=1:raise ValueError('INVALID_TRIAL_LEDGER')
                row=event['trial'];arm=frozen.get(row['arm'])
                if (row['query_id'] not in allowed or row['cache'] not in ('cold','warm') or arm is None
                    or row['cap']!=arm['cap'] or key!=f"{row['query_id']}:{row['cache']}:{row['arm']}"
                    or row['dataset']!='scifact' or row['split']!='TEST' or row['generation_calls']!=0):
                    raise ValueError('OUT_OF_SCOPE_TRIAL')
                if row['status']=='uncertain':raise ValueError('UNCERTAIN_TRIAL_NO_RETRY')
                completed.add(key);counts[index]+=1
    if set(starts)!=completed:raise ValueError('UNCERTAIN_DISPATCH_NO_RETRY')
    if any(n>300 for n in counts.values()):raise ValueError('BATCH_COVERAGE_OVERFLOW')
    return completed,dict(counts)


def check_baseline(checkpoint: Path, receipt: dict) -> None:
    """The original900 completed trials are immutable and must never be replayed."""
    expected={f'batch-{i:02d}/trials.jsonl' for i in range(3)}
    if set(receipt['baseline_ledger_sha256'])!=expected:raise ValueError('BASELINE_LEDGER_SCOPE')
    for name,digest in receipt['baseline_ledger_sha256'].items():
        if sha(checkpoint/name)!=digest:raise ValueError('VERIFIED_BASELINE_CHANGED')


def restore(archive: Path, sidecar: Path, checkpoint: Path, receipt: dict, manifest: dict,
            receipt_sha: str) -> None:
    """Accept the initial verified archive or a clean continuation of this campaign."""
    expected=read(sidecar)['archive_sha256']
    exported=runtime.restore(archive,checkpoint,expected,manifest)
    if expected!=receipt['resume_archive_sha256']:
        sessions=[read(p) for p in checkpoint.glob('session-*.completed.json')]
        if not any(s.get('full_cohort_receipt_sha256')==receipt_sha for s in sessions):
            raise ValueError('RESUME_NOT_FROM_APPROVED_CAMPAIGN')
    check_baseline(checkpoint,receipt)


def dispatch(cases: list[dict], worker: Any, output: Path, identity: dict, remaining: float) -> list:
    """Call the unchanged bounded runner; its completed-key skip remains authoritative."""
    from ..evaluation.runner import run_batch
    return run_batch(cases,worker,output,dataset='scifact',split='TEST',identity=identity,
        seconds=1200,remaining_seconds=min(1200,remaining),final_protocol=True)


def worker_for(resource: Any) -> Any:
    """Use the original frozen-policy worker, with the existing full-trace option."""
    from ..evaluation.worker import EngineWorker
    from ..evaluation.final_protocol import configuration
    return EngineWorker(resource,configuration(),capture_trace=True)


def measurements(models: Any) -> dict:
    """Record actual Kaggle inference and memory, never infer billed allocation time."""
    import resource
    import psutil
    import torch
    return dict(host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        host_ram_total_bytes=psutil.virtual_memory().total,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        actual_cuda_inference={m.kind:dict(m.totals) for m in models.models})


def run(package: Path, private_archive: Path, receipt_path: Path, checkpoint: Path, output: Path) -> dict:
    """One Run All campaign: all remaining batches, completed-key reuse, no retries."""
    manifest=read(package/'input_manifest.json');receipt=read(receipt_path)
    authorize(receipt,manifest)
    if sha(private_archive)!=receipt['private_archive_sha256']:raise ValueError('PRIVATE_ARCHIVE_HASH')
    verify_tree(package,manifest);runtime.offline()
    cases=runtime.private_cases(private_archive,manifest,receipt)
    check_baseline(checkpoint,receipt)
    if (checkpoint/'owner.lock').exists():raise ValueError('EXISTING_OWNER_LOCK_NO_RESET')
    started={p.name.removesuffix('.started.json') for p in checkpoint.glob('session-*.started.json')}
    completed_sessions={p.name.removesuffix('.completed.json') for p in checkpoint.glob('session-*.completed.json')}
    if started!=completed_sessions:raise ValueError('UNCERTAIN_SESSION_NO_RETRY')
    keys,counts=ledger_state(checkpoint,cases,manifest)
    if any(counts.get(i)!=300 for i in range(3)):raise ValueError('BASELINE_NOT_COMPLETE')
    if len(keys)==9000:return dict(status='COHORT_ALREADY_COMPLETE',**runtime.export(checkpoint,output))
    identity=read(checkpoint/'checkpoint_identity.json')
    for k in ('protocol_sha256','amendment_sha256','cohort_manifest_sha256','source_identity'):
        if identity[k]!=manifest[k]:raise ValueError('CHECKPOINT_EXECUTION_IDENTITY')
    if identity['cases_sha256']!=receipt['cases_sha256']:raise ValueError('CHECKPOINT_CASES_IDENTITY')
    env=runtime.environment(manifest['environment'])
    if env!=identity['environment']:raise ValueError('CHECKPOINT_ENVIRONMENT_CHANGED')
    receipt_sha=sha(receipt_path)
    previous=[read(p) for p in checkpoint.glob('session-*.completed.json')]
    campaign=[s for s in previous if s.get('full_cohort_receipt_sha256')==receipt_sha]
    spent=sum(s['elapsed_seconds'] for s in campaign)
    remaining_limit=receipt['cumulative_runtime_limit_seconds']-spent
    if remaining_limit<300:raise ValueError('FULL_COHORT_RUNTIME_RESERVATION_EXHAUSTED')
    invocation=hashlib.sha256(raw(dict(receipt=receipt_sha,completed=sorted(keys),prior_segments=len(campaign)))).hexdigest()
    prefix=checkpoint/('session-'+invocation)
    with (checkpoint/'owner.lock').open('x') as f:f.write('SINGLE_OWNER_FULL_COHORT_NO_AUTOMATIC_RESET')
    write(Path(str(prefix)+'.started.json'),dict(receipt_sha256=receipt_sha,
        full_cohort_receipt_sha256=receipt_sha,controller_sha256=receipt['controller_sha256'],
        batches=receipt['batch_indices'],max_session_seconds=min(receipt['max_session_seconds'],remaining_limit)))
    begin=time.monotonic();status='UNCERTAIN_STOP';error=None;initial_count=len(keys)
    try:
        initialized,models,owner=runtime.resource(package)
        init=time.monotonic()-begin;worker=worker_for(initialized)
        stop=False
        for index in receipt['batch_indices']:
            count=counts.get(index,0)
            # Clean continuation of undispatched keys is allowed in this one campaign.
            while count<300:
                remaining=min(receipt['max_session_seconds'],remaining_limit)-(time.monotonic()-begin)-30
                if remaining<240:stop=True;break
                batch=cases[index*10:(index+1)*10]
                rows=dispatch(batch,worker,checkpoint/f'batch-{index:02d}',dict(platform='kaggle',
                    checkpoint_identity_sha256=hashlib.sha256(raw(identity)).hexdigest(),
                    source_sha256=manifest['source_identity'],
                    resource_sha256=manifest['files']['resources/registration.json']['sha256'],
                    input_sha256=hashlib.sha256(raw(batch)).hexdigest()),remaining)
                if any(r.status=='uncertain' for r in rows):raise ValueError('UNCERTAIN_TRIAL_NO_RETRY')
                if len(rows)<=count:stop=True;break
                count=len(rows);counts[index]=count
            if stop:break
        keys,counts=ledger_state(checkpoint,cases,manifest);check_baseline(checkpoint,receipt)
        status='COHORT_COMPLETE' if len(keys)==9000 else 'CLEAN_PARTIAL_CHECKPOINT'
        write(Path(str(prefix)+'.completed.json'),dict(status=status,full_cohort_receipt_sha256=receipt_sha,
            controller_sha256=receipt['controller_sha256'],elapsed_seconds=time.monotonic()-begin,
            initialization_seconds=init,new_measured_trials=len(keys)-initial_count,
            total_measured_trials=len(keys),environment=env,external_generation=False,
            actual_billed_usd=None,**measurements(models)))
        (checkpoint/'owner.lock').unlink()
    except BaseException as exc:
        error=type(exc).__name__
        # A notebook interrupt between committed trials is safely resumable.
        # Never close an unknown dispatch, partial JSON record or uncertain trial.
        if isinstance(exc,KeyboardInterrupt):
            try:
                known,_=ledger_state(checkpoint,cases,manifest)
                check_baseline(checkpoint,receipt)
                status='CLEAN_INTERRUPTED_CHECKPOINT'
                write(Path(str(prefix)+'.completed.json'),dict(status=status,
                    full_cohort_receipt_sha256=receipt_sha,controller_sha256=receipt['controller_sha256'],
                    elapsed_seconds=time.monotonic()-begin,initialization_seconds=locals().get('init'),
                    new_measured_trials=len(known)-initial_count,total_measured_trials=len(known),
                    environment=env,external_generation=False,actual_billed_usd=None,
                    interruption='Between fully committed trials; no unknown dispatch present'))
                (checkpoint/'owner.lock').unlink()
            except BaseException:
                status='UNCERTAIN_STOP'  # Preserve lock and original dispatch evidence.
    finally:
        exported=runtime.export(checkpoint,output)
    return dict(status=status,safe_error_type=error,**exported)
