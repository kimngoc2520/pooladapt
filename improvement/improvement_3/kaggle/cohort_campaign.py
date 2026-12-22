"""Dataset-parameterized lifecycle only; uses the original AG5.5 engine/runner."""
from __future__ import annotations
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import time
import zipfile
from typing import Iterator,Any
from .portable import read,write,raw,sha,verify_tree
from . import runtime,cohort_checkpoint
from .full_cohort import measurements


def authorize(receipt: dict, manifest: dict, action: str, *, historic: bool=False) -> None:
    """One consolidated owner receipt; fail before private data or GPU operations."""
    try:
        now=datetime.now(timezone.utc);start=datetime.fromisoformat(receipt['approved_at']);end=datetime.fromisoformat(receipt['expires_at'])
        valid=(receipt['approved'] is True and bool(receipt['owner']) and receipt['action']=='fiqa_full_cohort'
            and (historic or start<=now<=end) and (end-start).total_seconds()<=7*86400
            and all(receipt[k] is True for k in ('protocol_approved','fiqa_authorized','cohort_approved',
                'provenance_limitations_acknowledged','private_dataset','private_notebook','internet_disabled','free_gpu_only'))
            and receipt['external_generation'] is False and receipt['modal_deployment_authorized'] is False
            and receipt['dataset']==manifest['dataset']=='fiqa' and receipt['split']=='TEST'
            and all(receipt[k]==manifest[k] for k in ('protocol_sha256','cohort_manifest_sha256','source_identity','eligible_ids_sha256'))
            and receipt['input_manifest_sha256']==hashlib.sha256(raw(manifest)).hexdigest()
            and receipt['eligible_query_count']==manifest['cohort_count']
            and receipt['source_sha256']==manifest['cohort_sources_sha256'])
        if action=='transfer':valid=valid and receipt['private_query_transfer_authorized'] is True
        elif action=='gpu':valid=(valid and receipt['kaggle_gpu_execution_authorized'] is True and receipt['free_quota_confirmed'] is True
            and receipt['max_session_seconds']==42000 and receipt['cumulative_runtime_limit_seconds']==86400)
        elif action=='evaluate':valid=valid and receipt['local_qrels_evaluation_authorized'] is True
        else:valid=False
    except (KeyError,ValueError,TypeError):valid=False
    if not valid:raise ValueError('EXPLICIT_CONSOLIDATED_FIQA_APPROVAL_REQUIRED')


def private_cases(archive: Path, manifest: dict, receipt: dict) -> list[dict]:
    """The sealed BIN contains exact eligible queries only; never qrels."""
    if sha(archive)!=receipt['private_archive_sha256']:raise ValueError('PRIVATE_ARCHIVE_SHA256')
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist())!=['cases.json','private_manifest.json']:raise ValueError('PRIVATE_MEMBERS')
        if sum(i.file_size for i in z.infolist())>8*1024**2:raise ValueError('PRIVATE_INPUT_SIZE')
        data=z.read('cases.json');private=json.loads(z.read('private_manifest.json'))
    if private['input_manifest_sha256']!=receipt['input_manifest_sha256'] or private['cohort_manifest_sha256']!=manifest['cohort_manifest_sha256']:
        raise ValueError('PRIVATE_SCOPE_MISMATCH')
    if hashlib.sha256(data).hexdigest()!=receipt['cases_sha256'] or private['cases_sha256']!=receipt['cases_sha256']:raise ValueError('PRIVATE_CASES_HASH')
    cases=json.loads(data)
    if (len(cases)!=manifest['cohort_count'] or len({c['query_id'] for c in cases})!=len(cases)
        or any(set(c)!={'query_id','query'} or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',c['query_id'])
            or not isinstance(c['query'],str) or not 0<len(c['query'])<=4096 for c in cases)):raise ValueError('FULL_COHORT_CONTRACT')
    ids=[c['query_id'] for c in cases]
    if hashlib.sha256(json.dumps(ids,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=manifest['eligible_ids_sha256']:
        raise ValueError('ORDERED_COHORT_HASH')
    return cases


def rows(checkpoint: Path, manifest: dict, ids: list[str]) -> Iterator[Any]:
    """Stream original FinalTrial records and reject duplicate/unknown dispatch."""
    from ..evaluation.final_protocol import FinalTrial,arms,configuration
    frozen={a['id']:a for a in arms(configuration())};starts=Counter();finished=set()
    identity=read(checkpoint/'checkpoint_identity.json')
    if identity['input_manifest_sha256']!=hashlib.sha256(raw(manifest)).hexdigest():raise ValueError('CHECKPOINT_INPUT_HASH')
    for directory in sorted(checkpoint.glob('batch-*')):
        index=int(directory.name.removeprefix('batch-'))
        if directory.name!=f'batch-{index:02d}' or not 0<=index<(len(ids)+9)//10:raise ValueError('BATCH_SCOPE')
        meta=read(directory/'manifest.json');allowed=set(ids[index*10:(index+1)*10])
        if (meta['dataset']!=manifest['dataset'] or meta['split']!='TEST' or meta['platform']!='kaggle'
            or meta['source_sha256']!=manifest['source_identity'] or meta['protocol_sha256']!=manifest['protocol_sha256']
            or meta['checkpoint_identity_sha256']!=hashlib.sha256(raw(identity)).hexdigest()
            or meta['resource_sha256']!=manifest['files']['resources/registration.json']['sha256']):raise ValueError('BATCH_IDENTITY')
        if not (directory/'trials.jsonl').exists():continue
        with (directory/'trials.jsonl').open(encoding='utf-8') as f:
            while line:=f.readline(4*1024**2+1):
                if len(line)>4*1024**2:raise ValueError('TRIAL_SIZE_LIMIT')
                event=json.loads(line);key=event['key']
                if event['state']=='started':
                    starts[key]+=1
                    if starts[key]!=1:raise ValueError('REPEATED_TRIAL_DISPATCH')
                    continue
                if event['state']!='completed' or key in finished or starts[key]!=1:raise ValueError('INVALID_TRIAL_LEDGER')
                row=FinalTrial.model_validate(event['trial'])
                if (row.dataset!=manifest['dataset'] or row.split!='TEST' or row.query_id not in allowed
                    or row.arm not in frozen or row.cache not in ('cold','warm') or row.cap!=frozen[row.arm]['cap']
                    or key!=f'{row.query_id}:{row.cache}:{row.arm}'):raise ValueError('OUT_OF_COHORT_TRIAL')
                if row.status=='uncertain':raise ValueError('UNCERTAIN_DISPATCH_NO_RETRY')
                finished.add(key);yield row
    if set(starts)!=finished:raise ValueError('UNCERTAIN_DISPATCH_NO_RETRY')


def state(checkpoint: Path, manifest: dict, ids: list[str]) -> tuple[int,dict[int,int]]:
    """Count known keys without retaining large private trace objects."""
    lookup={q:i//10 for i,q in enumerate(ids)};counts=Counter();total=0
    for row in rows(checkpoint,manifest,ids):counts[lookup[row.query_id]]+=1;total+=1
    return total,dict(counts)


def resource(package: Path) -> tuple:
    """Reuse the registered AG5.3 owner, model loader and corpus-only BM25 builder."""
    from ..api.research_resources import ResearchSpec
    from ..resources.bm25_owner import prepare_owner
    from ..cloud.gpu import SharedModels
    root=package/'resources';row=read(root/'registration.json');dataset=row['dataset']
    row.update(workspace=root,corpus_path=root/row['corpus_path'],dense_cache=root/row['dense_cache'],model_roots=tuple(root/p for p in row['model_roots']))
    for kind in ('dense_model','ce_model'):row[kind]=dict(row[kind],local_snapshot=str(root/row[kind]['local_snapshot']))
    spec=ResearchSpec(**row);owner=prepare_owner(spec,approved=True);models=SharedModels()
    owner.registrations[dataset].model_loader=models.loader
    return owner.initialize(dataset),models,owner


def run(package: Path, queries: Path, receipt_path: Path, checkpoint: Path, output: Path) -> dict:
    """All authorized batches automatically; no scientific policy in this wrapper."""
    manifest=read(package/'input_manifest.json');receipt=read(receipt_path);authorize(receipt,manifest,'gpu')
    verify_tree(package,manifest);runtime.offline();cases=private_cases(queries,manifest,receipt);ids=[c['query_id'] for c in cases]
    env=runtime.environment(manifest['environment']);receipt_sha=sha(receipt_path)
    identity=dict(input_manifest_sha256=hashlib.sha256(raw(manifest)).hexdigest(),protocol_sha256=manifest['protocol_sha256'],
        cohort_manifest_sha256=manifest['cohort_manifest_sha256'],source_identity=manifest['source_identity'],
        cases_sha256=receipt['cases_sha256'],campaign_receipt_sha256=receipt_sha,environment=env)
    if checkpoint.exists():
        if read(checkpoint/'checkpoint_identity.json')!=identity:raise ValueError('CHECKPOINT_EXECUTION_IDENTITY_CHANGED')
    else:write(checkpoint/'checkpoint_identity.json',identity)
    starts={p.name.removesuffix('.started.json') for p in checkpoint.glob('session-*.started.json')}
    ends={p.name.removesuffix('.completed.json') for p in checkpoint.glob('session-*.completed.json')}
    if starts!=ends or (checkpoint/'owner.lock').exists():raise ValueError('UNCERTAIN_SESSION_NO_RESET')
    total,counts=state(checkpoint,manifest,ids);expected=len(ids)*30
    if total==expected:return dict(status='COHORT_ALREADY_COMPLETE',**cohort_checkpoint.export(checkpoint,output))
    spent=sum(read(p)['elapsed_seconds'] for p in checkpoint.glob('session-*.completed.json'))
    budget=receipt['cumulative_runtime_limit_seconds']-spent
    if budget<300:raise ValueError('CAMPAIGN_TIME_RESERVATION_EXHAUSTED')
    segment=hashlib.sha256(raw(dict(receipt=receipt_sha,completed=total,prior_sessions=len(ends)))).hexdigest()
    prefix=checkpoint/('session-'+segment)
    with (checkpoint/'owner.lock').open('x') as f:f.write('SINGLE_FLIGHT_NO_AUTOMATIC_RESET')
    write(Path(str(prefix)+'.started.json'),dict(receipt_sha256=receipt_sha,completed_before=total))
    begin=time.monotonic();initial=total;status='UNCERTAIN_STOP';error=None;measured={};init=None
    try:
        from ..evaluation.runner import run_batch
        from ..evaluation.worker import EngineWorker
        from ..evaluation.final_protocol import configuration
        initialized,models,owner=resource(package);init=time.monotonic()-begin
        worker=EngineWorker(initialized,configuration(),capture_trace=True);stop=False
        for index in range((len(ids)+9)//10):
            batch=cases[index*10:(index+1)*10];wanted=len(batch)*30;count=counts.get(index,0)
            while count<wanted:
                remaining=min(budget,receipt['max_session_seconds'])-(time.monotonic()-begin)-600
                if remaining<240:stop=True;break
                values=run_batch(batch,worker,checkpoint/f'batch-{index:02d}',dataset=manifest['dataset'],split='TEST',
                    identity=dict(platform='kaggle',checkpoint_identity_sha256=hashlib.sha256(raw(identity)).hexdigest(),
                        source_sha256=manifest['source_identity'],resource_sha256=manifest['files']['resources/registration.json']['sha256'],
                        input_sha256=hashlib.sha256(raw(batch)).hexdigest()),seconds=1200,remaining_seconds=min(1200,remaining),final_protocol=True)
                if any(r.status=='uncertain' for r in values):raise ValueError('UNCERTAIN_TRIAL_NO_RETRY')
                if len(values)<=count:stop=True;break
                count=len(values);counts[index]=count
            if stop:break
        total,counts=state(checkpoint,manifest,ids)
        status='COHORT_COMPLETE' if total==expected else 'CLEAN_PARTIAL_CHECKPOINT';measured=measurements(models)
    except BaseException as exc:
        error=type(exc).__name__
        if isinstance(exc,KeyboardInterrupt):
            try:total,counts=state(checkpoint,manifest,ids);status='CLEAN_INTERRUPTED_CHECKPOINT'
            except BaseException:status='UNCERTAIN_STOP'
    finally:
        if status!='UNCERTAIN_STOP':
            write(Path(str(prefix)+'.completed.json'),dict(status=status,elapsed_seconds=time.monotonic()-begin,
                initialization_seconds=init,total_measured_trials=total,new_measured_trials=total-initial,
                environment=env,external_generation=False,actual_billed_usd=None,**measured))
            (checkpoint/'owner.lock').unlink()
        exported=cohort_checkpoint.export(checkpoint,output)
    return dict(status=status,safe_error_type=error,completed_trials=total,expected_trials=expected,**exported)
