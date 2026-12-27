"""Sequential bounded trials with durable start/completion checkpoints, no retries."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable

from .protocol import CONFIG, arms, estimate, proposal, sha
from .schema import Trial


def append(path: Path, row: dict[str, Any], commit: Callable[[], None]) -> None:
    """Persist BEFORE dispatch and after completion; never overwrite a trial."""
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
        handle.flush(); os.fsync(handle.fileno())
    commit()


def run_batch(cases: list[dict[str, str]], worker: Any, output: Path, *, dataset: str,
              split: str, identity: dict[str, Any], seconds: float = 1200,
              remaining_seconds: float | None = None,
              commit: Callable[[], None] = lambda: None,
              final_protocol: bool = False) -> list[Trial]:
    """Resume completed trials, halt on unknown dispatch; no qrels reach worker.

    Caller verifies resource/source/cohort release before passing non-synthetic
    queries. This low-level function does not load files or construct models.
    """
    c = proposal()
    protocol_path, schedule_arms, trial_type = CONFIG, arms, Trial
    if final_protocol:
        from .final_protocol import CONFIG as protocol_path, configuration, arms as schedule_arms, FinalTrial
        c, trial_type = configuration(), FinalTrial
    if not 0 < len(cases) <= c['max_queries_per_batch'] or not 0 < seconds <= c['max_batch_seconds']:
        raise ValueError('BATCH_LIMIT')
    if len({case['query_id'] for case in cases}) != len(cases) or any(not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',case['query_id']) for case in cases):
        raise ValueError('DUPLICATE_QUERY_ID')
    if any(set(case) != {'query_id','query'} or not 0 < len(case['query']) <= 4096 for case in cases):
        raise ValueError('QUERY_ONLY_INPUT_REQUIRED')
    output.mkdir(parents=True, exist_ok=True)
    manifest = {**identity, 'schema_version':'ag5.4-run-v1', 'protocol_sha256':sha(protocol_path),
        'cohort_sha256':hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest(),
        'dataset':dataset,'split':split, 'seconds':seconds}
    manifest_path=output/'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('RESUME_IDENTITY_MISMATCH')
    else:
        with manifest_path.open('x') as handle:
            json.dump(manifest,handle,sort_keys=True,allow_nan=False);handle.flush();os.fsync(handle.fileno())
        commit()
    ledger=output/'trials.jsonl'
    history=[json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    started={row['key'] for row in history if row['state']=='started'}
    completed={row['key']:trial_type.model_validate(row['trial']) for row in history if row['state']=='completed'}
    if started-set(completed):
        raise ValueError('UNCERTAIN_TRIAL_NO_AUTOMATIC_RETRY')
    if any(row.status == 'uncertain' for row in completed.values()):
        raise ValueError('UNCERTAIN_OUTCOME_REQUIRES_OWNER_RECONCILIATION')
    schedule=[]
    rng=random.Random(c['seed'])
    for case in sorted(cases,key=lambda x:x['query_id']):
        for cache in c['cache_conditions']:
            regular=[a for a in schedule_arms(c) if not a['replay']];rng.shuffle(regular)
            schedule.extend((case,cache,a) for a in regular)
            schedule.extend((case,cache,a) for a in schedule_arms(c) if a['replay'])
    begin=time.monotonic()
    for case,cache,arm in schedule:
        key=f"{case['query_id']}:{cache}:{arm['id']}"
        if key in completed:
            continue
        # Allow full per-request deadline plus one warm seed before dispatch.
        if time.monotonic()-begin + (240 if cache=='warm' else 120) > (seconds if remaining_seconds is None else remaining_seconds):
            break
        append(ledger,{'state':'started','key':key},commit)
        before=time.monotonic()
        base=dict(query_id=case['query_id'],dataset=dataset,split=split,arm=arm['id'],cache=cache,cap=arm['cap'])
        try:
            matched_k=None
            if arm['replay']:
                target=completed[f"{case['query_id']}:{cache}:S3-{arm['cap']}"]
                matched_k=target.usage['logical_spent'] if target.usage else None
                if target.status in ('failed','timed_out','uncertain') or matched_k not in (10,20,30,50,100):
                    trial=trial_type(**base,status='unavailable',reason='MATCHED_REPLAY_UNAVAILABLE',matched=False)
                else:
                    value=worker.execute(case['query'],arm,cache,matched_k=matched_k)
                    trial=trial_type(**base,**value,matched=value['usage']['logical_spent']==matched_k)
            else:
                trial=trial_type(**base,**worker.execute(case['query'],arm,cache))
        except Exception:
            # Dispatch may have happened. Do not fabricate usage or retry.
            trial=trial_type(**base,status='uncertain',reason='WORKER_OUTCOME_UNKNOWN',engine_elapsed_ms=(time.monotonic()-before)*1000)
        append(ledger,{'state':'completed','key':key,'trial':trial.model_dump()},commit)
        completed[key]=trial
        if trial.status == 'uncertain':
            break
    return list(completed.values())


def main() -> None:
    """Only plan or synthetic CLI execution; real input requires cloud release."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['plan','fixture'])
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.command=='plan':
        print(json.dumps({'protocol_sha256':sha(CONFIG),'status':'OWNER_APPROVAL_REQUIRED',
            'arms':arms(proposal()),'max_batch_reservation_usd':estimate(1260),
            'frozen_test':'LOCKED'},indent=2));return
    if args.output is None:parser.error('--output required')
    from ..tests.test_api import resources
    from .worker import EngineWorker
    resource=resources()
    cases=[{'query_id':'fixture-001','query':'alpha independently authored synthetic demonstration'}]
    rows=run_batch(cases,EngineWorker(resource,proposal()),args.output,dataset='synthetic',split='synthetic',
        identity={'source':'synthetic-fixture','resource':'synthetic-fixture'})
    print(json.dumps({'status':'SYNTHETIC_ONLY','trials':len(rows),'output':str(args.output)}))


if __name__=='__main__':main()
