"""Fresh, version-bound AG5.5 approval before any cohort read or Modal build."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from .final_protocol import CONFIG, configuration
from .protocol import sha, estimate
from .launch import source_identity


def prepare(path: Path) -> tuple[dict, dict]:
    """Owner attests the exact cohort, split, query IDs and billing allocation.

    Receipt validation deliberately precedes opening even the named input file.
    Receipts are auditable release controls, not cryptographic authentication.
    """
    from ..cloud.modal_app import MANIFEST_SHA256
    receipt=json.loads(path.read_text())
    c=configuration()
    try:
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(receipt['approved_at'])).total_seconds()
        rate=receipt['verified_rate_usd_per_second']
        count=receipt['max_queries']
        reservation=receipt['max_estimated_usd']
        valid=(receipt.get('approved') is True and bool(receipt.get('owner'))
            and 0<=age<=3600 and receipt.get('workspace')=='mth1805'
            and receipt.get('environment')=='main' and receipt.get('app')=='pooladapt-api'
            and receipt.get('protocol_sha256')==sha(CONFIG)
            and receipt.get('source_sha256')==source_identity()
            and receipt.get('resource_sha256')==MANIFEST_SHA256
            and receipt.get('dataset') in ('scifact','fiqa')
            and receipt.get('split') in ('development','TEST')
            and (receipt['split']!='TEST' or receipt.get('frozen_test_release') is True)
            and receipt.get('scientific_protocol_approved') is True
            and receipt.get('auto_exploratory_only') is True
            and receipt.get('external_generation') is False
            and receipt.get('billing_enabled') is True
            and type(count) is int and 0<count<=c['max_queries_per_batch']
            and 0<receipt['max_seconds']<=1200 and 0<reservation<=.25
            and math.isfinite(rate) and rate>=estimate(1)
            and rate*(receipt['max_seconds']+60)<=reservation
            and math.isfinite(receipt['available_credit_usd'])
            and receipt['available_credit_usd']>=reservation
            and type(receipt.get('query_ids')) is list
            and len(set(receipt['query_ids']))==len(receipt['query_ids'])==count
            and bool(receipt.get('cohort_manifest_sha256'))
            and (receipt['dataset']!='fiqa' or receipt.get('separate_fiqa_authorization') is True))
    except (KeyError,TypeError,ValueError):
        valid=False
    if not valid:raise ValueError('FRESH_FINAL_PROTOCOL_COHORT_AND_COMPUTE_APPROVAL_REQUIRED')
    input_path=Path(receipt['input_path'])
    if str(input_path.resolve())!=receipt['input_path'] or sha(input_path)!=receipt['input_sha256']:
        raise ValueError('COHORT_HASH_OR_PATH_MISMATCH')
    data=json.loads(input_path.read_text())
    if (set(data)!={'cases','qrels'} or len(data['cases'])!=count
        or any(set(r)!={'query_id','query'} for r in data['cases'])
        or {r['query_id'] for r in data['cases']}!=set(receipt['query_ids'])
        or set(data['qrels'])!=set(receipt['query_ids'])):
        raise ValueError('EXACT_COHORT_REQUIRED')
    return receipt,data


def main() -> None:
    """One bounded dispatch only; no retry and no implicit TEST discovery."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt',type=Path,required=True)
    args=parser.parse_args()
    receipt,_=prepare(args.receipt)
    from .reservations import reserve
    reserve(receipt,args.receipt,'benchmark')
    env=os.environ.copy();env['POOLADAPT_AG55_RECEIPT']=str(args.receipt.resolve())
    subprocess.run([sys.executable,'-m','modal','run','--env','main','-m',
        'improvement.improvement_3.cloud.final_benchmark'],check=True,env=env)


if __name__=='__main__':main()
