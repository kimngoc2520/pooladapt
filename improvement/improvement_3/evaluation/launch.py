"""Pre-build authorization boundary for a future AG5.5 Modal batch."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .protocol import authorize, estimate, sha


def source_identity() -> str:
    """Hash the same exact source allowlist used by the cloud image, offline."""
    from ..cloud.modal_app import ROOT, source_files
    rows={p.relative_to(ROOT).as_posix():sha(p) for p in source_files(ROOT)}
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()


def prepare(receipt_path: Path) -> tuple[dict, dict]:
    """Validate owner, immutable cohort, budget and billing before image build."""
    from ..cloud.modal_app import MANIFEST_SHA256
    receipt=json.loads(receipt_path.read_text())
    input_path=Path(receipt['input_path'])
    age=(datetime.now(timezone.utc)-datetime.fromisoformat(receipt['approved_at'])).total_seconds()
    rate=receipt.get('verified_rate_usd_per_second',0)
    if (not 0 <= age <= 3600 or receipt.get('workspace')!='mth1805' or receipt.get('environment')!='main'
        or receipt.get('app')!='pooladapt-api' or receipt.get('billing_enabled') is not True
        or receipt.get('available_credit_usd',0)<receipt['max_estimated_usd']
        or not math.isfinite(rate) or rate<estimate(1)
        or not math.isfinite(receipt.get('available_credit_usd',0))
        or rate*(receipt['max_seconds']+60)>receipt['max_estimated_usd']):
        raise ValueError('FRESH_BILLING_AND_COMPUTE_APPROVAL_REQUIRED')
    authorize(receipt_path,input_path,split=receipt['split'],dataset=receipt['dataset'],
        source_sha256=source_identity(),resource_sha256=MANIFEST_SHA256)
    data=json.loads(input_path.read_text())
    if set(data)!={'cases','qrels'} or not 0<len(data['cases'])<=receipt['max_queries']:
        raise ValueError('COHORT_FORMAT_OR_LIMIT')
    if any(set(c)!={'query_id','query'} for c in data['cases']):raise ValueError('QUERY_ONLY_CASES')
    if set(data['qrels'])!={c['query_id'] for c in data['cases']}:raise ValueError('QREL_COHORT_MISMATCH')
    return receipt,data


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt',type=Path,required=True)
    args=parser.parse_args()
    prepare(args.receipt)  # Do not invoke Modal before all release checks pass.
    env=os.environ.copy();env['POOLADAPT_AG55_RECEIPT']=str(args.receipt.resolve())
    subprocess.run([sys.executable,'-m','modal','run','--env','main','-m',
        'improvement.improvement_3.cloud.benchmark'],check=True,env=env)


if __name__=='__main__':main()
