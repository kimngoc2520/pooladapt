"""One approved in-place PoolAdapt update; no resource uploads or token changes."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
from ..evaluation.launch import source_identity
from ..evaluation.final_protocol import CONFIG, configuration
from ..evaluation.protocol import sha


def target(rows: list[dict], expected_app_id: str) -> None:
    """Validate the installed CLI's lowercase JSON contract before stopping."""
    matches=[row for row in rows if row.get('description')=='pooladapt-api']
    if (len(matches)!=1 or matches[0].get('app_id')!=expected_app_id
        or matches[0].get('state')!='deployed' or str(matches[0].get('tasks'))!='0'):
        raise ValueError('EXPECTED_IDLE_POOLADAPT_APP_REQUIRED')


def prepare(path: Path) -> dict:
    """Require fresh deployment and overhead approval before any remote action."""
    from .modal_app import MANIFEST_SHA256
    configuration()
    r=json.loads(path.read_text())
    try:
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(r['approved_at'])).total_seconds()
        valid=(r.get('approved') is True and bool(r.get('owner')) and 0<=age<=3600
            and r.get('action')=='replace_pooladapt_api_once'
            and r.get('workspace')=='mth1805' and r.get('environment')=='main'
            and r.get('app')=='pooladapt-api' and bool(r.get('expected_app_id'))
            and r.get('source_sha256')==source_identity()
            and r.get('protocol_sha256')==sha(CONFIG)
            and r.get('resource_sha256')==MANIFEST_SHA256
            and r.get('owner_confirmed_no_active_requests') is True
            and r.get('billing_enabled') is True
            and math.isfinite(r['overhead_reservation_usd']) and r['overhead_reservation_usd']>0
            and math.isfinite(r['available_credit_usd'])
            and r['available_credit_usd']>=r['overhead_reservation_usd'])
    except (KeyError,TypeError,ValueError):valid=False
    if not valid:raise ValueError('FRESH_DEPLOYMENT_AND_OVERHEAD_APPROVAL_REQUIRED')
    return r


def main() -> None:
    """Verify target workspace/app, stop only that writer, deploy once.

    Stopping the named PoolAdapt app avoids overlapping Volume-backed writers.
    A failed replacement is reported; it is never automatically retried.
    """
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt',type=Path,required=True)
    args=parser.parse_args();r=prepare(args.receipt)
    import modal
    workspace=modal.Workspace.from_context();workspace.hydrate()
    if workspace.name!='mth1805':raise ValueError('WORKSPACE_MISMATCH')
    base=[sys.executable,'-m','modal']
    listing=subprocess.run(base+['app','list','--env','main','--json'],check=True,capture_output=True,text=True)
    rows=json.loads(listing.stdout)
    target(rows,r['expected_app_id'])
    from ..evaluation.reservations import reserve
    reserve(r,args.receipt,'deployment')
    with args.receipt.with_suffix('.consumed.json').open('x') as handle:
        json.dump(dict(receipt_sha256=sha(args.receipt),state='DEPLOY_STARTED_NO_AUTOMATIC_RETRY'),handle)
    subprocess.run(base+['app','stop','--env','main',r['expected_app_id']],check=True)
    subprocess.run(base+['deploy','--env','main','-m','improvement.improvement_3.cloud.modal_app'],check=True)


if __name__=='__main__':main()
