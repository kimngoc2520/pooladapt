"""Durable cumulative reservation admission; never refund uncertain cloud work."""
from __future__ import annotations
from datetime import datetime,timezone
from decimal import Decimal,InvalidOperation
import json
import os
from pathlib import Path
from typing import Any
from .protocol import sha
from .final_protocol import CONFIG

ROOT=Path(__file__).resolve().parents[3]
LEDGER_ROOT=ROOT/'results/improvement_3/ag5/ag5_5_final'


def reserve(action: dict[str,Any], action_path: Path, kind: str) -> dict[str,Any]:
    """Consume one approved action before builds, POSTs or deployment mutations.

    This gate supplements individual approvals. Its fixed per-dataset ledger
    persists across renewals and source versions. No automatic refund/reset.
    Exclusive-file admission serializes the local dispatcher; a crash preserves
    its lock and requires owner reconciliation rather than an unsafe retry.
    """
    try:
        budget_path=Path(action['cumulative_budget_receipt'])
        budget=json.loads(budget_path.read_text())
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(budget['approved_at'])).total_seconds()
        dataset=budget['dataset']
        limit=Decimal(str(budget['max_cumulative_reservation_usd']))
        count=budget['cohort_query_count'];batches=budget['planned_batch_count']
        overhead=Decimal(str(budget['verified_overhead_usd']))
        planned=Decimal('.25')*batches+Decimal('.15')+overhead
        valid=(budget.get('approved') is True and bool(budget.get('owner')) and 0<=age<=3600
            and dataset in ('scifact','fiqa') and action.get('dataset',dataset)==dataset
            and budget.get('workspace')==action.get('workspace')=='mth1805'
            and budget.get('environment')==action.get('environment')=='main'
            and budget.get('app')==action.get('app')=='pooladapt-api'
            and budget.get('protocol_sha256')==action.get('protocol_sha256')==sha(CONFIG)
            and budget.get('source_sha256')==action.get('source_sha256')
            and budget.get('resource_sha256')==action.get('resource_sha256')
            and budget.get('billing_enabled') is True
            and type(count) is int and count>0 and type(batches) is int and batches>=(count+9)//10
            and overhead.is_finite() and overhead>=0 and planned<=limit
            and len(budget.get('cohort_manifest_sha256',''))==64
            and (kind!='benchmark' or budget['cohort_manifest_sha256']==action.get('cohort_manifest_sha256'))
            and limit.is_finite() and 0<limit<=Decimal('10')
            and Decimal(str(budget['available_credit_usd'])).is_finite()
            and Decimal(str(budget['available_credit_usd']))>=limit)
        if kind=='deployment':amount=Decimal(str(action['overhead_reservation_usd']))
        elif kind in ('live_validation','benchmark'):amount=Decimal(str(action['max_estimated_usd']))
        else:raise ValueError('UNKNOWN_RESERVATION_KIND')
        valid=valid and amount.is_finite() and amount>0 and (kind!='deployment' or amount<=overhead)
    except (KeyError,TypeError,ValueError,InvalidOperation,OSError):
        raise ValueError('FRESH_CUMULATIVE_BUDGET_APPROVAL_REQUIRED') from None
    if not valid:raise ValueError('FRESH_CUMULATIVE_BUDGET_APPROVAL_REQUIRED')
    LEDGER_ROOT.mkdir(parents=True,exist_ok=True)
    lock=LEDGER_ROOT/(dataset+'-reservation.lock')
    ledger=LEDGER_ROOT/(dataset+'-reservations.jsonl')
    # An uncertain lock is deliberately not removed on exceptional completion.
    with lock.open('x') as handle:
        handle.write('RESERVATION_ADMISSION_STARTED');handle.flush();os.fsync(handle.fileno())
    rows=[json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    identity=sha(action_path)
    amounts=[Decimal(str(row['reserved_usd'])) for row in rows]
    if any(not value.is_finite() or value<=0 for value in amounts):raise ValueError('CORRUPT_RESERVATION_LEDGER')
    spent=sum(amounts,Decimal('0'))
    if not spent.is_finite() or spent<0:raise ValueError('CORRUPT_RESERVATION_LEDGER')
    if any(row['action_receipt_sha256']==identity for row in rows):
        lock.unlink()
        raise ValueError('ACTION_ALREADY_RESERVED_NO_AUTOMATIC_RETRY')
    if spent+amount>limit:
        lock.unlink()
        raise ValueError('CUMULATIVE_RESERVATION_LIMIT_STOP_BEFORE_BILLABLE_ACTION')
    row=dict(action=kind,action_receipt_sha256=identity,budget_receipt_sha256=sha(budget_path),
        dataset=dataset,reserved_usd=str(amount),cumulative_reserved_usd=str(spent+amount),
        protocol_sha256=action['protocol_sha256'],source_sha256=action['source_sha256'],
        state='RESERVED_UNKNOWN_UNTIL_RECONCILED_NO_AUTOMATIC_REFUND')
    with ledger.open('a') as handle:
        handle.write(json.dumps(row,sort_keys=True)+'\n');handle.flush();os.fsync(handle.fileno())
    lock.unlink()
    return row
