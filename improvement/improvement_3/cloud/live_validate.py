"""Separately authorized minimal lifecycle/AUTO validation, no automatic retries."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen
from ..evaluation.protocol import sha, estimate
from ..evaluation.final_protocol import CONFIG
from ..evaluation.launch import source_identity

QUERY='How do immune cells respond to inflammatory signals?'


def verify_decisions(value: dict, recorded: dict, mode: str) -> None:
    """Check recorded pool-feature influence without searching for favorable queries."""
    from ..agent.auto import load_policy
    policy=load_policy()
    for decision in value['auto_decisions']:
        overlap=decision['top20_jaccard']
        required=1 if mode=='AUTO_STABILITY' else None if overlap is None else 1 if overlap>=policy['threshold'] else 2
        if (decision['threshold']!=policy['threshold'] or decision['mode']!=mode
            or decision['required_stable_transitions']!=required
            or (decision['stop_reason']=='AUTO_STABLE_RANKING'
                and (required is None or decision['observed_stable_transitions']<required))):
            raise ValueError('LIVE_POOL_FEATURE_OR_STOPPING_MISMATCH')
    if value['auto_decisions']!=recorded['auto_decisions']:
        raise ValueError('LIVE_DECISION_TRACE_MISMATCH')


def verify_cuda(gpu: dict) -> None:
    """Require actual guarded CUDA CE success, not GPU availability alone."""
    if (gpu.get('available') is not True or not gpu.get('model_devices')
        or any(not device.startswith('cuda') for device in gpu['model_devices'])
        or gpu.get('inference_totals',{}).get('cross_encoder',{}).get('successful',0)<=0
        or not any(e.get('kind')=='cross_encoder' and e.get('successful',0)>0
                   and str(e.get('device','')).startswith('cuda') for e in gpu.get('events',[]))):
        raise ValueError('LIVE_CUDA_INFERENCE_NOT_VERIFIED')


def prepare(path: Path) -> dict:
    """Bind exactly one SciFact admission and two 20-pair experimental queries."""
    from .modal_app import MANIFEST_SHA256
    r=json.loads(path.read_text())
    try:
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(r['approved_at'])).total_seconds()
        rate=r['verified_rate_usd_per_second']
        valid=(r.get('approved') is True and bool(r.get('owner')) and 0<=age<=3600
            and r.get('action')=='scifact_lifecycle_auto_once'
            and r.get('workspace')=='mth1805' and r.get('environment')=='main'
            and r.get('app')=='pooladapt-api' and r.get('source_sha256')==source_identity()
            and r.get('protocol_sha256')==sha(CONFIG) and r.get('billing_enabled') is True
            and r.get('resource_sha256')==MANIFEST_SHA256
            and r.get('external_generation') is False
            and r.get('deployment_verified') is True
            and math.isfinite(rate) and rate>=estimate(1)
            and rate*600<=r['max_estimated_usd']<=.15
            and math.isfinite(r['available_credit_usd'])
            and r['available_credit_usd']>=r['max_estimated_usd'])
    except (KeyError,TypeError,ValueError):valid=False
    if not valid:raise ValueError('SEPARATE_LIVE_VALIDATION_APPROVAL_REQUIRED')
    return r


def main() -> None:
    """Persist a consumed local ledger before the first HTTP dispatch.

    Timeout/HTTP failure leaves the ledger consumed and halts; no replay or
    credential creation, deployment, token counting or LLM generation occurs.
    """
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();r=prepare(args.receipt)
    from ..evaluation.reservations import reserve
    reserve(r,args.receipt,'live_validation')
    from .connect import load_connection
    args.output.mkdir(parents=True,exist_ok=True)
    ledger=args.output/'consumed.json'
    with ledger.open('x') as handle:json.dump(dict(receipt_sha256=sha(args.receipt),state='STARTED_NO_AUTOMATIC_RETRY'),handle)
    load_connection()
    expected='https://mth1805--pooladapt-api-backend.us-east.modal.run'
    if os.environ['POOLADAPT_BACKEND_URL'].rstrip('/')!=expected:raise ValueError('ENDPOINT_MISMATCH')
    started=time.monotonic();summaries=[]
    def call(route: str, body: dict | None = None) -> dict:
        if time.monotonic()-started>360:raise ValueError('LIVE_VALIDATION_DEADLINE')
        request=Request(expected+'/'+route,data=None if body is None else json.dumps(body).encode(),
            headers={'Content-Type':'application/json','Modal-Key':os.environ['POOLADAPT_MODAL_KEY'],
                     'Modal-Secret':os.environ['POOLADAPT_MODAL_SECRET']},method='GET' if body is None else 'POST')
        with urlopen(request,timeout=min(180,540-(time.monotonic()-started))) as response:
            return json.load(response)
    ready=call('cloud/ready/scifact',{})
    if not ready.get('scifact',{}).get('operational'):
        raise ValueError('SCIFACT_NOT_OPERATIONAL')
    for mode in ('AUTO','AUTO_STABILITY'):
        value=call('query',dict(query=QUERY,corpus_id='scifact',strategy_id=mode,
            limits=dict(logical_ce_pairs=20,ce_attempt_pairs=20,selection_rounds=5,
                        retrieval_iterations=1,duration_ms=120000),
            generation_mode='evidence_only',allow_fallback=False))
        trace=call('trace/'+value['request_id'])
        usage=value['usage'];recorded=trace['engine_trace']
        verify_decisions(value,recorded,mode)
        if value['evidence_assessment']['status']=='UNKNOWN' and value['status']!='abstained':
            raise ValueError('LIVE_UNKNOWN_EVIDENCE_CONTRACT_VIOLATION')
        if (value['status'] not in ('abstained','evidence_only') or not recorded['trace_complete'] or usage['logical_spent']>20
            or usage['ce_attempts_dispatched']>20 or usage['llm_calls']!=0
            or not value['auto_decisions'] or value['auto_decisions']!=recorded['auto_decisions']
            or any(usage[k]!=recorded['final_budget'][k] for k in ('logical_spent','ce_attempts_dispatched'))):
            raise ValueError('LIVE_ACCOUNTING_OR_TRACE_MISMATCH')
        summaries.append(dict(mode=mode,request_id=value['request_id'],status=value['status'],
            reason=value['termination_reason'],usage=usage,latency_ms=value['latency_ms'],
            trace_complete=True,evidence_status=value['evidence_assessment']['status']))
    evidence=call('cloud/evidence')
    verify_cuda(evidence['gpu'])
    if summaries[-1]['usage']['cache_hits']<=0:raise ValueError('LIVE_CACHE_REUSE_NOT_VERIFIED')
    seconds=time.monotonic()-started
    with (args.output/'result.json').open('x') as handle:json.dump(dict(status='PASS',queries=summaries,
        elapsed_seconds=seconds,estimated_compute_usd=r['verified_rate_usd_per_second']*(seconds+60),
        actual_billed_usd=None,scope='client elapsed plus idle tail; not invoice',
        gpu=evidence['gpu'],resource_readiness=evidence['resource_readiness'],
        interpretation='cap20 checks policy branch and budget; no before-cap savings claim'),handle,indent=2)


if __name__=='__main__':main()
