"""Fail-closed release gate; billing evidence is never a guaranteed cost ceiling."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import os
import math
import re
import sqlite3
import time
from contextlib import closing

ROOT = Path(__file__).resolve().parents[3]
RECEIPT = ROOT/'results/improvement_3/ag5/ag5_3b_modal/billing_approval.json'
# Official public rates rechecked 2026-12-27; workspace rates take precedence.
RATE_PER_SECOND = (0.000150 + 2*0.0000131 + 8*0.00000222)*1.75  # pinned us-east
PLANNED_GPU_SECONDS = 1800  # includes cold start, two corpora, tests and idle tail
ESTIMATED_COMPUTE_USD = RATE_PER_SECOND*PLANNED_GPU_SECONDS


def require_billing_receipt() -> dict[str, Any]:
    """Require a fresh, target-specific billing review before remote mutations."""
    if not RECEIPT.is_file():
        raise ValueError('BILLING_CREDITS_AND_TARGET_NOT_VERIFIED')
    receipt = json.loads(RECEIPT.read_text())
    age = (datetime.now(timezone.utc)-datetime.fromisoformat(receipt['verified_at'])).total_seconds()
    if (receipt.get('app') != 'pooladapt-api' or receipt.get('environment') != 'main'
            or receipt.get('workspace') != 'mth1805' or receipt.get('billing_available') is not True
            or receipt.get('available_credit_usd', 0) < 2 or not 0 <= age <= 3600
            or receipt.get('estimated_total_usd', 3) > 2):
        raise ValueError('BILLING_CREDITS_AND_TARGET_NOT_VERIFIED')
    return receipt


def live_approval() -> dict[str, Any] | None:
    """Read a new owner-approved validation scope; historical receipts never enable it."""
    raw = os.environ.get('POOLADAPT_LIVE_APPROVAL_JSON')
    if not raw:
        return None
    value = json.loads(raw)
    now = datetime.now(timezone.utc)
    approved = datetime.fromisoformat(value['approved_at'])
    expires = datetime.fromisoformat(value['expires_at'])
    f75 = value.get('campaign_kind') in ('f75', 'f75d', 'f76', 'f77')
    funding_valid = (value.get('funding_basis') == 'explicit_owner_projected_spend_cap'
                     and value.get('maximum_projected_usd') == ({'f75d':0.80,'f76':1.50,'f77':0.80}.get(value.get('campaign_kind'),1.0))) if f75 else (
        (value.get('billing_verified') is True or value.get('evidence_policy') == 'live-hybrid-evidence-v2'
            and value.get('credit_attestation') == 'last_reported_not_fresh')
        and type(value.get('available_credit_usd')) in (int, float)
        and math.isfinite(value['available_credit_usd'])
        and value['available_credit_usd'] >= value.get('estimated_total_usd', 2))
    if (value.get('approved') is not True or value.get('workspace') != 'mth1805'
            or value.get('environment') != 'main' or value.get('app') != 'pooladapt-api'
            or value.get('expected_app_id') != 'ap-qisH1aGRACwUoReHFU2bHm'
            or any(not re.fullmatch('[a-f0-9]{64}', value.get(key, '')) for key in ('source_sha256', 'resource_sha256'))
            or not re.fullmatch('[a-f0-9]{32}', value.get('authorization_id', ''))
            or approved > now or not 0 < (expires-approved).total_seconds() <= 3600
            or (now > expires and os.environ.get('POOLADAPT_NORMAL_OPERATION') != '1')
            or value.get('source_sha256') != os.environ.get('POOLADAPT_SOURCE_SHA256')
            or value.get('resource_sha256') != os.environ.get('POOLADAPT_RESOURCE_MANIFEST_SHA256')
            or value.get('evidence_policy') not in ('disabled', 'live-exact-coverage-v1', 'live-hybrid-evidence-v2')
            or not funding_valid
            or type(value.get('estimated_total_usd')) not in (int, float)
            or not math.isfinite(value['estimated_total_usd'])
            or not 0 < value.get('estimated_total_usd', 2) < (1.50 if value.get('campaign_kind') == 'f76' else 1)):
        raise ValueError('LIVE_APPROVAL_INVALID')
    if value.get('campaign_kind') == 'f77':
        limits = validation_limits(value)
        if (value.get('external_generation') is not True or value.get('generation_max_tokens') != 1024
                or value.get('evidence_policy') != 'live-hybrid-evidence-v2'
                or value['estimated_total_usd'] > 0.80
                or type(value.get('planned_gpu_seconds')) is not int
                or not limits['gpu_seconds'] <= value['planned_gpu_seconds'] <= 2400
                or value['planned_gpu_seconds']*RATE_PER_SECOND+0.05 > value['estimated_total_usd']):
            raise ValueError('F77_CAMPAIGN_SCOPE_INVALID')
    elif value.get('campaign_kind') == 'f76':
        validation_limits(value)
        if (value.get('planned_gpu_seconds') != 5400 or value.get('external_generation') is not True
                or value.get('generation_max_tokens') != 1024
                or value.get('evidence_policy') != 'live-hybrid-evidence-v2'):
            raise ValueError('F76_CAMPAIGN_SCOPE_INVALID')
    elif value.get('campaign_kind') == 'f75d':
        validation_limits(value)
        if (value.get('planned_gpu_seconds') != 2400 or value.get('external_generation') is not False
                or value['estimated_total_usd'] > 0.80):
            raise ValueError('F75D_CAMPAIGN_SCOPE_INVALID')
    elif value.get('campaign_kind') == 'f75':
        validation_limits(value)
        if (value.get('planned_gpu_seconds') != 3600
                or value.get('external_generation') is not False
                or value.get('dispatch_window_seconds') != 3600):
            raise ValueError('F75_CAMPAIGN_SCOPE_INVALID')
    elif value.get('evidence_policy') == 'live-hybrid-evidence-v2':
        validation_limits(value)
        window=value.get('dispatch_window_seconds',1800)
        projected=value.get('projected_active_gpu_seconds')
        if (type(window) is not int or not 0 < window <= 3600
                or window>1800 and (value.get('planned_gpu_seconds')!=1800
                    or value.get('planning_basis')!='owned_dispatch_intervals_with_cold_idle_metadata_margins'
                    or type(projected) not in (int,float) or not math.isfinite(projected)
                    or not 0 < projected <= 1800 or projected*RATE_PER_SECOND >= value['estimated_total_usd'])):
            raise ValueError('LIVE_GPU_PLANNING_EVIDENCE_REQUIRED')
    return value


def validation_limits(approval: dict[str, Any]) -> dict[str, int]:
    """Permit narrower execution plans, never exceed the explicit F7.4B scope."""
    maximum = {'queries':16,'ce_pairs':700,'generation':10,'initializations':9}
    if approval.get('campaign_kind') == 'f75':
        maximum = {'queries':630, 'ce_pairs':14110, 'generation':0, 'initializations':16,
                   'gpu_seconds':3600}
    elif approval.get('campaign_kind') == 'f75d':
        maximum = {'queries':40,'ce_pairs':2000,'generation':0,'initializations':20,'gpu_seconds':2400}
    elif approval.get('campaign_kind') == 'f76':
        maximum = {'queries':700,'ce_pairs':20000,'generation':12,'initializations':20,'gpu_seconds':5400,
                   'estimated_microusd':1500000}
    elif approval.get('campaign_kind') == 'f77':
        maximum = {'queries':24,'ce_pairs':1200,'generation':20,'initializations':12,'gpu_seconds':2400,
                   'estimated_microusd':800000}
    limits = approval.get('campaign_limits', maximum | {'initializations':4})
    if (type(limits) is not dict or set(limits) != set(maximum)
            or any(type(limits[k]) is not int or not (0 <= limits[k] <= maximum[k]
                    if k == 'generation' and maximum[k] == 0 else 0 < limits[k] <= maximum[k]) for k in maximum)):
        raise ValueError('LIVE_CAMPAIGN_LIMITS_INVALID')
    return dict(limits)


class LiveBudget:
    """Durable conservative reservations in the existing owned runtime database.

    Failed/uncertain dispatch consumes its allowance. Commits finish before GPU
    or Groq I/O; counters survive scale-to-zero and are never reset on restart.
    """
    WINDOW_SECONDS = 1800
    LIMITS = {'queries': 12, 'ce_pairs': 600, 'generation': 6, 'initializations': 4}

    def __init__(self, path: Path, approval: dict[str, Any], commit: Any) -> None:
        self.path, self.approval, self.commit = path, approval, commit
        if approval.get('evidence_policy') == 'live-hybrid-evidence-v2' or approval.get('campaign_kind') == 'f75':
            self.LIMITS = validation_limits(approval)
            window=approval.get('dispatch_window_seconds',1800)
            if type(window) is not int or not 0 < window <= 3600:
                raise ValueError('LIVE_DISPATCH_WINDOW_INVALID')
            self.WINDOW_SECONDS=window
        with closing(sqlite3.connect(path)) as db, db:
            if db.execute('SELECT owner FROM ag3_owner').fetchall() != [('pooladapt-ag3-v1',)]:
                raise ValueError('LIVE_STORAGE_NOT_OWNED')
            db.execute('CREATE TABLE IF NOT EXISTS f74_allowance(approval TEXT, name TEXT, value REAL, PRIMARY KEY(approval,name))')
            db.execute('CREATE TABLE IF NOT EXISTS f74_dispatch(approval TEXT, id TEXT, PRIMARY KEY(approval,id))')
            if approval.get('campaign_kind') == 'f75':
                # Import this campaign's already executed v9 baseline once. Never
                # alter earlier approvals or the separate daily owner allowance.
                seed = approval.get('baseline_consumed')
                if (type(seed) is not dict or set(seed) != {'queries', 'ce_pairs', 'initializations', 'gpu_seconds'}
                        or any(type(v) is not int or not 0 <= v <= self.LIMITS[k] for k,v in seed.items())):
                    raise ValueError('F75_BASELINE_ACCOUNTING_REQUIRED')
                identity = approval['authorization_id']
                exists = db.execute('SELECT 1 FROM f74_allowance WHERE approval=? AND name=?',
                                    (identity, 'baseline_imported')).fetchone()
                if not exists:
                    for name, amount in seed.items():
                        db.execute('INSERT INTO f74_allowance VALUES (?,?,?)', (identity, name, amount))
                    db.execute('INSERT INTO f74_allowance VALUES (?,?,?)', (identity, 'baseline_imported', 1))

    def reserve(self, name: str, amount: int = 1, dispatch_id: str | None = None) -> None:
        """Reserve atomically, including duplicate protection and a 30-minute work window."""
        if name not in self.LIMITS or type(amount) is not int or amount < 1:
            raise ValueError('LIVE_ALLOWANCE_INVALID')
        expiry = datetime.fromisoformat(self.approval['expires_at']).timestamp()
        if time.time() > expiry:
            raise ValueError('LIVE_APPROVAL_EXPIRED')
        identity = self.approval['authorization_id']
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT OR IGNORE INTO f74_allowance VALUES (?,?,?)', (identity, 'started_at', time.time()))
            started = db.execute('SELECT value FROM f74_allowance WHERE approval=? AND name=?', (identity, 'started_at')).fetchone()[0]
            row = db.execute('SELECT value FROM f74_allowance WHERE approval=? AND name=?', (identity, name)).fetchone()
            used = row[0] if row else 0
            if self.approval.get('campaign_kind') == 'f75' and name in ('queries', 'initializations'):
                other = 'initializations' if name == 'queries' else 'queries'
                extra = db.execute('SELECT value FROM f74_allowance WHERE approval=? AND name=?', (identity, other)).fetchone()
                if used+amount+(extra[0] if extra else 0) > 630:
                    raise ValueError('LIVE_ALLOWANCE_EXHAUSTED')
            if time.time()-started > self.WINDOW_SECONDS or used+amount > self.LIMITS[name]:
                raise ValueError('LIVE_ALLOWANCE_EXHAUSTED')
            if dispatch_id is not None:
                if not re.fullmatch('[a-f0-9]{32}', dispatch_id):
                    raise ValueError('LIVE_DISPATCH_ID_REQUIRED')
                try:
                    db.execute('INSERT INTO f74_dispatch VALUES (?,?)', (identity, dispatch_id))
                except sqlite3.IntegrityError:
                    raise ValueError('DUPLICATE_DISPATCH') from None
            db.execute('INSERT OR REPLACE INTO f74_allowance VALUES (?,?,?)', (identity, name, used+amount))
        self.commit()


class UserBudget(LiveBudget):
    """Independent UTC-day safeguards for authenticated, user-initiated work.

    Compute reservations use measured-time tariff and worst requested service
    time plus idle, not CE reduction. Cold-owner allowance is conservative.
    These planning reservations are not an invoice or guaranteed billing cap.
    """
    WINDOW_SECONDS = 86400

    def __init__(self, path: Path, commit: Any, config: dict[str, Any]) -> None:
        from datetime import timedelta
        now = datetime.now(timezone.utc)
        day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        self.LIMITS = {'queries': config['queries'], 'ce_pairs': config['ce_pairs'],
            'generation': config['generation'], 'initializations': config['initializations'],
            'estimated_microusd': round(config['estimated_usd']*1000000)}
        super().__init__(path, {'authorization_id': 'user-'+day.date().isoformat(),
            'expires_at': (day+timedelta(days=1)).isoformat()}, commit)

    def admit(self, *, dispatch_id: str | None, initialize: bool, cold: bool) -> None:
        """Atomically admit one explicit action; rejections never burn reservations.

        Deployment enforces startup_timeout=180, timeout=180 and idle=60.
        Historical reservations remain unchanged, with no refunds or resets.
        """
        if time.time() > datetime.fromisoformat(self.approval['expires_at']).timestamp():
            raise ValueError('LIVE_APPROVAL_EXPIRED')
        charges = {'estimated_microusd': math.ceil(((240 if cold else 0)+180)*RATE_PER_SECOND*1000000)}
        if dispatch_id is not None:
            if not re.fullmatch('[a-f0-9]{32}', dispatch_id):
                raise ValueError('LIVE_DISPATCH_ID_REQUIRED')
            charges['queries'] = 1
        if initialize:
            charges['initializations'] = 1
        identity = self.approval['authorization_id']
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            if dispatch_id is not None:
                try:
                    db.execute('INSERT INTO f74_dispatch VALUES (?,?)', (identity, dispatch_id))
                except sqlite3.IntegrityError:
                    raise ValueError('DUPLICATE_DISPATCH') from None
            for name, amount in charges.items():
                row = db.execute('SELECT value FROM f74_allowance WHERE approval=? AND name=?', (identity,name)).fetchone()
                used = row[0] if row else 0
                if used+amount > self.LIMITS[name]:
                    raise ValueError('USER_SPENDING_ALLOWANCE_EXHAUSTED')
                db.execute('INSERT OR REPLACE INTO f74_allowance VALUES (?,?,?)', (identity,name,used+amount))
            db.execute('INSERT OR IGNORE INTO f74_allowance VALUES (?,?,?)', (identity,'started_at',time.time()))
        self.commit()

    def reserve_estimate(self, seconds: float = 0, generation_usd: str = '0') -> None:
        """Reserve conservative estimated USD before dispatch, without refund/retry."""
        self.reserve('estimated_microusd', max(1, math.ceil((seconds*RATE_PER_SECOND+float(generation_usd))*1000000)))


def user_limits() -> dict[str, Any]:
    """Read owner-only deployment configuration; browser input cannot raise limits."""
    default = {'queries': 100, 'ce_pairs': 5000, 'generation': 20,
        'initializations': 10, 'estimated_usd': 0.80}
    value = json.loads(os.environ.get('POOLADAPT_USER_LIMITS_JSON', json.dumps(default)))
    if (type(value) is not dict or set(value) != set(default)
        or any(type(value[k]) is not int or not 1 <= value[k] <= 100000 for k in default if k != 'estimated_usd')
        or type(value['estimated_usd']) not in (int, float) or not math.isfinite(value['estimated_usd'])
        or not 0 < value['estimated_usd'] <= 100):
        raise ValueError('INVALID_USER_SPENDING_SAFEGUARDS')
    return value
