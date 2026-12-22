"""Fail-closed release gate; billing evidence is never a guaranteed cost ceiling."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
RECEIPT = ROOT/'results/improvement_3/ag5/ag5_3b_modal/billing_approval.json'
# Official public rates checked 2026-12-14; workspace rates take precedence.
RATE_PER_SECOND = 0.000150 + 2*0.0000131 + 8*0.00000222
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
