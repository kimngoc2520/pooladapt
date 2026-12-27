"""Immutable proposal identity, explicit dataset release and bounded schedules."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

CONFIG = Path(__file__).resolve().parents[1]/'configs/ag5_4_protocol.json'


def sha(path: Path) -> str:
    """SHA256 of an explicitly named artifact, never discover benchmark files."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def proposal() -> dict[str, Any]:
    """Read only the implementation's fixed configuration proposal."""
    return json.loads(CONFIG.read_text(encoding='utf-8'))


def arms(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Equal-cap contrasts, unmatched S1 reference, conditional matched replay."""
    return ([{'id': f'{s}-{cap}', 'strategy': s, 'cap': cap, 'replay': False}
             for cap in config['equal_caps'] for s in ('S0', 'S3')]
            + [{'id': 'S1-100', 'strategy': 'S1', 'cap': 100, 'replay': False}]
            + [{'id': f'S0-replay-{cap}', 'strategy': 'S0', 'cap': cap, 'replay': True}
               for cap in config['equal_caps']])


def authorize(receipt_path: Path, input_path: Path, *, split: str, dataset: str,
              source_sha256: str, resource_sha256: str) -> dict[str, Any]:
    """Check a separate owner receipt BEFORE opening any query/qrel input.

    This is an audit/release control, not a cryptographic owner identity service.
    A receipt must be created through the owner's approved release procedure.
    Merely editing the proposal's status does not grant benchmark access.
    """
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    if (receipt.get('approved') is not True or not receipt.get('owner')
        or not receipt.get('approved_at') or receipt.get('protocol_sha256') != sha(CONFIG)
        or receipt.get('source_sha256') != source_sha256
        or receipt.get('resource_sha256') != resource_sha256
        or receipt.get('input_path') != str(input_path.resolve())
        or receipt.get('split') != split or receipt.get('dataset') != dataset
        or split not in ('development', 'TEST') or dataset not in ('scifact', 'fiqa')
        or (split == 'TEST' and receipt.get('frozen_test_release') is not True)
        or receipt.get('external_generation') is not False
        or not 0 < receipt.get('max_queries', 0) <= 10
        or not 0 < receipt.get('max_seconds', 0) <= 1200
        or not 0 < receipt.get('max_estimated_usd', 0) <= .25):
        raise ValueError('OWNER_RELEASE_REQUIRED')
    # Only after release metadata is accepted may the exact input be read.
    if sha(input_path) != receipt.get('input_sha256'):
        raise ValueError('COHORT_HASH_MISMATCH')
    return receipt


def estimate(seconds: float) -> float:
    """Compute reservation estimate, excluding storage/network/builds/tax."""
    p = proposal()['prices_usd_per_second']
    return seconds*(p['gpu']+2*p['cpu_core']+8*p['ram_gib'])
