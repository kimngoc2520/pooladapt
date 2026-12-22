"""Prepare a new recovery allowance offline; dispatch requires fresh owner approval."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from ..adapters.gemini import GeminiConfig
from . import gemini_smoke

ORIGINAL = Path('results/improvement_3/ag5/ag5_1b')
OUT = ORIGINAL / 'recovery_1'
PROVIDER_SECONDS = 120.0
REQUEST_MS = 180000


def prepare() -> dict[str, Any]:
    """Freeze unchanged fictional payloads and a separately reviewable allowance."""
    scope = gemini_smoke.prepare()
    scope.update(authorization_id='ag5-1b-recovery-1',
                 status='AWAITING_NEW_EXPLICIT_RECOVERY_APPROVAL',
                 previous_attempt={name: hashlib.sha256((ORIGINAL/name).read_bytes()).hexdigest()
                                   for name in ('smoke_ledger.json', 'real_provider_smoke.json',
                                                'approval_request.json')},
                 ledger_path=(OUT/'smoke_ledger.json').as_posix(),
                 output_directory=OUT.as_posix(),
                 timeouts={'provider_combined_count_and_generation_seconds': PROVIDER_SECONDS,
                           'generation_wrapper_seconds': PROVIDER_SECONDS+10,
                           'api_request_and_engine_ms': REQUEST_MS},
                 thinking_decision='LOW retained: already the lowest supported level for gemini-3.8-flash; MINIMAL and disabling thinking are not supported.',
                 prior_outcome='Original generation timed out; original token usage and charge remain unknown. No original allowance is restored.',
                 restrictions={'model_substitution':False,'billing_plan_or_limit_changes':False,
                               'private_or_benchmark_data':False,'retrieval_or_reranking_policy_changes':False,
                               'automatic_retry':False,'provider_tools_or_google_search':False},
                 execution_rule='Fresh owner approval for recovery_1 is required; --execute --approved is an assertion of that new approval, never inherited from the original run.')
    return scope


def execute() -> int:
    """Use a separate one/one ledger only after the owner approves this exact scope."""
    approved = json.loads((OUT/'approval_request.json').read_text(encoding='utf-8'))
    if approved != prepare():
        raise ValueError('Recovery scope or preserved original artifacts changed')
    # Preserve halted prior authorization: neither read-modify-write nor reset it.
    previous = json.loads((ORIGINAL/'smoke_ledger.json').read_text(encoding='utf-8'))
    if not previous['halted'] or previous['counting_attempts'] != 1 or previous['generation_attempts'] != 1:
        raise ValueError('Expected original exhausted, halted allowance')
    config = GeminiConfig(enabled=True, limits_acknowledged=True,
                          timeout_seconds=PROVIDER_SECONDS, ledger_path=OUT/'smoke_ledger.json')
    return gemini_smoke.execute(config=config, output_dir=OUT, approved_scope=approved,
                                duration_ms=REQUEST_MS)


def main() -> int:
    """Default mode writes only approval JSON and never creates a dispatch ledger."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--approved', action='store_true')
    args = parser.parse_args()
    if args.execute:
        if not args.approved:
            parser.error('Fresh recovery approval is required for --execute --approved')
        return execute()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/'approval_request.json'
    prepared = json.dumps(prepare(), indent=2)+'\n'
    if path.exists() and path.read_text(encoding='utf-8') != prepared:
        raise ValueError('Existing recovery approval differs; do not silently overwrite it')
    path.write_text(prepared, encoding='utf-8')
    print('Prepared recovery_1 approval offline; no provider calls or ledger created.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
