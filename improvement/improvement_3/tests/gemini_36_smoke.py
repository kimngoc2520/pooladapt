"""Owner-authorized Gemini 3.6 Flash smoke with its own persistent one/one allowance."""
from __future__ import annotations

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..adapters.gemini import MODEL, PRICING_PATH, GeminiConfig, SmokeLedger, generation_reservation
from . import gemini_smoke

ORIGINAL = Path('results/improvement_3/ag5/ag5_1b')
OUT = ORIGINAL/'gemini_3_6_recovery_1'
HISTORY = ('smoke_ledger.json', 'real_provider_smoke.json', 'approval_request.json',
           'owned_smoke/traces.sqlite3', 'recovery_1/smoke_ledger.json',
           'recovery_1/real_provider_smoke.json', 'recovery_1/approval_request.json',
           'recovery_1/owned_smoke/traces.sqlite3')


def prepare() -> dict[str, Any]:
    """Freeze the unchanged fictional content, new identity/tariff and prior hashes."""
    if MODEL != 'gemini-3.6-flash' or Decimal(generation_reservation()) > Decimal('.05'):
        raise ValueError('Unauthorized model or reservation exceeds existing spending constraint')
    scope = gemini_smoke.prepare()
    scope.update(status='AUTHORIZED_GEMINI_3_6_SCOPE',authorization_id='ag5-1b-gemini-3.6-recovery-1',
                 previous_attempt={name:hashlib.sha256((ORIGINAL/name).read_bytes()).hexdigest() for name in HISTORY},
                 ledger_path=(OUT/'smoke_ledger.json').as_posix(),output_directory=OUT.as_posix(),
                 pricing_sha256=hashlib.sha256(PRICING_PATH.read_bytes()).hexdigest(),
                 timeouts={'provider_combined_count_and_generation_seconds':120,
                           'generation_wrapper_seconds':130,'api_request_and_engine_ms':180000},
                 restrictions={'automatic_retry':False,'further_model_substitution':False,
                               'provider_tools_or_google_search':False,'billing_plan_or_limit_changes':False,
                               'benchmark_or_private_data':False,'research_policy_changes':False},
                 original_charges='Both Gemini 3.8 attempts remain unresolved; no credit or free-error assumption.',
                 approval_source='Explicit owner chat approval for Gemini 3.6 Flash; LOW thinking retained.')
    # The payload, instruction and schema must match the historical fictional scope.
    prior = json.loads((ORIGINAL/'approval_request.json').read_text(encoding='utf-8'))
    if scope['generation_body'] != prior['generation_body']:
        raise ValueError('Fictional content/instructions/schema changed')
    return scope


def execute() -> int:
    """Dispatch through the existing citation-validating service only once per ledger."""
    approved = json.loads((OUT/'approval_request.json').read_text(encoding='utf-8'))
    if approved != prepare():
        raise ValueError('Authorized scope, tariff or historical artifacts changed')
    path = OUT/'smoke_ledger.json'
    if (OUT/'real_provider_smoke.json').exists():
        raise ValueError('Attempt result already exists; never overwrite or retry')
    if path.exists():
        allowance = json.loads(path.read_text(encoding='utf-8'))
        if allowance['halted'] or allowance['counting_attempts'] or allowance['generation_attempts']:
            raise ValueError('Gemini 3.6 allowance already consumed or halted')
    for directory in (ORIGINAL, ORIGINAL/'recovery_1'):
        prior = json.loads((directory/'smoke_ledger.json').read_text(encoding='utf-8'))
        if not prior['halted'] or prior['counting_attempts'] != 1 or prior['generation_attempts'] != 1:
            raise ValueError('Historical allowance must remain exhausted and halted')
    config = GeminiConfig(enabled=True,limits_acknowledged=True,timeout_seconds=120,
                          ledger_path=OUT/'smoke_ledger.json')
    return gemini_smoke.execute(config=config,output_dir=OUT,approved_scope=approved,duration_ms=180000)


def main() -> int:
    """Prepare offline by default; execution requires the authorized explicit flags."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--approved',action='store_true')
    args = parser.parse_args()
    if args.execute:
        if not args.approved:
            parser.error('--execute --approved is required for the authorized Gemini 3.6 run')
        return execute()
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'approval_request.json'
    prepared = json.dumps(prepare(),indent=2)+'\n'
    if path.exists() and path.read_text(encoding='utf-8') != prepared:
        raise ValueError('Existing authorized scope differs; never overwrite it silently')
    path.write_text(prepared,encoding='utf-8')
    SmokeLedger(OUT/'smoke_ledger.json').initialize()
    print('Prepared authorized Gemini 3.6 scope and unused one/one ledger offline; no provider calls.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
