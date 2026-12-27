"""Offline preparation of a new scope; live execution requires fresh owner approval."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from . import groq_smoke

OUT = Path('results/improvement_3/ag5/ag5_1b/groq_citation_recovery_1')
AUTHORIZATION = 'groq_citation_recovery_1'


def prepare() -> dict[str, Any]:
    """Reuse only the approved fictional fixtures with quote-only citation output."""
    return groq_smoke.prepare(authorization_id=AUTHORIZATION,citation_diagnostics=True)


def execute(digest: str) -> int:
    """Require an exact new scope digest and a separate single-use ledger."""
    return groq_smoke.execute(digest,out=OUT,authorization_id=AUTHORIZATION,citation_diagnostics=True)


def main() -> int:
    """Prepare without secrets/network; explicit execute is for a future approval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--approved-scope-sha256')
    args = parser.parse_args()
    if args.execute:
        if not args.approved_scope_sha256:
            parser.error('Fresh explicit recovery approval is required')
        return execute(args.approved_scope_sha256)
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'approval_request.json'
    prepared = json.dumps(prepare(),indent=2)+'\n'
    if path.exists() and path.read_text() != prepared:
        raise ValueError('Existing scope differs; never overwrite it')
    if not path.exists():
        with path.open('x',encoding='utf-8',newline='\n') as handle:
            handle.write(prepared)
    print('Recovery scope prepared offline. No approval consumed and no external call made.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
