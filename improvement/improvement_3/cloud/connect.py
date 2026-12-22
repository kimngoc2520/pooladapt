"""Create a dedicated proxy credential without printing it or touching other apps."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[3]
CONNECTION = ROOT/'results/improvement_3/ag5/ag5_3b_modal/private/connection.json'


def load_connection() -> None:
    """Populate process-only server credentials from the private ignored file."""
    data = json.loads(CONNECTION.read_text())
    for key in ('POOLADAPT_BACKEND_URL', 'POOLADAPT_MODAL_KEY', 'POOLADAPT_MODAL_SECRET'):
        os.environ[key] = data[key]


def main() -> None:
    """Accept an actual endpoint, then create exactly one labelled proxy token."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', required=True)
    args = parser.parse_args()
    url = urlparse(args.endpoint)
    if url.scheme != 'https' or not url.hostname or not url.hostname.endswith('.modal.run') or url.path not in ('', '/') or url.username or url.query or url.fragment:
        raise ValueError('MODAL_ENDPOINT_INVALID')
    if CONNECTION.exists():
        raise ValueError('CONNECTION_ALREADY_EXISTS_NO_TOKEN_ROTATION')
    import modal
    ws = modal.Workspace.from_context(); ws.hydrate()
    if ws.name != 'mth1805':
        raise ValueError('MODAL_WORKSPACE_MISMATCH')
    CONNECTION.parent.mkdir(parents=True, exist_ok=True)
    token = ws.proxy_tokens.create(name='pooladapt-api-ag5-3b')
    ws.proxy_tokens.allow(token.token_id, 'main')
    data = {'POOLADAPT_BACKEND_URL': args.endpoint.rstrip('/'),
            'POOLADAPT_MODAL_KEY': token.token_id, 'POOLADAPT_MODAL_SECRET': token.token_secret}
    fd = os.open(CONNECTION, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as handle:
        json.dump(data, handle)
    print('PoolAdapt proxy connection stored privately; credential values omitted.')


if __name__ == '__main__':
    main()
