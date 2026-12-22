"""One bounded authenticated live pass; no automatic retries or external LLMs."""
from __future__ import annotations

import json
import argparse
import re
import os
from pathlib import Path
import time
from urllib.parse import urlparse
import urllib.request
import urllib.error


def main() -> None:
    """Initialize SciFact then FiQA, save sanitized evidence, stop on any failure."""
    from .preflight import require_billing_receipt
    require_billing_receipt()
    if not os.environ.get('POOLADAPT_BACKEND_URL'):
        from .connect import load_connection
        load_connection()
    url = os.environ['POOLADAPT_BACKEND_URL'].rstrip('/')
    parsed = urlparse(url)
    if parsed.scheme != 'https' or not parsed.hostname.endswith('.modal.run') or parsed.path or parsed.query or parsed.username:
        raise ValueError('MODAL_ENDPOINT_INVALID')
    headers = {'Modal-Key': os.environ['POOLADAPT_MODAL_KEY'], 'Modal-Secret': os.environ['POOLADAPT_MODAL_SECRET']}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-name', default='live')
    args = parser.parse_args()
    if not re.fullmatch('[a-z0-9_]{1,64}', args.output_name):
        raise ValueError('SMOKE_OUTPUT_INVALID')
    directory = Path('results/improvement_3/ag5/ag5_3b_modal')/args.output_name
    directory.mkdir(parents=True, exist_ok=False)
    def request(path: str, method: str = 'GET', auth: bool = True) -> tuple[int, object]:
        req = urllib.request.Request(url+path, data=b'' if method == 'POST' else None,
                                     headers=headers if auth else {}, method=method)
        # No redirect handler can forward credentials to a second destination.
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args):
                return None
        opener = urllib.request.build_opener(NoRedirect)
        try:
            with opener.open(req, timeout=180) as response:
                data = response.read(8*1024**2+1)
                if len(data) > 8*1024**2:
                    raise ValueError('SMOKE_RESPONSE_LIMIT')
                return response.status, json.loads(data)
        except urllib.error.HTTPError as error:
            return error.code, {'error': 'HTTP_REJECTED'}
    status, _ = request('/health', auth=False)
    assert status in (401, 403), 'UNAUTHENTICATED_ENDPOINT_ACCEPTED'
    (directory/'authentication.json').write_text(json.dumps({'unauthenticated_status': status}))
    for dataset in ('scifact', 'fiqa'):
        started = time.perf_counter()
        for action in ('initialize', 'validate'):
            status, result = request('/cloud/'+action+'/'+dataset, 'POST')
            (directory/(dataset+'_'+action+'.json')).write_text(json.dumps({'http_status': status, 'result': result}, indent=2))
            if status != 200:
                raise RuntimeError('CLOUD_SMOKE_HALTED_NO_RETRY')
        (directory/(dataset+'_client_latency.json')).write_text(json.dumps({'seconds': time.perf_counter()-started}))
    status, health = request('/health')
    (directory/'final_health.json').write_text(json.dumps({'http_status': status, 'result': health}, indent=2))


if __name__ == '__main__':
    main()
