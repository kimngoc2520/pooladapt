"""Explicit, billing-gated upload/deploy entrypoint. Never run on import."""
from __future__ import annotations

import subprocess
import sys
import json
import os

from .preflight import require_billing_receipt


def main() -> None:
    """Check target and credits, upload once, deploy one dedicated application."""
    require_billing_receipt()
    os.environ['PYTHONUTF8'] = '1'
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    import modal
    from .transfer import upload
    # No rolling replacement of a Volume-backed SQLite writer.
    listing = subprocess.run([sys.executable, '-m', 'modal', 'app', 'list', '--env', 'main', '--json'],
                             capture_output=True, text=True, check=True)
    if any('pooladapt-api' in str(row) for row in json.loads(listing.stdout)):
        raise ValueError('POOLADAPT_APP_EXISTS_STOP_AND_VERIFY_OWNER_BEFORE_REDEPLOY')
    upload()
    modal.Volume.from_name('pooladapt-runtime', environment_name='main', create_if_missing=True).hydrate()
    subprocess.run([sys.executable, '-m', 'modal', 'deploy', '--env', 'main', '-m',
                    'improvement.improvement_3.cloud.modal_app'], check=True)


if __name__ == '__main__':
    main()
