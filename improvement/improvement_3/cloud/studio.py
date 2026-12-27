"""Start only Next.js with server-side Modal credentials; no PowerShell policy change."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess

from .connect import ROOT, load_connection


def main() -> None:
    """Use the installed npm executable, preserving local PowerShell restrictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=3103)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        raise ValueError('STUDIO_PORT_INVALID')
    load_connection()
    os.environ['POOLADAPT_BACKEND_MODE'] = 'modal'
    os.environ['POOLADAPT_PROXY_TIMEOUT_MS'] = '180000'
    npm = shutil.which('npm.cmd') or shutil.which('npm')
    if not npm:
        raise ValueError('NPM_UNAVAILABLE')
    subprocess.run([npm, 'run', 'dev', '--', '--port', str(args.port)],
                   cwd=ROOT/'improvement/improvement_3/ui', check=True)


if __name__ == '__main__':
    main()
