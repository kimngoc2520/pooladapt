"""Start the single-worker localhost AG3 backend; no implicit resource loading."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path


def main() -> None:
    """Owner-selected Python resource factory; API clients cannot select code/paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resource-factory', help='Trusted owner module:function returning ResourceRegistry')
    parser.add_argument('--storage', type=Path, default=Path('results/improvement_3/ag3/service/traces.sqlite3'))
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    factory = None
    if args.resource_factory:
        module, function = args.resource_factory.split(':', 1)
        factory = getattr(importlib.import_module(module), function)
    from .app import create_app
    import uvicorn
    uvicorn.run(create_app(factory, storage_path=args.storage), host='127.0.0.1', port=args.port,
                workers=1, access_log=False)


if __name__ == '__main__':
    main()
