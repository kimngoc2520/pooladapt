"""Small, strict, read-only input helpers for the isolated R1 experiment."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'improvement/pooladapt_router'
OUT = ROOT / 'results/pooladapt_router/r1'


def require(condition: bool, message: str) -> None:
    """Fail closed even under optimized Python."""
    if not condition:
        raise ValueError(message)


def digest(path: Path, normalized: bool = False) -> str:
    """Fingerprint bounded research inputs without changing their bytes."""
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block.replace(b'\r\n', b'\n') if normalized else block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    """Read an explicitly selected JSON document."""
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path: Path, delimiter: str = ',') -> Iterable[dict[str, str]]:
    """Stream rows; caller must filter TRAIN before interpreting outcomes."""
    with path.open(encoding='utf-8-sig', newline='') as handle:
        yield from csv.DictReader(handle, delimiter=delimiter)


def write_json(path: Path, data: Any) -> None:
    """Write only to the new R1 output directory, rejecting nonfinite JSON."""
    require(path.resolve().is_relative_to(OUT), 'Output escaped R1')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path: Path, data: list[dict[str, Any]]) -> None:
    """Serialize a nonempty table with a consistent schema."""
    require(path.resolve().is_relative_to(OUT) and bool(data), 'Invalid CSV destination/data')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def git(*args: str) -> str:
    """Run read-only Git inspection commands."""
    return subprocess.check_output(['git', *args], cwd=ROOT).decode('utf-8').strip()


def snapshot() -> dict[str, Any]:
    """Record existing changes and source bytes, without opening outcome files."""
    modified = git('diff', '--name-only').splitlines()
    untracked = git('ls-files', '--others', '--exclude-standard').splitlines()
    paths = [p for p in modified + untracked if not p.startswith(('improvement/pooladapt_router/', 'results/pooladapt_router/'))]
    hashes = {p: digest(ROOT/p) for p in paths if (ROOT/p).is_file() and Path(p).suffix in {'.py','.ps1','.tsx','.ts','.md','.json','.yaml','.mjs'}}
    return dict(branch=git('branch', '--show-current'), head=git('rev-parse', 'HEAD'),
                status=git('status', '--porcelain=v1', '--untracked-files=all'),
                index_sha256=digest(ROOT/'.git/index'), modified=modified,
                untracked=untracked, preserved_source_hashes=hashes,
                refs=git('for-each-ref', '--format=%(refname:short) %(objectname)', 'refs/heads'))
