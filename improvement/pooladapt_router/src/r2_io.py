"""R2-local output guards and byte-preservation checks; R1 stays read-only."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from typing import Any
from .io import ROOT, BASE, digest, read_json, require, rows, git

R1=ROOT/'results/pooladapt_router/r1'
OUT=ROOT/'results/pooladapt_router/r2'


def write_json(path: Path, value: Any) -> None:
    """Write strict JSON only within the selected new R2 directory."""
    require(path.resolve().is_relative_to(OUT),'Output escaped R2')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def write_csv(path: Path, data: list[dict[str,Any]]) -> None:
    """Write a nonempty result table to the isolated R2 directory."""
    require(path.resolve().is_relative_to(OUT) and bool(data),'Invalid R2 table')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader(); writer.writerows(data)


def preserve() -> dict[str,Any]:
    """Verify all snapshotted R1 outputs and existing source bytes."""
    before=read_json(OUT/'shared/workspace_before.json')
    checked={**before['preserved_source_hashes'],**before['r1_output_hashes'],**before['existing_router_source_hashes']}
    changed=[p for p,sha in checked.items() if not (ROOT/p).is_file() or digest(ROOT/p)!=sha]
    current=git('status','--porcelain=v1','--untracked-files=all')
    old=set(before['status'].splitlines()); now=set(current.splitlines())
    additions=now-old
    allowed=all(line.startswith('?? ') and line[3:].startswith(('improvement/pooladapt_router/','results/pooladapt_router/')) for line in additions)
    result=dict(unchanged_existing_files=not changed,changed_paths=changed,
        r1_output_files_verified=len(before['r1_output_hashes']),r1_source_files_verified=len(before['existing_router_source_hashes']),
        head_unchanged=git('rev-parse','HEAD')==before['head'],branch_unchanged=git('branch','--show-current')==before['branch'],
        index_unchanged=digest(ROOT/'.git/index')==before['index_sha256'],git_status_only_expected_additions=allowed and not(old-now),
        branch=git('branch','--show-current'),head=git('rev-parse','HEAD'),git_status=current)
    require(all(result[k] for k in ('unchanged_existing_files','head_unchanged','branch_unchanged','index_unchanged','git_status_only_expected_additions')),'Historical preservation failed')
    return result
