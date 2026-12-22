"""Bounded metadata, hashes and deterministic research I/O."""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any,Iterable
from datetime import datetime,timedelta,timezone


def validate_authorization(receipt: dict,now: datetime | None = None) -> None:
    """Enforce the owner's seven-day free-only scope, including continuation."""
    require(receipt.get('approved') is True and receipt.get('status')=='OWNER_APPROVED_FREE_ONLY','Owner approval is not active')
    activated=datetime.fromisoformat(receipt['activated_utc'])
    expires=datetime.fromisoformat(receipt['expires_utc'])
    require(activated.tzinfo is not None and expires.tzinfo is not None,'Authorization timestamps require timezone')
    require(expires-activated==timedelta(days=7) and receipt.get('validity_days')==7,'Authorization must last exactly seven days')
    require(activated<=(now or datetime.now(timezone.utc))<expires,'Authorization outside seven-day window; preserve checkpoint and obtain owner renewal')
    require(receipt.get('expires')==receipt['expires_utc'],'Conflicting authorization expiration')
    require(receipt.get('limits')==dict(train_queries=5500,train_qrel_rows=14166,max_unique_ce_pairs=550000,internal_batches=110,
        free_only=True,checkpoint_continuation=True,dev_test_access=False,router_training=False,paid_compute=False,modal=False,external_llm_calls=False),
        'Authorization scope/limits mismatch')


def require(value: bool,message: str) -> None:
    """Reject invalid state even under optimized Python."""
    if not value: raise ValueError(message)


def sha(path: Path) -> str:
    """Hash using a one-MiB buffer."""
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def raw(value: Any) -> bytes:
    """Canonical semantic identity; no permissive NaN JSON."""
    return (json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()


def identity(value: Any) -> str:
    """Use the historical canonical JSON identity, without trailing newline."""
    return hashlib.sha256(raw(value).rstrip(b'\n')).hexdigest()


def read(path: Path) -> Any:
    """Bound metadata reads; large numeric tables are streamed separately."""
    require(path.stat().st_size<32*1024**2,'Metadata exceeds32MiB: '+path.name)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def atomic(path: Path,value: Any) -> None:
    """Atomically publish one owned checkpoint/metadata file with fsync."""
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        f.write(raw(value)); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def csv_rows(path: Path,delimiter: str = ',') -> Iterable[dict[str,str]]:
    """Stream a CSV/TSV without materializing the whole table."""
    with path.open(encoding='utf-8-sig',newline='') as f: yield from csv.DictReader(f,delimiter=delimiter)


def csv_write(path: Path,rows: list[dict[str,Any]]) -> None:
    """Write a small nonempty research table."""
    require(bool(rows),'Empty CSV'); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader(); w.writerows(rows)
