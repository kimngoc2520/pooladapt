"""Standard-library checksum, archive and approval boundaries for Kaggle jobs."""
from __future__ import annotations
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path,PurePosixPath
import shutil
import stat
import zipfile
from typing import Any


def sha(path: Path) -> str:
    """Hash in bounded memory."""
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def raw(value: Any) -> bytes:
    """Canonical metadata bytes; no volatile timestamps in package identities."""
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def read(path: Path, maximum: int=32*1024**2) -> Any:
    """Bound metadata, never load a checkpoint/model with pickle."""
    if path.stat().st_size>maximum:raise ValueError('METADATA_LIMIT')
    return json.loads(path.read_text(encoding='utf-8'))


def write(path: Path,value: Any) -> None:
    """Exclusive create; outputs and receipts cannot be silently replaced."""
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write(raw(value))


def safe(name: str) -> str:
    """Require one canonical relative ZIP member name, reject aliases/traversal."""
    p=PurePosixPath(name)
    if not name or '\\' in name or ':' in name or p.is_absolute() or '..' in p.parts or str(p)!=name:
        raise ValueError('UNSAFE_ARCHIVE_PATH')
    return name


def unpack(archive: Path,destination: Path,expected_sha: str,manifest_name: str) -> dict:
    """Verify exact file allowlist, hashes, sizes and no symlinks before use."""
    if sha(archive)!=expected_sha:raise ValueError('ARCHIVE_SHA256_MISMATCH')
    if destination.exists():raise ValueError('EXTRACTION_DESTINATION_EXISTS')
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or manifest_name not in names:raise ValueError('DUPLICATE_OR_MISSING_MEMBERS')
        if z.getinfo(manifest_name).file_size>16*1024**2:raise ValueError('MANIFEST_LIMIT')
        manifest=json.loads(z.read(manifest_name))
        if set(names)!=set(manifest['files'])|{manifest_name}:raise ValueError('ARCHIVE_ALLOWLIST_MISMATCH')
        if sum(i.file_size for i in z.infolist())>2*1024**3:raise ValueError('ARCHIVE_TOTAL_SIZE_LIMIT')
        for name in names:
            safe(name);info=z.getinfo(name)
            if stat.S_ISLNK(info.external_attr>>16):raise ValueError('ARCHIVE_SYMLINK')
            if name!=manifest_name and info.file_size!=manifest['files'][name]['bytes']:
                raise ValueError('ARCHIVE_MEMBER_SIZE')
        destination.mkdir(parents=True)
        for name in names:
            target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
            if name!=manifest_name and sha(target)!=manifest['files'][name]['sha256']:
                raise ValueError('ARCHIVE_MEMBER_HASH')
    return manifest


def verify_tree(root: Path,manifest: dict) -> None:
    """Detect changes to bundled sources/resources before each execution."""
    for name,record in manifest['files'].items():
        path=root/safe(name)
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=record['bytes'] or sha(path)!=record['sha256']:
            raise ValueError('PACKAGED_INPUT_CHANGED')


def approval(receipt: dict,manifest: dict,action: str,*,fresh: bool=True) -> None:
    """Owner audit control, not cryptographic authentication; no status-only release."""
    try:
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(receipt['approved_at'])).total_seconds()
        valid=(receipt.get('approved') is True and bool(receipt.get('owner'))
            and (not fresh or 0<=age<=3600) and receipt.get('action')==action
            and receipt.get('platform')=='kaggle' and receipt.get('dataset')=='scifact'
            and receipt.get('split')=='TEST' and receipt.get('protocol_approved') is True
            and receipt.get('platform_amendment_approved') is True
            and receipt.get('protocol_sha256')==manifest['protocol_sha256']
            and receipt.get('amendment_sha256')==manifest['amendment_sha256']
            and receipt.get('cohort_manifest_sha256')==manifest['cohort_manifest_sha256']
            and receipt.get('source_identity')==manifest['source_identity']
            and receipt.get('input_manifest_sha256')==hashlib.sha256(raw(manifest)).hexdigest()
            and receipt.get('external_generation') is False and receipt.get('fiqa_authorized') is False)
        if action in ('private_transfer','gpu_session'):
            valid=valid and receipt.get('private_dataset') is True and receipt.get('private_notebook') is True
            valid=valid and receipt.get('internet_disabled') is True and receipt.get('frozen_test_release') is True
        if action=='private_transfer':valid=valid and receipt.get('query_transfer_authorized') is True
        if action=='gpu_session':
            batches=receipt['batch_indices']
            valid=(valid and receipt.get('kaggle_gpu_execution_authorized') is True
                and type(batches) is list and 0<len(batches)<=3 and len(set(batches))==len(batches)
                and all(type(i) is int and 0<=i<30 for i in batches)
                and type(receipt['max_session_seconds']) is int and 300<=receipt['max_session_seconds']<=3600)
        if action=='local_evaluation':
            valid=valid and receipt.get('local_qrels_evaluation_authorized') is True and receipt.get('frozen_test_release') is True
    except (KeyError,TypeError,ValueError):valid=False
    if not valid:raise ValueError('EXPLICIT_FRESH_PLATFORM_AND_ACTION_APPROVAL_REQUIRED')
