"""Sharded BIN transport using the existing bounded archive verifier and writer."""
from __future__ import annotations
from pathlib import Path
import hashlib
import re
from tempfile import TemporaryDirectory
from .portable import read,raw,sha,write,unpack,safe
from .package import zip_files


def export(checkpoint: Path, destination: Path) -> dict:
    """Keep each original batch below the existing2GiB extraction bound."""
    allowed=re.compile(r'^(owner\.lock|checkpoint_identity\.json|session-[a-f0-9]{64}\.(started|completed)\.json|batch-\d{2}/(manifest\.json|trials\.jsonl))$')
    files={p.relative_to(checkpoint).as_posix():p for p in checkpoint.rglob('*') if p.is_file()}
    if not files or any(not allowed.fullmatch(n) for n in files):raise ValueError('CHECKPOINT_EXPORT_ALLOWLIST')
    groups={}
    for name,p in files.items():groups.setdefault(name.split('/')[0] if '/' in name else 'root',{})[name]=p
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='ag55-shards-') as tmp:
        parts={}
        for group,members in sorted(groups.items()):
            if sum(p.stat().st_size for p in members.values())>1536*1024**2:raise ValueError('CHECKPOINT_SHARD_SIZE_LIMIT')
            part=Path(tmp)/(group+'.bin')
            manifest=dict(format='ag55-checkpoint-part-v1',files={n:dict(bytes=p.stat().st_size,sha256=sha(p)) for n,p in sorted(members.items())})
            zip_files(part,members,manifest,'part_manifest.json');parts['parts/'+part.name]=part
        manifest=dict(format='ag55-sharded-checkpoint-v1',identity=read(checkpoint/'checkpoint_identity.json'),
            files={n:dict(bytes=p.stat().st_size,sha256=sha(p)) for n,p in sorted(parts.items())},
            no_query_text=True,no_qrels=True,actual_billed_usd=None,latency_regime='Kaggle GPU, not Modal production latency')
        zip_files(destination,parts,manifest,'sharded_manifest.json')
    side=destination.with_suffix('.sha256.json')
    write(side,dict(archive_sha256=sha(destination),output_manifest_sha256=hashlib.sha256(raw(manifest)).hexdigest()))
    return dict(archive=str(destination),archive_sha256=sha(destination),sidecar=str(side))


def restore(archive: Path, sidecar: Path, container: Path) -> tuple[Path,dict]:
    """Verify every nested hash; assemble a new owned checkpoint without overwrites."""
    if container.exists():raise ValueError('CHECKPOINT_RESTORE_DESTINATION_EXISTS')
    expected=read(sidecar)
    manifest=unpack(archive,container/'transport',expected['archive_sha256'],'sharded_manifest.json')
    if manifest.get('format')!='ag55-sharded-checkpoint-v1' or hashlib.sha256(raw(manifest)).hexdigest()!=expected['output_manifest_sha256']:
        raise ValueError('SHARDED_CHECKPOINT_FORMAT_OR_HASH')
    checkpoint=container/'checkpoint';checkpoint.mkdir()
    for index,(name,row) in enumerate(sorted(manifest['files'].items())):
        if not re.fullmatch(r'parts/(root|batch-\d{2})\.bin',name):raise ValueError('CHECKPOINT_SHARD_NAME')
        part_root=container/'verified-parts'/str(index)
        part=unpack(container/'transport'/name,part_root,row['sha256'],'part_manifest.json')
        for member in part['files']:
            target=checkpoint/safe(member)
            if not target.resolve().is_relative_to(checkpoint.resolve()) or target.exists():raise ValueError('DUPLICATE_CHECKPOINT_MEMBER')
            target.parent.mkdir(parents=True,exist_ok=True)
            (part_root/member).rename(target)  # Only verified new owned files; never historical inputs.
    if read(checkpoint/'checkpoint_identity.json')!=manifest['identity']:raise ValueError('CHECKPOINT_IDENTITY_MISMATCH')
    return checkpoint,manifest
