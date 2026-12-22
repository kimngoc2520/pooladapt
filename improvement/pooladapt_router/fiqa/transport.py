"""Streaming ZIP-compatible BIN transport with strict member allowlists."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import re
import shutil
import stat
import zipfile
from .common import require,sha,read,raw,atomic,identity


def safe(name: str) -> str:
    """Reject traversal, symlinks/aliases and noncanonical paths."""
    p=PurePosixPath(name)
    require(bool(name) and '\\' not in name and ':' not in name and not p.is_absolute()
        and '..' not in p.parts and str(p)==name,'Unsafe archive path')
    return name


def archive(path: Path,files: dict[str,Path],metadata: dict) -> dict:
    """Stream exact allowlisted members; publish archive then checksum receipt."""
    require('manifest.json' not in files,'Reserved manifest member')
    entries={safe(n):dict(bytes=p.stat().st_size,sha256=sha(p)) for n,p in sorted(files.items())}
    manifest=dict(metadata,files=entries); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for name,p in sorted(files.items()): z.write(p,safe(name))
        z.writestr('manifest.json',raw(manifest))
    os.replace(tmp,path)
    atomic(path.with_suffix('.sha256.json'),dict(archive_sha256=sha(path),manifest_sha256=identity(manifest),bytes=path.stat().st_size))
    return manifest


def extract(path: Path,destination: Path,expected_sha: str,allowed: set[str] | None = None) -> dict:
    """Stream each member, verify size/hash, and support read-only rerun checks."""
    require(sha(path)==expected_sha,'Archive SHA mismatch')
    with zipfile.ZipFile(path) as z:
        names=z.namelist(); require(len(names)==len(set(names)) and 'manifest.json' in names,'Duplicate/missing ZIP member')
        require(z.getinfo('manifest.json').file_size<16*1024**2,'Manifest too large')
        manifest=json.loads(z.read('manifest.json'))
        require(set(names)==set(manifest['files'])|{'manifest.json'},'Archive member allowlist mismatch')
        if allowed is not None: require(set(manifest['files'])==allowed,'Unexpected archive scope')
        require(sum(i.file_size for i in z.infolist())<8*1024**3 and len(names)<100000,'Archive resource bound')
        for info in z.infolist():
            safe(info.filename); require(not stat.S_ISLNK(info.external_attr>>16),'ZIP symlink')
            if info.filename!='manifest.json': require(info.file_size==manifest['files'][info.filename]['bytes'],'Member size mismatch')
        destination.mkdir(parents=True,exist_ok=True)
        for name in sorted(manifest['files']):
            target=destination/safe(name); row=manifest['files'][name]
            require(not target.is_symlink(),'Destination symlink')
            require(target.resolve().is_relative_to(destination.resolve()),'Extraction escaped root')
            if target.exists():
                require(target.is_file() and target.stat().st_size==row['bytes'] and sha(target)==row['sha256'],'Existing resource changed')
                continue
            target.parent.mkdir(parents=True,exist_ok=True); tmp=target.with_name(target.name+'.extracting')
            h=hashlib.sha256(); count=0
            with z.open(name) as source,tmp.open('wb') as output:
                for block in iter(lambda:source.read(1024*1024),b''):
                    output.write(block); h.update(block); count+=len(block)
            require(count==row['bytes'] and h.hexdigest()==row['sha256'],'Member SHA mismatch')
            os.replace(tmp,target)
        atomic(destination/'manifest.json',manifest)
    return manifest


OUTPUT_PATTERN=re.compile(r'^(identity\.json|state\.json|runtime\.json|execution_receipt\.json|query_embedding_inflight\.json|learning_curve_subsets\.json|feature_schema\.json|feature_inventory\.json|query_embeddings/q\d{5}\.npy|retrieval/q\d{5}\.json|pre_ce/q\d{5}\.json|ce/q\d{5}\.json|outcomes/q\d{5}\.json|batch_checksums/b\d{3}\.json|analysis/[a-zA-Z0-9_.-]+)$')


def export_output(root: Path,destination: Path,status: str) -> dict:
    """Export caches/results only, excluding resources, model weights and qrels."""
    files={p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file() and OUTPUT_PATTERN.fullmatch(p.relative_to(root).as_posix())}
    require('identity.json' in files,'Checkpoint identity absent')
    result=archive(destination,files,dict(format='fiqa-router-output-v1',identity=read(root/'identity.json'),
        status=status,query_text_included=False,qrels_included=False,model_weights_included=False))
    atomic(destination.with_suffix('.manifest.json'),result)
    return result
