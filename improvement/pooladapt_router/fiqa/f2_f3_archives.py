"""Recheck the six immutable downloads using bounded archive member streaming."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT)); sys.path.append(str(ROOT/'.venv/Lib/site-packages'))
from improvement.pooladapt_router.fiqa.common import read,sha,identity,require,atomic
from improvement.pooladapt_router.fiqa.transport import safe


def verify_archives() -> dict:
    """Verify original archive hashes, both manifest copies and every member."""
    base=ROOT/'results/pooladapt_router/fiqa/f2_f3'; manifests={}; result={}
    for kind in ('checkpoint','full_output'):
        path=base/'kaggle_output'/f'fiqa_router_{kind}.zip'
        sidecar=read(path.with_suffix('.sha256.json')); external=read(path.with_suffix('.manifest.json'))
        require(sha(path)==sidecar['archive_sha256'] and path.stat().st_size==sidecar['bytes'],'Required original checksum failed; do not import')
        with zipfile.ZipFile(path) as archive:
            names=archive.namelist(); require(len(names)==len(set(names)) and 'manifest.json' in names,'Duplicate/missing member')
            require(archive.getinfo('manifest.json').file_size<16*1024**2,'Oversized manifest')
            manifest=json.loads(archive.read('manifest.json')); require(manifest==external,'External/internal manifest mismatch')
            require(identity(manifest)==sidecar['manifest_sha256'],'Manifest SHA identity mismatch')
            require(set(names)==set(manifest['files'])|{'manifest.json'},'Incomplete/extra member list')
            require(sum(v.file_size for v in archive.infolist())<8*1024**3,'Uncompressed size bound')
            for name,row in manifest['files'].items():
                safe(name); info=archive.getinfo(name); require(not stat.S_ISLNK(info.external_attr>>16),'Symlink')
                digest=hashlib.sha256(); size=0
                with archive.open(name) as handle:
                    for block in iter(lambda:handle.read(1024*1024),b''): digest.update(block); size+=len(block)
                require(size==info.file_size==row['bytes'] and digest.hexdigest()==row['sha256'],'Member checksum failed: '+name)
            manifests[kind]=manifest
            result[kind]=dict(classification='BYTE_IDENTICAL_TO_ORIGINAL_BIN',sha256=sidecar['archive_sha256'],members_verified=len(manifest['files']),manifest_verified=True,status=manifest['status'],staging_bin_copy_required=False)
    checkpoint=manifests['checkpoint']['files']; full=manifests['full_output']['files']
    result['comparison']=dict(checkpoint_only=sorted(checkpoint.keys()-full.keys()),full_only=sorted(full.keys()-checkpoint.keys()),changed=sorted(k for k in checkpoint.keys()&full.keys() if checkpoint[k]!=full[k]),identical_shared=sum(checkpoint[k]==full[k] for k in checkpoint.keys()&full.keys()))
    atomic(base/'verification/archive_recheck.json',result)
    return result


if __name__=='__main__': print(json.dumps(verify_archives(),indent=2))
