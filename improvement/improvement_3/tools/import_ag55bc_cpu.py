"""Verify/import private Kaggle CPU deliverables using bounded-memory I/O only."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import shutil
import stat
import zipfile


def sha(path: Path) -> str:
    """Hash a download without loading it into memory."""
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def verify(archive: Path,sidecar: Path,package_sidecar: Path,destination: Path | None) -> dict:
    """Reject path aliases, unexpected members, wrong campaign and changed bytes."""
    declared=json.loads(sidecar.read_text(encoding='utf-8'))
    trusted=json.loads(package_sidecar.read_text(encoding='utf-8'))
    if sha(archive)!=declared['archive_sha256']:raise ValueError('DOWNLOAD_ARCHIVE_SHA256_MISMATCH')
    if declared['cpu_package_manifest_sha256']!=trusted['cpu_evaluation_manifest_sha256']:
        raise ValueError('DOWNLOAD_FROM_WRONG_CPU_EVALUATION_PACKAGE')
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist())!=len(set(z.namelist())):raise ValueError('DUPLICATE_OUTPUT_MEMBERS')
        if z.getinfo('deliverables_manifest.json').file_size>16*1024**2:raise ValueError('MANIFEST_SIZE_LIMIT')
        blob=z.read('deliverables_manifest.json')
        if hashlib.sha256(blob).hexdigest()!=declared['deliverables_manifest_sha256']:raise ValueError('DOWNLOAD_MANIFEST_SHA256_MISMATCH')
        m=json.loads(blob)
        if m['status']!='COMPLETE' or m['format']!='ag55bc-cpu-deliverables-v1':raise ValueError('INCOMPLETE_OR_WRONG_FORMAT')
        if m['cpu_package_manifest_sha256']!=trusted['cpu_evaluation_manifest_sha256']:raise ValueError('OUTPUT_CAMPAIGN_MISMATCH')
        if set(z.namelist())!=set(m['files'])|{'deliverables_manifest.json'}:raise ValueError('OUTPUT_ALLOWLIST_MISMATCH')
        total=sum(i.file_size for i in z.infolist())
        if total>2*1024**3:raise ValueError('DELIVERABLES_SIZE_LIMIT')
        for name in z.namelist():
            p=PurePosixPath(name)
            if not name or '\\' in name or ':' in name or p.is_absolute() or '..' in p.parts or str(p)!=name:
                raise ValueError('UNSAFE_DOWNLOAD_MEMBER')
            if name not in ('deliverables_manifest.json','cpu_evaluation_execution.json') and not name.startswith(('ag5_5b_fiqa_evaluation/','ag5_5c_cross_domain/')):
                raise ValueError('UNEXPECTED_DELIVERABLE_TREE')
            if stat.S_ISLNK(z.getinfo(name).external_attr>>16):raise ValueError('DOWNLOAD_SYMLINK')
        for name,record in m['files'].items():
            if z.getinfo(name).file_size!=record['bytes']:raise ValueError('DOWNLOAD_MEMBER_SIZE')
            h=hashlib.sha256()
            with z.open(name) as f:
                for b in iter(lambda:f.read(1024**2),b''):h.update(b)
            if h.hexdigest()!=record['sha256']:raise ValueError('DOWNLOAD_MEMBER_SHA256: '+name)
        for prefix in ('ag5_5b_fiqa_evaluation','ag5_5c_cross_domain'):
            if z.getinfo(prefix+'/deliverables_manifest.json').file_size>16*1024**2:raise ValueError('STAGE_MANIFEST_SIZE_LIMIT')
            stage=json.loads(z.read(prefix+'/deliverables_manifest.json'))
            for name,r in stage['files'].items():
                if m['files'].get(prefix+'/'+name)!=r:raise ValueError('STAGE_MANIFEST_MISMATCH')
        if z.getinfo('ag5_5b_fiqa_evaluation/coverage_and_accounting.json').file_size>1024**2:raise ValueError('COVERAGE_METADATA_SIZE_LIMIT')
        coverage=json.loads(z.read('ag5_5b_fiqa_evaluation/coverage_and_accounting.json'))
        if (coverage['queries'],coverage['measured_trials'],coverage['warm_seeds'])!=(648,19440,9720):
            raise ValueError('INCOMPLETE_FIQA_COVERAGE')
        if z.getinfo('ag5_5c_cross_domain/studio_sanitized/studio_aggregate_candidate.json').file_size>16*1024**2:raise ValueError('STUDIO_METADATA_SIZE_LIMIT')
        studio=json.loads(z.read('ag5_5c_cross_domain/studio_sanitized/studio_aggregate_candidate.json'))
        if len(studio['items'])!=60 or any(i['provenance']['approval_status']!='pending_owner_review' for i in studio['items']):
            raise ValueError('STUDIO_CANDIDATE_SCOPE_MISMATCH')
        if destination is not None:
            if destination.exists():raise ValueError('IMPORT_DESTINATION_EXISTS_PRESERVE_EXISTING_RESULTS')
            destination.parent.mkdir(parents=True,exist_ok=True)
            if shutil.disk_usage(destination.parent).free<total+128*1024**2:raise ValueError('INSUFFICIENT_IMPORT_DISK_SPACE')
            destination.mkdir()
            for name in z.namelist():
                target=destination/name
                if not target.resolve().is_relative_to(destination.resolve()):raise ValueError('IMPORT_PATH_ESCAPE')
                target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst,1024**2)
                if name!='deliverables_manifest.json' and sha(target)!=m['files'][name]['sha256']:raise ValueError('IMPORTED_FILE_CHANGED')
    return dict(status='VERIFIED_AND_IMPORTED' if destination else 'VERIFIED_DOWNLOAD',files=len(m['files'])+1,
        uncompressed_bytes=total,queries=648,measured_trials=19440,warm_seeds=9720,combined_studio_points=60,
        new_model_calls=0,qrels_read=False,evaluation_rerun=False,destination=str(destination) if destination else None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--sidecar',type=Path,required=True)
    p.add_argument('--package-sidecar',type=Path,default=Path(__file__).with_name('ag55bc_cpu_evaluation.sha256.json'))
    p.add_argument('--output',type=Path,help='New import directory; omit to verify only, without extraction')
    a=p.parse_args();print(json.dumps(verify(a.archive,a.sidecar,a.package_sidecar,a.output),indent=2))
