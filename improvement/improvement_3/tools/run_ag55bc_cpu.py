"""Private Kaggle CPU-only evaluation of previously completed GPU trials."""
from __future__ import annotations
from collections import Counter
from io import BytesIO
from pathlib import Path
import hashlib
import importlib.abc
import importlib.metadata
import json
import os
import platform
import re
import shutil
import stat
import sys
import tempfile
import time
import zipfile

ROOT=Path(__file__).resolve().parents[3]
PACKAGE=ROOT.parent


def require(condition: bool,message: str) -> None:
    """Fail clearly; never rely on assertions disabled by Python optimization."""
    if not condition:raise RuntimeError(message)


def sha(path: Path) -> str:
    """Hash a file in one-MiB blocks."""
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


class NoInference(importlib.abc.MetaPathFinder):
    """Model, cloud and retrieval libraries are unavailable in this entry point."""
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'torch','transformers','sentence_transformers','modal','requests','httpx'}:
            raise RuntimeError('CPU_EVALUATION_FORBIDS_INFERENCE_OR_CLOUD_IMPORT: '+fullname)
        return None


def verified_checkpoint(archive: Path,sidecar: Path,expected: dict) -> tuple[Path,dict]:
    """Verify every nested member; reuse existing extraction or stream a new one."""
    from ..kaggle.portable import read,raw,safe,write
    declared=read(sidecar)
    require(declared['archive_sha256']==expected['benchmark_archive_sha256'],'WRONG_FIQA_OUTPUT_ARCHIVE')
    require(declared['output_manifest_sha256']==expected['benchmark_manifest_sha256'],'WRONG_FIQA_OUTPUT_MANIFEST')
    require(sha(archive)==declared['archive_sha256'],'FIQA_ARCHIVE_CHECKSUM_MISMATCH')
    candidates=list(archive.parent.rglob('fiqa-checkpoint/checkpoint_identity.json'))
    require(len(candidates)<=1,'AMBIGUOUS_ATTACHED_CHECKPOINT')
    existing=bool(candidates)
    checkpoint=candidates[0].parent if existing else PACKAGE/'verified_checkpoint'
    if not existing:checkpoint.mkdir(exist_ok=False)
    space=shutil.disk_usage(PACKAGE).free
    require(space>2*1024**3+(0 if existing else expected['checkpoint_uncompressed_bytes']),
        'CPU_EVALUATION_REQUIRES_2_GIB_FREE_PLUS_CHECKPOINT_IF_NOT_ATTACHED')
    seen={};shards=0
    with zipfile.ZipFile(archive) as outer:
        exported=json.loads(outer.read('sharded_manifest.json'))
        require(exported['format']=='ag55-sharded-checkpoint-v1','WRONG_CHECKPOINT_FORMAT')
        require(hashlib.sha256(raw(exported)).hexdigest()==declared['output_manifest_sha256'],'MANIFEST_CHECKSUM_MISMATCH')
        require(len(outer.namelist())==len(set(outer.namelist())) and set(outer.namelist())==set(exported['files'])|{'sharded_manifest.json'},'OUTER_ALLOWLIST_MISMATCH')
        for name,record in sorted(exported['files'].items()):
            safe(name)
            require(re.fullmatch(r'parts/(root|batch-\d{2})\.bin',name) is not None,'UNEXPECTED_SHARD_NAME')
            require(not stat.S_ISLNK(outer.getinfo(name).external_attr>>16),'ARCHIVE_SYMLINK')
            require(outer.getinfo(name).file_size==record['bytes'] and record['bytes']<128*1024**2,'SHARD_SIZE_LIMIT')
            with tempfile.TemporaryFile(dir=PACKAGE) as temp:
                h=hashlib.sha256();size=0
                with outer.open(name) as f:
                    for block in iter(lambda:f.read(1024**2),b''):h.update(block);size+=len(block);temp.write(block)
                require(size==record['bytes'] and h.hexdigest()==record['sha256'],'SHARD_CHECKSUM_MISMATCH')
                temp.seek(0)
                with zipfile.ZipFile(temp) as part:
                    m=json.loads(part.read('part_manifest.json'))
                    require(m['format']=='ag55-checkpoint-part-v1','WRONG_PART_FORMAT')
                    require(len(part.namelist())==len(set(part.namelist())) and set(part.namelist())==set(m['files'])|{'part_manifest.json'},'INNER_ALLOWLIST_MISMATCH')
                    require(sum(r['bytes'] for r in m['files'].values())<=1536*1024**2,'SHARD_EXTRACTION_LIMIT')
                    for member,info in m['files'].items():
                        safe(member)
                        require(re.fullmatch(r'(checkpoint_identity\.json|session-[a-f0-9]{64}\.(started|completed)\.json|batch-\d{2}/(manifest\.json|trials\.jsonl))',member) is not None,'UNEXPECTED_CHECKPOINT_MEMBER')
                        require(member not in seen and not stat.S_ISLNK(part.getinfo(member).external_attr>>16),'DUPLICATE_OR_SYMLINK_CHECKPOINT_MEMBER')
                        require(part.getinfo(member).file_size==info['bytes'],'INNER_MEMBER_SIZE')
                        h=hashlib.sha256();size=0
                        target=checkpoint/member
                        if not existing:target.parent.mkdir(parents=True,exist_ok=True)
                        with part.open(member) as f:
                            dst=None if existing else target.open('xb')
                            try:
                                for block in iter(lambda:f.read(1024**2),b''):
                                    h.update(block);size+=len(block)
                                    if dst:dst.write(block)
                            finally:
                                if dst:dst.close()
                        require(size==info['bytes'] and h.hexdigest()==info['sha256'],'INNER_MEMBER_CHECKSUM')
                        require(target.is_file() and not target.is_symlink() and target.stat().st_size==size and sha(target)==info['sha256'],'EXTRACTED_CHECKPOINT_CHECKSUM')
                        seen[member]=info
            shards+=1
    require(set(seen)=={p.relative_to(checkpoint).as_posix() for p in checkpoint.rglob('*') if p.is_file()},'CHECKPOINT_EXTRA_OR_MISSING_FILES')
    require(read(checkpoint/'checkpoint_identity.json')==exported['identity'],'CHECKPOINT_IDENTITY_MISMATCH')
    require(len(list(checkpoint.glob('batch-*')))==65,'EXPECTED_65_BATCHES')
    write(PACKAGE/'checkpoint_verification.json',dict(status='VERIFIED',shards=shards,checkpoint_files=len(seen),
        archive_sha256=declared['archive_sha256'],checkpoint_reused=existing,files=seen))
    print(f'Checkpoint verified: {shards} shards, {len(seen)} files, 65 batches.',flush=True)
    return checkpoint,exported


def main(archive: Path,sidecar: Path) -> None:
    """Apply the frozen evaluator and existing reports; export private results only."""
    start=time.monotonic()
    def deny_network(event,args):
        if event in {'socket.connect','socket.getaddrinfo','socket.gethostbyname','socket.sendto'}:
            raise RuntimeError('CPU_EVALUATION_NETWORK_DISABLED')
    sys.addaudithook(deny_network)
    from ..kaggle.portable import read,write,raw
    from ..kaggle import cohort_results
    from . import evaluate_ag55bc as paths
    from . import report_ag55bc as report
    package=read(PACKAGE/'cpu_evaluation_manifest.json')
    require(sys.version_info[:2]==(3,13) and platform.system()=='Linux' and platform.machine()=='x86_64','REQUIRES_LINUX_X86_64_CPYTHON_3_13')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU_ONLY_DEVICE_GUARD_MISSING')
    sys.meta_path.insert(0,NoInference())
    import psutil
    require(psutil.virtual_memory().available>=1536*1024**2,'FROZEN_1_5_GIB_AVAILABLE_RAM_REQUIREMENT')
    checkpoint,exported=verified_checkpoint(archive,sidecar,package)
    out=paths.OUT;out.mkdir(exist_ok=False)
    write(out/'checkpoint_verification.json',read(PACKAGE/'checkpoint_verification.json'))
    original_rows=cohort_results.rows
    coverage=Counter();observed=Counter();warm_seeds=0;decisions=Counter()
    def progress_rows(*args):
        nonlocal warm_seeds
        for n,row in enumerate(original_rows(*args),1):
            coverage[row.query_id]+=1;observed[(row.cache,row.arm)]+=1
            warm_seeds+=row.seed_usage is not None
            for decision in row.auto_decisions:
                for category,values in [('action',[decision.get('action')]),('reason_code',decision.get('reason_codes',[])),
                    ('required_stable_transitions',[decision.get('required_stable_transitions')])]:
                    for value in values:decisions[(row.cache,row.arm,category,str(value))]+=1
            if n%300==0:print(f'FiQA frozen trace validation: {n}/19440',flush=True)
            yield row
        require(len(coverage)==648 and all(n==30 for n in coverage.values()),'INCOMPLETE_QUERY_COVERAGE')
        require(len(observed)==30 and all(n==648 for n in observed.values()),'INCOMPLETE_ARM_CACHE_COVERAGE')
        require(warm_seeds==9720,'INCOMPLETE_WARM_SEEDS')
    def restore_verified(a,s,output):
        require(a==archive and s==sidecar,'UNEXPECTED_EVALUATION_ARCHIVE')
        output.mkdir(exist_ok=False)
        return checkpoint,exported
    cohort_results.restore=restore_verified  # Transport-only; frozen hashes checked above.
    cohort_results.rows=progress_rows
    manifest=paths.BASE/'final_upload_v1/input_manifest.json'
    receipt=paths.BASE/'final_upload_v1/fiqa_receipt.json'
    # Use the original campaign authorization/identity plus this separately bound
    # CPU transfer approval. Original receipt freshness and memory gate remain.
    approved=read(PACKAGE/'cpu_transfer_authorization.json')
    require(approved['approved'] is True and approved['private_kaggle_qrels_transfer_authorized'] is True,'CPU_QREL_TRANSFER_NOT_AUTHORIZED')
    require(sha(receipt)==exported['identity']['campaign_receipt_sha256'],'CAMPAIGN_RECEIPT_MISMATCH')
    print(cohort_results.evaluate(archive,sidecar,manifest,receipt,out/'frozen_evaluation',paths.BASE/'cohort_v1',ROOT),flush=True)
    report.table(out,'auto_decision_distributions.csv',[dict(cache=c,arm=a,category=k,value=v,decision_event_count=n,
        interpretation='Counts of persisted policy decision events; repeated decisions within query retained') for (c,a,k,v),n in sorted(decisions.items())])
    # Reporting consumes only compact outputs and saved SciFact aggregates. It
    # never recomputes SciFact relevance metrics or invokes any model.
    # The accounting reporter reads session markers via this verified copy.
    cp_path=paths.BASE/'full_output/fiqa-checkpoint'
    cp_path.parent.mkdir(parents=True,exist_ok=True)
    cp_path.symlink_to(checkpoint,target_is_directory=True)
    report.main()
    versions={n:importlib.metadata.version(n) for n in ('numpy','pydantic','jsonschema','psutil','matplotlib')}
    metadata=dict(status='COMPLETE',evaluation_platform='Kaggle CPU-only postprocessing',
        evaluation_elapsed_seconds=time.monotonic()-start,host_peak_rss_bytes=__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss*1024,
        python=platform.python_version(),packages=versions,cpu_count=psutil.cpu_count(),
        benchmark_latency_platform='Original Kaggle Tesla T4 FP32; not CPU evaluation or Modal latency',
        new_retrieval_calls=0,new_embedding_calls=0,new_ce_calls=0,new_llm_calls=0,
        scifact_rerun=False,protected_qrels_in_deliverables=False,
        cpu_package_manifest_sha256=sha(PACKAGE/'cpu_evaluation_manifest.json'))
    deliverables=Path('/kaggle/working/ag55bc_cpu_deliverables.zip')
    files={}
    for folder in (paths.OUT,paths.CROSS):
        for p in folder.rglob('*'):
            if p.is_file():files[folder.name+'/'+p.relative_to(folder).as_posix()]=p
    execution=PACKAGE/'cpu_evaluation_execution.json';write(execution,metadata)
    files[execution.name]=execution
    manifest_value=dict(format='ag55bc-cpu-deliverables-v1',status='COMPLETE',
        cpu_package_manifest_sha256=metadata['cpu_package_manifest_sha256'],
        files={n:dict(bytes=p.stat().st_size,sha256=sha(p)) for n,p in sorted(files.items())})
    write(Path('/kaggle/working/ag55bc_cpu_deliverables.manifest.json'),manifest_value)
    from ..kaggle.package import zip_files
    zip_files(deliverables,files,manifest_value,'deliverables_manifest.json')
    side=deliverables.with_suffix('.sha256.json')
    write(side,dict(archive_sha256=sha(deliverables),deliverables_manifest_sha256=hashlib.sha256(raw(manifest_value)).hexdigest(),
        cpu_package_manifest_sha256=metadata['cpu_package_manifest_sha256']))
    # Verify the finished artifact stream, including both per-stage manifests.
    with zipfile.ZipFile(deliverables) as z:
        require(set(z.namelist())==set(files)|{'deliverables_manifest.json'},'FINAL_OUTPUT_ALLOWLIST')
        for name,record in manifest_value['files'].items():
            h=hashlib.sha256()
            with z.open(name) as f:
                for b in iter(lambda:f.read(1024**2),b''):h.update(b)
            require(h.hexdigest()==record['sha256'],'FINAL_OUTPUT_CHECKSUM')
    print(json.dumps(dict(status='AG5.5B_AG5.5C_COMPLETE',archive=str(deliverables),sidecar=str(side),bytes=deliverables.stat().st_size,
        queries=648,measured_trials=19440,warm_seeds=9720,studio_points=60)),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--sidecar',type=Path,required=True)
    a=p.parse_args();main(a.archive,a.sidecar)
