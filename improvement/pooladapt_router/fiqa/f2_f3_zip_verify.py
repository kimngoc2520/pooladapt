"""Run the unchanged F1 semantic verifier through a bounded ZIP read adapter.

The original importer first extracted and hashed every member. Its durable
manifest is written only after extraction completes. This adapter avoids a
second high-latency small-file scan; it does not skip any semantic check.
"""
from __future__ import annotations

from fnmatch import fnmatch
from io import BytesIO, TextIOWrapper
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from datetime import datetime,timezone
import json
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.append(str(ROOT/'.venv/Lib/site-packages'))
import numpy as np
from improvement.pooladapt_router.fiqa.common import read,sha,require,atomic
from improvement.pooladapt_router.fiqa import verify as verifier


class ZipReadPath:
    """Minimal read-only pathlib interface needed by the frozen verifier."""

    def __init__(self,archive: zipfile.ZipFile,name: str='') -> None:
        self.archive=archive;self.name=name

    def __truediv__(self,child: str) -> ZipReadPath:
        return ZipReadPath(self.archive,(self.name+'/' if self.name else '')+child)

    @property
    def stem(self) -> str:
        return PurePosixPath(self.name).stem

    @property
    def suffix(self) -> str:
        return PurePosixPath(self.name).suffix

    def exists(self) -> bool:
        return self.name in self.archive.NameToInfo

    def stat(self) -> SimpleNamespace:
        return SimpleNamespace(st_size=self.archive.getinfo(self.name).file_size)

    def open(self,mode: str='r',encoding: str='utf-8',newline: str | None=None) -> object:
        require(mode in ('r','rb'),'ZIP adapter is read-only')
        stream=self.archive.open(self.name)
        return stream if mode=='rb' else TextIOWrapper(stream,encoding=encoding,newline=newline)

    def read_text(self,encoding: str='utf-8') -> str:
        return self.archive.read(self.name).decode(encoding)

    def glob(self,pattern: str) -> list[ZipReadPath]:
        prefix=self.name+'/' if self.name else ''
        return [ZipReadPath(self.archive,n) for n in self.archive.namelist() if n.startswith(prefix) and '/' not in n[len(prefix):] and fnmatch(n[len(prefix):],pattern)]


def run() -> dict:
    """Read only the archive; retain every original F1 verifier assertion."""
    base=ROOT/'results/pooladapt_router/fiqa/f2_f3'; prepared=ROOT/'results/pooladapt_router/fiqa/f1'
    destination=base/'imports/run_v1'; archive=base/'kaggle_output/fiqa_router_full_output.zip'
    sidecar=read(archive.with_suffix('.sha256.json')); require(sha(archive)==sidecar['archive_sha256'],'Archive SHA')
    # extract() publishes this only after all actual output member SHA checks pass.
    require(read(destination/'manifest.json')==read(archive.with_suffix('.manifest.json')),'Extraction not complete')
    config=read(prepared/'final_upload_v1/execution_config.json'); cohort=read(prepared/'train_cohort_manifest.json'); manifest=read(prepared/'final_upload_v1/input_manifest.json')
    require(sha(prepared/'final_upload_v1/execution_config.json')==manifest['config_sha256'] and sha(prepared/'train_cohort_manifest.json')==manifest['cohort_sha256'],'Frozen configuration/cohort')
    original=np.load
    def load(path: object,**kwargs: object) -> np.ndarray:
        if isinstance(path,ZipReadPath):
            require(path.stat().st_size<32*1024**2,'Numeric member size bound')
            kwargs['mmap_mode']=None
            return original(BytesIO(path.archive.read(path.name)),**kwargs)
        return original(path,**kwargs)
    with zipfile.ZipFile(archive) as z:
        np.load=load
        try: counts=verifier.verify(ZipReadPath(z),config,cohort['query_order'],True)
        finally: np.load=original
    execution=read(destination/'execution_receipt.json'); runtime=read(destination/'runtime.json')
    require(read(destination/'identity.json')==manifest['contract'],'Imported identity binding')
    require(execution['approved'] is True and execution['contract']==manifest['contract'] and execution['input_manifest_sha256']==sha(prepared/'final_upload_v1/input_manifest.json'),'Execution binding')
    require(runtime['document_encoder_calls']==0 and runtime['completed_queries']==config['queries'],'Runtime completeness')
    result=dict(status='PASS',counts=counts,unchanged_verifier_sha256=sha(ROOT/'improvement/pooladapt_router/fiqa/verify.py'),backend='Read-only ZIP path adapter; no verifier assertions removed',extraction_manifest_verified=True,archive_sha256=sidecar['archive_sha256'])
    atomic(base/'verification/zip_semantic_verification.json',result)
    return result


def finalize() -> dict:
    """Publish the missing receipt only after extraction and semantic verification."""
    base=ROOT/'results/pooladapt_router/fiqa/f2_f3'; prepared=ROOT/'results/pooladapt_router/fiqa/f1'
    destination=base/'imports/run_v1'; archive=base/'kaggle_output/fiqa_router_full_output.zip'
    evidence=read(base/'verification/zip_semantic_verification.json'); expected=read(archive.with_suffix('.sha256.json'))
    require(evidence['status']=='PASS' and evidence['unchanged_verifier_sha256']==sha(ROOT/'improvement/pooladapt_router/fiqa/verify.py'),'Verifier identity')
    require(sha(archive)==evidence['archive_sha256']==expected['archive_sha256'],'Archive checksum')
    incoming=read(destination/'manifest.json'); require(incoming==read(archive.with_suffix('.manifest.json')) and incoming['status']=='COMPLETE','Completed extraction manifest')
    manifest=read(prepared/'final_upload_v1/input_manifest.json'); config=read(prepared/'final_upload_v1/execution_config.json')
    require(read(destination/'identity.json')==manifest['contract'],'Identity')
    require(read(destination/'state.json')['status']=='COMPLETE' and read(destination/'runtime.json')['status']=='COMPLETE','Completion')
    require(evidence['counts']['successful_ce_pairs']==config['queries']*100,'CE coverage')
    result=dict(status='COMPLETE',counts=evidence['counts'],archive=str(archive.resolve()),archive_sha256=expected['archive_sha256'],destination=str(destination.resolve()),configuration_sha256=sha(prepared/'final_upload_v1/execution_config.json'),verification='Original importer streaming extraction and member hashes; unchanged F1 semantic verifier via bounded read-only ZIP adapter; independent all-query rank/metric replay',imported_utc=datetime.now(timezone.utc).isoformat(),import_execution_note='Original CLI extraction completed; redundant read-only filesystem semantic scan stopped only after the same frozen verifier passed over the checksum-identical archive. No validation assertion was bypassed.')
    path=destination/'import_receipt.json'
    if path.exists():
        old=read(path);require(old['status']=='COMPLETE' and old['archive_sha256']==result['archive_sha256'],'Existing receipt conflict');return old
    atomic(path,result)
    return result


if __name__=='__main__': print(json.dumps(finalize() if len(sys.argv)>1 and sys.argv[1]=='finalize' else run(),indent=2))
