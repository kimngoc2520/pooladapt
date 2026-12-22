"""Low-memory local import: verify alignment, never infer or reevaluate quality."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
from pathlib import Path
import zipfile
import json
from .common import read,sha,require,atomic
from .transport import extract,OUTPUT_PATTERN
from .verify import verify


def import_output(archive: Path,sidecar: Path,destination: Path,input_manifest: Path,config_path: Path,
                  cohort_path: Path,allow_partial: bool=False) -> dict:
    """Extract to a new directory, stream query caches and write import receipt."""
    require(not destination.exists(),'Import requires a new version directory; existing work is preserved')
    manifest=read(input_manifest); config=read(config_path); cohort=read(cohort_path)
    require(sha(config_path)==manifest['config_sha256'] and sha(cohort_path)==manifest['cohort_sha256'],'Local frozen protocol identity changed')
    expected=read(sidecar); require(sha(archive)==expected['archive_sha256'],'Output archive SHA mismatch')
    with zipfile.ZipFile(archive) as z:
        require(z.getinfo('manifest.json').file_size<16*1024**2,'Output manifest too large')
        incoming=json.loads(z.read('manifest.json'))
        require(incoming['format']=='fiqa-router-output-v1' and incoming['identity']==manifest['contract'],'Foreign output identity')
        require(incoming['status']=='COMPLETE' or (allow_partial and incoming['status']=='PARTIAL'),'Partial output cannot be imported as COMPLETE')
        require(all(OUTPUT_PATTERN.fullmatch(n) for n in incoming['files']),'Unexpected output member scope')
    extract(archive,destination,expected['archive_sha256'],set(incoming['files']))
    require(read(destination/'identity.json')==manifest['contract'],'Output identity file mismatch')
    complete=incoming['status']=='COMPLETE'; require(read(destination/'state.json')['status']==incoming['status'],'Completion receipt conflict')
    counts=verify(destination,config,cohort['query_order'],complete)
    execution=read(destination/'execution_receipt.json')
    require(execution['approved'] is True and execution['contract']==manifest['contract'] and execution['input_manifest_sha256']==sha(input_manifest),'Execution approval binding')
    if complete:
        runtime=read(destination/'runtime.json')
        require(runtime['document_encoder_calls']==0 and runtime['completed_queries']==config['queries'],'Runtime completeness/document reuse')
    result=dict(status=incoming['status'],counts=counts,archive=str(archive.resolve()),archive_sha256=expected['archive_sha256'],
        destination=str(destination.resolve()),configuration_sha256=sha(config_path),verification='Streaming checks only; no model inference or metric reevaluation',imported_utc=datetime.now(timezone.utc).isoformat())
    atomic(destination/'import_receipt.json',result); return result


def main() -> None:
    """Import an actual full-cohort download, or print an existing receipt."""
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('archive',type=Path,nargs='?'); parser.add_argument('--summary',type=Path)
    parser.add_argument('--sidecar',type=Path); parser.add_argument('--destination',type=Path); parser.add_argument('--allow-partial',action='store_true')
    parser.add_argument('--prepared',type=Path,default=Path('results/pooladapt_router/fiqa/f1')); args=parser.parse_args()
    if args.summary: print(json.dumps(read(args.summary/'import_receipt.json'),ensure_ascii=False,indent=2)); return
    require(args.archive is not None,'Archive required'); base=args.prepared
    dest=args.destination or base/'imports'/('run_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    result=import_output(args.archive,args.sidecar or args.archive.with_suffix('.sha256.json'),dest,base/'final_upload_v1/input_manifest.json',base/'final_upload_v1/execution_config.json',base/'train_cohort_manifest.json',args.allow_partial)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
