"""Prepare a minimal resource/source ZIP and a separately gated private query ZIP."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import zipfile
from .portable import sha,raw,read,write,approval,verify_tree

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'results/improvement_3/ag5/ag5_5_kaggle'
AMENDMENT=ROOT/'improvement/improvement_3/configs/ag5_5_kaggle_platform_v1.json'
COHORT=ROOT/'results/improvement_3/ag5/ag5_5_final/custodian_metadata_v1'
TRANSFER=ROOT/'results/improvement_3/ag5/ag5_3b_modal/transfer'


def sources(root: Path=ROOT) -> list[Path]:
    """Static local-import closure; never include tests, research data or checkpoints."""
    starts=['improvement/improvement_3/evaluation/runner.py','improvement/improvement_3/evaluation/worker.py',
        'improvement/improvement_3/evaluation/final_analysis.py','improvement/improvement_3/api/research_resources.py',
        'improvement/improvement_3/resources/bm25_owner.py','improvement/improvement_3/cloud/gpu.py']
    starts += [p.relative_to(root).as_posix() for p in (root/'improvement/improvement_3/kaggle').glob('*.py')]
    pending=list(starts);seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        seen.add(name);path=root/name
        module=Path(name).with_suffix('').parts;package=list(module[:-1])
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            candidates=[]
            if isinstance(node,ast.ImportFrom):
                prefix=package[:len(package)-node.level+1] if node.level else []
                parts=prefix+(node.module.split('.') if node.module else [])
                candidates=[parts]+[parts+[a.name] for a in node.names if a.name!='*']
            elif isinstance(node,ast.Import):candidates=[a.name.split('.') for a in node.names]
            for parts in candidates:
                if not parts or parts[0] not in ('src','improvement') or 'tests' in parts:continue
                p=root.joinpath(*parts)
                for target in (p.with_suffix('.py'),p/'__init__.py'):
                    if target.is_file():pending.append(target.relative_to(root).as_posix())
        for parent in path.parents:
            if parent==root:break
            if (parent/'__init__.py').is_file():pending.append((parent/'__init__.py').relative_to(root).as_posix())
    return [root/n for n in sorted(seen)]


def zip_files(path: Path,files: dict[str,Path],manifest: dict,manifest_name: str) -> None:
    """Stream deterministic ZIP members; retain originals without staging copies."""
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for name,p in sorted(files.items()):
            info=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            with p.open('rb') as src,z.open(info,'w') as dst:
                import shutil
                shutil.copyfileobj(src,dst,1024*1024)
        info=zipfile.ZipInfo(manifest_name,date_time=(2026,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,raw(manifest))


def prepare(output: Path) -> dict:
    """Package only SciFact resources/models/code; no TEST IDs, query text or qrels."""
    if output.exists():raise ValueError('PACKAGE_OUTPUT_EXISTS')
    old=read(TRANSFER/'transfer_manifest.json')
    if sha(TRANSFER/'transfer_manifest.json')!='160d90967ce20ec42d966e982e95e68d4b605012653f6df5e647a8401f65d1c8':
        raise ValueError('EXISTING_TRANSFER_MANIFEST_CHANGED')
    files={}
    for name,row in old['files'].items():
        if name.startswith(('data/scifact/','cache/scifact/','models/')):
            p=TRANSFER/name
            if sha(p)!=row['sha256'] or p.stat().st_size!=row['bytes']:raise ValueError('RESOURCE_IDENTITY')
            files['resources/'+name]=p
    for p in sources():files['repo/'+p.relative_to(ROOT).as_posix()]=p
    for name in ('ag5_4_protocol.json','ag5_4b_auto_policy.json','ag5_4b_evaluation.json','ag5_5_execution.json','ag5_5_kaggle_platform_v1.json'):
        files['repo/improvement/improvement_3/configs/'+name]=ROOT/'improvement/improvement_3/configs'/name
    for p in (ROOT/'improvement/improvement_3/schemas').glob('*.json'):files['repo/'+p.relative_to(ROOT).as_posix()]=p
    files['repo/improvement/improvement_2/configs/query_level_schema.yaml']=ROOT/'improvement/improvement_2/configs/query_level_schema.yaml'
    for name in ('rank_bm25.py','rank_bm25-0.2.2.dist-info/METADATA','rank_bm25-0.2.2.dist-info/LICENSE'):
        files['deps/'+name]=ROOT/'.venv/Lib/site-packages'/name
    output.mkdir(parents=True)
    config=read(TRANSFER/'registration.json')['corpora'][0]
    if config['dataset']!='scifact':raise ValueError('SCIFACT_REGISTRATION_REQUIRED')
    config=dict(config);config.update(workspace='.',corpus_path='data/scifact/corpus.jsonl',dense_cache='cache/scifact',model_roots=['models'])
    for kind in ('dense_model','ce_model'):
        config[kind]=dict(config[kind],local_snapshot='models/'+config[kind]['revision'])
    write(output/'registration.json',config);files['resources/registration.json']=output/'registration.json'
    source_rows={n:sha(p) for n,p in files.items() if n.startswith('repo/')}
    manifest=dict(format='pooladapt-ag55-kaggle-input-v1',status='PREPARED_WITHOUT_TEST_RELEASE',
        protocol_sha256=sha(ROOT/'improvement/improvement_3/configs/ag5_5_execution.json'),
        amendment_sha256=sha(AMENDMENT),cohort_manifest_sha256=sha(COHORT/'cohort_manifest.json'),
        eligible_ids_sha256=read(COHORT/'cohort_manifest.json')['eligible_ids_sha256'],
        source_identity=hashlib.sha256(raw(source_rows)).hexdigest(),
        models={kind:dict(model_id=config[kind]['model_id'],revision=config[kind]['revision'],
            weights_sha256=config[kind]['files']['model.safetensors'],identity_status='verified_loaded',feature_schema_id=None)
            for kind in ('dense_model','ce_model')},
        files={n:dict(bytes=p.stat().st_size,sha256=sha(p)) for n,p in sorted(files.items())},
        dataset='scifact',protected_queries_included=False,protected_query_ids_included=False,
        qrels_included=False,credentials_included=False,historical_outcomes_included=False,
        learned_selector_artifacts_included=False,environment=read(AMENDMENT))
    write(output/'input_manifest.json',manifest)
    zip_files(output/'scifact_benchmark_inputs.zip',files,manifest,'input_manifest.json')
    # Independently verify every streamed member without model loading/extraction.
    with zipfile.ZipFile(output/'scifact_benchmark_inputs.zip') as z:
        for name,row in manifest['files'].items():
            h=hashlib.sha256()
            with z.open(name) as f:
                for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
            if h.hexdigest()!=row['sha256']:raise ValueError('ZIP_MEMBER_HASH')
    archive=output/'scifact_benchmark_inputs.zip'
    write(output/'input.sha256.json',dict(archive_sha256=sha(archive),input_manifest_sha256=sha(output/'input_manifest.json')))
    from .notebook import notebook
    write(output/'ag5_5_scifact_kaggle.ipynb',notebook(sha(archive),sha(output/'input_manifest.json')))
    template=dict(approved=False,owner='',approved_at='',platform='kaggle',dataset='scifact',split='TEST',
        protocol_approved=False,platform_amendment_approved=False,external_generation=False,fiqa_authorized=False,
        input_manifest_sha256=sha(output/'input_manifest.json'),
        **{k:manifest[k] for k in ('protocol_sha256','amendment_sha256','cohort_manifest_sha256','source_identity')})
    for action in ('private_transfer','gpu_session','local_evaluation'):
        value=dict(template,action=action)
        if action!='local_evaluation':value.update(private_dataset=False,private_notebook=False,internet_disabled=True,frozen_test_release=False)
        if action=='private_transfer':value.update(query_transfer_authorized=False)
        if action=='gpu_session':value.update(kaggle_gpu_execution_authorized=False,batch_indices=[0,1,2],max_session_seconds=3600,
            cases_sha256='',resume_archive_sha256=None)
        if action=='local_evaluation':value.update(local_qrels_evaluation_authorized=False,frozen_test_release=False,cases_sha256='',output_archive_sha256='')
        write(output/(action+'.receipt.draft.json'),value)
    write(output/'kernel-metadata.template.json',dict(id='OWNER/pooladapt-ag55-scifact',title='PoolAdapt AG5.5 SciFact',
        code_file='ag5_5_scifact_kaggle.ipynb',language='python',kernel_type='notebook',is_private=True,
        enable_gpu=True,enable_internet=False,dataset_sources=[]))
    return dict(status='PREPARED_NO_TEST_RELEASE',archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),
        input_manifest_sha256=sha(output/'input_manifest.json'),members=len(manifest['files'])+1)


def release(input_manifest: Path,receipt_path: Path,output: Path) -> dict:
    """After explicit private transfer approval, export only the frozen query cases."""
    manifest=read(input_manifest);r=read(receipt_path);approval(r,manifest,'private_transfer')
    # No source/query-ID file is opened before the separate authorization gate.
    cohort=read(COHORT/'cohort_manifest.json')
    if sha(COHORT/'cohort_manifest.json')!=manifest['cohort_manifest_sha256']:raise ValueError('COHORT_CHANGED')
    query=ROOT/'data/scifact/queries.jsonl'
    if sha(query)!=cohort['source_sha256']['data/scifact/queries.jsonl']:raise ValueError('QUERY_SOURCE_CHANGED')
    ids=read(COHORT/'eligible_query_ids.json')
    if sha(COHORT/'eligible_query_ids.json')!=cohort['eligible_ids_sha256'] or len(ids)!=300:raise ValueError('COHORT_IDS_CHANGED')
    wanted=set(ids);texts={}
    with query.open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row['_id'] in wanted:texts[row['_id']]=row['text']
    cases=[dict(query_id=q,query=texts[q]) for q in ids]
    if any(not isinstance(c['query'],str) or not 0<len(c['query'])<=4096 for c in cases):raise ValueError('QUERY_CONTRACT')
    if output.exists():raise ValueError('PRIVATE_EXPORT_EXISTS')
    output.mkdir(parents=True)
    write(output/'cases.json',cases)
    private=dict(format='ag55-private-query-input-v1',input_manifest_sha256=sha(input_manifest),
        cohort_manifest_sha256=manifest['cohort_manifest_sha256'],transfer_receipt=r,
        files={'cases.json':dict(bytes=(output/'cases.json').stat().st_size,sha256=sha(output/'cases.json'))})
    zip_files(output/'scifact_private_queries.zip',{'cases.json':output/'cases.json'},private,'private_manifest.json')
    write(output/'private.sha256.json',dict(archive_sha256=sha(output/'scifact_private_queries.zip'),cases_sha256=sha(output/'cases.json')))
    return dict(status='AUTHORIZED_PRIVATE_EXPORT_ONLY',cases=300,cases_sha256=sha(output/'cases.json'),
        archive_sha256=sha(output/'scifact_private_queries.zip'))


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('release');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(prepare(args.output) if args.command=='prepare' else release(args.manifest,args.receipt,args.output),indent=2))


if __name__=='__main__':main()
