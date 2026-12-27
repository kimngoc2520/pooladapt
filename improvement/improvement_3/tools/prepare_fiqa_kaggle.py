"""Build isolated FiQA resources/notebook; private TEST transfer is approval-gated."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import zipfile
from ..kaggle.portable import read,raw,sha,write
from ..kaggle.package import sources,zip_files
from ..kaggle.cohort_campaign import authorize

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'results/improvement_3/ag5/ag5_5_fiqa_kaggle'
TRANSFER=ROOT/'results/improvement_3/ag5/ag5_3b_modal/transfer'


def notebook(archive_sha: str,manifest_sha: str) -> dict:
    """Private Run All notebook; GPU requires the consolidated sealed receipt."""
    setup=f'''from pathlib import Path
import os,sys,json,hashlib,zipfile,importlib.util
os.environ['CUDA_VISIBLE_DEVICES']='0'
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
archives=list(Path('/kaggle/input').rglob('fiqa_resources.bin'))
EXPECTED_ARCHIVE={archive_sha!r};EXPECTED_MANIFEST={manifest_sha!r}
if archives:
    assert len(archives)==1 and sha(archives[0])==EXPECTED_ARCHIVE
    with zipfile.ZipFile(archives[0]) as z:
        blob=z.read('input_manifest.json');assert hashlib.sha256(blob).hexdigest()==EXPECTED_MANIFEST
        manifest=json.loads(blob);code=z.read('repo/improvement/improvement_3/kaggle/portable.py')
else:
    found=[p for p in Path('/kaggle/input').rglob('input_manifest.json') if p.stat().st_size<16*1024**2 and sha(p)==EXPECTED_MANIFEST]
    assert len(found)==1,'Attach the exact FiQA resource Dataset'
    package=found[0].parent;manifest=json.loads(found[0].read_text());code=(package/'repo/improvement/improvement_3/kaggle/portable.py').read_bytes()
assert hashlib.sha256(code).hexdigest()==manifest['files']['repo/improvement/improvement_3/kaggle/portable.py']['sha256']
bootstrap=Path('/kaggle/temp/fiqa-bootstrap.py');bootstrap.parent.mkdir(parents=True,exist_ok=True)
assert not bootstrap.exists(),'Preserve state; start a fresh session instead of resetting files'
bootstrap.write_bytes(code)
spec=importlib.util.spec_from_file_location('fiqa_portable',bootstrap);portable=importlib.util.module_from_spec(spec);spec.loader.exec_module(portable)
if archives:
    package=Path('/kaggle/temp/fiqa-package');portable.unpack(archives[0],package,EXPECTED_ARCHIVE,'input_manifest.json')
portable.verify_tree(package,manifest)
sys.path[:0]=[str(package/'deps'),str(package/'repo')]
from improvement.improvement_3.kaggle import cohort_campaign,cohort_checkpoint
print('FiQA resource/source hashes verified; no queries or models loaded.')
'''
    run='''receipts=list(Path('/kaggle/input').rglob('fiqa_receipt.json'))
queries=list(Path('/kaggle/input').rglob('fiqa_private_queries.bin'))
assert len(receipts)==len(queries)==1,'Attach the approved sealed FiQA receipt and private query BIN'
receipt=portable.read(receipts[0]);cohort_campaign.authorize(receipt,manifest,'gpu')
notebooks=list(Path('/kaggle/input').rglob('ag5_5b_fiqa_full_cohort.ipynb'))
assert len(notebooks)==1 and sha(notebooks[0])==receipt['notebook_sha256'],'Approved notebook hash mismatch'
assert sha(queries[0])==receipt['private_archive_sha256'],'Private archive SHA256 mismatch'
previous=list(Path('/kaggle/input').rglob('fiqa_checkpoint_previous.bin'))
if previous:
    sides=list(Path('/kaggle/input').rglob('fiqa_checkpoint_previous.sha256.json'))
    assert len(previous)==len(sides)==1
    checkpoint,restored=cohort_checkpoint.restore(previous[0],sides[0],Path('/kaggle/working/fiqa-restore'))
else:
    checkpoint=Path('/kaggle/working/fiqa-checkpoint')
    assert not checkpoint.exists(),'Preserve existing progress; never reset checkpoints'
result=cohort_campaign.run(package,queries[0],receipts[0],checkpoint,Path('/kaggle/working/fiqa_output.bin'))
print(result)  # Status/counts/hashes only; raw TEST text and qrels are never printed.
'''
    emergency='''# Export-only recovery; never dispatch or retry research work.
# cohort_checkpoint.export(checkpoint,Path('/kaggle/working/fiqa_interrupted_output.bin'))
'''
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python'),accelerator='GPU'),
        cells=[dict(cell_type='markdown',id='scope',metadata={},source=['# AG5.5B full FiQA TEST cross-domain benchmark\n',
            'Private datasets/notebook; Internet OFF; free T4, device0 only; FP32/CE batch8/TF32 OFF.\n',
            'One consolidated owner approval; complete648-query cohort, no sampling or policy tuning.\n',
            'Original frozen engine,15 arms, cold/warm seeds, per-trial cache isolation. Qrels stay local.\n',
            'Automatic all-batch execution; clean resume skips every completed key. Unknown work stops.\n',
            'Download fiqa_output.bin and fiqa_output.sha256.json; shard transport avoids2GiB extraction limits.\n'])]+
        [dict(cell_type='code',id=name,metadata={},execution_count=None,outputs=[],source=code.splitlines(keepends=True))
            for name,code in [('verify-resources',setup),('run-full-cohort',run),('export-only-recovery',emergency)]])


def prepare(output: Path) -> dict:
    """Verify compatible existing corpus/cache, then package exact bytes without inference."""
    from ..api.research_resources import ResearchSpec,verified_inputs
    if output.exists():raise ValueError('FIQA_PACKAGE_OUTPUT_EXISTS')
    cohort=read(BASE/'cohort_v1/cohort_manifest.json')
    old=read(TRANSFER/'transfer_manifest.json')
    if sha(TRANSFER/'transfer_manifest.json')!='160d90967ce20ec42d966e982e95e68d4b605012653f6df5e647a8401f65d1c8':raise ValueError('HISTORICAL_RESOURCE_MANIFEST_CHANGED')
    registration=next(r for r in read(TRANSFER/'registration.json')['corpora'] if r['dataset']=='fiqa')
    local=dict(registration,workspace=TRANSFER,corpus_path=TRANSFER/'data/fiqa/corpus.jsonl',dense_cache=TRANSFER/'cache/fiqa',model_roots=(TRANSFER/'models',))
    for kind in ('dense_model','ce_model'):local[kind]=dict(local[kind],local_snapshot=str(TRANSFER/'models'/local[kind]['revision']))
    _,vectors,info=verified_inputs(ResearchSpec(**local));del vectors
    files={}
    for name,row in old['files'].items():
        if name.startswith(('data/fiqa/','cache/fiqa/','models/')):
            p=TRANSFER/name
            if sha(p)!=row['sha256'] or p.stat().st_size!=row['bytes']:raise ValueError('RESOURCE_PROVENANCE_HASH')
            files['resources/'+name]=p
    for p in sources():files['repo/'+p.relative_to(ROOT).as_posix()]=p
    for name in ('ag5_4_protocol.json','ag5_4b_auto_policy.json','ag5_4b_evaluation.json','ag5_5_execution.json'):
        files['repo/improvement/improvement_3/configs/'+name]=ROOT/'improvement/improvement_3/configs'/name
    for p in (ROOT/'improvement/improvement_3/schemas').glob('*.json'):files['repo/'+p.relative_to(ROOT).as_posix()]=p
    files['repo/improvement/improvement_2/configs/query_level_schema.yaml']=ROOT/'improvement/improvement_2/configs/query_level_schema.yaml'
    for name in ('rank_bm25.py','rank_bm25-0.2.2.dist-info/METADATA','rank_bm25-0.2.2.dist-info/LICENSE'):
        files['deps/'+name]=ROOT/'.venv/Lib/site-packages'/name
    output.mkdir(parents=True)
    portable=dict(registration,workspace='.',corpus_path='data/fiqa/corpus.jsonl',dense_cache='cache/fiqa',model_roots=['models'])
    for kind in ('dense_model','ce_model'):portable[kind]=dict(portable[kind],local_snapshot='models/'+portable[kind]['revision'])
    write(output/'registration.json',portable);files['resources/registration.json']=output/'registration.json'
    source_rows={n:sha(p) for n,p in sorted(files.items()) if n.startswith('repo/')}
    models={kind:dict(model_id=portable[kind]['model_id'],revision=portable[kind]['revision'],weights_sha256=portable[kind]['files']['model.safetensors'],
        identity_status='verified_loaded',feature_schema_id=None) for kind in ('dense_model','ce_model')}
    manifest=dict(format='ag55-cohort-input-v1',dataset='fiqa',split='TEST',cohort_count=cohort['eligible_query_count'],
        protocol_sha256=cohort['protocol_sha256'],cohort_manifest_sha256=sha(BASE/'cohort_v1/cohort_manifest.json'),
        eligible_ids_sha256=cohort['eligible_ids_sha256'],cohort_sources_sha256=cohort['source_sha256'],
        source_identity=hashlib.sha256(raw(source_rows)).hexdigest(),models=models,
        environment=read(ROOT/'improvement/improvement_3/configs/ag5_5_kaggle_platform_v1.json'),
        files={n:dict(bytes=p.stat().st_size,sha256=sha(p)) for n,p in sorted(files.items())},
        protected_query_text_included=False,protected_query_ids_included=False,qrels_included=False,
        credentials_included=False,unrelated_historical_outcomes_included=False,learned_selector_artifacts_included=False)
    write(output/'input_manifest.json',manifest)
    archive=output/'fiqa_resources.bin';zip_files(archive,files,manifest,'input_manifest.json')
    write(output/'input.sha256.json',dict(archive_sha256=sha(archive),input_manifest_sha256=sha(output/'input_manifest.json')))
    notebook_path=output/'ag5_5b_fiqa_full_cohort.ipynb'
    write(notebook_path,notebook(sha(archive),sha(output/'input_manifest.json')))
    receipt=dict(approved=False,approved_at='',expires_at='',owner='',action='fiqa_full_cohort',dataset='fiqa',split='TEST',
        protocol_approved=False,fiqa_authorized=False,cohort_approved=False,provenance_limitations_acknowledged=False,
        private_query_transfer_authorized=False,kaggle_gpu_execution_authorized=False,local_qrels_evaluation_authorized=False,
        private_dataset=False,private_notebook=False,internet_disabled=True,free_gpu_only=True,free_quota_confirmed=False,
        external_generation=False,modal_deployment_authorized=False,eligible_query_count=manifest['cohort_count'],
        max_session_seconds=42000,cumulative_runtime_limit_seconds=86400,
        **{k:manifest[k] for k in ('protocol_sha256','cohort_manifest_sha256','source_identity','eligible_ids_sha256')},
        input_manifest_sha256=sha(output/'input_manifest.json'),resource_archive_sha256=sha(archive),
        source_sha256=cohort['source_sha256'],notebook_sha256=sha(notebook_path),
        cases_sha256=None,private_archive_sha256=None,
        proposed_scope='All648 eligible FiQA TEST queries/19440 measured trials/9720 seeds; private transfer +free Kaggle execution +local-only evaluation under one explicit owner decision; no policy optimization or unrelated resources.',
        provenance_limitations=cohort['provenance_limitations'])
    write(BASE/'approval/fiqa_full_cohort.receipt.draft.json',receipt)
    write(BASE/'resource_compatibility.json',dict(status='VERIFIED_REUSABLE_EXISTING_CACHE_NO_INFERENCE',documents=info['documents'],
        corpus_sha256=info['sha256'],shape=[57638,384],dtype='float32',normalization_verified=True,
        original_transfer_manifest_sha256=sha(TRANSFER/'transfer_manifest.json'),model_revisions={k:portable[k]['revision'] for k in ('dense_model','ce_model')},
        bm25='Build once per separately approved runtime owner under existing>=3GiB RAM gate',embeddings_regenerated=False))
    return dict(status='RESOURCES_AND_NOTEBOOK_PREPARED_PRIVATE_TRANSFER_PENDING',archive_bytes=archive.stat().st_size,
        resource_archive_sha256=sha(archive),input_manifest_sha256=sha(output/'input_manifest.json'),notebook_sha256=sha(notebook_path))


def release(manifest_path: Path,receipt_path: Path,output: Path) -> dict:
    """After consolidated approval, seal exact private payload; no further scope gate."""
    manifest=read(manifest_path);receipt=read(receipt_path);authorize(receipt,manifest,'transfer')
    if output.exists():raise ValueError('PRIVATE_FIQA_EXPORT_EXISTS')
    cohort=read(BASE/'cohort_v1/cohort_manifest.json')
    if sha(BASE/'cohort_v1/cohort_manifest.json')!=manifest['cohort_manifest_sha256']:raise ValueError('COHORT_CHANGED')
    if sha(BASE/'cohort_v1/eligible_query_ids.json')!=manifest['eligible_ids_sha256']:raise ValueError('ORDERED_IDS_CHANGED')
    query=ROOT/'data/fiqa/queries.jsonl'
    if sha(query)!=manifest['cohort_sources_sha256']['data/fiqa/queries.jsonl']:raise ValueError('QUERY_SOURCE_CHANGED')
    ids=read(BASE/'cohort_v1/eligible_query_ids.json');wanted=set(ids);texts={}
    with query.open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row['_id'] in wanted:texts[row['_id']]=row['text']
    cases=[dict(query_id=q,query=texts[q]) for q in ids]
    if any(not isinstance(c['query'],str) or not 0<len(c['query'])<=4096 for c in cases):raise ValueError('QUERY_LENGTH_CONTRACT_NO_TRUNCATION')
    output.mkdir(parents=True);write(output/'cases.json',cases)
    receipt=dict(receipt,cases_sha256=sha(output/'cases.json'))
    private=dict(input_manifest_sha256=sha(manifest_path),cohort_manifest_sha256=manifest['cohort_manifest_sha256'],cases_sha256=receipt['cases_sha256'],
        files={'cases.json':dict(bytes=(output/'cases.json').stat().st_size,sha256=receipt['cases_sha256'])})
    archive=output/'fiqa_private_queries.bin';zip_files(archive,{'cases.json':output/'cases.json'},private,'private_manifest.json')
    receipt['private_archive_sha256']=sha(archive)
    write(output/'fiqa_receipt.json',receipt)
    write(output/'private.sha256.json',dict(archive_sha256=sha(archive),cases_sha256=receipt['cases_sha256'],receipt_sha256=sha(output/'fiqa_receipt.json')))
    return dict(status='AUTHORIZED_PRIVATE_FIQA_PAYLOAD_SEALED',query_count=len(cases),archive_sha256=sha(archive),cases_sha256=receipt['cases_sha256'])


def main() -> None:
    """Prepare corpus-only resources or export queries after the one approval gate."""
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    a=s.add_parser('prepare');a.add_argument('--output',type=Path,required=True)
    a=s.add_parser('release');a.add_argument('--manifest',type=Path,required=True);a.add_argument('--receipt',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.output) if a.command=='prepare' else release(a.manifest,a.receipt,a.output),indent=2))


if __name__=='__main__':main()
