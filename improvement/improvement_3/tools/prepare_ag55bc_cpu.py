"""Build an offline private CPU evaluation package with bounded-memory I/O."""
from __future__ import annotations
from datetime import datetime,timezone
import ast
import email
import hashlib
import json
from pathlib import Path
import zipfile

from ..kaggle.portable import read,write,raw,sha,safe
from ..kaggle.package import zip_files
from .evaluate_ag55bc import ROOT,BASE,SCI

DEST=ROOT/'results/improvement_3/ag5/ag5_5bc_cpu_kaggle'
BUILD=DEST/'package_build'

SOURCES=[
 'improvement/improvement_3/kaggle/'+x+'.py' for x in
 ('cohort_results','cohort_campaign','cohort_checkpoint','portable','package','runtime','full_cohort','results')]
SOURCES += ['improvement/improvement_3/evaluation/'+x+'.py' for x in ('aggregate','final_analysis','final_protocol','protocol','schema')]
SOURCES += ['improvement/improvement_3/agent/'+x+'.py' for x in ('actions','fallback','state','budget')]
SOURCES += ['improvement/improvement_3/adapters/'+x+'.py' for x in ('selector','reranker')]
SOURCES += ['improvement/improvement_3/monitoring/trace.py','src/reranking/cross_encoder.py','src/pooladapt/selector.py','src/pooladapt/features.py','src/evaluation/retrieval_metrics.py']
SOURCES += ['improvement/improvement_3/tools/'+x+'.py' for x in ('evaluate_ag55bc','report_ag55bc','run_ag55bc_cpu')]


def notebook(archive_sha: str,manifest_sha: str) -> dict:
    """Create a single-run notebook with verified automatic input discovery."""
    setup='''from pathlib import Path
import os,sys,json,hashlib,zipfile,stat,shutil,platform,subprocess
EXPECTED_ARCHIVE=ARCHIVE_SHA
EXPECTED_MANIFEST=MANIFEST_SHA
def require(ok,message):
    if not ok:raise RuntimeError(message)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def safe(name):
    from pathlib import PurePosixPath
    p=PurePosixPath(name)
    require(name and chr(92) not in name and ':' not in name and not p.is_absolute() and '..' not in p.parts and str(p)==name,'UNSAFE_PACKAGE_MEMBER')
    return name
require(sys.version_info[:2]==(3,13) and platform.system()=='Linux' and platform.machine()=='x86_64','Use Kaggle Linux x86_64 Python 3.13 CPU image, matching bundled wheels')
require(not Path('/dev/nvidia0').exists(),'Set Accelerator to None; no GPU evaluation is permitted')
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='2'
os.environ.update(CUDA_VISIBLE_DEVICES='',PIP_NO_INDEX='1',PIP_DISABLE_PIP_VERSION_CHECK='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
inputs=Path('/kaggle/input');work=Path('/kaggle/temp/ag55bc_cpu_eval_v1')
require(not work.exists(),'Preserve prior state; use a fresh Save & Run All session')
bins=list(inputs.rglob('ag55bc_cpu_evaluation.bin'))
if bins:
    require(len(bins)==1 and sha(bins[0])==EXPECTED_ARCHIVE,'Attach exactly the approved CPU evaluation BIN')
    with zipfile.ZipFile(bins[0]) as z:
        blob=z.read('cpu_evaluation_manifest.json');require(hashlib.sha256(blob).hexdigest()==EXPECTED_MANIFEST,'CPU_PACKAGE_MANIFEST_HASH')
        package=json.loads(blob)
        require(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(package['files'])|{'cpu_evaluation_manifest.json'},'CPU_PACKAGE_ALLOWLIST')
        require(sum(i.file_size for i in z.infolist())<512*1024**2,'CPU_PACKAGE_SIZE_LIMIT')
        work.mkdir(parents=True)
        for name in z.namelist():
            safe(name);info=z.getinfo(name);require(not stat.S_ISLNK(info.external_attr>>16),'PACKAGE_SYMLINK')
            target=work/name;target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst,1024**2)
else:
    found=[p for p in inputs.rglob('cpu_evaluation_manifest.json') if p.stat().st_size<1024**2 and sha(p)==EXPECTED_MANIFEST]
    require(len(found)==1,'Attach the new private CPU evaluation dataset (BIN or extracted tree)')
    package=json.loads(found[0].read_text());work.mkdir(parents=True)
    for name in package['files']:
        safe(name);src=found[0].parent/name;require(src.is_file() and not src.is_symlink(),'MISSING_OR_SYMLINK_PACKAGE_INPUT')
        dst=work/name;dst.parent.mkdir(parents=True,exist_ok=True)
        with src.open('rb') as a,dst.open('xb') as b:shutil.copyfileobj(a,b,1024**2)
    (work/'cpu_evaluation_manifest.json').write_bytes(found[0].read_bytes())
for name,r in package['files'].items():
    p=work/safe(name);require(p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],'CPU_PACKAGE_MEMBER_HASH: '+name)
outputs=list(inputs.rglob('fiqa_output.bin'))
require(len(outputs)==1,'Attach completed notebook output maithuhuong/pooladapt-fiaq-full; expected exactly one fiqa_output.bin')
archive=outputs[0];sidecar=archive.with_suffix('.sha256.json')
require(sidecar.is_file(),'Missing fiqa_output.sha256.json next to FiQA output')
declared=json.loads(sidecar.read_text())
require(declared['archive_sha256']==package['benchmark_archive_sha256'] and sha(archive)==declared['archive_sha256'],'WRONG_OR_CORRUPT_FIQA_OUTPUT')
deps=work/'cpu_deps'
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--require-hashes','--find-links',str(work/'wheels'),'--target',str(deps),'-r',str(work/'requirements-cpu.lock.txt')],check=True)
env=dict(os.environ,PYTHONPATH=str(deps)+os.pathsep+str(work/'repo'))
probe="import numpy,pydantic,jsonschema,psutil,matplotlib,sys; from improvement.improvement_3.kaggle import cohort_results; from improvement.improvement_3.tools import report_ag55bc; assert psutil.virtual_memory().available>=1536*1024**2, 'Frozen evaluator needs 1.5 GiB available RAM'; print('Offline CPU dependencies and frozen evaluator imports verified')"
subprocess.run([sys.executable,'-B','-c',probe],env=env,check=True,cwd=work/'repo')
print('Inputs, offline dependencies and CPU configuration verified. No models loaded or trials rerun.')
'''.replace('ARCHIVE_SHA',repr(archive_sha)).replace('MANIFEST_SHA',repr(manifest_sha))
    # Avoid accidental replacement in error labels by using literal assignments above.
    run='''subprocess.run([sys.executable,'-B','-m','improvement.improvement_3.tools.run_ag55bc_cpu','--archive',str(archive),'--sidecar',str(sidecar)],env=env,check=True,cwd=work/'repo')
from IPython.display import display,FileLink
display(FileLink('/kaggle/working/ag55bc_cpu_deliverables.zip'))
display(FileLink('/kaggle/working/ag55bc_cpu_deliverables.sha256.json'))
display(FileLink('/kaggle/working/ag55bc_cpu_deliverables.manifest.json'))
'''
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python'),accelerator='none'),cells=[
        dict(cell_type='markdown',id='scope',metadata={},source=[
            '# AG5.5B + AG5.5C — private CPU evaluation\n',
            'Notebook: pooladapt-fiaq-eval. Private • Accelerator None • Internet Off.\n',
            'Attach completed notebook output maithuhuong/pooladapt-fiaq-full and private dataset pooladapt-ag55bc-cpu-evaluation.\n',
            'Save Version → Save & Run All once. No GPU, model calls, retrieval, policy tuning or SciFact reevaluation.\n',
            'Protected TEST qrels and query-level outputs stay private. Frozen 1.5 GiB RAM and integrity checks remain.\n',
            'Kaggle CPU postprocessing time is separate from captured Kaggle T4 benchmark latency and Modal production latency.\n']),
        dict(cell_type='code',id='verify-install-offline',metadata={},execution_count=None,outputs=[],source=setup.splitlines(keepends=True)),
        dict(cell_type='code',id='evaluate-and-export',metadata={},execution_count=None,outputs=[],source=run.splitlines(keepends=True))])


def main() -> None:
    """Package small approved inputs; never construct models or evaluate TEST."""
    BUILD.mkdir(parents=True,exist_ok=True)
    files={}
    def add(name: str,path: Path) -> None:
        safe(name)
        if not path.is_file():raise FileNotFoundError(path)
        files[name]=path
    manifest_path=BASE/'final_upload_v1/input_manifest.json';frozen=read(manifest_path)
    scifrozen=read(ROOT/'results/improvement_3/ag5/ag5_5_kaggle/package_v2/input_manifest.json')
    # Include only the actual import-time closure and imports executed by evaluation.
    for name in SOURCES:
        path=ROOT/name;ast.parse(path.read_text(encoding='utf-8-sig'))
        add('repo/'+name,path)
        for parent in path.parents:
            if parent==ROOT:break
            init=parent/'__init__.py'
            if init.is_file():add('repo/'+init.relative_to(ROOT).as_posix(),init)
    frozen_matches=[]
    for name,p in list(files.items()):
        if name in frozen['files']:
            if sha(p)!=frozen['files'][name]['sha256']:raise ValueError('FROZEN_SOURCE_CHANGED: '+name)
            frozen_matches.append(name)
    for name in ('ag5_4_protocol.json','ag5_4b_auto_policy.json','ag5_4b_evaluation.json','ag5_5_execution.json','ag5_5_kaggle_platform_v1.json'):
        p=ROOT/'improvement/improvement_3/configs'/name
        key='repo/'+p.relative_to(ROOT).as_posix()
        assert sha(p)==(frozen['files'].get(key) or scifrozen['files'][key])['sha256']
        add('repo/'+p.relative_to(ROOT).as_posix(),p)
    for name in ('execution_trace.schema.json','ag3_trace_extension.json','ag5_4b_trace_extension.json'):
        p=ROOT/'improvement/improvement_3/schemas'/name
        assert sha(p)==frozen['files']['repo/'+p.relative_to(ROOT).as_posix()]['sha256']
        add('repo/'+p.relative_to(ROOT).as_posix(),p)
    for name in ('cohort_manifest.json','eligible_query_ids.json','eligibility_attestation.json'):
        add('repo/'+(BASE/'cohort_v1'/name).relative_to(ROOT).as_posix(),BASE/'cohort_v1'/name)
    cohort=read(BASE/'cohort_v1/cohort_manifest.json')
    assert sha(BASE/'cohort_v1/cohort_manifest.json')==frozen['cohort_manifest_sha256']
    assert sha(BASE/'cohort_v1/eligible_query_ids.json')==frozen['eligible_ids_sha256']
    qrels=ROOT/'data/fiqa/qrels/test.tsv'
    assert sha(qrels)==cohort['source_sha256']['data/fiqa/qrels/test.tsv']
    add('repo/data/fiqa/qrels/test.tsv',qrels)
    docs=ROOT/'results/improvement_3/ag5/ag5_3b_modal/transfer/cache/fiqa/document_ids.json'
    assert sha(docs)==frozen['files']['resources/cache/fiqa/document_ids.json']['sha256']
    add('repo/'+docs.relative_to(ROOT).as_posix(),docs)
    for p in (manifest_path,BASE/'final_upload_v1/fiqa_receipt.json',ROOT/'results/improvement_3/ag5/ag5_5_kaggle/package_v2/input_manifest.json'):
        add('repo/'+p.relative_to(ROOT).as_posix(),p)
    # Verify every existing SciFact deliverable, but transfer only three required
    # data artifacts plus the unmodified source manifest and a subset manifest.
    sciman=read(SCI/'deliverables_manifest.json')
    for name,r in sciman['files'].items():
        assert (SCI/name).stat().st_size==r['bytes'] and sha(SCI/name)==r['sha256'],name
    selected=['local_evaluation.private.json','studio_sanitized/studio_aggregate_candidate.json','coverage_and_accounting.json']
    for name in selected:add('repo/'+(SCI/name).relative_to(ROOT).as_posix(),SCI/name)
    add('repo/'+SCI.relative_to(ROOT).as_posix()+'/verified_source_manifest.json',SCI/'deliverables_manifest.json')
    subset=dict(status='COMPLETE',files={n:sciman['files'][n] for n in selected},
        selection='Minimal byte-identical SciFact evidence for cross-domain analysis; no SciFact relevance recomputation.',
        verified_original_manifest_sha256=sha(SCI/'deliverables_manifest.json'))
    write(BUILD/'scifact_subset_manifest.json',subset)
    add('repo/'+SCI.relative_to(ROOT).as_posix()+'/deliverables_manifest.json',BUILD/'scifact_subset_manifest.json')
    wheels=sorted((BUILD/'wheels').glob('*.whl'));assert len(wheels)>=20
    requirements=[];dependencies=[]
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as z:
            meta=email.message_from_bytes(z.read(next(n for n in z.namelist() if n.endswith('.dist-info/METADATA'))))
        dependencies.append(dict(name=meta['Name'],version=meta['Version'],wheel=wheel.name,sha256=sha(wheel)))
        requirements.append(meta['Name']+'=='+meta['Version']+' --hash=sha256:'+sha(wheel))
        add('wheels/'+wheel.name,wheel)
    (BUILD/'requirements-cpu.lock.txt').write_text('\n'.join(sorted(requirements))+'\n',encoding='utf-8')
    add('requirements-cpu.lock.txt',BUILD/'requirements-cpu.lock.txt')
    side=read(BASE/'full_output/fiqa_output.sha256.json')
    previous=read(ROOT/'results/improvement_3/ag5/ag5_5b_fiqa_evaluation/output_integrity.json')
    auth=dict(approved=True,owner='Project owner via explicit pasted CPU-only Kaggle evaluation instruction',
        approved_at=datetime.now(timezone.utc).isoformat(),action='private_cpu_qrels_evaluation',
        private_kaggle_qrels_transfer_authorized=True,private_dataset_required=True,private_notebook_required=True,
        cpu_only=True,internet_off=True,new_inference_authorized=False,modal_authorized=False,
        fiqa_qrels_sha256=sha(qrels),cohort_manifest_sha256=frozen['cohort_manifest_sha256'],
        benchmark_archive_sha256=side['archive_sha256'],protocol_sha256=frozen['protocol_sha256'],
        provenance_limitations=cohort['provenance_limitations'])
    write(BUILD/'cpu_transfer_authorization.json',auth);add('cpu_transfer_authorization.json',BUILD/'cpu_transfer_authorization.json')
    package=dict(format='ag55bc-private-cpu-evaluation-v1',benchmark_archive_sha256=side['archive_sha256'],
        benchmark_manifest_sha256=side['output_manifest_sha256'],checkpoint_uncompressed_bytes=sum(r['bytes'] for r in previous['files'].values()),
        python_profile='CPython 3.13 Linux x86_64',cpu_only=True,protocol_sha256=frozen['protocol_sha256'],
        frozen_source_members_verified=frozen_matches,dependencies=dependencies,
        additional_resource='FiQA document ID inventory only: required by frozen evaluator to reject unknown ranked documents; no corpus text or embeddings.',
        scientific_methodology_changed=False,models_included=False,embeddings_included=False,corpus_text_included=False,
        benchmark_output_included=False,credentials_included=False,protected_qrels_included=True,
        source_sci_evaluation_sha256=sha(SCI/'local_evaluation.private.json'),
        files={n:dict(bytes=p.stat().st_size,sha256=sha(p)) for n,p in sorted(files.items())})
    archive=DEST/'ag55bc_cpu_evaluation.bin'
    write(DEST/'cpu_evaluation_manifest.json',package)
    zip_files(archive,files,package,'cpu_evaluation_manifest.json')
    # One bounded-memory read verifies exact allowlist, bytes and checksums.
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(files)|{'cpu_evaluation_manifest.json'}
        for name,record in package['files'].items():
            h=hashlib.sha256();size=0
            with z.open(name) as f:
                for block in iter(lambda:f.read(1024**2),b''):h.update(block);size+=len(block)
            assert h.hexdigest()==record['sha256'] and size==record['bytes'],name
    checksum=dict(archive_sha256=sha(archive),cpu_evaluation_manifest_sha256=sha(DEST/'cpu_evaluation_manifest.json'))
    write(DEST/'ag55bc_cpu_evaluation.sha256.json',checksum)
    nb=notebook(checksum['archive_sha256'],checksum['cpu_evaluation_manifest_sha256'])
    for cell in nb['cells']:
        if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
    write(DEST/'ag5_5b_c_fiqa_evaluation.ipynb',nb)
    write(DEST/'kernel-metadata.json',dict(id='maithuhuong/pooladapt-fiaq-eval',title='PoolAdapt FiQA CPU evaluation',
        code_file='ag5_5b_c_fiqa_evaluation.ipynb',language='python',kernel_type='notebook',is_private=True,
        enable_gpu=False,enable_internet=False,dataset_sources=['maithuhuong/pooladapt-ag55bc-cpu-evaluation'],
        kernel_sources=['maithuhuong/pooladapt-fiaq-full']))
    write(DEST/'dataset-metadata.json',dict(title='PoolAdapt AG55BC CPU Evaluation',id='maithuhuong/pooladapt-ag55bc-cpu-evaluation',
        licenses=[dict(name='other')],description='PRIVATE protected FiQA TEST qrels and frozen CPU evaluation inputs; never publish.'))
    write(DEST/'preparation_verification.json',dict(status='PACKAGE_PREPARED_AND_CHECKSUM_VERIFIED_NOT_EXECUTED',
        package_bytes=archive.stat().st_size,uncompressed_package_bytes=sum(p.stat().st_size for p in files.values()),
        members=len(files)+1,offline_wheels=len(wheels),python_code_parses=True,notebook_code_parses=True,
        source_sci_deliverables_unchanged=True,local_test_evaluation_executed=False,linux_execution_verified=False,
        qrels_transfer_authorized=True,**checksum))
    print(json.dumps(read(DEST/'preparation_verification.json'),indent=2))


if __name__=='__main__':main()
