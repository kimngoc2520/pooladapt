"""Generate an unexecuted private Kaggle notebook with hash-bound bootstrap."""
from __future__ import annotations


def notebook(zip_sha: str,manifest_sha: str) -> dict:
    """No TEST data, approvals or credentials are embedded in notebook cells."""
    setup=f'''from pathlib import Path
import os,sys,json,hashlib,zipfile,importlib.util
os.environ['CUDA_VISIBLE_DEVICES']='0'
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
EXPECTED_ZIP={zip_sha!r}
EXPECTED_MANIFEST={manifest_sha!r}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
archives=list(Path('/kaggle/input').rglob('scifact_benchmark_inputs.zip'))
if archives:
    assert len(archives)==1 and sha(archives[0])==EXPECTED_ZIP
    with zipfile.ZipFile(archives[0]) as z:
        manifest_bytes=z.read('input_manifest.json')
        assert hashlib.sha256(manifest_bytes).hexdigest()==EXPECTED_MANIFEST
        manifest=json.loads(manifest_bytes)
        key='repo/improvement/improvement_3/kaggle/portable.py'
        code=z.read(key)
else:
    matches=[p for p in Path('/kaggle/input').rglob('input_manifest.json') if p.stat().st_size<16*1024**2 and sha(p)==EXPECTED_MANIFEST]
    assert len(matches)==1,'Attach exact prepared input package'
    package=matches[0].parent;manifest=json.loads(matches[0].read_text())
    key='repo/improvement/improvement_3/kaggle/portable.py';code=(package/key).read_bytes()
assert hashlib.sha256(code).hexdigest()==manifest['files'][key]['sha256']
bootstrap=Path('/kaggle/temp/ag55-bootstrap.py');bootstrap.parent.mkdir(parents=True,exist_ok=True)
assert not bootstrap.exists(),'Fresh session or preserve existing owner state'
bootstrap.write_bytes(code)
spec=importlib.util.spec_from_file_location('ag55_bootstrap',bootstrap);portable=importlib.util.module_from_spec(spec);spec.loader.exec_module(portable)
if archives:
    package=Path('/kaggle/temp/ag55-package')
    portable.unpack(archives[0],package,EXPECTED_ZIP,'input_manifest.json')
portable.verify_tree(package,manifest)
sys.path[:0]=[str(package/'deps'),str(package/'repo')]
from improvement.improvement_3.kaggle import runtime
print('Resource/source bundle verified. No TEST cases loaded, no models initialized.')'''
    run='''# MANUAL gates: private Dataset + private Notebook, Internet OFF, fresh owner session receipt.
# No GPU work or query loading occurs without a valid receipt.
receipts=list(Path('/kaggle/input').rglob('session_receipt.json'))
queries=list(Path('/kaggle/input').rglob('scifact_private_queries.zip'))
assert len(receipts)==len(queries)==1,'Attach separately authorized private cases and fresh session receipt'
receipt=portable.read(receipts[0]);portable.approval(receipt,manifest,'gpu_session')
checkpoint=Path('/kaggle/working/ag55-checkpoint')
if receipt.get('resume_archive_sha256'):
    previous=list(Path('/kaggle/input').rglob('checkpoint_previous.zip'))
    assert len(previous)==1
    runtime.restore(previous[0],checkpoint,receipt['resume_archive_sha256'],manifest)
else:
    assert not checkpoint.exists(),'Never discard or reset an existing checkpoint'
result=runtime.run(package,queries[0],receipts[0],checkpoint,Path('/kaggle/working/ag55_session_output.zip'))
print(result)  # Only status, safe error type and archive hashes; no query content.
'''
    emergency='''# OPTIONAL export-only recovery after interruption; this does NOT rerun any trial.
# Execute only if the normal export was not produced, preserving unknown outcomes.
# runtime.export(Path('/kaggle/working/ag55-checkpoint'),Path('/kaggle/working/ag55_interrupted.zip'))
'''
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python'),accelerator='GPU'),cells=[
        dict(cell_type='markdown',metadata={},id='scope',source=['# PoolAdapt AG5.5 private Kaggle GPU benchmark\n',
            'Internet OFF. Private Dataset/Notebook. Select T4; if T4 x2 is assigned, only CUDA device0 is used.\n',
            'TEST queries require a separate private-transfer approval; qrels remain local. No LLM calls, downloads, retries or model substitution.\n',
            'Use the approved software profile matching the prior successful Kaggle run; incompatible environments stop.\n',
            'One session, <=3 batches and <=3600 seconds. Download output ZIP and SHA256 JSON before stopping.\n',
            'Resume only verified private checkpoints with fresh receipts. Unknown dispatch requires owner reconciliation.\n']),
        *[dict(cell_type='code',metadata={},id=name,execution_count=None,outputs=[],source=code.splitlines(keepends=True))
          for name,code in [('verify-input',setup),('execute-authorized-session',run),('export-only-recovery',emergency)]]])
