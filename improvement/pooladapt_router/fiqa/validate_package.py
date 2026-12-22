"""Stream real package bytes and inspect extracted code without model loading."""
from __future__ import annotations
import ast
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile
from .audit import ROOT,OUT
from .common import read,sha,require,atomic,identity,validate_authorization
from .transport import extract


def run() -> dict:
    """Verify exact transfer files, real array compatibility and offline closure."""
    upload=OUT/'final_upload_v1'; manifest=read(upload/'input_manifest.json'); config=read(upload/'execution_config.json')
    require(sha(upload/'execution_config.json')==manifest['config_sha256'],'Config SHA')
    expected={'execution_config.json','input_manifest.json','execution_receipt.json'}|set(manifest['inputs'])|{Path(n).with_suffix('.sha256.json').name for n in manifest['inputs']}
    require({p.name for p in upload.iterdir()}==expected,'Extra/missing upload file')
    extracted=OUT/('validation_extracted_'+manifest['source_identity'][:12]); archive_reports={}
    for name,row in manifest['inputs'].items():
        side=read((upload/name).with_suffix('.sha256.json')); require(side['archive_sha256']==row['sha256'],'Input checksum sidecar')
        # Reuse previously verified large staging files via hard links. Changed
        # runtime sources get fresh files; no historical extraction is overwritten.
        from .transport import safe
        with zipfile.ZipFile(upload/name) as z: incoming=json.loads(z.read('manifest.json'))
        for member,details in incoming['files'].items():
            safe(member); prior=OUT/'validation_extracted'/name.removesuffix('.bin')/member
            target=extracted/name.removesuffix('.bin')/member
            if not target.exists() and prior.is_file() and sha(prior)==details['sha256']:
                target.parent.mkdir(parents=True,exist_ok=True); os.link(prior,target)
        result=extract(upload/name,extracted/name.removesuffix('.bin'),row['sha256'],set(manifest['member_allowlists'][name]))
        require(identity(result)==side['manifest_sha256'],'Input manifest identity')
        require(not any(n.endswith(('.pyd','.dll','.exe')) or '/test' in n.lower() or '/dev' in n.lower() or '/scifact' in n.lower() for n in result['files']),'Forbidden payload/native binary')
        archive_reports[name]=dict(bytes=(upload/name).stat().st_size,members=len(result['files']),sha256=row['sha256'])
    resource=extracted/'fiqa_router_resources'
    for name,digest in manifest['source_files'].items(): require(sha(resource/'code/f1'/name)==digest,'Extracted source identity')
    import numpy as np
    array=np.load(resource/'resource/embeddings.npy',mmap_mode='r',allow_pickle=False)
    require(array.shape==(57638,384) and array.dtype==np.float32,'Extracted cache shape')
    for i in range(0,len(array),1024): require(np.isfinite(array[i:i+1024]).all(),'Extracted cache finite')
    require(sha(resource/'resource/corpus.jsonl')==config['corpus_sha256'] and sha(resource/'resource/embeddings.npy')==config['embeddings_sha256'],'Extracted corpus/cache hash')
    env=dict(os.environ); env['PYTHONPATH']=os.pathsep.join([str(resource/'code'),str(resource/'deps'),str(ROOT/'.venv/Lib/site-packages')])
    proc=subprocess.run([sys.executable,'-B','-c',"import f1.engine,f1.evaluation,f1.gpu,f1.launch,f1.verify; import importlib.metadata; assert importlib.metadata.version('rank-bm25')=='0.2.2'; from f1.frozen_core import ACTIONS,SCHEMAS; assert len(ACTIONS)==10 and len(SCHEMAS['FULL'])==16; print('EXTRACTED_IMPORT_CLOSURE_OK')"],cwd=extracted,env=env,text=True,capture_output=True)
    require(proc.returncode==0,'Extracted closure failed '+proc.stdout+proc.stderr)
    notebook=read(OUT/'fiqa_router_full_cohort.ipynb'); cells=0
    for cell in notebook['cells']:
        if cell['cell_type']=='code': ast.parse(''.join(cell['source'])); cells+=1
    receipt=read(upload/'execution_receipt.json')
    require(receipt['input_manifest_sha256']==sha(upload/'input_manifest.json') and receipt['notebook_sha256']==sha(OUT/'fiqa_router_full_cohort.ipynb') and receipt['contract']==manifest['contract'],'Approval/notebook identity')
    if receipt['approved']: validate_authorization(receipt)
    else: require(receipt['status']=='PENDING_OWNER_APPROVAL','Unknown authorization status')
    require(config['queries']==5500 and config['max_new_ce_pairs']==550000,'Full campaign scope')
    report=dict(status='PASS',archives=archive_reports,notebook_syntax_cells=cells,closure=proc.stdout.strip(),
        authorization_status=receipt['status'],receipt_sha256=sha(upload/'execution_receipt.json'),notebook_sha256=sha(OUT/'fiqa_router_full_cohort.ipynb'),
        native_kaggle_execution='NOT_EXECUTED_UNVERIFIED',neural_inference_calls=0,full_local_bm25_builds=0,windows_native_payloads=0,external_uploads=0)
    atomic(OUT/'packaging_validation.json',report); print(json.dumps(report,indent=2)); return report


if __name__=='__main__': run()
