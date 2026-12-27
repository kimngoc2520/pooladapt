"""Actual FiQA BIN/member checks and isolated source fixtures; no real inference."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile
from ..kaggle.portable import read,sha,write
from .validate_kaggle_package import FIXTURE


def validate(package: Path, output: Path) -> dict:
    """Verify each actual packaged resource byte, then only execute authored fixtures."""
    manifest=read(package/'input_manifest.json');side=read(package/'input.sha256.json');archive=package/'fiqa_resources.bin'
    if sha(archive)!=side['archive_sha256'] or sha(package/'input_manifest.json')!=side['input_manifest_sha256']:
        raise ValueError('FIQA_RESOURCE_ARCHIVE_OR_MANIFEST_HASH')
    resource_names={n for n in manifest['files'] if n.startswith('resources/') and not n.startswith('resources/models/')}
    if resource_names!={'resources/data/fiqa/corpus.jsonl','resources/cache/fiqa/metadata.json','resources/cache/fiqa/document_ids.json',
        'resources/cache/fiqa/embeddings.npy','resources/registration.json'}:raise ValueError('FIQA_RESOURCE_DATA_ALLOWLIST')
    root=Path(__file__).resolve().parents[3]
    with TemporaryDirectory(prefix='ag55-fiqa-fixture-') as tmp,zipfile.ZipFile(archive) as z:
        stage=Path(tmp)
        if set(z.namelist())!=set(manifest['files'])|{'input_manifest.json'}:raise ValueError('FIQA_PACKAGE_MEMBER_ALLOWLIST')
        if z.read('input_manifest.json')!=(package/'input_manifest.json').read_bytes():raise ValueError('FIQA_EMBEDDED_MANIFEST')
        for name,row in manifest['files'].items():
            h=hashlib.sha256();size=0
            with z.open(name) as f:
                for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk);size+=len(chunk)
            if h.hexdigest()!=row['sha256'] or size!=row['bytes']:raise ValueError('FIQA_MEMBER_HASH')
            if name.startswith(('repo/','deps/')):
                target=stage/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
                if name.endswith('.py'):compile(target.read_text(encoding='utf-8-sig'),name,'exec')
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        env['PYTHONPATH']=os.pathsep.join(map(str,(stage/'deps',stage/'repo',root/'results/improvement_3/ag3/runtime_deps',root/'.venv/Lib/site-packages')))
        code='from improvement.improvement_3.kaggle import cohort_campaign,cohort_checkpoint,cohort_results\n'+FIXTURE
        run=subprocess.run([sys.executable,'-B','-c',code],cwd=stage/'repo',env=env,capture_output=True,text=True,timeout=180)
        if run.returncode:raise RuntimeError('ISOLATED_FIQA_SOURCE_FIXTURE_FAILED\n'+run.stderr)
        fixture=json.loads(run.stdout.strip().splitlines()[-1])
    nb=read(package/'ag5_5b_fiqa_full_cohort.ipynb')
    for cell in nb['cells']:
        if cell['cell_type']=='code':
            if cell['outputs'] or cell['execution_count'] is not None:raise ValueError('UNEXECUTED_NOTEBOOK_REQUIRED')
            compile(''.join(cell['source']),'<fiqa-notebook>','exec')
    result=dict(status='PASS_OFFLINE_FIQA_PACKAGE_CHECKS',resource_archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
        input_manifest_sha256=sha(package/'input_manifest.json'),notebook_sha256=sha(package/'ag5_5b_fiqa_full_cohort.ipynb'),
        verified_members=len(manifest['files'])+1,isolated_source_fixture=fixture,
        protected_query_data_absent=True,qrels_absent=True,credentials_absent=True,
        real_model_inference=False,corpus_embeddings_regenerated=False,bm25_built=False,cloud_execution=False)
    write(output,result);return result


def main() -> None:
    """No protected queries/qrels, model loading or network access."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(validate(a.package,a.output),indent=2))


if __name__=='__main__':main()
