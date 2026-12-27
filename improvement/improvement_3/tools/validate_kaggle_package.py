"""Validate the actual portable bundle with authored fixtures, never TEST/models."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from ..kaggle.portable import read, sha, write


FIXTURE = r'''
import json
from types import SimpleNamespace
from improvement.improvement_3.evaluation.worker import EngineWorker
from improvement.improvement_3.evaluation.final_protocol import configuration,arms
from improvement.improvement_3.agent.state import RetrievalResult,FeatureBundle
from improvement.improvement_3.adapters.reranker import CrossEncoderAdapter
from improvement.improvement_2.cross_domain.scripts.run_cross_domain import candidate_features
from improvement.improvement_3.monitoring.trace import validate_trace
from src.reranking.cross_encoder import CrossEncoderReranker
class Retrieval:
    def retrieve(self,ctx):
        pool=[dict(id='fixture-doc-%03d'%i,text='authored portable fixture evidence',rank=i+1,
            rrf_score=1/(61+i),bm25_rank=i+1,bm25_score=1.,dense_rank=i+1,dense_score=.5) for i in range(100)]
        return RetrievalResult(pool,FeatureBundle(candidates=candidate_features(ctx.request_id,pool),degraded=True))
class Scores:
    def predict(self,pairs):return [-100.] * len(pairs)
identity=dict(corpus_sha256='1'*64,model_id='fixture-only',model_revision='fixture',
    weights_sha256='2'*64,preprocessing=dict(text='original_text',max_length=512))
resource=SimpleNamespace(retriever=Retrieval(),reranker=CrossEncoderAdapter(CrossEncoderReranker(model=Scores()),identity),
    record_kind='mock',models=None)
worker=EngineWorker(resource,configuration(),capture_trace=True)
counts={}
for arm in arms(configuration()):
    if arm['id'] not in ('S0-20','S1-100','S3-20','AUTO-20','AUTO_STABILITY-20'):continue
    value=worker.execute('independently authored portable fixture',arm,'cold')
    assert value['trace_complete'] and value['usage']['logical_spent']<=arm['cap']
    assert value['generation_calls']==0
    validate_trace(value['engine_trace'])
    counts[arm['id']]=value['usage']['logical_spent']
print(json.dumps(dict(status='EXTRACTED_SOURCE_FIXTURE_PASS',logical_pairs=counts)))
'''


def validate(package: Path, output: Path) -> dict:
    """Verify every archived byte and run only synthetic code from extracted sources."""
    manifest=read(package/'input_manifest.json');sidecar=read(package/'input.sha256.json')
    archive=package/'scifact_benchmark_inputs.zip'
    assert sha(archive)==sidecar['archive_sha256']
    assert sha(package/'input_manifest.json')==sidecar['input_manifest_sha256']
    assert all(manifest[k] is False for k in ('protected_queries_included','protected_query_ids_included',
        'qrels_included','credentials_included','historical_outcomes_included','learned_selector_artifacts_included'))
    # This is an exact input allowlist, not filename-based discovery of protected data.
    resource_names=[n for n in manifest['files'] if n.startswith('resources/')]
    expected_corpus={'resources/data/scifact/corpus.jsonl','resources/cache/scifact/metadata.json',
        'resources/cache/scifact/document_ids.json','resources/cache/scifact/embeddings.npy','resources/registration.json'}
    assert {n for n in resource_names if not n.startswith('resources/models/')}==expected_corpus
    assert {n.split('/')[2] for n in resource_names if n.startswith('resources/models/')}=={
        '1110a243fdf4706b3f48f1d95db1a4f5529b4d41','233902d25c440f23af6f7d6e94d2946bac0bee0a'}
    with tempfile.TemporaryDirectory(prefix='ag55-source-fixture-') as folder,zipfile.ZipFile(archive) as z:
        stage=Path(folder)
        assert set(z.namelist())==set(manifest['files'])|{'input_manifest.json'}
        assert z.read('input_manifest.json')==(package/'input_manifest.json').read_bytes()
        for name,row in manifest['files'].items():
            h=hashlib.sha256();size=0
            with z.open(name) as f:
                for block in iter(lambda:f.read(1024**2),b''):h.update(block);size+=len(block)
            assert size==row['bytes'] and h.hexdigest()==row['sha256']
            if name.startswith(('repo/','deps/')):
                target=stage/name;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(z.read(name))
                if name.endswith('.py'):compile(target.read_text(encoding='utf-8-sig'),name,'exec')
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        # External installed dependencies only; no working-repository source fallback.
        root=Path(__file__).resolve().parents[3]
        env['PYTHONPATH']=os.pathsep.join(str(p) for p in (stage/'deps',stage/'repo',
            root/'results/improvement_3/ag3/runtime_deps',root/'.venv/Lib/site-packages'))
        run=subprocess.run([sys.executable,'-B','-c',FIXTURE],cwd=stage/'repo',env=env,
            capture_output=True,text=True,timeout=180)
        if run.returncode:raise RuntimeError('EXTRACTED_FIXTURE_FAILED\n'+run.stderr)
        fixture=json.loads(run.stdout.strip().splitlines()[-1])
    nb=read(package/'ag5_5_scifact_kaggle.ipynb')
    for cell in nb['cells']:
        if cell['cell_type']=='code':
            assert cell['outputs']==[] and cell['execution_count'] is None
            compile(''.join(cell['source']),'<prepared-notebook>','exec')
    result=dict(status='PASS_OFFLINE_ONLY',archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
        input_manifest_sha256=sha(package/'input_manifest.json'),notebook_sha256=sha(package/'ag5_5_scifact_kaggle.ipynb'),
        verified_members=len(manifest['files'])+1,all_member_hashes_and_sizes=True,source_only_isolated_fixture=fixture,
        protected_inputs_absent=True,models_loaded=False,bm25_built=False,external_calls=False,
        gpu_environment_validation='PENDING_AUTHORIZED_KAGGLE_SESSION')
    write(output,result)
    return result


def main() -> None:
    """Run bounded local checks against a prepared resource ZIP."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(validate(a.package,a.output),indent=2))


if __name__=='__main__':main()
