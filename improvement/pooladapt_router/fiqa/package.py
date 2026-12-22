"""Build an isolated, hash-bound FiQA TRAIN campaign without model execution."""
from __future__ import annotations
import ast
import hashlib
from pathlib import Path
from .audit import ROOT,BASE,OUT,CACHE,MODELS,LOCK,EXPECTED
from .common import atomic,read,sha,identity,require
from .transport import archive

SLICES={
 'improvement/pooladapt_router/src/cache_adapter.py':['Candidate'],
 'src/baselines/pace_ef.py':['EPSILON','normalize_rrf_scores'],
 'improvement/pooladapt_router/src/strategies.py':['Action','ACTIONS','FULL','order','select'],
 'src/retrieval/bm25.py':['tokenize','BM25Retriever'],
 'src/retrieval/rrf.py':['RRF_K','fuse_ranked_lists'],
 'src/pooladapt/selector.py':['FROZEN_FEATURES'],
 'src/evaluation/phase2_inputs.py':['validate_pool','frozen_features'],
 'src/evaluation/retrieval_metrics.py':['_relevance','ndcg_at_k','recall_at_k','mrr_at_k'],
 'improvement/pooladapt_router/src/rewards.py':['reward','soft_targets'],
 'improvement/pooladapt_router/src/oracle.py':['winners','bootstrap'],
 'improvement/pooladapt_router/src/features.py':['Q','P1','P2','P3','SCHEMAS'],
}
RUNTIME=['__init__.py','common.py','cohort.py','transport.py','checkpoints.py','gpu.py','engine.py','evaluation.py','frozen_core.py','launch.py','verify.py']


def generate_core() -> dict:
    """Copy exact AST spans; strip dataset I/O imports, never rewrite formulas."""
    pieces=['"""Generated exact pure source spans: see frozen_source_manifest.json."""',
        'from __future__ import annotations','from collections import Counter','from collections.abc import Mapping, Sequence, Iterable',
        'from typing import Any','from dataclasses import dataclass','import re','import math','import numpy as np',
        'from rank_bm25 import BM25Okapi','from .common import require']
    records=[]
    for name,symbols in SLICES.items():
        path=ROOT/name; source=path.read_text(encoding='utf-8-sig'); lines=source.splitlines(keepends=True); found=set()
        for node in ast.parse(source).body:
            names=[node.name] if isinstance(node,(ast.FunctionDef,ast.ClassDef)) else [t.id for t in node.targets if isinstance(t,ast.Name)] if isinstance(node,ast.Assign) else [node.target.id] if isinstance(node,ast.AnnAssign) and isinstance(node.target,ast.Name) else []
            if not set(names)&set(symbols): continue
            first=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])
            snippet=''.join(lines[first-1:node.end_lineno]); pieces.append('\n# '+name+'\n'+snippet)
            found.update(set(names)&set(symbols))
            records.append(dict(source=name,source_sha256=sha(path),symbols=names,first_line=first,last_line=node.end_lineno,span_sha256=hashlib.sha256(snippet.encode()).hexdigest()))
        require(found==set(symbols),'Missing frozen symbols '+name+': '+str(set(symbols)-found))
    target=BASE/'frozen_core.py'; target.write_text('\n'.join(pieces)+'\n',encoding='utf-8',newline='\n')
    result=dict(method='Exact AST source spans, original order within each source; isolated stdlib/numpy/rank_bm25 imports only',spans=records,generated_sha256=sha(target))
    atomic(OUT/'frozen_source_manifest.json',result); return result


def build() -> dict:
    """Freeze protocol, create the three exact-scope BINs and pending receipt."""
    upload=OUT/'final_upload_v1'
    if (upload/'execution_receipt.json').exists(): require(not read(upload/'execution_receipt.json')['approved'],'Preserve approved campaign; prepare a new version rather than rebuilding approved inputs')
    core=generate_core(); cohort=read(OUT/'train_cohort_manifest.json'); upload.mkdir(exist_ok=True)
    from . import frozen_core as f
    config=dict(phase='F1',dataset='fiqa',split='TRAIN',queries=5500,documents=57638,candidates=100,source_top_k=100,rrf_k=60,
        seed=5401,dense_revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41',ce_revision='233902d25c440f23af6f7d6e94d2946bac0bee0a',
        dense_model='sentence-transformers/all-MiniLM-L6-v2',ce_model='cross-encoder/ms-marco-MiniLM-L-6-v2',
        dense_max_length=256,ce_max_length=512,dense_text='title + single space + text; query text only for queries',ce_text='query paired with corpus text only',
        normalization='L2 float32 floor 1e-12',ce_activation='Identity raw logits',precision='FP32',device='cuda:0',tf32=False,
        document_order_sha256=EXPECTED['order'],corpus_sha256=EXPECTED['corpus'],embeddings_sha256=EXPECTED['embeddings'],
        query_order_sha256=cohort['query_order_sha256'],queries_sha256=cohort['train_queries_sha256'],qrels_sha256=cohort['train_qrels_sha256'],
        internal_batch_queries=50,query_batch_size=32,ce_batch_size=8,checkpoint_every_batches=5,session_seconds=39600,export_reserve_seconds=900,
        disk_reserve_bytes=3*1024**3,estimated_bm25_bytes=793977859,max_new_query_embeddings=5500,max_new_ce_pairs=550000,document_encoder_calls=0,
        lambda_grid=[0,.01,.025,.05,.10],budget_caps=[10,20,50],soft_target_temperature=.1,bootstrap=dict(seed=5401,resamples=10000,chunk=250),
        learning_curve=dict(sizes=[647,1500,3000,5500],seeds=[5401,5402,5403],sampling='nested IDs only, before outcomes'),
        action_space=[dict(id=a.id,policy=a.policy,k=a.k) for a in (*f.ACTIONS,f.FULL)],feature_schemas=f.SCHEMAS,
        environment=dict(python=[3,13],versions={'numpy':'2.1.3','torch':'2.11.0+cu130','sentence-transformers':'5.7.0','transformers':'5.20.2','tokenizers':'0.23.3','rank-bm25':'0.2.2'}),
        governance=dict(train_qrels='New F1 explicit private TRAIN transfer scope; old TEST LOCAL_EVALUATOR_ONLY not inherited',no_dev_test=True,no_router_training=True,free_only=True),
        source_policy_identity=identity(core))
    atomic(upload/'execution_config.json',config); atomic(OUT/'frozen_experiment_protocol.json',config)
    files={'resource/corpus.jsonl':ROOT/'data/fiqa/corpus.jsonl',**{'resource/'+n:CACHE/n for n in ('embeddings.npy','document_ids.json','metadata.json')},
        'resource/model_lock.json':LOCK,'protocol/execution_config.json':upload/'execution_config.json',
        **{'protocol/'+n:OUT/n for n in ('train_cohort_manifest.json','source_provenance.json','learning_curve_subsets.json','frozen_source_manifest.json')}}
    lock=read(LOCK)
    for key,rev in [('dense',config['dense_revision']),('cross_encoder',config['ce_revision'])]:
        for name,expected in lock['models'][key]['all_file_sha256'].items():
            path=MODELS/rev/name
            if name=='README.md' and not path.exists(): continue
            require(path.is_file() and sha(path)==expected,'Model source changed '+name); files['resource/models/'+rev+'/'+name]=path
    for name in RUNTIME: files['code/f1/'+name]=BASE/name
    dep=ROOT/'.venv/Lib/site-packages'; files['deps/rank_bm25.py']=dep/'rank_bm25.py'
    for name in ('METADATA','LICENSE.txt','LICENSE'):
        path=dep/'rank_bm25-0.2.2.dist-info'/name
        if path.exists(): files['deps/rank_bm25-0.2.2.dist-info/'+name]=path
    require('deps/rank_bm25-0.2.2.dist-info/METADATA' in files,'Offline dependency metadata absent')
    archive(upload/'fiqa_router_resources.bin',files,dict(format='fiqa-router-resource-v1',split='CORPUS_AND_TRAIN_CODE',cohort_sha256=sha(OUT/'train_cohort_manifest.json')))
    for name,payload in [('queries','prepared_train/train_queries.json'),('qrels','prepared_train/train_qrels.tsv')]:
        archive(upload/f'fiqa_router_train_{name}.bin',{'train_'+name+('.json' if name=='queries' else '.tsv'):OUT/payload,'train_cohort_manifest.json':OUT/'train_cohort_manifest.json'},dict(format='fiqa-router-train-'+name+'-v1',split='TRAIN',queries=5500))
    manifest=dict(format='fiqa-router-input-v1',cohort_sha256=sha(OUT/'train_cohort_manifest.json'),config_sha256=sha(upload/'execution_config.json'),
        source_files={n:sha(BASE/n) for n in RUNTIME},source_identity=identity({n:sha(BASE/n) for n in RUNTIME}),
        inputs={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(upload.glob('*.bin'))})
    import zipfile,json
    manifest['member_allowlists']={p.name:sorted(json.loads(zipfile.ZipFile(p).read('manifest.json'))['files']) for p in sorted(upload.glob('*.bin'))}
    manifest['contract']=dict(dataset='fiqa',split='TRAIN',queries=5500,cohort_sha256=manifest['cohort_sha256'],config_sha256=manifest['config_sha256'],source_identity=manifest['source_identity'],input_archives={n:v['sha256'] for n,v in manifest['inputs'].items()})
    atomic(upload/'input_manifest.json',manifest)
    from .notebook import write_notebook
    write_notebook(OUT/'fiqa_router_full_cohort.ipynb',sha(upload/'input_manifest.json'),manifest)
    receipt=dict(approved=False,status='PENDING_OWNER_APPROVAL',scope='Private TRAIN queries and TRAIN qrels; all5500 queries, all110 engineering batches; free T4 GPU0/CPU; same-contract checkpoint continuation and local import; no paid execution',
        input_manifest_sha256=sha(upload/'input_manifest.json'),notebook_sha256=sha(OUT/'fiqa_router_full_cohort.ipynb'),contract=manifest['contract'],expires=None)
    atomic(upload/'execution_receipt.json',receipt)
    atomic(OUT/'package_report.json',dict(input_bytes=sum(p.stat().st_size for p in upload.iterdir()),input_files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in upload.iterdir()},native_kaggle_executed=False,local_inference_calls=0,external_uploads=0))
    return manifest


if __name__=='__main__': build()
