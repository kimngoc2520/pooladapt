"""Read-only recovery audit; never inspect benchmark TEST payloads/outcomes."""
from __future__ import annotations
import json
import sys
from typing import Any
from pathlib import Path
import numpy as np
from .common import sha,read,atomic,csv_write,require,identity
from .cohort import train_qrels,extract_queries,nested_subsets

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'improvement/pooladapt_router/fiqa'
OUT=ROOT/'results/pooladapt_router/fiqa/f1'
CACHE=ROOT/'results/cross_domain/fiqa_cache_complete/cache'
MODELS=ROOT/'results/improvement_3/ag5/ag5_3b_modal/transfer/models'
LOCK=ROOT/'results/cross_domain/fiqa_transfer/model_lock.json'
EXPECTED={'corpus':'ff593e4df9933955dc3af83be0c3fa28ac7465f627e08c2e53593e734d506517',
 'order':'6d2a7de6cb3b936b8a41569ac5cef969d227b76b6bba0e725e6075a808ab967f',
 'embeddings':'a86cdf362d651c446044c5f9b4df0af80a717e1a1e8180deff2490b101186a07',
 'ids':'5ca5698cd3de6c10fb019abed0ef89912cffcd8c4628ab98a7a3b39fbf23fb87',
 'handover':'c50f6593eb1062eb626d3399ea39123838424fccfd2b2fe3a64931eef71dff2f',
 'models_zip':'9f53167d69bf9e897ff36d7d8335d9ef75b6a6ce2f4e66ac8b282d787709b174'}


def run() -> dict:
    """Verify actual recovery inputs and extract only authorized TRAIN records."""
    require(not(OUT/'train_cohort_manifest.json').exists(),'F1 audit already exists')
    OUT.mkdir(parents=True,exist_ok=True); records=[]
    def item(name: str,path: Path,phase: str,decision: str,count: Any = '',notes: str = '',expected: str | None = None) -> None:
        available=path.is_file(); checksum=sha(path) if available else ''
        if expected: require(checksum==expected,'Historical SHA mismatch: '+name)
        records.append(dict(resource_name=name,source_phase=phase,actual_path=str(path),resource_type=path.suffix,
            available=available,compatible=available,split='CORPUS_ONLY' if name in {'corpus','embeddings','ids','handover','models_zip'} else 'TRAIN or shared code',
            row_count=count,file_size=path.stat().st_size if available else 0,sha256=checksum,
            provenance_status='verified current bytes; historical source revision/download linkage not independently established',
            reuse_decision=decision,missing_work=notes,estimated_compute_time='I/O only locally; no model inference',notes=notes))
    corpus=ROOT/'data/fiqa/corpus.jsonl'; ids=[]; empty=0
    require(sha(corpus)==EXPECTED['corpus'],'Corpus checksum')
    with corpus.open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line); ids.append(r['_id']); empty+=not r['text'].strip()
    require(len(ids)==len(set(ids))==57638 and identity(ids)==EXPECTED['order'],'Corpus count/order')
    meta=read(CACHE/'metadata.json'); mapping=read(CACHE/'document_ids.json')
    require(mapping==ids and meta['status']=='COMPLETE' and meta['shape']==[57638,384],'Cache identity/completeness')
    contract=meta['contract']
    require(contract['corpus_sha256']==EXPECTED['corpus'] and contract['max_seq_length']==256
        and contract['text_construction']=='title + single space + text, without stripping'
        and contract['normalization']=='src.retrieval.dense.DenseRetriever._normalize, floor=1e-12','Embedding preprocessing')
    array=np.load(CACHE/'embeddings.npy',mmap_mode='r',allow_pickle=False)
    require(array.shape==(57638,384) and array.dtype==np.float32,'Embedding shape/dtype')
    max_error=0.
    for start in range(0,len(array),1024):
        part=array[start:start+1024]; require(np.isfinite(part).all(),'Nonfinite embedding')
        max_error=max(max_error,float(np.max(abs(np.linalg.norm(part,axis=1)-1))))
    require(max_error<1e-5,'Embedding normalization')
    item('corpus',corpus,'Task A','DIRECT_REUSE',57638,expected=EXPECTED['corpus'])
    item('embeddings',CACHE/'embeddings.npy','Task A','DIRECT_REUSE',57638,expected=EXPECTED['embeddings'])
    item('ids',CACHE/'document_ids.json','Task A','DIRECT_REUSE',57638,expected=EXPECTED['ids'])
    item('cache_metadata',CACHE/'metadata.json','Task A','DIRECT_REUSE',notes='CPU prefix4352 plus historical GPU continuation; preserve mixed-device provenance')
    item('handover',ROOT/'results/cross_domain/fiqa_task_a_handover.zip','Task A','DIRECT_REUSE',expected=EXPECTED['handover'],notes='Verified replacement; no original fiqa_cache_complete.zip required')
    item('models_zip',ROOT/'results/cross_domain/fiqa_transfer/fiqa_models.zip','Task A','DIRECT_REUSE',expected=EXPECTED['models_zip'])
    lock=read(LOCK)
    for kind,row in lock['models'].items():
        revision=row['identity']['local_snapshot_directory_revision']
        require(revision in {'1110a243fdf4706b3f48f1d95db1a4f5529b4d41','233902d25c440f23af6f7d6e94d2946bac0bee0a'},'Model revision')
        for name,expected in row['all_file_sha256'].items():
            if name=='README.md': continue
            item(kind+'/'+name,MODELS/revision/name,'Task A / AG5.3B','DIRECT_REUSE',expected=expected)
    qrel_path=ROOT/'data/fiqa/qrels/train.tsv'; qrels=train_qrels(qrel_path,set(ids)); train=sorted(qrels,key=int)
    require(len(train)==5500,'FiQA TRAIN count differs; do not fabricate records')
    cases=extract_queries(ROOT/'data/fiqa/queries.jsonl',train)
    staging=OUT/'prepared_train'; staging.mkdir()
    atomic(staging/'train_queries.json',cases)
    qrel_copy=staging/'train_qrels.tsv'
    with qrel_copy.open('w',encoding='utf-8',newline='') as f:
        f.write('query-id\tcorpus-id\tscore\n')
        for q in train:
            for d,v in sorted(qrels[q].items(),key=lambda r:int(r[0])): f.write(f'{q}\t{d}\t{v:g}\n')
    cohort=dict(dataset='fiqa',split='TRAIN',queries=len(train),qrel_rows=sum(map(len,qrels.values())),
        positive_qrels=sum(v>0 for rel in qrels.values() for v in rel.values()),excluded_queries=0,excluded_qrels=0,
        query_order=train,query_order_sha256=identity(train),train_queries_sha256=sha(staging/'train_queries.json'),
        train_qrels_sha256=sha(qrel_copy),corpus_sha256=EXPECTED['corpus'],document_order_sha256=EXPECTED['order'],
        source_queries_sha256=sha(ROOT/'data/fiqa/queries.jsonl'),source_train_qrels_sha256=sha(qrel_path),
        eligible_full_cohort=True,dev_test_text_retained=False,dev_test_outcomes_accessed=False)
    atomic(OUT/'train_cohort_manifest.json',cohort)
    atomic(OUT/'train_eligibility_report.json',dict(status='PASS',queries=5500,qrel_rows=cohort['qrel_rows'],positive_eligible=5500,
        missing_queries=0,duplicate_train_queries=0,invalid_qrels=0,invalid_corpus_references=0,exclusions=0,empty_corpus_texts=empty))
    (OUT/'train_query_order.sha256').write_text(identity(train)+'\n',encoding='utf-8')
    (OUT/'train_qrels.sha256').write_text(sha(qrel_copy)+'\n',encoding='utf-8')
    atomic(OUT/'source_provenance.json',dict(corpus=EXPECTED['corpus'],query_source=cohort['source_queries_sha256'],
        train_qrels_source=cohort['source_train_qrels_sha256'],history='Local BEIR-format resources; original dataset revision/download provenance incomplete; do not upgrade historical evidence.',
        embedding_max_norm_error=max_error,document_encoder_calls=0,model_lock_sha256=sha(LOCK),
        test_resources='AG5.5 benchmark caches are TEST-scoped; filenames/manifests inspected only; no private payload or per-query outcomes opened',
        qrels_scope='Historical LOCAL_EVALUATOR_ONLY applies to prior TEST benchmark; F1 TRAIN-only payload separately permitted by this user request, transfer still pending owner approval.'))
    atomic(OUT/'learning_curve_subsets.json',nested_subsets(train,[647,1500,3000,5500],[5401,5402,5403]))
    for name in ['query_embeddings','bm25_top100','dense_top100','rrf_pools','candidate_features','query_features','full_ce_scores','train_outcomes','persisted_bm25_index']:
        item('train_'+name,OUT/'not_available'/name,'FiQA TRAIN inventory','MISSING',0,
             'No compatible TRAIN declaration/cache found in inspected data, cross_domain, Task A and AG5.5 resource manifests. Compute on Kaggle only; checkpoint each completed record.')
    for name,path in [('R1_policies','improvement/pooladapt_router/src/strategies.py'),('R1_metrics','src/evaluation/retrieval_metrics.py'),
        ('R1_rewards','improvement/pooladapt_router/src/rewards.py'),('R1_bootstrap','improvement/pooladapt_router/src/oracle.py'),
        ('R2_schema','results/pooladapt_router/r2/shared/feature_contract.json'),('BM25','src/retrieval/bm25.py'),
        ('RRF','src/retrieval/rrf.py'),('historical_features','src/evaluation/phase2_inputs.py'),
        ('rank_bm25_offline','.venv/Lib/site-packages/rank_bm25.py'),('old_checkpoint_design','improvement/improvement_3/kaggle/cohort_checkpoint.py')]:
        item(name,ROOT/path,'Original / Router / Kaggle','REUSE_WITH_ADAPTER',notes='Pure function extraction or design reuse; old TEST approval wrappers and API dependencies excluded')
    csv_write(OUT/'resource_reuse_matrix.csv',records)
    print(json.dumps(dict(status='AUDIT_COMPLETE',train_queries=len(train),qrel_rows=cohort['qrel_rows'],corpus_encoder_calls=0)),flush=True)
    return cohort
