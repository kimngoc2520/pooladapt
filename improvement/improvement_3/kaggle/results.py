"""Deterministic local output verifier/evaluator; qrels never leave this process."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any
from .portable import approval,read,sha,raw,write,unpack


def records(checkpoint: Path,manifest: dict,ids: list[str],corpus_ids: set[str],qrels: dict | None=None) -> tuple[list,list,list]:
    """Stream full private traces, retain compact metric records in bounded RAM."""
    from ..evaluation.final_protocol import FinalTrial,arms,configuration
    from ..evaluation.aggregate import quality
    from ..agent.state import digest
    from ..adapters.reranker import tiered_ranking
    from ..monitoring.trace import validate_trace
    identity=read(checkpoint/'checkpoint_identity.json')
    for key in ('protocol_sha256','amendment_sha256','cohort_manifest_sha256','source_identity'):
        if identity[key]!=manifest[key]:raise ValueError('OUTPUT_EXECUTION_IDENTITY_MISMATCH')
    frozen_arms={a['id']:a for a in arms(configuration())}
    expected={(q,cache,a) for q in ids for cache in ('cold','warm') for a in frozen_arms}
    starts=Counter();completed={};metrics=[];matched=[]
    for directory in sorted(checkpoint.glob('batch-*')):
        index=int(directory.name.split('-')[1])
        if not 0<=index<30:raise ValueError('UNKNOWN_BATCH_INDEX')
        allowed_ids=set(ids[index*10:(index+1)*10])
        meta=read(directory/'manifest.json')
        if meta['protocol_sha256']!=manifest['protocol_sha256'] or meta['platform']!='kaggle':raise ValueError('BATCH_PROTOCOL_PLATFORM')
        if meta['source_sha256']!=manifest['source_identity'] or meta['resource_sha256']!=manifest['files']['resources/registration.json']['sha256']:
            raise ValueError('BATCH_SOURCE_OR_RESOURCE_IDENTITY')
        if meta['checkpoint_identity_sha256']!=hashlib.sha256(raw(identity)).hexdigest():raise ValueError('BATCH_CHECKPOINT_IDENTITY')
        with (directory/'trials.jsonl').open(encoding='utf-8') as handle:
            while line:=handle.readline(4*1024**2+1):
                if len(line)>4*1024**2:raise ValueError('TRIAL_SIZE_LIMIT')
                event=json.loads(line);key=event['key']
                if event['state']=='started':
                    starts[key]+=1
                    if starts[key]!=1:raise ValueError('REPEATED_TRIAL_DISPATCH')
                    continue
                if event['state']!='completed' or key in completed or starts[key]!=1:raise ValueError('INVALID_TRIAL_LEDGER')
                row=FinalTrial.model_validate(event['trial'])
                if row.status=='uncertain':raise ValueError('UNCERTAIN_DISPATCH_REQUIRES_OWNER_RECONCILIATION')
                if row.query_id not in allowed_ids:raise ValueError('TRIAL_BATCH_COHORT_MISMATCH')
                if (row.query_id,row.cache,row.arm) not in expected or key!=f'{row.query_id}:{row.cache}:{row.arm}':
                    raise ValueError('OUT_OF_COHORT_TRIAL')
                if row.dataset!='scifact' or row.split!='TEST':raise ValueError('WRONG_POPULATION')
                if row.cap!=frozen_arms[row.arm]['cap']:raise ValueError('ARM_CAP_MISMATCH')
                if len(row.ranking)!=len(set(row.ranking)):raise ValueError('DUPLICATE_RANKED_DOCUMENT')
                if not set(row.ranking)<=corpus_ids or not set(row.pool_order)<=corpus_ids:raise ValueError('UNKNOWN_DOCUMENT_ID')
                if row.trace_complete:
                    if row.engine_trace is None or digest(row.engine_trace)!=row.trace_sha256:raise ValueError('FULL_TRACE_HASH_REQUIRED')
                    validate_trace(row.engine_trace)
                    if (row.engine_trace['auto_decisions'] if 'auto_decisions' in row.engine_trace else [])!=row.auto_decisions:
                        raise ValueError('AUTO_TRACE_MISMATCH')
                    if row.usage is None or any(row.usage[k]!=row.trace_budget[k] for k in ('logical_spent','ce_attempts_dispatched')):
                        raise ValueError('TRACE_USAGE_MISMATCH')
                    if row.trace_budget!=row.engine_trace['final_budget']:
                        raise ValueError('TRACE_BUDGET_MISMATCH')
                if qrels is not None:
                    metrics.append(dict(dataset=row.dataset,split=row.split,cache=row.cache,arm=row.arm,query_id=row.query_id,
                        metrics=quality(row.ranking,qrels[row.query_id])))
                if row.arm.startswith(('S3-','AUTO-','AUTO_STABILITY-')):
                    depth=int(row.usage['logical_spent']) if row.usage else None
                    available=(row.trace_complete and row.status not in ('failed','timed_out','uncertain') and depth is not None
                        and len(row.pool_order)==len(set(row.pool_order))==100
                        and set(row.pool_order[:depth])==set(row.ce_scores) and len(row.ce_scores)==depth)
                    same=None
                    if available:
                        reconstructed=tiered_ranking([dict(id=doc,rank=i+1) for i,doc in enumerate(row.pool_order)],row.ce_scores)
                        same=[r['id'] for r in reconstructed[:10]]==row.ranking[:10]
                        if not same:raise ValueError('MATCHED_PREFIX_RANKING_MISMATCH')
                    matched.append(dict(query_id=row.query_id,cache=row.cache,arm=row.arm,logical_pairs=depth,
                        available=available,same_top10=same,new_model_calls=0,live_latency_ms=None,
                        conditional_not_independently_deployable=True))
                # Full traces/rankings stay in verified private ledgers; no large in-memory copy.
                completed[key]=row.model_copy(update=dict(engine_trace=None,ranking=[],pool_order=[],ce_scores={},
                    auto_decisions=[dict(top20_jaccard=row.auto_decisions[-1].get('top20_jaccard'))] if row.auto_decisions else []))
    for key,count in starts.items():
        if key not in completed:raise ValueError('UNCERTAIN_DISPATCH_REQUIRES_OWNER_RECONCILIATION')
    return list(completed.values()),metrics,matched


def studio_candidate(aggregate: dict,manifest: dict,artifact_sha: str,environment: dict) -> dict:
    """Safe aggregate-only candidate; pending review means no automatic publication."""
    items=[]
    for group in aggregate['groups']:
        cohort=hashlib.sha256(raw(dict(cohort=manifest['cohort_manifest_sha256'],cache=group['cache'],environment=environment))).hexdigest()[:32]
        point=next(p for p in aggregate['quality_cost_frontier'] if all(p[k]==group[k] for k in ('dataset','split','cache','arm')))
        logical=group['usage']['logical_spent']['mean']
        items.append(dict(id='K55-'+hashlib.sha256(raw([cohort,group['arm']])).hexdigest()[:20],dataset=group['dataset'],split=group['split'],
            sample_count=group['assigned'],method=group['arm'],budget=int(group['arm'].rsplit('-',1)[1]),comparison_cohort_id=cohort,
            hardware='Kaggle '+environment['gpu'],execution_regime='Kaggle '+group['cache']+' FP32; not Modal latency',
            cost_unit='logical CE pairs/query',cost_definition='Logical work separate from physical attempts and monetary cost',
            models=manifest['models'],quality={a:group['quality'][b]['mean'] for a,b in [('nDCG@10','ndcg10'),('Recall@10','recall10'),('MRR@10','mrr10')]},
            cost=dict(logical_pairs=logical,actual_attempts=group['usage']['ce_attempts_dispatched']['mean'],
                pair_reduction=None if logical is None else 1-logical/100,end_to_end_ms=group['engine_elapsed_ms']['mean'],
                p50_ms=group['engine_elapsed_ms']['p50'],p95_ms=group['engine_elapsed_ms']['p95']),
            budget_utilization=None if logical is None else logical/int(group['arm'].rsplit('-',1)[1]),
            provenance=dict(artifact_id='AG55-KAGGLE',sha256=artifact_sha,source_commit='7deff1dcde824d64b8ced8a5c5c4ebca280246bd',approval_status='pending_owner_review'),
            frontier={'nDCG@10:logical_pairs':point['is_frontier']} if point['is_frontier'] is not None else {}))
    return dict(status='VERIFIED_AGGREGATES_PENDING_OWNER_CATALOG_REVIEW',items=items,
        stopping_analysis=aggregate['stopping_depth_and_budget'],ablation=aggregate['candidate_pool_ablation'],
        statistics=dict(primary=aggregate['primary_cold_contrasts'],exploratory=aggregate['exploratory_auto_contrasts']),
        no_query_text=True,no_qrels=True,no_query_or_document_ids=True,latency_regime='Kaggle; never Modal production latency')


def import_results(archive: Path,sidecar: Path,input_manifest: Path,receipt_path: Path,output: Path) -> dict:
    """Verify output/cohort identity before authorized local relevance evaluation."""
    from .package import ROOT,COHORT
    manifest=read(input_manifest);receipt=read(receipt_path);approval(receipt,manifest,'local_evaluation')
    declared=read(sidecar)
    if not receipt.get('output_archive_sha256') or receipt['output_archive_sha256']!=declared['archive_sha256']:
        raise ValueError('OWNER_TRUSTED_OUTPUT_HASH_REQUIRED')
    if output.exists():raise ValueError('IMPORT_OUTPUT_EXISTS')
    exported=unpack(archive,output,receipt['output_archive_sha256'],'output_manifest.json')
    if exported.get('format')!='pooladapt-ag55-kaggle-output-v1':raise ValueError('OUTPUT_FORMAT')
    if hashlib.sha256(raw(exported)).hexdigest()!=declared['output_manifest_sha256']:raise ValueError('OUTPUT_MANIFEST_HASH')
    identity=read(output/'checkpoint_identity.json')
    if identity!=exported['identity'] or identity['input_manifest_sha256']!=sha(input_manifest):raise ValueError('OUTPUT_INPUT_IDENTITY')
    if receipt.get('cases_sha256')!=identity['cases_sha256']:raise ValueError('OUTPUT_CASES_IDENTITY')
    starts={p.name.replace('.started.json','') for p in output.glob('session-*.started.json')}
    ends={p.name.replace('.completed.json','') for p in output.glob('session-*.completed.json')}
    if not starts or (output/'owner.lock').exists() or starts!=ends:raise ValueError('UNCERTAIN_SESSION_NO_EVALUATION')
    cohort=read(COHORT/'cohort_manifest.json')
    if sha(COHORT/'cohort_manifest.json')!=manifest['cohort_manifest_sha256']:raise ValueError('LOCAL_COHORT_CHANGED')
    ids=read(COHORT/'eligible_query_ids.json')
    if sha(COHORT/'eligible_query_ids.json')!=manifest['eligible_ids_sha256']:raise ValueError('LOCAL_IDS_CHANGED')
    import psutil
    if psutil.virtual_memory().available<1536*1024**2:raise ValueError('LOCAL_EVALUATION_REQUIRES_1_5_GIB_AVAILABLE_RAM')
    # Only now read authorized TEST qrels; no query text file is loaded locally.
    path=ROOT/'data/scifact/qrels/test.tsv'
    if sha(path)!=cohort['source_sha256']['data/scifact/qrels/test.tsv']:raise ValueError('LOCAL_QREL_SOURCE_CHANGED')
    import csv
    qrels={q:{} for q in ids}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            if row['query-id'] in qrels:qrels[row['query-id']][row['corpus-id']]=float(row['score'])
    corpus_ids=set(read(ROOT/'results/improvement_3/ag5/resources/scifact_dense_gpu_v1/document_ids.json'))
    rows,metrics,matched=records(output,manifest,ids,corpus_ids,qrels)
    from ..evaluation.final_analysis import aggregate_final
    aggregate=aggregate_final(rows,None,quality_records=metrics);aggregate['matched_realized_prefix_checks']=matched
    complete=len(rows)==9000 and all(r.status!='uncertain' for r in rows)
    result=dict(status='COMPLETE' if complete else 'INCOMPLETE',expected_trials=9000,completed_trials=len(rows),
        aggregate=aggregate,actual_billed_usd=None,estimated_kaggle_cash_compute_usd=0,
        measurement_scope='Kaggle engine/stage time; no Modal production latency claim',
        input_manifest_sha256=sha(input_manifest),output_archive_sha256=receipt['output_archive_sha256'])
    write(output/'local_evaluation.private.json',result)
    if complete:
        write(output/'studio_aggregate_candidate.json',studio_candidate(aggregate,manifest,sha(output/'local_evaluation.private.json'),identity['environment']))
    return dict(status=result['status'],completed_trials=len(rows),expected_trials=9000,
        studio_candidate_created=complete,actual_billed_usd=None)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','sidecar','manifest','receipt','output'):parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args();print(json.dumps(import_results(a.archive,a.sidecar,a.manifest,a.receipt,a.output),indent=2))


if __name__=='__main__':main()
