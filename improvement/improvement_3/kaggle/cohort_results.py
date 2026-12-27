"""Authorized local cohort evaluation via the original quality/statistics code."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
from .portable import read,write,raw,sha
from .cohort_campaign import authorize,rows
from .cohort_checkpoint import restore


def aggregate_compact(records: list, quality_records: list[dict], matched: list[dict]) -> dict:
    """The existing aggregator retains six primary/twelve exploratory Holm families."""
    from ..evaluation.final_analysis import aggregate_final
    result=aggregate_final(records,None,quality_records=quality_records)
    result['matched_realized_prefix_checks']=matched
    return result


def evaluate(archive: Path,sidecar: Path,manifest_path: Path,receipt_path: Path,output: Path,cohort: Path,root: Path) -> dict:
    """Check output/cohort/trace integrity before local-only authorized qrels."""
    manifest=read(manifest_path);receipt=read(receipt_path);authorize(receipt,manifest,'evaluate')
    import psutil
    if psutil.virtual_memory().available<1536*1024**2:raise ValueError('LOCAL_EVALUATION_REQUIRES_1_5_GIB_AVAILABLE_RAM')
    checkpoint,exported=restore(archive,sidecar,output)
    identity=exported['identity']
    if (identity['input_manifest_sha256']!=sha(manifest_path) or identity['cases_sha256']!=receipt['cases_sha256']
        or identity['campaign_receipt_sha256']!=sha(receipt_path)):raise ValueError('OUTPUT_CAMPAIGN_IDENTITY')
    starts={p.name.removesuffix('.started.json') for p in checkpoint.glob('session-*.started.json')}
    ends={p.name.removesuffix('.completed.json') for p in checkpoint.glob('session-*.completed.json')}
    if starts!=ends or not starts or (checkpoint/'owner.lock').exists():raise ValueError('UNCERTAIN_OUTPUT_NO_EVALUATION')
    if sha(cohort/'cohort_manifest.json')!=manifest['cohort_manifest_sha256'] or sha(cohort/'eligible_query_ids.json')!=manifest['eligible_ids_sha256']:
        raise ValueError('LOCAL_COHORT_HASH')
    meta=read(cohort/'cohort_manifest.json');ids=read(cohort/'eligible_query_ids.json')
    path=root/'data/fiqa/qrels/test.tsv'
    if sha(path)!=meta['source_sha256']['data/fiqa/qrels/test.tsv']:raise ValueError('LOCAL_QREL_SOURCE_HASH')
    qrels={q:{} for q in ids}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['query-id'] in qrels:qrels[r['query-id']][r['corpus-id']]=float(r['score'])
    from ..evaluation.aggregate import quality
    from ..monitoring.trace import validate_trace
    from ..agent.state import digest
    from ..adapters.reranker import tiered_ranking
    from .results import studio_candidate
    docs=set(read(root/'results/improvement_3/ag5/ag5_3b_modal/transfer/cache/fiqa/document_ids.json'))
    compact=[];metrics=[];matched=[]
    with (output/'compact_rows.private.jsonl').open('x',encoding='utf-8') as store:
        for row in rows(checkpoint,manifest,ids):
            if not set(row.ranking)<=docs or not set(row.pool_order)<=docs:raise ValueError('UNKNOWN_CORPUS_DOCUMENT')
            if row.trace_complete:
                if row.engine_trace is None or digest(row.engine_trace)!=row.trace_sha256:raise ValueError('FULL_TRACE_HASH')
                validate_trace(row.engine_trace)
                if row.trace_budget!=row.engine_trace['final_budget'] or row.auto_decisions!=row.engine_trace.get('auto_decisions',[]):raise ValueError('TRACE_METADATA_MISMATCH')
                if row.usage is None or any(row.usage[k]!=row.trace_budget[k] for k in ('logical_spent','ce_attempts_dispatched')):raise ValueError('TRACE_USAGE_MISMATCH')
            metrics.append(dict(dataset=row.dataset,split=row.split,cache=row.cache,arm=row.arm,query_id=row.query_id,metrics=quality(row.ranking,qrels[row.query_id])))
            if row.arm.startswith(('S3-','AUTO-','AUTO_STABILITY-')):
                depth=int(row.usage['logical_spent']) if row.usage else None
                available=(row.trace_complete and row.status not in ('failed','timed_out','uncertain') and depth is not None
                    and len(row.pool_order)==len(set(row.pool_order))==100 and set(row.pool_order[:depth])==set(row.ce_scores) and len(row.ce_scores)==depth)
                same=None
                if available:
                    ranking=tiered_ranking([dict(id=d,rank=i+1) for i,d in enumerate(row.pool_order)],row.ce_scores)
                    same=[r['id'] for r in ranking[:10]]==row.ranking[:10]
                    if not same:raise ValueError('MATCHED_PREFIX_RANKING_MISMATCH')
                matched.append(dict(dataset=row.dataset,split=row.split,query_id=row.query_id,cache=row.cache,arm=row.arm,
                    logical_pairs=depth,available=available,same_top10=same,new_model_calls=0,live_latency_ms=None,conditional_not_independently_deployable=True))
            item=row.model_copy(update=dict(engine_trace=None,ranking=[],pool_order=[],ce_scores={},
                auto_decisions=[dict(top20_jaccard=row.auto_decisions[-1].get('top20_jaccard'))] if row.auto_decisions else []))
            compact.append(item);store.write(item.model_dump_json()+'\n')
    result=aggregate_compact(compact,metrics,matched)
    status='COMPLETE' if len(compact)==manifest['cohort_count']*30 else 'INCOMPLETE'
    write(output/'quality_records.private.json',metrics);write(output/'matched_records.private.json',matched)
    write(output/'local_evaluation.private.json',dict(status=status,aggregate=result,input_manifest_sha256=sha(manifest_path),
        protocol_sha256=manifest['protocol_sha256'],models=manifest['models'],environment=identity['environment'],
        output_archive_sha256=sha(archive),actual_billed_usd=None,estimated_cash_compute_usd=0,latency_regime='Kaggle, not Modal production'))
    if status=='COMPLETE':write(output/'studio_aggregate_candidate.json',studio_candidate(result,manifest,sha(output/'local_evaluation.private.json'),identity['environment']))
    return dict(status=status,completed_trials=len(compact),expected_trials=manifest['cohort_count']*30,actual_billed_usd=None)


def combine(directories: list[Path],output: Path) -> dict:
    """Combine approved private query-level exports; never pool domains or alter tests."""
    from ..evaluation.final_protocol import FinalTrial
    compact=[];metrics=[];matched=[];protocols=set();models=set()
    for directory in directories:
        meta=read(directory/'local_evaluation.private.json')
        if meta['status']!='COMPLETE':raise ValueError('CROSS_DOMAIN_REQUIRES_COMPLETE_APPROVED_EVALUATIONS')
        protocols.add(meta['protocol_sha256']);models.add(hashlib.sha256(raw(meta['models'])).hexdigest())
        for line in (directory/'compact_rows.private.jsonl').open(encoding='utf-8'):compact.append(FinalTrial.model_validate_json(line))
        metrics+=read(directory/'quality_records.private.json');matched+=read(directory/'matched_records.private.json')
    if {r.dataset for r in compact}!={'scifact','fiqa'}:raise ValueError('TWO_DISTINCT_DOMAINS_REQUIRED')
    if len(protocols)!=1 or len(models)!=1:raise ValueError('CROSS_DOMAIN_PROTOCOL_OR_MODEL_MISMATCH')
    result=aggregate_compact(compact,metrics,matched);write(output,result)
    return dict(status='CROSS_DOMAIN_AGGREGATED_DOMAINS_SEPARATE',auto_scientific_acceptance=result['auto_scientific_acceptance'])


def main() -> None:
    """Explicit local import/evaluation CLI; no automatic relevance access."""
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','sidecar','manifest','receipt','output','cohort'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[3]
    print(json.dumps(evaluate(a.archive,a.sidecar,a.manifest,a.receipt,a.output,a.cohort,root),indent=2))


if __name__=='__main__':main()
