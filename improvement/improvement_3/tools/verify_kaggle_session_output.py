"""Verify one downloaded checkpoint and accounting without local qrel evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import zipfile

from ..kaggle.portable import read, raw, sha, write, safe


def verify(download: Path, output: Path) -> dict:
    """Verify exported bytes, full traces, coverage and physical inference totals."""
    from ..kaggle.results import records
    root=Path(__file__).resolve().parents[3]
    base=root/'results/improvement_3/ag5/ag5_5_kaggle'
    manifest=read(base/'package_v2/input_manifest.json')
    side=read(download/'ag55_session_output.sha256.json')
    archive=download/'ag55_session_output.zip';checkpoint=download/'ag55-checkpoint'
    if sha(archive)!=side['archive_sha256']:raise ValueError('OUTPUT_ARCHIVE_HASH')
    with zipfile.ZipFile(archive) as z:
        exported=__import__('json').loads(z.read('output_manifest.json'))
        if hashlib.sha256(raw(exported)).hexdigest()!=side['output_manifest_sha256']:raise ValueError('OUTPUT_MANIFEST_HASH')
        if set(z.namelist())!=set(exported['files'])|{'output_manifest.json'}:raise ValueError('OUTPUT_ALLOWLIST')
        for name,row in exported['files'].items():
            safe(name);h=hashlib.sha256();size=0
            with z.open(name) as f:
                for block in iter(lambda:f.read(1024**2),b''):h.update(block);size+=len(block)
            if h.hexdigest()!=row['sha256'] or size!=row['bytes']:raise ValueError('OUTPUT_MEMBER_HASH')
            if sha(checkpoint/name)!=row['sha256']:raise ValueError('DOWNLOADED_CHECKPOINT_MISMATCH')
    if {p.relative_to(checkpoint).as_posix() for p in checkpoint.rglob('*') if p.is_file()}!=set(exported['files']):
        raise ValueError('DOWNLOADED_CHECKPOINT_EXTRAS')
    identity=read(checkpoint/'checkpoint_identity.json')
    if identity!=exported['identity'] or identity['input_manifest_sha256']!=sha(base/'package_v2/input_manifest.json'):
        raise ValueError('CHECKPOINT_INPUT_IDENTITY')
    starts={p.name.removesuffix('.started.json') for p in checkpoint.glob('session-*.started.json')}
    ends={p.name.removesuffix('.completed.json') for p in checkpoint.glob('session-*.completed.json')}
    if not starts or starts!=ends or (checkpoint/'owner.lock').exists():raise ValueError('UNCERTAIN_SESSION')
    ids=read(root/'results/improvement_3/ag5/ag5_5_final/custodian_metadata_v1/eligible_query_ids.json')
    if hashlib.sha256(__import__('json').dumps(ids,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()!=manifest['eligible_ids_sha256']:
        raise ValueError('COHORT_ORDER_CHANGED')
    docs=read(root/'results/improvement_3/ag5/ag5_3b_modal/transfer/cache/scifact/document_ids.json')
    rows,_,_=records(checkpoint,manifest,ids,set(docs),None)
    per_query=Counter(r.query_id for r in rows);full_queries=sum(n==30 for n in per_query.values())
    sessions=[read(p) for p in checkpoint.glob('session-*.completed.json')]
    totals=Counter()
    for row in rows:
        for usage in (row.usage,row.seed_usage):
            if usage:
                for key in ('ce_attempts_dispatched','successful_pairs','uncertain_pairs','logical_spent','cache_hits'):
                    totals[key]+=usage[key]
    actual_ce=sum(s['actual_cuda_inference']['cross_encoder']['attempted'] for s in sessions)
    actual_queries=sum(s['actual_cuda_inference']['embedding']['attempted'] for s in sessions)
    seeds=sum(r.seed_usage is not None for r in rows)
    if actual_ce!=totals['ce_attempts_dispatched'] or actual_queries!=len(rows)+seeds:
        raise ValueError('CUDA_TRACE_ACCOUNTING_MISMATCH')
    seconds=sum(s['elapsed_seconds'] for s in sessions)
    initialization=sum(s['initialization_seconds'] for s in sessions)
    remaining=300-full_queries
    projected=(seconds-initialization)/full_queries*remaining+initialization
    result=dict(status='VERIFIED_CLEAN_CHECKPOINT_NO_QREL_EVALUATION',archive_sha256=sha(archive),
        output_manifest_sha256=side['output_manifest_sha256'],verified_export_members=len(exported['files'])+1,
        completed_trials=len(rows),complete_queries=full_queries,remaining_queries=remaining,
        remaining_measured_trials=9000-len(rows),remaining_warm_seeds=4500-seeds,
        completed_warm_seeds=seeds,trial_statuses=dict(Counter(r.status for r in rows)),
        incomplete_traces=sum(not r.trace_complete for r in rows),
        completed_batch_indices=[int(p.name.split('-')[1]) for p in sorted(checkpoint.glob('batch-*'))
            if sum(1 for r in rows if r.query_id in set(ids[int(p.name.split('-')[1])*10:(int(p.name.split('-')[1])+1)*10]))==300],
        accounting=dict(totals),actual_ce_attempts=actual_ce,actual_query_embeddings=actual_queries,
        runtime_seconds=seconds,initialization_seconds=initialization,
        cuda_cross_encoder_seconds=sum(s['actual_cuda_inference']['cross_encoder']['latency_ms'] for s in sessions)/1000,
        cuda_query_embedding_seconds=sum(s['actual_cuda_inference']['embedding']['latency_ms'] for s in sessions)/1000,
        remaining_runtime_projection_seconds=projected,
        projection_basis='Observed engine throughput, linear extrapolation plus one initialization; not guaranteed or billed GPU allocation time.',
        environment=identity['environment'],session_measurements=sessions,
        actual_gpu_allocated_wall_time_seconds=None,actual_billed_usd=None,qrels_read=False,
        retrieval_quality_metrics_computed=False,unknown_dispatches=0,
        baseline_ledger_sha256={p.relative_to(checkpoint).as_posix():sha(p) for p in sorted(checkpoint.glob('batch-*/trials.jsonl'))})
    write(output,result)
    return {k:result[k] for k in ('status','completed_trials','complete_queries','remaining_queries',
        'remaining_measured_trials','runtime_seconds','remaining_runtime_projection_seconds','actual_ce_attempts')}


def main() -> None:
    """Explicit downloaded-output verification, never evaluation or inference."""
    import json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(verify(a.download,a.output),indent=2))


if __name__=='__main__':main()
