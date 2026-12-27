"""Aggregate approved batch outputs without reopening queries or qrels."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .aggregate import aggregate
from .protocol import CONFIG,sha
from .schema import Trial


def combine(approval: dict) -> dict:
    """Require exact output hashes and full cohort IDs; do not pool incompatible runs."""
    if (approval.get('approved') is not True or not approval.get('owner')
        or approval.get('protocol_sha256')!=sha(CONFIG) or not approval.get('files')
        or not approval.get('expected_query_ids') or approval.get('dataset') not in ('scifact','fiqa')
        or approval.get('split') not in ('development','TEST')):
        raise ValueError('AGGREGATION_APPROVAL_REQUIRED')
    rows=[];metrics=[];identities=set();seen={}
    for member in approval['files']:
        path=Path(member['path'])
        if sha(path)!=member['sha256']:raise ValueError('APPROVED_RESULT_HASH_MISMATCH')
        result=json.loads(path.read_text())
        manifest=result['execution']['manifest']
        identities.add((manifest['protocol_sha256'],manifest['source_sha256'],manifest['resource_sha256'],manifest['dataset'],manifest['split']))
        for raw in result['execution']['trials']:
            row=Trial.model_validate(raw);key=(row.query_id,row.cache,row.arm)
            if key in seen and seen[key]!=row.model_dump():raise ValueError('CONFLICTING_RESUME_OUTPUT')
            seen[key]=row.model_dump()
        metrics.extend(result['aggregate']['query_metrics'])
    expected_identity=(sha(CONFIG),approval['source_sha256'],approval['resource_sha256'],approval['dataset'],approval['split'])
    if identities!={expected_identity}:raise ValueError('INCOMPATIBLE_BATCH_IDENTITIES')
    rows=[Trial.model_validate(row) for row in seen.values()]
    if any((r.dataset,r.split)!=(approval['dataset'],approval['split']) for r in rows):raise ValueError('ROW_IDENTITY_MISMATCH')
    allowed=set(approval['expected_query_ids'])
    if len(allowed)!=len(approval['expected_query_ids']) or not {r.query_id for r in rows}<=allowed:raise ValueError('COHORT_ID_MISMATCH')
    # Continuation outputs may repeat exact previously completed metric rows.
    saved={}
    for record in metrics:
        key=tuple(record[k] for k in ('dataset','split','cache','arm','query_id'))
        if key in saved and saved[key]!=record:raise ValueError('CONFLICTING_QUERY_METRICS')
        saved[key]=record
    expected=len(allowed)*20
    complete=len(rows)==expected and not any(r.status=='uncertain' for r in rows)
    return {'status':'COMPLETE' if complete else 'INCOMPLETE','assigned_trials':expected,'completed_trials':len(rows),
            'aggregate':aggregate(rows,None,quality_records=list(saved.values())),
            'source_files':approval['files'],'actual_billed_usd':None}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approval',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=combine(json.loads(args.approval.read_text()))
    with args.output.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False)


if __name__=='__main__':main()
