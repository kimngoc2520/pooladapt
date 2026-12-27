"""Merge approved completed batches without rereading queries or qrels."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .final_protocol import CONFIG, FinalTrial, configuration
from .final_analysis import aggregate_final
from .protocol import sha


def merge(receipt_path: Path) -> dict:
    """Require an exact released cohort and immutable output hashes first."""
    r=json.loads(receipt_path.read_text());configuration()
    if (r.get('approved') is not True or not r.get('owner')
        or r.get('protocol_sha256')!=sha(CONFIG)
        or r.get('dataset') not in ('scifact','fiqa')
        or r.get('split') not in ('TEST','development')
        or (r['split']=='TEST' and r.get('frozen_test_release') is not True)
        or not r.get('expected_query_ids') or not r.get('outputs')
        or not r.get('source_sha256') or not r.get('resource_sha256')):
        raise ValueError('EXACT_COHORT_AGGREGATION_APPROVAL_REQUIRED')
    rows={};metrics={}
    for name,expected in r['outputs'].items():
        path=Path(name)
        if sha(path)!=expected:raise ValueError('BATCH_OUTPUT_HASH_CHANGED')
        value=json.loads(path.read_text());manifest=value['execution']['manifest']
        for key in ('protocol_sha256','source_sha256','resource_sha256','dataset','split'):
            if manifest.get(key)!=r[key]:raise ValueError('MIXED_EXECUTION_IDENTITIES')
        for row in value['execution']['trials']:
            trial=FinalTrial.model_validate(row)
            if trial.dataset!=r['dataset'] or trial.split!=r['split'] or trial.query_id not in r['expected_query_ids']:
                raise ValueError('OUT_OF_COHORT_TRIAL')
            key=(trial.query_id,trial.cache,trial.arm)
            if key in rows and rows[key]!=trial:raise ValueError('CONFLICTING_CONTINUATION')
            rows[key]=trial
        for item in value['aggregate']['query_metrics']:
            key=tuple(item[k] for k in ('query_id','cache','arm'))
            if key in metrics and metrics[key]!=item:raise ValueError('CONFLICTING_METRICS')
            metrics[key]=item
    assigned=30*len(set(r['expected_query_ids']))
    result=aggregate_final(list(rows.values()),None,quality_records=list(metrics.values()))
    complete=len(rows)==assigned and all(row.status!='uncertain' for row in rows.values())
    return dict(status='COMPLETE' if complete else 'INCOMPLETE',assigned_trials=assigned,
        completed_trials=len(rows),aggregate=result,actual_billed_usd=None)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=merge(args.receipt)
    with args.output.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False)


if __name__=='__main__':main()
