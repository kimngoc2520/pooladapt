"""Bridge an already authorized, COMPLETE SciFact local evaluation for joint stats."""
from __future__ import annotations
import argparse
from pathlib import Path
from ..kaggle.portable import read,write,sha


def bridge(evaluation: Path,manifest_path: Path,output: Path) -> dict:
    """No qrel reads or inference; require the existing completed evaluation first."""
    from ..kaggle.results import records
    root=Path(__file__).resolve().parents[3]
    result=read(evaluation/'local_evaluation.private.json');manifest=read(manifest_path)
    if result['status']!='COMPLETE' or result['completed_trials']!=9000 or result['input_manifest_sha256']!=sha(manifest_path):
        raise ValueError('ALREADY_AUTHORIZED_COMPLETE_SCIFACT_EVALUATION_REQUIRED')
    if output.exists():raise ValueError('CROSS_DOMAIN_BRIDGE_OUTPUT_EXISTS')
    ids=read(root/'results/improvement_3/ag5/ag5_5_final/custodian_metadata_v1/eligible_query_ids.json')
    docs=read(root/'results/improvement_3/ag5/resources/scifact_dense_gpu_v1/document_ids.json')
    compact,_,matched=records(evaluation,manifest,ids,set(docs),None)
    if len(compact)!=9000:raise ValueError('SCIFACT_COVERAGE_CHANGED')
    output.mkdir(parents=True)
    with (output/'compact_rows.private.jsonl').open('x',encoding='utf-8') as f:
        for row in compact:f.write(row.model_dump_json()+'\n')
    write(output/'quality_records.private.json',result['aggregate']['query_metrics'])
    write(output/'matched_records.private.json',matched)
    write(output/'local_evaluation.private.json',dict(status='COMPLETE',protocol_sha256=manifest['protocol_sha256'],models=manifest['models'],
        verified_original_evaluation_sha256=sha(evaluation/'local_evaluation.private.json'),qrels_read_by_bridge=False))
    return dict(status='COMPLETE_SCIFACT_ANALYSIS_BRIDGED',trials=9000,qrels_read=False)


def main() -> None:
    import json
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('evaluation','manifest','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(bridge(a.evaluation,a.manifest,a.output),indent=2))


if __name__=='__main__':main()
