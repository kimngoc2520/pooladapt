"""Derive exactly one median from the locked SciFact TRAIN feature subset."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import statistics
from ..agent.auto import VERSION,jaccard_from_overlap

ROOT=Path(__file__).resolve().parents[3]


def sha(path: Path) -> str:
    with path.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def derive() -> dict:
    """Read development IDs/features only; no qrels, scores, queries or TEST."""
    split=ROOT/'data/scifact/splits'
    train=(split/'train_query_ids.txt').read_text().splitlines()
    validation=(split/'validation_query_ids.txt').read_text().splitlines()
    meta=json.loads((split/'split_metadata.json').read_text())
    if (len(set(train))!=len(train) or len(set(validation))!=len(validation)
        or set(train)&set(validation) or meta['train_query_count']!=len(train)
        or meta['validation_query_count']!=len(validation) or meta['source_split']!='original_train'
        or meta['test_overlap_count']!=0):raise ValueError('DEVELOPMENT_SPLIT_IDENTITY_FAILED')
    path=ROOT/'results/phase2/01_candidate_logging/pool_features.csv'
    expected=json.loads((ROOT/'results/phase2/evaluation/inspection_manifest.json').read_text())
    key=str(path.relative_to(ROOT)).replace('/','\\')
    if sha(path)!=expected[key]:raise ValueError('FEATURE_HASH_MISMATCH')
    values={};all_ids=set()
    with path.open(newline='') as handle:
        for row in csv.DictReader(handle):
            qid=row['query_id']
            if qid in all_ids or qid not in set(train)|set(validation):raise ValueError('FEATURE_SPLIT_MISMATCH')
            all_ids.add(qid)
            if qid in set(train):
                value=jaccard_from_overlap(float(row['top20_overlap']))
                if value is None:raise ValueError('TRAIN_FEATURE_INVALID')
                values[qid]=value
    if all_ids!=set(train)|set(validation) or set(values)!=set(train):raise ValueError('TRAIN_FEATURE_COVERAGE')
    files=[path,split/'train_query_ids.txt',split/'validation_query_ids.txt',split/'split_metadata.json',
           ROOT/'src/evaluation/phase2_inputs.py',ROOT/'improvement/improvement_2/configs/query_level_schema.yaml']
    return {'version':VERSION,'dataset':'scifact','source_split':'TRAIN','train_count':len(train),
        'feature_schema':'ct2.4-p2-a1-v1','source_feature':'top20_overlap',
        'source_definition':'intersection_of_source_top20_sets / 20',
        'transform':'r / (2-r) = intersection / union for two unique sets of size 20',
        'method':'median_of_train_jaccard','threshold':statistics.median(values.values()),
        'high_rule':'>= threshold','high_stable_transitions':1,'low_stable_transitions':2,
        'stability_only_transitions':1,'initial_k':10,'expansion_k':10,
        'scientific_status':'EXPERIMENTAL_NOT_CALIBRATED',
        'provenance':{p.relative_to(ROOT).as_posix():sha(p) for p in files},
        'validation_outcomes_used':False,'test_accessed':False}


if __name__=='__main__':
    target=ROOT/'improvement/improvement_3/configs/ag5_4b_auto_policy.json'
    value=derive()
    with target.open('x') as handle:json.dump(value,handle,indent=2,allow_nan=False);handle.write('\n')
    print(json.dumps({'threshold':value['threshold'],'TRAIN_n':value['train_count'],'output':str(target)}))
