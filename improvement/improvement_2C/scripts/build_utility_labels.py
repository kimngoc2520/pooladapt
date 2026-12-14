"""Build independent signed single-swap labels from the existing CE cache only."""
from __future__ import annotations
import json
from common import *
from verify_artifacts import PATHS, load_inputs


def check_prerequisites() -> dict[str, Any]:
    """Reject stale inputs/config rather than use an earlier integrity pass."""
    verification=json.loads((OUT/'2c_0/artifact_verification.json').read_text(encoding='utf-8'))
    require(verification['status']=='PASSED','2C.0 must pass first')
    freeze=json.loads((OUT/'2c_0/protocol_freeze.json').read_text(encoding='utf-8'))
    require(freeze['config']==fingerprint(CONFIG_PATH) and freeze['protocol']==fingerprint(BASE/'docs/2c_research_protocol.md'),'Protocol/config changed since freeze')
    for name,path in PATHS.items():
        require(fingerprint(path)['raw_sha256']==verification['hashes'][name]['raw_sha256'],'Input changed after verification: '+name)
    return verification


def validate_labels(labels: list[dict[str, Any]], pools: dict[str, list[dict[str, Any]]], expected_queries: set[str]) -> dict[str, Any]:
    """Independently verify full query-candidate coverage, mappings and arithmetic."""
    expected={(q,p['doc_id']) for q in expected_queries for p in pools[q][20:]}
    observed=set()
    for r in labels:
        key=(r['query_id'],r['candidate_id'])
        require(key in expected and key not in observed,'Duplicate/unexpected label mapping')
        observed.add(key)
        pool=pools[r['query_id']]
        rank=int(r['original_rrf_rank'])
        require(21<=rank<=100 and pool[rank-1]['doc_id']==r['candidate_id'],'Label rank mapping mismatch')
        require(r['removed_candidate_id']==pool[19]['doc_id'] and r['budget_k']==20,'Removed candidate/budget mismatch')
        require(abs(r['utility']-(r['swapped_ndcg_at_10']-r['baseline_ndcg_at_10']))<=TOL,'Utility arithmetic mismatch')
        require(r['utility_sign']==signed(r['utility']),'Utility sign mismatch')
        require(all(math.isfinite(r[f]) for f in ('utility','baseline_ndcg_at_10','swapped_ndcg_at_10')),'Nonfinite output')
    require(observed==expected,'Missing query/candidate combinations')
    return {'status':'PASSED','queries':len(expected_queries),'labels':len(labels),
        'labels_per_query':80,'exact_logical_ce_pairs_per_subset':20,'duplicate_pairs':0,
        'independent_original_prefix_swaps':True,'coverage_and_arithmetic':'PASSED'}


def main() -> int:
    """Write physically isolated split outputs after baseline reproduction."""
    telemetry=Telemetry()
    verification=check_prerequisites()
    data=load_inputs()
    # Baseline parity for every query is completed in 2C.0 before any label is made.
    summaries={}
    for split,expected_count in [('TRAIN',647),('VALIDATION',162)]:
        labels,audits=[],[]
        queries={q for q,s in data['splits'].items() if s==split}
        require(len(queries)==expected_count,'Split count changed')
        for q in sorted(queries,key=int):
            query_labels,query_audit=utility_rows(q,split,data['pools'][q],data['qrels'][q])
            labels.extend(query_labels)
            audits.extend(query_audit)
        check=validate_labels(labels,data['pools'],queries)
        # Read-back roundtrip checks prove the serialized CSV, not only in-memory data.
        directory=OUT/'2c_1'/split.lower()
        write_csv(directory/'utility_labels.csv',labels)
        write_csv(directory/'top10_supervision_audit.csv',audits)
        serialized=read_csv(directory/'utility_labels.csv')
        require(len(serialized)==len(labels),'CSV roundtrip count mismatch')
        for row,original in zip(serialized,labels):
            for field in ('baseline_ndcg_at_10','swapped_ndcg_at_10','utility'):
                require(float(row[field])==original[field],'CSV roundtrip numerical mismatch')
        write_json(directory/'utility_label_validation.json',check)
        write_json(directory/'utility_label_manifest.json',{
            'split':split,'config':fingerprint(CONFIG_PATH),
            'labels':fingerprint(directory/'utility_labels.csv'),
            'audit':fingerprint(directory/'top10_supervision_audit.csv'),
            'inputs':verification['hashes'],
            'supervision_only_fields':list(labels[0]),
            'inference_feature_schema':{'candidate':CONFIG['candidate_features'],'pool':CONFIG['pool_features'],
                                        'budget_context':'constant 20; future work only'},
            'ce_cache_provenance':'OBSERVED_ONLY; no upgrade to verified training supervision',
            'validation_outcomes_for_decisions':False})
        summaries[split]=check
    require(sum(s['labels'] for s in summaries.values())==64720,'Total label count mismatch')
    write_json(OUT/'2c_1/utility_label_validation.json',{'status':'PASSED','total_labels':64720,
        'splits':summaries,'baseline_verification':fingerprint(OUT/'2c_0/artifact_verification.json'),
        'baseline_mean_ndcg_at_10':verification['baseline_mean_ndcg_at_10'],
        'new_ce_inference_pairs':0,'validation_utility_statistics_exposed':False})
    write_json(OUT/'2c_1/utility_label_manifest.json',{
        'total_labels':64720,'split_counts':{'TRAIN':51760,'VALIDATION':12960},
        'split_manifests':{split:fingerprint(OUT/'2c_1'/split.lower()/'utility_label_manifest.json') for split in summaries},
        'config':fingerprint(CONFIG_PATH),'validation_outcomes_for_decisions':False,
        'format':'CSV, isolated by split','ce_cache_status':'OBSERVED_ONLY'})
    stage_manifest('2c_1',telemetry,list(PATHS.values())+[OUT/'2c_0/protocol_freeze.json',OUT/'2c_0/artifact_verification.json'])
    print(json.dumps({'status':'PASSED','total_labels':64720,'TRAIN':51760,'VALIDATION':12960}))
    return 0

if __name__=='__main__':
    raise SystemExit(main())
