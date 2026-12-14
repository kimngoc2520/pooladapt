"""Verify only explicitly named Development artifacts; fail closed without inference."""
from __future__ import annotations
from collections import Counter, defaultdict
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from common import *

REF=SHARED/'improvement/improvement_2b'
PATHS={
 'candidate_features':SHARED/'results/phase2/01_candidate_logging/candidate_features.csv',
 'pool_features':SHARED/'results/phase2/01_candidate_logging/pool_features.csv',
 'feature_metadata':SHARED/'results/phase2/01_candidate_logging/metadata.json',
 'ce_scores_cache':REF/'cs1_cross_encoder_cache_scores.csv',
 'canonical_table':SHARED/'results/baseline_verification/query_level_table.csv',
 'train_query_ids':SHARED/'data/scifact/splits/train_query_ids.txt',
 'validation_query_ids':SHARED/'data/scifact/splits/validation_query_ids.txt',
 'train_qrels':SHARED/'data/scifact/qrels/train_split.tsv',
 'validation_qrels':SHARED/'data/scifact/qrels/validation.tsv',
 'split_metadata':SHARED/'data/scifact/splits/split_metadata.json',
 'train_reranking_results':SHARED/'results/phase2/development_reranking/train/reranking_results.json',
 'validation_reranking_results':SHARED/'results/phase2/development_reranking/validation/reranking_results.json',
 'cs1_cross_encoder_cache_metadata':REF/'cs1_cross_encoder_cache_metadata.json',
 'cache_validation':REF/'cs1_cross_encoder_cache_validation.json',
 'prior_manifest':REF/'cs1_analysis_manifest.json',
 'registered_manifest':REF/'cs_d_protocol_manifest.json',
 'checkpoint_manifest':REF/'cs1_cross_encoder_cache_checkpoints/manifest.json'}


def load_inputs() -> dict[str, Any]:
    """Load strict Development inputs and validate pair alignment before use."""
    for name,path in PATHS.items():
        require(path.is_file(), f'Missing required artifact {name}: {path}')
    splits={}
    for name,label,n in [('train_query_ids','TRAIN',647),('validation_query_ids','VALIDATION',162)]:
        ids=[x.strip() for x in PATHS[name].read_text(encoding='utf-8-sig').splitlines() if x.strip()]
        require(len(ids)==n and len(set(ids))==n, f'Invalid {label} split IDs')
        require(not(set(ids)&set(splits)), 'TRAIN/VALIDATION overlap')
        splits.update({q:label for q in ids})
    qrels={q:{} for q in splits}
    for name,label in [('train_qrels','TRAIN'),('validation_qrels','VALIDATION')]:
        for r in read_csv(PATHS[name],'\t'):
            q,d,v=r['query-id'],r['corpus-id'],float(r['score'])
            require(q in splits and splits[q]==label, f'Qrel split mismatch: {q}')
            require(d not in qrels[q] and math.isfinite(v),'Duplicate or nonfinite qrel')
            qrels[q][d]=v
    features={}
    pools=defaultdict(list)
    for r in read_csv(PATHS['candidate_features']):
        key=(r['query_id'],r['doc_id'])
        require(key not in features and key[0] in splits,'Duplicate or outside-Development candidate')
        for field in CONFIG['candidate_features']+['bm25_score','dense_score']:
            if r[field]!='':
                require(math.isfinite(float(r[field])),f'Nonfinite candidate feature {key} {field}')
        for field in ('bm25_rank','dense_rank'):
            if r[field]: require(1<=int(r[field])<=100,'Source rank out of range')
        features[key]=r
    seen=set()
    for r in read_csv(PATHS['ce_scores_cache']):
        key=(r['query_id'],r['doc_id'])
        require(key in features and key not in seen, 'Duplicate or unmapped CE cache pair')
        require(r['split']==splits[key[0]], 'CE split mismatch')
        require(int(r['rrf_rank'])==int(features[key]['rrf_rank']),'CE-feature RRF mapping mismatch')
        seen.add(key)
        pools[key[0]].append({**features[key],**r})
    require(len(features)==80900 and seen==set(features),'CE/features pair coverage failure')
    require(set(pools)==set(splits),'Missing Development pools')
    for q,pool in pools.items():
        pool.sort(key=lambda r:int(r['rrf_rank']))
        validate_pool(pool)
        for field in ('bm25_rank','dense_rank'):
            ranks=[int(r[field]) for r in pool if r[field]]
            require(len(ranks)==len(set(ranks)),f'Duplicate source ranks: {q} {field}')
        require([r['doc_id'] for r in pool]==[r['doc_id'] for r in sorted(pool,key=lambda r:(-float(r['rrf_score']),r['doc_id']))], 'RRF order mismatch')
        for i,r in enumerate(pool):
            expected=sum(1/(60+int(r[f])) for f in ('bm25_rank','dense_rank') if r[f])
            require(abs(float(r['rrf_score'])-expected)<=TOL,'RRF score reconstruction mismatch')
            if i<99:
                require(r['local_rrf_margin']!='' and abs(float(r['local_rrf_margin'])-(float(r['rrf_score'])-float(pool[i+1]['rrf_score'])))<=TOL,'Local margin mismatch')
            else: require(r['local_rrf_margin']=='','Terminal margin must be missing')
            br,dr=r['bm25_rank'],r['dense_rank']
            require((r['rank_displacement']=='' if not(br and dr) else abs(float(r['rank_displacement'])-abs(int(br)-int(dr)))<=TOL),'Rank displacement mismatch')
    return dict(splits=splits,qrels=qrels,pools=dict(pools),features=features)


def verify() -> dict[str, Any]:
    """Verify hashes/provenance and prefix-20 parity without constructing utilities."""
    data=load_inputs()
    registered=json.loads(PATHS['registered_manifest'].read_text(encoding='utf-8'))['input_artifacts']
    prior=json.loads(PATHS['prior_manifest'].read_text(encoding='utf-8'))
    hashes={name:fingerprint(path) for name,path in PATHS.items()}
    for name,reference in registered.items():
        if name not in hashes: continue
        expected={reference[k] for k in ('raw_sha256','lf_normalized_sha256') if k in reference}
        require(bool(expected & {hashes[name]['raw_sha256'],hashes[name]['lf_normalized_sha256']}),f'Registered fingerprint mismatch: {name}')
        hashes[name]['historical_fingerprint_match']=True
        hashes[name]['reference_status']=reference.get('reference_status','Historical registered fingerprint')
    split_metadata=json.loads(PATHS['split_metadata'].read_text(encoding='utf-8'))
    require(split_metadata['dataset']=='scifact' and split_metadata['source_split']=='original_train' and split_metadata['split_level']=='query', 'Incompatible split metadata')
    require(split_metadata['train_query_count']==647 and split_metadata['validation_query_count']==162 and split_metadata['overlap_count']==0 and split_metadata['test_overlap_count']==0, 'Split metadata count/overlap failure')
    feature_metadata=json.loads(PATHS['feature_metadata'].read_text(encoding='utf-8'))
    require(feature_metadata['query_count']==809 and feature_metadata['candidate_rows']==80900 and feature_metadata['candidate_pool_size']==100 and feature_metadata['rrf_k']==60 and feature_metadata['qrels_read_by_feature_extractor'] is False, 'Feature metadata mismatch')
    metadata=json.loads(PATHS['cs1_cross_encoder_cache_metadata'].read_text(encoding='utf-8'))
    require(metadata['model_id']=='cross-encoder/ms-marco-MiniLM-L-6-v2','Incompatible CE model')
    require(metadata['model_revision']==metadata['tokenizer_revision']=='233902d25c440f23af6f7d6e94d2946bac0bee0a','Incompatible recorded revision')
    require(metadata['cache_status']=='PASSED','Cache metadata failed')
    cache_check=json.loads(PATHS['cache_validation'].read_text(encoding='utf-8'))
    require(cache_check['baseline_parity']['status']=='PASSED' and cache_check['data_integrity']['finite_scores'],'Historical cache validation failed')
    expected=metadata['candidate_features']['sha256']
    require(expected in (hashes['candidate_features']['raw_sha256'],hashes['candidate_features']['lf_normalized_sha256']),'Metadata candidate hash mismatch')
    for name,key in [('cache_validation','cs1_stage1_validation'),('checkpoint_manifest','cs1_stage1_checkpoint_manifest')]:
        reference=prior['hashes'][key]
        require(any(hashes[name][k]==reference.get(k) for k in ('raw_sha256','lf_normalized_sha256')),f'Prior fingerprint mismatch: {name}')
    canon=read_csv(PATHS['canonical_table'])
    canonical={r['query_id']:r for r in canon}
    require(len(canon)==809 and set(canonical)==set(data['splits']),'Canonical query mapping failure')
    baselines=[]
    for name,label in [('train_reranking_results','TRAIN'),('validation_reranking_results','VALIDATION')]:
        blob=json.loads(PATHS[name].read_text(encoding='utf-8'))
        predictions=blob['methods']['fixed_prefix_20']['predictions']
        saved={r['query_id']:r['document_ids'] for r in predictions}
        require(len(predictions)==len(saved) and set(saved)=={q for q,s in data['splits'].items() if s==label},'Saved prefix split/query mismatch')
        for q in sorted(saved,key=int):
            ids=[r['doc_id'] for r in historical.ce_top10(data['pools'][q],20)]
            value=metrics.ndcg_at_k(ids,data['qrels'][q],k=10)
            require(ids==saved[q],'Saved prefix-20 top-10 order mismatch: '+q)
            require(canonical[q]['split']==label and abs(value-float(canonical[q]['ndcg10_K20']))<=1e-9,'Canonical prefix-20 metric mismatch: '+q)
            baselines.append(dict(query_id=q,split=label,baseline_ndcg_at_10=value))
    relevant=sum(v>0 for q,pool in data['pools'].items() for r in pool if (v:=data['qrels'][q].get(r['doc_id'],0)))
    explicit=sum(r['doc_id'] in data['qrels'][q] and data['qrels'][q][r['doc_id']]<=0 for q,pool in data['pools'].items() for r in pool)
    require((relevant,explicit,80900-relevant-explicit)==(875,0,80025),'Judgment scope mismatch')
    mean=statistics.mean(r['baseline_ndcg_at_10'] for r in baselines)
    require(abs(mean-.712397)<=1e-6,'Baseline aggregate parity failure')
    pool_rows=read_csv(PATHS['pool_features'])
    require(len(pool_rows)==809 and {r['query_id'] for r in pool_rows}==set(data['splits']),'Pool feature coverage failure')
    for r in pool_rows:
        for field in CONFIG['pool_features']:
            require(r[field]!='' and math.isfinite(float(r[field])),'Missing/nonfinite pool diagnostic')
    return {'status':'PASSED','queries':809,'split_queries':dict(Counter(data['splits'].values())),
        'pairs':80900,'relevant_pairs':relevant,'unjudged_pairs':80025,'explicit_non_relevant_pairs':explicit,
        'positive_qrels_total':sum(v>0 for qs in data['qrels'].values() for v in qs.values()),
        'baseline_exact_top10_queries':809,'baseline_mean_ndcg_at_10':mean,
        'hashes':hashes,'model_provenance':metadata,
        'cache_provenance_status':'OBSERVED_ONLY; historical fingerprint consistency, not independently verified supervision',
        'limitations':['Saved baseline model revision unpinned; cache activation unavailable and default truncation/max length not fully recorded.',
                      'Original full BM25/Dense lists beyond retained pool not reconstructed; retained source ranks/scores verified.',
                      'Feature generator commit hash unavailable in historical metadata.',
                      'No frozen TEST access; Development isolation checked without opening TEST membership.'],
        'renamed_cache':'cs1_stage1_ce_scores.csv -> cs1_cross_encoder_cache_scores.csv',
        'project_imports':{'ranking':historical.__file__,'metric':metrics.__file__}}


def main() -> int:
    """Persist the protocol freeze before outcomes; emit a precise blocker on failure."""
    telemetry=Telemetry()
    freeze=OUT/'2c_0/protocol_freeze.json'
    if freeze.exists():
        old=json.loads(freeze.read_text(encoding='utf-8'))
        require(old['config']==fingerprint(CONFIG_PATH) and old['protocol']==fingerprint(BASE/'docs/2c_research_protocol.md'),'Frozen protocol/config changed')
    else:
        write_json(freeze,{'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
            'config':fingerprint(CONFIG_PATH),'protocol':fingerprint(BASE/'docs/2c_research_protocol.md'),
            'utility_outcomes_observed':False})
    try:
        report=verify()
        write_json(OUT/'2c_0/artifact_verification.json',report)
        stage_manifest('2c_0',telemetry,list(PATHS.values()))
        print(json.dumps({k:report[k] for k in ['status','queries','pairs','relevant_pairs','baseline_mean_ndcg_at_10']}))
        return 0
    except (OSError,ValueError,KeyError,TypeError) as exc:
        blocker={'status':'BLOCKED_ARTIFACT_INTEGRITY','blocker':str(exc)}
        write_json(OUT/'2c_0/artifact_verification.json',blocker)
        write_json(OUT/'2c_2/feasibility_decision.json',blocker)
        print(json.dumps(blocker))
        return 1

if __name__=='__main__':
    raise SystemExit(main())
