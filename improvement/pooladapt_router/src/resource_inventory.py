"""Inventory metadata and actual TRAIN schemas without computing new outcomes."""
from __future__ import annotations
import math
from typing import Any
from .cache_adapter import PATHS, LOG, REF, split_ids, load_pools, embeddings
from .io import ROOT, OUT, digest, read_json, require, rows, write_csv, write_json

DEFINITIONS = {
 'query_length':'len(re.findall(r"\\w+", query.lower()))',
 'num_numeric_tokens':'sum(token.isnumeric())',
 'entity_count':'historical placeholder; blank, excluded',
 'avg_idf':'mean rank_bm25 IDF for in-vocabulary query tokens; blank if none',
 'max_idf':'maximum rank_bm25 IDF for in-vocabulary query tokens; blank if none',
 'top1_top2_rrf_margin':'RRF score at rank1 minus rank2',
 'top20_overlap':'intersection of original BM25/Dense top20 divided by20; do not reconstruct from truncated pool',
 'rank_correlation_union':'producer uses full original BM25/Dense common top100 IDs before merged truncation; not guaranteed reconstructible from retained pool; may be missing',
 'score_entropy':'natural-log entropy of pool RRF/sum(RRF)',
 'score_gini':'2*dot(1..N,sort(score))/(N*sum(score))-(N+1)/N',
 'redundancy':'mean token-set Jaccard among RRF top20 pairs; not embedding cosine',
 'concentration':'sum(RRF[:10])/sum(RRF)',
 'sparse_dense_agreement':'1-mean(abs(bm25_rank-dense_rank))/99 on common retained candidates',
 'sparse_dense_disagreement':'mean(abs(bm25_rank-dense_rank))/99 on common retained candidates',
 'bm25_rank':'original sparse top100 rank; blank when absent',
 'dense_rank':'original dense top100 rank; blank when absent',
 'bm25_score':'raw BM25Okapi score; blank when absent',
 'dense_score':'historical normalized query/document cosine; model revision unpinned',
 'rrf_rank':'stable descending RRF then string doc_id position1..100',
 'rrf_score':'sum_present_sources 1/(60+source_rank)',
 'local_rrf_margin':'RRF rank i score minus rank i+1 score; blank at100',
 'rank_displacement':'abs(bm25_rank-dense_rank); blank if either missing',
}


def inventory() -> dict[str,Any]:
    """Check reusable artifacts and emit explicit compatibility/provenance decisions."""
    train,valid=split_ids(); pools=load_pools(train)
    vectors,mapping,embedding_check=embeddings()
    require(all(c.doc_id in mapping for pool in pools.values() for c in pool), 'Missing candidate embedding')
    meta=read_json(PATHS['feature_metadata']); ce=read_json(PATHS['ce_metadata'])
    require(meta['query_count']==809 and meta['candidate_rows']==80900 and meta['rrf_k']==60
            and meta['candidate_pool_size']==100 and meta['qrels_read_by_feature_extractor'] is False,'Feature metadata')
    require(ce['model_id']=='cross-encoder/ms-marco-MiniLM-L-6-v2'
            and ce['model_revision']==ce['tokenizer_revision']=='233902d25c440f23af6f7d6e94d2946bac0bee0a'
            and ce['cache_status']=='PASSED', 'CE metadata')
    require(ce['candidate_features']['sha256'] in {digest(PATHS['candidate_features']),digest(PATHS['candidate_features'],True)},'CE source fingerprint')
    registered=read_json(PATHS['registered_manifest'])['input_artifacts']
    checks=[]
    aliases={'ce_cache':'ce_scores_cache','canonical':'canonical_table','train_ids':'train_query_ids',
             'validation_ids':'validation_query_ids','ce_metadata':'cs1_cross_encoder_cache_metadata'}
    for name,path in PATHS.items():
        require(path.is_file(),'Missing '+name)
        raw=digest(path); lf=digest(path,True) if path.suffix in {'.csv','.tsv','.txt','.json'} else raw
        prior=registered.get(aliases.get(name,name))
        if prior:
            expected={prior[k] for k in ('raw_sha256','lf_normalized_sha256') if k in prior}
            require(bool(expected&{raw,lf}), 'Registered fingerprint mismatch: '+name)
        checks.append(dict(name=name,path=str(path.relative_to(ROOT)),sha256=raw,
                           lf_sha256=lf,historical_fingerprint_match=bool(prior)))
    feature_rows=[]
    for resource in ('query_features','pool_features','candidate_features'):
        data=[r for r in rows(PATHS[resource]) if r['query_id'] in pools]
        require(len(data)==(64700 if resource=='candidate_features' else 647),'Feature row coverage')
        if resource!='candidate_features':
            require(len({r['query_id'] for r in data})==647,'Duplicate query features')
        for field in data[0]:
            if field in {'query_id','doc_id'}:
                continue
            observed=[float(r[field]) for r in data if r[field]!='']
            require(all(math.isfinite(x) for x in observed),'Nonfinite saved features')
            feature_rows.append(dict(resource=resource,source_path=str(PATHS[resource].relative_to(ROOT)),
                field=field,definition=DEFINITIONS.get(field,'inspect historical producer'),
                train_rows=len(data),missing=len(data)-len(observed),pre_ce=True,
                r1_role='policy input' if field in {'rrf_rank','rrf_score','bm25_rank','dense_rank'} else 'future feature only; no fitting',
                preprocessing='raw; preserve missing; no TRAIN/VALIDATION fitting',
                provenance_status='OBSERVED_ONLY; generator commit unavailable'))
    historical_config=read_json(ROOT/'improvement/improvement_2C/configs/2c_pilot_config.yaml')
    for group in ('candidate_features','pool_features','relative_features'):
        for field in historical_config[group]:
            definition=DEFINITIONS.get(field,'br-dr if both finite' if field=='signed_rank_displacement' else
                '(score-available_mean)/population_std; constant finite ->0; missing remains NaN' if field.endswith('_z') else
                '(count(available<score)+0.5*count(available==score))/available_count; missing remains NaN')
            feature_rows.append(dict(resource='2C '+group,source_path='improvement/improvement_2C/scripts/pilot_core.py::query_features',
                field=field,definition=definition,train_rows='',missing='not materialized in this checkout',pre_ce=True,
                r1_role='historical schema only; not constructed for R1',preprocessing=historical_config['preprocessing'],
                provenance_status='source inspected; raw 2C feature outputs absent'))
    feature_rows.extend([
        dict(resource='AG5.4B AUTO',source_path='improvement/improvement_3/agent/auto.py::jaccard_from_overlap',
             field='source_top20_jaccard',definition='r/(2-r), r=top20_overlap; distinct from overlap/20',
             train_rows=647,missing='not recomputed',pre_ce=True,r1_role='historical definition only; no AUTO reuse/tuning',
             preprocessing='fixed transform, no fit',provenance_status='existing policy/config inspected'),
        dict(resource='R1 embedding similarity',source_path='AG5.3B embeddings + run_r1.py',
             field='pool_document_cosine',definition='max(0,cosine(cached document_i,document_j)); clipped to[0,1]',
             train_rows=647,missing=0,pre_ce=True,r1_role='Anchor/Coverage input; derived before CE',
             preprocessing='float64 re-normalization',provenance_status='verified imported contract; no historical CPU/GPU equivalence claim')])
    write_csv(OUT/'feature_inventory.csv',feature_rows)
    source_paths=['experiments/run_candidate_logging.py','src/evaluation/phase2_inputs.py','src/pooladapt/features.py',
      'src/pooladapt/selector.py','src/baselines/fixed_prefix.py','src/baselines/full_rerank.py',
      'src/baselines/random_selection.py','src/baselines/pace_ef.py','src/baselines/sage_slo.py',
      'src/evaluation/retrieval_metrics.py','src/retrieval/rrf.py',
      'improvement/improvement_1/query_group_analysis/scripts/audit_feature_consistency.py',
      'improvement/improvement_2/configs/query_level_schema.yaml','improvement/improvement_2/scripts/shared_helpers.py',
      'improvement/improvement_2/scripts/analyze_feature_error.py','improvement/improvement_2b/cs1_analysis.py',
      'improvement/improvement_2b/cs1_build_cross_encoder_cache.py','improvement/improvement_2C/configs/2c_pilot_config.yaml',
      'improvement/improvement_2C/scripts/pilot_core.py','improvement/improvement_2C/scripts/verify_artifacts.py',
      'improvement/improvement_2C/scripts/build_utility_labels.py','improvement/improvement_3/agent/auto.py',
      'improvement/improvement_3/configs/ag5_4b_auto_policy.json','improvement/improvement_3/resources/scifact_portable.py',
      'improvement/improvement_3/evaluation/final_protocol.py']
    write_csv(OUT/'historical_source_inventory.csv',[dict(source_path=p,available=(ROOT/p).is_file(),
        sha256=digest(ROOT/p) if (ROOT/p).is_file() else '',decision='inspect source only; no historical execution',
        notes='2C merged at HEAD; Git object access confirmed source/config; no branch switch or old outcome calculation') for p in source_paths])
    resources=[]
    descriptions={
        'candidate_features':('Phase2','REUSE_WITH_ADAPTER',64700,'immutable Candidate projection; missing source ranks retained'),
        'query_features':('Phase2 / Improvement1','DIRECT_REUSE',647,'4 usable query features; entity_count unavailable'),
        'pool_features':('Phase2 / Improvement1 / 2A','DIRECT_REUSE',647,'9 saved aggregate features; not similarly named embedding quantities'),
        'ce_cache':('2B / 2C','REUSE_WITH_ADAPTER',64700,'filter TRAIN; finite score/rank/pair checks occur after selection'),
        'embeddings':('AG5.3B','REUSE_WITH_ADAPTER',5183,'mmap; 384 dimensions; no regeneration; not evidence of historical dense bitwise parity'),
        'train_ids':('Phase1 / Phase2','DIRECT_REUSE',647,'frozen seed42 IDs'),
        'validation_ids':('Phase1 / Phase2','DIRECT_REUSE',162,'membership only; outcomes and texts reserved'),
        'train_qrels':('Phase1 / Phase2','DIRECT_REUSE',647,'evaluation only, physically separate TRAIN file'),
        'train_predictions':('Phase2','DIRECT_REUSE',647,'TRAIN prefix10/20/50/full exact top10 parity'),
        'canonical':('2A baseline verification','REUSE_WITH_ADAPTER',647,'TRAIN-only filter for per-query nDCG parity'),
        'corpus':('SciFact BEIR','DIRECT_REUSE',5183,'identity and doc ordering only; no query text file opened'),
    }
    for name,(phase,decision,count,note) in descriptions.items():
        resources.append(dict(resource_name=name,source_phase=phase,source_path=str(PATHS[name].relative_to(ROOT)),
            resource_type=PATHS[name].suffix,available=True,compatible=True,row_count=count,
            relevant_schema=';'.join(next(rows(PATHS[name])).keys()) if PATHS[name].suffix=='.csv' else 'see manifest / feature_inventory',
            provenance_status='OBSERVED_ONLY' if name in {'candidate_features','query_features','pool_features','ce_cache','canonical','train_predictions'} else 'checked identity; original limitations retained',
            integrity_status='PASS metadata/hash/mapping; replay parity pending' if name=='ce_cache' else 'PASS',
            reuse_decision=decision,additional_work=note,estimated_compute_requirement='CPU I/O only; no inference',notes=note))
    extra=[
      ('semantic_similarity','AG5.3B embeddings','DERIVE_FROM_EXISTING_CACHE','100x100 clipped cosine per TRAIN pool; distinct from lexical redundancy',True),
      ('full_original_retriever_lists','Phase2','MISSING','retained top100 merged candidates available; union-excluded source documents absent; not needed',False),
      ('fully_verified_ce_lineage','2B / 2C','UNVERIFIED','activation unavailable; defaults max_length/truncation; historical baseline revision unpinned',False),
      ('lexical_query_term_vectors','PACE-EF','MISSING','not needed: semantic facility coverage avoids mixed TRAIN/TEST queries.jsonl',False),
      ('2C_raw_labels_and_models','2C Git source merged at HEAD','MISSING','results/improvement_2C absent in this checkout; retained source/config/docs suffice; do not regenerate labels',False),
      ('PACE_EF','Original baselines','REUSE_WITH_ADAPTER','src/baselines/pace_ef.py; reuse normalization and marginal-coverage objective; semantic adaptation differs',True),
      ('SAGE_random_fixed_full','Original baselines','DIRECT_REUSE','src/baselines; inspect only; R1 uses fixed/full and different action space; no training',True),
      ('2A_statistics','Improvement2A','REUSE_WITH_ADAPTER','existing helpers assume full809; R1 uses paired647 and refits static choice in each resample',True),
      ('AG5_AUTO_and_infrastructure','AG5.1-5.5','DIRECT_REUSE','source/protocol inspection only; no imports from API/cloud or TEST performance artifacts',True),
    ]
    for name,phase,decision,note,available in extra:
        resources.append(dict(resource_name=name,source_phase=phase,source_path=note.split(';')[0],
          resource_type='code/derived/absence',available=available,compatible=available,row_count='',relevant_schema=note,
          provenance_status='original limits retained',integrity_status='inspected; not an outcome claim',reuse_decision=decision,
          additional_work=note,estimated_compute_requirement='small CPU derivation' if decision.startswith('DERIVE') else 'none',notes=note))
    write_csv(OUT/'resource_reuse_matrix.csv',resources)
    write_json(OUT/'resource_integrity.json',dict(status='PASSED_PRE_OUTCOME',train_queries=647,
        train_candidate_pairs=64700,validation_membership_count=len(valid),embeddings=embedding_check,
        inputs=checks,ce_provenance='OBSERVED_ONLY',ce_cache_pair_verification='pending replay; fail closed',
        forbidden_data_access=False,queries_jsonl_opened=False))
    return dict(train=train,pools=pools,vectors=vectors,mapping=mapping)
