"""Authorized metadata-only SciFact custodian procedure, using the frozen lock.

Standard library only. No metrics, retrieval, models, historical predictions,
historical performance files, network access or approval grants. Query text and
individual judgments are never persisted or printed. Existing sources are read-only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT=Path(__file__).resolve().parents[3]
BASE=Path('results/improvement_3/ag5/ag5_5_final')
SOURCES=('data/scifact/corpus.jsonl','data/scifact/queries.jsonl','data/scifact/qrels/test.tsv')
LOCK='results/phase2/evaluation/locked_configurations.json'
EXECUTION='results/phase2/evaluation/final_gpu/execution_manifest.json'
RECON='improvement/improvement_1/query_group_analysis/reconstruction/reconstruction_manifest.json'
DOWNSTREAM='improvement/improvement_1/audit/downstream_input_manifest.json'


class MetadataError(ValueError):
    """Safe error code only; never include raw input rows or query text."""


def sha(path: Path) -> str:
    """Hash bytes in bounded chunks without modifying the source."""
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def canonical(value: Any) -> bytes:
    """Historical ordered-ID hash contract: compact UTF-8 JSON, no newline."""
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def document(value: Any) -> bytes:
    """Stable human-readable metadata bytes, without execution timestamps."""
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def reference_hash(reference: dict[str,str], name: str, root: Path) -> str | None:
    """Match exact relative/absolute Windows path representations, not suffixes."""
    candidates={name.casefold(),((root/name).as_posix()).casefold()}
    values={value for key,value in reference.items() if key.replace('\\','/').casefold() in candidates}
    if len(values)>1:raise MetadataError('CONFLICTING_HISTORICAL_PATH_REFERENCES')
    return next(iter(values)) if values else None


def immutable(path: Path, data: bytes) -> None:
    """Exclusive-create immutable outputs; identical reruns reuse, never replace."""
    if path.exists():
        if path.read_bytes()!=data:raise MetadataError('IMMUTABLE_OUTPUT_CONFLICT')
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as handle:handle.write(data)


def ids_only(path: Path) -> set[str]:
    """Parse ID fields only; ignore and immediately discard text/title fields."""
    found=set()
    with path.open(encoding='utf-8-sig') as handle:
        for line in handle:
            if not line.strip():continue
            try:identifier=str(json.loads(line)['_id'])
            except (ValueError,KeyError,TypeError):raise MetadataError('INVALID_JSONL_ID_RECORD') from None
            if not identifier or identifier in found:raise MetadataError('EMPTY_OR_DUPLICATE_SOURCE_ID')
            found.add(identifier)
    return found


def eligibility(corpus: Path, queries: Path, qrels: Path, ordered_test_ids: list[str]) -> dict[str,Any]:
    """Validate frozen IDs and positive-relevance eligibility, never quality."""
    if not ordered_test_ids or len(set(ordered_test_ids))!=len(ordered_test_ids):
        raise MetadataError('INVALID_FROZEN_TEST_IDS')
    corpus_ids=ids_only(corpus);query_ids=ids_only(queries);test=set(ordered_test_ids)
    if not test<=query_ids:raise MetadataError('FROZEN_QUERY_ID_MISSING_FROM_SOURCE')
    judged=set();positive=set();pairs=set();rows=0;positive_rows=0
    with qrels.open(encoding='utf-8-sig',newline='') as handle:
        reader=csv.DictReader(handle,delimiter='\t')
        if reader.fieldnames!=['query-id','corpus-id','score']:raise MetadataError('INVALID_QRELS_HEADER')
        for row in reader:
            try:
                if set(row)!={'query-id','corpus-id','score'}:raise ValueError()
                q=row['query-id'];doc=row['corpus-id'];score=float(row['score'])
                if not math.isfinite(score) or score<0:raise ValueError()
            except (ValueError,TypeError):raise MetadataError('INVALID_QREL_RECORD') from None
            if q not in test:raise MetadataError('NON_TEST_QUERY_IN_TEST_QRELS')
            if doc not in corpus_ids:raise MetadataError('QREL_DOCUMENT_MISSING_FROM_CORPUS')
            if (q,doc) in pairs:raise MetadataError('DUPLICATE_QUERY_DOCUMENT_JUDGMENT')
            rows+=1;pairs.add((q,doc));judged.add(q)
            if score>0:positive.add(q);positive_rows+=1
    if judged!=test:raise MetadataError('MISSING_QRELS_FOR_FROZEN_QUERY')
    eligible=[q for q in ordered_test_ids if q in positive]
    excluded=[dict(query_id=q,reason='NO_POSITIVE_RELEVANCE') for q in ordered_test_ids if q not in positive]
    return dict(source_query_count=len(query_ids),frozen_test_query_count=len(test),corpus_document_count=len(corpus_ids),
        qrels_count=rows,qrels_query_count=len(judged),positive_qrel_count=positive_rows,
        eligible_query_count=len(eligible),eligible_query_ids=eligible,excluded_query_count=len(excluded),exclusions=excluded)


def prepare(root: Path, output: Path, receipt: Path) -> dict[str,Any]:
    """Verify historical input identity, emit immutable metadata, update draft only."""
    def load(name: str) -> dict:return json.loads((root/name).read_text(encoding='utf-8-sig'))
    lock=load(LOCK);execution=load(EXECUTION);recon=load(RECON);downstream=load(DOWNSTREAM)
    locked_ids=lock.get('test_ids')
    if (lock.get('dataset')!='SciFact' or lock.get('locked') is not True
        or lock.get('test_used_for_calibration') is not False or lock.get('test_query_count')!=300
        or not isinstance(locked_ids,list) or len(locked_ids)!=300
        or any(not isinstance(q,str) or not q for q in locked_ids)):
        raise MetadataError('FROZEN_TEST_LOCK_INVALID')
    lock_sha=sha(root/LOCK)
    if execution.get('lock_sha256')!=lock_sha or recon['frozen_reference_hashes']['locked_configurations.json']!=lock_sha:
        raise MetadataError('HISTORICAL_LOCK_HASH_MISMATCH')
    ordered_sha=hashlib.sha256(canonical(locked_ids)).hexdigest()
    if recon['query_ids']['count']!=300 or recon['query_ids']['sha256_ordered']!=ordered_sha:
        raise MetadataError('HISTORICAL_ORDERED_TEST_ID_MISMATCH')
    actual={name:sha(root/name) for name in SOURCES}
    checks=[]
    for name in SOURCES:
        for manifest,reference in ((EXECUTION,execution['input_sha256']),
                                   (LOCK,lock['input_sha256'])):
            expected=reference_hash(reference,name,root)
            checks.append(dict(source=name,manifest=manifest,expected_sha256=expected,
                               observed_sha256=actual[name],matches=expected==actual[name]))
    for name,key in zip(SOURCES,('corpus_sha256','queries_sha256','test_qrels_sha256_integrity_only')):
        checks.append(dict(source=name,manifest=RECON,expected_sha256=recon[key],
            observed_sha256=actual[name],matches=recon[key]==actual[name]))
    for record in downstream['input_files']:
        if record.get('path')==SOURCES[2]:
            checks.append(dict(source=SOURCES[2],manifest=DOWNSTREAM,
                expected_sha256=record['sha256_current_bytes'],observed_sha256=actual[SOURCES[2]],
                matches=record['sha256_current_bytes']==actual[SOURCES[2]],
                historical_hash_semantics=record.get('hash_semantics')))
    if not checks or not all(c['matches'] for c in checks):raise MetadataError('HISTORICAL_SOURCE_HASH_MISMATCH')
    train=set(lock['train_ids']);validation=set(lock['validation_ids'])
    if train&validation or train&set(locked_ids) or validation&set(locked_ids):
        raise MetadataError('HISTORICAL_SPLIT_OVERLAP')
    analysis=eligibility(*(root/name for name in SOURCES),locked_ids)
    if any(sha(root/name)!=value for name,value in actual.items()):raise MetadataError('SOURCE_CHANGED_DURING_PROCEDURE')
    policy_paths=[root/'improvement/improvement_3/configs'/name for name in
        ('ag5_4_protocol.json','ag5_4b_auto_policy.json','ag5_4b_evaluation.json','ag5_5_execution.json')]
    frozen={p.relative_to(root).as_posix():sha(p) for p in policy_paths}
    script_path=Path(__file__)
    common=dict(schema_version='ag5.5-custodian-metadata-v1',dataset='scifact',split='TEST',
        original_split='historical original BEIR SciFact TEST',authorization_scope='METADATA_ONLY_NO_BENCHMARK_RELEASE',
        protocol_sha256=frozen['improvement/improvement_3/configs/ag5_5_execution.json'],
        procedure_sha256=sha(script_path),source_sha256=actual,historical_lock_sha256=lock_sha,
        historical_ordered_test_ids_sha256=ordered_sha,ordering='exact order in historical locked_configurations.json:test_ids',
        eligible_ids_encoding='compact UTF-8 JSON array; ensure_ascii=false; no trailing newline',
        eligible_ids_sha256=hashlib.sha256(canonical(analysis['eligible_query_ids'])).hexdigest(),
        eligible_query_ids_artifact='eligible_query_ids.json',
        eligibility_rule='At least one finite strictly positive relevance judgment in original TEST qrels; missing/corrupt qrels halt.',
        integrity=dict(source_hashes_match_historical_records=True,split_ids_disjoint=True,all_test_queries_present=True,
            all_judged_documents_present=True,duplicate_pairs=0,source_bytes_unchanged=True),
        provenance_limitations=['Historical manifests are local records, not signed independent upstream provenance.',
            'Improvement 1 downstream hashes explicitly describe observed input bytes, not historical frozen-output identity.',
            'No claim about historical prediction/metric identity or historical performance is made.'],
        protected_content_disclosed=False,retrieval_metrics_computed=False,reranking_executed=False,
        historical_outcomes_inspected=False,external_calls=0,billable_workloads=0,frozen_test_release=False)
    counts={k:v for k,v in analysis.items() if k!='eligible_query_ids'}
    attestation=dict(common,**counts,status='ELIGIBILITY_VERIFIED_METADATA_ONLY',
        attestation_kind='deterministic machine attestation under owner metadata-only authorization; not owner execution approval')
    manifest=dict(common,**counts,status='COHORT_METADATA_VERIFIED_OWNER_EXECUTION_REVIEW_REQUIRED',
        historical_provenance_checks=checks,
        metadata_reference_hashes={name:sha(root/name) for name in (LOCK,EXECUTION,RECON,DOWNSTREAM)},
        development_split_counts=dict(train=len(train),validation=len(validation)),frozen_configurations=frozen)
    immutable(output/'eligible_query_ids.json',canonical(analysis['eligible_query_ids']))
    immutable(output/'eligibility_attestation.json',document(attestation))
    manifest['eligibility_attestation_sha256']=sha(output/'eligibility_attestation.json')
    immutable(output/'cohort_manifest.json',document(manifest))
    manifest_sha=sha(output/'cohort_manifest.json')
    old=receipt.read_bytes();draft=json.loads(old)
    if draft.get('approved') is not False or draft.get('frozen_test_release') is not False:
        raise MetadataError('REFUSE_TO_MODIFY_APPROVED_OR_RELEASED_RECEIPT')
    immutable(output/'receipt_history'/('final_approval.'+hashlib.sha256(old).hexdigest()+'.json'),old)
    draft.update(status='OWNER_REVIEW_REQUIRED_COHORT_METADATA_VERIFIED',
        cohort_manifest_path=str((output/'cohort_manifest.json').resolve()),cohort_manifest_sha256=manifest_sha,
        eligibility_attestation_path=str((output/'eligibility_attestation.json').resolve()),
        eligibility_attestation_sha256=sha(output/'eligibility_attestation.json'),
        eligible_query_ids_path=str((output/'eligible_query_ids.json').resolve()),
        eligible_ids_sha256=manifest['eligible_ids_sha256'],eligible_query_count=analysis['eligible_query_count'],
        verified_test_query_count=analysis['frozen_test_query_count'],verified_qrel_rows=analysis['qrels_count'],
        source_query_record_count=analysis['source_query_count'],source_artifact_sha256=actual,
        predeclared_exclusions_status='VERIFIED',excluded_query_count=analysis['excluded_query_count'],
        exclusions=analysis['exclusions'],historical_source_identity='MATCHES_EXISTING_HISTORICAL_INPUT_MANIFESTS',
        provenance_limitations=common['provenance_limitations'],available_credit_usd=22.65,
        metadata_access_authorization='Owner explicitly authorized source reading only for metadata eligibility/provenance validation.',
        metadata_preparation_complete=True,FiQA_excluded=True,
        missing_information=['Owner final protocol approval, explicit benchmark TEST release and separate deployment/live/batch compute authorizations remain required.',
            'Exact per-batch query-text inputs/hashes will be prepared only after the corresponding release; none created here.'])
    if any(sha(p)!=frozen[p.relative_to(root).as_posix()] for p in policy_paths):
        raise MetadataError('FROZEN_CONFIGURATION_CHANGED')
    # Only the explicitly requested draft is mutable; archive its previous bytes.
    receipt.write_bytes(document(draft))
    return dict(status='METADATA_PREPARATION_COMPLETE_NO_EXECUTION_APPROVAL',
        frozen_test_queries=analysis['frozen_test_query_count'],query_source_records=analysis['source_query_count'],
        qrels=analysis['qrels_count'],eligible_queries=analysis['eligible_query_count'],
        excluded_queries=analysis['excluded_query_count'],cohort_manifest_sha256=manifest_sha,
        eligible_ids_sha256=manifest['eligible_ids_sha256'],source_provenance_checks=len(checks),
        all_historical_source_hashes_match=True)


def main() -> None:
    """Run only this authorized local metadata procedure; print aggregate metadata."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/BASE/'custodian_metadata_v1')
    parser.add_argument('--receipt',type=Path,default=ROOT/BASE/'approval/final_approval.receipt.draft.json')
    args=parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT/BASE) or not args.receipt.resolve().is_relative_to(ROOT/BASE):
        raise MetadataError('OUTPUT_OR_RECEIPT_OUTSIDE_AG55')
    try:print(json.dumps(prepare(ROOT,args.output,args.receipt),indent=2))
    except MetadataError as exc:print(json.dumps(dict(status='HALTED',safe_code=str(exc))));raise SystemExit(1)


if __name__=='__main__':main()
