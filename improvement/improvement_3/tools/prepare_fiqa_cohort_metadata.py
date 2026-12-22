"""Owner-authorized FiQA TEST metadata freeze; no metrics or private transfer."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .prepare_scifact_test_metadata import eligibility,canonical,document,immutable,sha,MetadataError


def ordered_ids(path: Path) -> list[str]:
    """Retain first appearance in the declared BEIR qrels split; discard judgments."""
    ids=[];seen=set()
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            q=row['query-id']
            if q not in seen:ids.append(q);seen.add(q)
    return ids


def prepare(root: Path, output: Path) -> dict:
    """Reuse the established positive-relevance custodian validator, never outcomes."""
    names=['data/fiqa/corpus.jsonl','data/fiqa/queries.jsonl','data/fiqa/qrels/test.tsv']
    hashes={n:sha(root/n) for n in names}
    historical='results/cross_domain/fiqa_task_a_release/manifest.json'
    reference=json.loads((root/historical).read_text(encoding='utf-8'))
    if hashes[names[0]]!=reference['corpus']['sha256']:raise MetadataError('FIQA_HISTORICAL_CORPUS_HASH_MISMATCH')
    ids=ordered_ids(root/names[2])
    counts=eligibility(*(root/n for n in names),ids)
    if counts['corpus_document_count']!=57638:raise MetadataError('FIQA_CORPUS_COUNT_MISMATCH')
    dev=set(ordered_ids(root/'data/fiqa/qrels/dev.tsv'))
    train=set(ordered_ids(root/'data/fiqa/qrels/train.tsv'))
    if set(ids)&(dev|train) or dev&train:raise MetadataError('FIQA_SPLIT_OVERLAP')
    eligible=counts.pop('eligible_query_ids')
    immutable(output/'eligible_query_ids.json',canonical(eligible))
    common=dict(schema_version='ag5.5-custodian-metadata-v1',dataset='fiqa',split='TEST',
        source_split='existing local BEIR original test.tsv, complete unsampled population',
        source_sha256=hashes,eligible_ids_sha256=hashlib.sha256(canonical(eligible)).hexdigest(),
        original_ordered_test_ids_sha256=hashlib.sha256(canonical(ids)).hexdigest(),
        ordering='first query-ID appearance in immutable original test.tsv; matches historical BEIR loader insertion order',
        eligibility_rule='At least one finite strictly positive TEST relevance judgment; corrupt/missing qrels halt.',
        metadata_only=True,private_transfer_authorized=False,gpu_execution_authorized=False,
        procedure_sha256=sha(Path(__file__)),reused_eligibility_procedure_sha256=sha(Path(__file__).with_name('prepare_scifact_test_metadata.py')),
        historical_corpus_manifest=historical,historical_corpus_manifest_sha256=sha(root/historical),
        historical_corpus_identity_verified=True,split_disjoint=True,development_counts=dict(train=len(train),dev=len(dev)),
        provenance_status='LOCAL_DECLARED_SPLIT_CURRENT_BYTES_FROZEN; QUERY_QREL_HISTORICAL_HASH_LOCK_UNAVAILABLE',
        provenance_limitations=['Existing corpus/cache bytes match historical preparation records.',
            'No earlier query/qrel SHA lock or original FiQA download archive is available in the reviewed provenance records.',
            'Query/qrel SHA256 values are a new owner-authorized metadata freeze, not independently authenticated historical or upstream hashes.',
            'Official BEIR inventory lists648 FiQA TEST queries; matching counts do not authenticate source bytes.'],
        official_inventory='https://github.com/beir-cellar/beir/wiki/Datasets-available',
        frozen_research_configurations={p.name:sha(p) for p in (root/'improvement/improvement_3/configs').glob('ag5_4*.json')},
        protocol_sha256=sha(root/'improvement/improvement_3/configs/ag5_5_execution.json'),
        qrels_exported=False,retrieval_metrics_computed=False,historical_outcomes_inspected=False,**counts)
    immutable(output/'eligibility_attestation.json',document(dict(common,status='ELIGIBILITY_VERIFIED_METADATA_ONLY')))
    manifest=dict(common,status='FULL_COHORT_FROZEN_PENDING_CONSOLIDATED_OWNER_APPROVAL',
        eligible_ids_artifact='eligible_query_ids.json',eligibility_attestation_sha256=sha(output/'eligibility_attestation.json'))
    immutable(output/'cohort_manifest.json',document(manifest))
    if hashes!={n:sha(root/n) for n in names}:raise MetadataError('SOURCE_CHANGED_DURING_METADATA_FREEZE')
    return dict(eligible_queries=len(eligible),qrels=counts['qrels_count'],excluded=counts['excluded_query_count'],
        source_query_count=counts['source_query_count'],cohort_manifest_sha256=sha(output/'cohort_manifest.json'),
        eligible_ids_sha256=manifest['eligible_ids_sha256'],provenance_status=manifest['provenance_status'])


def main() -> None:
    """Metadata-only CLI; print counts and hashes, never query text or judgments."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[3]
    print(json.dumps(prepare(root,a.output),indent=2))


if __name__=='__main__':main()
