"""Generate UNAPPROVED receipt templates and source identities, entirely offline."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .final_protocol import CONFIG, configuration
from .protocol import sha, estimate
from .launch import source_identity


def main() -> None:
    """Write new templates only; never infer approval, credit or cohort identity."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();configuration()
    from ..cloud.modal_app import MANIFEST_SHA256
    common=dict(approved=False,owner='',approved_at='',workspace='mth1805',environment='main',
        app='pooladapt-api',protocol_sha256=sha(CONFIG),source_sha256=source_identity(),
        resource_sha256=MANIFEST_SHA256,billing_enabled=False,available_credit_usd=0)
    common['cumulative_budget_receipt']=''
    values={
        'cumulative_budget.json':dict(common,dataset='scifact',max_cumulative_reservation_usd=10,
            cohort_query_count=0,cohort_manifest_sha256='',planned_batch_count=0,verified_overhead_usd=0),
        'deployment.json':dict(common,action='replace_pooladapt_api_once',expected_app_id='',
            owner_confirmed_no_active_requests=False,overhead_reservation_usd=0),
        'lifecycle.json':dict(common,action='scifact_lifecycle_auto_once',deployment_verified=False,
            verified_rate_usd_per_second=estimate(1),max_estimated_usd=.15,external_generation=False),
        'batch.json':dict(common,dataset='scifact',split='TEST',frozen_test_release=False,
            scientific_protocol_approved=False,auto_exploratory_only=True,external_generation=False,
            separate_fiqa_authorization=False,input_path='',input_sha256='',cohort_manifest_sha256='',
            query_ids=[],max_queries=0,max_seconds=1200,max_estimated_usd=.25,
            verified_rate_usd_per_second=estimate(1)),
        'merge.json':dict(common,dataset='scifact',split='TEST',frozen_test_release=False,
            expected_query_ids=[],outputs={})}
    args.output.mkdir(parents=True,exist_ok=True)
    for name,value in values.items():
        with (args.output/name).open('x') as handle:json.dump(value,handle,indent=2)
    print('UNAPPROVED_TEMPLATES_WRITTEN; TEST_LOCKED; NO_NETWORK_OR_MODELS')


if __name__=='__main__':main()
