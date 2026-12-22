"""Owner-only materialization of the consolidated private/free campaign approval."""
from __future__ import annotations
import argparse
from datetime import datetime,timedelta,timezone
from pathlib import Path
from .common import read,require,sha,atomic,validate_authorization


def main() -> None:
    """Record affirmative owner intent, bound to the concrete reviewed package."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner',required=True); parser.add_argument('--approve-private-train-full-cohort-free-only',action='store_true',required=True)
    parser.add_argument('--validity-days',type=int,choices=[7],default=7)
    parser.add_argument('--prepared',type=Path,default=Path('results/pooladapt_router/fiqa/f1')); args=parser.parse_args()
    require(bool(args.owner.strip()) and args.approve_private_train_full_cohort_free_only,'Explicit owner confirmation required')
    upload=args.prepared/'final_upload_v1'; receipt=read(upload/'execution_receipt.json'); manifest=read(upload/'input_manifest.json')
    require(sha(upload/'input_manifest.json')==receipt['input_manifest_sha256'] and sha(args.prepared/'fiqa_router_full_cohort.ipynb')==receipt['notebook_sha256'],'Reviewed manifest/notebook changed')
    require(receipt['contract']==manifest['contract'] and sha(upload/'execution_config.json')==manifest['config_sha256'],'Reviewed contract changed')
    for name,row in manifest['inputs'].items(): require(sha(upload/name)==row['sha256'],'Reviewed input changed '+name)
    require(not receipt.get('approved'),'Receipt already activated; do not silently extend its authorized window')
    activated=datetime.now(timezone.utc); expires=activated+timedelta(days=args.validity_days)
    receipt.update(approved=True,status='OWNER_APPROVED_FREE_ONLY',owner=args.owner.strip(),approved_utc=activated.isoformat(),
        activated_utc=activated.isoformat(),expires_utc=expires.isoformat(),expires=expires.isoformat(),validity_days=7,
        approval_evidence='Explicit owner approval in this conversation: consolidated FiQA PoolAdapt Router F1 scope; activate for seven days; do not upload or execute Kaggle yourself',
        limits=dict(train_queries=5500,train_qrel_rows=14166,max_unique_ce_pairs=550000,internal_batches=110,free_only=True,checkpoint_continuation=True,
            dev_test_access=False,router_training=False,paid_compute=False,modal=False,external_llm_calls=False))
    validate_authorization(receipt)
    atomic(upload/'execution_receipt.json',receipt)
    print('Recorded one owner approval for this exact private TRAIN/free-only campaign, including same-contract continuation. No upload or execution performed.')


if __name__=='__main__': main()
