"""Prepare one owner-authorized continuation, reusing immutable uploaded resources."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import json

from ..kaggle.portable import read, raw, sha, write
from ..kaggle.full_cohort import VERSION, authorize


def prepare(output: Path) -> dict:
    """Create notebook, approved workload receipt and exact binary checkpoint copy."""
    root=Path(__file__).resolve().parents[3]
    base=root/'results/improvement_3/ag5/ag5_5_kaggle'
    verified=read(base/'full_cohort_v1/session_01_verification.json')
    if (verified['completed_trials']!=900 or verified['complete_queries']!=30
        or verified['completed_batch_indices']!=[0,1,2] or verified['unknown_dispatches']):
        raise ValueError('VERIFIED_CLEAN_BASELINE_REQUIRED')
    if output.exists():raise ValueError('FULL_COHORT_INPUTS_EXIST')
    output.mkdir(parents=True)
    m=read(base/'package_v2/input_manifest.json')
    controller=root/'improvement/improvement_3/kaggle/full_cohort.py'
    target=output/'ag55_full_cohort_controller.py';shutil.copyfile(controller,target)
    archive=base/'session_01_output/ag55_session_output.zip'
    if sha(archive)!=verified['archive_sha256']:raise ValueError('VERIFIED_CHECKPOINT_CHANGED')
    checkpoint=output/'checkpoint_previous.bin';shutil.copyfile(archive,checkpoint)
    if sha(checkpoint)!=verified['archive_sha256']:raise ValueError('BINARY_CHECKPOINT_COPY')
    shutil.copyfile(base/'session_01_output/ag55_session_output.sha256.json',output/'checkpoint_previous.sha256.json')
    amendment=dict(version=VERSION,owner_approved=True,approval_basis='Explicit owner authorization of the entire remaining SciFact cohort, free Kaggle GPU only.',
        supersedes='Prior 3-batch/30-query session approval restriction only; frozen research protocol unchanged.',
        original_protocol_sha256=m['protocol_sha256'],original_platform_amendment_sha256=m['amendment_sha256'],
        controller_sha256=sha(target),remaining_batches=list(range(3,30)),remaining_queries=270,
        remaining_measured_trials=8100,remaining_warm_seeds=4050,automatic_clean_batch_continuations=True,
        engine_duration_ms=120000,runner_segment_seconds=1200,
        full_campaign_cumulative_runtime_limit_seconds=10800,launch_and_clean_resume_validity_seconds=86400,
        free_quota_only=True,automatic_unknown_trial_retries=False,policy_changes=False,
        qrels='LOCAL_SEPARATELY_AUTHORIZED_EVALUATOR_ONLY',fiqa=False,external_generation=False)
    write(output/'full_cohort_execution_amendment_v1.json',amendment)
    nb=read(base/'authorized_kaggle_bin_v1/ag5_5_scifact_kaggle_bin.ipynb')
    code=f'''# One approved full-cohort campaign; completed keys are never redispatched.
controllers=list(Path('/kaggle/input').rglob('ag55_full_cohort_controller.py'))
receipts=list(Path('/kaggle/input').rglob('full_cohort_receipt.json'))
queries=list(Path('/kaggle/input').rglob('scifact_private_queries.bin'))
assert len(controllers)==len(receipts)==len(queries)==1,'Attach exact full-cohort inputs and the existing private binary queries'
assert sha(controllers[0])=={sha(target)!r},'Full-cohort controller SHA256 mismatch'
controller_spec=importlib.util.spec_from_file_location('improvement.improvement_3.kaggle.full_cohort',controllers[0])
full=importlib.util.module_from_spec(controller_spec);sys.modules[controller_spec.name]=full;controller_spec.loader.exec_module(full)
receipt=portable.read(receipts[0]);full.authorize(receipt,manifest)
notebooks=list(Path('/kaggle/input').rglob('ag5_5_scifact_remaining.ipynb'))
scopes=list(Path('/kaggle/input').rglob('full_cohort_execution_amendment_v1.json'))
assert len(notebooks)==len(scopes)==1,'Attach all files from the full-cohort inputs folder'
assert sha(notebooks[0])==receipt['notebook_sha256'],'Attached approved notebook SHA256 mismatch'
assert sha(scopes[0])==receipt['execution_scope_amendment_sha256'],'Execution-scope amendment SHA256 mismatch'
assert receipt['private_archive_sha256']==sha(queries[0]),'Original private query archive SHA256 mismatch'
checkpoint=Path('/kaggle/working/ag55-checkpoint')
if not checkpoint.exists():
    previous=list(Path('/kaggle/input').rglob('checkpoint_previous.bin'))
    sides=list(Path('/kaggle/input').rglob('checkpoint_previous.sha256.json'))
    assert len(previous)==len(sides)==1,'Attach exact binary checkpoint and SHA256 sidecar'
    full.restore(previous[0],sides[0],checkpoint,receipt,manifest,sha(receipts[0]))
else:
    full.check_baseline(checkpoint,receipt)  # Preserve current progress; never reset it.
result=full.run(package,queries[0],receipts[0],checkpoint,Path('/kaggle/working/ag55_remaining_output.zip'))
print(result)  # Safe status/hashes only; no query text, qrels or relevance metrics.
'''
    for cell in nb['cells']:
        if cell['id']=='execute-authorized-session':cell['source']=code.splitlines(keepends=True)
        if cell['cell_type']=='code':compile(''.join(cell['source']),'<full-cohort-notebook>','exec')
    nb['cells'][0]['source']=['# AG5.5 authorized remaining SciFact workload\n',
        'Private Notebook/Datasets, Internet OFF, one visible free-quota T4, FP32, unchanged pinned software/models.\n',
        'Run All once: reuse900 measured trials, execute only remaining8100 over batches3–29. No manual approval between batches.\n',
        'One24h launch/clean-resume approval, three-hour cumulative controller runtime safety bound. No unknown-outcome retries.\n',
        'Keep qrels local. Download final checkpoint ZIP/sidecar; do not compute relevance metrics or run FiQA.\n']
    nb['metadata']['pooladapt_full_cohort']=amendment
    notebook=output/'ag5_5_scifact_remaining.ipynb';write(notebook,nb)
    now=datetime.now(timezone.utc).replace(microsecond=0)
    r=read(base/'authorized_kaggle_bin_v1/session_receipt.json')
    r.update(action='gpu_full_cohort',approved=True,approved_at=now.isoformat(),expires_at=(now+timedelta(days=1)).isoformat(),
        owner='Repository owner via explicit entire remaining SciFact workload chat authorization',
        controller_version=VERSION,controller_sha256=sha(target),notebook_sha256=sha(notebook),notebook_filename=notebook.name,
        full_cohort_execution_approved=True,kaggle_gpu_execution_authorized=True,gpu_execution_authorized=True,
        full_cohort_size=300,baseline_completed_trials=900,maximum_new_measured_trials=8100,
        batch_indices=list(range(3,30)),max_session_seconds=10800,cumulative_runtime_limit_seconds=10800,
        approval_validity_seconds=86400,resume_archive_sha256=verified['archive_sha256'],
        baseline_ledger_sha256=verified['baseline_ledger_sha256'],
        execution_scope_amendment_sha256=sha(output/'full_cohort_execution_amendment_v1.json'),
        maximum_queries=270,maximum_measured_trials=8100,maximum_warm_seeds=4050,
        maximum_engine_executions=12150,maximum_successful_schedule_ce_attempts=442800,
        maximum_measured_logical_pairs=442800,maximum_logical_pairs_including_seeds=664200,
        maximum_query_embeddings=12150,free_gpu_only=True,free_quota_confirmed=True,
        local_qrels_evaluation_authorized=False,modal_deployment_authorized=False,
        authorization_status='APPROVED_ENTIRE_REMAINING_SCIFACT_WORKLOAD_FREE_QUOTA_ONLY',
        scope='All remaining verified SciFact trials; reuse baseline900, no repeated batch approvals; clean checkpoint resume only, no unknown work retries, no FiQA/LLM/paid compute.',
        runtime_projection_seconds=verified['remaining_runtime_projection_seconds'])
    authorize(r,m)
    receipt=output/'full_cohort_receipt.json';write(receipt,r)
    files=[p for p in output.iterdir() if p.is_file()]
    write(output/'full_cohort_input_manifest.json',dict(format=VERSION,
        research_protocol_sha256=m['protocol_sha256'],original_input_manifest_sha256=sha(base/'package_v2/input_manifest.json'),
        original_source_identity=m['source_identity'],controller_sha256=sha(target),
        checkpoint_archive_byte_identical=True,baseline_measured_trials_preserved=900,
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)},
        estimated_remaining_seconds=verified['remaining_runtime_projection_seconds'],actual_billed_usd=None,
        no_qrels=True,no_credentials=True,no_unrelated_historical_research_outputs=True,
        authorized_checkpoint_results_included=True,cloud_execution_started=False))
    return dict(status='AUTHORIZED_FULL_COHORT_RUN_ALL_READY',inputs=str(output.resolve()),
        receipt_expires_at=r['expires_at'],remaining_trials=8100,projected_seconds=r['runtime_projection_seconds'])


def main() -> None:
    """Build local transfer artifacts only; do not launch Kaggle or evaluate qrels."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.output),indent=2))


if __name__=='__main__':main()
