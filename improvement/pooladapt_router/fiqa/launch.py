"""Approved Kaggle execution entry; no external actions during preparation."""
from __future__ import annotations
from pathlib import Path
import shutil
from .common import read,sha,require,atomic,identity,validate_authorization
from .transport import extract,export_output,OUTPUT_PATTERN


def discover(root: Path,name: str,required: bool=True) -> Path | None:
    """Require one exact filename across attachments; reject ambiguous inputs."""
    paths=sorted(p for p in root.rglob(name) if p.is_file())
    require(len(paths)<=1 and (not required or len(paths)==1),'Attach exactly one '+name+'; remove duplicates/missing inputs')
    return paths[0] if paths else None


def launch(input_root: Path,work: Path,expected_manifest: str,notebook_hash: str) -> dict:
    """Validate a single campaign approval and resume the same frozen contract."""
    print('[01/10] Verifying exact inputs / campaign approval',flush=True)
    mp=discover(input_root,'input_manifest.json'); require(sha(mp)==expected_manifest,'Wrong input manifest')
    manifest=read(mp); cp=discover(input_root,'execution_config.json'); config=read(cp)
    require(sha(cp)==manifest['config_sha256'],'Configuration changed')
    receipt=read(discover(input_root,'execution_receipt.json'))
    validate_authorization(receipt)
    require(receipt['approved'] is True and receipt['status']=='OWNER_APPROVED_FREE_ONLY','Approval pending: owner must approve the full private TRAIN/free Kaggle campaign before upload/execution')
    require(receipt['input_manifest_sha256']==expected_manifest and receipt['notebook_sha256']==notebook_hash and receipt['contract']==manifest['contract'],'Receipt binding mismatch')
    work.mkdir(parents=True,exist_ok=True)
    locations={}
    for name,expected in manifest['inputs'].items():
        location=work/name.removesuffix('.bin'); extract(discover(input_root,name),location,expected['sha256'],set(manifest['member_allowlists'][name])); locations[name]=location
    resource_root=locations['fiqa_router_resources.bin']
    require(read(resource_root/'protocol/execution_config.json')==config,'Resource protocol mismatch')
    require(sha(resource_root/'protocol/train_cohort_manifest.json')==manifest['cohort_sha256'],'Cohort binding')
    for name,digest in manifest['source_files'].items(): require(sha(resource_root/'code/f1'/name)==digest,'Runtime source mismatch')
    checkpoint=work/'checkpoint'; prior=discover(input_root,'fiqa_router_checkpoint.bin',False)
    if prior:
        require(not checkpoint.exists() or not any(checkpoint.iterdir()),'Attached checkpoint plus existing working checkpoint: choose one continuation source; never overwrite completed work')
        side=read(discover(input_root,'fiqa_router_checkpoint.sha256.json'))
        recovered=extract(prior,checkpoint,side['archive_sha256'])
        require(recovered['format']=='fiqa-router-output-v1' and recovered['identity']==manifest['contract'],'Foreign checkpoint contract')
        require(all(OUTPUT_PATTERN.fullmatch(n) for n in recovered['files']),'Checkpoint member scope')
    from .checkpoints import Store
    Store(checkpoint,manifest['contract'])
    ids=read(resource_root/'protocol/train_cohort_manifest.json')['query_order']
    from .verify import verify
    verify(checkpoint,config,ids,False)
    atomic(checkpoint/'learning_curve_subsets.json',read(resource_root/'protocol/learning_curve_subsets.json'))
    from .gpu import offline,environment
    offline(); env=environment(config,work)
    atomic(checkpoint/'analysis/environment.json',env)
    output=work.parent/'fiqa_router_full_output.bin'
    try:
        from .engine import run
        result=run(resource_root/'resource',locations['fiqa_router_train_queries.bin']/'train_queries.json',
            locations['fiqa_router_train_qrels.bin']/'train_qrels.tsv',config,checkpoint,output,manifest['contract'],receipt)
        verify(checkpoint,config,ids,result['status']=='COMPLETE'); return result
    except BaseException:
        atomic(checkpoint/'state.json',dict(status='PARTIAL',reason='Exception; inspect any inflight marker before continuation'))
        export_output(checkpoint,work.parent/'fiqa_router_checkpoint.bin','PARTIAL')
        raise
