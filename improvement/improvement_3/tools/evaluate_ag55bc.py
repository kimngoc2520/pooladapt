"""Local FiQA verification/evaluation; no inference or cloud operations."""
from __future__ import annotations
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import hashlib
import json
import stat
import zipfile

from ..kaggle.portable import read, raw, sha, safe, write

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'results/improvement_3/ag5/ag5_5_fiqa_kaggle'
OUT=ROOT/'results/improvement_3/ag5/ag5_5b_fiqa_evaluation'
SCI=ROOT/'results/improvement_3/ag5/ag5_5a_scifact_evaluation'
CROSS=ROOT/'results/improvement_3/ag5/ag5_5c_cross_domain'


def verify_archive() -> dict:
    """Verify exact nested allowlists, member hashes and extracted bytes."""
    archive=BASE/'full_output/fiqa_output.bin'
    side=read(BASE/'full_output/fiqa_output.sha256.json')
    checkpoint=BASE/'full_output/fiqa-checkpoint'
    assert sha(archive)==side['archive_sha256'], 'Output archive SHA mismatch'
    members={};parts={}
    with zipfile.ZipFile(archive) as z:
        exported=json.loads(z.read('sharded_manifest.json'))
        assert exported['format']=='ag55-sharded-checkpoint-v1'
        assert hashlib.sha256(raw(exported)).hexdigest()==side['output_manifest_sha256']
        assert len(z.namelist())==len(set(z.namelist()))
        assert set(z.namelist())==set(exported['files'])|{'sharded_manifest.json'}
        for name,expected in sorted(exported['files'].items()):
            safe(name)
            assert not stat.S_ISLNK(z.getinfo(name).external_attr>>16)
            data=z.read(name)
            assert len(data)==expected['bytes'] and hashlib.sha256(data).hexdigest()==expected['sha256']
            with zipfile.ZipFile(BytesIO(data)) as part:
                meta=json.loads(part.read('part_manifest.json'))
                assert meta['format']=='ag55-checkpoint-part-v1'
                assert len(part.namelist())==len(set(part.namelist()))
                assert set(part.namelist())==set(meta['files'])|{'part_manifest.json'}
                for member,record in meta['files'].items():
                    safe(member)
                    assert member not in members
                    assert not stat.S_ISLNK(part.getinfo(member).external_attr>>16)
                    h=hashlib.sha256();size=0
                    with part.open(member) as f:
                        for block in iter(lambda:f.read(1024**2),b''):h.update(block);size+=len(block)
                    assert size==record['bytes'] and h.hexdigest()==record['sha256'], member
                    assert (checkpoint/member).stat().st_size==size and sha(checkpoint/member)==record['sha256'],member
                    members[member]=record
                parts[name]=dict(sha256=expected['sha256'],members=len(meta['files']))
    assert set(members)=={p.relative_to(checkpoint).as_posix() for p in checkpoint.rglob('*') if p.is_file()}
    assert read(checkpoint/'checkpoint_identity.json')==exported['identity']
    write(OUT/'output_integrity.json',dict(status='VERIFIED',archive_sha256=side['archive_sha256'],
        output_manifest_sha256=side['output_manifest_sha256'],parts=parts,files=members,
        extraction_method='Read-only hash verification of existing extraction; no redundant restore copy.'))
    print(f'Verified nested archive, {len(parts)} shards, {len(members)} checkpoint files.',flush=True)
    return exported


def main() -> None:
    """Invoke the frozen evaluator with a verified, disk-preserving restore adapter."""
    from ..kaggle import cohort_results
    OUT.mkdir(exist_ok=False)
    manifest_path=BASE/'final_upload_v1/input_manifest.json'
    manifest=read(manifest_path)
    source_checks=[]
    for name,record in manifest['files'].items():
        if '/evaluation/' in name or '/configs/' in name or name.endswith(('cohort_results.py','cohort_campaign.py','retrieval_metrics.py','monitoring/trace.py')):
            p=ROOT/name.removeprefix('repo/')
            source_checks.append(dict(member=name,matches=p.is_file() and sha(p)==record['sha256']))
    assert source_checks and all(r['matches'] for r in source_checks),'Frozen analysis source mismatch'
    write(OUT/'frozen_analysis_source_checks.json',source_checks)
    exported=verify_archive()
    receipt_path=BASE/'final_upload_v1/fiqa_receipt.json'
    assert sha(receipt_path)==exported['identity']['campaign_receipt_sha256']
    write(OUT/'local_evaluation_authorization.json',dict(approved=True,approved_at=datetime.now(timezone.utc).isoformat(),
        authorization_basis='Owner explicitly authorizes AG5.5B frozen FiQA TEST local-only qrel evaluation and AG5.5C analysis in this chat.',
        archive_sha256=sha(BASE/'full_output/fiqa_output.bin'),campaign_receipt_sha256=sha(receipt_path),
        protocol_sha256=manifest['protocol_sha256'],cohort_manifest_sha256=manifest['cohort_manifest_sha256'],
        local_only=True,no_inference=True,no_policy_changes=True))
    run_evaluator(exported)


def run_evaluator(exported: dict) -> None:
    """Enter the unchanged evaluator after integrity and resource gates."""
    from ..kaggle import cohort_results
    manifest_path=BASE/'final_upload_v1/input_manifest.json'
    receipt_path=BASE/'final_upload_v1/fiqa_receipt.json'
    original_rows=cohort_results.rows
    def progress_rows(*args):
        for n,row in enumerate(original_rows(*args),1):
            if n%300==0:print(f'Validating FiQA trial {n}/19440',flush=True)
            yield row
    def verified_restore(archive,sidecar,output):
        assert archive==BASE/'full_output/fiqa_output.bin'
        assert sha(archive)==read(sidecar)['archive_sha256']
        output.mkdir(exist_ok=False)
        return BASE/'full_output/fiqa-checkpoint',exported
    # Transport-only adapter: the original restore would duplicate several GiB.
    # Every nested hash and extraction member was verified above. The evaluator,
    # qrel access checks, trace validation, metrics and statistics stay unchanged.
    cohort_results.restore=verified_restore
    cohort_results.rows=progress_rows
    result=cohort_results.evaluate(BASE/'full_output/fiqa_output.bin',BASE/'full_output/fiqa_output.sha256.json',
        manifest_path,receipt_path,OUT/'frozen_evaluation',BASE/'cohort_v1',ROOT)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    import sys
    if '--resume-evaluation' in sys.argv:
        verified=read(OUT/'output_integrity.json')
        assert sha(BASE/'full_output/fiqa_output.bin')==verified['archive_sha256']
        with zipfile.ZipFile(BASE/'full_output/fiqa_output.bin') as z:
            exported=json.loads(z.read('sharded_manifest.json'))
        assert hashlib.sha256(raw(exported)).hexdigest()==verified['output_manifest_sha256']
        run_evaluator(exported)
    else:main()
