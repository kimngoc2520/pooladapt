"""Local-only SciFact completion using the unchanged frozen evaluator."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import zipfile

from ..kaggle.portable import raw, read, safe, sha, write

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'results/improvement_3/ag5/ag5_5_kaggle'
OUT = ROOT / 'results/improvement_3/ag5/ag5_5a_scifact_evaluation'


def verify_bundle(directory: Path, stem: str) -> dict:
    """Verify every archive member and the supplied extracted checkpoint."""
    side = read(directory / (stem + '.sha256.json'))
    archive = directory / (stem + '.zip')
    assert sha(archive) == side['archive_sha256'], 'Archive checksum mismatch'
    checkpoint = directory / 'ag55-checkpoint'
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert len(names) == len(set(names))
        manifest = json.loads(z.read('output_manifest.json'))
        assert hashlib.sha256(raw(manifest)).hexdigest() == side['output_manifest_sha256']
        assert set(names) == set(manifest['files']) | {'output_manifest.json'}
        for name, record in manifest['files'].items():
            safe(name)
            h = hashlib.sha256()
            size = 0
            with z.open(name) as f:
                for block in iter(lambda: f.read(1024**2), b''):
                    h.update(block)
                    size += len(block)
            assert h.hexdigest() == record['sha256'] and size == record['bytes'], name
            assert sha(checkpoint / name) == record['sha256'], name
        assert {p.relative_to(checkpoint).as_posix() for p in checkpoint.rglob('*') if p.is_file()} == set(manifest['files'])
    return dict(archive_sha256=side['archive_sha256'], manifest_sha256=side['output_manifest_sha256'],
                verified_members=len(names), manifest=manifest)


def main() -> None:
    """Use the cumulative export once; preserve original ledgers byte for byte."""
    from ..kaggle.results import import_results
    OUT.mkdir(exist_ok=False)
    initial = verify_bundle(BASE / 'session_01_output', 'ag55_session_output')
    final = verify_bundle(BASE / 'remaining_output', 'ag55_remaining_output')
    assert initial['manifest']['identity'] == final['manifest']['identity']
    overlap = initial['manifest']['files']
    for name, value in overlap.items():
        assert final['manifest']['files'][name] == value, 'Initial checkpoint changed: ' + name
    write(OUT / 'integrity_and_merge.json', dict(status='VERIFIED', initial=initial, cumulative=final,
        merge_method='Use verified cumulative export; initial checkpoint is a byte-identical subset; no concatenation or redispatch.',
        overlapping_members_verified=len(overlap)))
    receipt = read(BASE / 'package_v2/local_evaluation.receipt.draft.json')
    receipt.update(approved=True, approved_at=datetime.now(timezone.utc).isoformat(), owner='Project owner via explicit AG5.5A chat authorization',
        protocol_approved=True, platform_amendment_approved=True, frozen_test_release=True,
        local_qrels_evaluation_authorized=True, output_archive_sha256=final['archive_sha256'],
        cases_sha256=final['manifest']['identity']['cases_sha256'],
        authorization_basis='AG5.5A: I authorize local-only evaluation using the verified frozen SciFact TEST qrels.')
    write(OUT / 'local_evaluation.receipt.json', receipt)
    result = import_results(BASE / 'remaining_output/ag55_remaining_output.zip',
        BASE / 'remaining_output/ag55_remaining_output.sha256.json', BASE / 'package_v2/input_manifest.json',
        OUT / 'local_evaluation.receipt.json', OUT / 'frozen_evaluation')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
