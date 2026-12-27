"""Transport-only synthetic fixtures; no protected queries, models or cloud calls."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from ..kaggle import portable
from ..tools.prepare_kaggle_bin_transport import binary_copy, transport_notebook, TRANSPORT_VERSION


ORIGINAL = Path(__file__).resolve().parents[3] / (
    'results/improvement_3/ag5/ag5_5_kaggle/authorized_kaggle_v1/ag5_5_scifact_kaggle.ipynb')


class BinaryTransportTests(unittest.TestCase):
    """Validate only discovery, authorization, hashes and immutable resource setup."""

    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = self.root / 'input'
        self.inputs.mkdir()
        self.data = b'authored synthetic archive transport bytes'
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.nb = transport_notebook(portable.read(ORIGINAL), self.digest)
        self.manifest = dict(protocol_sha256='p'*64, amendment_sha256='a'*64,
            cohort_manifest_sha256='c'*64, source_identity='s'*64)
        self.receipt = dict(approved=True, owner='synthetic fixture',
            approved_at=datetime.now(timezone.utc).isoformat(), action='gpu_session',
            platform='kaggle', dataset='scifact', split='TEST', protocol_approved=True,
            platform_amendment_approved=True, external_generation=False, fiqa_authorized=False,
            private_dataset=True, private_notebook=True, internet_disabled=True,
            frozen_test_release=True, kaggle_gpu_execution_authorized=True, batch_indices=[0],
            max_session_seconds=600, resume_archive_sha256=None,
            notebook_transport_version=TRANSPORT_VERSION, private_archive_sha256=self.digest,
            input_manifest_sha256=hashlib.sha256(portable.raw(self.manifest)).hexdigest(),
            **self.manifest)
        self.calls = []

    def execute(self, *, approved: bool = True, suffix: str = '.bin', extra: bool = False,
                altered: bool = False, receipt_update: dict | None = None) -> None:
        """Execute the notebook transport cell against local authored fixtures."""
        (self.inputs / ('scifact_private_queries'+suffix)).write_bytes(self.data if not altered else b'altered')
        if extra:
            (self.inputs / 'scifact_private_queries.zip').write_bytes(self.data)
        if approved:
            portable.write(self.inputs/'session_receipt.json', self.receipt | (receipt_update or {}))
        def paths(value: str) -> Path:
            if value == '/kaggle/input':
                return self.inputs
            return self.root / value.removeprefix('/kaggle/')
        def run(*args):
            self.calls.append(args)
            return {'status':'SYNTHETIC_TRANSPORT_ONLY'}
        source = ''.join(next(c['source'] for c in self.nb['cells'] if c['id']=='execute-authorized-session'))
        exec(compile(source,'<synthetic-transport-cell>','exec'), dict(Path=paths, portable=portable,
            manifest=self.manifest, sha=portable.sha, package=self.root/'resource',
            runtime=SimpleNamespace(run=run)))

    def test_binary_copy_is_exact_and_exclusive(self) -> None:
        original=self.root/'original.zip'; original.write_bytes(self.data)
        target=self.root/'copy.bin'; binary_copy(original,target,self.digest)
        self.assertEqual(original.read_bytes(),target.read_bytes())
        with self.assertRaises(FileExistsError):
            binary_copy(original,target,self.digest)
        with self.assertRaisesRegex(ValueError,'SHA256'):
            binary_copy(original,self.root/'bad.bin','0'*64)

    def test_resource_verification_and_resume_cells_unchanged(self) -> None:
        old=portable.read(ORIGINAL)
        for name in ('verify-input','export-only-recovery'):
            self.assertEqual(next(c for c in old['cells'] if c['id']==name),
                             next(c for c in self.nb['cells'] if c['id']==name))
        for cell in self.nb['cells']:
            if cell['cell_type']=='code':
                compile(''.join(cell['source']),'<cell>','exec')
                self.assertEqual(cell['outputs'],[])

    def test_binary_transport_calls_existing_runtime_once(self) -> None:
        self.execute()
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.calls[0][1].name,'scifact_private_queries.bin')

    def test_original_zip_transport_still_supported(self) -> None:
        self.execute(suffix='.zip')
        self.assertEqual(len(self.calls),1)

    def test_altered_binary_rejected_before_runtime(self) -> None:
        with self.assertRaisesRegex(AssertionError,'SHA256'):
            self.execute(altered=True)
        self.assertFalse(self.calls)

    def test_missing_receipt_and_ambiguous_archives_fail_closed(self) -> None:
        with self.assertRaises(AssertionError):
            self.execute(approved=False)
        with self.assertRaises(AssertionError):
            self.execute(extra=True)
        self.assertFalse(self.calls)

    def test_unapproved_or_mismatched_receipt_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError,'APPROVAL_REQUIRED'):
            self.execute(receipt_update={'approved':False})
        (self.inputs/'session_receipt.json').unlink()
        with self.assertRaisesRegex(AssertionError,'binding mismatch'):
            self.execute(receipt_update={'private_archive_sha256':'0'*64})
        self.assertFalse(self.calls)

    def test_extracted_members_remain_hash_checked(self) -> None:
        resource=self.root/'extracted';resource.mkdir()
        file=resource/'member';file.write_bytes(self.data)
        manifest={'files':{'member':{'bytes':len(self.data),'sha256':self.digest}}}
        portable.verify_tree(resource,manifest)
        file.write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError,'PACKAGED_INPUT_CHANGED'):
            portable.verify_tree(resource,manifest)


if __name__=='__main__':
    unittest.main()
