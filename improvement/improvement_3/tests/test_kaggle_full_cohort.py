"""Synthetic full-cohort orchestration tests: no real queries, models or qrels."""
from __future__ import annotations

from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ..kaggle import full_cohort as full
from ..kaggle.portable import raw,read,sha,write
from ..evaluation.final_protocol import arms,configuration


class FullCohortTests(unittest.TestCase):
    """Exercise the changed controller only; original research decisions are fixtures."""

    def setUp(self) -> None:
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.package=self.root/'package';self.checkpoint=self.root/'checkpoint'
        write(self.package/'resources/registration.json',{})
        self.manifest=dict(protocol_sha256='p'*64,amendment_sha256='a'*64,cohort_manifest_sha256='c'*64,
            source_identity='s'*64,environment={},files={'resources/registration.json':dict(
                sha256=sha(self.package/'resources/registration.json'),bytes=(self.package/'resources/registration.json').stat().st_size)})
        write(self.package/'input_manifest.json',self.manifest)
        self.cases=[dict(query_id=f'fixture-{i:03d}',query='independently authored synthetic query') for i in range(300)]
        self.env={'synthetic_only':True}
        self.identity=dict(input_manifest_sha256=hashlib.sha256(raw(self.manifest)).hexdigest(),
            **{k:self.manifest[k] for k in ('protocol_sha256','amendment_sha256','cohort_manifest_sha256','source_identity')},
            cases_sha256='e'*64,environment=self.env)
        write(self.checkpoint/'checkpoint_identity.json',self.identity)
        self.original_arms=arms(configuration());self.dispatched=[]
        for index in range(3):self.populate(index)
        self.private=self.root/'private.bin';self.private.write_bytes(b'authored archive placeholder')
        now=datetime.now(timezone.utc)
        self.receipt=dict(approved=True,owner='synthetic owner',approved_at=now.isoformat(),expires_at=(now+timedelta(days=1)).isoformat(),
            action='gpu_full_cohort',controller_version=full.VERSION,platform='kaggle',dataset='scifact',split='TEST',
            protocol_approved=True,platform_amendment_approved=True,full_cohort_execution_approved=True,
            kaggle_gpu_execution_authorized=True,frozen_test_release=True,private_dataset=True,private_notebook=True,
            internet_disabled=True,free_gpu_only=True,free_quota_confirmed=True,external_generation=False,
            fiqa_authorized=False,local_qrels_evaluation_authorized=False,modal_deployment_authorized=False,
            full_cohort_size=300,baseline_completed_trials=900,maximum_new_measured_trials=8100,
            batch_indices=list(range(3,30)),max_session_seconds=10800,cumulative_runtime_limit_seconds=10800,
            controller_sha256=sha(Path(full.__file__)),private_archive_sha256=sha(self.private),
            cases_sha256='e'*64,baseline_ledger_sha256={f'batch-{i:02d}/trials.jsonl':sha(self.checkpoint/f'batch-{i:02d}/trials.jsonl') for i in range(3)},
            input_manifest_sha256=hashlib.sha256(raw(self.manifest)).hexdigest(),
            **{k:self.manifest[k] for k in ('protocol_sha256','amendment_sha256','cohort_manifest_sha256','source_identity')})
        self.receipt_path=self.root/'receipt.json';write(self.receipt_path,self.receipt)

    def populate(self,index: int,limit: int=300) -> list:
        """Write authored unique trial events as the unchanged runner would persist."""
        directory=self.checkpoint/f'batch-{index:02d}'
        if not directory.exists():
            write(directory/'manifest.json',dict(platform='kaggle',checkpoint_identity_sha256=hashlib.sha256(raw(self.identity)).hexdigest(),
                protocol_sha256=self.manifest['protocol_sha256'],source_sha256=self.manifest['source_identity'],
                resource_sha256=self.manifest['files']['resources/registration.json']['sha256'],dataset='scifact',split='TEST',seconds=1200))
        ledger=directory/'trials.jsonl'
        existing={json.loads(s)['key'] for s in ledger.read_text().splitlines() if json.loads(s)['state']=='completed'} if ledger.exists() else set()
        rows=[];new=0
        with ledger.open('a') as f:
            for c in self.cases[index*10:(index+1)*10]:
                for cache in ('cold','warm'):
                    for arm in self.original_arms:
                        key=f"{c['query_id']}:{cache}:{arm['id']}"
                        row=dict(query_id=c['query_id'],cache=cache,arm=arm['id'],cap=arm['cap'],dataset='scifact',split='TEST',
                            generation_calls=0,status='abstained')
                        if key not in existing and new<limit:
                            self.dispatched.append(key);new+=1
                            f.write(json.dumps(dict(state='started',key=key))+'\n')
                            f.write(json.dumps(dict(state='completed',key=key,trial=row))+'\n')
                            existing.add(key)
                        if key in existing:rows.append(SimpleNamespace(**row))
        return rows

    def execute(self,partial: bool=False,output: str='output.zip') -> dict:
        """Simulate platform/model ownership without performing inference."""
        calls={}
        def dispatch(cases,worker,directory,identity,remaining):
            index=int(directory.name.split('-')[1]);calls[index]=calls.get(index,0)+1
            return self.populate(index,100 if partial and index==3 and calls[index]==1 else 300)
        with patch.object(full.runtime,'offline'),patch.object(full.runtime,'private_cases',return_value=self.cases),\
             patch.object(full.runtime,'environment',return_value=self.env),\
             patch.object(full.runtime,'resource',return_value=(object(),object(),object())) as resources,\
             patch.object(full,'worker_for',return_value=object()),patch.object(full,'dispatch',side_effect=dispatch),\
             patch.object(full,'measurements',return_value={}):
            result=full.run(self.package,self.private,self.receipt_path,self.checkpoint,self.root/output)
            result['model_initializations']=resources.call_count
        return result

    def test_full_authorization_has_no_three_batch_limit(self) -> None:
        full.authorize(self.receipt,self.manifest)
        for change in ({'free_gpu_only':False},{'batch_indices':[0,1,2]},{'external_generation':True},
            {'controller_sha256':'0'*64},{'approved':False}):
            with self.assertRaisesRegex(ValueError,'AUTHORIZATION_REQUIRED'):
                full.authorize(self.receipt|change,self.manifest)

    def test_one_run_completes_remaining_without_repeating_baseline(self) -> None:
        self.dispatched.clear();baseline=dict(self.receipt['baseline_ledger_sha256'])
        result=self.execute()
        self.assertEqual(result['status'],'COHORT_COMPLETE');self.assertEqual(result['model_initializations'],1)
        self.assertEqual(len(self.dispatched),8100);self.assertEqual(len(set(self.dispatched)),8100)
        self.assertEqual(len(full.ledger_state(self.checkpoint,self.cases,self.manifest)[0]),9000)
        for name,digest in baseline.items():self.assertEqual(sha(self.checkpoint/name),digest)

    def test_clean_partial_batch_continues_without_redispatch(self) -> None:
        self.dispatched.clear();result=self.execute(partial=True)
        self.assertEqual(result['status'],'COHORT_COMPLETE')
        self.assertEqual(len(self.dispatched),len(set(self.dispatched)))
        self.assertEqual(len(self.dispatched),8100)

    def test_already_complete_never_initializes_models(self) -> None:
        for i in range(3,30):self.populate(i)
        self.dispatched.clear();result=self.execute()
        self.assertEqual(result['status'],'COHORT_ALREADY_COMPLETE')
        self.assertEqual(result['model_initializations'],0);self.assertFalse(self.dispatched)

    def test_unknown_dispatch_remains_blocked(self) -> None:
        self.populate(3,0)
        with (self.checkpoint/'batch-03/trials.jsonl').open('a') as f:
            f.write(json.dumps(dict(state='started',key='fixture-030:cold:S0-10'))+'\n')
        with self.assertRaisesRegex(ValueError,'UNCERTAIN_DISPATCH'):
            self.execute()

    def test_existing_lock_and_changed_baseline_are_not_reset(self) -> None:
        (self.checkpoint/'owner.lock').write_text('preserve')
        with self.assertRaisesRegex(ValueError,'OWNER_LOCK'):
            self.execute()
        self.assertEqual((self.checkpoint/'owner.lock').read_text(),'preserve')
        with (self.checkpoint/'batch-00/trials.jsonl').open('a') as f:f.write('\n')
        with self.assertRaisesRegex(ValueError,'BASELINE_CHANGED'):
            full.check_baseline(self.checkpoint,self.receipt)

    def test_unfinished_session_is_not_retried(self) -> None:
        write(self.checkpoint/('session-'+'f'*64+'.started.json'),{})
        with self.assertRaisesRegex(ValueError,'UNCERTAIN_SESSION'):
            self.execute()

    def test_cumulative_campaign_time_is_bounded(self) -> None:
        prefix=self.checkpoint/('session-'+'f'*64)
        write(Path(str(prefix)+'.started.json'),{})
        write(Path(str(prefix)+'.completed.json'),dict(full_cohort_receipt_sha256=sha(self.receipt_path),elapsed_seconds=10800))
        with self.assertRaisesRegex(ValueError,'RUNTIME_RESERVATION_EXHAUSTED'):
            self.execute()

    def test_binary_restore_preserves_exact_completed_ledgers(self) -> None:
        output=self.root/'initial.bin';full.runtime.export(self.checkpoint,output)
        self.receipt['resume_archive_sha256']=sha(output)
        restored=self.root/'restored'
        full.restore(output,output.with_suffix('.sha256.json'),restored,self.receipt,self.manifest,sha(self.receipt_path))
        for name,digest in self.receipt['baseline_ledger_sha256'].items():
            self.assertEqual(sha(restored/name),digest)

    def test_interrupt_between_committed_trials_is_cleanly_resumable(self) -> None:
        with patch.object(full.runtime,'offline'),patch.object(full.runtime,'private_cases',return_value=self.cases),\
             patch.object(full.runtime,'environment',return_value=self.env),\
             patch.object(full.runtime,'resource',return_value=(object(),object(),object())),\
             patch.object(full,'worker_for',return_value=object()),patch.object(full,'dispatch',side_effect=KeyboardInterrupt):
            result=full.run(self.package,self.private,self.receipt_path,self.checkpoint,self.root/'interrupted.zip')
        self.assertEqual(result['status'],'CLEAN_INTERRUPTED_CHECKPOINT')
        self.assertFalse((self.checkpoint/'owner.lock').exists())
        result=self.execute(output='resumed.zip')
        self.assertEqual(result['status'],'COHORT_COMPLETE')


if __name__=='__main__':unittest.main()
