"""FiQA preparation and lifecycle fixtures, with no protected files or real models."""
from __future__ import annotations
from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
from types import SimpleNamespace

from ..kaggle import cohort_campaign as campaign,cohort_checkpoint as transport
from ..kaggle.portable import raw,read,write,sha
from ..kaggle.package import zip_files
from ..kaggle.cohort_results import evaluate,aggregate_compact
from ..tools.prepare_fiqa_kaggle import release,notebook
from ..tools.prepare_scifact_test_metadata import eligibility
from .test_api import resources


class FiqaCampaignTests(unittest.TestCase):
    """Original engine/runner on two authored queries; no real TEST sources."""

    def setUp(self) -> None:
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.package=self.root/'package';self.cohort=self.root/'cohort'
        write(self.package/'resources/registration.json',{})
        self.ids=['fixture-a','fixture-b']
        self.cohort.mkdir();(self.cohort/'eligible_query_ids.json').write_bytes(json.dumps(self.ids,separators=(',',':')).encode())
        qrels=self.root/'data/fiqa/qrels/test.tsv';qrels.parent.mkdir(parents=True)
        qrels.write_text('query-id\tcorpus-id\tscore\nfixture-a\tsynthetic-doc-000\t1\nfixture-b\tsynthetic-doc-000\t1\n')
        source={'data/fiqa/qrels/test.tsv':sha(qrels)}
        write(self.cohort/'cohort_manifest.json',dict(source_sha256=source))
        config=Path(__file__).resolve().parents[1]/'configs/ag5_5_execution.json'
        self.manifest=dict(dataset='fiqa',cohort_count=2,protocol_sha256=sha(config),models={},
            cohort_manifest_sha256=sha(self.cohort/'cohort_manifest.json'),source_identity='s'*64,environment={},
            eligible_ids_sha256=sha(self.cohort/'eligible_query_ids.json'),cohort_sources_sha256=source,
            files={'resources/registration.json':dict(bytes=(self.package/'resources/registration.json').stat().st_size,sha256=sha(self.package/'resources/registration.json'))})
        write(self.package/'input_manifest.json',self.manifest)
        now=datetime.now(timezone.utc)
        self.receipt=dict(approved=True,owner='synthetic fixture owner',approved_at=now.isoformat(),expires_at=(now+timedelta(days=7)).isoformat(),
            action='fiqa_full_cohort',dataset='fiqa',split='TEST',protocol_approved=True,fiqa_authorized=True,cohort_approved=True,
            provenance_limitations_acknowledged=True,private_dataset=True,private_notebook=True,internet_disabled=True,free_gpu_only=True,
            external_generation=False,modal_deployment_authorized=False,private_query_transfer_authorized=True,
            kaggle_gpu_execution_authorized=True,free_quota_confirmed=True,local_qrels_evaluation_authorized=True,
            input_manifest_sha256=sha(self.package/'input_manifest.json'),eligible_query_count=2,
            source_sha256=source,max_session_seconds=42000,cumulative_runtime_limit_seconds=86400,
            **{k:self.manifest[k] for k in ('protocol_sha256','cohort_manifest_sha256','source_identity','eligible_ids_sha256')})
        cases=self.root/'cases.json';write(cases,[dict(query_id=q,query='alpha independently authored fixture') for q in self.ids])
        self.receipt['cases_sha256']=sha(cases)
        self.private=self.root/'queries.bin'
        zip_files(self.private,{'cases.json':cases},dict(input_manifest_sha256=self.receipt['input_manifest_sha256'],
            cohort_manifest_sha256=self.manifest['cohort_manifest_sha256'],cases_sha256=sha(cases)),'private_manifest.json')
        self.receipt['private_archive_sha256']=sha(self.private)
        self.receipt_path=self.root/'receipt.json';write(self.receipt_path,self.receipt)
        write(self.root/'results/improvement_3/ag5/ag5_3b_modal/transfer/cache/fiqa/document_ids.json',[f'synthetic-doc-{i:03d}' for i in range(100)])

    def execute(self,checkpoint: Path,output: Path) -> dict:
        with patch.object(campaign.runtime,'offline'),patch.object(campaign.runtime,'environment',return_value={'gpu':'SYNTHETIC'}),\
            patch.object(campaign,'resource',return_value=(resources(),object(),object())) as owner,\
            patch.object(campaign,'measurements',return_value={}):
            result=campaign.run(self.package,self.private,self.receipt_path,checkpoint,output)
            result['owner_initializations']=owner.call_count
            return result

    def test_one_receipt_and_no_private_transfer_without_approval(self) -> None:
        campaign.authorize(self.receipt,self.manifest,'gpu')
        for k in ('approved','cohort_approved','provenance_limitations_acknowledged','free_gpu_only'):
            with self.assertRaisesRegex(ValueError,'APPROVAL_REQUIRED'):
                campaign.authorize(self.receipt|{k:False},self.manifest,'gpu')
        unapproved=self.root/'unapproved.json';write(unapproved,self.receipt|dict(approved=False))
        with self.assertRaisesRegex(ValueError,'APPROVAL_REQUIRED'):
            release(self.package/'input_manifest.json',unapproved,self.root/'never-created')
        self.assertFalse((self.root/'never-created').exists())

    def test_runtime_sharded_restore_import_and_public_aggregate_safety(self) -> None:
        checkpoint=self.root/'checkpoint';archive=self.root/'result.bin'
        result=self.execute(checkpoint,archive)
        self.assertEqual(result['status'],'COHORT_COMPLETE');self.assertEqual(result['completed_trials'],60)
        self.assertEqual(result['owner_initializations'],1)
        restored,meta=transport.restore(archive,archive.with_suffix('.sha256.json'),self.root/'restored')
        self.assertEqual((restored/'batch-00/trials.jsonl').read_bytes(),(checkpoint/'batch-00/trials.jsonl').read_bytes())
        again=self.execute(restored,self.root/'already-complete.bin')
        self.assertEqual(again['status'],'COHORT_ALREADY_COMPLETE');self.assertEqual(again['owner_initializations'],0)
        with patch('psutil.virtual_memory',return_value=SimpleNamespace(available=2*1024**3)):
            value=evaluate(archive,archive.with_suffix('.sha256.json'),self.package/'input_manifest.json',self.receipt_path,
                self.root/'evaluated',self.cohort,self.root)
        self.assertEqual(value['status'],'COMPLETE')
        candidate=read(self.root/'evaluated/studio_aggregate_candidate.json')
        text=json.dumps(candidate)
        for protected in ('fixture-a','fixture-b','synthetic-doc-','alpha independently'):self.assertNotIn(protected,text)
        self.assertTrue(all(i['provenance']['approval_status']=='pending_owner_review' for i in candidate['items']))
        # Both domains retain the original six/twelve comparison families.
        from ..evaluation.final_protocol import FinalTrial
        compact=[FinalTrial.model_validate_json(line) for line in (self.root/'evaluated/compact_rows.private.jsonl').read_text().splitlines()]
        metrics=read(self.root/'evaluated/quality_records.private.json')
        paired=aggregate_compact(compact+[r.model_copy(update={'dataset':'scifact'}) for r in compact],
            metrics+[dict(r,dataset='scifact') for r in metrics],[])
        self.assertEqual({g['dataset'] for g in paired['groups']},{'fiqa','scifact'})
        self.assertEqual(len(paired['primary_cold_contrasts']),6)
        self.assertEqual(len(paired['exploratory_auto_contrasts']),12)
        self.assertEqual(paired['auto_scientific_acceptance'],'NOT_ACCEPTED_NO_PROMOTION_RULE')

    def test_full_ordered_cohort_and_archive_hash_are_enforced(self) -> None:
        self.assertEqual(len(campaign.private_cases(self.private,self.manifest,self.receipt)),2)
        with self.assertRaisesRegex(ValueError,'SHA256'):
            campaign.private_cases(self.private,self.manifest,self.receipt|dict(private_archive_sha256='0'*64))
        with self.assertRaisesRegex(ValueError,'ORDERED_COHORT'):
            campaign.private_cases(self.private,self.manifest|dict(eligible_ids_sha256='0'*64),self.receipt)

    def test_notebook_is_unexecuted_and_bin_compatible(self) -> None:
        nb=notebook('a'*64,'b'*64)
        code=''.join(''.join(c.get('source',[])) for c in nb['cells'])
        self.assertIn('fiqa_resources.bin',code);self.assertIn('fiqa_private_queries.bin',code)
        for c in nb['cells']:
            if c['cell_type']=='code':compile(''.join(c['source']),'<notebook>','exec');self.assertEqual(c['outputs'],[])

    def test_custodian_positive_eligibility_exclusions_are_predeclared(self) -> None:
        corpus=self.root/'corpus.jsonl';query=self.root/'query.jsonl';rels=self.root/'rels.tsv'
        corpus.write_text('{"_id":"d","text":"authored"}\n');query.write_text('{"_id":"a","text":"authored"}\n{"_id":"b","text":"authored"}\n')
        rels.write_text('query-id\tcorpus-id\tscore\na\td\t1\nb\td\t0\n')
        value=eligibility(corpus,query,rels,['b','a'])
        self.assertEqual(value['eligible_query_ids'],['a']);self.assertEqual(value['excluded_query_count'],1)

    def test_sharded_checkpoint_corruption_fails_before_extract(self) -> None:
        checkpoint=self.root/'minimal-checkpoint'
        write(checkpoint/'checkpoint_identity.json',{'fixture':True})
        write(checkpoint/'batch-00/manifest.json',{'fixture':True})
        (checkpoint/'batch-00/trials.jsonl').write_text('')
        archive=self.root/'checkpoint.bin';transport.export(checkpoint,archive)
        data=bytearray(archive.read_bytes());data[-1]^=1;archive.write_bytes(data)
        with self.assertRaisesRegex(ValueError,'SHA256'):
            transport.restore(archive,archive.with_suffix('.sha256.json'),self.root/'corrupt-restore')

    def test_unfinished_dispatch_remains_unavailable_for_retry(self) -> None:
        checkpoint=self.root/'unknown'
        identity=dict(input_manifest_sha256=self.receipt['input_manifest_sha256'])
        write(checkpoint/'checkpoint_identity.json',identity)
        write(checkpoint/'batch-00/manifest.json',dict(dataset='fiqa',split='TEST',platform='kaggle',source_sha256=self.manifest['source_identity'],
            protocol_sha256=self.manifest['protocol_sha256'],checkpoint_identity_sha256=hashlib.sha256(raw(identity)).hexdigest(),
            resource_sha256=self.manifest['files']['resources/registration.json']['sha256']))
        ledger=checkpoint/'batch-00/trials.jsonl';ledger.write_text(json.dumps(dict(state='started',key='fixture-a:cold:S0-10'))+'\n')
        before=ledger.read_bytes()
        with self.assertRaisesRegex(ValueError,'UNCERTAIN_DISPATCH'):
            campaign.state(checkpoint,self.manifest,self.ids)
        self.assertEqual(ledger.read_bytes(),before)

    def test_approved_sealing_uses_only_full_frozen_fixture_cohort(self) -> None:
        from ..tools import prepare_fiqa_kaggle as tool
        import shutil
        query=self.root/'data/fiqa/queries.jsonl';query.parent.mkdir(parents=True,exist_ok=True)
        query.write_text(''.join(json.dumps(dict(_id=q,text='exact authored fixture '+q))+'\n' for q in self.ids+['not-eligible-dev']))
        sources=dict(self.manifest['cohort_sources_sha256'],**{'data/fiqa/queries.jsonl':sha(query)})
        fixture_base=self.root/'fiqa-preparation';cohort=fixture_base/'cohort_v1';cohort.mkdir(parents=True)
        shutil.copyfile(self.cohort/'eligible_query_ids.json',cohort/'eligible_query_ids.json')
        write(cohort/'cohort_manifest.json',dict(source_sha256=sources))
        manifest=dict(self.manifest,cohort_sources_sha256=sources,cohort_manifest_sha256=sha(cohort/'cohort_manifest.json'))
        manifest_path=self.root/'export-manifest.json';write(manifest_path,manifest)
        receipt=dict(self.receipt,source_sha256=sources,cohort_manifest_sha256=manifest['cohort_manifest_sha256'],input_manifest_sha256=sha(manifest_path))
        approved=self.root/'export-receipt.json';write(approved,receipt)
        with patch.object(tool,'ROOT',self.root),patch.object(tool,'BASE',fixture_base):
            result=tool.release(manifest_path,approved,self.root/'sealed')
        self.assertEqual(result['query_count'],2)
        sealed=read(self.root/'sealed/fiqa_receipt.json')
        cases=campaign.private_cases(self.root/'sealed/fiqa_private_queries.bin',manifest,sealed)
        self.assertEqual([c['query_id'] for c in cases],self.ids)
        self.assertEqual(cases[0]['query'],'exact authored fixture fixture-a')


if __name__=='__main__':unittest.main()
