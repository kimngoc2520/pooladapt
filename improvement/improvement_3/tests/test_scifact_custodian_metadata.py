"""Small independent fixtures for the newly authorized metadata procedure."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest
from ..tools.prepare_scifact_test_metadata import eligibility,immutable,MetadataError,canonical,reference_hash


class CustodianMetadataTests(unittest.TestCase):
    """No actual TEST sources, models or network are used by these fixtures."""
    def setUp(self) -> None:
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.corpus=self.root/'corpus.jsonl';self.queries=self.root/'queries.jsonl';self.qrels=self.root/'test.tsv'
        self.corpus.write_text(json.dumps({'_id':'doc','text':'fixture ignored text'})+'\n')
        self.queries.write_text(''.join(json.dumps({'_id':q,'text':'fixture ignored text'})+'\n' for q in ('q1','q2')))
        self.qrels.write_text('query-id\tcorpus-id\tscore\nq1\tdoc\t1\nq2\tdoc\t0\n')

    def tearDown(self) -> None:self.temp.cleanup()

    def test_positive_rule_preserves_original_order_and_explains_exclusions(self) -> None:
        result=eligibility(self.corpus,self.queries,self.qrels,['q2','q1'])
        self.assertEqual(result['eligible_query_ids'],['q1'])
        self.assertEqual(result['exclusions'],[dict(query_id='q2',reason='NO_POSITIVE_RELEVANCE')])
        self.assertEqual(result['qrels_count'],2)
        self.assertNotIn('text',json.dumps(result))

    def test_missing_qrels_halt_instead_of_silent_exclusion(self) -> None:
        self.qrels.write_text('query-id\tcorpus-id\tscore\nq1\tdoc\t1\n')
        with self.assertRaisesRegex(MetadataError,'MISSING_QRELS'):
            eligibility(self.corpus,self.queries,self.qrels,['q1','q2'])

    def test_duplicate_judgments_halt(self) -> None:
        with self.qrels.open('a') as handle:handle.write('q1\tdoc\t1\n')
        with self.assertRaisesRegex(MetadataError,'DUPLICATE_QUERY_DOCUMENT'):
            eligibility(self.corpus,self.queries,self.qrels,['q1','q2'])

    def test_output_is_idempotent_but_cannot_replace_frozen_bytes(self) -> None:
        path=self.root/'ids.json';data=canonical(['q2','q1'])
        immutable(path,data);immutable(path,data)
        self.assertEqual(path.read_bytes(),b'["q2","q1"]')
        with self.assertRaisesRegex(MetadataError,'IMMUTABLE_OUTPUT_CONFLICT'):immutable(path,canonical(['q1']))

    def test_absolute_and_relative_manifest_paths_preserve_exact_identity(self) -> None:
        path=self.root/'data/scifact/queries.jsonl'
        self.assertEqual(reference_hash({str(path):'expected'},'data/scifact/queries.jsonl',self.root),'expected')
        self.assertEqual(reference_hash({'data/scifact/queries.jsonl':'expected'},'data/scifact/queries.jsonl',self.root),'expected')
        with self.assertRaisesRegex(MetadataError,'CONFLICTING_HISTORICAL'):
            reference_hash({str(path):'a','data/scifact/queries.jsonl':'b'},'data/scifact/queries.jsonl',self.root)


if __name__=='__main__':unittest.main()
