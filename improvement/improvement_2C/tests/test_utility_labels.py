"""Focused synthetic tests; no real artifacts, TEST access or model loading."""
from __future__ import annotations
import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from common import historical,metrics,signed,swapped_subset,top10,utility_rows,validate_pool
from build_utility_labels import validate_labels


def pool() -> list[dict]:
    """Make a complete synthetic RRF pool with deterministic CE scores."""
    return [dict(doc_id=str(i),rrf_rank=i,ce_score=-float(i)) for i in range(1,101)]


class UtilityTests(unittest.TestCase):
    def test_positive_negative_zero_and_independent_swaps(self) -> None:
        p=pool()
        p[19]['ce_score']=50.0
        p[20]['ce_score']=100.0
        original=copy.deepcopy(p)
        positive,_=utility_rows('q','TRAIN',p,{'21':1.0})
        self.assertGreater(positive[0]['utility'],0)
        self.assertEqual(positive[1]['utility'],0)
        negative,_=utility_rows('q','TRAIN',p,{'20':1.0})
        self.assertLess(negative[0]['utility'],0)
        zero,_=utility_rows('q','TRAIN',p,{'99':1.0})
        self.assertEqual(zero[1]['utility'],0)
        self.assertEqual(p,original)
        self.assertEqual(len(positive),80)
        validate_labels(positive,{'q':p},{'q'})
        for row in positive:
            candidate=p[row['original_rrf_rank']-1]
            self.assertEqual(len(swapped_subset(p,candidate)),20)
            expected=metrics.ndcg_at_k(top10(original[:19]+[candidate]),{'21':1.0},10)
            self.assertEqual(row['swapped_ndcg_at_10'],expected)

    def test_ties_reuse_original_rrf_order_and_docid(self) -> None:
        p=pool()
        for r in p: r['ce_score']=0
        labels,_=utility_rows('q','TRAIN',p,{'1':1.0})
        self.assertTrue(all(r['utility']==0 for r in labels))
        self.assertEqual(top10(p[:20]),[str(i) for i in range(1,11)])
        tied=[dict(doc_id='b',ce_score=0,rrf_rank=1),dict(doc_id='a',ce_score=0,rrf_rank=1)]
        self.assertEqual(historical.ce_sort_pool(tied)[0]['doc_id'],'a')

    def test_missing_nonfinite_and_duplicate_scores_or_ids(self) -> None:
        p=pool(); del p[20]['ce_score']
        with self.assertRaises(KeyError): validate_pool(p)
        for value in (float('nan'),float('inf')):
            p=pool(); p[20]['ce_score']=value
            with self.assertRaises(ValueError): validate_pool(p)
        p=pool(); p[20]['doc_id']=p[0]['doc_id']
        with self.assertRaises(ValueError): validate_pool(p)

    def test_invalid_candidate_mapping(self) -> None:
        p=pool(); p[20]['rrf_rank']=22
        with self.assertRaises(ValueError): validate_pool(p)
        p=pool()
        with self.assertRaises(ValueError): swapped_subset(p,p[19])
        with self.assertRaises(ValueError): swapped_subset(p,dict(doc_id='wrong',rrf_rank=21,ce_score=0))
        labels,_=utility_rows('q','TRAIN',p,{'21':1.0})
        labels[-1]['candidate_id']=labels[0]['candidate_id']
        with self.assertRaises(ValueError): validate_labels(labels,{'q':p},{'q'})

    def test_linear_gain_zero_qrels_and_status(self) -> None:
        self.assertAlmostEqual(metrics.ndcg_at_k(['a','b'],{'a':1.,'b':2.},2),
                               (1+2/__import__('math').log2(3))/(2+1/__import__('math').log2(3)))
        labels,_=utility_rows('q','TRAIN',pool(),{})
        self.assertTrue(all(r['candidate_judgment_status']=='UNJUDGED' and r['utility']==0 for r in labels))
        self.assertEqual(signed(1e-13),'zero')
        labels,_=utility_rows('q','TRAIN',pool(),{'21':0.})
        self.assertEqual(labels[0]['candidate_judgment_status'],'NON_RELEVANT')

if __name__=='__main__': unittest.main()
