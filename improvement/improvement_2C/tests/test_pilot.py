"""Focused leakage, fold isolation, policy, feature and statistical tests."""
from __future__ import annotations
import copy
import inspect
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pilot_core import *
from evaluate_pilot import holm,category


def synthetic_pool() -> list[dict[str,str]]:
    """Generate a small complete pre-reranking pool with known source scores."""
    return [dict(query_id='q',doc_id=str(i),bm25_rank=str(i),bm25_score=str(101-i),
        dense_rank=str(101-i),dense_score=str(i),rrf_rank=str(i),rrf_score=str(1/i),
        rank_displacement=str(abs(2*i-101)),local_rrf_margin=str(1/i-1/(i+1)) if i<100 else '') for i in range(1,101)]


class PilotTests(unittest.TestCase):
    def test_query_grouping_and_reproducibility(self) -> None:
        ids=[str(i) for i in range(647)]; folds=group_folds(ids)
        self.assertEqual(folds,group_folds(list(reversed(ids))))
        self.assertEqual(sorted([sum(v==f for v in folds.values()) for f in range(5)]),[129,129,129,130,130])
        for f in range(5):
            self.assertFalse({q for q in ids if folds[q]==f}&{q for q in ids if folds[q]!=f})

    def test_preprocessor_fit_only_training_and_missing(self) -> None:
        train=np.asarray([[0.,np.nan],[2.,np.nan]])
        pre=FoldPreprocessor(scale=True).fit(train)
        state=copy.deepcopy(pre.state())
        held=pre.transform(np.asarray([[100.,7.],[np.nan,np.nan]]))
        self.assertEqual(pre.state(),state)
        self.assertEqual(pre.median.tolist(),[1.,0.])
        self.assertTrue(np.isfinite(held).all())
        self.assertEqual(held[0,0],99.)
        self.assertEqual(held[1,0],0.)

    def test_features_ignore_outcomes_ids_and_query_local_percentiles(self) -> None:
        p=synthetic_pool(); context={f:'0.5' for f in CONFIG['pool_features']}
        X=query_features(p,context)
        self.assertEqual(X.shape,(80,23))
        self.assertAlmostEqual(X[0,FULL.index('dense_score_pool_percentile')],.205)
        self.assertAlmostEqual(X[0,FULL.index('signed_rank_displacement')],-59.)
        poisoned=copy.deepcopy(p)
        for r in poisoned: r.update(ce_score='100000',utility='100',qrels='forbidden',oracle_choice='yes',doc_id='unrelated_'+r['doc_id'])
        Y=query_features(poisoned,context)
        np.testing.assert_equal(X,Y)
        forbidden={'query_id','doc_id','candidate_id','ce_score','utility','qrels','oracle_choice'}
        self.assertFalse(set(FULL)&forbidden)

    def test_missing_scores_and_percentiles_remain_missing(self) -> None:
        p=synthetic_pool(); context={f:'0.5' for f in CONFIG['pool_features']}
        p[20]['bm25_score']='';p[20]['bm25_rank']='';p[20]['rank_displacement']=''
        X=query_features(p,context)
        for f in ('bm25_score','bm25_rank','rank_displacement','signed_rank_displacement','bm25_score_pool_percentile','bm25_score_pool_z'):
            self.assertTrue(np.isnan(X[0,FULL.index(f)]))
        self.assertTrue(np.isnan(X[-1,FULL.index('local_rrf_margin')]))

    def test_selector_strict_threshold_ties_and_no_supervision_arguments(self) -> None:
        ids=[str(i) for i in range(21,101)]; ranks=list(range(21,101))
        self.assertIsNone(choose_candidate(ids,ranks,np.zeros(80)))
        self.assertIsNone(choose_candidate(ids,ranks,-np.ones(80)))
        pred=np.zeros(80);pred[5]=pred[7]=.01
        self.assertEqual(choose_candidate(ids,ranks,pred),'26')
        pred=np.zeros(80);pred[79]=1e-15
        self.assertEqual(choose_candidate(ids,ranks,pred),'100')
        self.assertEqual(list(inspect.signature(choose_candidate).parameters),['candidate_ids','ranks','predictions'])

    def test_invalid_predictions_and_budget_preservation(self) -> None:
        p=synthetic_pool(); original=copy.deepcopy(p)
        for selected in ('21','100',None):
            subset=logical_subset(p,selected)
            self.assertEqual(len(subset),20);self.assertEqual(len({r['doc_id'] for r in subset}),20)
            self.assertEqual(subset[:19],p[:19])
        self.assertEqual(p,original)
        with self.assertRaises(ValueError): logical_subset(p,'19')
        with self.assertRaises(ValueError): choose_candidate([str(i) for i in range(80)],list(range(21,101)),np.full(80,np.nan))

    def test_holm_registered_family(self) -> None:
        np.testing.assert_allclose(holm([.01,.03]),[.02,.03])
        np.testing.assert_allclose(holm([.03,.01]),[.03,.02])
        self.assertEqual(holm([1.,1.]),[1.,1.])

    def test_frozen_decision_categories(self) -> None:
        self.assertEqual(category(.01,.006,.02,.01),'MEANINGFUL_POSITIVE_IMPROVEMENT')
        self.assertEqual(category(.003,.001,.004,.01),'POSITIVE_BUT_PRACTICALLY_SMALL')
        self.assertEqual(category(.006,.001,.01,.01),'POSITIVE_PRACTICAL_MAGNITUDE_UNCERTAIN')
        self.assertEqual(category(-.003,-.006,-.001,.01),'NEGATIVE_RESULT')
        self.assertEqual(category(.01,.006,.02,.06),'INCONCLUSIVE_EVIDENCE')

    def test_identical_tree_settings_and_feature_ablation(self) -> None:
        import lightgbm as lgb
        self.assertEqual(lgb.__version__,'4.6.0')
        self.assertEqual(SCHEMAS['M0'],['rrf_rank'])
        self.assertEqual(SCHEMAS['M2'],CANDIDATE)
        self.assertEqual(SCHEMAS['M1'],SCHEMAS['M3'])
        self.assertTrue(set(SCHEMAS['M2'])<set(SCHEMAS['M3']))
        models=[lgb.LGBMRegressor(**CONFIG['lightgbm']) for _ in range(3)]
        self.assertEqual(models[0].get_params(),models[1].get_params())
        self.assertEqual(models[1].get_params(),models[2].get_params())

if __name__=='__main__': unittest.main()
