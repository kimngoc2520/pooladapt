"""Focused tests for weighting, unchanged targets/folds/preprocessing and policy."""
import copy
import inspect
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from weighted_pilot import *

class WeightedTests(unittest.TestCase):
    def test_weight_signs_and_original_tolerance(self) -> None:
        y=np.asarray([0.,1e-12,-1e-12,1.01e-12,-1.01e-12,.4,-.3]);before=y.copy()
        np.testing.assert_equal(sample_weights(y),[1,1,1,5,5,5,5])
        np.testing.assert_equal(y,before)
        with self.assertRaises(ValueError):sample_weights(np.asarray([float('nan')]))

    def test_objective_receives_every_sample_and_unchanged_targets(self) -> None:
        class Spy:
            def fit(self,X,y,**kwargs):self.X=X;self.y=y;self.kwargs=kwargs
        X=np.arange(12).reshape(4,3);y=np.asarray([0.,.2,-.3,0.]);spy=weighted_fit(Spy(),X,y)
        self.assertIs(spy.X,X);self.assertIs(spy.y,y)
        self.assertEqual(set(spy.kwargs),{'sample_weight'})
        np.testing.assert_equal(spy.kwargs['sample_weight'],[1,5,5,1])

    def test_preprocessing_is_unweighted_and_fold_local(self) -> None:
        X=np.asarray([[0.,np.nan],[2.,4.],[20.,8.]])
        a=FoldPreprocessor(scale=False,indicators=True).fit(X)
        b=FoldPreprocessor(scale=False,indicators=True).fit(X)
        sample_weights(np.asarray([0.,10.,-10.]))
        self.assertEqual(a.state(),b.state());self.assertEqual(a.median.tolist(),[2.,6.])
        state=copy.deepcopy(a.state());a.transform(np.asarray([[999.,999.]]));self.assertEqual(a.state(),state)

    def test_exact_original_folds_and_group_boundaries(self) -> None:
        folds=group_folds(train_ids());old={r['query_id']:int(r['fold']) for r in read_csv(OUT/'2c_3/fold_assignments.csv')}
        self.assertEqual(folds,old);self.assertEqual(len(folds),647)
        for f in range(5):self.assertFalse({q for q,v in folds.items() if v==f}&{q for q,v in folds.items() if v!=f})

    def test_selection_threshold_ties_and_budget_unchanged(self) -> None:
        ids=[str(i) for i in range(21,101)];ranks=list(range(21,101))
        self.assertIsNone(choose_candidate(ids,ranks,np.zeros(80)))
        p=np.zeros(80);p[4]=p[5]=1e-15;self.assertEqual(choose_candidate(ids,ranks,p),'25')
        self.assertEqual(list(inspect.signature(choose_candidate).parameters),['candidate_ids','ranks','predictions'])
        pool=[dict(doc_id=str(i),rrf_rank=i) for i in range(1,101)]
        subset=logical_subset(pool,'25');self.assertEqual(subset[:19],pool[:19]);self.assertEqual(len({r['doc_id'] for r in subset}),20)

    def test_exact_three_test_family_and_practical_rule(self) -> None:
        self.assertEqual(WC['primary_family'],[['W-M3','FixedPrefix20'],['W-M3','M3'],['W-M3','W-M2']])
        np.testing.assert_allclose(holm([.01,.03,.04]),[.03,.06,.06])
        self.assertEqual(WC['delta_min'],CONFIG['delta_min'])
        self.assertEqual(category(.006,.001,.01,.01),'POSITIVE_PRACTICAL_MAGNITUDE_UNCERTAIN')
        self.assertEqual(category(.002,-.002,.008,.5),'INCONCLUSIVE_EVIDENCE')

    def test_only_weighted_two_configs_and_inherited_settings(self) -> None:
        self.assertEqual(MODELS,{'W-M2':'M2','W-M3':'M3'})
        self.assertEqual(len(SCHEMAS['M2']),8);self.assertEqual(len(SCHEMAS['M3']),23)
        self.assertEqual(CONFIG['lightgbm']['n_jobs'],2);self.assertEqual(CONFIG['lightgbm']['random_state'],20261205)
        self.assertEqual(WC['weights'],{'zero':1.,'positive':5.,'negative':5.})
        self.assertEqual(CONFIG['budget_k'],20)

if __name__=='__main__':unittest.main()
