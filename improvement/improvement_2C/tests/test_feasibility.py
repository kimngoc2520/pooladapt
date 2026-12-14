"""Statistical gate boundary and paired-bootstrap sanity checks."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_feasibility import bootstrap,decision_gate

class FeasibilityTests(unittest.TestCase):
    def test_gate_uncertainty_support_and_boundaries(self):
        self.assertEqual(decision_gate(.001,.004,100,647),'NO_GO_INSUFFICIENT_HEADROOM')
        self.assertEqual(decision_gate(.006,.02,33,647),'GO_FOR_BOUNDED_TRAINING_PILOT')
        self.assertEqual(decision_gate(.006,.02,32,647),'REVIEW_INCONCLUSIVE')
        self.assertEqual(decision_gate(.004,.006,100,647),'REVIEW_INCONCLUSIVE')
        self.assertEqual(decision_gate(.005,.006,100,647),'REVIEW_INCONCLUSIVE')
        self.assertEqual(decision_gate(.001,.005,100,647),'REVIEW_INCONCLUSIVE')

    def test_degenerate_paired_bootstrap(self):
        self.assertEqual(bootstrap([0.,0.,0.]),(0.,0.))
        a,b=bootstrap([.02,.02,.02])
        self.assertAlmostEqual(a,.02)
        self.assertAlmostEqual(b,.02)

    def test_bootstrap_is_deterministic_and_query_level(self):
        first=bootstrap([0.,0.,1.])
        self.assertEqual(first,bootstrap([0.,0.,1.]))
        self.assertGreaterEqual(first[0],0.)
        self.assertLessEqual(first[1],1.)

if __name__=='__main__': unittest.main()
