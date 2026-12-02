from __future__ import annotations

import math
import unittest

import numpy as np

from improvement.improvement_2.scripts.shared_helpers import (
    FEATURE_COLUMNS, adjust_p_values, assess_cost_target, paired_bootstrap,
    validate_feature_columns, validate_join_cardinality, validate_rows,
    validate_synthetic_output,
)


def query(qid="SYNTH-Q1", split="TRAIN", label="Easy", mstar=10, synthetic=True):
    return {"query_id": qid, "split": split, "label": label, "M_star": mstar,
            **{name: 0.2 for name in FEATURE_COLUMNS}, "is_synthetic": synthetic}


class SharedHelpersTests(unittest.TestCase):
    def test_exact_schema_and_leakage_rejected(self):
        validate_feature_columns(FEATURE_COLUMNS)
        for invalid in (FEATURE_COLUMNS[:-1], tuple(reversed(FEATURE_COLUMNS)), (*FEATURE_COLUMNS, "label")):
            with self.assertRaises(ValueError): validate_feature_columns(invalid)

    def test_query_identity_domain_and_label_consistency(self):
        validate_rows([query()])
        for rows in ([query(split="TEST")], [query(label="Hard")], [query(), query()], [query(synthetic=True), query("SYNTH-Q2", synthetic=False)]):
            with self.assertRaises(ValueError): validate_rows(rows)

    def test_oof_provenance_and_composite_key(self):
        base = {"query_id":"SYNTH-Q1", "oof_config":"full", "oof_target":"Hard", "p_hard_oof":.3,
                "n_oof_predictions":10, "aggregation_method":"pooled_mean", "oof_verified":False,
                "unverified_reason":"fixture", "fold_id":None, "repeat_id":None, "is_synthetic":True}
        validate_rows([base], "oof_predictions")
        with self.assertRaises(ValueError): validate_rows([{**base, "unverified_reason":""}], "oof_predictions")
        with self.assertRaises(ValueError): validate_rows([base, base], "oof_predictions")
        with self.assertRaises(ValueError): validate_rows([{**base, "fold_id":1}], "oof_predictions")
        with self.assertRaises(ValueError): validate_rows([{**base, "p_hard_oof":1.2}], "oof_predictions")

    def test_join_requires_selection_and_prevents_multiplication(self):
        left = [query()]
        right = [{"query_id":"SYNTH-Q1", "config":"a", "p":.2}, {"query_id":"SYNTH-Q1", "config":"b", "p":.3}]
        with self.assertRaises(ValueError): validate_join_cardinality(left, right, {}, ("query_id", "config"))
        joined = validate_join_cardinality(left, right, {"config":"a"}, ("query_id", "config"))
        self.assertEqual(len(joined), 1)
        with self.assertRaises(ValueError): validate_join_cardinality(left, right, {}, ("query_id",))

    def test_safety_guard(self):
        project = __import__("pathlib").Path(__file__).resolve().parents[1]
        validate_synthetic_output([query()], project / "tests" / "output" / "out.csv")
        validate_synthetic_output([query()], project / "tests" / "out.csv")
        # Windows-style separators and absolute paths resolve to the same test root.
        win_style = str(project) + r"\tests\output\nested\out.csv"
        validate_synthetic_output([query()], win_style)
        for forbidden in (
            project / "results" / "out.csv",
            project / "audit" / "out.csv",
            project.parent.parent / "root-output.csv",
            project.parent / "unrelated" / "tests" / "output.csv",
        ):
            with self.subTest(path=str(forbidden)), self.assertRaises(ValueError):
                validate_synthetic_output([query()], forbidden)
        with self.assertRaises(ValueError): validate_synthetic_output([query(), query("SYNTH-Q2", synthetic=False)], "tests/output.csv")

    def test_paired_bootstrap_alignment_pairing_seed_and_ci_explicit(self):
        stat = lambda a,b: float(np.mean(a-b))
        args = ( ["q1","q2","q3"], [1,2,3], ["q3","q1","q2"], [1,0,1], stat )
        one = paired_bootstrap(*args, n_resamples=100, seed=7)
        two = paired_bootstrap(*args, n_resamples=100, seed=7)
        other = paired_bootstrap(*args, n_resamples=100, seed=8)
        self.assertAlmostEqual(one.point_estimate, 4.0 / 3.0)
        self.assertEqual(one.confidence_interval_status, "NOT_CONFIGURED")
        self.assertEqual(len(one.distribution), 100)
        np.testing.assert_array_equal(one.distribution, two.distribution)
        self.assertFalse(np.array_equal(one.distribution, other.distribution))
        self.assertIsNotNone(paired_bootstrap(*args, n_resamples=100, seed=7, ci_method="percentile").confidence_interval)
        with self.assertRaises(ValueError): paired_bootstrap(["q1","q1"], [1,2], ["q1","q2"], [1,2], stat, n_resamples=2, seed=1)
        with self.assertRaises(ValueError): paired_bootstrap(["q1"], [1], ["q2"], [2], stat, n_resamples=2, seed=1)
        with self.assertRaises(ValueError): paired_bootstrap(["q1"], [math.nan], ["q1"], [2], stat, n_resamples=2, seed=1)
        self.assertEqual(len(paired_bootstrap(["q1","q2"], [1,math.nan], ["q1","q2"], [2,3], stat, n_resamples=2, seed=1, missing_policy="drop_pairwise").query_ids), 1)

    def test_holm_bh_mapping_and_validation(self):
        ids = ["h1","h2","h3"]
        holm = adjust_p_values(ids, [.01,.04,.03], method="holm")
        bh = adjust_p_values(ids, [.01,.04,.03], method="bh")
        self.assertEqual([r["test_id"] for r in holm], ids)
        self.assertEqual([r["p_value"] for r in bh], [.01,.04,.03])
        self.assertAlmostEqual(holm[0]["adjusted_p_value"], .03)
        self.assertAlmostEqual(bh[0]["adjusted_p_value"], .03)
        self.assertEqual(adjust_p_values(["zero","one"], [0,1], method="bh")[0]["adjusted_p_value"], 0)
        for values in ([float("nan")], [-.1], [1.1]):
            with self.assertRaises(ValueError): adjust_p_values(["x"], values, method="holm")
        with self.assertRaises(ValueError): adjust_p_values(["x"], [.1], method="choose_for_me")

    def test_cost_target_stays_separate_from_quality(self):
        out = assess_cost_target("policy-A", ["q1","q2"], [10,20], target_mean_k=11)
        self.assertEqual(out["actual_mean_k"], 15)
        self.assertEqual(out["absolute_deviation"], 4)
        self.assertEqual(out["target_status"], "NOT_ASSESSED")
        self.assertEqual(assess_cost_target("policy-A", ["q1","q2"], [10,20], target_mean_k=11, tolerance=4)["target_status"], "MATCH")
        with self.assertRaises(ValueError): assess_cost_target("p", ["q"], [15], target_mean_k=11)
        with self.assertRaises(ValueError): assess_cost_target("p", ["q"], [10], target_mean_k=11, tolerance=-1)

    def test_operating_point_contract(self):
        row = {"query_id":"SYNTH-Q1", "policy_id":"p", "operating_point":"OP1", "target_mean_k":11, "actual_k":10, "is_synthetic":True}
        validate_rows([row], "operating_point_predictions")
        with self.assertRaises(ValueError): validate_rows([{**row, "target_mean_k":12}], "operating_point_predictions")


if __name__ == "__main__":
    unittest.main()
