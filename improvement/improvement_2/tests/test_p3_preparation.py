"""Synthetic unit tests for P3 canonicalization helpers; no research data used."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from improvement.improvement_2.scripts.run_p3_preparation import (compute_mstar_source_rule,
    compute_mstar_with_tolerance, dump_csv, unique_index, verify_pooled_means)
from improvement.improvement_2.scripts.shared_helpers import FEATURE_COLUMNS, validate_rows
from src.analysis.oracle_mstar import BUDGETS, compute_mstar_labels


def synthetic_query(query_id: str = "SYNTH-Q1", split: str = "TRAIN") -> dict:
    """Return one clearly synthetic query-level record."""
    return {"query_id": query_id, "split": split, "label": "Easy", "M_star": 10,
            **{name: 0.5 for name in FEATURE_COLUMNS}, "is_synthetic": True}


class P3PreparationTests(unittest.TestCase):
    def test_duplicate_query_ids_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            unique_index([{"query_id": "SYNTH-Q1"}, {"query_id": "SYNTH-Q1"}], "query_id", "fixture")

    def test_development_query_schema_and_test_exclusion(self) -> None:
        validate_rows([synthetic_query()], "query_level")
        with self.assertRaisesRegex(ValueError, "TEST"):
            validate_rows([synthetic_query(split="TEST")], "query_level")

    def test_oracle_selects_smallest_k_meeting_threshold(self) -> None:
        qrels = {"SYNTH-Q1": {"relevant": 1}}
        rankings = {10: {"SYNTH-Q1": ["irrelevant"]},
                    20: {"SYNTH-Q1": ["relevant"]},
                    30: {"SYNTH-Q1": ["relevant"]},
                    50: {"SYNTH-Q1": ["relevant"]},
                    100: {"SYNTH-Q1": ["relevant"]}}
        result = compute_mstar_labels(qrels, rankings, {"SYNTH-Q1": ["relevant"]}, 0.99)
        self.assertEqual(tuple(BUDGETS), (10, 20, 30, 50, 100))
        self.assertEqual(result[0]["M_star"], 20)

    def test_oracle_applies_explicit_absolute_tolerance(self) -> None:
        qrels = {"SYNTH-Q1": {"relevant": 1}}
        rankings = {k: {"SYNTH-Q1": ["relevant"]} for k in BUDGETS}
        full = {"SYNTH-Q1": ["relevant"]}
        with patch("improvement.improvement_2.scripts.run_p3_preparation.ndcg_at_k", side_effect=[1.0, 0.99 - 5e-13]):
            self.assertEqual(compute_mstar_with_tolerance(qrels, rankings, full, 0.99, 1e-12)[0]["M_star"], 10)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            compute_mstar_with_tolerance(qrels, rankings, full, 0.99, -1e-12)

    def test_current_oracle_rule_has_no_implicit_tolerance(self) -> None:
        qrels = {"SYNTH-Q1": {"relevant": 1}}
        rankings = {k: {"SYNTH-Q1": ["relevant"]} for k in BUDGETS}
        full = {"SYNTH-Q1": ["relevant"]}
        # Simulate a score just below the boundary: the checked-in rule is direct.
        with patch("improvement.improvement_2.scripts.run_p3_preparation.ndcg_at_k",
                   side_effect=[1.0, 0.99 - 5e-13, 1.0]):
            result = compute_mstar_source_rule(qrels, rankings, full, 0.99)
        self.assertEqual(result[0]["M_star"], 20)

    def test_historical_pooled_values_recompute_exactly(self) -> None:
        columns = ["probability_K_10", "probability_K_20"]
        folds = [{"query_id": "SYNTH-Q1", "configuration": "full", "repeat": str(i),
                  "fold": str(i % 5), columns[0]: "0.25", columns[1]: "0.75"} for i in range(10)]
        pooled = [{"query_id": "SYNTH-Q1", "configuration": "full",
                   columns[0]: "0.25", columns[1]: "0.75"}]
        result = verify_pooled_means(folds, pooled, columns)
        self.assertEqual(result["exact_float_mismatches"], 0)
        self.assertEqual(result["recomputed_values"], 2)
        with self.assertRaisesRegex(ValueError, "duplicate historical fold key"):
            verify_pooled_means(folds + [folds[0]], pooled, columns)

    def test_oof_composite_key_and_unverified_reason(self) -> None:
        row = {"query_id": "SYNTH-Q1", "oof_config": "full", "oof_target": "target_average_K=11",
               "p_hard_oof": 0.4, "n_oof_predictions": 10,
               "aggregation_method": "pooled_mean_over_10_repeat_oof_predictions",
               "oof_verified": False, "unverified_reason": "synthetic fixture only",
               "fold_id": None, "repeat_id": None, "is_synthetic": True}
        validate_rows([row], "oof_predictions")
        with self.assertRaisesRegex(ValueError, "unverified_reason"):
            validate_rows([{**row, "unverified_reason": ""}], "oof_predictions")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_rows([row, row], "oof_predictions")

    def test_canonical_csv_write_is_deterministic_and_keeps_missing_empty(self) -> None:
        rows = [{"query_id": "SYNTH-Q1", "K_pred_op1": None}]
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "one.csv", Path(folder) / "two.csv"
            dump_csv(first, rows, ["query_id", "K_pred_op1"])
            dump_csv(second, rows, ["query_id", "K_pred_op1"])
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with first.open(encoding="utf-8", newline="") as stream:
                parsed = next(csv.DictReader(stream))
            self.assertEqual(parsed, {"query_id": "SYNTH-Q1", "K_pred_op1": ""})


if __name__ == "__main__":
    unittest.main()
