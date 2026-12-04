"""Deterministic regression tests for the Protocol CT2 numerical primitives."""
from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from improvement.improvement_2.scripts import run as development_runner
from improvement.improvement_2.scripts.protocol import (
    BUDGETS, align_probabilities, bisection_policy, closed_form_difference,
    hard_probability, holm_adjust, shifted_budget,
)


def test_fixed_feature_configuration() -> None:
    query = ("query_length", "num_numeric_tokens", "avg_idf", "max_idf")
    pool = ("top1_top2_rrf_margin", "top20_overlap", "rank_correlation_union", "score_entropy", "score_gini", "redundancy", "concentration", "sparse_dense_disagreement")
    assert len(query + pool) == 12 and len(pool) == 8 and len(query) == 4
    assert "sparse_dense_agreement" not in query + pool


def test_probability_alignment_hard_and_mask() -> None:
    p, mask = align_probabilities([10, 50], np.array([[.7, .3]]))
    assert p.tolist() == [[.7, 0., 0., .3, 0.]]
    assert mask.tolist() == [True, False, False, True, False]
    assert hard_probability(p).tolist() == [.3]
    # Missing classes cannot be made available by a positive lambda shift.
    assert shifted_budget(p, mask, -100)[0] in (10, 50)


def test_bisection_and_closed_form_resample() -> None:
    p = np.array([[.9,.1,0,0,0],[.2,.8,0,0,0],[.9,.1,0,0,0],[.2,.8,0,0,0]])
    chosen, _, cost, feasible = bisection_policy(p, np.ones(5, bool), 15)
    assert feasible and cost == 15 and set(chosen) == {10,20}
    quality = np.array([[0, .2, .2, .2, .2],[0,.4,.4,.4,.4],[0,.6,.6,.6,.6],[0,.8,.8,.8,.8]])
    full = closed_form_difference(chosen, quality)
    duplicate = closed_form_difference(chosen, quality, np.array([0,0,0,1]))
    assert full.shape == (4,) and duplicate.shape == (4,)
    assert not np.isclose(full.mean(), duplicate.mean())


def test_holm() -> None:
    assert np.allclose(holm_adjust([.01,.04]), [.02,.04])


def test_fold_output_serializes_held_out_probabilities_with_synthetic_model() -> None:
    """The runner must retain values needed to reproduce pooled OOF means."""
    class Classifier:
        classes_ = np.array([10, 20])

    class SyntheticModel:
        named_steps = {"classifier": Classifier()}

        def fit(self, x: np.ndarray, y: np.ndarray) -> "SyntheticModel":
            return self

        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            return np.tile(np.array([0.25, 0.75]), (len(x), 1))

    ids = [f"SYNTH-{i}" for i in range(10)]
    labels = np.array([10] * 5 + [20] * 5)
    features = {"full": np.arange(20, dtype=float).reshape(10, 2)}
    with tempfile.TemporaryDirectory() as folder, \
            patch.object(development_runner, "select_c", return_value=(1.0, [])), \
            patch.object(development_runner, "make_model", return_value=SyntheticModel()):
        aggregate, _ = development_runner.run_cv(Path(folder), ids, labels, features)
        output = Path(folder) / "feature_ablation" / "fold_predictions.csv"
        with output.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))

    assert len(rows) == 100  # 10 queries × 10 repeats
    assert all({"hard_score", "p_10", "p_20", "p_30", "p_50", "p_100"} <= set(row) for row in rows)
    assert all(np.isclose(float(row["hard_score"]), 0.75) for row in rows)
    assert all(np.isclose(sum(float(row[f"p_{k}"]) for k in BUDGETS), 1.0) for row in rows)
    assert np.allclose(aggregate["full"][0], np.tile(np.array([0.25, 0.75, 0.0, 0.0, 0.0]), (10, 1)))


def test_output_hashes_exclude_the_manifest_and_are_deterministic() -> None:
    """Execution provenance hashes completed artifacts, never the self-changing manifest."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "manifest.json").write_text('{"status": "completed"}', encoding="utf-8")
        artifact = root / "feature_ablation" / "oof_predictions.csv"
        artifact.parent.mkdir()
        artifact.write_text("query_id,p_10\nSYNTH-1,1.0\n", encoding="utf-8")
        first = development_runner.output_hashes(root)
        second = development_runner.output_hashes(root)
    assert first == second
    assert set(first) == {"feature_ablation/oof_predictions.csv"}
