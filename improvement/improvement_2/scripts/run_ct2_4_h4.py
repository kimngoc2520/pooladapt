"""Run one explicitly authorized H4 Development-only feasibility pilot.

Uses saved prefix quality, verified Current assignments and identical outer
folds. Never invokes Current training, retrieval, reranking, or TEST inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import unittest
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import sklearn
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from improvement.improvement_2.scripts.protocol import BUDGETS
from improvement.improvement_2.scripts.run import strata
from improvement.improvement_2.scripts.shared_helpers import (
    FEATURE_COLUMNS, assess_cost_target, paired_bootstrap,
)

PACKAGE = "improvement/improvement_2"
CONFIG = f"{PACKAGE}/configs/ct2_4_h4_pilot.yaml"
UPSTREAM = f"{PACKAGE}/configs/statistical_analysis_config.yaml"
CURRENT = "results/runs/a1_development_20261204T075823Z"
OUT = ROOT / "results/ct2_4/h4_pilot"
GATE_C = "results/cost_matched_analysis/approved_gate_c"
SPLITS = {"TRAIN": "data/scifact/splits/train_query_ids.txt",
          "VALIDATION": "data/scifact/splits/validation_query_ids.txt"}


def path(relative: str) -> Path:
    """Resolve an explicit allowed repository input, rejecting held-out paths."""
    result = (ROOT / relative).resolve()
    result.relative_to(ROOT)
    if "test" in relative.lower():
        raise ValueError("Held-out paths are forbidden")
    return result


def hashes(relative: str) -> dict[str, str]:
    """Return raw and explicitly LF-normalized input integrity digests."""
    raw = path(relative).read_bytes()
    return {"raw_sha256": hashlib.sha256(raw).hexdigest(),
            "lf_normalized_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()}


def load_json(relative: str) -> dict[str, Any]:
    """Read a JSON manifest or repository-standard JSON-compatible YAML."""
    return json.loads(path(relative).read_text(encoding="utf-8"))


def load_csv(relative: str) -> list[dict[str, str]]:
    """Read only the named Development CSV."""
    with path(relative).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(name: str, rows: list[dict[str, Any]]) -> None:
    """Create a new pilot CSV, refusing to overwrite any existing output."""
    with (OUT / name).open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def git_state() -> dict[str, Any]:
    """Capture actual branch, revision and tracked/untracked working state."""
    def git(*args: str) -> list[str]:
        return subprocess.run(["git", *args], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.splitlines()
    return {"branch": git("branch", "--show-current")[0], "head": git("rev-parse", "HEAD")[0],
            "status": git("status", "--short", "--untracked-files=all"),
            "tracked_changes": git("diff", "--name-only"),
            "staged_changes": git("diff", "--cached", "--name-only")}


def id_hash(ids: list[str]) -> str:
    """Hash ordered query membership with an unambiguous JSON encoding."""
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def validate_config(config: dict[str, Any], statistics: dict[str, Any]) -> None:
    """Reject departures from the fixed user-approved pilot specification."""
    model, cv, calibration = config["model"], config["cv"], config["calibration"]
    if (model["family"] != "multi_output_ridge" or model["output_budgets"] != [20, 30, 50, 100]
            or model["alpha_grid"] != [.001, .01, .1, 1, 10, 100, 1000]
            or not model["shared_alpha"] or not model["fit_intercept"]
            or model["target_clipping"] or model["monotonicity_constraints"]
            or not model["signed_targets"] or model["gain_k10"] != 0):
        raise ValueError("H4 model specification differs from approval")
    if (model["preprocessing"] != ["training_fold_median_imputation", "training_fold_StandardScaler"]
            or model["incomplete_targets"] != "reject"
            or model["entirely_missing_training_feature"] != "reject"):
        raise ValueError("Preprocessing contract differs")
    if (cv["outer_folds"], cv["outer_repetitions"], cv["inner_folds"]) != (5, 10, 3):
        raise ValueError("CV dimensions differ")
    if cv["outer_shuffle_seeds"] != list(range(10)) or cv["inner_seed"] != "repeat*100+fold":
        raise ValueError("CV seeds differ")
    if cv["stratification_groups"] != [[10], [20, 30], [50, 100]]:
        raise ValueError("Strata differ")
    if (calibration["lambda_bounds"] != [-100, 100] or calibration["iterations"] != 80
            or calibration["objective"] != "cost_only" or not calibration["allow_negative_lambda"]
            or not calibration["require_bracketing"] or calibration["utility_tie_break"] != "smaller_K"
            or calibration["selection_key"] != ["absolute_target_deviation", "mean_k", "abs_lambda", "lambda"]):
        raise ValueError("Calibration contract differs")
    evaluation, feasibility = config["evaluation"], config["feasibility"]
    if (evaluation["delta_imp"] != .005 or feasibility["planning_effect"] != .01
            or feasibility["sensitivity_effects"] != [.0075, .01, .015]):
        raise ValueError("Locked improvement/planning thresholds differ")
    if evaluation["decision_rules"] != {
        "SUCCESS": "L > delta_imp", "BELOW_REQUIREMENT": "U < delta_imp",
        "INCONCLUSIVE": "otherwise, including boundary equality",
        "INVALID/UNAVAILABLE": "Integrity, protocol or cost-matching failure"}:
        raise ValueError("Candidate decision rules differ")
    research, cost = statistics["research"], statistics["cost"]
    for key, value in {"bootstrap_resamples": 10000, "confidence_level": .95,
                       "confidence_interval_method": "percentile", "seed": 20261205,
                       "alpha": .05, "power": .8, "paired_resampling": True}.items():
        if research[key] != value:
            raise ValueError(f"Upstream setting differs: {key}")
    if cost["targets"] != {"OP1": 11, "OP2": 20} or cost["tolerance"] != .1:
        raise ValueError("Operating-point settings differ")
    derived = np.random.SeedSequence(research["seed"]).generate_state(4).tolist()
    if derived != research["seed_derivation"]["derived_states"] or derived[0] != evaluation["bootstrap_stream"]:
        raise ValueError("Bootstrap seed derivation differs")


def gains_from_quality(quality: np.ndarray) -> np.ndarray:
    """Build four signed budget-specific targets without clipping or projection."""
    if quality.ndim != 2 or quality.shape[1] != 5 or not np.isfinite(quality).all():
        raise ValueError("Incomplete/nonfinite fixed-budget outcomes")
    return quality[:, 1:] - quality[:, [0]]


def make_model(alpha: float, model_config: dict[str, Any]) -> Pipeline:
    """Construct a new fold-local imputer, scaler and four-output Ridge."""
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()),
                     ("ridge", Ridge(alpha=alpha, fit_intercept=model_config["fit_intercept"],
                                     solver=model_config["solver"]))])


def fit_checked(model: Pipeline, features: np.ndarray, targets: np.ndarray) -> None:
    """Reject incomplete training data before fitting fold-local preprocessing."""
    if (not len(features) or np.isinf(features).any() or np.isnan(features).all(axis=0).any()
            or not np.isfinite(targets).all() or targets.shape != (len(features), 4)):
        raise ValueError("Entirely missing training feature or incomplete targets")
    model.fit(features, targets)


def smallest_minimum(alphas: list[float], losses: list[float]) -> float:
    """Select smallest alpha on an exact minimum-loss tie."""
    if not np.isfinite(losses).all():
        raise ValueError("Invalid inner-CV losses")
    return min(alpha for alpha, loss in zip(alphas, losses) if loss == min(losses))


def select_budgets(gains: np.ndarray, lam: float) -> np.ndarray:
    """Choose maximum predicted utility; sorted argmax resolves ties to smaller K."""
    if gains.ndim != 2 or gains.shape[1] != 5 or not np.isfinite(gains).all():
        raise ValueError("Invalid gain predictions")
    if np.any(gains[:, 0] != 0):
        raise ValueError("K=10 must have exactly zero predicted gain")
    return BUDGETS[np.argmax(gains - lam * (BUDGETS - 10), axis=1)]


def calibrate(gains: np.ndarray, target: float, config: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Match only predicted workload using fixed bounds, steps and ordered ties."""
    low, high = map(float, config["lambda_bounds"])
    lower_k, upper_k = select_budgets(gains, low), select_budgets(gains, high)
    low_cost, high_cost = float(lower_k.mean()), float(upper_k.mean())
    bracketed = low_cost >= target >= high_cost
    visited: list[tuple[np.ndarray, float, float]] = []
    if bracketed:
        for _ in range(config["iterations"]):
            lam = (low + high) / 2
            chosen = select_budgets(gains, lam)
            mean_k = float(chosen.mean())
            visited.append((chosen, lam, mean_k))
            if mean_k > target:
                low = lam
            else:
                high = lam
    else:
        # Descriptive boundary policy only; never repaired or accepted as matched.
        visited = [(lower_k, float(config["lambda_bounds"][0]), low_cost),
                   (upper_k, float(config["lambda_bounds"][1]), high_cost)]
    ordered = sorted((lam, cost) for _, lam, cost in visited)
    if any(after[1] > before[1] + 1e-12 for before, after in zip(ordered, ordered[1:])):
        raise ValueError("Mean K increased with lambda")
    chosen, lam, mean_k = min(visited, key=lambda item: (abs(item[2] - target), item[2], abs(item[1]), item[1]))
    return chosen, {"lambda": lam, "actual_mean_k": mean_k, "bracketed": bracketed,
                    "lower_bound_mean_k": low_cost, "upper_bound_mean_k": high_cost,
                    "iterations_run": config["iterations"] if bracketed else 0,
                    "monotone_visited_costs": True}


def decision(low: float | None, high: float | None, delta: float, matched: bool) -> str:
    """Keep feasibility and strict exploratory performance boundaries separate."""
    if not matched or low is None or high is None:
        return "INVALID/UNAVAILABLE"
    return "SUCCESS" if low > delta else "BELOW_REQUIREMENT" if high < delta else "INCONCLUSIVE"


def paired_mde(differences: np.ndarray, alpha: float, power: float) -> tuple[float, float]:
    """Calculate the approved approximate zero-null paired MDE, with sample SD."""
    sd = float(np.std(differences, ddof=1))
    return sd, float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd / np.sqrt(len(differences)))


class SyntheticValidation(unittest.TestCase):
    """Necessary invented-data checks; not extra candidate search or evaluation."""

    def test_signed_targets_and_zero_reference(self) -> None:
        q = np.array([[.7, .3, .9, .7, .6]])
        np.testing.assert_allclose(gains_from_quality(q), [[-.4, .2, 0, -.1]])
        with self.assertRaises(ValueError):
            gains_from_quality(np.array([[.1, np.nan, .1, .1, .1]]))
        with self.assertRaises(ValueError):
            select_budgets(np.ones((2, 5)), 0)

    def test_training_only_preprocessing_and_missing_rejection(self) -> None:
        model = make_model(1, {"fit_intercept": True, "solver": "svd"})
        train = np.array([[0, np.nan], [2, 10], [4, 20]], dtype=float)
        fit_checked(model, train, np.zeros((3, 4)))
        np.testing.assert_allclose(model.named_steps["imputer"].statistics_, [2, 15])
        np.testing.assert_allclose(model.named_steps["scaler"].mean_, [2, 15])
        model.predict([[1000, np.nan]])
        np.testing.assert_allclose(model.named_steps["scaler"].mean_, [2, 15])
        with self.assertRaises(ValueError):
            fit_checked(model, np.full((3, 2), np.nan), np.zeros((3, 4)))

    def test_utility_ties_and_monotonicity(self) -> None:
        gains = np.array([[0, .4, .4, .2, -.1], [0, .1, .3, -.2, -.4]])
        np.testing.assert_array_equal(select_budgets(gains, 0), [20, 30])
        costs = [select_budgets(gains, lam).mean() for lam in np.linspace(-1, 1, 21)]
        self.assertTrue(all(a >= b for a, b in zip(costs, costs[1:])))
        np.testing.assert_array_equal(select_budgets(np.zeros((2, 5)), 0), [10, 10])
        np.testing.assert_array_equal(select_budgets(np.zeros((2, 5)), -1), [100, 100])

    def test_calibration_bracketing_and_exact_target(self) -> None:
        config = {"lambda_bounds": [-100, 100], "iterations": 80}
        gains = np.array([[0, .1, -1, -1, -1], [0, .3, -1, -1, -1]])
        chosen, info = calibrate(gains, 15, config)
        self.assertEqual(float(chosen.mean()), 15)
        self.assertTrue(info["bracketed"])
        self.assertEqual(info["iterations_run"], 80)
        _, unavailable = calibrate(gains, 101, config)
        self.assertFalse(unavailable["bracketed"])

    def test_alpha_exact_tie(self) -> None:
        self.assertEqual(smallest_minimum([.001, .01, .1], [1., .5, .5]), .01)

    def test_decision_and_pairwise_cost_boundaries(self) -> None:
        self.assertEqual(decision(.005, .01, .005, True), "INCONCLUSIVE")
        self.assertEqual(decision(0, .005, .005, True), "INCONCLUSIVE")
        self.assertEqual(decision(.006, .01, .005, True), "SUCCESS")
        self.assertEqual(decision(-.01, .004, .005, True), "BELOW_REQUIREMENT")
        self.assertEqual(decision(.006, .01, .005, False), "INVALID/UNAVAILABLE")
        # Each target match is insufficient if the policies differ by 0.2.
        self.assertTrue(assess_cost_target("a", ["SYNTH-A"], [10], target_mean_k=10.1, tolerance=.10001)["target_status"] == "MATCH")
        self.assertFalse(abs(10.1 - 9.9) <= .1)

    def test_paired_helper_and_mde(self) -> None:
        values = np.array([.01, -.02, .03])
        result = paired_bootstrap(["SYNTH-A", "SYNTH-B", "SYNTH-C"], values,
                                  ["SYNTH-A", "SYNTH-B", "SYNTH-C"], np.zeros(3),
                                  lambda a, b: float(np.mean(a - b)), n_resamples=32,
                                  seed=7, ci_method="percentile", confidence_level=.95)
        self.assertAlmostEqual(result.point_estimate, values.mean())
        sd, mde = paired_mde(values, .05, .8)
        self.assertAlmostEqual(sd, np.std(values, ddof=1))
        self.assertAlmostEqual(mde, (norm.ppf(.975) + norm.ppf(.8)) * sd / np.sqrt(3))

    def test_frozen_configuration(self) -> None:
        validate_config(load_json(CONFIG), load_json(UPSTREAM))


def preflight(config: dict[str, Any]) -> dict[str, Any]:
    """Verify all inputs and every outer/inner partition before any model fit."""
    statistics = load_json(UPSTREAM)
    validate_config(config, statistics)
    if hashes(UPSTREAM)["raw_sha256"] != config["statistical_configuration"]["raw_sha256"]:
        raise ValueError("Approved statistical configuration hash mismatch")
    design = config["approval"]["candidate_design"]
    if config["approval"]["candidate_design_sha256"] not in hashes(design).values():
        raise ValueError("Candidate design hash mismatch")
    approval = statistics["authority"]["approval_record"]
    if statistics["authority"]["approval_record_sha256"] not in hashes(approval).values():
        raise ValueError("Group approval record hash mismatch")
    canonical = config["data"]["canonical_table"]
    observed = hashes(canonical)
    if (observed["raw_sha256"] != config["data"]["canonical_raw_sha256"] and
            observed["lf_normalized_sha256"] != config["data"]["canonical_lf_normalized_sha256"]):
        raise ValueError("Canonical hash mismatch; no input repair permitted")
    current_manifest = load_json(f"{CURRENT}/manifest.json")
    current_inputs = {key.replace("\\", "/"): value for key, value in current_manifest["input_hashes"].items()}
    ids: list[str] = []
    expected_split: dict[str, str] = {}
    for split, relative in SPLITS.items():
        if current_inputs[relative] not in hashes(relative).values():
            raise ValueError(f"Current split hash mismatch: {split}")
        split_ids = path(relative).read_text().splitlines()
        split_ids = [qid.strip() for qid in split_ids if qid.strip()]
        if len(split_ids) != config["data"]["split_counts"][split]:
            raise ValueError("Split count differs")
        ids.extend(split_ids)
        expected_split.update(dict.fromkeys(split_ids, split))
    rows = load_csv(canonical)
    lookup = {row["query_id"]: row for row in rows}
    if len(ids) != 809 or len(set(ids)) != 809 or len(rows) != 809 or set(lookup) != set(ids):
        raise ValueError("Expected 809 aligned unique Development queries")
    rows = [lookup[qid] for qid in ids]  # Reproduce Current's original input ordering.
    if any(row["split"] != expected_split[row["query_id"]] or row["is_synthetic"] != "False" for row in rows):
        raise ValueError("Canonical split/real-data validation fails")
    schema = load_json(config["data"]["feature_schema"])
    if schema["feature_columns"] != list(FEATURE_COLUMNS) or current_manifest["feature_configurations"]["full"] != list(FEATURE_COLUMNS):
        raise ValueError("Full 12-feature schema mismatch")
    labels = np.array([int(row["M_star"]) for row in rows])
    if not np.isin(labels, BUDGETS).all() or any((row["label"] == "Hard") != (int(row["M_star"]) > 10) for row in rows):
        raise ValueError("Oracle-label domain/group mismatch")
    x = np.array([[float(row[col]) if row[col] else np.nan for col in FEATURE_COLUMNS] for row in rows])
    quality = np.array([[float(row[f"ndcg10_K{k}"]) for k in BUDGETS] for row in rows])
    targets = gains_from_quality(quality)
    if np.isinf(x).any() or (quality < 0).any() or (quality > 1 + 1e-12).any():
        raise ValueError("Invalid features/quality")
    for filename in ("fold_predictions.csv", "oof_predictions.csv"):
        relative = f"{CURRENT}/feature_ablation/{filename}"
        if current_manifest["output_hashes"][f"feature_ablation/{filename}"] not in hashes(relative).values():
            raise ValueError(f"Current manifested output mismatch: {filename}")
    saved_folds: dict[tuple[int, int], set[str]] = {}
    occurrences: Counter[tuple[int, str]] = Counter()
    for row in load_csv(f"{CURRENT}/feature_ablation/fold_predictions.csv"):
        if row["configuration"] == "full":
            key = int(row["repeat"]), int(row["fold"])
            saved_folds.setdefault(key, set()).add(row["query_id"])
            occurrences[int(row["repeat"]), row["query_id"]] += 1
    if len(occurrences) != 8090 or any(count != 1 for count in occurrences.values()):
        raise ValueError("Current fold membership has duplicates/missing queries")
    plans: list[tuple[int, int, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]] = []
    membership: list[dict[str, Any]] = []
    groups = strata(labels)
    if len(saved_folds) != 50:
        raise ValueError("Current outer-fold count differs")
    for repeat, seed in enumerate(config["cv"]["outer_shuffle_seeds"]):
        held_counts = np.zeros(809, dtype=int)
        outer = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (train, valid) in enumerate(outer.split(x, groups)):
            if set(train) & set(valid) or set(train) | set(valid) != set(range(809)):
                raise ValueError("Outer train/held-out leakage")
            valid_ids = [ids[i] for i in valid]
            if set(valid_ids) != saved_folds[repeat, fold]:
                raise ValueError(f"STOP before fitting: Current outer membership mismatch at {repeat}/{fold}")
            held_counts[valid] += 1
            inner = list(StratifiedKFold(3, shuffle=True, random_state=repeat * 100 + fold).split(x[train], groups[train]))
            inner_checks = []
            for itr, iva in inner:
                if set(train[itr]) & set(train[iva]) or set(train[itr]) & set(valid) or set(train[iva]) & set(valid):
                    raise ValueError("Inner/outer held-out leakage")
                if np.isnan(x[train[itr]]).all(axis=0).any():
                    raise ValueError("Entirely missing inner training feature")
                inner_checks.append({"train_id_hash": id_hash([ids[i] for i in train[itr]]),
                                     "validation_id_hash": id_hash([ids[i] for i in train[iva]])})
            if np.isnan(x[train]).all(axis=0).any():
                raise ValueError("Entirely missing outer training feature")
            plans.append((repeat, fold, train, valid, inner))
            membership.append({"repeat": repeat, "fold": fold, "train_n": len(train),
                               "held_out_n": len(valid), "train_id_hash": id_hash([ids[i] for i in train]),
                               "held_out_ids": valid_ids, "held_out_id_hash": id_hash(valid_ids),
                               "inner_seed": repeat * 100 + fold, "inner_folds": inner_checks})
        if not np.all(held_counts == 1):
            raise ValueError("Each query must be held out once per repetition")
    current_policies: dict[str, np.ndarray] = {}
    saved_oof = load_csv(f"{CURRENT}/feature_ablation/oof_predictions.csv")
    for op, target in statistics["cost"]["targets"].items():
        selected = [row for row in saved_oof if row["configuration"] == "full" and float(row["target_average_K"]) == target]
        mapping = {row["query_id"]: int(row["policy_K"]) for row in selected}
        if len(selected) != 809 or set(mapping) != set(ids):
            raise ValueError("Current policy query alignment differs")
        chosen = np.array([mapping[qid] for qid in ids])
        if not np.array_equal(chosen, [int(row[f"K_pred_{op.lower()}"]) for row in rows]):
            raise ValueError("Current policy differs from verified canonical assignments")
        if not np.isin(chosen, BUDGETS).all():
            raise ValueError("Current budget domain differs")
        current_policies[op] = chosen
    gate_manifest = load_json(f"{GATE_C}/manifest.json")
    for relative, recorded in gate_manifest["outputs"].items():
        if recorded["raw_sha256"] != hashes(relative)["raw_sha256"]:
            raise ValueError("Approved Gate C output integrity mismatch")
    gate_rows = load_csv(f"{GATE_C}/gate_c_results.csv")
    for op in ("OP1", "OP2"):
        saved = next(row for row in gate_rows if row["configuration"] == "full" and row["operating_point"] == op)
        values = quality[np.arange(809), np.searchsorted(BUDGETS, current_policies[op])]
        if abs(values.mean() - float(saved["policy_quality"])) > 5e-13:
            raise ValueError("Current quality differs from approved Gate C reference")
    inputs = [CONFIG, UPSTREAM, design, approval, canonical, config["data"]["feature_schema"],
              f"{PACKAGE}/scripts/run.py", f"{PACKAGE}/scripts/protocol.py", f"{PACKAGE}/scripts/shared_helpers.py",
              f"{CURRENT}/manifest.json", f"{CURRENT}/feature_ablation/fold_predictions.csv",
              f"{CURRENT}/feature_ablation/oof_predictions.csv", *SPLITS.values(),
              f"{GATE_C}/manifest.json", f"{GATE_C}/gate_c_results.csv", f"{GATE_C}/gate_c_report.md"]
    return {"ids": ids, "rows": rows, "x": x, "quality": quality, "targets": targets,
            "plans": plans, "membership": membership, "current_policies": current_policies,
            "statistics": statistics, "input_hashes": {relative: hashes(relative) for relative in inputs}}


def train_oof(data: dict[str, Any], config: dict[str, Any], progress: dict[str, Any]) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, int]]:
    """Fit exactly the locked nested Ridge design and save all held-out vectors."""
    ids, x, targets = data["ids"], data["x"], data["targets"]
    sums = np.zeros((len(ids), 4))
    holds = np.zeros(len(ids), dtype=int)
    fold_rows: list[dict[str, Any]] = []
    alphas = config["model"]["alpha_grid"]
    selected_counts: Counter[str] = Counter()
    for repeat, fold, train, valid, inner in data["plans"]:
        losses: list[float] = []
        for alpha in alphas:
            fold_losses = []
            for itr, iva in inner:
                model = make_model(alpha, config["model"])
                fit_checked(model, x[train[itr]], targets[train[itr]])
                progress["real_pipeline_fits"] += 1
                prediction = model.predict(x[train[iva]])
                fold_losses.append(float(np.mean((prediction - targets[train[iva]]) ** 2)))
            losses.append(float(np.mean(fold_losses)))
        alpha = smallest_minimum(alphas, losses)
        model = make_model(alpha, config["model"])
        fit_checked(model, x[train], targets[train])
        progress["real_pipeline_fits"] += 1
        held = model.predict(x[valid])
        if held.shape != (len(valid), 4) or not np.isfinite(held).all():
            raise ValueError("Invalid outer-held-out predictions")
        sums[valid] += held
        holds[valid] += 1
        selected_counts[str(alpha)] += 1
        for local, i in enumerate(valid):
            row = {"query_id": ids[i], "repeat": repeat, "fold": fold, "selected_alpha": alpha,
                   "selected_inner_mse": losses[alphas.index(alpha)], "predicted_gain_K10": 0.0,
                   **{f"predicted_gain_K{k}": float(held[local, j]) for j, k in enumerate(BUDGETS[1:])},
                   **{f"inner_mse_alpha_{a}": loss for a, loss in zip(alphas, losses)}}
            fold_rows.append(row)
        progress["completed_outer_folds"] += 1
        if fold == 4:
            print(f"Repeat {repeat + 1}/10 complete; real pipeline fits={progress['real_pipeline_fits']}", flush=True)
    if (not np.all(holds == 10) or len(fold_rows) != 8090
            or progress["real_pipeline_fits"] != config["cv"]["expected_real_pipeline_fits"]):
        raise ValueError("OOF coverage or exact fit-count contract fails")
    aggregated = np.column_stack((np.zeros(len(ids)), sums / holds[:, None]))
    write_csv("fold_predictions.csv", fold_rows)
    write_csv("oof_predictions.csv", [{"query_id": qid, "split": data["rows"][i]["split"],
              "n_held_out_predictions": int(holds[i]), "aggregation": "mean_of_10_held_out_gain_vectors",
              **{f"predicted_gain_K{k}": float(aggregated[i, j]) for j, k in enumerate(BUDGETS)}}
              for i, qid in enumerate(ids)])
    return aggregated, fold_rows, dict(selected_counts)


def evaluate(data: dict[str, Any], predictions: np.ndarray, config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Calibrate fixed policies, then evaluate paired quality and E6 separately."""
    ids, quality, statistics = data["ids"], data["quality"], data["statistics"]
    research = statistics["research"]
    tolerance = statistics["cost"]["tolerance"]
    delta = config["evaluation"]["delta_imp"]
    evaluation_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    primary_diff: np.ndarray | None = None
    for op, target in statistics["cost"]["targets"].items():
        candidate_k, calibration = calibrate(predictions, target, config["calibration"])
        current_k = data["current_policies"][op]
        candidate_cost = assess_cost_target("H4", ids, candidate_k, target_mean_k=target, tolerance=tolerance)
        current_cost = assess_cost_target("Current", ids, current_k, target_mean_k=target, tolerance=tolerance)
        pair_deviation = abs(float(candidate_k.mean() - current_k.mean()))
        matched = (calibration["bracketed"] and candidate_cost["target_status"] == "MATCH"
                   and current_cost["target_status"] == "MATCH" and pair_deviation <= tolerance)
        candidate_quality = quality[np.arange(len(ids)), np.searchsorted(BUDGETS, candidate_k)]
        current_quality = quality[np.arange(len(ids)), np.searchsorted(BUDGETS, current_k)]
        diff = candidate_quality - current_quality
        low = high = None
        if matched:
            result = paired_bootstrap(ids, candidate_quality, ids, current_quality,
                                      lambda a, b: float(np.mean(a - b)),
                                      n_resamples=research["bootstrap_resamples"], seed=config["evaluation"]["bootstrap_stream"],
                                      ci_method=research["confidence_interval_method"], confidence_level=research["confidence_level"],
                                      missing_policy="reject")
            if abs(result.point_estimate - diff.mean()) > 1e-14:
                raise ValueError("Paired estimate alignment failure")
            low, high = result.confidence_interval
            if op == "OP1":
                primary_diff = diff
        baseline_mean = float(current_quality.mean())
        relative = float(diff.mean() / baseline_mean) if baseline_mean != 0 else None
        row: dict[str, Any] = {"operating_point": op, "role": "PRIMARY" if op == "OP1" else "SECONDARY_EXPLORATORY",
            "n": len(ids), "target_mean_k": target, "lambda": calibration["lambda"],
            "lambda_bracketed": calibration["bracketed"], "lambda_iterations": calibration["iterations_run"],
            "lower_bound_mean_k": calibration["lower_bound_mean_k"], "upper_bound_mean_k": calibration["upper_bound_mean_k"],
            "candidate_mean_k": float(candidate_k.mean()), "current_mean_k": float(current_k.mean()),
            "candidate_target_deviation": candidate_cost["absolute_deviation"], "current_target_deviation": current_cost["absolute_deviation"],
            "pairwise_mean_k_deviation": pair_deviation, "cost_matched": matched,
            "candidate_mean_ndcg10": float(candidate_quality.mean()), "current_mean_ndcg10": baseline_mean,
            "absolute_quality_difference": float(diff.mean()), "relative_quality_difference": relative,
            "relative_quality_difference_percent": None if relative is None else 100 * relative,
            "improved_queries": int((diff > 0).sum()), "harmed_queries": int((diff < 0).sum()),
            "unchanged_queries": int((diff == 0).sum()), "ci95_low": low, "ci95_high": high,
            "delta_imp": delta, "candidate_decision": decision(low, high, delta, matched),
            "evidence_of_degradation": bool(high is not None and high < 0),
            "evidence_status": "EXPLORATORY_CONDITIONAL_POOLED_OOF"}
        for j, k in enumerate(BUDGETS):
            row[f"candidate_count_K{k}"] = int((candidate_k == k).sum())
            row[f"current_count_K{k}"] = int((current_k == k).sum())
            row[f"candidate_pi_K{k}"] = float((candidate_k == k).mean())
            row[f"current_pi_K{k}"] = float((current_k == k).mean())
            fixed_mean = float(quality[:, j].mean())
            row[f"fixed_K{k}_mean_ndcg10"] = fixed_mean
            row[f"candidate_minus_fixed_K{k}"] = float(candidate_quality.mean() - fixed_mean)
            row[f"current_minus_fixed_K{k}"] = float(current_quality.mean() - fixed_mean)
            row[f"candidate_vs_fixed_K{k}_cost_matched"] = bool(abs(candidate_k.mean() - k) <= tolerance)
            row[f"current_vs_fixed_K{k}_cost_matched"] = bool(abs(current_k.mean() - k) <= tolerance)
        for group, mask in (("oracle_easy", np.array([r["label"] == "Easy" for r in data["rows"]])),
                            ("oracle_hard", np.array([r["label"] == "Hard" for r in data["rows"]]))):
            row[f"{group}_n"] = int(mask.sum())
            row[f"{group}_candidate_mean_ndcg10"] = float(candidate_quality[mask].mean())
            row[f"{group}_current_mean_ndcg10"] = float(current_quality[mask].mean())
            row[f"{group}_mean_difference"] = float(diff[mask].mean())
            row[f"{group}_improved"] = int((diff[mask] > 0).sum())
            row[f"{group}_harmed"] = int((diff[mask] < 0).sum())
            row[f"{group}_unchanged"] = int((diff[mask] == 0).sum())
            row[f"{group}_candidate_mean_k"] = float(candidate_k[mask].mean())
            row[f"{group}_current_mean_k"] = float(current_k[mask].mean())
        for i, qid in enumerate(ids):
            j = int(np.searchsorted(BUDGETS, candidate_k[i]))
            comparison_rows.append({"query_id": qid, "split": data["rows"][i]["split"],
                "oracle_group": data["rows"][i]["label"], "M_star": data["rows"][i]["M_star"],
                "operating_point": op, "candidate_K": int(candidate_k[i]), "current_K": int(current_k[i]),
                "lambda": calibration["lambda"], "selected_predicted_gain": float(predictions[i, j]),
                "selected_predicted_utility": float(predictions[i, j] - calibration["lambda"] * (candidate_k[i] - 10)),
                "candidate_ndcg10": float(candidate_quality[i]), "current_ndcg10": float(current_quality[i]),
                "difference": float(diff[i]), "matched_cost_comparison_available": matched})
        evaluation_rows.append(row)
        print(f"{op}: lambda={calibration['lambda']:.12g}, Mean K={candidate_k.mean():.12f}, "
              f"quality difference={diff.mean():.12f}, CI=[{low},{high}], {row['candidate_decision']}", flush=True)
    feasibility_rows = []
    sd = mde = None
    if primary_diff is not None:
        sd, mde = paired_mde(primary_diff, research["alpha"], research["power"])
    for effect in config["feasibility"]["sensitivity_effects"]:
        margin = effect - delta
        feasibility_rows.append({"operating_point": "OP1", "n": 809, "paired_sd_ddof1": sd,
            "MDE_0_against_zero": mde, "alpha": research["alpha"], "target_power": research["power"],
            "delta_imp": delta, "planning_effect": effect, "planning_margin_above_delta_imp": margin,
            "primary_planning_effect": effect == config["feasibility"]["planning_effect"],
            "approximate_E6_screen": "NOT_ASSESSABLE" if mde is None else "SATISFIED" if mde <= margin else "NOT_SATISFIED",
            "observed_candidate_difference": evaluation_rows[0]["absolute_quality_difference"],
            "limitation": "Normal approximation; no guarantee of bootstrap power or full training uncertainty"})
    return evaluation_rows, comparison_rows, feasibility_rows


def write_report(evaluations: list[dict[str, Any]], feasibility: list[dict[str, Any]],
                 selected: dict[str, int], progress: dict[str, Any]) -> str:
    """Write the completed pilot result without activating further experiments."""
    primary = evaluations[0]
    e6 = next(row for row in feasibility if row["primary_planning_effect"])
    ready = (primary["candidate_decision"] == "SUCCESS" and e6["approximate_E6_screen"] == "SATISFIED")
    readiness = "EVIDENCE_AVAILABLE_FOR_GROUP_REVIEW_NOT_ACTIVATED" if ready else "NOT_READY_FOR_ACTIVATION_ON_THIS_PILOT"
    lines = ["# H4 budget-specific utility — bounded feasibility pilot", "",
        "**Status: COMPLETE; exploratory Development-only pilot.** The user approved the candidate, A1-matched "
        "conditional protocol, offline calibration, delta_imp=0.005, planning effect=0.01 and staged E6 exception. "
        "This is not formal Gate E activation or independent confirmatory CT2.4.", "",
        f"**Primary OP1 candidate decision: {primary['candidate_decision']}. Approximate E6 screen: "
        f"{e6['approximate_E6_screen']}. Gate E readiness: {readiness}.** "
        "Candidate performance and statistical sensitivity are separate outcomes; OP2 cannot rescue OP1.", "",
        "## Training and validation", "",
        f"Exactly 809 unique queries: 647 TRAIN and 162 VALIDATION. All 50 outer memberships matched saved Current "
        f"before fitting. Exactly {progress['real_pipeline_fits']} real pipeline fits and 8,090 held-out vectors; "
        "each query is held out ten times and has one aggregated gain vector. "
        f"Synthetic tests passed: {progress['synthetic_tests']}. Inner/outer partitions are disjoint; "
        "preprocessing is training-fold-only. Four signed targets are Q(K)-Q(10); K=10 prediction is exactly zero. "
        "No target clipping or monotonicity projection. Existing 12 ordered A1 features only.", "",
        "The model is four-output Ridge with a shared alpha. Seven fixed alphas, three inner folds, "
        "unweighted mean inner-fold MSE and smallest-alpha exact tie-breaking were used. "
        "Outer folds are 5×10 with seeds 0…9; inner seed is repeat*100+fold, using A1's three M_star strata. "
        "No Current fitting, alternate models, new retrieval or Cross-Encoder inference occurred.", "",
        f"Selected alpha distribution across 50 outer refits: `{json.dumps(selected, sort_keys=True)}`. "
        "Fold CSV includes selected alpha and all seven inner-CV losses; OOF/fold predictions can be reused "
        "without repeating this training.", "",
        "## Quality and cost", "",
        "| OP / role | lambda | H4 Mean K | Current Mean K | Matched | H4 nDCG | Current nDCG | Difference | Relative difference | 95% CI | Decision |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|"]
    for row in evaluations:
        interval = "unavailable" if row["ci95_low"] is None else f"[{row['ci95_low']:.9f}, {row['ci95_high']:.9f}]"
        relative = "unavailable" if row["relative_quality_difference_percent"] is None else f"{row['relative_quality_difference_percent']:.4f}%"
        lines.append(f"| {row['operating_point']} / {row['role']} | {row['lambda']:.12g} | {row['candidate_mean_k']:.9f} | "
            f"{row['current_mean_k']:.9f} | {row['cost_matched']} | {row['candidate_mean_ndcg10']:.9f} | "
            f"{row['current_mean_ndcg10']:.9f} | {row['absolute_quality_difference']:.9f} | {relative} | {interval} | {row['candidate_decision']} |")
    lines += ["", "Both individual target deviations and the direct candidate−Current Mean K deviation must be <=0.1. "
        "Utility is predicted gain−lambda*(K−10); ties favor smaller K. Calibration uses predictions/cost only, "
        "brackets [−100,100], 80 bisection steps and the locked lexicographic cost rule. No quality-based repair, "
        "random mixing, online updates or post-hoc grid expansion. Full count/proportion distributions and all "
        "cost deviations are in evaluation_results.csv.", "",
        "| OP | Improved / harmed / unchanged | Oracle-Easy mean difference (n=757) | Oracle-Hard mean difference (n=52) |",
        "|---|---|---:|---:|"]
    for row in evaluations:
        lines.append(f"| {row['operating_point']} | {row['improved_queries']} / {row['harmed_queries']} / {row['unchanged_queries']} | "
                     f"{row['oracle_easy_mean_difference']:.9f} | {row['oracle_hard_mean_difference']:.9f} |")
    lines += ["", "Oracle-Easy/Hard are outcome-defined conditional groups, not deployment labels. These are descriptive "
        "subgroup decompositions, not additional primary tests.", "",
        "### Fixed-K references (descriptive)", "",
        "| OP | Fixed K | H4−Fixed | Current−Fixed | H4 cost-matched | Current cost-matched |",
        "|---|---:|---:|---:|---|---|"]
    for row in evaluations:
        for k in BUDGETS:
            lines.append(f"| {row['operating_point']} | {k} | {row[f'candidate_minus_fixed_K{k}']:.9f} | "
                f"{row[f'current_minus_fixed_K{k}']:.9f} | {row[f'candidate_vs_fixed_K{k}_cost_matched']} | {row[f'current_vs_fixed_K{k}_cost_matched']} |")
    lines += ["", "OP1 versus Fixed-10 is not cost-matched. Fixed-K differences are separate descriptive questions, "
        "without additional hypothesis tests. Mean K is a cost proxy, not end-to-end latency.", "",
        "## Candidate-specific feasibility", "",
        f"OP1 sample SD(d), ddof=1: {e6['paired_sd_ddof1']}; MDE_0: {e6['MDE_0_against_zero']}. "
        "MDE_0=(z_0.975+z_0.80)*SD(d)/sqrt(809), estimating detectability against zero. "
        "Detectability above delta_imp instead depends on planning_effect−0.005. "
        "The primary planning margin is 0.005; screen satisfied iff MDE_0<=0.005 for a matched OP1. "
        "This does not estimate a true candidate effect or guarantee bootstrap power.", "",
        "| Planning effect | Margin above delta_imp | MDE_0 | Approximate screen |",
        "|---|---:|---:|---|"]
    for row in feasibility:
        lines.append(f"| {row['planning_effect']:.4f} | {row['planning_margin_above_delta_imp']:.4f} | "
                     f"{row['MDE_0_against_zero']} | {row['approximate_E6_screen']} |")
    lines += ["", "## Interpretation and limitations", "",
        "SUCCESS requires lower 95% CI>0.005; BELOW_REQUIREMENT requires upper CI<0.005; otherwise INCONCLUSIVE. "
        "Matching/integrity/protocol failures mean INVALID/UNAVAILABLE. A BELOW_REQUIREMENT result can still have "
        "positive gain; upper CI<0 additionally indicates degradation. "
        f"Evidence of OP1 degradation under that rule: {primary['evidence_of_degradation']}.", "",
        "Shared paired-bootstrap helper: 10,000 query resamples, percentile 95% CI, root 20261205, bootstrap stream "
        "3203859712, common draws across OP1/OP2. Predictions/policies are fixed: no refitting or lambda recalibration "
        "within draws. Ten repetitions/four outputs do not increase independent n. The approximation omits full "
        "training/selection uncertainty and does not guarantee bootstrap power.", "",
        "The comparison is conditional on saved pooled-OOF Current evaluation: both policies calibrate offline "
        "on the full Development batch. It is not an independent deployment evaluation. Nested candidate CV matches "
        "Current outer folds, but repeated training sets overlap; fixed-policy query CIs do not capture the whole "
        "learning pipeline. Historical Current provenance limitations remain; existing P1/P3 gaps were not reopened "
        "or repaired. This is a joint target/model/inner-objective/decision-rule change, not causal isolation of "
        "learning objective alone. Budget-specific utility differs from P5 Level C's maximum-gain ranking.", "",
        "No thresholds or grids were changed after observing outcomes. This one pilot stops here; group review "
        "must consider primary performance, E6 sensitivity and practical benefit separately before any formal Gate E "
        "activation or further experiment. No automatic alternative-model search is authorized. "
        "No TEST access, other experiments, changes to Improvement 2B, historical modifications, dependency "
        "installation, commit, merge or push occurred. Exact inputs/configuration freeze, fold memberships, "
        "seeds, commands, environment and output hashes are in manifest.json.", ""]
    with (OUT / "h4_pilot_report.md").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
    return readiness


def main() -> int:
    """Freeze, validate, train once, evaluate once and preserve reusable outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.parse_args()
    if OUT.exists():
        raise FileExistsError("Pilot output directory already exists; refusing to overwrite or retrain")
    before = git_state()
    if before["branch"] != "mth/imp2_methodology_approval":
        raise ValueError("Unexpected branch")
    config = load_json(CONFIG)
    if config["output_directory"] != OUT.relative_to(ROOT).as_posix():
        raise ValueError("Output directory differs from approved specification")
    data = preflight(config)
    print("Preflight PASS: 809 Development queries; all 50 Current outer folds and 150 inner partitions validated before fitting", flush=True)
    tests = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SyntheticValidation))
    if not tests.wasSuccessful():
        raise RuntimeError("Synthetic validation failed; real candidate training not started")
    progress: dict[str, Any] = {"real_pipeline_fits": 0, "completed_outer_folds": 0, "synthetic_tests": tests.testsRun}
    manifest: dict[str, Any] = {
        "status": "RUNNING", "approval": config["approval"], "started_utc": datetime.now(timezone.utc).isoformat(),
        "configuration_freeze_before_training": {"path": CONFIG, "hashes": data["input_hashes"][CONFIG]},
        "git_before": before, "inputs": data["input_hashes"], "query_id_order": data["ids"],
        "outer_fold_membership": data["membership"], "fold_match": "PASS_ALL_50_BEFORE_FITTING",
        "training_progress": progress, "command": [sys.executable, "-B", str(Path(__file__).relative_to(ROOT)), "--execute"],
        "script": {"path": Path(__file__).relative_to(ROOT).as_posix(), "hashes": hashes(Path(__file__).relative_to(ROOT).as_posix())},
        "environment": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__, "platform": platform.platform(),
            "PYTHONPATH": os.environ.get("PYTHONPATH"),
            "threads": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
        "seed_use": {"root": 20261205, "bootstrap": config["evaluation"]["bootstrap_stream"],
            "outer_shuffle": config["cv"]["outer_shuffle_seeds"], "inner": config["cv"]["inner_seed"],
            "cv_compatibility": "A1 seeds preserved instead of P5 Level C's different CV stream", "ridge_solver": config["model"]["solver"]},
        "target_counts": {str(k): {"positive": int((data["targets"][:, j] > 0).sum()),
            "negative": int((data["targets"][:, j] < 0).sum()), "zero": int((data["targets"][:, j] == 0).sum())}
            for j, k in enumerate(BUDGETS[1:])},
        "statistical_settings": data["statistics"]["research"], "candidate_config": config,
        "validation": {"synthetic_tests": tests.testsRun, "failures": 0, "errors": 0, "input_integrity": "PASS",
            "unique_queries": 809, "development_counts": {"TRAIN": 647, "VALIDATION": 162}, "outer_inner_query_leakage": "NONE"},
        "limitations": ["Exploratory staged pilot; not formal Gate E activation or independent confirmatory CT2.4",
            "Saved pooled-OOF policies and batch calibration; not independent deployment evaluation",
            "Fixed-policy bootstrap and normal MDE omit full training uncertainty",
            "Historical Current provenance gaps retained, not repaired", "Joint method change; no causal isolation", "Mean K is a cost proxy"],
        "restrictions": {"test_access": False, "new_retrieval_or_cross_encoder_inference": False,
            "current_a1_gate_c_p4_p5_reruns": False, "extra_model_or_feature_search": False,
            "parallel_improvement_2b_modified": False, "historical_inputs_modified": False,
            "dependency_installation": False, "formal_gate_e_activation": False, "commit_merge_push": False},
        "manifest_self_hashed": False,
    }
    OUT.mkdir(parents=True, exist_ok=False)
    manifest_path = OUT / "manifest.json"
    with manifest_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    started = time.perf_counter()
    try:
        predictions, fold_rows, selected = train_oof(data, config, progress)
        evaluations, comparisons, feasibility = evaluate(data, predictions, config)
        write_csv("query_level_comparison.csv", comparisons)
        write_csv("evaluation_results.csv", evaluations)
        write_csv("statistical_feasibility.csv", feasibility)
        readiness = write_report(evaluations, feasibility, selected, progress)
        if any(hashes(relative) != recorded for relative, recorded in data["input_hashes"].items()):
            raise ValueError("Frozen input/configuration changed during pilot")
        manifest.update({"status": "COMPLETE", "exit_code": 0, "selected_alpha_distribution": selected,
            "validation_after": {"held_out_rows": len(fold_rows), "held_out_vectors_per_query": 10,
                "aggregated_queries": len(predictions), "zero_gain_K10": bool(np.all(predictions[:, 0] == 0)),
                "all_inputs_unchanged": True, "real_pipeline_fits": progress["real_pipeline_fits"]},
            "gate_e_readiness": readiness, "primary_candidate_decision": evaluations[0]["candidate_decision"],
            "E6_primary_screen": next(r["approximate_E6_screen"] for r in feasibility if r["primary_planning_effect"]),
            "primary_evaluation": evaluations[0], "secondary_evaluation": evaluations[1],
            "outputs": {f"{OUT.relative_to(ROOT).as_posix()}/{name}": hashes(f"{OUT.relative_to(ROOT).as_posix()}/{name}")
                for name in ("fold_predictions.csv", "oof_predictions.csv", "query_level_comparison.csv",
                             "evaluation_results.csv", "statistical_feasibility.csv", "h4_pilot_report.md")}})
    except Exception:
        manifest.update({"status": "FAILED_STOPPED_NO_AUTOMATIC_RETRAIN", "exit_code": 1, "error": traceback.format_exc()})
        raise
    finally:
        manifest["elapsed_seconds"] = time.perf_counter() - started
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["git_after"] = git_state()
        with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
