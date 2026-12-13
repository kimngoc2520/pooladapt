"""Execute approved Development-only Gate C from saved, manifested A1 outputs.

No fitting, prediction generation, lambda tuning, retrieval or reranking occurs.
The shared bootstrap resamples aligned index vectors; its statistic recomputes
the complete null with the existing protocol primitive on each sampled index set.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import unittest
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from improvement.improvement_2.scripts.protocol import BUDGETS, closed_form_difference
from improvement.improvement_2.scripts.shared_helpers import (
    FEATURE_COLUMNS, assess_cost_target, paired_bootstrap,
)

PACKAGE = "improvement/improvement_2"
CONFIG = f"{PACKAGE}/configs/statistical_analysis_config.yaml"
APPROVAL = f"{PACKAGE}/docs/group_approval_record.md"
FINALIZATION = f"{PACKAGE}/audit/p2_p3_finalization/manifest.json"
CANONICAL = "results/baseline_verification/query_level_table.csv"
RUN = "results/runs/a1_development_20261204T075823Z"
OOF = f"{RUN}/feature_ablation/oof_predictions.csv"
ADDENDUM = "results/cost_matched_analysis/addendum_null_points.csv"
OUT = ROOT / "results/cost_matched_analysis/approved_gate_c"
CONFIG_SHA = "386b655906ecada022327fdc03eb676b29ce1f3f8d108d855a20a19c2248c21d"
TABLE_RAW_SHA = "a8f482350d3c9764df14ab84fd765c247105cd3e8af41a25f31db1f4eaf50e99"
TABLE_LF_SHA = "645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f"
POINT_TOLERANCE = 5e-13  # Existing equivalence-audit saved-precision tolerance.
ENDPOINT_SPEC = {
    "authority": "User task: Approved Configuration Integration and Gate C Execution, 2026-12-08",
    "configuration_reference": CONFIG,
    "primary_configuration": "full",
    "primary_operating_point": "OP1",
    "secondary_operating_point": "OP2",
    "exploratory_configurations": ["query_only", "pool_only"],
    "historical_common_target_aggregate": "Reference only; never substituted for the new primary endpoint",
    "authorization": "Configuration integration and Gate C only; no Gate E, CT2.4, Improvement 2B or TEST access",
    "config_overlay_scope": "Endpoint roles and execution authorization only; statistical configuration bytes unchanged",
}


def safe_path(relative: str) -> Path:
    """Resolve an explicit repository input and reject held-out artifact paths."""
    path = (ROOT / relative).resolve()
    path.relative_to(ROOT)
    synthetic_test = relative.replace("\\", "/") == f"{PACKAGE}/tests/test_shared_helpers.py"
    if "test" in relative.lower() and not synthetic_test:
        raise ValueError(f"Input outside the permitted Development-only path set: {relative}")
    return path


def hashes(relative: str) -> dict[str, str]:
    """Hash raw bytes and an explicitly LF-normalized in-memory representation."""
    raw = safe_path(relative).read_bytes()
    return {"raw_sha256": hashlib.sha256(raw).hexdigest(),
            "lf_normalized_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()}


def read_json(relative: str) -> dict[str, Any]:
    """Load the repository's JSON-compatible YAML or a manifest."""
    return json.loads(safe_path(relative).read_text(encoding="utf-8"))


def read_csv(relative: str) -> list[dict[str, str]]:
    """Load only an explicit permitted Development CSV."""
    with safe_path(relative).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def git_state() -> dict[str, Any]:
    """Capture repository identity and working tree without modifying Git."""
    def command(*args: str) -> list[str]:
        return subprocess.run(["git", *args], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.splitlines()
    return {"branch": command("branch", "--show-current")[0],
            "head": command("rev-parse", "HEAD")[0],
            "status": command("status", "--short", "--untracked-files=all"),
            "tracked_changes": command("diff", "--name-only"),
            "staged_changes": command("diff", "--cached", "--name-only")}


def validate_config(config: dict[str, Any]) -> int:
    """Check the locked approved settings and return the derived bootstrap seed."""
    research, gate, cost = config["research"], config["gate_c"], config["cost"]
    expected = {"bootstrap_resamples": 10000, "confidence_level": .95,
                "confidence_interval_method": "percentile", "resampling_unit": "query",
                "paired_resampling": True, "seed": 20261205, "seed_role": "seed_root"}
    if any(research.get(key) != value for key, value in expected.items()):
        raise ValueError("Approved statistical settings differ")
    if gate["implementation"] != "closed_form" or gate["delta_C"] != .0025:
        raise ValueError("Gate C implementation/threshold differs")
    if not (gate["recompute_allocation_proportions_in_each_resample"] and
            gate["recompute_fixed_k_quality_means_in_each_resample"]):
        raise ValueError("Full-estimand resampling required")
    if gate["decision_rules"] != {"ABOVE": "lower_confidence_bound > delta_C",
                                  "BELOW": "upper_confidence_bound < delta_C",
                                  "INCONCLUSIVE": "otherwise, including equality at either bound"}:
        raise ValueError("Gate C decision rule differs")
    if (cost["targets"] != {"OP1": 11, "OP2": 20} or cost["tolerance"] != .1 or
            cost["tolerance_type"] != "absolute_mean_k" or cost["k_domain"] != BUDGETS.tolist()):
        raise ValueError("Cost contract differs")
    if cost["primary_operating_point"] != ENDPOINT_SPEC["primary_operating_point"]:
        raise ValueError("Primary operating point differs")
    states = np.random.SeedSequence(research["seed"]).generate_state(4).tolist()
    if (states != research["seed_derivation"]["derived_states"] or
            research["seed_derivation"]["stream_order"] != ["bootstrap", "cv", "tiebreak", "permutation"]):
        raise ValueError("Seed derivation differs")
    return int(states[0])


def point_estimates(chosen: np.ndarray, quality: np.ndarray) -> dict[str, Any]:
    """Compute descriptive components and gain via the existing protocol code."""
    counts = np.array([(chosen == k).sum() for k in BUDGETS])
    proportions = counts / len(chosen)
    if not np.isclose(proportions.sum(), 1.0, atol=1e-15, rtol=0):
        raise ValueError("Budget proportions do not sum to one")
    fixed_means = quality.mean(axis=0)
    policy = float(quality[np.arange(len(chosen)), np.searchsorted(BUDGETS, chosen)].mean())
    null = float(proportions @ fixed_means)
    delta = float(closed_form_difference(chosen, quality).mean())
    if abs(delta - (policy - null)) > 1e-13:
        raise ValueError("Closed-form arithmetic disagrees with protocol")
    return {"policy_quality": policy, "null_quality": null, "delta_C_estimate": delta,
            "counts": counts.tolist(), "proportions": proportions.tolist()}


def bootstrap_gain(ids: list[str], chosen: np.ndarray, quality: np.ndarray,
                   *, n_resamples: int, seed: int, ci_method: str,
                   confidence_level: float) -> Any:
    """Use shared paired resampling of indices to recompute the whole estimand.

    The helper supports paired numeric vectors, so both vectors carry row
    indices. Repeated sampled indices preserve query multiplicity. Outcomes
    and K are gathered together inside closed_form_difference on every call;
    no precomputed difference vector or frozen null is passed to the helper.
    """
    indices = np.arange(len(ids), dtype=float)

    def statistic(left: np.ndarray, right: np.ndarray) -> float:
        if not np.array_equal(left, right):
            raise ValueError("Paired query index alignment lost")
        return float(closed_form_difference(chosen, quality, left.astype(int)).mean())

    return paired_bootstrap(ids, indices, ids, indices, statistic,
                            n_resamples=n_resamples, seed=seed, ci_method=ci_method,
                            confidence_level=confidence_level, missing_policy="reject")


def classify(low: float, high: float, delta: float, feasible: bool) -> str:
    """Apply strict threshold boundaries, withholding a verdict if infeasible."""
    if not feasible:
        return "INFEASIBLE"
    return "ABOVE" if low > delta else "BELOW" if high < delta else "INCONCLUSIVE"


class SyntheticValidation(unittest.TestCase):
    """Small invented examples that distinguish complete from frozen-null CIs."""

    def setUp(self) -> None:
        self.k = np.array([10, 20])
        self.q = np.array([[.1, .2, .2, .2, .2], [.3, .9, .9, .9, .9]])

    def test_config_consumption(self) -> None:
        config = read_json(CONFIG)
        self.assertEqual(validate_config(config), 3203859712)
        config["research"]["bootstrap_resamples"] = 2000
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_arithmetic_and_constant_policy(self) -> None:
        point = point_estimates(self.k, self.q)
        self.assertAlmostEqual(point["policy_quality"], .5)
        self.assertAlmostEqual(point["null_quality"], .375)
        self.assertAlmostEqual(point["delta_C_estimate"], .125)
        self.assertAlmostEqual(sum(point["proportions"]), 1)
        for k in BUDGETS:
            fixed = np.full(2, k)
            self.assertAlmostEqual(point_estimates(fixed, self.q)["delta_C_estimate"], 0)
            result = bootstrap_gain(["SYNTH-A", "SYNTH-B"], fixed, self.q,
                                    n_resamples=32, seed=7, ci_method="percentile", confidence_level=.95)
            np.testing.assert_allclose(result.distribution, 0, atol=1e-15)

    def test_full_estimand_recomputed_on_duplicate_queries(self) -> None:
        with patch(__name__ + ".closed_form_difference", wraps=closed_form_difference) as call:
            result = bootstrap_gain(["SYNTH-A", "SYNTH-B"], self.k, self.q,
                                    n_resamples=64, seed=7, ci_method="percentile", confidence_level=.95)
        samples = [entry.args[2] for entry in call.call_args_list]
        self.assertEqual(len(samples), 65)  # Point estimate plus every draw.
        self.assertTrue(any(np.array_equal(s, [0, 0]) for s in samples))
        self.assertTrue(any(np.array_equal(s, [1, 1]) for s in samples))
        for index, value in zip(samples[1:], result.distribution):
            # Homogeneous draws re-estimate BOTH quality means and pi: gain=0.
            self.assertAlmostEqual(value, 0 if index[0] == index[1] else .125)
        self.assertFalse(np.allclose(result.distribution,
                                    [closed_form_difference(self.k, self.q)[s].mean() for s in samples[1:]]))

    def test_alignment_and_boundaries(self) -> None:
        reordered = self.q[::-1]
        point = point_estimates(self.k[::-1], reordered)
        self.assertAlmostEqual(point["delta_C_estimate"], .125)
        with self.assertRaises(ValueError):
            bootstrap_gain(["SYNTH-A", "SYNTH-A"], self.k, self.q,
                           n_resamples=2, seed=7, ci_method="percentile", confidence_level=.95)
        self.assertEqual(classify(.0025, .01, .0025, True), "INCONCLUSIVE")
        self.assertEqual(classify(-.01, .0025, .0025, True), "INCONCLUSIVE")
        self.assertEqual(classify(.0026, .01, .0025, True), "ABOVE")
        self.assertEqual(classify(-.01, .0024, .0025, True), "BELOW")
        self.assertEqual(classify(.01, .02, .0025, False), "INFEASIBLE")


def load_development() -> tuple[list[str], np.ndarray, dict[tuple[str, str], np.ndarray], dict[str, Any]]:
    """Validate saved query coverage and manifest linkage without regenerating OOF."""
    rows = read_csv(CANONICAL)
    ids = [row["query_id"] for row in rows]
    if len(rows) != 809 or len(set(ids)) != 809:
        raise ValueError("Expected exactly 809 unique Development queries")
    if Counter(row["split"] for row in rows) != {"TRAIN": 647, "VALIDATION": 162}:
        raise ValueError("Development population differs")
    if any(row["is_synthetic"] != "False" or row["oof_config"] != "full" for row in rows):
        raise ValueError("Canonical real-only Full provenance differs")
    quality = np.array([[float(row[f"ndcg10_K{k}"]) for k in BUDGETS] for row in rows])
    if not np.isfinite(quality).all() or np.any(quality < 0) or np.any(quality > 1 + 1e-12):
        raise ValueError("Invalid saved nDCG outcomes")
    schema = read_json(f"{PACKAGE}/configs/query_level_schema.yaml")
    run_manifest = read_json(f"{RUN}/manifest.json")
    if schema["feature_columns"] != list(FEATURE_COLUMNS):
        raise ValueError("A1 feature schema differs")
    features = run_manifest["feature_configurations"]
    if (features["full"] != list(FEATURE_COLUMNS) or
            features["query_only"] != schema["feature_groups"]["query_only"] or
            features["pool_only"] != schema["feature_groups"]["pool_only"]):
        raise ValueError("Saved ablation schema provenance differs")
    saved_hash = run_manifest["output_hashes"]["feature_ablation/oof_predictions.csv"]
    observed = hashes(OOF)
    if saved_hash not in observed.values():
        raise ValueError("Saved A1 OOF output hash mismatch")
    selected: dict[tuple[str, str], dict[str, int]] = {
        (config, op): {} for config in ("full", "query_only", "pool_only") for op in ("OP1", "OP2")}
    for row in read_csv(OOF):
        target = float(row["target_average_K"])
        if target not in (11, 20):
            continue
        key = row["configuration"], "OP1" if target == 11 else "OP2"
        if key not in selected:
            raise ValueError("Unexpected saved configuration")
        qid = row["query_id"]
        if qid in selected[key]:
            raise ValueError("Duplicate query in saved configuration/OP")
        selected[key][qid] = int(row["policy_K"])
    assignments: dict[tuple[str, str], np.ndarray] = {}
    for key, mapping in selected.items():
        if set(mapping) != set(ids):
            raise ValueError(f"Saved query alignment/coverage fails for {key}")
        chosen = np.array([mapping[qid] for qid in ids], dtype=int)
        if not np.isin(chosen, BUDGETS).all():
            raise ValueError("Saved assignment outside K domain")
        if key[0] == "full":
            expected = np.array([int(row[f"K_pred_{key[1].lower()}"]) for row in rows])
            if not np.array_equal(chosen, expected):
                raise ValueError("Full saved K differs from verified canonical assignment")
        assignments[key] = chosen
    p3 = read_json(f"{PACKAGE}/audit/p3_baseline_verification/evidence/p3_manifest.json")
    if p3["execution"]["id"] != run_manifest["run_id"] or not p3["execution"]["output_hashes_verified"]:
        raise ValueError("Existing P3/current-run verification linkage differs")
    return ids, quality, assignments, {"development_counts": {"TRAIN": 647, "VALIDATION": 162},
            "query_alignment": "Exact ID-set match per configuration/OP, reordered explicitly by canonical ID",
            "oof_hash_match": next(key for key, value in observed.items() if value == saved_hash),
            "ablation_provenance": "Same manifested A1 OOF output; configuration feature groups and all 809 IDs checked",
            "current_execution": run_manifest["run_id"]}


def write_report(results: list[dict[str, Any]]) -> None:
    """Write concise interpretation, keeping primary and secondary roles fixed."""
    primary = results[0]
    interpretation = {
        "ABOVE": "The primary result supports adaptive allocation benefit above delta_C.",
        "BELOW": "The primary result does not support the required benefit threshold.",
        "INCONCLUSIVE": "The primary evidence is insufficient to establish benefit above or below delta_C.",
        "INFEASIBLE": "The primary target is infeasible; no successful primary Gate C conclusion is available.",
    }[primary["classification"]]
    table = ["| Configuration | OP / role | Mean K | Policy | Null | Gain | 95% CI | Cost | Gate C |",
             "|---|---|---:|---:|---:|---:|---|---|---|"]
    for row in results:
        table.append(f"| {row['configuration']} | {row['operating_point']} / {row['endpoint_role']} | "
                     f"{row['actual_mean_k']:.12f} | {row['policy_quality']:.12f} | {row['null_quality']:.12f} | "
                     f"{row['delta_C_estimate']:.12f} | [{row['ci95_low']:.12f}, {row['ci95_high']:.12f}] | "
                     f"{row['cost_status']} | {row['classification']} |")
    fixed = ["| Configuration | OP | Fixed-K reference | Policy minus Fixed-K | Absolute cost deviation | Cost match |",
             "|---|---|---|---:|---:|---|"]
    for row in results:
        fixed.append(f"| {row['configuration']} | {row['operating_point']} | Fixed-{row['fixed_k_reference']} | "
                     f"{row['policy_minus_fixed_k']:.12f} | {row['fixed_k_cost_deviation']:.12f} | {row['fixed_k_cost_status']} |")
    text = "\n".join([
        "# Approved Gate C — SciFact Development", "",
        "Research evidence: **exploratory**, 809 queries (647 TRAIN + 162 VALIDATION). "
        "Endpoint authority: user-confirmed Full OP1 primary, Full OP2 secondary; Query-only/Pool-only exploratory. "
        "The finalized statistical configuration is consumed directly and remains unchanged.", "",
        "## Primary conclusion", "", f"**Full OP1: {primary['classification']}.** {interpretation} "
        f"Gain={primary['delta_C_estimate']:.12f}, 95% CI [{primary['ci95_low']:.12f}, {primary['ci95_high']:.12f}], "
        "relative to delta_C=0.0025. BELOW need not mean negative gain; INCONCLUSIVE does not mean equivalence.", "",
        "## All approved endpoints", "", *table, "",
        "## Method and validation", "",
        "Saved assignments and Fixed-K outcomes were joined by query ID; no new predictions were made. "
        "pi_K=count(K_q=K)/809; null=sum_K pi_K*mean_q Q(q,K); gain=policy minus null. "
        "Each of 10,000 paired query resamples recomputes the full estimand via protocol.closed_form_difference. "
        "The shared paired_bootstrap helper resamples two identical row-index vectors, preserving query multiplicities "
        "and alignment with all Fixed-K outcomes. No precomputed difference vector or fixed null is bootstrapped. "
        "The 95% percentile CI uses the derived bootstrap stream from root 20261205. The same query draws are used "
        "across all six endpoints for common resampling; no additional hypothesis tests or Holm family are invented. "
        "Assignments/lambda remain fixed; models are not refitted. Cost feasibility requires absolute Mean K "
        "deviation <=0.1; infeasible targets receive INFEASIBLE, withholding the threshold verdict. "
        "Synthetic tests check recomputation with duplicated queries, constants, pairing, arithmetic and boundary equality.", "",
        "Full OP1/OP2 point components match the saved null-points addendum within 5e-13. "
        "Historical aggregate-across-common-target endpoints remain reference-only, not the newly approved primary. "
        "Historical A1 used 2,000 draws and some paths froze precomputed differences; these new CIs need not match. "
        "Expected-null identity does not establish CI equivalence; no legacy permutation implementation was executed.", "",
        "## Fixed-K comparisons — separate descriptive question", "", *fixed, "",
        "OP1 versus Fixed-10 is not cost-matched at the approved tolerance. These differences are descriptive, "
        "without new Fixed-K hypothesis tests or confidence intervals. Mean K is a workload proxy, not direct latency.", "",
        "## Next hypothesis-selection stage and limitations", "",
        "Use the Full OP1 result without promoting a favorable secondary/ablation result. Existing P4 allocation "
        "decompositions and P5 level bounds motivate examining whether Hard-probability/label learning targets "
        "misalign with realized marginal quality gain and budget targeting. That is a direction for an explicitly "
        "registered hypothesis, not approval of a new model. Review the existing feature-to-error associations "
        "as descriptive evidence; over-allocation alone is not proof of waste or mis-targeting. "
        "Select the candidate hypothesis and meaningful delta_imp on research grounds, then assess candidate-specific "
        "MDE and Gate E6; neither is established here. Gate E, CT2.4 and Improvement 2B remain unauthorized.", "",
        "Current A1 output provenance is supported by its manifest/P3 chain, but historical P1 runner/fold mismatches "
        "and unexplained historical schema/score identity remain unresolved. Saved pooled-OOF lambda selection is "
        "batch-dependent; these CIs condition on saved policies and do not estimate retraining or full policy-selection "
        "uncertainty. Query-level bootstrap assumes suitable query sampling; secondary/ablation CIs are exploratory "
        "pointwise intervals. Approval after observing historical evidence does not confer confirmatory registration. "
        "No TEST artifacts, training, retrieval/reranking or other experiments were used. Historical files are unchanged. "
        "Exact inputs, component counts/proportions, seeds, commands, checks and output hashes are in the manifest/CSV.", "",
        "Sources: improvement/improvement_2/docs/group_approval_record.md; "
        "improvement/improvement_2/reports/p2_p3_finalization_report.md; "
        "results/cost_matched_analysis/gate_c_equivalence_audit.md; "
        "results/cost_matched_analysis/addendum_null_points.csv; "
        "results/allocation_analysis/allocation_error_analysis.md; results/level_bounds/level_rules.md; "
        "results/feature_to_error/missingness_provenance.md; "
        "results/targeting_analysis/mis_targeting/mis_targeting_report.md.", "",
    ])
    (OUT / "gate_c_report.md").write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    """Validate once, execute only the authorized saved-policy Gate C endpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.parse_args()
    if OUT.exists():
        raise FileExistsError("Approved output directory exists; refusing to overwrite")
    before = git_state()
    if before["branch"] != "mth/imp2_methodology_approval":
        raise ValueError("Unexpected branch")
    config = read_json(CONFIG)
    if hashes(CONFIG)["raw_sha256"] != CONFIG_SHA:
        raise ValueError("Authoritative configuration hash mismatch")
    if config["authority"]["approval_record_sha256"] not in hashes(APPROVAL).values():
        raise ValueError("Approval record hash mismatch")
    observed_table = hashes(CANONICAL)
    if (observed_table["raw_sha256"] != TABLE_RAW_SHA and
            observed_table["lf_normalized_sha256"] != TABLE_LF_SHA):
        raise ValueError("Canonical table hash mismatch")
    bootstrap_seed = validate_config(config)
    finalization = read_json(FINALIZATION)
    for path, info in finalization["outputs"].items():
        if info["raw_sha256"] != hashes(path)["raw_sha256"]:
            raise ValueError(f"Finalization output integrity mismatch: {path}")
    inputs = set(finalization["inputs"]) | {
        CONFIG, APPROVAL, FINALIZATION, CANONICAL, OOF, ADDENDUM,
        f"{RUN}/manifest.json", f"{PACKAGE}/reports/p2_p3_finalization_report.md",
        "results/cost_matched_analysis/gate_c_equivalence_audit.md",
        "results/allocation_analysis/allocation_error_analysis.md", "results/level_bounds/level_rules.md",
        "results/feature_to_error/missingness_provenance.md",
        "results/targeting_analysis/mis_targeting/mis_targeting_report.md",
    }
    input_hashes = {path: hashes(path) for path in sorted(inputs)}
    ids, quality, assignments, preflight = load_development()
    saved = {row["operating_point"]: row for row in read_csv(ADDENDUM)}
    for op in ("OP1", "OP2"):
        point = point_estimates(assignments["full", op], quality)
        for key, reference in (("policy_quality", "policy_quality"), ("null_quality", "null_quality_arithmetic"),
                               ("delta_C_estimate", "delta")):
            if abs(point[key] - float(saved[op][reference])) > POINT_TOLERANCE:
                raise ValueError(f"Saved Full {op} arithmetic fails: {key}")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SyntheticValidation)
    validation = unittest.TextTestRunner(verbosity=2).run(suite)
    if not validation.wasSuccessful():
        raise RuntimeError("Synthetic correctness validation failed; Gate C not executed")
    print("Preflight PASS: 809 aligned Development queries, six supported saved endpoints, integrity/arithmetic/synthetic validation passed", flush=True)
    results: list[dict[str, Any]] = []
    research = config["research"]
    for name in ("full", "query_only", "pool_only"):
        for op, target in config["cost"]["targets"].items():
            chosen = assignments[name, op]
            assessment = assess_cost_target(name, ids, chosen, target_mean_k=target,
                                            tolerance=config["cost"]["tolerance"])
            point = point_estimates(chosen, quality)
            boot = bootstrap_gain(ids, chosen, quality,
                                  n_resamples=research["bootstrap_resamples"], seed=bootstrap_seed,
                                  ci_method=research["confidence_interval_method"],
                                  confidence_level=research["confidence_level"])
            if abs(boot.point_estimate - point["delta_C_estimate"]) > 1e-13:
                raise ValueError("Bootstrap point estimate differs")
            low, high = boot.confidence_interval
            fixed_k = 10 if op == "OP1" else 20
            fixed = assess_cost_target(name, ids, chosen, target_mean_k=fixed_k,
                                      tolerance=config["cost"]["tolerance"])
            row = {"configuration": name, "operating_point": op,
                   "endpoint_role": "EXPLORATORY" if name != "full" else "PRIMARY" if op == "OP1" else "SECONDARY",
                   "n": len(ids), "target_mean_k": target, "actual_mean_k": assessment["actual_mean_k"],
                   "cost_deviation": assessment["absolute_deviation"], "cost_status": assessment["target_status"],
                   **{key: value for key, value in point.items() if key not in {"counts", "proportions"}},
                   "ci95_low": low, "ci95_high": high, "delta_C": config["gate_c"]["delta_C"],
                   "classification": classify(low, high, config["gate_c"]["delta_C"], assessment["target_status"] == "MATCH"),
                   "bootstrap_resamples": research["bootstrap_resamples"], "bootstrap_seed": bootstrap_seed,
                   "fixed_k_reference": fixed_k, "policy_minus_fixed_k": point["policy_quality"] - float(quality[:, np.searchsorted(BUDGETS, fixed_k)].mean()),
                   "fixed_k_cost_deviation": fixed["absolute_deviation"], "fixed_k_cost_status": fixed["target_status"],
                   "evidence_status": "DEVELOPMENT_EXPLORATORY"}
            for j, k in enumerate(BUDGETS):
                row[f"count_K{k}"] = point["counts"][j]
                row[f"pi_K{k}"] = point["proportions"][j]
            results.append(row)
            print(f"{name} {op}: gain={point['delta_C_estimate']:.12f}, CI=[{low:.12f},{high:.12f}], {row['classification']}", flush=True)
    if any(hashes(path) != recorded for path, recorded in input_hashes.items()):
        raise ValueError("An input changed during execution")
    OUT.mkdir(parents=True, exist_ok=False)
    with (OUT / "gate_c_results.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    write_report(results)
    manifest = {
        "status": "COMPLETE", "evidence_status": "DEVELOPMENT_EXPLORATORY",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "endpoint_specification": ENDPOINT_SPEC,
        "config_reference": CONFIG, "configuration_modified": False,
        "preflight": preflight, "inputs": input_hashes,
        "seeds": {"root": research["seed"], **dict(zip(research["seed_derivation"]["stream_order"], research["seed_derivation"]["derived_states"]))},
        "bootstrap_stream_use": "Same derived bootstrap seed per endpoint; identical query draws across six endpoints",
        "bootstrap": {"n_resamples": research["bootstrap_resamples"], "confidence_level": research["confidence_level"],
                      "method": research["confidence_interval_method"], "helper": "shared_helpers.paired_bootstrap",
                      "statistic": "protocol.closed_form_difference on resampled indices; pi and quality means recomputed",
                      "policy_refitting": False},
        "point_agreement": {"source": ADDENDUM, "absolute_tolerance": POINT_TOLERANCE, "Full_OP1_OP2": "PASS"},
        "validation": {"synthetic_unit_tests": validation.testsRun, "failures": 0, "errors": 0,
                       "alignment": "PASS", "configuration_integrity": "PASS", "full_estimand_resampling": "PASS"},
        "git_before_execution": before,
        "command": [sys.executable, "-B", str(Path(__file__).relative_to(ROOT)), "--execute"],
        "environment": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
                        "site_packages": "Existing .venv/Lib/site-packages via PYTHONPATH; no installation"},
        "script": {"path": Path(__file__).relative_to(ROOT).as_posix(), "hashes": hashes(Path(__file__).relative_to(ROOT).as_posix())},
        "input_integrity_after_execution": "All listed raw and LF-normalized hashes unchanged",
        "outputs": {path.relative_to(ROOT).as_posix(): hashes(path.relative_to(ROOT).as_posix())
                    for path in (OUT / "gate_c_results.csv", OUT / "gate_c_report.md")},
        "manifest_self_hashed": False, "exit_code": 0,
        "limitations": ["Historical P3 provenance gaps retained; no re-audit", "Saved-policy conditional inference, not retraining uncertainty",
                        "Secondary and ablation CIs pointwise exploratory", "Mean K is a cost proxy", "delta_imp, candidate, candidate-specific MDE and Gate E6 unresolved"],
        "restrictions": {"test_artifacts_accessed": False, "new_training_or_predictions": False,
                         "retrieval_or_reranking": False, "legacy_permutation": False, "gate_e_ct2_4_improvement_2b": False,
                         "historical_files_modified": False, "commit_or_push": False},
    }
    with (OUT / "manifest.json").open("x", encoding="utf-8", newline="\n") as handle:
        manifest["git_after_execution"] = git_state()
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
