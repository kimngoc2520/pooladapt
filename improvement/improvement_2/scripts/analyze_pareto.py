"""Create the development-only INITIAL_PRE_P5B Pareto and Gate-C summaries.

This script deliberately does not train models, produce predictions, or read
TEST-derived evaluation artifacts.  It is an exploratory, owner-authorized
reporting step whose inputs are the canonical development table and saved A1
Gate-C outputs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "improvement" / "improvement_2"
EXPECTED_CANONICAL_LF = "645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f"
K_VALUES = (10, 20, 30, 50, 100)
STATUS = "exploratory_owner_authorized_group_approval_pending"


def digest_bytes(value: bytes) -> str:
    """Return a lowercase SHA-256 digest for bytes."""
    return hashlib.sha256(value).hexdigest()


def hashes(path: Path) -> dict[str, str]:
    """Return raw and LF-normalized hashes without modifying the source file."""
    raw = path.read_bytes()
    return {"raw_sha256": digest_bytes(raw), "lf_normalized_sha256": digest_bytes(raw.replace(b"\r\n", b"\n"))}


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    """Write a UTF-8 CSV with a fixed schema."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def git_state() -> tuple[str, bool, list[str]]:
    """Capture repository identity and pre-existing worktree changes."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    changes = subprocess.run(["git", "status", "--short"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
    return head, bool(changes), changes


def append_provenance_verbatim(source: Path, destination: Path, source_hash: str) -> None:
    """Append provenance fields while preserving source CSV field bytes and EOLs."""
    raw = source.read_bytes()
    lines = raw.splitlines(keepends=True)
    if not lines:
        raise ValueError(f"empty Gate C source: {source}")
    source_name = source.relative_to(ROOT).as_posix().encode("utf-8")
    suffix = b"," + source_name + b"," + source_hash.encode("ascii") + b",exploratory_only"
    rendered: list[bytes] = []
    for number, line in enumerate(lines):
        body = line.rstrip(b"\r\n")
        ending = line[len(body):]
        if not body:
            rendered.append(line)
        elif number == 0:
            rendered.append(body + b",source_file,source_sha256,status" + ending)
        else:
            rendered.append(body + suffix + ending)
    if raw and not raw.endswith((b"\n", b"\r")):
        # The final source line had no terminator; retain that property.
        rendered[-1] = rendered[-1].rstrip(b"\r\n")
    destination.write_bytes(b"".join(rendered))


def quality_at_k(row: dict[str, str], k: int) -> float:
    """Read the saved query-level nDCG value at an allowed discrete K."""
    return float(row[f"ndcg10_K{k}"])


def main() -> int:
    """Validate inputs and write the explicitly authorized P5a artifacts."""
    canonical = ROOT / "results" / "baseline_verification" / "query_level_table.csv"
    schema = PACKAGE / "configs" / "query_level_schema.yaml"
    config = PACKAGE / "configs" / "statistical_config.yaml"
    p3_manifest_path = PACKAGE / "audit" / "p3_baseline_verification" / "evidence" / "p3_manifest.json"
    p3_report = PACKAGE / "audit" / "p3_baseline_verification" / "P3_FINAL_REPORT.md"
    protocol = PACKAGE / "audit" / "CT2_Experiment_Protocol.md"
    runner = PACKAGE / "scripts" / "run.py"
    protocol_py = PACKAGE / "scripts" / "protocol.py"
    endpoints = ROOT / "results" / "runs" / "a1_development_20261204T075823Z" / "feature_ablation" / "gate_c_endpoints.csv"
    comparisons = ROOT / "results" / "runs" / "a1_development_20261204T075823Z" / "feature_ablation" / "gate_c_comparisons.csv"
    run_manifest_path = ROOT / "results" / "runs" / "a1_development_20261204T075823Z" / "manifest.json"
    pareto_dir = ROOT / "results" / "pareto_analysis"
    cost_dir = ROOT / "results" / "cost_matched_analysis"
    tradeoff = ROOT / "docs" / "quality_cost_tradeoff.md"
    all_outputs = [pareto_dir, cost_dir, tradeoff]
    if any(path.exists() for path in all_outputs):
        raise FileExistsError("P5a output path already exists; refusing to overwrite")
    if not canonical.is_file():
        raise FileNotFoundError("results/baseline_verification/query_level_table.csv is required at repository root")

    canonical_hashes = hashes(canonical)
    if canonical_hashes["lf_normalized_sha256"] != EXPECTED_CANONICAL_LF:
        raise ValueError("canonical LF-normalized hash does not match the locked value")
    with canonical.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = json.loads(schema.read_text(encoding="utf-8"))["tables"]["query_level"]["required"]
    if not rows or any(column not in rows[0] for column in required):
        raise ValueError("canonical schema-required columns are absent")
    if len(rows) != 809 or len({row["query_id"] for row in rows}) != 809:
        raise ValueError("canonical table must contain exactly 809 unique records")
    if any(row["split"] not in {"TRAIN", "VALIDATION"} for row in rows):
        raise ValueError("canonical table contains a non-development split")
    if any(row["is_synthetic"] != "False" for row in rows):
        raise ValueError("canonical table must be real-only")

    # Use the established implementation, rather than reproducing its guard.
    sys.path.insert(0, str(PACKAGE))
    from scripts.shared_helpers import FEATURE_COLUMNS, validate_rows, validate_synthetic_output  # noqa: PLC0415
    typed_rows: list[dict[str, Any]] = []
    for row in rows:
        typed = dict(row)
        typed["is_synthetic"] = False
        typed["M_star"] = int(typed["M_star"])
        for name in FEATURE_COLUMNS:
            typed[name] = float(typed[name])
        for k in K_VALUES:
            typed[f"ndcg10_K{k}"] = float(typed[f"ndcg10_K{k}"])
        typed_rows.append(typed)
    validate_rows(typed_rows)
    validate_synthetic_output(typed_rows, pareto_dir / "pareto_points.csv")

    for name, expected in (("K_pred_op1", 10.9888751545117), ("K_pred_op2", 19.9876390605686)):
        values = [int(row[name]) for row in rows]
        if len(values) != 809 or any(value not in {10, 20, 30, 50} for value in values) or abs(fmean(values) - expected) > 1e-12:
            raise ValueError(f"locked {name} facts do not hold")

    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    endpoint_hashes, comparison_hashes = hashes(endpoints), hashes(comparisons)
    expected_endpoints = run_manifest["output_hashes"]["feature_ablation/gate_c_endpoints.csv"]
    expected_comparisons = run_manifest["output_hashes"]["feature_ablation/gate_c_comparisons.csv"]
    endpoint_match = "raw" if endpoint_hashes["raw_sha256"] == expected_endpoints else ("lf_normalized" if endpoint_hashes["lf_normalized_sha256"] == expected_endpoints else "MISMATCH")
    comparison_match = "raw" if comparison_hashes["raw_sha256"] == expected_comparisons else ("lf_normalized" if comparison_hashes["lf_normalized_sha256"] == expected_comparisons else "MISMATCH")
    if "MISMATCH" in {endpoint_match, comparison_match}:
        raise ValueError("A1 Gate C output hash mismatch")

    p3_manifest = json.loads(p3_manifest_path.read_text(encoding="utf-8"))
    op_provenance = p3_manifest.get("operating_points", {}).get("status") == "VERIFIED_CURRENT_A1_OWNER_AUTHORIZED_PENDING_GROUP_APPROVAL"
    head, dirty, pre_existing = git_state()
    pareto_dir.mkdir(parents=True)
    cost_dir.mkdir(parents=True)
    append_provenance_verbatim(endpoints, cost_dir / "cost_matched_results.csv", endpoint_hashes["raw_sha256"])
    append_provenance_verbatim(comparisons, cost_dir / "statistical_analysis.csv", comparison_hashes["raw_sha256"])

    points: list[dict[str, Any]] = []
    for k in K_VALUES:
        points.append({"point_name": f"Fixed Prefix-{k}", "policy_class": "deployable", "cost_mean_k": float(k), "quality_mean_ndcg10": fmean(quality_at_k(row, k) for row in rows), "target_mean_k": float(k), "absolute_target_deviation": 0.0, "status": "AVAILABLE", "frontier_status": "", "dominated_by": ""})
    for label, target in (("OP1", 11.0), ("OP2", 20.0)):
        column = f"K_pred_{label.lower()}"
        ks = [int(row[column]) for row in rows]
        points.append({"point_name": f"Current PoolAdapt {label}", "policy_class": "deployable", "cost_mean_k": fmean(ks), "quality_mean_ndcg10": fmean(quality_at_k(row, k) for row, k in zip(rows, ks)), "target_mean_k": target, "absolute_target_deviation": abs(fmean(ks) - target), "status": "AVAILABLE" if op_provenance else "NOT VERIFIABLE", "frontier_status": "", "dominated_by": ""})

    eligible = [point for point in points if point["status"] == "AVAILABLE"]
    for point in eligible:
        dominators = [other for other in eligible if other is not point and other["cost_mean_k"] <= point["cost_mean_k"] and other["quality_mean_ndcg10"] >= point["quality_mean_ndcg10"] and (other["cost_mean_k"] < point["cost_mean_k"] or other["quality_mean_ndcg10"] > point["quality_mean_ndcg10"])]
        if dominators:
            chosen = min(dominators, key=lambda other: (other["cost_mean_k"], -other["quality_mean_ndcg10"], other["point_name"]))
            point["frontier_status"] = "DOMINATED"
            point["dominated_by"] = chosen["point_name"]
        else:
            point["frontier_status"] = "FRONTIER"
    for point in points:
        if not point["frontier_status"]:
            point["frontier_status"] = "EXCLUDED"

    point_columns = ["point_name", "policy_class", "cost_mean_k", "quality_mean_ndcg10", "target_mean_k", "absolute_target_deviation", "status", "frontier_status", "dominated_by"]
    write_csv(pareto_dir / "pareto_points.csv", points, point_columns)
    write_csv(pareto_dir / "pareto_frontier.csv", [point for point in points if point["frontier_status"] in {"FRONTIER", "DOMINATED"}], point_columns)
    statuses = [{"item": point["point_name"], "status": point["status"], "reason": "development-only point"} for point in points]
    statuses += [
        {"item": "Cost-matched null Full target 11", "status": "PENDING", "reason": "endpoint file has aggregate common-target gain, not per-target expected-null mean nDCG and mean K"},
        {"item": "Cost-matched null Full target 20", "status": "PENDING", "reason": "endpoint file has aggregate common-target gain, not per-target expected-null mean nDCG and mean K"},
        *[{"item": f"Level {name}", "status": "PENDING", "reason": "P5b not executed; no estimate created"} for name in ("A", "A*", "B", "C", "D")],
        {"item": "Latency", "status": "UNAVAILABLE", "reason": "unavailable for Development (artifact is TEST-derived)"},
        {"item": "Candidate-pair cost", "status": "UNAVAILABLE", "reason": "unavailable for Development (artifact is TEST-derived)"},
    ]
    write_csv(pareto_dir / "pareto_status.csv", statuses, ["item", "status", "reason"])

    frontier = [point["point_name"] for point in points if point["frontier_status"] == "FRONTIER"]
    dominated = [f"{point['point_name']} <- {point['dominated_by']}" for point in points if point["frontier_status"] == "DOMINATED"]
    table = "\n".join(f"| {point['point_name']} | {point['cost_mean_k']:.12g} | {point['quality_mean_ndcg10']:.12g} | {point['status']} | {point['frontier_status']} |" for point in points)
    analysis = f"""# Initial Pareto (pre-P5b)

Technical execution status: COMPLETE for the authorized exploratory summary. Research acceptance: {STATUS}; group approval remains pending.

| Point | Mean K | Mean nDCG@10 | Status | Strict-dominance result |
|---|---:|---:|---|---|
{table}

Strict frontier members: {', '.join(frontier) or 'none'}. Dominated points: {'; '.join(dominated) or 'none'}.

OP2 and Fixed Prefix-20 have nearly equal costs; this is descriptive only and declares neither a winner nor a matched-budget conclusion. OP1 has no cost-matched Fixed-K; its deviation from target 11 is descriptive only. No utility function is approved, so this report makes no optimal-operating-point claim.

Current PoolAdapt OP outputs are labeled exploratory because P3 records their provenance as owner-authorized with group approval pending. Levels A, A*, B, C, and D are PENDING for P5b and are not estimated here. Candidate-pair cost and latency are unavailable for Development because the known artifact is TEST-derived and was not opened.
"""
    (pareto_dir / "pareto_analysis.md").write_text(analysis, encoding="utf-8", newline="\n")
    tradeoff.write_text(analysis, encoding="utf-8", newline="\n")

    cost_report = f"""# P5a exploratory cost-matched-null summary

Gate C selection: owner-locked `closed_form`, exploratory only; the config file still records `gate_c.implementation: null` and pending group approval. This is a read-only summary/copy, not a Gate C rerun or an implementation choice.

`cost_matched_results.csv` preserves the A1 endpoint schema and values with source provenance appended. `statistical_analysis.csv` preserves the separate A1 comparison schema and values with source provenance appended; the schemas were not merged. A1 labels are reported by the A1 closed-form implementation, exploratory, and not Gate-C-approved.

Implemented estimand: `run.py:stage_ct21` (lines 200-249) evaluates policy-minus-closed-form-null nDCG differences across feasible common targets. `protocol.py:closed_form_difference` (lines 64-78) computes the null as `quality @ empirical_selected_budget_frequencies`. Target matching uses lambda/bisection policies and a feasibility rule of absolute mean-K deviation at most 0.1. Inference uses 2,000 query bootstrap draws with the null recomputed in each resample; frontier/contrast p-values use 10,000 sign flips. The A1 endpoint decision compares a 95% CI to its own `delta_C=0.0025`; this report does not treat that value as `delta_imp`.

Not established as an approved procedure: group designation/approval, a registered null choice, registered seeds/repeats and inference, common-level aggregation, and an approved Gate-C decision rule. The endpoint file does not supply per-target expected-null mean nDCG and mean K for Full at targets 11 and 20, so no null Pareto points were created.
"""
    (cost_dir / "p5a_report.md").write_text(cost_report, encoding="utf-8", newline="\n")

    inputs = {path.relative_to(ROOT).as_posix(): hashes(path) for path in (canonical, schema, config, p3_manifest_path, p3_report, protocol, runner, protocol_py, endpoints, comparisons, run_manifest_path)}
    common = {"dataset_scope": "Development only; no TEST content accessed", "canonical_hashes": canonical_hashes, "canonical_line_endings": "working copy has 810 CRLF sequences; LF-normalized hash matches committed blob", "git_head": head, "git_dirty": dirty, "pre_existing_worktree_changes": pre_existing, "protocol_version": "draft", "gate_c_selection": "owner-locked closed_form; exploratory only; config value remains null", "analysis_status": "PARTIAL", "pareto_stage": "INITIAL_PRE_P5B", "p5b_status": "PENDING", "command": "python -m scripts.analyze_pareto", "exit_code": 0, "timestamp_utc": datetime.now(timezone.utc).isoformat(), "point_statuses": {row["item"]: row["status"] for row in statuses}}
    pareto_files = [pareto_dir / name for name in ("pareto_points.csv", "pareto_frontier.csv", "pareto_status.csv", "pareto_analysis.md")]
    cost_files = [cost_dir / name for name in ("cost_matched_results.csv", "statistical_analysis.csv", "p5a_report.md")]
    (pareto_dir / "manifest.json").write_text(json.dumps({**common, "inputs": inputs, "outputs": {path.name: hashes(path) for path in pareto_files}, "script": hashes(Path(__file__))}, indent=2) + "\n", encoding="utf-8")
    (cost_dir / "manifest.json").write_text(json.dumps({**common, "inputs": inputs, "gate_c_hash_match": {"endpoints": endpoint_match, "comparisons": comparison_match}, "outputs": {path.name: hashes(path) for path in cost_files}, "script": hashes(Path(__file__))}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
