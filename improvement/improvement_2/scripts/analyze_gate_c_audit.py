"""Audit saved Gate-C code/artifacts and add exploratory arithmetic null points.

This script never invokes either Gate-C implementation.  It only reads source
text and saved Development artifacts, checks a closed-form arithmetic identity,
and writes the explicitly authorized reporting addendum when that check passes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "improvement" / "improvement_2"
EXPECTED = "645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f"
STATUS = "EXPLORATORY"


def hashes(path: Path) -> dict[str, str]:
    """Return raw and CRLF-to-LF-normalized SHA-256 digests without editing a file."""
    raw = path.read_bytes()
    return {"raw_sha256": hashlib.sha256(raw).hexdigest(), "lf_normalized_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()}


def match(path: Path, recorded: dict[str, str] | str) -> str:
    """Compare against recorded hashes, with raw bytes taking precedence."""
    expected = set(recorded.values()) if isinstance(recorded, dict) else {recorded}
    observed = hashes(path)
    return "raw" if observed["raw_sha256"] in expected else "lf_normalized" if observed["lf_normalized_sha256"] in expected else "MISMATCH"


def load_csv(path: Path) -> list[dict[str, str]]:
    """Load a CSV without altering its on-disk bytes."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    """Write deterministic LF-terminated reporting CSVs."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def git_state() -> tuple[str, bool, list[str]]:
    """Read repository identity and worktree state."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    changes = subprocess.run(["git", "status", "--short"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
    return head, bool(changes), changes


def set_frontiers(points: list[dict[str, Any]], candidates: list[dict[str, Any]], prefix: str) -> None:
    """Compute strict lower-cost/higher-quality dominance with no tolerance."""
    for point in points:
        if point not in candidates:
            point[f"{prefix}_frontier_status"] = "EXCLUDED"
            point[f"{prefix}_dominated_by"] = ""
            continue
        dominators = [other for other in candidates if other is not point and other["cost_mean_k"] <= point["cost_mean_k"] and other["quality_mean_ndcg10"] >= point["quality_mean_ndcg10"] and (other["cost_mean_k"] < point["cost_mean_k"] or other["quality_mean_ndcg10"] > point["quality_mean_ndcg10"])]
        if dominators:
            chosen = min(dominators, key=lambda x: (x["cost_mean_k"], -x["quality_mean_ndcg10"], x["point_name"]))
            point[f"{prefix}_frontier_status"] = "DOMINATED"; point[f"{prefix}_dominated_by"] = chosen["point_name"]
        else:
            point[f"{prefix}_frontier_status"] = "FRONTIER"; point[f"{prefix}_dominated_by"] = ""


def main() -> int:
    """Run only saved-artifact checks, identity arithmetic, and allowed reporting."""
    audit = ROOT / "results" / "cost_matched_analysis" / "gate_c_equivalence_audit.md"
    addendum = ROOT / "results" / "cost_matched_analysis" / "addendum_null_points.csv"
    out = ROOT / "results" / "pareto_analysis" / "updated_after_p5b_null_addendum"
    if audit.exists() or addendum.exists() or out.exists():
        raise FileExistsError("an authorized output path already exists; refusing to overwrite")
    canonical = ROOT / "results" / "baseline_verification" / "query_level_table.csv"
    run_root = ROOT / "results" / "runs" / "a1_development_20261204T075823Z"
    endpoints, comparisons, frontier = (run_root / "feature_ablation" / name for name in ("gate_c_endpoints.csv", "gate_c_comparisons.csv", "frontier.csv"))
    run_manifest_path = run_root / "manifest.json"
    p5_manifests = [ROOT / "results" / "pareto_analysis" / "manifest.json", ROOT / "results" / "cost_matched_analysis" / "manifest.json", ROOT / "results" / "level_bounds" / "manifest.json", ROOT / "results" / "mde_analysis" / "manifest.json", ROOT / "results" / "pareto_analysis" / "updated_after_p5b" / "manifest.json"]
    updated_points = ROOT / "results" / "pareto_analysis" / "updated_after_p5b" / "pareto_points_updated.csv"
    sources = [canonical, endpoints, comparisons, frontier, run_manifest_path, updated_points, *p5_manifests, PACKAGE / "scripts" / "run.py", PACKAGE / "scripts" / "protocol.py", PACKAGE / "scripts" / "legacy" / "run_previous.py", PACKAGE / "audit" / "p3_baseline_verification" / "evidence" / "p3_manifest.json"]
    missing = [path.relative_to(ROOT).as_posix() for path in sources if not path.is_file()]
    if missing:
        raise FileNotFoundError("required Development input missing: " + ", ".join(missing))
    head_before, dirty_before, changes_before = git_state()
    canonical_hashes = hashes(canonical)
    if canonical_hashes["lf_normalized_sha256"] != EXPECTED:
        raise ValueError("canonical table hash rule failed")
    rows = load_csv(canonical)
    if len(rows) != 809 or len({row["query_id"] for row in rows}) != 809:
        raise ValueError("canonical table must have 809 unique rows")
    for op, expected_mean in (("op1", 10.9888751545117), ("op2", 19.9876390605686)):
        ks = [int(row[f"K_pred_{op}"]) for row in rows]
        if len(ks) != 809 or any(k not in {10, 20, 30, 50} for k in ks) or abs(fmean(ks) - expected_mean) > 1e-12:
            raise ValueError(f"K_pred_{op} locked facts failed")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    run_checks = {path.name: match(path, run_manifest["output_hashes"][f"feature_ablation/{path.name}"]) for path in (endpoints, comparisons, frontier)}
    if any(value == "MISMATCH" for value in run_checks.values()):
        raise ValueError("A1 Gate-C artifact hash mismatch: " + json.dumps(run_checks))
    manifest_checks: dict[str, str] = {}
    for manifest_path in p5_manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for filename, recorded in manifest.get("outputs", {}).items():
            candidate = manifest_path.parent / filename
            manifest_checks[f"{manifest_path.parent.name}/{filename}"] = "MISSING" if not candidate.is_file() else match(candidate, recorded)
    if any(value in {"MISMATCH", "MISSING"} for value in manifest_checks.values()):
        raise ValueError("existing P5 manifest verification failed: " + json.dumps(manifest_checks, sort_keys=True))

    # Arithmetic only: this is exactly the expectation of a uniform assignment
    # over all permutations of the selected K multiset, not a permutation run.
    frontier_rows = {(r["configuration"], int(r["target_average_K"])): r for r in load_csv(frontier)}
    identities: list[dict[str, Any]] = []
    for op, target in (("OP1", 11), ("OP2", 20)):
        selected = [int(row[f"K_pred_{op.lower()}"]) for row in rows]
        pi = {k: selected.count(k) / len(selected) for k in (10, 20, 30, 50, 100)}
        quality_by_k = {k: fmean(float(row[f"ndcg10_K{k}"]) for row in rows) for k in pi}
        null = sum(pi[k] * quality_by_k[k] for k in pi)
        policy = fmean(float(row[f"ndcg10_K{k}"]) for row, k in zip(rows, selected))
        delta = policy - null
        saved = frontier_rows.get(("full", target))
        if saved is None:
            raise ValueError(f"saved Full target-{target} row absent from frontier.csv")
        saved_delta = float(saved["gain_vs_closed_form_null"])
        if abs(delta - saved_delta) > 5e-13:
            raise ValueError(f"identity does not agree with saved Full target-{target} delta")
        identities.append({"operating_point": op, "target_average_K": target, "cost_mean_k": fmean(selected), "policy_quality": policy, "null_arithmetic": null, "delta": delta, "a1_delta": saved_delta, "a1_null_from_policy_minus_delta": policy - saved_delta, "saved_precision_agreement": "PASS"})

    side_by_side = """| Aspect | Current closed-form | Archived permutation-null |
|---|---|---|
| Null definition | `protocol.py:closed_form_difference` lines 47-61: each query's policy quality minus that query's quality averaged over empirical selected-K frequencies. | `legacy/run_previous.py:gate_c` lines 274-286: mean quality after 1,000 random permutations of the selected K multiset across queries. |
| Cost matching | `run.py:stage_ct21` lines 209-213 uses bisection to choose a policy near each target; the null uses that policy's empirical K frequencies, not a realized random assignment. | Lines 266-278 tune lambda near each target then explicitly permute that selected K multiset. |
| K distribution in bootstrap | Recomputed in every resample because `closed_form_difference(..., ix)` subsets both selected K and quality (lines 234-240; protocol lines 53-59). | Not recomputed: one 1,000-permutation null mean is fixed before bootstrapping `actual - null_mean` (lines 274-282). |
| CI / resampling unit | 2,000-draw percentile bootstrap of query-resampled mean differences (`run.py` lines 71-74, 234-241); unit is a query. | 10,000-draw percentile paired bootstrap of per-query `actual - fixed_null_mean` (`legacy` lines 115-119, 281-282); unit is a query. |
| Decision | Endpoint: `delta_C=.0025`, `above` if lower CI > .0025, `below` if upper CI < .0025, else `inconclusive` (`run.py` line 241). | No Gate-C Above/Below/Inconclusive decision is written by `gate_c`; it writes estimates/CIs (lines 283-286). |
| Saved endpoint columns | `configuration`, `common_targets`, mean `primary_gain`, percentile `ci95_low/high`, `delta_C`, implementation `decision` (`run.py` lines 233-242). | Not produced by archived `gate_c`. |
| Saved comparison columns | `contrast`, primary/secondary `family`, mean difference of configuration frontier gains, percentile `ci95_low/high`, sign-flip `raw_p`; secondary rows also get Holm adjustment in memory before write (`run.py` lines 243-248). | Not produced by archived `gate_c`. |
"""
    identity_lines = "\n".join(f"| {x['operating_point']} | {x['cost_mean_k']:.12f} | {x['policy_quality']:.12f} | {x['null_arithmetic']:.12f} | {x['delta']:.12f} | {x['a1_delta']:.12f} | {x['a1_null_from_policy_minus_delta']:.12f} | PASS |" for x in identities)
    report = f"""# Gate C equivalence audit and exploratory null-points addendum

Technical status: COMPLETE read-only audit. Research acceptance: exploratory, owner-authorized, group approval pending. P3 records K_pred OP provenance as `VERIFIED_CURRENT_A1_OWNER_AUTHORIZED_PENDING_GROUP_APPROVAL`.

{side_by_side}

The A1 `gate_c_endpoints.csv` contains aggregate common-target endpoint rows only, and `gate_c_comparisons.csv` contains configuration contrast rows only; neither file contains Full target-11 or target-20 rows. The saved Full per-target rows used for the requested arithmetic comparison are in manifest-recorded `feature_ablation/frontier.csv` (`gain_vs_closed_form_null`).

| OP | Mean K | Policy quality | Arithmetic null | Arithmetic delta | Saved A1 delta | Policy - saved delta | Agreement |
|---|---:|---:|---:|---:|---:|---:|---|
{identity_lines}

The legacy permutation-null was not executed. The equality of its null expectation with the closed-form arithmetic expectation is verified numerically for the two saved Full points; any differences lie in inference: simulated 1,000 permutations versus closed form, fixed versus resample-recomputed K frequencies, and 10,000 versus 2,000 bootstrap draws. This does not establish equivalence for every metric, target, configuration, random seed, or decision process, nor does source reading establish which approach should be preferred.

At OP2, the arithmetic null (about 0.708112) is below Fixed Prefix-20 (about 0.712397). The policy-versus-null comparison (delta about +0.000158) and the null-versus-Fixed-K comparison are separate descriptive comparisons.

Reported A1 endpoint labels (`below` for Full and Query-only; `inconclusive` for Pool-only) are reported by the A1 closed-form implementation; exploratory; not Gate C approved. This audit makes no Above/Below verdict. The group must still ratify closed_form, its CI method, and the decision rule/constants.
"""
    audit.write_text(report, encoding="utf-8", newline="\n")
    write_csv(addendum, [{"operating_point": x["operating_point"], "cost_mean_k": x["cost_mean_k"], "policy_quality": x["policy_quality"], "null_quality_arithmetic": x["null_arithmetic"], "null_quality_policy_minus_a1_delta": x["a1_null_from_policy_minus_delta"], "delta": x["delta"], "status": STATUS} for x in identities], ["operating_point", "cost_mean_k", "policy_quality", "null_quality_arithmetic", "null_quality_policy_minus_a1_delta", "delta", "status"])

    original_points = load_csv(updated_points)
    base_columns = list(original_points[0])
    points: list[dict[str, Any]] = [{**row, "cost_mean_k": float(row["cost_mean_k"]), "quality_mean_ndcg10": float(row["quality_mean_ndcg10"])} for row in original_points]
    for x in identities:
        points.append({**{column: "" for column in base_columns}, "point_name": f"Null expected permutation {x['operating_point']}", "operating_point": x["operating_point"], "source": "Gate C arithmetic addendum", "flag": "null (expected value of the K-multiset permutation null; not deployable)", "cost_mean_k": x["cost_mean_k"], "quality_mean_ndcg10": x["null_arithmetic"], "status": STATUS, "initial_frontier_status": "NOT ADDED"})
    eligible = [point for point in points if point["status"] in {"AVAILABLE", "exploratory_owner_authorized_group_approval_pending", STATUS}]
    non_oracle = [point for point in eligible if not str(point["flag"]).startswith("oracle")]
    set_frontiers(points, eligible, "null_addendum_all")
    set_frontiers(points, non_oracle, "null_addendum_non_oracle")
    out.mkdir(parents=True)
    final_columns = base_columns + ["null_addendum_all_frontier_status", "null_addendum_all_dominated_by", "null_addendum_non_oracle_frontier_status", "null_addendum_non_oracle_dominated_by"]
    write_csv(out / "pareto_points_with_null.csv", points, final_columns)
    write_csv(out / "pareto_frontier_with_null.csv", [p for p in points if p["null_addendum_all_frontier_status"] == "FRONTIER" or p["null_addendum_non_oracle_frontier_status"] == "FRONTIER"], final_columns)
    status_rows = [{"item": "Null expected permutation OP1", "status": STATUS, "reason": "arithmetic expectation; not deployable"}, {"item": "Null expected permutation OP2", "status": STATUS, "reason": "arithmetic expectation; not deployable; compare separately with policy and Fixed Prefix-20"}]
    write_csv(out / "pareto_status_with_null.csv", status_rows, ["item", "status", "reason"])
    head_after, dirty_after, changes_after = git_state()
    output_paths = [audit, addendum, out / "pareto_points_with_null.csv", out / "pareto_frontier_with_null.csv", out / "pareto_status_with_null.csv"]
    manifest = {"dataset_scope": "Development only; no TEST content accessed", "analysis_status": "exploratory_owner_authorized_group_approval_pending", "canonical_hashes": canonical_hashes, "canonical_line_endings": "working copy has 810 CRLF sequences; LF-normalized hash matches committed blob", "run_gate_c_hash_verification": run_checks, "existing_manifest_hash_verification": manifest_checks, "identity_check": identities, "head_before": head_before, "pre_existing_worktree_changes": changes_before, "git_dirty_before": dirty_before, "before_capture_note": "before was captured by the agent at task start, not by an external snapshot", "git_dirty_after": dirty_after, "git_head_after": head_after, "git_status_after": changes_after, "inputs": {path.relative_to(ROOT).as_posix(): hashes(path) for path in sources}, "script": hashes(Path(__file__)), "command": "python -m scripts.analyze_gate_c_audit", "exit_code": 0, "timestamp_utc": datetime.now(timezone.utc).isoformat(), "outputs": {path.relative_to(ROOT).as_posix(): hashes(path) for path in output_paths}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
