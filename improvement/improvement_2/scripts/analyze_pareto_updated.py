"""Build the development-only post-P5b exploratory Pareto summary.

This reporting step consumes saved P5a/P5b artifacts only.  It does not train,
predict, recompute levels, or access TEST-derived content.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "improvement" / "improvement_2"
EXPECTED_CANONICAL_LF = "645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f"
STATUS = "exploratory_owner_authorized_group_approval_pending"


def hashes(path: Path) -> dict[str, str]:
    """Return raw and CRLF-to-LF-normalized SHA-256 digests for *path*."""
    raw = path.read_bytes()
    return {
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "lf_normalized_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
    }


def recorded_hash_match(path: Path, recorded: dict[str, str]) -> str:
    """Compare a file with manifest hashes, preferring its raw-byte digest."""
    observed = hashes(path)
    if observed["raw_sha256"] in recorded.values():
        return "raw"
    if observed["lf_normalized_sha256"] in recorded.values():
        return "lf_normalized"
    return "MISMATCH"


def load_csv(path: Path) -> list[dict[str, str]]:
    """Load a UTF-8 CSV while preserving its declared column strings."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    """Write an LF-terminated UTF-8 CSV with a stable column order."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def git_state() -> tuple[str, bool, list[str]]:
    """Capture HEAD and working-tree status without modifying the repository."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    changes = subprocess.run(["git", "status", "--short"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
    return head, bool(changes), changes


def strictly_dominated(point: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return points strictly dominating *point* for lower-cost/higher-quality optimization."""
    return [
        other for other in candidates if other is not point
        and other["cost_mean_k"] <= point["cost_mean_k"]
        and other["quality_mean_ndcg10"] >= point["quality_mean_ndcg10"]
        and (other["cost_mean_k"] < point["cost_mean_k"] or other["quality_mean_ndcg10"] > point["quality_mean_ndcg10"])
    ]


def assign_frontier(points: list[dict[str, Any]], candidates: list[dict[str, Any]], field: str) -> None:
    """Populate one strict-dominance frontier label and deterministic dominator name."""
    for point in points:
        if point not in candidates:
            point[field] = "EXCLUDED"
            continue
        dominators = strictly_dominated(point, candidates)
        if not dominators:
            point[field] = "FRONTIER"
            continue
        chosen = min(dominators, key=lambda item: (item["cost_mean_k"], -item["quality_mean_ndcg10"], item["point_name"]))
        point[field] = "DOMINATED"
        point[f"{field}_dominated_by"] = chosen["point_name"]


def main() -> int:
    """Verify saved artifacts and create only the authorized updated-Pareto outputs."""
    out_dir = ROOT / "results" / "pareto_analysis" / "updated_after_p5b"
    if out_dir.exists():
        raise FileExistsError(f"output path already exists: {out_dir}")
    canonical = ROOT / "results" / "baseline_verification" / "query_level_table.csv"
    initial_dir = ROOT / "results" / "pareto_analysis"
    cost_dir = ROOT / "results" / "cost_matched_analysis"
    levels_dir = ROOT / "results" / "level_bounds"
    mde_dir = ROOT / "results" / "mde_analysis"
    manifests = {
        "p5a_pareto": initial_dir / "manifest.json", "p5a_cost": cost_dir / "manifest.json",
        "p5b_levels": levels_dir / "manifest.json", "p5b_mde": mde_dir / "manifest.json",
    }
    needed = [canonical, *manifests.values(), initial_dir / "pareto_points.csv", initial_dir / "pareto_frontier.csv", initial_dir / "pareto_status.csv", levels_dir / "level_results.csv", levels_dir / "level_status.csv"]
    missing = [str(path.relative_to(ROOT)) for path in needed if not path.is_file()]
    if missing:
        raise FileNotFoundError("BLOCKED: required P5b part-1 or P5a inputs missing: " + ", ".join(missing))
    head_before, dirty_before, changes_before = git_state()
    canonical_hashes = hashes(canonical)
    if canonical_hashes["lf_normalized_sha256"] != EXPECTED_CANONICAL_LF:
        raise ValueError("canonical table hash rule failed")

    manifests_json = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in manifests.items()}
    verification: dict[str, str] = {}
    for manifest_name, manifest in manifests_json.items():
        outputs = manifest.get("outputs", {})
        if not outputs:
            raise ValueError(f"{manifest_name} has no recorded outputs")
        base = manifests[manifest_name].parent
        for filename, recorded in outputs.items():
            path = base / filename
            if not path.is_file():
                verification[f"{manifest_name}:{filename}"] = "MISSING"
            else:
                verification[f"{manifest_name}:{filename}"] = recorded_hash_match(path, recorded)
    mismatches = {key: value for key, value in verification.items() if value in {"MISMATCH", "MISSING"}}
    if mismatches:
        raise ValueError("recorded artifact hash mismatch: " + json.dumps(mismatches, sort_keys=True))

    initial_points = load_csv(initial_dir / "pareto_points.csv")
    initial_frontier = {row["point_name"]: row["frontier_status"] for row in initial_points}
    level_rows = load_csv(levels_dir / "level_results.csv")
    level_status = {(row["operating_point"], row["level"]): row for row in load_csv(levels_dir / "level_status.csv")}
    valid_statuses = {"AVAILABLE", STATUS}
    points: list[dict[str, Any]] = []
    for row in initial_points:
        points.append({
            "point_name": row["point_name"], "operating_point": row["point_name"].rsplit(" ", 1)[-1] if row["point_name"].startswith("Current PoolAdapt") else "",
            "source": "Initial Pareto", "flag": "deployable", "cost_mean_k": float(row["cost_mean_k"]),
            "quality_mean_ndcg10": float(row["quality_mean_ndcg10"]), "status": row["status"],
            "initial_frontier_status": row["frontier_status"], "all_frontier_status": "", "all_frontier_status_dominated_by": "",
            "non_oracle_frontier_status": "", "non_oracle_frontier_status_dominated_by": "",
        })
    current_by_op = {point["operating_point"]: point for point in points if point["point_name"].startswith("Current PoolAdapt")}
    for row in level_rows:
        op, level = row["operating_point"], row["level"]
        status_row = level_status.get((op, level))
        if status_row is None or status_row["status"] not in valid_statuses:
            continue
        if level == "D":
            current = current_by_op.get(op)
            if current is None or abs(current["cost_mean_k"] - float(row["actual_mean_k"])) > 1e-12 or abs(current["quality_mean_ndcg10"] - float(row["mean_ndcg10_all"])) > 1e-12:
                raise ValueError(f"Level D {op} does not equal its saved Current PoolAdapt point")
            continue  # It is exactly the saved Current PoolAdapt point, with its P5a status.
        flag = "oracle (uses realized nDCG)" if level in {"A", "A*"} else "score-based, batch rank-matched"
        points.append({
            "point_name": f"Level {level} {op}", "operating_point": op, "source": "P5b part 1", "flag": flag,
            "cost_mean_k": float(row["actual_mean_k"]), "quality_mean_ndcg10": float(row["mean_ndcg10_all"]),
            "status": status_row["status"], "initial_frontier_status": "NOT ADDED (P5b pending)",
            "all_frontier_status": "", "all_frontier_status_dominated_by": "",
            "non_oracle_frontier_status": "", "non_oracle_frontier_status_dominated_by": "",
        })
    eligible = [point for point in points if point["status"] in valid_statuses]
    non_oracle = [point for point in eligible if not point["flag"].startswith("oracle")]
    assign_frontier(points, eligible, "all_frontier_status")
    assign_frontier(points, non_oracle, "non_oracle_frontier_status")
    columns = ["point_name", "operating_point", "source", "flag", "cost_mean_k", "quality_mean_ndcg10", "status", "initial_frontier_status", "all_frontier_status", "all_frontier_status_dominated_by", "non_oracle_frontier_status", "non_oracle_frontier_status_dominated_by"]
    out_dir.mkdir(parents=True)
    write_csv(out_dir / "pareto_points_updated.csv", points, columns)
    frontier_rows = [point for point in points if point["all_frontier_status"] == "FRONTIER" or point["non_oracle_frontier_status"] == "FRONTIER"]
    write_csv(out_dir / "pareto_frontier_updated.csv", frontier_rows, columns)

    initial_statuses = {row["item"]: row for row in load_csv(initial_dir / "pareto_status.csv")}
    status_rows = []
    for name in ("A", "A*", "B", "C", "D"):
        before = initial_statuses.get(f"Level {name}", {"status": "NOT PRESENT", "reason": "not listed"})
        after = "represented by Current PoolAdapt OP points; P5a point status retained" if name == "D" else STATUS
        status_rows.append({"item": f"Level {name}", "status_before": before["status"], "status_after": after, "reason": before["reason"]})
    for name in ("Cost-matched null Full target 11", "Cost-matched null Full target 20", "Latency", "Candidate-pair cost"):
        item = initial_statuses[name]
        status_rows.append({"item": name, "status_before": item["status"], "status_after": item["status"], "reason": item["reason"]})
    write_csv(out_dir / "pareto_status_updated.csv", status_rows, ["item", "status_before", "status_after", "reason"])

    all_frontier = [p["point_name"] for p in points if p["all_frontier_status"] == "FRONTIER"]
    non_oracle_frontier = [p["point_name"] for p in points if p["non_oracle_frontier_status"] == "FRONTIER"]
    initial_frontier_names = [name for name, value in initial_frontier.items() if value == "FRONTIER"]
    moved = [p["point_name"] for p in points if p["initial_frontier_status"] in {"FRONTIER", "DOMINATED"} and p["initial_frontier_status"] != p["all_frontier_status"]]
    table = "\n".join(f"| {p['point_name']} | {p['cost_mean_k']:.12g} | {p['quality_mean_ndcg10']:.12g} | {p['flag']} | {p['all_frontier_status']} | {p['non_oracle_frontier_status']} |" for p in points)
    analysis = f"""# Updated Quality-Cost Pareto after P5b

Technical execution status: COMPLETE for this read-only, exploratory aggregation. Research acceptance remains {STATUS}; group approval is pending.

| Point | Mean K | Mean nDCG@10 | Flag | All-points frontier | Non-oracle frontier |
|---|---:|---:|---|---|---|
{table}

Strict dominance uses lower mean K and higher mean nDCG@10, with at least one strict inequality and no tolerance. The all-points frontier is: {', '.join(all_frontier)}. The non-oracle frontier (deployable plus score-based points) is: {', '.join(non_oracle_frontier)}. This report makes no optimal-operating-point claim.

Level A and A* are oracle points using realized nDCG. Levels B and C are score-based, batch rank-matched: their assignments depend on the ranking of the whole batch and they are not directly deployable per query. Current PoolAdapt and Fixed-K are deployable. No cost-matched null point is present.
"""
    (out_dir / "pareto_analysis_updated.md").write_text(analysis, encoding="utf-8", newline="\n")
    comparison = f"""# Initial versus updated Pareto comparison

The Initial Pareto was created before P5b. Its all-points frontier was: {', '.join(initial_frontier_names)}. Because every Initial Pareto point was deployable, its non-oracle frontier was also: {', '.join(initial_frontier_names)}. The updated all-points frontier is: {', '.join(all_frontier)}; the updated non-oracle frontier is: {', '.join(non_oracle_frontier)}.

Before P5b, Levels A, A*, B, C, and D were PENDING. After P5b part 1, A/A*/B/C at OP1 and OP2 were added with status `{STATUS}`. Level D was not duplicated or upgraded: it is the existing Current PoolAdapt OP1/OP2 point and keeps its P5a status. Added points: {', '.join(p['point_name'] for p in points if p['source'] == 'P5b part 1')}.

Points moving between the initial all-points dominated/frontier classifications: {', '.join(moved) or 'none'}. The change follows from expanding the alternative set; at equal cost, oracle points trivially dominate lower-realized-quality alternatives. It must not be read as an improvement of the controller.

Remaining items: cost-matched null points are PENDING because no per-target expected-null mean nDCG and mean K were supplied; latency and candidate-pair cost are UNAVAILABLE for Development because known artifacts are TEST-derived and were not opened. Missing approvals/provenance: all OP-dependent outputs remain owner-authorized and exploratory with group approval pending; P3 provenance records Current A1 operating-point status, but no new controller provenance or prediction was created here.
"""
    (out_dir / "initial_vs_updated_comparison.md").write_text(comparison, encoding="utf-8", newline="\n")

    head_after, dirty_after, changes_after = git_state()
    output_files = [out_dir / name for name in ("pareto_points_updated.csv", "pareto_frontier_updated.csv", "pareto_status_updated.csv", "pareto_analysis_updated.md", "initial_vs_updated_comparison.md")]
    manifest = {
        "dataset_scope": "Development only; no TEST content accessed", "stage": "UPDATED_AFTER_P5B", "analysis_status": STATUS,
        "canonical_hashes": canonical_hashes, "canonical_line_endings": "working copy has CRLF; LF-normalized hash matches committed blob",
        "head_before": head_before, "pre_existing_worktree_changes": changes_before, "git_dirty_before": dirty_before,
        "before_capture_note": "before was captured by the agent at task start, not by an external snapshot",
        "git_dirty_after": dirty_after, "git_head_after": head_after, "git_status_after": changes_after,
        "inputs": {path.relative_to(ROOT).as_posix(): hashes(path) for path in [canonical, *manifests.values(), initial_dir / "pareto_points.csv", initial_dir / "pareto_frontier.csv", initial_dir / "pareto_status.csv", levels_dir / "level_results.csv", levels_dir / "level_status.csv"]},
        "input_output_hash_verification": verification, "level_status_list": list(level_status.values()),
        "script": hashes(Path(__file__)), "command": "python -m scripts.analyze_pareto_updated", "exit_code": 0,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "outputs": {path.name: hashes(path) for path in output_files},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
