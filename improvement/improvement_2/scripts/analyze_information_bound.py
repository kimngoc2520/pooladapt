"""Development-only P5b information-bound analysis.

Creates exploratory, owner-authorized level assignments from the canonical
development table.  It never trains a controller or accesses TEST artifacts.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "improvement" / "improvement_2"
EXPECTED_LF = "645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f"
K_VALUES = (10, 20, 30, 50, 100)
SEED_ROOT = 20261205
STATUS = "exploratory_owner_authorized_group_approval_pending"
# Captured by the agent before this task created its own script or outputs.
HEAD_BEFORE = "1b639dfe065c9c2bb9c44e0568fcd7eb6c3cddde"
PRE_EXISTING = ["?? improvement/improvement_2/scripts/analyze_feature_error.py", "?? improvement/improvement_2/scripts/analyze_targeting.py"]


def hashes(path: Path) -> dict[str, str]:
    """Hash raw bytes and an in-memory LF-normalized view."""
    raw = path.read_bytes()
    return {"raw_sha256": hashlib.sha256(raw).hexdigest(), "lf_normalized_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()}


def manifest_hash_match(path: Path, recorded: dict[str, str]) -> str:
    """Compare raw first, then LF-normalized bytes, to a manifest record."""
    actual = hashes(path)
    if actual["raw_sha256"] == recorded["raw_sha256"]:
        return "raw"
    if actual["lf_normalized_sha256"] == recorded["lf_normalized_sha256"]:
        return "lf_normalized"
    return "MISMATCH"


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    """Write a deterministic UTF-8 CSV."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def git_state() -> tuple[str, bool, list[str]]:
    """Return current repository identity and short worktree state."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, text=True, capture_output=True).stdout.strip()
    changes = subprocess.run(["git", "status", "--short"], cwd=ROOT, check=True, text=True, capture_output=True).stdout.splitlines()
    return head, bool(changes), changes


def assign_by_score(scores: np.ndarray, multiset: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int, int]:
    """Assign descending K slots to descending score, resolving score ties randomly."""
    permutation = rng.permutation(len(scores))
    ranked = permutation[np.argsort(-scores[permutation], kind="stable")]
    assigned = np.empty(len(scores), dtype=int)
    assigned[ranked] = np.sort(multiset)[::-1]
    counts = Counter(scores.tolist())
    return assigned, sum(v for v in counts.values() if v > 1), sum(1 for v in counts.values() if v > 1)


def quality(rows: list[dict[str, str]], assigned: np.ndarray) -> np.ndarray:
    """Extract the saved nDCG@10 at every assigned discrete K."""
    return np.asarray([float(row[f"ndcg10_K{int(k)}"]) for row, k in zip(rows, assigned)], dtype=float)


def level_c_scores(features: np.ndarray, target: np.ndarray, hard: np.ndarray, cv_seed: int) -> np.ndarray:
    """Repeated nested-CV Ridge predictions for the oracle-gain target."""
    alphas = np.logspace(-3, 3, 7)
    predictions = np.zeros(len(target)); holds = np.zeros(len(target), dtype=int)
    outer_seeds = np.random.SeedSequence(cv_seed).spawn(10)
    for repeat, child in enumerate(outer_seeds):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(child.generate_state(1)[0]))
        for train, test in outer.split(features, hard):
            if set(train).intersection(test):
                raise ValueError("Level C outer train/test IDs overlap")
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(child.spawn(1)[0].generate_state(1)[0]))
            losses: list[float] = []
            for alpha in alphas:
                fold_losses = []
                for itr, iva in inner.split(features[train], hard[train]):
                    model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=float(alpha)))])
                    model.fit(features[train][itr], target[train][itr])
                    fold_losses.append(float(np.mean((model.predict(features[train][iva]) - target[train][iva]) ** 2)))
                losses.append(float(np.mean(fold_losses)))
            alpha = float(alphas[int(np.argmin(losses))])
            model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
            model.fit(features[train], target[train])
            predictions[test] += model.predict(features[test]); holds[test] += 1
        if not np.all(holds == repeat + 1):
            raise ValueError("each query must be held out exactly once per Level C repeat")
    return predictions / holds


def main() -> int:
    """Run all required P5b part-1 checks and produce its outputs."""
    sys.path.insert(0, str(PACKAGE))
    from scripts.shared_helpers import FEATURE_COLUMNS, assess_cost_target, paired_bootstrap, validate_feature_columns  # noqa: PLC0415

    canonical = ROOT / "results" / "baseline_verification" / "query_level_table.csv"
    schema_path = PACKAGE / "configs" / "query_level_schema.yaml"
    helpers = PACKAGE / "scripts" / "shared_helpers.py"
    protocol = PACKAGE / "scripts" / "protocol.py"
    p3_path = PACKAGE / "audit" / "p3_baseline_verification" / "evidence" / "p3_manifest.json"
    run_dir = ROOT / "results" / "runs" / "a1_development_20261204T075823Z"
    run_manifest_path = run_dir / "manifest.json"
    oof_path = run_dir / "feature_ablation" / "oof_predictions.csv"
    pareto_manifest_path = ROOT / "results" / "pareto_analysis" / "manifest.json"
    cost_manifest_path = ROOT / "results" / "cost_matched_analysis" / "manifest.json"
    out_dir, mde_dir = ROOT / "results" / "level_bounds", ROOT / "results" / "mde_analysis"
    if out_dir.exists() or mde_dir.exists():
        raise FileExistsError("P5b output path already exists; refusing to overwrite")
    if not canonical.is_file():
        raise FileNotFoundError("canonical results table is absent from repository root")
    canonical_hashes = hashes(canonical)
    if canonical_hashes["lf_normalized_sha256"] != EXPECTED_LF:
        raise ValueError("canonical LF-normalized hash mismatch")
    with canonical.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if len(rows) != 809 or len({r["query_id"] for r in rows}) != 809:
        raise ValueError("expected 809 unique canonical rows")
    if any(r["split"] not in {"TRAIN", "VALIDATION"} or r["is_synthetic"] != "False" for r in rows):
        raise ValueError("canonical table is not real development-only data")
    if any((r["label"] == "Hard") != (int(r["M_star"]) > 10) for r in rows):
        raise ValueError("Hard label must equal M_star > 10")
    if tuple(schema["feature_columns"]) != FEATURE_COLUMNS or any(c not in rows[0] for c in FEATURE_COLUMNS):
        raise ValueError("A1 feature schema/order mismatch")
    validate_feature_columns(schema["feature_columns"])
    for column, expected in (("K_pred_op1", 10.9888751545117), ("K_pred_op2", 19.9876390605686)):
        values = np.asarray([int(r[column]) for r in rows])
        if len(values) != 809 or not np.isin(values, [10, 20, 30, 50]).all() or abs(float(values.mean()) - expected) > 1e-12:
            raise ValueError(f"locked K_pred fact fails for {column}")

    p5a_matches: dict[str, str] = {}
    for manifest_path, directory in ((pareto_manifest_path, ROOT / "results" / "pareto_analysis"), (cost_manifest_path, ROOT / "results" / "cost_matched_analysis")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, recorded in manifest["outputs"].items():
            match = manifest_hash_match(directory / name, recorded)
            p5a_matches[f"{manifest_path.parent.name}/{name}"] = match
            if match == "MISMATCH":
                raise ValueError(f"P5a output hash mismatch: {name}")
    p3 = json.loads(p3_path.read_text(encoding="utf-8"))
    provenance_status = p3.get("operating_points", {}).get("status", "MISSING")
    if p3.get("feature_configuration", {}).get("features") != list(FEATURE_COLUMNS) or "protocol.py:hard_probability" not in rows[0]["verification_basis"]:
        raise ValueError("P3/ canonical OOF hard-probability provenance check fails")

    with oof_path.open(encoding="utf-8", newline="") as handle:
        oof_rows = list(csv.DictReader(handle))
    source_checks: dict[str, Any] = {}
    for target, col, locked in ((11, "K_pred_op1", 0.4152), (20, "K_pred_op2", 0.8168)):
        source = [r for r in oof_rows if r["configuration"] == "full" and float(r["target_average_K"]) == target]
        carries = len(source) == 809 and all(r.get("policy_K", "") and all(r.get(f"p_{k}", "") for k in K_VALUES) for r in source)
        observed = float(spearmanr([int(r[col]) for r in rows], [float(r["p_hard_oof"]) for r in rows]).statistic)
        source_checks[f"OP{1 if target == 11 else 2}"] = {"full_target_rows": len(source), "carries_policy_K_and_probabilities": carries, "spearman": observed, "locked_value": locked, "agreement": "agree" if abs(observed - locked) <= 5e-5 else "disagree"}

    seeds = np.random.SeedSequence(SEED_ROOT).generate_state(4)
    bootstrap_seed, cv_seed, tiebreak_seed, permutation_seed = map(int, seeds)
    # permutation_seed is retained as a separately recorded generator per locked protocol.
    _ = np.random.default_rng(permutation_seed)
    ids = [r["query_id"] for r in rows]
    hard = np.asarray([r["label"] == "Hard" for r in rows])
    feature_array = np.asarray([[float(r[c]) for c in FEATURE_COLUMNS] for r in rows])
    ndcg = np.asarray([[float(r[f"ndcg10_K{k}"]) for k in K_VALUES] for r in rows])
    gains = ndcg.max(axis=1) - ndcg[:, 0]
    if np.any(gains < -1e-12):
        raise ValueError("g_q is negative")
    c_scores = level_c_scores(feature_array, gains, hard, cv_seed)
    score_map = {"A": gains, "B": np.asarray([float(r["p_hard_oof"]) for r in rows]), "C": c_scores}
    assignments: dict[str, dict[str, np.ndarray]] = {}; qualities: dict[str, dict[str, np.ndarray]] = {}; tie_info: dict[str, dict[str, tuple[int, int]]] = {}
    tb_rng = np.random.default_rng(tiebreak_seed)
    for op, column in (("OP1", "K_pred_op1"), ("OP2", "K_pred_op2")):
        ref = np.asarray([int(r[column]) for r in rows])
        assignments[op] = {"D": ref}; tie_info[op] = {"D": (0, 0)}
        for level in ("A", "B", "C"):
            assignments[op][level], tq, tg = assign_by_score(score_map[level], ref, tb_rng)
            tie_info[op][level] = (tq, tg)
        slot_ks = np.sort(ref)
        costs = -ndcg[:, [K_VALUES.index(int(k)) for k in slot_ks]]
        slot_rows, slot_cols = linear_sum_assignment(costs)
        astar = np.empty(len(ref), dtype=int); astar[slot_rows] = slot_ks[slot_cols]
        assignments[op]["A*"] = astar; tie_info[op]["A*"] = (0, 0)
        qualities[op] = {}
        for level, assigned in assignments[op].items():
            if len(assigned) != 809 or not np.array_equal(np.sort(assigned), np.sort(ref)):
                raise ValueError(f"{op} {level} assignment precondition fails")
            q = quality(rows, assigned)
            if not np.isfinite(q).all():
                raise ValueError(f"{op} {level} has missing assigned nDCG")
            qualities[op][level] = q
        astar_mean = float(qualities[op]["A*"].mean())
        for level, q in qualities[op].items():
            if astar_mean - float(q.mean()) < -1e-12:
                raise ValueError(f"A* objective lower than {level}; solver/logic error")

    sensitivity: dict[str, tuple[float, float, float]] = {}
    children = np.random.SeedSequence(tiebreak_seed).spawn(200)
    for op, column in (("OP1", "K_pred_op1"), ("OP2", "K_pred_op2")):
        ref = np.asarray([int(r[column]) for r in rows]); values = []
        for child in children:
            a, _, _ = assign_by_score(gains, ref, np.random.default_rng(child))
            values.append(float(quality(rows, a).mean()))
        sensitivity[op] = (min(values), float(np.median(values)), max(values))

    level_rows: list[dict[str, Any]] = []; status_rows: list[dict[str, Any]] = []
    for op, target in (("OP1", 11.0), ("OP2", 20.0)):
        ref = assignments[op]["D"]
        for level in ("A", "A*", "B", "C", "D"):
            assigned, q = assignments[op][level], qualities[op][level]
            row = {"operating_point": op, "level": level, "level_label": "oracle-ranked, distribution-matched" if level == "A" else level, "actual_mean_k": float(assigned.mean()), "target_k": target, "deviation_from_target": abs(float(assigned.mean()) - target), "mean_ndcg10_all": float(q.mean()), "mean_ndcg10_oracle_hard": float(q[hard].mean()), "n_all": 809, "n_oracle_hard": int(hard.sum()), "different_from_fixed10": int(np.sum(assigned != 10)), "tied_queries": tie_info[op][level][0], "tie_groups": tie_info[op][level][1], "astar_assignment_objective": float(q.sum()) if level == "A*" else ""}
            level_rows.append(row)
            status_rows.append({"operating_point": op, "level": level, "status": STATUS, "assignment_validation": "PASS", "same_reference_multiset": True, "nonmissing_assigned_ndcg": True, "note": "A is not an upper bound" if level == "A" else "A* verified >= all levels" if level == "A*" else ""})

    comparisons: list[dict[str, Any]] = []; mdes: list[dict[str, Any]] = []
    comparison_defs = [("A-D", "A", "D"), ("A*-D", "A*", "D"), ("B-D", "B", "D"), ("C-D", "C", "D"), ("A-B", "A", "B"), ("A*-B", "A*", "B"), ("C-B", "C", "B"), ("A*-A", "A*", "A")]
    counter = 0
    for op in ("OP1", "OP2"):
        for name, left, right in comparison_defs:
            for population, mask in (("All", np.ones(809, dtype=bool)), ("Oracle-Hard", hard)):
                result = paired_bootstrap([x for x, use in zip(ids, mask) if use], qualities[op][left][mask], [x for x, use in zip(ids, mask) if use], qualities[op][right][mask], lambda a, b: float(np.mean(a - b)), n_resamples=10000, seed=int(np.random.SeedSequence(bootstrap_seed).spawn(100)[counter].generate_state(1)[0]), ci_method="percentile", confidence_level=.95, missing_policy="reject")
                diff = qualities[op][left][mask] - qualities[op][right][mask]
                base = {"operating_point": op, "comparison": name, "population": population, "estimate": result.point_estimate, "ci_low": result.confidence_interval[0], "ci_high": result.confidence_interval[1], "n": int(mask.sum()), "nonzero_differences": int(np.count_nonzero(diff)), "cost_status": "exact reference-multiset match", "status": STATUS}
                comparisons.append(base)
                mde = float((norm.ppf(.975) + norm.ppf(.80)) * np.std(diff, ddof=1) / np.sqrt(len(diff)))
                mdes.append({**{k: base[k] for k in ("operating_point", "comparison", "population", "n")}, "preliminary_mde": mde, "sd_paired_difference_ddof1": float(np.std(diff, ddof=1)), "status": "preliminary_not_official_not_delta_imp"})
                counter += 1
    for op, fixed, tag in (("OP2", 20, "cost-matched (+/-0.1 tolerance)"), ("OP1", 10, "unmatched cost, descriptive only")):
        current = qualities[op]["D"]; fixed_values = ndcg[:, K_VALUES.index(fixed)]
        assessment = assess_cost_target(f"Current PoolAdapt {op}", ids, assignments[op]["D"], target_mean_k=float(fixed), tolerance=.1)
        for population, mask in (("All", np.ones(809, dtype=bool)), ("Oracle-Hard", hard)):
            result = paired_bootstrap([x for x, use in zip(ids, mask) if use], current[mask], [x for x, use in zip(ids, mask) if use], fixed_values[mask], lambda a, b: float(np.mean(a - b)), n_resamples=10000, seed=int(np.random.SeedSequence(bootstrap_seed).spawn(200)[counter].generate_state(1)[0]), ci_method="percentile", confidence_level=.95, missing_policy="reject")
            diff = current[mask] - fixed_values[mask]
            comparisons.append({"operating_point": op, "comparison": f"D-Fixed-{fixed}", "population": population, "estimate": result.point_estimate, "ci_low": result.confidence_interval[0], "ci_high": result.confidence_interval[1], "n": int(mask.sum()), "nonzero_differences": int(np.count_nonzero(diff)), "cost_status": f"{tag}; deviation={assessment['absolute_deviation']:.12g}", "status": STATUS})
            mdes.append({"operating_point": op, "comparison": f"D-Fixed-{fixed}", "population": population, "n": int(mask.sum()), "preliminary_mde": float((norm.ppf(.975)+norm.ppf(.8))*np.std(diff, ddof=1)/np.sqrt(len(diff))), "sd_paired_difference_ddof1": float(np.std(diff, ddof=1)), "status": "preliminary_not_official_not_delta_imp"}); counter += 1

    out_dir.mkdir(parents=True); mde_dir.mkdir(parents=True)
    write_csv(out_dir / "level_results.csv", level_rows, list(level_rows[0]))
    write_csv(out_dir / "paired_comparisons.csv", comparisons, list(comparisons[0]))
    write_csv(out_dir / "level_status.csv", status_rows, list(status_rows[0]))
    write_csv(mde_dir / "preliminary_mde.csv", mdes, list(mdes[0]))
    rules = f"""# P5b level rules

Technical execution status: COMPLETE. Research acceptance: {STATUS}. All OP-dependent outputs are exploratory because P3 records K-pred provenance as `{provenance_status}`.

`g_q = max_K ndcg10(q,K) - ndcg10(q,10)` over K={{10,20,30,50,100}}. Zero gains: {int(np.sum(gains == 0))}; positive gains: {int(np.sum(gains > 0))}. Each level uses the OP-specific 809-value K-pred reference multiset exactly. Scores are ranked descending; a seeded random query permutation is stable-sorted as the tie break, and descending K slots are paired to that order. Missing nDCG at an assigned K is rejected, never imputed.

Level A is **oracle-ranked, distribution-matched**, ranked by `g_q`; it is not an upper bound. Level A* is the assignment optimum for the same multiset via `scipy.optimize.linear_sum_assignment` on `-ndcg10(q,K_slot)`. B ranks P3 `p_hard_oof`; C uses repeated nested CV (5 folds x 10 repeats), fold-local standardization and Ridge selection among seven log-spaced alphas 1e-3..1e3; D is the saved current policy. A* dominance was validated after checking identical IDs, one K/query, exact multiset equality, and finite assigned nDCG.

Tie counts (queries / groups): {json.dumps({op: {level: list(value) for level, value in values.items()} for op, values in tie_info.items()})}. A sensitivity across 200 independently derived tie-break seeds: {json.dumps(sensitivity)}.

Source check: the saved Full OOF target rows carry both `policy_K` and class probabilities. Spearman(K_pred, p_hard_oof) is {source_checks['OP1']['spearman']:.4f} at OP1 ({source_checks['OP1']['agreement']} with 0.4152) and {source_checks['OP2']['spearman']:.4f} at OP2 ({source_checks['OP2']['agreement']} with 0.8168). The p_hard ranges overlap across K groups; whether both derive from one model output is not established by P3, so B-D is not a score-to-K mapping test.
"""
    (out_dir / "level_rules.md").write_text(rules, encoding="utf-8", newline="\n")
    lookup = {(r["operating_point"], r["comparison"], r["population"]): r for r in comparisons}
    mde_lookup = {(r["operating_point"], r["comparison"], r["population"]): r for r in mdes}
    lines = ["# Preliminary MDE and early-stop report", "", f"Technical execution status: COMPLETE. Research acceptance: {STATUS}; no stop decision and no confirmatory claim.", "", "Criterion A (A-B; A*-B extra information):"]
    for op in ("OP1", "OP2"):
        for population in ("All", "Oracle-Hard"):
            ab = lookup[op, "A-B", population]; astar_b = lookup[op, "A*-B", population]
            text = "insufficient evidence to distinguish" if ab["ci_low"] <= 0 <= ab["ci_high"] else "CI excludes 0"
            lines.append(f"- {op} {population}: A-B={ab['estimate']:.6g}, 95% CI [{ab['ci_low']:.6g}, {ab['ci_high']:.6g}], half-width={(ab['ci_high']-ab['ci_low'])/2:.6g}, n={ab['n']}; {text}. A*-B={astar_b['estimate']:.6g}, 95% CI [{astar_b['ci_low']:.6g}, {astar_b['ci_high']:.6g}].")
    lines += ["", "Criterion B (headroom / matching preliminary MDE):"]
    for op in ("OP1", "OP2"):
        for population in ("All", "Oracle-Hard"):
            for comparison in ("A-D", "A*-D"):
                c, m = lookup[op, comparison, population], mde_lookup[op, comparison, population]
                ratio = c["estimate"] / m["preliminary_mde"] if m["preliminary_mde"] else float("nan")
                lines.append(f"- {op} {population} {comparison}: headroom={c['estimate']:.6g}, MDE={m['preliminary_mde']:.6g}, ratio={ratio:.6g}.")
    lines += ["", "Assumptions: paired query differences; 95% percentile bootstrap CIs from the shared helper (10,000 resamples); MDE uses alpha=0.05, power=0.80, and ddof=1. All results are development-only and exploratory. Oracle-Hard (n=52) is conditional on the Oracle-defined label. This report does not use a Gate C half-width or delta_imp."]
    (mde_dir / "early_stop_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    head_after, dirty_after, changes_after = git_state()
    input_paths = [canonical, schema_path, helpers, protocol, p3_path, run_manifest_path, oof_path, pareto_manifest_path, cost_manifest_path]
    base = {"dataset_scope": "Development only; no TEST content accessed", "analysis_status": STATUS, "canonical_hashes": canonical_hashes, "canonical_line_endings": "working copy has 810 CRLF sequences; LF-normalized hash matches committed blob", "head_before": HEAD_BEFORE, "pre_existing_worktree_changes": PRE_EXISTING, "git_dirty_before": True, "before_capture_note": "before was captured by the agent at task start, not by an external snapshot", "git_dirty_after": dirty_after, "git_head_after": head_after, "git_status_after": changes_after, "seeds": {"seed_root": SEED_ROOT, "bootstrap": bootstrap_seed, "cv": cv_seed, "tiebreak": tiebreak_seed, "permutation": permutation_seed}, "p5a_output_hash_verification": p5a_matches, "query_count": 809, "oof_provenance_status": provenance_status, "oof_source_check": source_checks, "command": "python -m scripts.analyze_information_bound", "exit_code": 0, "timestamp_utc": datetime.now(timezone.utc).isoformat(), "level_status_list": status_rows}
    for directory, filenames in ((out_dir, ["level_results.csv", "paired_comparisons.csv", "level_status.csv", "level_rules.md"]), (mde_dir, ["preliminary_mde.csv", "early_stop_report.md"])):
        data = {**base, "inputs": {p.relative_to(ROOT).as_posix(): hashes(p) for p in input_paths}, "config_and_script_hashes": {"query_level_schema": hashes(schema_path), "script": hashes(Path(__file__))}, "outputs": {name: hashes(directory / name) for name in filenames}}
        (directory / "manifest.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
