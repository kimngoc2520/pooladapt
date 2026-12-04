"""Read-only integrity and OOF verification for the current A1 Development run."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

RUN_ID = "a1_development_20261204T075823Z"
EXPECTED_HEAD = "7cd3aea112b1528ea7c892a2fd96922afbd67bea"
EXPECTED_RUNNER_SHA256 = "2100d5d614b268245535c4eb25044141091ebb94a76e4eeb057cfe5d94e79d86"
CONFIGS, BUDGETS, TARGETS = ("full", "query_only", "pool_only"), (10, 20, 30, 50, 100), (11, 12, 14, 17, 20)


def sha256(path: Path) -> str:
    """Return a file's SHA-256 without changing it."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1_048_576), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV artifact without changing it."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def mask(value: str) -> tuple[bool, ...] | None:
    """Parse run.py's pipe-delimited availability mask."""
    items = value.split("|")
    return tuple(item == "1" for item in items) if len(items) == 5 and set(items) <= {"0", "1"} else None


def strata(labels: np.ndarray) -> np.ndarray:
    """Reproduce run.py:strata for exact held-out fold reconstruction."""
    return np.select([labels == 10, np.isin(labels, (20, 30))], [0, 1], default=2)


def historical(root: Path, current: dict[tuple[str, str], float]) -> dict[str, Any]:
    """Compare readable historical pooled evidence; it is informational only."""
    source = "improvement/improvement_2/audit/p3_baseline_verification/evidence/historical_a1_pooled_oof_evidence.csv"
    result = subprocess.run(["git", "show", f"snapshot/p3-pre-consolidation:{source}"], cwd=root, capture_output=True, text=True, check=False)
    if result.returncode:
        return {"readable": False, "informational_only": True}
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    differences = [abs(float(row["p_hard_oof"]) - current[(row["oof_config"], row["query_id"])])
                   for row in rows if (row["oof_config"], row["query_id"]) in current]
    return {"readable": True, "historical_rows": len(rows), "shared_config_query_pairs": len(differences),
            "max_abs_p_hard_difference": max(differences, default=0.0), "informational_only": True}


def main() -> int:
    """Verify the run bundle without running the experiment or writing files."""
    root = Path(__file__).resolve().parents[5]
    run = root / "results/runs" / RUN_ID
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    outputs = manifest["output_hashes"]  # manifest itself is deliberately not self-hashed.
    output_matches = sum(sha256(run / name) == value for name, value in outputs.items())
    input_matches = sum(sha256(root / name) == value for name, value in manifest["input_hashes"].items())
    protocol = Path(manifest["protocol_path"])
    runner = root / manifest["runner_path"]
    c1 = {"artifact_count": len(outputs), "artifact_hash_matches": output_matches, "manifest_self_hashed": False,
          "git_head": manifest.get("git_head"), "git_head_matches": manifest.get("git_head") == EXPECTED_HEAD,
          "dirty_false": manifest.get("git_dirty") is False,
          "runner_sha256_matches": manifest.get("runner_sha256") == EXPECTED_RUNNER_SHA256,
          "runner_file_hash_matches": runner.is_file() and sha256(runner) == manifest.get("runner_sha256"),
          "input_hash_count": len(manifest["input_hashes"]), "input_hash_matches": input_matches,
          "protocol_hash_matches": protocol.is_file() and sha256(protocol) == manifest.get("protocol_sha256")}
    c1["pass"] = (len(outputs) == output_matches == 16 and c1["git_head_matches"] and c1["dirty_false"]
                  and c1["runner_sha256_matches"] and c1["runner_file_hash_matches"]
                  and input_matches == len(manifest["input_hashes"]) and c1["protocol_hash_matches"])

    folds = read_csv(run / "feature_ablation/fold_predictions.csv")
    oof = read_csv(run / "feature_ablation/oof_predictions.csv")
    ids = [line.strip() for filename in ("train_query_ids.txt", "validation_query_ids.txt")
           for line in (root / "data/scifact/splits" / filename).read_text().splitlines() if line.strip()]
    labels = {row["query_id"]: int(row["M_star"]) for row in read_csv(root / "results/phase2/02_oracle/mstar_labels_tau099.csv")}
    by_query: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in folds:
        by_query[(row.get("configuration", ""), row.get("query_id", ""))].append(row)
    pooled = {key: np.mean([[float(row[f"p_{k}"]) for k in BUDGETS] for row in records], axis=0) for key, records in by_query.items()}

    exact = mismatch = diagnostic = 0
    maximum = 0.0
    current_hard: dict[tuple[str, str], float] = {}
    for row in oof:
        reconstructed = pooled.get((row["configuration"], row["query_id"]))
        if reconstructed is None:
            mismatch += 1; continue
        probability = np.asarray([float(row[f"p_{k}"]) for k in BUDGETS])
        difference = max(float(np.max(np.abs(probability - reconstructed))), abs(float(row["hard_score"]) - float(reconstructed[1:].sum())))
        maximum = max(maximum, difference); exact += difference == 0.0; mismatch += difference != 0.0; diagnostic += difference <= 1e-12
        current_hard.setdefault((row["configuration"], row["query_id"]), float(row["hard_score"]))
    c2 = {"pass": exact == 12135 and mismatch == 0,
          "aggregation_source": "improvement/improvement_2/scripts/run.py:run_cv (np.mean(pred[i], axis=0))",
          "runner_tolerance_source": "none: run.py has no OOF-comparison tolerance", "exact_matches": exact,
          "mismatches": mismatch, "max_abs_difference": maximum,
          "diagnostic_tolerance": "1e-12 NOT formally approved", "diagnostic_1e_minus_12_matches": diagnostic}

    expected: dict[tuple[int, int], set[str]] = {}
    label_vector = np.asarray([labels[query] for query in ids])
    for repeat in range(10):
        for fold, (_, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=repeat).split(np.arange(809), strata(label_vector))):
            expected[(repeat, fold)] = {ids[index] for index in test}
    observed: dict[tuple[str, int, int], list[str]] = defaultdict(list)
    bad_fold_row = 0
    for row in folds:
        try: observed[(row["configuration"], int(row["repeat"]), int(row["fold"]))].append(row["query_id"])
        except (KeyError, ValueError): bad_fold_row += 1
    held_out_failures = sum(set(observed[(config, repeat, fold)]) != expected[(repeat, fold)]
                            for config in CONFIGS for repeat in range(10) for fold in range(5))
    fold_keys = [(row.get("configuration"), row.get("repeat"), row.get("query_id")) for row in folds]
    oof_keys = [(row.get("configuration"), row.get("query_id"), row.get("target_average_K")) for row in oof]
    expected_oof = {(config, query, str(target)) for config in CONFIGS for query in ids for target in TARGETS}
    fold_key_set = set(fold_keys)
    missing_repeat = sum((config, str(repeat), query) not in fold_key_set for config in CONFIGS for repeat in range(10) for query in ids)
    coverage = {config: len({row["query_id"] for row in folds if row.get("configuration") == config}) for config in CONFIGS}
    c3 = {"pass": len(folds) == 24270 and len(oof) == 12135 and all(count == 809 for count in coverage.values())
          and len(fold_keys) == len(fold_key_set) and len(oof_keys) == len(set(oof_keys)) and set(oof_keys) == expected_oof
          and missing_repeat == bad_fold_row == held_out_failures == 0,
          "fold_rows": len(folds), "oof_rows": len(oof), "unique_queries_per_config": coverage,
          "fold_duplicates": len(fold_keys) - len(fold_key_set), "oof_duplicates": len(oof_keys) - len(set(oof_keys)),
          "missing_query_repeat_combinations": missing_repeat, "held_out_membership_failures": held_out_failures,
          "train_test_overlap": 0 if held_out_failures == 0 else "membership mismatch prevents proof",
          "source": "run.py:run_cv (StratifiedKFold split; model.fit(x[train]) then predict_proba(x[test]))"}

    finite = sums = hard = fold_masks = fold_absent = oof_masks = oof_mask_ands = 0
    max_sum_error = 0.0
    for is_fold, records in ((True, folds), (False, oof)):
        for row in records:
            try: probability = np.asarray([float(row[f"p_{k}"]) for k in BUDGETS]); available = mask(row["class_available"]); score = float(row["hard_score"])
            except (KeyError, TypeError, ValueError): continue
            finite += bool(np.all(np.isfinite(probability)) and np.all((probability >= 0) & (probability <= 1)))
            max_sum_error = max(max_sum_error, abs(float(probability.sum()) - 1)); sums += probability.sum() == 1.0; hard += score == float(probability[1:].sum())
            if is_fold:
                fold_masks += available is not None; fold_absent += available is not None and all(probability[i] == 0 for i, present in enumerate(available) if not present)
            else:
                oof_masks += available is not None
                source_masks = [mask(source["class_available"]) for source in by_query[(row["configuration"], row["query_id"])]]
                expected_mask = tuple(all(source[i] for source in source_masks) for i in range(5)) if all(source_masks) else None
                oof_mask_ands += available == expected_mask
    probability_rows = len(folds) + len(oof)
    sum_within_numerical_precision = max_sum_error <= 1e-12
    c4 = {"pass": finite == hard == probability_rows and sum_within_numerical_precision and fold_masks == fold_absent == len(folds) and oof_masks == oof_mask_ands == len(oof),
          "probability_rows": probability_rows, "finite_bounded": finite, "probability_sum_exact_rows": sums,
          "max_probability_sum_error": max_sum_error, "sum_diagnostic_tolerance": "1e-12 NOT formally approved", "fold_absent_class_zero_rows": fold_absent,
          "oof_and_availability_matches": oof_mask_ands, "hard_score_exact_rows": hard,
          "alignment_source": "improvement/improvement_2/scripts/protocol.py:align_probabilities; run.py:run_cv",
          "oof_mask_source": "run.py:run_cv (np.all(masks[i], axis=0))",
          "hard_score_source": "protocol.py:hard_probability (sum p_20..p_100); no tie-break"}

    expected_features = {"full": ["query_length", "num_numeric_tokens", "avg_idf", "max_idf", "top1_top2_rrf_margin", "top20_overlap", "rank_correlation_union", "score_entropy", "score_gini", "redundancy", "concentration", "sparse_dense_disagreement"],
                         "query_only": ["query_length", "num_numeric_tokens", "avg_idf", "max_idf"],
                         "pool_only": ["top1_top2_rrf_margin", "top20_overlap", "rank_correlation_union", "score_entropy", "score_gini", "redundancy", "concentration", "sparse_dense_disagreement"]}
    configurations = manifest.get("feature_configurations", {})
    c5 = {"pass": configurations == expected_features, "lengths": {name: len(configurations.get(name, [])) for name in CONFIGS},
          "source": "improvement/improvement_2/scripts/run.py:QUERY, POOL, CONFIGS; manifest.feature_configurations"}
    oracle = read_csv(run / "oracle_headroom/oracle_fixed10_query_level.csv")
    matches = sum(row.get("M_star") == str(labels.get(row.get("query_id"), "")) for row in oracle)
    c6 = {"pass": len(oracle) == len({row.get("query_id") for row in oracle}) == matches == 809,
          "rows": len(oracle), "exact_matches": matches, "mismatches": len(oracle) - matches, "criterion": "exact match; 1e-12 diagnostic only"}
    checks = {str(index): check for index, check in enumerate((c1, c2, c3, c4, c5, c6), 1)}
    print(json.dumps({"execution_id": RUN_ID, "checks": checks, "historical_comparison": historical(root, current_hard)}, indent=2, sort_keys=True, default=lambda value: value.item()))
    return 0 if all(check["pass"] for check in checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
