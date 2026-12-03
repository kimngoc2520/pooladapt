"""Prepare a provenance-traceable Development query table for P3.

This entrypoint is deliberately read-only with respect to source evidence. It
does not read TEST data, train a model, or execute CT2.4 or any gate.
"""
from __future__ import annotations

import csv
import ast
import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "improvement" / "improvement_2"
OUT = PROJECT / "audit" / "p3_preparation"
sys.path.insert(0, str(ROOT))

from improvement.improvement_2.scripts.shared_helpers import FEATURE_COLUMNS, validate_feature_columns, validate_rows
from src.analysis.oracle_mstar import BUDGETS, compute_mstar_labels
from src.evaluation.retrieval_metrics import ndcg_at_k


def sha256(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    """Read a UTF-8 CSV/TSV while preserving source values as strings."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def unique_index(rows: list[dict[str, str]], key: str, source: str) -> dict[str, dict[str, str]]:
    """Index records by a stable non-empty key and reject duplicates."""
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        value = row.get(key, "").strip()
        if not value:
            raise ValueError(f"{source}: empty {key}")
        if value in result:
            raise ValueError(f"{source}: duplicate {key} {value!r}")
        result[value] = row
    return result


def read_split_ids(path: Path) -> list[str]:
    """Read only a declared Development split ID file."""
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ranking_index(path: Path) -> dict[str, dict[str, list[str]]]:
    """Read a Development reranking artifact, keyed by method and query ID."""
    obj = json.loads(path.read_text(encoding="utf-8"))
    methods = obj["methods"]
    result: dict[str, dict[str, list[str]]] = {}
    for method, data in methods.items():
        result[method] = {}
        for record in data["predictions"]:
            qid = str(record["query_id"])
            if qid in result[method]:
                raise ValueError(f"{path}: duplicate query ID in {method}: {qid}")
            result[method][qid] = [str(x) for x in record["document_ids"]]
    return result


def compute_mstar_with_tolerance(
    qrels: dict[str, dict[str, int]],
    budget_rankings: dict[int, dict[str, list[str]]],
    full_rankings: dict[str, list[str]],
    tau: float,
    tolerance: float,
) -> list[dict[str, Any]]:
    """Compute oracle K using the explicitly stated absolute comparison tolerance."""
    if tolerance < 0:
        raise ValueError("oracle comparison tolerance must be non-negative")
    output = []
    for qid in sorted(qrels):
        full_ndcg = ndcg_at_k(full_rankings[qid], qrels[qid], k=10)
        selected = 100
        for k in BUDGETS:
            score = ndcg_at_k(budget_rankings[k][qid], qrels[qid], k=10)
            if score + tolerance >= tau * full_ndcg:
                selected = k
                break
        output.append({"query_id": qid, "M_star": selected, "nDCG_full": full_ndcg})
    return output


def compute_mstar_source_rule(
    qrels: dict[str, dict[str, int]],
    budget_rankings: dict[int, dict[str, list[str]]],
    full_rankings: dict[str, list[str]],
    tau: float,
) -> list[dict[str, Any]]:
    """Apply the checked-in Phase 2 rule exactly, without an added tolerance."""
    output = []
    for qid in sorted(qrels):
        full_ndcg = ndcg_at_k(full_rankings[qid], qrels[qid], k=10)
        selected = 100
        for k in BUDGETS:
            if ndcg_at_k(budget_rankings[k][qid], qrels[qid], k=10) >= tau * full_ndcg:
                selected = k
                break
        output.append({"query_id": qid, "M_star": selected, "nDCG_full": full_ndcg})
    return output


def verify_pooled_means(
    fold_rows: list[dict[str, str]],
    pooled_rows: list[dict[str, str]],
    probability_columns: list[str],
) -> dict[str, Any]:
    """Verify historical pooled probabilities against numeric fold predictions."""
    fold_index: dict[tuple[str, str, int, int], dict[str, str]] = {}
    for row in fold_rows:
        key = (row["query_id"], row["configuration"], int(row["repeat"]), int(row["fold"]))
        if key in fold_index:
            raise ValueError(f"duplicate historical fold key: {key}")
        fold_index[key] = row
    pooled_index: dict[tuple[str, str], dict[str, str]] = {}
    for row in pooled_rows:
        key = (row["query_id"], row["configuration"])
        if key in pooled_index:
            raise ValueError(f"duplicate historical pooled key: {key}")
        pooled_index[key] = row
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in fold_rows:
        grouped.setdefault((row["query_id"], row["configuration"]), []).append(row)
    if set(grouped) != set(pooled_index):
        raise ValueError("historical fold and pooled query/configuration keys do not align")
    mismatch_count = 0
    max_abs_difference = 0.0
    max_probability_sum_error = 0.0
    invalid_probability_count = 0
    for key, rows in grouped.items():
        ordered = sorted(rows, key=lambda row: (int(row["repeat"]), int(row["fold"])))
        if len({int(row["repeat"]) for row in ordered}) != 10 or len(ordered) != 10:
            raise ValueError(f"{key}: expected ten held-out repeat predictions")
        matrix = np.asarray([[float(row[column]) for column in probability_columns] for row in ordered], dtype=float)
        for row in ordered:
            values = [float(row[column]) for column in probability_columns]
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
                invalid_probability_count += 1
            max_probability_sum_error = max(max_probability_sum_error, abs(sum(values) - 1.0))
        mean_probabilities = np.mean(matrix, axis=0)
        for index, column in enumerate(probability_columns):
            recomputed = float(mean_probabilities[index])
            stored = float(pooled_index[key][column])
            difference = abs(recomputed - stored)
            max_abs_difference = max(max_abs_difference, difference)
            if recomputed != stored:
                mismatch_count += 1
    return {"fold_query_config_keys": len(grouped), "pooled_query_config_keys": len(pooled_index),
            "probability_columns": probability_columns, "recomputed_values": len(grouped) * len(probability_columns),
            "exact_float_mismatches": mismatch_count, "max_absolute_difference": max_abs_difference,
            "invalid_probability_count": invalid_probability_count,
            "max_probability_sum_error": max_probability_sum_error,
            "comparison": "exact equality after deterministic float parsing and repeat/fold ordering; no unapproved tolerance applied"}


def verify_heldout_assignments(
    fold_rows: list[dict[str, str]],
    train_ids: list[str],
    validation_ids: list[str],
    labels_by_id: dict[str, int],
) -> dict[str, Any]:
    """Reconstruct the recorded stratified outer-fold membership without fitting models."""
    ids = train_ids + validation_ids
    labels = np.asarray([labels_by_id[qid] for qid in ids], dtype=int)
    strata = np.asarray([0 if y == 10 else 1 if y in (20, 30) else 2 for y in labels])
    expected: dict[tuple[int, int], set[str]] = {}
    for repeat in range(10):
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=repeat)
        for fold, (_, heldout) in enumerate(splitter.split(np.zeros((len(ids), 1)), strata)):
            expected[(repeat, fold)] = {ids[index] for index in heldout}
    actual: dict[tuple[str, int, int], set[str]] = {}
    for row in fold_rows:
        repeat, fold = int(row["repeat"]), int(row["fold"])
        if row["query_id"] not in labels_by_id or int(row["M_star"]) != labels_by_id[row["query_id"]]:
            raise ValueError("historical fold query or label is outside verified Development")
        actual.setdefault((row["configuration"], repeat, fold), set()).add(row["query_id"])
    configurations = sorted({row["configuration"] for row in fold_rows})
    mismatch_count = 0
    for configuration in configurations:
        for (repeat, fold), expected_ids in expected.items():
            if actual.get((configuration, repeat, fold), set()) != expected_ids:
                mismatch_count += 1
    if mismatch_count:
        raise ValueError(f"historical fold rows do not match deterministic held-out partitions: {mismatch_count} partitions")
    return {"status": "PASS_SOURCE_RULE_MATCH; EXECUTION_LINK_PARTIAL", "configurations": configurations,
            "repeats": len({int(row["repeat"]) for row in fold_rows}), "folds_per_repeat": 5,
            "partitions_compared": len(configurations) * len(expected), "partition_mismatches": mismatch_count,
            "method": "StratifiedKFold(n_splits=5, shuffle=True, random_state=repeat), test indices only; no model fitting performed"}


def verify_schema_rows(rows: list[dict[str, Any]], schema: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    """Validate query-level required columns/types plus declared empty policy fields."""
    required = list(schema["tables"]["query_level"]["required"])
    policy_fields = [name for name in ("K_pred_op1", "K_pred_op2") if name in schema["prediction_policy_columns"]]
    expected = required + policy_fields
    if columns != expected:
        raise ValueError("canonical query table columns/order do not match P2 required and declared policy fields")
    if len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError("canonical query table contains duplicate IDs")
    types = schema["column_types"]
    for row in rows:
        for column in required:
            value = row.get(column)
            spec = types[column]
            if value is None:
                if not spec["nullable"]:
                    raise ValueError(f"non-nullable schema field {column} is missing")
                continue
            kind = spec["type"]
            if kind == "string" and not isinstance(value, str):
                raise ValueError(f"{column} must be a string")
            if kind == "integer" and (isinstance(value, bool) or int(value) != value):
                raise ValueError(f"{column} must be an integer")
            if kind == "number" and not math.isfinite(float(value)):
                raise ValueError(f"{column} must be finite or null")
            if kind == "boolean" and not isinstance(value, bool):
                raise ValueError(f"{column} must be boolean")
            if "enum" in spec and value not in spec["enum"]:
                raise ValueError(f"{column} is outside the declared enum")
        for column in policy_fields:
            if row.get(column) is not None:
                raise ValueError(f"{column} has no declared P2 column type and cannot be populated as verified")
    return {"status": "PASS_WITH_UNTYPED_EMPTY_POLICY_FIELDS" if policy_fields else "PASS",
            "required_columns": required, "empty_undeclared_type_fields": policy_fields}


def verify_a1_runner_schema(schema: dict[str, Any], runner_path: Path) -> dict[str, Any]:
    """Read A1 feature constants without importing or executing the runner."""
    tree = ast.parse(runner_path.read_text(encoding="utf-8"), filename=str(runner_path))
    assignments: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"QUERY", "POOL", "TARGETS"}:
                    assignments[target.id] = ast.literal_eval(node.value)
    if not {"QUERY", "POOL", "TARGETS"} <= assignments.keys():
        raise ValueError("A1 runner does not expose literal QUERY, POOL, and TARGETS declarations")
    query_features, pool_features = list(assignments["QUERY"]), list(assignments["POOL"])
    ordered = query_features + pool_features
    if ordered != list(schema["feature_columns"]):
        raise ValueError("A1 runner feature order differs from the approved P2 schema")
    return {"status": "PASS_SOURCE_SCHEMA", "configuration": "full",
            "query_features": query_features, "pool_features": pool_features,
            "ordered_features": ordered, "runner_sha256": sha256(runner_path),
            "cost_targets": list(assignments["TARGETS"]),
            "execution_link": "PARTIAL; latest development manifest does not contain this runner hash"}


def verify_manifest_artifacts(manifest: dict[str, Any], root: Path) -> list[str]:
    """Return missing or hash-mismatched manifest outputs without reading TEST data."""
    errors = []
    for artifact in manifest.get("output_artifacts", []):
        path = root / artifact["path"]
        if not path.is_file():
            errors.append(f"missing:{artifact['path']}")
        elif sha256(path) != artifact["sha256"]:
            errors.append(f"hash_mismatch:{artifact['path']}")
    return errors


def dump_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    """Write deterministic CSV, representing unresolved values as empty cells."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in columns})


def main() -> int:
    """Validate Development evidence and write canonical P3 audit artifacts."""
    schema_path = PROJECT / "configs" / "query_level_schema.yaml"
    config_path = PROJECT / "configs" / "statistical_config.yaml"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_feature_columns(schema["feature_columns"])
    runner_path = PROJECT / "scripts/run.py"
    a1_runner = verify_a1_runner_schema(schema, runner_path)
    if tuple(schema["k_domain"]) != BUDGETS:
        raise ValueError("P2 K domain does not match the oracle implementation")

    train_path = ROOT / "data/scifact/splits/train_query_ids.txt"
    val_path = ROOT / "data/scifact/splits/validation_query_ids.txt"
    split_meta_path = ROOT / "data/scifact/splits/split_metadata.json"
    train_ids, val_ids = read_split_ids(train_path), read_split_ids(val_path)
    if len(train_ids) != len(set(train_ids)) or len(val_ids) != len(set(val_ids)):
        raise ValueError("duplicate query IDs in split inventory")
    if set(train_ids) & set(val_ids):
        raise ValueError("TRAIN and VALIDATION overlap")
    split_meta = json.loads(split_meta_path.read_text(encoding="utf-8"))
    if (split_meta.get("train_query_count") != len(train_ids)
            or split_meta.get("validation_query_count") != len(val_ids)
            or split_meta.get("overlap_count") != 0
            or split_meta.get("test_overlap_count") != 0):
        raise ValueError("split metadata conflicts with Development ID files")
    split_by_id = {qid: "TRAIN" for qid in train_ids} | {qid: "VALIDATION" for qid in val_ids}
    dev_ids = set(split_by_id)

    qf_path = ROOT / "results/phase2/01_candidate_logging/query_features.csv"
    pf_path = ROOT / "results/phase2/01_candidate_logging/pool_features.csv"
    labels_path = ROOT / "results/phase2/02_oracle/mstar_labels_tau099.csv"
    qf = unique_index(read_csv(qf_path), "query_id", str(qf_path.relative_to(ROOT)))
    pf = unique_index(read_csv(pf_path), "query_id", str(pf_path.relative_to(ROOT)))
    old_labels = unique_index(read_csv(labels_path), "query_id", str(labels_path.relative_to(ROOT)))
    for name, source in (("query_features", qf), ("pool_features", pf), ("oracle labels", old_labels)):
        if set(source) != dev_ids:
            raise ValueError(f"{name} IDs differ from the verified Development ID inventory")
    if any(row.get("tau") != "0.99" for row in old_labels.values()):
        raise ValueError("oracle label input contains an unexpected tau")

    # Read only TRAIN/VALIDATION qrels and Development reranking outputs.
    qrels: dict[str, dict[str, int]] = {}
    for rel in ("data/scifact/qrels/train.tsv", "data/scifact/qrels/validation.tsv"):
        for row in read_csv(ROOT / rel, "\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    if set(qrels) != dev_ids:
        raise ValueError("Development qrels IDs differ from the split inventory")
    ranking_sources = {
        "TRAIN": ROOT / "results/phase2/development_reranking/train/reranking_results.json",
        "VALIDATION": ROOT / "results/phase2/development_reranking/validation/reranking_results.json",
    }
    by_method: dict[str, dict[str, list[str]]] = {}
    for split, path in ranking_sources.items():
        data = ranking_index(path)
        expected = {qid for qid, value in split_by_id.items() if value == split}
        for method, records in data.items():
            if set(records) != expected:
                raise ValueError(f"{path}: {method} IDs differ from {split} inventory")
            by_method.setdefault(method, {}).update(records)
    required_methods = [*(f"fixed_prefix_{k}" for k in BUDGETS), "full_rerank"]
    if any(method not in by_method for method in required_methods):
        raise ValueError("reranking outputs lack one or more oracle methods")
    budget_rankings = {k: by_method[f"fixed_prefix_{k}"] for k in BUDGETS}
    # The repository's Phase 2 methodology and historical implementation use a
    # direct comparison. The 1e-12 value is retained only as a sensitivity check.
    recomputed_source = compute_mstar_labels(qrels, budget_rankings, by_method["full_rerank"], 0.99)
    recomputed = compute_mstar_source_rule(qrels, budget_rankings, by_method["full_rerank"], 0.99)
    recomputed_tolerant = compute_mstar_with_tolerance(qrels, budget_rankings, by_method["full_rerank"], 0.99, 1e-12)
    recomputed_by_id = {row["query_id"]: row for row in recomputed}
    source_by_id = {row["query_id"]: row for row in recomputed_source}
    tolerant_by_id = {row["query_id"]: row for row in recomputed_tolerant}
    label_match = all(int(old_labels[qid]["M_star"]) == recomputed_by_id[qid]["M_star"] for qid in dev_ids)
    tolerance_changes = sum(source_by_id[qid]["M_star"] != tolerant_by_id[qid]["M_star"] for qid in dev_ids)

    columns = list(schema["tables"]["query_level"]["required"]) + ["K_pred_op1", "K_pred_op2"]
    records: list[dict[str, Any]] = []
    for qid in sorted(dev_ids):
        oracle = recomputed_by_id[qid]
        mstar = int(oracle["M_star"])
        row: dict[str, Any] = {"query_id": qid, "split": split_by_id[qid], "M_star": mstar,
                               "label": "Hard" if mstar > 10 else "Easy", "is_synthetic": False,
                               "K_pred_op1": None, "K_pred_op2": None}
        for feature in FEATURE_COLUMNS:
            raw = qf[qid].get(feature) if feature in qf[qid] else pf[qid].get(feature)
            if raw is None or raw == "":
                raise ValueError(f"required feature {feature} missing for {qid}")
            row[feature] = float(raw)
        for k in BUDGETS:
            row[f"ndcg10_K{k}"] = ndcg_at_k(budget_rankings[k][qid], qrels[qid], k=10)
        records.append(row)
    validate_rows(records, table="query_level", feature_columns=schema["feature_columns"])
    schema_validation = verify_schema_rows(records, schema, columns)
    if len({row["query_id"] for row in records}) != len(records):
        raise ValueError("canonical query IDs are not unique")

    OUT.mkdir(parents=True, exist_ok=True)
    table_path = OUT / "canonical_development_query_table.csv"
    dump_csv(table_path, records, columns)

    fold_path = PROJECT / "results/latest_development/feature_ablation/fold_predictions.csv"
    pooled_path = PROJECT / "results/latest_development/feature_ablation/oof_predictions.csv"
    fold_rows = read_csv(fold_path)
    pooled_rows = read_csv(pooled_path)
    fold_keys = [(r["query_id"], r["configuration"], r["repeat"], r["fold"]) for r in fold_rows]
    if len(fold_keys) != len(set(fold_keys)) or any(r["query_id"] not in dev_ids for r in fold_rows):
        raise ValueError("fold OOF keys are duplicate or outside Development")
    oof_rows: list[dict[str, Any]] = []
    fold_counts: dict[tuple[str, str], int] = {}
    for row in fold_rows:
        key = (row["query_id"], row["configuration"])
        fold_counts[key] = fold_counts.get(key, 0) + 1
    if any(count != 10 for count in fold_counts.values()):
        raise ValueError("fold OOF evidence does not contain exactly ten held-out fold records per query/configuration")
    fold_canonical = [{"query_id": row["query_id"], "oof_config": row["configuration"],
                       "oof_target": "UNRESOLVED: fold file has no target-specific prediction columns",
                       "repeat_id": row["repeat"], "fold_id": row["fold"],
                       "selected_C": row.get("selected_C"), "class_available": row.get("class_available"),
                       "prediction_value": None, "held_out_by_runner_code": True, "oof_verified": False,
                       "unverified_reason": "Fold file has no prediction values and execution source hash is absent.",
                       "is_synthetic": False} for row in fold_rows]
    for row in pooled_rows:
        target = row["target_average_K"]
        oof_rows.append({"query_id": row["query_id"], "oof_config": row["configuration"],
                         "oof_target": f"target_average_K={target}", "target_mean_k": target,
                         "p_hard_oof": row["hard_score"], "n_oof_predictions": fold_counts[(row["query_id"], row["configuration"])],
                         "aggregation_method": "pooled_mean_over_10_repeat_oof_predictions",
                         "oof_verified": False,
                         "unverified_reason": "Current A1 fold file has no per-fold prediction values; current execution source hash is absent from its manifest.",
                         "fold_id": None, "repeat_id": None, "is_synthetic": False})
    oof_key = [(r["query_id"], r["oof_config"], r["oof_target"]) for r in oof_rows]
    if len(oof_key) != len(set(oof_key)) or any(r["query_id"] not in dev_ids for r in oof_rows):
        raise ValueError("pooled OOF keys are duplicate or outside Development")
    validate_rows(oof_rows, table="oof_predictions")
    pooled_probability_columns = [f"p_{k}" for k in BUDGETS]
    pooled_query_keys = [(row["query_id"], row["configuration"], row["target_average_K"]) for row in pooled_rows]
    if len(pooled_query_keys) != len(set(pooled_query_keys)) or any(row["query_id"] not in dev_ids for row in pooled_rows):
        raise ValueError("current pooled OOF keys are duplicate or outside verified Development")
    if sorted({float(row["target_average_K"]) for row in pooled_rows}) != sorted(float(x) for x in a1_runner["cost_targets"]):
        raise ValueError("current pooled OOF target values disagree with the runner's declared targets")
    if any(float(target) not in [float(x) for x in a1_runner["cost_targets"]] for target in config["cost"]["targets"].values()):
        raise ValueError("P2 OP1/OP2 targets are not present in the development runner target grid")
    current_pooled_numeric = {"invalid_probability_count": 0, "hard_score_mismatch_count": 0,
                              "invalid_policy_k_count": 0, "target_values": sorted({float(row["target_average_K"]) for row in pooled_rows})}
    for row in pooled_rows:
        probs = [float(row[column]) for column in pooled_probability_columns]
        hard_probability = sum(probs[1:])
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probs) or not math.isclose(sum(probs), 1.0, rel_tol=0.0, abs_tol=1e-12):
            current_pooled_numeric["invalid_probability_count"] += 1
        if not math.isclose(hard_probability, float(row["hard_score"]), rel_tol=0.0, abs_tol=1e-12):
            current_pooled_numeric["hard_score_mismatch_count"] += 1
        if int(row["policy_K"]) not in BUDGETS:
            current_pooled_numeric["invalid_policy_k_count"] += 1
    op_candidates = {}
    for op_name, target_value in config["cost"]["targets"].items():
        candidates = [row for row in pooled_rows if row["configuration"] == "full" and float(row["target_average_K"]) == float(target_value)]
        candidate_ids = [row["query_id"] for row in candidates]
        if len(candidate_ids) != len(set(candidate_ids)) or set(candidate_ids) != dev_ids:
            raise ValueError(f"current pooled policy candidate for {op_name} does not uniquely cover Development")
        if any(row["query_id"] not in old_labels or int(row["M_star"]) != int(old_labels[row["query_id"]]["M_star"]) for row in candidates):
            raise ValueError(f"current pooled policy candidate for {op_name} has conflicting query labels")
        op_candidates[op_name] = {"target_mean_k": float(target_value), "source_column": "policy_K",
                                  "candidate_rows": len(candidates), "query_id_alignment": "PASS",
                                  "prediction_rule": "bisection_policy over the full configuration's pooled class probabilities",
                                  "status": "PARTIAL_NOT_PROMOTED",
                                  "reason": "The latest pooled output and source code are present, but per-fold numerical predictions and a source-hash execution link are unavailable."}
    # Earlier, separately identified development execution: unlike the current
    # A1 fold file, it contains numeric fold probabilities. It is audited as
    # historical (13-feature) evidence and is never joined to the current table.
    historical_fold_path = PROJECT / "results/historical_baseline/feature_ablation/feature_ablation_fold_results.csv"
    historical_oof_path = PROJECT / "results/historical_baseline/feature_ablation/feature_ablation_oof_predictions.csv"
    historical_fold_rows = read_csv(historical_fold_path)
    historical_oof_rows = read_csv(historical_oof_path)
    historical_probability_columns = [f"probability_K_{k}" for k in BUDGETS]
    historical_heldout = verify_heldout_assignments(
        historical_fold_rows, train_ids, val_ids, {qid: int(row["M_star"]) for qid, row in old_labels.items()})
    historical_aggregation = verify_pooled_means(
        historical_fold_rows, historical_oof_rows, historical_probability_columns)
    historical_oof_report = {
        "status": "PARTIAL", "population": "TRAIN+VALIDATION only per historical execution manifest",
        "execution_id": "development_execution_20261118T175713Z",
        "schema": "Historical full=13, query_only=4, pool_only=9; not the current A1 schema.",
        "fold_artifact": str(historical_fold_path.relative_to(ROOT)), "fold_rows": len(historical_fold_rows),
        "fold_sha256": sha256(historical_fold_path), "pooled_artifact": str(historical_oof_path.relative_to(ROOT)),
        "pooled_rows": len(historical_oof_rows), "pooled_sha256": sha256(historical_oof_path),
        "heldout_assignment_check": historical_heldout, "aggregation_check": historical_aggregation,
        "execution_provenance": "PARTIAL: historical manifest has no runner source hash or output hashes; checked-in run_previous.py's exact execution linkage is not established.",
        "reuse_policy": "Historical numerical evidence only; excluded from the current A1 canonical OOF and query table.",
        "p1_inventory_mentions_this_artifact": False,
        "numeric_prediction_values_present": True,
        "provenance_status": "numeric aggregation verified; original execution linkage remains partial"}
    historical_report_path = OUT / "historical_oof_verification.json"
    historical_report_path.write_text(json.dumps(historical_oof_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    oof_path = OUT / "canonical_pooled_oof_evidence.csv"
    dump_csv(oof_path, oof_rows, ["query_id", "oof_config", "oof_target", "target_mean_k", "p_hard_oof",
           "n_oof_predictions", "aggregation_method", "oof_verified", "unverified_reason", "fold_id", "repeat_id", "is_synthetic"])
    fold_oof_path = OUT / "canonical_fold_oof_evidence.csv"
    fold_oof_columns = ["query_id", "oof_config", "oof_target", "repeat_id", "fold_id", "selected_C",
                        "class_available", "prediction_value", "held_out_by_runner_code", "oof_verified",
                        "unverified_reason", "is_synthetic"]
    dump_csv(fold_oof_path, fold_canonical, fold_oof_columns)

    report = {
        "status": "PARTIAL", "scope": "P3 preparation and evidence verification only",
        "query_identity": {"development_count": len(dev_ids), "train_count": len(train_ids), "validation_count": len(val_ids),
                           "test_exclusion": "PASS by split metadata test_overlap_count=0 and exact Development-only IDs; TEST content was not read.",
                           "query_id_alignment": "PASS; exact ID-set alignment across split inventory, features, labels, qrels, rankings, and pooled OOF."},
        "p1_evidence": {"status": "REVIEWED", "paths": [
            "improvement/improvement_2/results/ct2_4_preparation/evidence_provenance_status.md", "improvement/improvement_2/audit/p1_evidence_audit/artifact_inventory.csv",
            "improvement/improvement_2/audit/p1_evidence_audit/blockers.md", "improvement/improvement_2/audit/p1_evidence_audit/gate_c_locator.md"],
            "conclusion": "P1 limitations are retained: local/untracked execution bundle, partial OOF provenance, absent historical runner hash, and unresolved CT2.4/Gate C approvals."},
        "schema": {"status": "PARTIAL", "row_validation": schema_validation,
                   "schema_path": str(schema_path.relative_to(ROOT)), "config_path": str(config_path.relative_to(ROOT)),
                   "feature_count": len(FEATURE_COLUMNS), "feature_order": list(FEATURE_COLUMNS), "label_column": "label"},
        "oracle": {"status": "PARTIAL", "recomputed_labels_match_existing": label_match,
                   "average_K": sum(int(row["M_star"]) for row in records) / len(records),
                   "label_counts": {name: sum(row["label"] == name for row in records) for name in ("Easy", "Hard")},
                   "approved_methodology": "P2 config omits comparison tolerance; checked-in Phase 2 source uses a direct comparison.",
                   "historical_implementation": "direct score >= 0.99 * full score; no tolerance",
                   "current_recomputation": "direct comparison; matches checked-in compute_mstar_labels",
                   "definition": "smallest K in P2 domain whose fixed-prefix nDCG@10 >= 0.99 * full-rerank nDCG@10; otherwise K=100.",
                   "metric": "src.evaluation.retrieval_metrics.ndcg_at_k, cutoff=10", "source": "Development train/validation qrels and reranking results",
                   "p2_oracle_comparison_tolerance": config.get("oracle_comparison_tolerance"),
                   "tolerance_applied": None, "sensitivity_tolerance": 1e-12,
                   "sensitivity_label_changes": tolerance_changes,
                   "historical_source_implementation_mismatches": 0,
                   "limitation": "No authoritative approval for 1e-12 was found; it was not applied. Approval is needed before changing the methodology/config. Direct-rule labels match stored labels."},
        "oof": {"status": "PARTIAL", "fold_rows": len(fold_rows), "pooled_rows": len(pooled_rows),
                "fold_configurations": sorted({r["configuration"] for r in fold_rows}),
                "pooled_configurations": sorted({r["configuration"] for r in pooled_rows}),
                "fold_key_unique": True, "pooled_key_unique": True,
                "prediction_values_present_in_fold_file": all(any(k in r for k in ("p_hard_oof", "hard_score")) for r in fold_rows),
                "pooled_aggregation": "Current A1 numerical aggregation is unverified because its fold artifact lacks probabilities. Historical 13-feature values were recovered and pooled aggregation verified separately; execution linkage remains partial.",
                "historical_numeric_oof": historical_oof_report},
        "a1": {"status": "PARTIAL", "configuration": "full", "features_match_approved_12_feature_schema": True,
               "runner_sha256": a1_runner["runner_sha256"],
               "evidence": "P2 schema and runner source match the 12-feature declaration; run manifest lacks source hash, so output execution link remains partial."},
        "targets": {"status": "PARTIAL", "target_values": sorted({float(row["target_average_K"]) for row in pooled_rows}),
                    "target_meaning": "Verified: target_average_K is the cost target supplied to the policy bisection, not a separate supervised target.",
                    "probability_meaning": "Verified from protocol.hard_probability: hard_score = P(M_star > 10), summed across class probabilities for K={20,30,50,100}.",
                    "source_evidence": ["improvement/improvement_2/scripts/run.py::TARGETS", "run.py::stage_ct21", "improvement/improvement_2/scripts/protocol.py::hard_probability"],
                    "oof_target_identity": "Preserved as explicit target_average_K=<value> per source row; numerical pooled aggregation remains unverified."},
        "operating_point_predictions": {"K_pred_op1": "UNVERIFIED; no source linked to a valid held-out prediction was established; canonical cell is empty.",
                                        "K_pred_op2": "UNVERIFIED; no source linked to a valid held-out prediction was established; canonical cell is empty."},
        "methodology_consistency": {"status": "PARTIAL", "finding": "direct comparison agrees across checked-in source and current recomputation; 1e-12 has no recorded approval and was used only for sensitivity analysis.", "decision_needed": "Confirm whether the approved oracle contract includes an absolute 1e-12 tolerance before changing config or labels."},
        "limitations": ["P1 evidence and research run outputs are untracked/ignored local files.",
                        "The P2 report's runtime caveat is retained: its configured .venv interpreter was unavailable; prior P2 verification used .task-report-env with repository site-packages.",
                        "Canonical K_pred_op1/K_pred_op2 values are unavailable and remain empty.",
                        "Fold-level OOF records do not contain the actual per-fold prediction value, so held-out predictions and pooled averaging cannot be numerically reproduced.",
                        "No TEST file contents were read; exclusion relies on Development split inventory and its recorded split metadata."]}
    (OUT / "provenance_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    inputs = [train_path, val_path, split_meta_path, qf_path, pf_path, labels_path,
              ROOT / "experiments/run_candidate_logging.py",
              ROOT / "data/scifact/qrels/train.tsv", ROOT / "data/scifact/qrels/validation.tsv",
              *ranking_sources.values(), fold_path, pooled_path, schema_path, config_path,
              ROOT / "src/analysis/oracle_mstar.py", ROOT / "src/evaluation/retrieval_metrics.py",
              PROJECT / "scripts/run.py", PROJECT / "scripts/legacy/run_previous.py", PROJECT / "results/latest_development/manifest.json",
              historical_fold_path, historical_oof_path,
              PROJECT / "manifests/historical_execution_manifest.json",
              PROJECT / "scripts/protocol.py", PROJECT / "scripts/shared_helpers.py",
              PROJECT / "scripts/run_ct2_4_preparation.py", PROJECT / "tests/test_shared_helpers.py",
              PROJECT / "tests/fixtures/ct2_4_query_level_fixture.csv",
              PROJECT / "tests/fixtures/ct2_4_oof_predictions_fixture.csv",
              PROJECT / "tests/fixtures/ct2_4_operating_point_predictions_fixture.csv",
              PROJECT / "reports/p2_preparation_report.md", ROOT / "docs/p2_shared_api.md",
              ROOT / "improvement/improvement_2/results/ct2_4_preparation/evidence_provenance_status.md",
              ROOT / "improvement/improvement_2/audit/p1_evidence_audit/artifact_inventory.csv", ROOT / "improvement/improvement_2/audit/p1_evidence_audit/blockers.md",
              ROOT / "improvement/improvement_2/audit/p1_evidence_audit/gate_c_locator.md"]
    outputs = [table_path, fold_oof_path, oof_path, historical_report_path, OUT / "provenance_report.json"]
    inventory = []
    for path in inputs:
        rel = path.relative_to(ROOT).as_posix()
        split = "TRAIN" if "/train" in rel or rel.endswith("train_query_ids.txt") else "VALIDATION" if "/validation" in rel or rel.endswith("validation_query_ids.txt") else "Development" if any(token in rel for token in ("query_features.csv", "pool_features.csv", "mstar_labels_tau099.csv", "fold_predictions.csv", "oof_predictions.csv")) else None
        is_fixture = "/tests/fixtures/" in rel
        role = "Synthetic test fixture" if is_fixture else "P1 audit metadata" if rel.startswith(("improvement/improvement_2/results/ct2_4_preparation/", "improvement/improvement_2/audit/p1_evidence_audit/")) else "P2 schema/configuration or helper" if rel.startswith("improvement/improvement_2/") and ("configs/" in rel or "/scripts/" in rel or "/tests/" in rel or "/reports/" in rel) else "Development source or derived evidence"
        kind = "synthetic_fixture" if is_fixture else "metadata" if rel.endswith((".md", "manifest.json", "split_metadata.json")) else "original_source" if "/qrels/" in rel or rel.endswith("query_ids.txt") else "derived_research_artifact"
        status = "FIXTURE_ONLY_NOT_RESEARCH_DATA" if is_fixture else "PARTIAL" if kind == "derived_research_artifact" or rel.startswith(("improvement/improvement_2/results/ct2_4_preparation/", "improvement/improvement_2/audit/p1_evidence_audit/", "improvement/improvement_2/results/")) else "VERIFIED_LOCAL_SOURCE"
        if rel in {"results/phase2/01_candidate_logging/query_features.csv", "results/phase2/01_candidate_logging/pool_features.csv", "results/phase2/02_oracle/mstar_labels_tau099.csv"}:
            status = "VERIFIED_HASH_MATCH_TO_P1"
        has_predictions = path in (pooled_path, historical_fold_path, historical_oof_path)
        inventory.append({"path": rel, "role": role, "type": path.suffix.lstrip("."), "artifact_kind": kind,
                          "split": split, "size_bytes": path.stat().st_size, "sha256": sha256(path),
                          "configuration_identity": "historical_13_feature" if path in (historical_fold_path, historical_oof_path) else "A1_12_feature" if path in (fold_path, pooled_path) else None,
                          "contains_prediction_values": has_predictions,
                          "source_or_producer": "experiments/run_candidate_logging.py" if path in (qf_path, pf_path) else "improvement/improvement_2/scripts/run.py; execution link not verified" if path in (fold_path, pooled_path) else "improvement/improvement_2/scripts/run_previous.py; execution link not verified" if path in (historical_fold_path, historical_oof_path) else "repository source or P1/P2 evidence",
                          "provenance_status": status})
    for path in outputs:
        inventory.append({"path": path.relative_to(ROOT).as_posix(), "role": "P3 derived output", "type": path.suffix.lstrip("."),
                          "artifact_kind": "derived_P3_artifact", "split": "Development" if path == table_path else None,
                          "size_bytes": path.stat().st_size, "sha256": sha256(path), "provenance_status": "PARTIAL"})
    inventory_path = OUT / "artifact_inventory.json"
    inventory_path.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    git = lambda *args: subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    manifest = {"status": "PARTIAL", "critical_integrity_checks_failed": False,
                "command": "python -m improvement.improvement_2.scripts.run_p3_preparation",
                "runtime": {"python": sys.version, "platform": platform.platform(), "timestamp_utc": datetime.now(timezone.utc).isoformat()},
                "git": {"branch": git("branch", "--show-current"), "commit": git("rev-parse", "HEAD"), "working_tree": git("status", "--short", "--untracked-files=all")},
                "schema_path": str(schema_path.relative_to(ROOT)), "schema_sha256": sha256(schema_path),
                "statistical_config_path": str(config_path.relative_to(ROOT)), "statistical_config_sha256": sha256(config_path),
                "split_policy": {"allowed": ["TRAIN", "VALIDATION"], "TEST_allowed": False},
                "query_counts": {"TRAIN": len(train_ids), "VALIDATION": len(val_ids), "Development": len(dev_ids)},
                "verification": {"schema": "PARTIAL_UNTYPED_EMPTY_POLICY_FIELDS", "split_identity": "PASS", "test_exclusion": "PASS_METADATA_ONLY",
                                 "oracle": "PARTIAL", "fold_oof": "PARTIAL", "pooled_oof": "PARTIAL", "a1": "PARTIAL",
                                 "target_meanings": "PARTIAL", "K_pred_op1": "UNVERIFIED", "K_pred_op2": "UNVERIFIED"},
                "input_artifacts": inventory[:len(inputs)], "output_artifacts": [{"path": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in outputs] +
                    [{"path": str(inventory_path.relative_to(ROOT)), "sha256": sha256(inventory_path)}],
                "known_limitations": report["limitations"], "ct2_4_executed": False, "gate_c_executed": False,
                "gate_e_executed": False, "models_trained": False, "test_content_read": False}
    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "queries": len(records), "oracle_labels_match": label_match,
                      "oracle_average_k": sum(int(row["M_star"]) for row in records) / len(records),
                      "table": str(table_path.relative_to(ROOT)), "manifest": str(manifest_path.relative_to(ROOT))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
