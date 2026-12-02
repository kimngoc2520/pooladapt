"""P2 canonical data validation and generic statistical utilities.

These helpers are software infrastructure. They do not implement or select a
research procedure, and in particular contain no Gate C logic.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence, Any
import math

import numpy as np

FEATURE_COLUMNS = (
    "query_length", "num_numeric_tokens", "avg_idf", "max_idf",
    "top1_top2_rrf_margin", "top20_overlap", "rank_correlation_union",
    "score_entropy", "score_gini", "redundancy", "concentration",
    "sparse_dense_disagreement",
)
K_DOMAIN = (10, 20, 30, 50, 100)
OP_TARGETS = {"OP1": 11.0, "OP2": 20.0}
IDENTITY_FIELDS = {"query_id", "split"}
FORBIDDEN_PREDICTORS = IDENTITY_FIELDS | {"label", "M_star", "ndcg10_K10", "ndcg10_K20", "ndcg10_K30", "ndcg10_K50", "ndcg10_K100", "p_hard_oof", "K_pred_op1", "K_pred_op2"}


def validate_feature_columns(columns: Sequence[str]) -> None:
    """Require the exact A1 feature names and order, with no leakage fields."""
    if tuple(columns) != FEATURE_COLUMNS:
        raise ValueError("feature_columns must exactly match the ordered 12-feature A1 schema")
    if FORBIDDEN_PREDICTORS.intersection(columns):
        raise ValueError("identity, label, outcome, and prediction fields cannot be predictors")


def validate_rows(rows: Sequence[Mapping[str, Any]], table: str = "query_level", feature_columns: Sequence[str] = FEATURE_COLUMNS) -> None:
    """Validate development-only normalized records and their provenance markers."""
    if table not in {"query_level", "oof_predictions", "operating_point_predictions"}:
        raise ValueError(f"unknown canonical table: {table}")
    validate_feature_columns(feature_columns)
    if not rows:
        return
    synthetic = {row.get("is_synthetic") for row in rows}
    if None in synthetic or not synthetic <= {True, False}:
        raise ValueError("every canonical record must have boolean is_synthetic")
    if len(synthetic) != 1:
        raise ValueError("mixed real and synthetic inputs are prohibited")
    keys: list[tuple[Any, ...]] = []
    key_fields = {"query_level": ("query_id",), "oof_predictions": ("query_id", "oof_config", "oof_target"), "operating_point_predictions": ("query_id", "policy_id", "operating_point")}[table]
    for row in rows:
        if any(row.get(k) is None or row.get(k) == "" for k in key_fields):
            raise ValueError(f"key fields {key_fields} must be non-null")
        keys.append(tuple(row[k] for k in key_fields))
        if row.get("split") not in (None, "TRAIN", "VALIDATION"):
            raise ValueError("split must be TRAIN or VALIDATION; TEST is prohibited")
        if table == "query_level":
            if row.get("split") not in ("TRAIN", "VALIDATION"):
                raise ValueError("query_level split is required")
            if row.get("label") not in ("Easy", "Hard"):
                raise ValueError("label must be Easy or Hard")
            if row.get("M_star") is not None:
                mstar = int(row["M_star"])
                if mstar not in K_DOMAIN:
                    raise ValueError("M_star must be in the approved K domain")
                expected = "Hard" if mstar > 10 else "Easy"
                if row.get("label") != expected:
                    raise ValueError("label conflicts with Hard = (M_star > 10)")
            missing_features = [name for name in FEATURE_COLUMNS if name not in row]
            if missing_features:
                raise ValueError(f"missing A1 features: {missing_features}")
            for name in FEATURE_COLUMNS:
                if row[name] is not None and not math.isfinite(float(row[name])):
                    raise ValueError(f"{name} must be finite when present; missing values must remain explicit nulls")
            for field in (f"ndcg10_K{k}" for k in K_DOMAIN):
                if field in row and row[field] is not None and not math.isfinite(float(row[field])):
                    raise ValueError(f"{field} must be finite when present")
        if table == "oof_predictions":
            p = row.get("p_hard_oof")
            if p is not None and not 0 <= float(p) <= 1:
                raise ValueError("p_hard_oof must be in [0,1]")
            if row.get("oof_verified") is False and not str(row.get("unverified_reason") or "").strip():
                raise ValueError("unverified OOF record requires unverified_reason")
            if row.get("oof_verified") is True and not str(row.get("verification_basis") or "").strip():
                raise ValueError("verified OOF record requires verification_basis")
            if row.get("aggregation_method") is None or row.get("oof_config") is None or row.get("oof_target") is None:
                raise ValueError("OOF configuration, target, and aggregation method must be explicit")
            if str(row.get("aggregation_method", "")).lower().startswith("pooled") and (row.get("fold_id") is not None or row.get("repeat_id") is not None):
                raise ValueError("pooled OOF rows require null fold_id and repeat_id")
        if table == "operating_point_predictions":
            if row.get("operating_point") not in OP_TARGETS:
                raise ValueError("operating_point must be OP1 or OP2")
            if float(row.get("target_mean_k")) != OP_TARGETS[row["operating_point"]]:
                raise ValueError("target_mean_k does not match its stated planning target")
            if int(row.get("actual_k")) not in K_DOMAIN:
                raise ValueError("actual_k must be in the approved K domain")
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate key in {table}")


def validate_join_cardinality(left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]], selected: Mapping[str, str], right_key: Sequence[str]) -> list[dict[str, Any]]:
    """Select an explicit configuration/policy, then enforce many-to-one query joins."""
    if not selected:
        raise ValueError("explicit configuration/policy selection is required")
    chosen = [r for r in right if all(r.get(k) == v for k, v in selected.items())]
    ids = [r.get("query_id") for r in chosen]
    if len(ids) != len(set(ids)):
        raise ValueError(f"selected join is not many-to-one by {tuple(right_key)}")
    right_map = {r["query_id"]: r for r in chosen}
    output = []
    for row in left:
        match = right_map.get(row.get("query_id"))
        output.append({**row, **({f"right.{k}": v for k, v in match.items() if k != "query_id"} if match else {})})
    return output


def validate_synthetic_output(rows: Sequence[Mapping[str, Any]], output_path: str | Path) -> None:
    """Restrict synthetic output to test locations; reject mixed/missing markers."""
    if not rows:
        return
    flags = {row.get("is_synthetic") for row in rows}
    if None in flags or len(flags) != 1:
        raise ValueError("missing or mixed is_synthetic markers")
    # Anchor the allowlist to this package, not the caller's working directory.
    # resolve(strict=False) normalizes relative paths and Windows separators and
    # resolves existing symlink components before checking containment.
    test_root = (Path(__file__).resolve().parents[1] / "tests").resolve()
    path = Path(output_path).resolve()
    if flags == {True}:
        try:
            path.relative_to(test_root)
        except ValueError as exc:
            raise ValueError(f"synthetic data may only be written under {test_root}") from exc


@dataclass(frozen=True)
class BootstrapResult:
    point_estimate: float
    distribution: np.ndarray
    confidence_interval: tuple[float, float] | None
    confidence_interval_status: str
    query_ids: tuple[str, ...]


def paired_bootstrap(query_ids_a: Sequence[str], values_a: Sequence[Any], query_ids_b: Sequence[str], values_b: Sequence[Any], statistic: Callable[[np.ndarray, np.ndarray], float], *, n_resamples: int, seed: int, ci_method: str | None = None, confidence_level: float = 0.95, missing_policy: str = "reject", alignment_policy: str | None = None) -> BootstrapResult:
    """Resample aligned query IDs with paired multiplicities; CI is opt-in."""
    if not isinstance(n_resamples, int) or n_resamples <= 0 or not isinstance(seed, int):
        raise ValueError("n_resamples must be a positive integer and seed an integer")
    if len(set(query_ids_a)) != len(query_ids_a) or len(set(query_ids_b)) != len(query_ids_b):
        raise ValueError("duplicate query IDs are not allowed")
    a_map, b_map = dict(zip(query_ids_a, values_a)), dict(zip(query_ids_b, values_b))
    if len(a_map) != len(values_a) or len(b_map) != len(values_b):
        raise ValueError("query ID and observation lengths must match")
    set_a, set_b = set(a_map), set(b_map)
    if set_a != set_b:
        if alignment_policy != "intersection":
            raise ValueError("query populations differ; explicit alignment_policy='intersection' required")
        ids = sorted(set_a & set_b)
    else:
        ids = list(query_ids_a)
    if not ids:
        raise ValueError("no aligned query IDs")
    a, b = np.asarray([a_map[i] for i in ids], dtype=float), np.asarray([b_map[i] for i in ids], dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    if not valid.all():
        if missing_policy == "reject":
            raise ValueError("paired observations contain missing/non-finite values")
        if missing_policy != "drop_pairwise":
            raise ValueError("missing_policy must be reject or drop_pairwise")
        a, b = a[valid], b[valid]
        ids = [qid for qid, ok in zip(ids, valid) if ok]
        if not ids:
            raise ValueError("no valid paired observations")
    point = float(statistic(a, b))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        index = rng.integers(0, len(ids), size=len(ids))
        draws[i] = statistic(a[index], b[index])
    ci = None
    status = "NOT_CONFIGURED"
    if ci_method is not None:
        if ci_method != "percentile":
            raise ValueError("supported explicit CI method is percentile")
        if not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be in (0,1)")
        tail = (1 - confidence_level) / 2
        ci = (float(np.quantile(draws, tail)), float(np.quantile(draws, 1 - tail)))
        status = "CALCULATED"
    return BootstrapResult(point, draws, ci, status, tuple(ids))


def adjust_p_values(test_ids: Sequence[str], p_values: Sequence[float], *, method: str, missing_policy: str = "reject") -> list[dict[str, Any]]:
    """Apply explicitly selected Holm or Benjamini-Hochberg adjustment."""
    if len(test_ids) != len(p_values) or len(set(test_ids)) != len(test_ids):
        raise ValueError("test IDs must be unique and map one-to-one to p-values")
    if method not in {"holm", "bh"}:
        raise ValueError("method must explicitly be 'holm' or 'bh'")
    p = np.asarray(p_values, dtype=float)
    if not np.isfinite(p).all():
        if missing_policy != "drop_with_status":
            raise ValueError("non-finite p-values are rejected by default")
        raise ValueError("drop_with_status is intentionally not available without a family policy")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must lie in [0,1]")
    n = len(p); order = np.argsort(p, kind="stable"); adjusted = np.empty(n, dtype=float)
    if method == "holm":
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, (n - rank) * p[idx]); adjusted[idx] = min(1.0, running)
    else:
        sorted_adj = p[order] * n / np.arange(1, n + 1)
        sorted_adj = np.minimum.accumulate(sorted_adj[::-1])[::-1]
        adjusted[order] = np.minimum(1.0, sorted_adj)
    return [{"test_id": key, "p_value": float(p[i]), "adjusted_p_value": float(adjusted[i]), "method": method} for i, key in enumerate(test_ids)]


def assess_cost_target(policy_id: str, query_ids: Sequence[str], predicted_k: Sequence[int], *, target_mean_k: float, tolerance: float | None = None) -> dict[str, Any]:
    """Assess a named policy's realized mean K without using quality/outcomes."""
    if not policy_id or len(query_ids) != len(predicted_k) or len(set(query_ids)) != len(query_ids):
        raise ValueError("policy, unique query IDs, and one prediction per query are required")
    values = np.asarray(predicted_k)
    if not np.isin(values, K_DOMAIN).all():
        raise ValueError("predicted K must be in {10,20,30,50,100}; interpolation is prohibited")
    if not math.isfinite(float(target_mean_k)) or (tolerance is not None and (not math.isfinite(tolerance) or tolerance < 0)):
        raise ValueError("target must be finite and tolerance non-negative")
    mean = float(values.astype(float).mean())
    deviation = abs(mean - float(target_mean_k))
    status = "NOT_ASSESSED" if tolerance is None else ("MATCH" if deviation <= tolerance else "OUT_OF_TOLERANCE")
    return {"policy_id": policy_id, "n_queries": len(values), "actual_mean_k": mean, "target_mean_k": float(target_mean_k), "absolute_deviation": deviation, "tolerance": tolerance, "target_status": status}
