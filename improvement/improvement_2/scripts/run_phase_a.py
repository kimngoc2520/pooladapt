"""Read-only P3 Phase-A validation, except for the separate P3 manifest."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "improvement" / "improvement_2"
P3 = PROJECT / "audit" / "p3_baseline_verification"
TABLE = ROOT / "results" / "baseline_verification" / "query_level_table.csv"
RUN = ROOT / "results" / "runs" / "a1_development_20261204T075823Z"
sys.path.insert(0, str(ROOT))

from improvement.improvement_2.scripts.shared_helpers import validate_rows, validate_synthetic_output
from improvement.improvement_2.audit.p3_baseline_verification.scripts import verify_oof


def sha256(path: Path) -> str:
    """Return a file SHA-256 without changing the file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1_048_576), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV as strings without changing it."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def typed_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Coerce the fields required by the P2 schema validator."""
    output: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = dict(row)
        item["M_star"] = int(item["M_star"])
        item["is_synthetic"] = item["is_synthetic"] == "True"
        for name in ("query_length", "num_numeric_tokens", "avg_idf", "max_idf", "top1_top2_rrf_margin", "top20_overlap", "rank_correlation_union", "score_entropy", "score_gini", "redundancy", "concentration", "sparse_dense_disagreement", "ndcg10_K10", "ndcg10_K20", "ndcg10_K30", "ndcg10_K50", "ndcg10_K100"):
            item[name] = float(item[name])
        output.append(item)
    return output


def p1_expected() -> dict[str, str]:
    """Return the explicitly recorded P1 expected hashes, keyed by path."""
    path = PROJECT / "audit" / "p1_evidence_audit" / "artifact_inventory.csv"
    return {row["path"].replace("\\", "/"): row["sha256"].lower() for row in csv_rows(path)}


def main() -> int:
    """Validate canonical P3 evidence and write only evidence/p3_manifest.json."""
    rows = csv_rows(TABLE)
    typed = typed_rows(rows)
    validate_rows(typed, table="query_level")
    # This invokes the actual P2 guard on real-only canonical output.
    validate_synthetic_output(typed, TABLE)
    if len(rows) != 809 or len({row["query_id"] for row in rows}) != 809:
        raise ValueError("canonical table must contain 809 unique Development query IDs")
    if {row["split"] for row in rows} - {"TRAIN", "VALIDATION"}:
        raise ValueError("canonical table contains a non-Development split")
    with (RUN / "feature_ablation" / "oof_predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
        policy_rows = list(csv.DictReader(handle))
    for column, target, expected_total in (("K_pred_op1", "11", 8890), ("K_pred_op2", "20", 16170)):
        selected = [row for row in policy_rows if row["configuration"] == "full" and row["target_average_K"] == target]
        source = {row["query_id"]: row["policy_K"] for row in selected}
        if not (len(selected) == len(source) == len(rows) == 809):
            raise ValueError(f"{column} source must be a one-to-one Full target-{target} mapping")
        if set(source) != {row["query_id"] for row in rows}:
            raise ValueError(f"{column} source query coverage differs from the canonical table")
        if any(row[column] != source[row["query_id"]] for row in rows):
            raise ValueError(f"{column} does not exactly match Full target-{target} policy_K")
        if {row[column] for row in rows} - {"10", "20", "30", "50", "100"}:
            raise ValueError(f"{column} contains a K value outside the approved domain")
        if sum(int(row[column]) for row in rows) != expected_total:
            raise ValueError(f"{column} does not have the recorded mean K")
    if any(row["oof_config"] != "full" or row["oof_target"] != "hard_probability (target_average_K-independent)" or row["oof_verified"] != "True" or row["n_oof_predictions"] != "10" for row in rows):
        raise ValueError("canonical OOF mapping is not the verified current A1 Full mapping")

    verifier_exit = verify_oof.main()
    if verifier_exit:
        raise RuntimeError("verify_oof checks failed")

    run_manifest = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
    expected = p1_expected()
    schema_path = PROJECT / "configs" / "query_level_schema.yaml"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    statistical_path = PROJECT / "configs" / "statistical_analysis_config.yaml"
    inputs = []
    for relative, run_hash in run_manifest["input_hashes"].items():
        path = ROOT / relative
        normalized = relative.replace("\\", "/")
        p1_hash = expected.get(normalized)
        inputs.append({"path": normalized, "actual_sha256": sha256(path), "run_manifest_sha256": run_hash,
                       "p1_expected_sha256": p1_hash,
                       "run_manifest_comparison": "MATCH" if sha256(path) == run_hash else "MISMATCH",
                       "p1_comparison": "NOT_VERIFIABLE" if p1_hash is None else ("MATCH" if sha256(path).lower() == p1_hash else "MISMATCH")})
    counts = {name: sum(row["split"] == name for row in rows) for name in ("TRAIN", "VALIDATION")}
    labels = {name: sum(row["label"] == name for row in rows) for name in ("Easy", "Hard")}
    p1_artifacts = []
    for p1_path, current_path in (("improvement/improvement_2/scripts/run.py", PROJECT / "scripts" / "run.py"),
                                  ("improvement/improvement_2/results/latest_development/feature_ablation/oof_predictions.csv", RUN / "feature_ablation" / "oof_predictions.csv"),
                                  ("improvement/improvement_2/results/latest_development/feature_ablation/fold_predictions.csv", RUN / "feature_ablation" / "fold_predictions.csv"),
                                  ("improvement/improvement_2/audit/CT2_Experiment_Protocol.md", PROJECT / "audit" / "CT2_Experiment_Protocol.md")):
        wanted = expected.get(p1_path)
        actual = sha256(current_path)
        p1_artifacts.append({"p1_path": p1_path, "current_path": str(current_path.relative_to(ROOT)).replace("\\", "/"), "p1_expected_sha256": wanted, "actual_sha256": actual,
                             "comparison": "NOT_VERIFIABLE" if wanted is None else ("MATCH" if actual.lower() == wanted else "MISMATCH")})
    manifest = {
        "p3_manifest_version": 1,
        "manifest_self_hashed": False,
        "provenance_chain": "Approved protocol -> Runner revision -> Inputs -> Feature configuration -> Execution -> Fold predictions -> Aggregation -> Pooled OOF -> Canonical table",
        "runner": {"head": run_manifest["git_head"], "dirty": run_manifest["git_dirty"], "sha256": run_manifest["runner_sha256"], "patch_evidence_commit": "1382550"},
        "protocol": {"path": run_manifest["protocol_path"], "sha256": run_manifest["protocol_sha256"], "approval_status": "user-authorized current re-execution; not group-approved; draft protocol"},
        "inputs": inputs,
        "p1_named_artifact_hash_audit": p1_artifacts,
        "schema": {"path": str(schema_path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(schema_path), "version": schema["schema_version"]},
        "statistical_config": {"required_original_p3_path": "improvement/improvement_2/configs/statistical_analysis_config.yaml", "status": "NOT_VERIFIABLE: file absent", "available_p2_path": "improvement/improvement_2/configs/statistical_config.yaml"},
        "feature_configuration": {"name": "full", "features": run_manifest["feature_configurations"]["full"], "feature_count": 12},
        "execution": {"id": run_manifest["run_id"], "path": str(RUN.relative_to(ROOT)).replace("\\", "/"), "output_hashes_verified": True},
        "fold_predictions": {"path": "results/runs/a1_development_20261204T075823Z/feature_ablation/fold_predictions.csv", "sha256": run_manifest["output_hashes"]["feature_ablation/fold_predictions.csv"], "rows": 24270},
        "pooled_oof": {"path": "results/runs/a1_development_20261204T075823Z/feature_ablation/oof_predictions.csv", "sha256": run_manifest["output_hashes"]["feature_ablation/oof_predictions.csv"], "rows": 12135, "aggregation_method": "mean probability over 10 held-out repeats", "target_identity": "hard_probability is computed before policy target rows; target_average_K={11,12,14,17,20} are policy cost targets"},
        "canonical_table": {"path": str(TABLE.relative_to(ROOT)).replace("\\", "/"), "pre_edit_sha256": "35ac5fc70210a293b3d859fe46dbce6d69ad745ae3129326918820ee8d9cc41f", "final_sha256": sha256(TABLE)},
        "counts": {"TRAIN": counts["TRAIN"], "VALIDATION": counts["VALIDATION"], "Development": len(rows), "Easy": labels["Easy"], "Hard": labels["Hard"]},
        "label_definition": {"status": "PARTIALLY_VERIFIED", "basis": "run.py and shared_helpers.py define Hard as M_star > 10; authoritative approval metadata is absent"},
        "oracle": {"definition": "smallest K in {10,20,30,50,100} satisfying nDCG@10(K) >= 0.99*nDCG@10(100), otherwise 100", "comparison_tolerance": "1e-12 per original P3 specification; diagnostic only in current runner", "average_k": 11.2360939431, "reference_average_k": 11.2361, "exact_label_matches": 809},
        "operating_points": {"status": "VERIFIED_CURRENT_A1_OWNER_AUTHORIZED_PENDING_GROUP_APPROVAL", "source": "Full configuration policy_K keyed by query_id", "K_pred_op1": {"target_average_K": 11, "mean_k": 10.9888751545117}, "K_pred_op2": {"target_average_K": 20, "mean_k": 19.9876390605686}},
        "verification": {"command": "python -m scripts.run_phase_a", "timestamp_utc": datetime.now(timezone.utc).isoformat(), "verify_oof_exit_code": verifier_exit, "synthetic_guard": "PASS: shared_helpers.validate_synthetic_output invoked on canonical real-only rows", "schema": "PASS: shared_helpers.validate_rows invoked"},
        "remaining_limitations": ["configs/statistical_analysis_config.yaml is absent; statistical_config.yaml exists but is not the exact original-P3 path.", "Current A1 re-execution was user-authorized, not group-approved; it does not close the historical provenance gap.", "TEST isolation for current A1 is static source inspection, not runtime file-access instrumentation.", "Historical A1 remains SUPERSEDED/UNRESOLVED; equal historical/current hard scores remain an open provenance question."]
    }
    destination = P3 / "evidence" / "p3_manifest.json"
    destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"PASS schema=809 unique Development rows; synthetic_guard=PASS; verify_oof=PASS; manifest={destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
