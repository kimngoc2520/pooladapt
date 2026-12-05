"""Development-only descriptive P4 allocation and realized-quality analysis.

The script reads immutable P3/current-A1 evidence, performs no modelling or
prediction, and refuses to overwrite any requested P4 deliverable.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "improvement" / "improvement_2"
TABLE = ROOT / "results" / "baseline_verification" / "query_level_table.csv"
RUN = ROOT / "results" / "runs" / "a1_development_20261204T075823Z"
OOF = RUN / "feature_ablation" / "oof_predictions.csv"
P3_REPORT = PROJECT / "audit" / "p3_baseline_verification" / "P3_FINAL_REPORT.md"
P3_MANIFEST = PROJECT / "audit" / "p3_baseline_verification" / "evidence" / "p3_manifest.json"
SCHEMA = PROJECT / "configs" / "query_level_schema.yaml"
STAT_CONFIG = PROJECT / "configs" / "statistical_config.yaml"
OUT = ROOT / "results" / "allocation_analysis"
P4_MANIFEST = PROJECT / "audit" / "p4_allocation_analysis" / "p4_manifest.json"
LIMITATIONS = ROOT / "docs" / "limitation_analysis.md"
EXPECTED_TABLE_SHA = "645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f"
K_DOMAIN = (10, 20, 30, 50, 100)
EPS = 1e-12
sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1_048_576), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV without coercing source values."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Create a deterministic CSV from homogeneous records."""
    if not rows:
        raise ValueError(f"refusing to create empty report {path.name}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n", extrasaction="raise")
        writer.writeheader(); writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    """Create a text artifact without overwriting an existing one."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def group_rows(rows: list[dict[str, Any]]) -> Iterable[tuple[str, list[dict[str, Any]]]]:
    """Yield the locked reporting populations in display order."""
    yield "All Development", rows
    yield "Easy", [row for row in rows if row["label"] == "Easy"]
    yield "Hard", [row for row in rows if row["label"] == "Hard"]


def classify(delta: float) -> str:
    """Classify a quality change using the owner-chosen no-change tolerance."""
    return "Gain" if delta > EPS else "Harm" if delta < -EPS else "No Change"


def values_summary(values: list[float]) -> dict[str, float | None]:
    """Summarize a non-imputed finite value list."""
    return {"mean": mean(values) if values else None, "median": median(values) if values else None,
            "min": min(values) if values else None, "max": max(values) if values else None}


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    """Render a compact deterministic Markdown table."""
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def main() -> int:
    """Validate P4 inputs and create the requested exploratory P4 artifacts."""
    expected_outputs = [OUT / name for name in ("allocation_error_analysis.csv", "allocation_error_analysis.md", "harm_rate_by_k.csv", "harm_rate_by_k.md", "realized_quality_loss.csv", "realized_quality_loss.md", "failure_case_summary.md")] + [P4_MANIFEST]
    if any(path.exists() for path in expected_outputs):
        existing = [str(path) for path in expected_outputs if path.exists()]
        raise FileExistsError(f"P4 output already exists; refusing overwrite: {existing}")
    if sha256(TABLE) != EXPECTED_TABLE_SHA:
        raise ValueError("canonical table hash differs from the locked P4 input")
    p3_report, p3_manifest = P3_REPORT.read_text(encoding="utf-8"), json.loads(P3_MANIFEST.read_text(encoding="utf-8"))
    if "P3_PARTIALLY_VERIFIED" not in p3_report or p3_manifest["canonical_table"]["final_sha256"] != EXPECTED_TABLE_SHA:
        raise ValueError("P3 report/manifest does not provide usable locked provenance")
    schema, stat_config = json.loads(SCHEMA.read_text(encoding="utf-8")), json.loads(STAT_CONFIG.read_text(encoding="utf-8"))
    if tuple(schema["k_domain"]) != K_DOMAIN or tuple(stat_config["cost"]["k_domain"]) != K_DOMAIN:
        raise ValueError("schema/statistical K domain differs from P4's locked domain")
    required_ndcg = [f"ndcg10_K{k}" for k in K_DOMAIN]
    if not set(required_ndcg) <= set(schema["tables"]["query_level"]["required"]):
        raise ValueError("canonical schema does not declare all required nDCG columns")
    if "809 exact stored-label matches" not in p3_report:
        raise ValueError("P3 report lacks the required 809/809 oracle provenance statement")

    rows = read_csv(TABLE)
    # Invoke the actual shared synthetic guard on typed real-only canonical rows.
    from improvement.improvement_2.scripts.run_phase_a import typed_rows
    from improvement.improvement_2.scripts.shared_helpers import validate_rows, validate_synthetic_output
    typed = typed_rows(rows); validate_rows(typed, table="query_level"); validate_synthetic_output(typed, TABLE)
    if not (len(rows) == len({row["query_id"] for row in rows}) == 809):
        raise ValueError("canonical query population must be exactly 809 unique rows")
    if {row["split"] for row in rows} - {"TRAIN", "VALIDATION"} or any(row["is_synthetic"] != "False" for row in rows):
        raise ValueError("canonical input is not real Development-only data")
    for row in rows:
        for column in required_ndcg:
            if column not in row:
                raise ValueError(f"missing canonical nDCG field: {column}")

    run_manifest = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
    if sha256(OOF) != run_manifest["output_hashes"]["feature_ablation/oof_predictions.csv"]:
        raise ValueError("OOF source SHA-256 differs from its run manifest")
    oof_rows = read_csv(OOF); row_ids = {row["query_id"] for row in rows}
    policy: dict[str, dict[str, str]] = {}
    for op, target, column, expected_mean in (("OP1", "11", "K_pred_op1", 10.9888751545117), ("OP2", "20", "K_pred_op2", 19.9876390605686)):
        selected = [row for row in oof_rows if row["configuration"] == "full" and row["target_average_K"] == target]
        source = {row["query_id"]: row["policy_K"] for row in selected}
        if not (len(selected) == len(source) == len(rows) == 809) or set(source) != row_ids:
            raise ValueError(f"{op} does not have an exact Full target-{target} source mapping")
        if any(not row[column] or row[column] != source[row["query_id"]] for row in rows):
            raise ValueError(f"{op} values differ from the Full policy_K source")
        values = [int(row[column]) for row in rows]
        if set(values) - set(K_DOMAIN) or abs(mean(values) - expected_mean) > 0.1:
            raise ValueError(f"{op} values fail K-domain or mean-K validation")
        policy[op] = {"column": column, "target": target, "mean": f"{mean(values):.13f}"}

    harm_rows: list[dict[str, Any]] = []
    for start, end in ((10, 20), (10, 30), (10, 50), (10, 100)):
        left, right = f"ndcg10_K{start}", f"ndcg10_K{end}"
        for group, subset in group_rows(rows):
            deltas = [float(row[right]) - float(row[left]) for row in subset if row[left] and row[right] and math.isfinite(float(row[left])) and math.isfinite(float(row[right]))]
            classes = [classify(delta) for delta in deltas]; harms = [delta for delta in deltas if delta < -EPS]
            summary = values_summary(deltas)
            harm_rows.append({"analysis_status": "EXPLORATORY_OWNER_AUTHORIZED_GROUP_APPROVAL_PENDING", "group": group, "step": f"{start}->{end}", "total_queries": len(subset), "valid_denominator": len(deltas), "missing_or_ineligible": len(subset) - len(deltas), "gain_count": classes.count("Gain"), "gain_rate": classes.count("Gain") / len(deltas) if deltas else None, "harm_count": classes.count("Harm"), "harm_rate": classes.count("Harm") / len(deltas) if deltas else None, "no_change_count": classes.count("No Change"), "no_change_rate": classes.count("No Change") / len(deltas) if deltas else None, "harm_mean_loss": mean(harms) if harms else None, "harm_median_loss": median(harms) if harms else None, "delta_mean": summary["mean"], "delta_median": summary["median"], "delta_min": summary["min"], "delta_max": summary["max"]})

    allocation_rows: list[dict[str, Any]] = []
    for op, spec in policy.items():
        for group, subset in group_rows(rows):
            predicted, targets = [int(row[spec["column"]]) for row in subset], [int(row["M_star"]) for row in subset]
            errors = [prediction - target for prediction, target in zip(predicted, targets)]
            categories = ["Tolerance-based Exact" if abs(error) <= 0.01 else "Over" if error > 0.01 else "Under" for error in errors]
            for category in ("Tolerance-based Exact", "Over", "Under"):
                count = categories.count(category)
                allocation_rows.append({"analysis_status": "EXPLORATORY_OWNER_AUTHORIZED_GROUP_APPROVAL_PENDING", "operating_point": op, "group": group, "total_queries": len(subset), "category": category, "count": count, "percent": count / len(subset) if subset else None, "signed_error_mean": mean(errors), "signed_error_median": median(errors), "absolute_error_mean": mean([abs(error) for error in errors]), "absolute_error_median": median([abs(error) for error in errors]), "K_pred_distribution": json.dumps({str(k): predicted.count(k) for k in K_DOMAIN}), "M_star_distribution": json.dumps({str(k): targets.count(k) for k in K_DOMAIN})})

    quality_rows: list[dict[str, Any]] = []
    for op, spec in policy.items():
        for comparison, reference in (("Fixed-10", lambda row: 10), ("M_star", lambda row: int(row["M_star"]))):
            for group, subset in group_rows(rows):
                pairs = []
                for row in subset:
                    predicted = int(row[spec["column"]]); pred_column, ref_column = f"ndcg10_K{predicted}", f"ndcg10_K{reference(row)}"
                    if row.get(pred_column) and row.get(ref_column) and math.isfinite(float(row[pred_column])) and math.isfinite(float(row[ref_column])):
                        pairs.append((float(row[pred_column]), float(row[ref_column])))
                deltas, predicted_ndcg = [a - b for a, b in pairs], [a for a, _ in pairs]
                classes, summary = [classify(delta) for delta in deltas], values_summary(deltas)
                quality_rows.append({"analysis_status": "EXPLORATORY_OWNER_AUTHORIZED_GROUP_APPROVAL_PENDING", "operating_point": op, "comparison": comparison, "group": group, "total_queries": len(subset), "evaluable_queries": len(pairs), "not_evaluable": len(subset) - len(pairs), "gain_count": classes.count("Gain"), "harm_count": classes.count("Harm"), "no_change_count": classes.count("No Change"), "gain_rate": classes.count("Gain") / len(pairs) if pairs else None, "harm_rate": classes.count("Harm") / len(pairs) if pairs else None, "no_change_rate": classes.count("No Change") / len(pairs) if pairs else None, "delta_mean": summary["mean"], "delta_median": summary["median"], "mean_ndcg_at_k_pred": mean(predicted_ndcg) if predicted_ndcg else None})

    OUT.mkdir(exist_ok=False)
    write_csv(OUT / "harm_rate_by_k.csv", harm_rows)
    write_csv(OUT / "allocation_error_analysis.csv", allocation_rows)
    write_csv(OUT / "realized_quality_loss.csv", quality_rows)
    write_text(OUT / "harm_rate_by_k.md", "# P4 harm rate by K\n\nExploratory, Development-only, owner-authorized; group approval pending. Rates use only valid finite paired nDCG denominators.\n\n" + markdown_table(harm_rows, ["group", "step", "total_queries", "valid_denominator", "missing_or_ineligible", "gain_count", "harm_count", "no_change_count", "harm_rate", "harm_mean_loss"]) + "\n")
    write_text(OUT / "allocation_error_analysis.md", "# P4 allocation error\n\nExploratory, Development-only, owner-authorized; group approval pending. ‘Over’ and ‘Under’ are descriptive allocation categories only.\n\n" + markdown_table(allocation_rows, ["operating_point", "group", "total_queries", "category", "count", "percent", "signed_error_mean", "absolute_error_mean"]) + "\n")
    write_text(OUT / "realized_quality_loss.md", "# P4 realized quality loss\n\nExploratory, Development-only, owner-authorized; group approval pending. Exact K lookups only; no interpolation.\n\n" + markdown_table(quality_rows, ["operating_point", "comparison", "group", "total_queries", "evaluable_queries", "not_evaluable", "gain_count", "harm_count", "no_change_count", "delta_mean", "mean_ndcg_at_k_pred"]) + "\n")
    write_text(OUT / "failure_case_summary.md", "# P4 failure-case summary\n\nExploratory, Development-only, owner-authorized; group approval pending.\n\n## Allocation Error\nAllocation Error is reported descriptively in `allocation_error_analysis.csv` using Tolerance-based Exact, Over, and Under. These counts do not establish targeting quality.\n\n## Mis-targeting\nMis-targeting belongs to P5b and is not computed here because P4 does not establish the required downstream target-quality definition.\n\n## Realized Quality Loss\nRealized Quality Loss is reported separately in `realized_quality_loss.csv` using exact measured nDCG@10 values at predicted K. Harm cases in the K-step analysis are Harm cases, not failure cases by themselves.\n")
    limitations_created = False
    if not LIMITATIONS.exists():
        write_text(LIMITATIONS, "# Limitation analysis\n\n- L1: Supported - Exploratory.\n- L2: Partially verified - exploratory; approval pending (Full/Query-only: Below; Pool-only: Inconclusive).\n- Operating-point notes: lambda was calibrated on the same 809 Development queries using probabilities only, so mean-K matching is in-sample. Targets 12, 14, and 17 exist and are not used.\n")
        limitations_created = True

    git = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True)
    output_hashes = {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in expected_outputs if path.name != "p4_manifest.json"}
    if limitations_created:
        output_hashes[str(LIMITATIONS.relative_to(ROOT)).replace("\\", "/")] = sha256(LIMITATIONS)
    manifest = {"status": "EXPLORATORY_OWNER_AUTHORIZED_GROUP_APPROVAL_PENDING", "p3_status": "P3_PARTIALLY_VERIFIED", "owner_decision": {"OP1": "Full 12-feature policy, target mean K 11 (PRIMARY)", "OP2": "Full 12-feature policy, target mean K 20 (secondary/exploratory)", "owner_identity_and_date": "placeholders in supplied task; not fabricated", "group_approval": "pending"}, "head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(), "dirty": bool(git.stdout.strip()), "inputs": {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in (TABLE, P3_REPORT, P3_MANIFEST, SCHEMA, STAT_CONFIG, OOF, RUN / "manifest.json")}, "script_sha256": sha256(Path(__file__)), "output_sha256": output_hashes, "command": "python -m scripts.run_phase_a_allocation", "exit_code": 0, "timestamp_utc": datetime.now(timezone.utc).isoformat(), "test_audit": "static: no TEST path used", "limitations_document": "created" if limitations_created else "already existed; not rewritten", "nDCG_provenance": "P3 oracle recomputation 809/809; canonical schema declares all used ndcg10_K columns"}
    write_text(P4_MANIFEST, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"exit_code": 0, "outputs": output_hashes, "counts": {"TRAIN": sum(r["split"] == "TRAIN" for r in rows), "VALIDATION": sum(r["split"] == "VALIDATION" for r in rows), "Easy": sum(r["label"] == "Easy" for r in rows), "Hard": sum(r["label"] == "Hard" for r in rows)}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
