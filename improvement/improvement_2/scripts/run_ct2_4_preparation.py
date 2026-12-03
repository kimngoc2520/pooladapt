"""Run P2 software preparation checks and write its reproducibility manifest."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "improvement" / "improvement_2"
sys.path.insert(0, str(ROOT))
from improvement.improvement_2.scripts.shared_helpers import FEATURE_COLUMNS, validate_rows, validate_synthetic_output


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_bool(value: str):
    if value == "": return None
    if value.lower() in {"true", "1"}: return True
    if value.lower() in {"false", "0"}: return False
    return value


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in list(row.items()):
            if value == "": row[key] = None
            elif key == "is_synthetic" or key == "oof_verified": row[key] = parse_bool(value)
            elif key in {"M_star", "n_oof_predictions", "fold_id", "repeat_id", "actual_k"}: row[key] = int(value)
            elif key in {"p_hard_oof", "target_mean_k"} or key.startswith("ndcg10_"): row[key] = float(value)
            elif key in FEATURE_COLUMNS: row[key] = float(value)
    return rows


def main() -> int:
    schema_path = PROJECT / "configs" / "query_level_schema.yaml"
    config_path = PROJECT / "configs" / "statistical_config.yaml"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if tuple(schema["feature_columns"]) != FEATURE_COLUMNS or len(FEATURE_COLUMNS) != 12:
        raise ValueError("canonical A1 schema mismatch")
    if config["software_tests"]["bootstrap_resamples"] <= 0 or not isinstance(config["software_tests"]["seed"], int):
        raise ValueError("invalid software-test settings")
    if config["research"]["confidence_interval_method"] is not None or config["research"]["alpha"] is not None or config["research"]["power"] is not None:
        raise ValueError("unapproved research settings must remain null")
    if config["gate_c"]["implementation"] is not None:
        raise ValueError("Gate C must remain unconfigured")
    fixtures = PROJECT / "tests" / "fixtures"
    query = read_rows(fixtures / "ct2_4_query_level_fixture.csv")
    oof = read_rows(fixtures / "ct2_4_oof_predictions_fixture.csv")
    operating = read_rows(fixtures / "ct2_4_operating_point_predictions_fixture.csv")
    validate_rows(query)
    # Fixture verification basis is expressly software-fixture provenance only.
    validate_rows(oof, "oof_predictions")
    validate_rows(operating, "operating_point_predictions")
    validate_synthetic_output(query, PROJECT / "tests" / "output" / "fixture-check.txt")
    test_command = [sys.executable, "-m", "unittest", "improvement.improvement_2.tests.test_shared_helpers", "-v"]
    completed = subprocess.run(test_command, cwd=ROOT, check=False)
    p1_paths = [
        "improvement/improvement_2/results/ct2_4_preparation/evidence_provenance_status.md",
        "improvement/improvement_2/audit/p1_evidence_audit/artifact_inventory.csv",
        "improvement/improvement_2/audit/p1_evidence_audit/blockers.md",
        "improvement/improvement_2/audit/p1_evidence_audit/gate_c_locator.md",
    ]
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", *p1_paths], cwd=ROOT, capture_output=True, text=True)
    ignored = subprocess.run(["git", "check-ignore", "-v", *p1_paths], cwd=ROOT, capture_output=True, text=True)
    p1 = []
    for rel in p1_paths:
        path = ROOT / rel
        p1.append({"path": rel, "exists": path.is_file(), "sha256": sha(path) if path.is_file() else None,
                   "git_tracked": rel in tracked.stdout.splitlines(),
                   "git_ignored": rel in ignored.stdout, "git_status": "tracked" if rel in tracked.stdout.splitlines() else ("ignored and untracked" if rel in ignored.stdout else "untracked")})
    state = subprocess.run(["git", "status", "--short", "--untracked-files=all"], cwd=ROOT, capture_output=True, text=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    protocol = PROJECT / "audit" / "CT2_Experiment_Protocol.md"
    tracked_paths = [schema_path, config_path, *sorted(fixtures.glob("*.csv")), Path(__file__), PROJECT / "scripts" / "shared_helpers.py", PROJECT / "tests" / "test_shared_helpers.py"]
    manifest = {
        "preparation_id": "ct2.4-p2-20261202-local",
        "timestamp": datetime.now().astimezone().isoformat(), "timezone": "Asia/Saigon",
        "git_commit": commit, "branch": branch, "working_tree_status": state.stdout,
        "canonical_protocol": {"path": str(protocol.relative_to(ROOT)), "sha256": sha(protocol)},
        "a1_schema_approval_reference": schema["approval"], "p1_sources": p1,
        "schema": {"path": str(schema_path.relative_to(ROOT)), "sha256": sha(schema_path)},
        "statistical_config": {"path": str(config_path.relative_to(ROOT)), "sha256": sha(config_path)},
        "fixtures": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in sorted(fixtures.glob("*.csv"))],
        "helpers": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in tracked_paths if p.name == "shared_helpers.py" or p.name == "run_ct2_4_preparation.py"],
        "tests": [{"path": str((PROJECT / "tests" / "test_shared_helpers.py").relative_to(ROOT)), "sha256": sha(PROJECT / "tests" / "test_shared_helpers.py")}],
        "commands": [{"argv": test_command, "exit_code": completed.returncode}],
        "runtime": {"python": sys.version, "platform": platform.platform()},
        "test_results": {"group": "shared_helpers", "exit_code": completed.returncode},
        "declarations": {"test_content_accessed": False, "gate_c_executed": False, "ct2_4_executed": False, "research_results_created": False},
        "deviations_and_blockers": ["Canonical query-level research table is missing.", "OOF provenance is partially verified.", "Current baseline provenance is incomplete.", "Gate C method and CT2.4 approvals remain pending.", "P1 evidence audit outputs remain unchanged; no P1 outputs were modified."]
    }
    out = PROJECT / "audit" / "p2_statistical_preparation"
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path.relative_to(ROOT)), "test_exit_code": completed.returncode}, indent=2))
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
