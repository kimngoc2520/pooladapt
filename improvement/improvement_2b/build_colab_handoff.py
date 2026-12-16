"""Build and verify the frozen PoolAdapt 2B Colab source-and-data handoff.

This utility only packages already-frozen inputs.  It never generates utility
labels, runs the noise gate, trains a selector, evaluates validation, or reads
TEST data.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from datetime import date
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "results" / "improvement_2b" / "b1_closure"
ZIP_PATH = OUTPUT_DIR / "colab_handoff_source.zip"
MANIFEST_PATH = OUTPUT_DIR / "colab_handoff_manifest.json"

# Each entry is intentionally necessary for the planned B2 notebook or input
# verification.  TEST qrels, TEST outputs, checkpoints, and caches are absent.
PACKAGE_FILES: dict[str, tuple[str, str]] = {
    "pyproject.toml": ("runtime_dependency_specification", "canonical"),
    "src/__init__.py": ("python_package_marker", "canonical"),
    "src/pooladapt/__init__.py": ("pooladapt_package_marker", "canonical"),
    "src/pooladapt/features.py": ("pre_ce_feature_builder", "canonical"),
    "src/pooladapt/selector.py": ("utility_noise_gate_ridge_selector", "canonical"),
    "src/evaluation/__init__.py": ("evaluation_package_marker", "canonical"),
    "src/evaluation/retrieval_metrics.py": ("ndcg_recall_mrr_metrics", "canonical"),
    "improvement/improvement_2b/features_2b.py": ("11d_feature_contract_reference", "canonical"),
    "improvement/improvement_2b/supervision/pooladapt_2b_config.yaml": ("frozen_b2_protocol_config", "canonical"),
    "improvement/improvement_2b/supervision/pooladapt_2b_protocol.md": ("frozen_b2_protocol", "canonical"),
    "improvement/improvement_2b/supervision/feature_schema_manifest.json": ("11d_schema_registry", "canonical"),
    "improvement/improvement_2b/supervision/pooladapt_2b_feature_whitelist.md": ("feature_allowlist", "canonical"),
    "improvement/improvement_2b/supervision/decision_register.md": ("governance_decisions", "canonical"),
    "results/improvement_2b/b1_closure/b1_freeze_manifest.json": ("frozen_input_registry", "canonical"),
    "results/improvement_2b/b1_closure/sha256_inventory.json": ("artifact_hash_inventory", "canonical"),
    "results/improvement_2b/b1_closure/b1_closure_audit_report.md": ("freeze_audit_evidence", "canonical"),
    "improvement/artifacts_import/b1_pinned_rebuild_001/candidate_features_11d.csv": ("canonical_b2_11d_input", "canonical"),
    "improvement/artifacts_import/b1_pinned_rebuild_001/candidate_features_rebuilt.csv": ("canonical_candidate_pool", "canonical"),
    "improvement/artifacts_import/b1_pinned_rebuild_001/cross_encoder_cache/cross_encoder_scores.csv": ("canonical_ce_score_cache", "canonical"),
    "data/scifact/splits/train_query_ids.txt": ("train_split_registry", "canonical"),
    "data/scifact/splits/validation_query_ids.txt": ("validation_split_registry", "canonical"),
    "data/scifact/qrels/train_split.tsv": ("train_qrels", "canonical"),
    "data/scifact/qrels/validation.tsv": ("validation_qrels", "canonical"),
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of *path* without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest() -> dict[str, Any]:
    """Return a manifest calculated from precisely the files that will be zipped."""
    files: list[dict[str, Any]] = []
    for relative, (usage_role, classification) in PACKAGE_FILES.items():
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"Required handoff input is missing: {relative}")
        files.append(
            {
                "path": relative.replace("\\", "/"),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
                "usage_role": usage_role,
                "classification": classification,
            }
        )
    return {
        "package_name": "pooladapt_2b_b1_frozen_colab_handoff",
        "package_version": "2.6-frozen",
        "creation_date": date.today().isoformat(),
        "b1_freeze_identity": "B1-FREEZE-2026-12-16-99360724-WT",
        "source": {"branch": "lkn/improvement_2b", "commit": "99360724c89ba6c5a0565c1e4dd4fe168fc4f465"},
        "zip_relative_path": "results/improvement_2b/b1_closure/colab_handoff_source.zip",
        "included_file_count": len(files),
        "files": files,
        "required_runtime_dependencies": [
            "Python >=3.10",
            "numpy>=1.24",
            "scipy>=1.10",
            "scikit-learn>=1.4",
        ],
        "input_verification": {
            "instruction": "Extract the ZIP and SHA-256 every entry; compare path, size_bytes, and sha256 to this manifest before running a notebook.",
            "canonical_11d_sha256": "3894be02578842019ad80af5e9da72ba6ac70220d5971acc35cd47a416c24113",
            "canonical_pool_sha256": "4051e5dffef2b59877f9ec4a9ae590c9a07dc5b13e54278e44184d53186aaa92",
            "canonical_ce_cache_sha256": "5ae3eeb6effb994148397a8560572bb253dc7f43ad4e35c90bd016af9dc3cf20",
            "schema_order_fingerprint": "151df13785dcdcc8ab3a9aa30ee75aa99c335e22ef95860b843c115ed940142f",
        },
        "test_exclusion": "No TEST qrels, TEST IDs, TEST CE cache, or TEST evaluation outputs are in this package. TEST remains locked.",
    }


def verify_zip(manifest: dict[str, Any]) -> None:
    """Verify ZIP safety, extraction, and byte-level correspondence to *manifest*."""
    expected = {entry["path"]: entry for entry in manifest["files"]}
    with zipfile.ZipFile(ZIP_PATH) as archive:
        names = archive.namelist()
        if len(names) != len(expected) or set(names) != set(expected):
            raise ValueError("ZIP entries do not exactly match the handoff manifest")
        for name in names:
            candidate = Path(name)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise ValueError(f"Unsafe ZIP entry: {name}")
            if "test" in name.lower():
                raise ValueError(f"TEST-related entry is prohibited: {name}")
        with tempfile.TemporaryDirectory(prefix="pooladapt-b2-handoff-") as temp:
            extracted = Path(temp)
            archive.extractall(extracted)
            for name, entry in expected.items():
                path = extracted / name
                if not path.is_file() or path.stat().st_size != entry["size_bytes"] or sha256(path) != entry["sha256"]:
                    raise ValueError(f"Post-extraction verification failed: {name}")


def main() -> None:
    """Create the source ZIP and manifest, then perform full verification."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip", dir=OUTPUT_DIR) as handle:
        temporary_zip = Path(handle.name)
    try:
        with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for relative in PACKAGE_FILES:
                archive.write(ROOT / relative, relative.replace("\\", "/"))
        shutil.move(temporary_zip, ZIP_PATH)
    finally:
        temporary_zip.unlink(missing_ok=True)
    manifest["zip_size_bytes"] = ZIP_PATH.stat().st_size
    manifest["zip_sha256"] = sha256(ZIP_PATH)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify_zip(manifest)
    print(f"verified {len(PACKAGE_FILES)} files: {ZIP_PATH}")


if __name__ == "__main__":
    main()
