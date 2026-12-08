"""Transfer and CUDA entry point for Task A; reuse preparation, never benchmarks.

No downloads, installs, training, query loading, or automatic Git writes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from prepare_fiqa import (atomic_json, cache_location, inspect_checkpoint,
                          main as preparation_main, semantic_contract, verify_dense_cache)
from run_cross_domain import (DEFAULT_CONFIG, ROOT, digest, load_corpus_only,
                              local_model_identity, read_config)

CACHE_FILES = ("metadata.json", "document_ids.json", "embeddings.npy")
EXPECTED_CORPUS = "ff593e4df9933955dc3af83be0c3fa28ac7465f627e08c2e53593e734d506517"
REVISIONS = {"dense": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
             "cross_encoder": "233902d25c440f23af6f7d6e94d2946bac0bee0a"}


def write_zip(destination: Path, files: dict[str, Path]) -> None:
    """Create an exclusive archive of explicitly selected regular files."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)


def extract_zip(source: Path, destination: Path) -> None:
    """Extract into a fresh directory, rejecting traversal, duplicates and links."""
    destination.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(source) as archive:
        seen: set[str] = set()
        for item in archive.infolist():
            name = item.filename
            target = (destination / name).resolve()
            target.relative_to(destination.resolve())
            if ("\\" in name or ":" in name or name in seen
                    or (item.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError("Unsafe or duplicate archive member")
            seen.add(name)
        archive.extractall(destination)


def checked_cache(cache: Path, config: dict[str, Any], complete: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify corpus, exact model and all committed rows without loading a model."""
    corpus, info = load_corpus_only(config)
    if info["sha256"] != EXPECTED_CORPUS:
        raise ValueError("Uploaded corpus bytes differ from the validated local corpus")
    model = local_model_identity(config["dense"])
    verify = verify_dense_cache if complete else inspect_checkpoint
    embeddings, metadata = verify(cache, info, model, list(corpus), 256)
    del embeddings, corpus
    return info, metadata


def stage_cache(source: Path, config: dict[str, Any], complete: bool = False) -> Path:
    """Copy verified cache files into the portable namespace; keep source intact."""
    info, metadata = checked_cache(source, config, complete)
    target = cache_location(config, info, local_model_identity(config["dense"]))
    if source.resolve() == target.resolve():
        return target
    if target.exists():
        raise FileExistsError(f"Destination already exists; validate/reuse it instead: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Copy only data/metadata, never a stale stop marker or unrecognized files.
    target.mkdir(exist_ok=False)
    for name in CACHE_FILES:
        shutil.copyfile(source / name, target / name)
    checked_cache(target, config, complete)
    atomic_json(target / "transfer_provenance.json", {
        "source_metadata_sha256": digest(source / "metadata.json"),
        "source_embedding_sha256": digest(source / "embeddings.npy"),
        "committed_rows": metadata["completed_rows"], "status": metadata["status"],
        "validation": "Exact corpus/order/revision/model and preprocessing; finite unit-normalized committed float32 rows",
        "source_preserved": True})
    return target


def bundle(args: argparse.Namespace) -> None:
    """Package current Task A overlay, pinned local snapshots and a checkpoint."""
    config = read_config(args.config)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    model_files: dict[str, Path] = {}
    lock: dict[str, Any] = {"corpus_sha256": EXPECTED_CORPUS, "max_seq_length": 256,
                            "dimension": 384, "models": {}}
    for kind, revision in REVISIONS.items():
        spec = config[kind]
        model = local_model_identity(spec)
        if model["local_snapshot_directory_revision"] != revision:
            raise ValueError("Unexpected local snapshot revision")
        snapshot = Path(spec["local_snapshot"])
        files = {p.relative_to(snapshot).as_posix(): p for p in snapshot.rglob("*") if p.is_file()}
        lock["models"][kind] = {"identity": model, "all_file_sha256": {name: digest(path) for name, path in files.items()}}
        model_files.update({f"{kind}/{revision}/{name}": path for name, path in files.items()})
    atomic_json(output / "model_lock.json", lock)
    model_files["model_lock.json"] = output / "model_lock.json"
    write_zip(output / "fiqa_models.zip", model_files)
    base = ROOT / "improvement/improvement_2/cross_domain"
    overlay = {p.relative_to(ROOT).as_posix(): p for p in base.rglob("*")
               if p.is_file() and p.suffix in (".py", ".yaml", ".md", ".json") and "__pycache__" not in p.parts}
    write_zip(output / "fiqa_task_a_overlay.zip", overlay)
    if args.cache:
        _, metadata = checked_cache(args.cache, config)
        write_zip(output / "fiqa_checkpoint.zip", {name: args.cache / name for name in CACHE_FILES})
        atomic_json(output / "cpu_stop_receipt.json", {
            "stopped_at_committed_rows": metadata["completed_rows"], "total_rows": metadata["shape"][0],
            "cache_path": str(args.cache.resolve().relative_to(ROOT)),
            "source_metadata_sha256": digest(args.cache / "metadata.json"),
            "source_embedding_sha256": digest(args.cache / "embeddings.npy"),
            "checkpoint_verified": True, "uncommitted_tail_ignored": True})
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
    atomic_json(output / "bundle_manifest.json", {"git_head": head, "branch": "mth/cross_domain_preparation",
        "corpus_sha256": EXPECTED_CORPUS, "corpus_included": False, "queries_or_qrels_included": False,
        "files": {p.name: digest(p) for p in output.iterdir() if p.is_file()}})
    print(f"Upload corpus.jsonl separately and these bundles: {output}")


def portable_config(args: argparse.Namespace) -> dict[str, Any]:
    """Rebind only snapshot locations and execution batch; verify pinned bytes."""
    config = read_config(args.config)
    lock = json.loads((args.models / "model_lock.json").read_text(encoding="utf-8"))
    if (lock["corpus_sha256"] != EXPECTED_CORPUS or lock["max_seq_length"] != 256 or lock["dimension"] != 384):
        raise ValueError("Model/corpus lock differs")
    for kind, revision in REVISIONS.items():
        snapshot = args.models / kind / revision
        config[kind]["local_snapshot"] = str(snapshot.resolve())
        current = local_model_identity(config[kind])
        original = lock["models"][kind]["identity"]
        if (current["model_id"] != original["model_id"]
                or current["local_snapshot_directory_revision"] != revision
                or original["local_snapshot_directory_revision"] != revision
                or current["files"] != original["files"]):
            raise ValueError(f"Exact pinned {kind} model identity differs")
        for name, expected in lock["models"][kind]["all_file_sha256"].items():
            path = (snapshot / name).resolve()
            path.relative_to(snapshot.resolve())
            if digest(path) != expected:
                raise ValueError(f"Pinned model file differs: {kind}/{name}")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    config["dense"]["batch_size"] = args.batch_size
    return config


def prepare(args: argparse.Namespace) -> None:
    """Require CUDA and invoke the existing corpus-only preparation pipeline."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Enable a GPU; CPU full-corpus fallback is forbidden here.")
    config = portable_config(args)
    _, corpus_info = load_corpus_only(config)
    if corpus_info["sha256"] != EXPECTED_CORPUS:
        raise ValueError("Corpus upload hash differs")
    # Keep original float32 computation and normalization; no mixed precision.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.resume_cache:
        print(f"Verified checkpoint staged at {stage_cache(args.resume_cache, config)}")
    runtime = ROOT / f"results/cross_domain/fiqa_kaggle_config_b{args.batch_size}.json"
    runtime.parent.mkdir(parents=True, exist_ok=True)
    if runtime.exists() and json.loads(runtime.read_text()) != config:
        raise FileExistsError("Runtime config differs; preserve it and use a separate checkout/cache for a changed run")
    if not runtime.exists():
        atomic_json(runtime, config)
    original = sys.argv
    try:
        sys.argv = [str(Path(__file__).with_name("prepare_fiqa.py")), "--config", str(runtime),
                    "--resume", "--report-dir", str(args.report_dir)]
        if preparation_main():
            raise RuntimeError("Preparation failed")
    finally:
        sys.argv = original


def export_cache(args: argparse.Namespace) -> None:
    """Export validated complete or partial data with byte integrity metadata."""
    config = read_config(args.config)
    _, metadata = checked_cache(args.cache, config, not args.allow_partial)
    files = {f"cache/{name}": args.cache / name for name in CACHE_FILES}
    if (args.cache / "transfer_provenance.json").is_file():
        files["cache/transfer_provenance.json"] = args.cache / "transfer_provenance.json"
    if args.report_dir:
        for name in ("preparation_report.md", "manifest.json"):
            files[f"report/{name}"] = args.report_dir / name
    with tempfile.TemporaryDirectory() as temp:
        manifest = Path(temp) / "export_manifest.json"
        atomic_json(manifest, {"format": "fiqa-task-a-cache-v1", "status": metadata["status"],
            "semantic_contract": semantic_contract(metadata["contract"]),
            "files": {name: digest(path) for name, path in files.items()}})
        files["export_manifest.json"] = manifest
        write_zip(args.output, files)
    print(json.dumps({"archive": str(args.output), "sha256": digest(args.output), "status": metadata["status"]}))


def import_cache(args: argparse.Namespace) -> None:
    """Validate an export and copy it into local lookup without model inference."""
    config = read_config(args.config)
    (ROOT / "results/cross_domain").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "results/cross_domain") as temp:
        unpacked = Path(temp) / "unpacked"
        extract_zip(args.archive, unpacked)
        manifest = json.loads((unpacked / "export_manifest.json").read_text())
        if manifest["format"] != "fiqa-task-a-cache-v1" or manifest["status"] != "COMPLETE":
            raise ValueError("Import requires a complete cache export")
        required = {f"cache/{name}" for name in CACHE_FILES}
        if not required.issubset(manifest["files"]):
            raise ValueError("Export manifest lacks required cache hashes")
        for name, expected in manifest["files"].items():
            path = (unpacked / name).resolve()
            path.relative_to(unpacked.resolve())
            if digest(path) != expected:
                raise ValueError(f"Export file hash mismatch: {name}")
        target = stage_cache(unpacked / "cache", config, complete=True)
    print(f"Imported complete cache, no inference: {target}")


def main() -> None:
    """Expose preparation and transfer commands with explicit cache choices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("bundle")
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--cache", type=Path)
    pack.set_defaults(action=bundle)
    run = commands.add_parser("prepare")
    run.add_argument("--models", type=Path, required=True)
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--resume-cache", type=Path)
    run.add_argument("--report-dir", type=Path, default=Path("results/cross_domain/fiqa_preparation_kaggle"))
    run.set_defaults(action=prepare)
    export = commands.add_parser("export")
    export.add_argument("--cache", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--report-dir", type=Path)
    export.add_argument("--allow-partial", action="store_true", help="For session recovery only; not a ready evaluation cache")
    export.set_defaults(action=export_cache)
    imp = commands.add_parser("import")
    imp.add_argument("--archive", type=Path, required=True)
    imp.set_defaults(action=import_cache)
    validate = commands.add_parser("validate")
    validate.add_argument("--cache", type=Path, required=True)
    validate.add_argument("--allow-partial", action="store_true")
    validate.set_defaults(action=lambda args: print(json.dumps(checked_cache(args.cache, read_config(args.config), not args.allow_partial)[1], indent=2)))
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
