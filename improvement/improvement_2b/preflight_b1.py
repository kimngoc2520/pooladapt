"""B1 preflight for PoolAdapt 2B: inputs, pinned model snapshots, runtime.

Run from the repository root. No inference, no labels, no qrels, no TEST files.
Writes preflight_report.json and dev_query_ids.csv (647 TRAIN + 162 VALIDATION).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import zipfile
from importlib import metadata
from pathlib import Path

ZIP_SHA256 = "9f53167d69bf9e897ff36d7d8335d9ef75b6a6ce2f4e66ac8b282d787709b174"
REVISIONS = {
    "dense": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "cross_encoder": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
}
SPLIT_COUNTS = {"train": 647, "validation": 162}
PACKAGES = ("rank-bm25", "numpy", "torch", "transformers", "sentence-transformers", "huggingface-hub")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonl_ids(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        return [str(json.loads(line)["_id"]) for line in handle if line.strip()]


def check_data(root: Path, out: Path, report: dict, errors: list) -> None:
    needed = ["corpus.jsonl", "queries.jsonl",
              "splits/train_query_ids.txt", "splits/validation_query_ids.txt"]
    missing = [n for n in needed if not (root / n).is_file()]
    if missing:
        errors.append(f"missing under {root}: {missing}")
        return
    report["data_sha256"] = {n: sha256(root / n) for n in needed}
    corpus, queries = jsonl_ids(root / "corpus.jsonl"), jsonl_ids(root / "queries.jsonl")
    for name, ids in (("corpus", corpus), ("queries", queries)):
        if len(ids) != len(set(ids)):
            errors.append(f"duplicate _id in {name}")
    report["counts"] = {"corpus": len(corpus), "queries": len(queries)}
    splits = {}
    for name, expected in SPLIT_COUNTS.items():
        text = (root / f"splits/{name}_query_ids.txt").read_text(encoding="utf-8-sig")
        splits[name] = [line.strip() for line in text.splitlines() if line.strip()]
        report["counts"][name] = len(splits[name])
        if len(splits[name]) != expected or len(set(splits[name])) != expected:
            errors.append(f"{name}: expected {expected} unique ids, got {len(splits[name])}")
    if set(splits["train"]) & set(splits["validation"]):
        errors.append("TRAIN and VALIDATION overlap")
    ids = splits["train"] + splits["validation"]
    absent = sorted(set(ids) - set(queries))
    if absent:
        errors.append(f"{len(absent)} split ids absent from queries.jsonl, e.g. {absent[:5]}")
        return
    with (out / "dev_query_ids.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id"])
        writer.writerows([i] for i in ids)


def check_models(archive: Path, lock_path: Path, out: Path, report: dict, errors: list) -> None:
    for path in (archive, lock_path):
        if not path.is_file():
            errors.append(f"missing file: {path}")
            return
    report["model_zip_sha256"] = sha256(archive)
    if report["model_zip_sha256"] != ZIP_SHA256:
        errors.append("fiqa_models.zip SHA-256 differs from config")
        return
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    target = out / "models"
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(target)  # hash-verified above; zipfile strips unsafe paths
    weights = {}
    for path in target.rglob("model.safetensors"):
        weights[sha256(path)] = path.parent
    report["snapshots"] = {}
    for role, revision in REVISIONS.items():
        entry = lock["models"][role]
        if entry["identity"]["local_snapshot_directory_revision"] != revision:
            errors.append(f"{role}: model_lock revision differs from config")
        folder = weights.get(entry["identity"]["files"]["model.safetensors"])
        if folder is None:
            errors.append(f"{role}: pinned weights not found in archive")
            continue
        bad = [name for name, expected in entry["all_file_sha256"].items()
               if not (folder / name).is_file() or sha256(folder / name) != expected]
        if bad:
            errors.append(f"{role}: files missing or changed: {bad}")
        report["snapshots"][role] = {
            "path": folder.as_posix(), "revision": revision,
            "files_checked": len(entry["all_file_sha256"]), "files_failed": len(bad),
        }


def check_runtime(report: dict, errors: list) -> None:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
            errors.append(f"package not installed: {name}")
    if versions["rank-bm25"] not in (None, "0.2.2"):
        errors.append(f"rank-bm25 must be 0.2.2, found {versions['rank-bm25']}")
    report["runtime"] = {"python": sys.version.split()[0], "platform": platform.platform(), "packages": versions}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/scifact"))
    parser.add_argument("--models-zip", type=Path, default=Path("results/cross_domain/fiqa_transfer/fiqa_models.zip"))
    parser.add_argument("--model-lock", type=Path, default=Path("results/cross_domain/fiqa_task_a_release/model_lock.json"))
    parser.add_argument("--check-cuda", action="store_true", help="import torch after the report is written")
    parser.add_argument("--output-dir", type=Path, default=Path("results/improvement_2b/b1_preflight"))
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    errors: list[str] = []
    check_data(args.dataset_dir, args.output_dir, report, errors)
    check_models(args.models_zip, args.model_lock, args.output_dir, report, errors)
    check_runtime(report, errors)
    report["errors"], report["status"] = errors, "PASS" if not errors else "FAIL"
    (args.output_dir / "preflight_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["status"])
    if args.check_cuda:  # last, so an OpenMP conflict in torch cannot lose the report
        import torch
        print("cuda:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    for error in errors:
        print(" -", error)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
