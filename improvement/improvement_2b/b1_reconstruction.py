"""B1 technical evidence reconstruction: TRAIN+VALIDATION retrieval + parity + TEST query-ID manifest.

Offline only. Never reads qrels/test.tsv, TEST CE cache, or final_gpu/, and never generates utility labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loader import load_beir_dataset
from src.pooladapt.features import build_features_2b
from src.retrieval import BM25Retriever, DenseRetriever, fuse_ranked_lists
from src.retrieval.rrf import RRF_K

PINNED_DENSE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
PINNED_DENSE_WEIGHTS_SHA256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
EXPECTED_TRAIN = 647
EXPECTED_VAL = 162
EXPECTED_DEV = 809
EXPECTED_TEST = 300
POOL_SIZE = 100
DENSE_DELTA_TOL = 1e-5
PACKAGES = ("rank-bm25", "numpy", "torch", "transformers", "sentence-transformers", "huggingface-hub")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_lf_normalized(path: Path) -> str:
    """Compute SHA-256 after normalizing CRLF line endings to LF."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha256_json(value: Any) -> str:
    """Compute SHA-256 over canonical sorted compact JSON."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_id_lines(path: Path) -> list[str]:
    ids = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs found in {path}")
    return ids


def load_dev_splits(dataset_dir: Path, dev_csv: Path) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Load and validate strictly disjoint TRAIN (647) + VALIDATION (162) IDs."""
    train_path = dataset_dir / "splits/train_query_ids.txt"
    val_path = dataset_dir / "splits/validation_query_ids.txt"
    train_ids = _read_id_lines(train_path)
    val_ids = _read_id_lines(val_path)
    if len(train_ids) != EXPECTED_TRAIN or len(val_ids) != EXPECTED_VAL:
        raise ValueError(f"Expected {EXPECTED_TRAIN}/{EXPECTED_VAL} split IDs, got {len(train_ids)}/{len(val_ids)}")
    if set(train_ids) & set(val_ids):
        raise ValueError("TRAIN and VALIDATION query IDs overlap")

    with dev_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        dev_rows = [row["query_id"].strip() for row in csv.DictReader(handle) if row["query_id"].strip()]
    if len(dev_rows) != EXPECTED_DEV or len(set(dev_rows)) != EXPECTED_DEV:
        raise ValueError(f"Expected {EXPECTED_DEV} unique dev IDs in {dev_csv}")
    split_by_id = {**{q: "TRAIN" for q in train_ids}, **{q: "VALIDATION" for q in val_ids}}
    if set(dev_rows) != set(split_by_id):
        raise ValueError("dev_query_ids.csv does not match train_query_ids + validation_query_ids")

    hashes = {
        "train_query_ids": sha256_file(train_path),
        "validation_query_ids": sha256_file(val_path),
        "dev_query_ids": sha256_file(dev_csv),
    }
    return sorted(split_by_id), split_by_id, hashes


def runtime_versions() -> dict[str, Any]:
    """Capture installed library versions for the runtime manifest."""
    pkgs: dict[str, str | None] = {}
    for pkg in PACKAGES:
        try:
            pkgs[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pkgs[pkg] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": pkgs,
    }


def _check_rank_tie_break(rows: Sequence[Mapping[str, Any]], rank_key: str, score_key: str) -> int:
    """Count ordering violations against (-score, doc_id ASC) for present candidates."""
    present = [r for r in rows if r[rank_key] is not None]
    present.sort(key=lambda r: int(r[rank_key]))
    violations = 0
    for prev, curr in zip(present, present[1:]):
        ps, cs = float(prev[score_key]), float(curr[score_key])
        pd, cd = str(prev["doc_id"]), str(curr["doc_id"])
        if ps < cs or (ps == cs and pd > cd):
            violations += 1
    return violations


def compute_retrieval_parity(
    regen_rows: Sequence[Mapping[str, Any]],
    ref_csv: Path,
    expected_qids: set[str],
    dense_delta_tol: float = DENSE_DELTA_TOL,
) -> dict[str, Any]:
    """Compare regenerated candidate rows against reference candidate_features.csv."""
    regen_by_q: dict[str, list[Mapping[str, Any]]] = {}
    for row in regen_rows:
        regen_by_q.setdefault(str(row["query_id"]), []).append(row)

    ref_by_q: dict[str, list[dict[str, Any]]] = {}
    with ref_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            qid = str(raw["query_id"])
            if qid not in expected_qids:
                continue
            ref_by_q.setdefault(qid, []).append({
                "query_id": qid,
                "doc_id": str(raw["doc_id"]),
                "bm25_rank": int(raw["bm25_rank"]) if raw["bm25_rank"] != "" else None,
                "bm25_score": float(raw["bm25_score"]) if raw["bm25_score"] != "" else None,
                "dense_rank": int(raw["dense_rank"]) if raw["dense_rank"] != "" else None,
                "dense_score": float(raw["dense_score"]) if raw["dense_score"] != "" else None,
                "rrf_rank": int(raw["rrf_rank"]),
                "rrf_score": float(raw["rrf_score"]),
            })

    exact_doc_set_queries = 0
    exact_rrf_rank_queries = 0
    exact_bm25_rank_queries = 0
    exact_dense_rank_queries = 0
    mismatched_doc_set_examples: list[str] = []
    mismatched_rrf_rank_examples: list[str] = []

    bm25_deltas: list[float] = []
    dense_deltas: list[float] = []
    rrf_deltas: list[float] = []

    tie_violations = {"bm25": 0, "dense": 0, "rrf": 0}
    ordered_qids = sorted(expected_qids)
    for qid in ordered_qids:
        reg_list = regen_by_q.get(qid, [])
        ref_list = ref_by_q.get(qid, [])
        tie_violations["bm25"] += _check_rank_tie_break(reg_list, "bm25_rank", "bm25_score")
        tie_violations["dense"] += _check_rank_tie_break(reg_list, "dense_rank", "dense_score")
        tie_violations["rrf"] += _check_rank_tie_break(reg_list, "rrf_rank", "rrf_score")

        reg_map = {str(r["doc_id"]): r for r in reg_list}
        ref_map = {str(r["doc_id"]): r for r in ref_list}
        if set(reg_map) == set(ref_map):
            exact_doc_set_queries += 1
        elif len(mismatched_doc_set_examples) < 10:
            mismatched_doc_set_examples.append(qid)

        reg_rrf = {str(r["doc_id"]): int(r["rrf_rank"]) for r in reg_list}
        ref_rrf = {str(r["doc_id"]): int(r["rrf_rank"]) for r in ref_list}
        if reg_rrf == ref_rrf:
            exact_rrf_rank_queries += 1
        elif len(mismatched_rrf_rank_examples) < 10:
            mismatched_rrf_rank_examples.append(qid)

        reg_bm = {str(r["doc_id"]): r["bm25_rank"] for r in reg_list}
        ref_bm = {str(r["doc_id"]): r["bm25_rank"] for r in ref_list}
        if reg_bm == ref_bm:
            exact_bm25_rank_queries += 1

        reg_de = {str(r["doc_id"]): r["dense_rank"] for r in reg_list}
        ref_de = {str(r["doc_id"]): r["dense_rank"] for r in ref_list}
        if reg_de == ref_de:
            exact_dense_rank_queries += 1

        for did in set(reg_map) & set(ref_map):
            rr, rf = reg_map[did], ref_map[did]
            rrf_deltas.append(abs(float(rr["rrf_score"]) - float(rf["rrf_score"])))
            if rr["bm25_score"] is not None and rf["bm25_score"] is not None:
                bm25_deltas.append(abs(float(rr["bm25_score"]) - float(rf["bm25_score"])))
            if rr["dense_score"] is not None and rf["dense_score"] is not None:
                dense_deltas.append(abs(float(rr["dense_score"]) - float(rf["dense_score"])))

    dense_max = float(max(dense_deltas)) if dense_deltas else float("nan")
    doc_ids_exact = exact_doc_set_queries == len(ordered_qids)
    rrf_ranks_exact = exact_rrf_rank_queries == len(ordered_qids)
    dense_ok = bool(dense_deltas and dense_max <= dense_delta_tol)
    status = "BEHAVIORALLY_EQUIVALENT" if (doc_ids_exact and rrf_ranks_exact and dense_ok) else "PARITY_FAIL"

    return {
        "reference_path": str(ref_csv.as_posix()),
        "reference_sha256": sha256_file(ref_csv),
        "queries_expected": len(ordered_qids),
        "queries_regenerated": len(regen_by_q),
        "queries_reference": len(ref_by_q),
        "regenerated_rows": len(regen_rows),
        "all_pools_size_100": all(len(v) == POOL_SIZE for v in regen_by_q.values()),
        "exact_candidate_doc_set_queries": exact_doc_set_queries,
        "exact_rrf_rank_queries": exact_rrf_rank_queries,
        "exact_bm25_rank_queries": exact_bm25_rank_queries,
        "exact_dense_rank_queries": exact_dense_rank_queries,
        "mismatched_doc_set_query_examples": mismatched_doc_set_examples,
        "mismatched_rrf_rank_query_examples": mismatched_rrf_rank_examples,
        "common_pairs": len(rrf_deltas),
        "bm25_score_max_abs_delta": float(max(bm25_deltas)) if bm25_deltas else None,
        "bm25_score_mean_abs_delta": float(np.mean(bm25_deltas)) if bm25_deltas else None,
        "dense_score_pairs_compared": len(dense_deltas),
        "dense_score_max_abs_delta": dense_max if dense_deltas else None,
        "dense_score_mean_abs_delta": float(np.mean(dense_deltas)) if dense_deltas else None,
        "dense_pairs_over_tol": int(sum(1 for x in dense_deltas if x > dense_delta_tol)),
        "dense_delta_tolerance": dense_delta_tol,
        "rrf_score_max_abs_delta": float(max(rrf_deltas)) if rrf_deltas else None,
        "deterministic_tie_break_violations": tie_violations,
        "status": status,
    }


def build_test_query_id_manifest(
    queries_jsonl: Path,
    dev_csv: Path,
    train_ids_path: Path,
    val_ids_path: Path,
    command_str: str,
) -> dict[str, Any]:
    """Identify the 300 non-development TEST query IDs without opening qrels/test.tsv."""
    with queries_jsonl.open("r", encoding="utf-8") as handle:
        all_qids = [str(json.loads(line)["_id"]) for line in handle if line.strip()]
    if len(all_qids) != len(set(all_qids)):
        raise ValueError("Duplicate _id found in queries.jsonl")

    with dev_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        dev_qids = [row["query_id"].strip() for row in csv.DictReader(handle) if row["query_id"].strip()]
    if len(dev_qids) != EXPECTED_DEV or len(set(dev_qids)) != EXPECTED_DEV:
        raise ValueError(f"Expected {EXPECTED_DEV} unique dev IDs")

    train_qids = _read_id_lines(train_ids_path)
    val_qids = _read_id_lines(val_ids_path)
    if set(train_qids) | set(val_qids) != set(dev_qids):
        raise ValueError("dev_query_ids.csv disagrees with train + validation split files")

    test_set = set(all_qids) - set(dev_qids)
    if len(test_set) != EXPECTED_TEST:
        raise ValueError(f"Expected {EXPECTED_TEST} non-dev TEST query IDs, got {len(test_set)}")
    test_sorted = sorted(test_set, key=lambda q: (0, int(q)) if q.isdigit() else (1, q))
    joined_sha = hashlib.sha256("\n".join(test_sorted).encode("utf-8")).hexdigest()

    return {
        "artifact": "test_query_id_manifest",
        "dataset": "scifact",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generation_command": command_str,
        "runtime": runtime_versions(),
        "sort_order": "numeric_asc_if_digits_else_lexicographic",
        "total_queries_jsonl": len(all_qids),
        "dev_query_count": len(dev_qids),
        "test_query_count": len(test_sorted),
        "dev_test_overlap": len(set(dev_qids) & test_set),
        "test_query_ids_sha256": joined_sha,
        "test_query_ids": test_sorted,
        "source_hashes": {
            "queries_jsonl": sha256_file(queries_jsonl),
            "dev_query_ids_csv": sha256_file(dev_csv),
            "train_query_ids_txt": sha256_file(train_ids_path),
            "validation_query_ids_txt": sha256_file(val_ids_path),
        },
        "test_qrels_opened": False,
        "test_ce_cache_opened": False,
        "provenance_note": "Query-ID bookkeeping manifest derived exclusively from queries.jsonl minus dev_query_ids.csv; does not establish historical D08 non-access.",
    }


def run_retrieval_reconstruction(
    *,
    dataset_dir: Path,
    dev_csv: Path,
    dense_snapshot_dir: Path,
    reference_csv: Path,
    output_dir: Path,
    command_str: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reconstruct 809 x 100 TRAIN+VALIDATION pools with pinned Dense + BM25 + RRF."""
    if not dense_snapshot_dir.is_dir():
        raise FileNotFoundError(f"Missing pinned Dense snapshot directory: {dense_snapshot_dir}")
    weights_path = dense_snapshot_dir / "model.safetensors"
    if not weights_path.is_file() or sha256_file(weights_path) != PINNED_DENSE_WEIGHTS_SHA256:
        raise ValueError("Pinned Dense snapshot model.safetensors missing or hash mismatch")

    ordered_qids, split_by_id, split_hashes = load_dev_splits(dataset_dir, dev_csv)
    corpus, queries, _ = load_beir_dataset(dataset_dir, qrels_split=None)
    if not set(ordered_qids) <= set(queries):
        raise ValueError("Some dev query IDs missing from queries.jsonl")

    from sentence_transformers import SentenceTransformer

    st_model = SentenceTransformer(str(dense_snapshot_dir), device="cpu", local_files_only=True)
    if st_model.max_seq_length != 256 or st_model.get_sentence_embedding_dimension() != 384:
        raise ValueError("Pinned Dense snapshot max_seq_length/dim mismatch")

    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus, model_name=str(dense_snapshot_dir), model=st_model, batch_size=32)

    candidate_rows: list[dict[str, Any]] = []
    for qid in ordered_qids:
        query_text = queries[qid]
        b = bm25.retrieve(query_text, POOL_SIZE)
        d = dense.retrieve(query_text, POOL_SIZE)
        pool = fuse_ranked_lists({"bm25": b, "dense": d}, top_n=POOL_SIZE, k=RRF_K)
        if len(pool) != POOL_SIZE or len({c["id"] for c in pool}) != POOL_SIZE:
            raise ValueError(f"{qid}: invalid fused pool size or duplicate IDs")
        bm_map = {x["id"]: x for x in b}
        de_map = {x["id"]: x for x in d}
        for c in pool:
            did = str(c["id"])
            c["bm25_rank"] = bm_map.get(did, {}).get("rank")
            c["bm25_score"] = bm_map.get(did, {}).get("score")
            c["dense_rank"] = de_map.get(did, {}).get("rank")
            c["dense_score"] = de_map.get(did, {}).get("score")

        q_rows: list[dict[str, Any]] = []
        for idx, c in enumerate(pool):
            br, dr = c["bm25_rank"], c["dense_rank"]
            row = {
                "query_id": qid,
                "doc_id": str(c["id"]),
                "split": split_by_id[qid],
                "bm25_rank": br,
                "bm25_score": c["bm25_score"],
                "dense_rank": dr,
                "dense_score": c["dense_score"],
                "rrf_rank": int(c["rank"]),
                "rrf_score": float(c["rrf_score"]),
                "local_rrf_margin": float(c["rrf_score"] - pool[idx + 1]["rrf_score"]) if idx + 1 < len(pool) else None,
                "rank_displacement": abs(br - dr) if br is not None and dr is not None else None,
            }
            q_rows.append(row)
        # Validate 11D pre-CE schema contract on each reconstructed pool
        _, mat = build_features_2b(q_rows)
        if mat.shape != (POOL_SIZE, 11):
            raise ValueError(f"{qid}: unexpected 2B feature matrix shape {mat.shape}")
        candidate_rows.extend(q_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    pool_csv = output_dir / "regenerated_candidate_pool.csv"
    fields = [
        "query_id", "doc_id", "split", "bm25_rank", "bm25_score",
        "dense_rank", "dense_score", "rrf_rank", "rrf_score",
        "local_rrf_margin", "rank_displacement",
    ]
    with pool_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in candidate_rows:
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})

    parity = compute_retrieval_parity(candidate_rows, reference_csv, set(ordered_qids), DENSE_DELTA_TOL)
    parity_path = output_dir / "retrieval_parity_report.json"
    parity_path.write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8", newline="\n")

    snapshot_files = {
        p.relative_to(dense_snapshot_dir).as_posix(): sha256_file(p)
        for p in sorted(dense_snapshot_dir.rglob("*"))
        if p.is_file()
    }
    idf_digest = hashlib.sha256(
        json.dumps(sorted(bm25._index.idf.items()), separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generation_command": command_str,
        "dataset": "scifact",
        "scope": "TRAIN_PLUS_VALIDATION_ONLY",
        "test_queries_included": False,
        "qrels_opened": False,
        "query_counts": {
            "train": EXPECTED_TRAIN,
            "validation": EXPECTED_VAL,
            "total": len(ordered_qids),
            "rows": len(candidate_rows),
            "pool_size": POOL_SIZE,
        },
        "splits": {
            "source_hashes": split_hashes,
            "train_validation_overlap": 0,
            "split_metadata_sha256": sha256_file(dataset_dir / "splits/split_metadata.json"),
        },
        "corpus_index_fingerprint": {
            "corpus_path": str((dataset_dir / "corpus.jsonl").as_posix()),
            "corpus_sha256": sha256_file(dataset_dir / "corpus.jsonl"),
            "queries_sha256": sha256_file(dataset_dir / "queries.jsonl"),
            "document_count": len(corpus),
            "document_order_sha256": sha256_json(list(corpus)),
            "bm25_vocab_size": len(bm25._index.idf),
            "bm25_idf_sha256": idf_digest,
        },
        "bm25": {
            "implementation": "src.retrieval.bm25.BM25Retriever / rank_bm25.BM25Okapi",
            "version": runtime_versions()["packages"]["rank-bm25"],
            "k1": float(bm25._index.k1),
            "b": float(bm25._index.b),
            "epsilon": float(bm25._index.epsilon),
            "analyzer_regex": r"\w+",
            "lowercase": True,
            "stopword_policy": "none",
            "stemming_policy": "none",
            "document_text_formula": "title + ' ' + text",
            "top_n_before_rrf": POOL_SIZE,
            "tie_break": "(-score, doc_id_asc)",
        },
        "dense": {
            "implementation": "src.retrieval.dense.DenseRetriever",
            "model_id": "sentence-transformers/all-MiniLM-L6-v2",
            "revision": PINNED_DENSE_REVISION,
            "snapshot_path": str(dense_snapshot_dir.as_posix()),
            "snapshot_files_sha256": snapshot_files,
            "tokenizer_revision": PINNED_DENSE_REVISION,
            "device": str(st_model.device),
            "dtype": str(dense._document_embeddings.dtype),
            "batch_size": 32,
            "max_seq_length": int(st_model.max_seq_length),
            "embedding_dimension": int(st_model.get_sentence_embedding_dimension()),
            "normalization": "L2 normalized embeddings with norm floor 1e-12",
            "search_metric": "cosine_similarity_dot_product",
            "top_n_before_rrf": POOL_SIZE,
            "tie_break": "(-score, doc_id_asc)",
        },
        "rrf": {
            "implementation": "src.retrieval.rrf.fuse_ranked_lists",
            "k": RRF_K,
            "pool_size": POOL_SIZE,
            "tie_break": "(-rrf_score, doc_id_asc)",
        },
        "runtime": runtime_versions(),
        "parity_status": parity["status"],
        "output_sha256": {
            "regenerated_candidate_pool.csv": sha256_file(pool_csv),
            "retrieval_parity_report.json": sha256_file(parity_path),
        },
    }
    manifest_path = output_dir / "retrieval_runtime_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest, parity


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/scifact"))
    parser.add_argument("--dev-csv", type=Path, default=Path("results/improvement_2b/b1_preflight/dev_query_ids.csv"))
    parser.add_argument(
        "--dense-snapshot",
        type=Path,
        default=Path("results/improvement_2b/b1_preflight/models/dense/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    )
    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=Path("results/phase2/01_candidate_logging/candidate_features.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/improvement_2b/b1_reconstruction"))
    args = parser.parse_args(argv)

    cmd = " ".join(["python", "-B", str(Path(__file__).as_posix()), *(argv if argv is not None else sys.argv[1:])])
    manifest, parity = run_retrieval_reconstruction(
        dataset_dir=args.dataset_dir,
        dev_csv=args.dev_csv,
        dense_snapshot_dir=args.dense_snapshot,
        reference_csv=args.reference_csv,
        output_dir=args.output_dir,
        command_str=cmd,
    )
    test_manifest = build_test_query_id_manifest(
        queries_jsonl=args.dataset_dir / "queries.jsonl",
        dev_csv=args.dev_csv,
        train_ids_path=args.dataset_dir / "splits/train_query_ids.txt",
        val_ids_path=args.dataset_dir / "splits/validation_query_ids.txt",
        command_str=cmd,
    )
    test_manifest_path = args.output_dir / "test_query_id_manifest.json"
    test_manifest_path.write_text(json.dumps(test_manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    tracked_outputs = [
        args.output_dir / "regenerated_candidate_pool.csv",
        args.output_dir / "retrieval_parity_report.json",
        args.output_dir / "retrieval_runtime_manifest.json",
        test_manifest_path,
    ]
    sha_manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": {
            p.as_posix(): {
                "size_bytes": p.stat().st_size,
                "raw_sha256": sha256_file(p),
                "lf_normalized_sha256": sha256_lf_normalized(p),
            }
            for p in tracked_outputs
        },
    }
    sha_path = args.output_dir / "artifact_sha256_manifest.json"
    sha_path.write_text(json.dumps(sha_manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"parity_status": parity["status"], "rows": manifest["query_counts"]["rows"], "test_queries": test_manifest["test_query_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
