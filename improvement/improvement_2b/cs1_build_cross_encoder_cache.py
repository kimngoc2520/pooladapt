"""Build a development-only, pointwise Cross-Encoder score cache offline.

This script uses ``src.reranking.cross_encoder.CrossEncoderReranker`` for the
primary scoring path. It never reads SciFact TEST qrels or invokes retrieval.
``HF_HUB_OFFLINE`` and ``TRANSFORMERS_OFFLINE`` are set before model creation;
an absent local model cache is therefore a hard failure rather than a download.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
POOL_SIZE = 100
TRAIN_COUNT = 647
VALIDATION_COUNT = 162
RANDOM_SEED = 42
SAMPLE_PER_SPLIT = 500
TOLERANCE = 1e-4


@dataclass(frozen=True)
class Candidate:
    """One immutable candidate row joined to its locked development split."""

    query_id: str
    doc_id: str
    rrf_rank: int
    split: str


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of an input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    """Return a timezone-explicit execution timestamp."""
    return datetime.now(timezone.utc).isoformat()


def unique_prefix(root: Path) -> str:
    """Choose a new output prefix only when a completed prior run occupies base names."""
    base = "cs1_cross_encoder_cache"
    if not any((root / f"{base}_{suffix}").exists() for suffix in ("scores.csv", "metadata.json", "validation.json")):
        return base
    index = 2
    while any((root / f"{base}_run{index}_{suffix}").exists() for suffix in ("scores.csv", "metadata.json", "validation.json")):
        index += 1
    return f"{base}_run{index}"


def load_split_ids(train_path: Path, validation_path: Path) -> dict[str, str]:
    """Load the locked development split mapping without opening TEST files."""
    train = {line.strip() for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    validation = {line.strip() for line in validation_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    if len(train) != TRAIN_COUNT or len(validation) != VALIDATION_COUNT or train & validation:
        raise ValueError("locked TRAIN/VALIDATION split is incomplete or overlapping")
    return {**{query_id: "TRAIN" for query_id in train}, **{query_id: "VALIDATION" for query_id in validation}}


def load_candidates(path: Path, split_by_query: dict[str, str]) -> dict[str, list[Candidate]]:
    """Load the fixed candidate pools and enforce 809 x 100 unique pairs."""
    pools: dict[str, list[Candidate]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            query_id, doc_id = row["query_id"], row["doc_id"]
            if query_id not in split_by_query:
                raise ValueError(f"candidate query {query_id!r} is outside the locked development split")
            pools[query_id].append(Candidate(query_id, doc_id, int(row["rrf_rank"]), split_by_query[query_id]))
    if set(pools) != set(split_by_query) or any(len(pool) != POOL_SIZE for pool in pools.values()):
        raise ValueError("candidate file must contain exactly 809 locked query pools of N=100")
    pairs = [(candidate.query_id, candidate.doc_id) for pool in pools.values() for candidate in pool]
    if len(pairs) != 80900 or len(set(pairs)) != 80900:
        raise ValueError("candidate file has duplicate or missing (query_id, doc_id) pairs")
    normalized = {query_id: sorted(pool, key=lambda item: (item.rrf_rank, item.doc_id)) for query_id, pool in pools.items()}
    if any([candidate.rrf_rank for candidate in pool] != list(range(1, 101)) for pool in normalized.values()):
        raise ValueError("each candidate pool must carry RRF ranks 1..100")
    return normalized


def local_model_revision() -> str:
    """Find the cached revision; fail before inference if the local snapshot is absent."""
    from huggingface_hub import scan_cache_dir

    revisions = [revision for repo in scan_cache_dir().repos if repo.repo_id == MODEL_ID for revision in repo.revisions]
    if not revisions:
        raise RuntimeError(f"local Hugging Face cache does not contain {MODEL_ID}; refusing to download weights")
    if len(revisions) != 1:
        raise RuntimeError(f"ambiguous local cache revisions for {MODEL_ID}: {[revision.commit_hash for revision in revisions]}")
    return revisions[0].commit_hash


def checkpoint_rows(path: Path, known_pairs: set[tuple[str, str]]) -> dict[str, dict[str, Any]]:
    """Read a completed checkpoint and prove it matches this immutable candidate pool."""
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pair = (row["query_id"], row["doc_id"])
            key = f"{pair[0]}\0{pair[1]}"
            if pair not in known_pairs or row["split"] not in {"TRAIN", "VALIDATION"} or key in rows:
                raise ValueError(f"invalid checkpoint row in {path}")
            score = float(row["ce_score"])
            if not math.isfinite(score):
                raise ValueError(f"non-finite checkpoint score in {path}")
            rows[key] = row
    return rows


def write_checkpoint(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a single complete chunk checkpoint without overwriting a prior chunk."""
    if path.exists():
        raise FileExistsError(f"checkpoint already exists: {path}")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["query_id", "doc_id", "split", "rrf_rank", "ce_score"])
        writer.writeheader()
        writer.writerows(rows)


def candidate_dicts(pool: list[Candidate], corpus: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Use the same corpus-plus-candidate construction as the development baseline."""
    result: list[dict[str, Any]] = []
    for candidate in pool:
        if candidate.doc_id not in corpus:
            raise ValueError(f"candidate document {candidate.doc_id!r} is absent from corpus")
        result.append({**corpus[candidate.doc_id], "id": candidate.doc_id, "rrf_rank": candidate.rrf_rank})
    return result


def score_pool(reranker: Any, query: str, pool: list[Candidate], corpus: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Score all N=100 pairs through the existing baseline reranker code path."""
    ranked = reranker.rerank(query, candidate_dicts(pool, corpus), top_k=None)
    if len(ranked) != POOL_SIZE:
        raise ValueError("baseline reranker did not return 100 pointwise scores")
    scores = {str(item["id"]): float(item["reranker_score"]) for item in ranked}
    if len(scores) != POOL_SIZE or not all(math.isfinite(score) for score in scores.values()):
        raise ValueError("baseline reranker produced duplicate or non-finite scores")
    return scores


def ordered_top10(rows: Iterable[dict[str, Any]]) -> list[str]:
    """Apply the approved deterministic CE/rrf/doc-id ranking tie-break."""
    return [row["doc_id"] for row in sorted(rows, key=lambda row: (-float(row["ce_score"]), int(row["rrf_rank"]), row["doc_id"]))[:10]]


def load_saved_full_rankings(results_dir: Path, expected_ids: set[str]) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Read saved development full-rerank top-10 IDs, rejecting unexpected caches."""
    rankings: dict[str, list[str]] = {}
    metadata: dict[str, Any] = {}
    for split, count in (("train", TRAIN_COUNT), ("validation", VALIDATION_COUNT)):
        artifact = json.loads((results_dir / split / "reranking_results.json").read_text(encoding="utf-8"))
        if artifact.get("dataset") != "scifact" or artifact.get("split") != split or artifact.get("num_queries") != count:
            raise ValueError("unexpected saved reranking cache metadata")
        predictions = artifact.get("methods", {}).get("full_rerank", {}).get("predictions")
        if not isinstance(predictions, list) or len(predictions) != count:
            raise ValueError("saved full-rerank predictions are unavailable")
        for record in predictions:
            query_id, docs = record.get("query_id"), record.get("document_ids")
            if not isinstance(query_id, str) or not isinstance(docs, list) or len(docs) != 10 or len(set(docs)) != 10 or query_id in rankings:
                raise ValueError("unexpected saved full-rerank record")
            rankings[query_id] = docs
        metadata[split] = artifact.get("metadata", {})
    if set(rankings) != expected_ids:
        raise ValueError("saved full-rerank query IDs do not match development candidates")
    return rankings, metadata


def sample_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the registered 500 TRAIN + 500 VALIDATION pointwise pairs."""
    rng = random.Random(RANDOM_SEED)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)
    return rng.sample(by_split["TRAIN"], SAMPLE_PER_SPLIT) + rng.sample(by_split["VALIDATION"], SAMPLE_PER_SPLIT)


def score_sample_via_reranker(reranker: Any, selected: list[dict[str, Any]], queries: dict[str, str], corpus: dict[str, dict[str, Any]]) -> dict[tuple[str, str], float]:
    """Rescore a fixed sample through the unchanged baseline reranker method."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        grouped[row["query_id"]].append(row)
    scores: dict[tuple[str, str], float] = {}
    for query_id, group in grouped.items():
        candidates = [{**corpus[row["doc_id"]], "id": row["doc_id"], "rrf_rank": int(row["rrf_rank"])} for row in group]
        for item in reranker.rerank(queries[query_id], candidates, top_k=None):
            scores[(query_id, str(item["id"]))] = float(item["reranker_score"])
    return scores


def score_sample_batch(model: Any, reranker: Any, selected: list[dict[str, Any]], queries: dict[str, str], corpus: dict[str, dict[str, Any]], batch_size: int) -> dict[tuple[str, str], float]:
    """Use the loaded baseline CrossEncoder with only its documented batch-size parameter."""
    pairs = [(queries[row["query_id"]], reranker._document_text({**corpus[row["doc_id"]], "id": row["doc_id"]})) for row in selected]
    scores = model.predict(pairs, batch_size=batch_size)
    if len(scores) != len(selected):
        raise ValueError("batch-sensitivity scoring returned an unexpected number of scores")
    return {(row["query_id"], row["doc_id"]): float(score) for row, score in zip(selected, scores)}


def delta_report(reference: dict[tuple[str, str], float], rerun: dict[tuple[str, str], float], selected: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize raw floating-point deltas and sample-local top-10 ranking changes."""
    if set(reference) != set(rerun):
        raise ValueError("reproducibility score keys do not match")
    deltas = [abs(reference[key] - rerun[key]) for key in reference]
    by_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        key = (row["query_id"], row["doc_id"])
        by_query[row["query_id"]].append({**row, "reference_score": reference[key], "rerun_score": rerun[key]})
    changed_order = changed_set = 0
    for values in by_query.values():
        reference_top = [row["doc_id"] for row in sorted(values, key=lambda row: (-row["reference_score"], int(row["rrf_rank"]), row["doc_id"]))[:10]]
        rerun_top = [row["doc_id"] for row in sorted(values, key=lambda row: (-row["rerun_score"], int(row["rrf_rank"]), row["doc_id"]))[:10]]
        if reference_top != rerun_top:
            changed_order += 1
        if set(reference_top) != set(rerun_top):
            changed_set += 1
    return {"max_abs_delta": max(deltas), "mean_abs_delta": statistics.mean(deltas), "pairs_exceeding_absolute_tolerance": sum(delta > TOLERANCE for delta in deltas), "sample_queries_top10_order_changed": changed_order, "sample_queries_top10_set_changed": changed_set}


def main() -> None:
    """Run cache construction, then the mandatory integrity, parity, and stability gates."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=Path("results/phase2/01_candidate_logging/candidate_features.csv"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/scifact"))
    parser.add_argument("--train-ids", type=Path, default=Path("data/scifact/splits/train_query_ids.txt"))
    parser.add_argument("--validation-ids", type=Path, default=Path("data/scifact/splits/validation_query_ids.txt"))
    parser.add_argument("--reranking-dir", type=Path, default=Path("results/phase2/development_reranking"))
    parser.add_argument("--output-dir", type=Path, default=Path("improvement/improvement_2b"))
    parser.add_argument("--chunk-queries", type=int, default=10)
    parser.add_argument("--resume-checkpoint-dir", type=Path, help="Existing checkpoint directory to verify and resume; final artifacts must not already exist.")
    args = parser.parse_args()
    if args.chunk_queries < 1:
        raise ValueError("--chunk-queries must be positive")

    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.resume_checkpoint_dir:
        checkpoint_dir = args.resume_checkpoint_dir
        if checkpoint_dir.parent.resolve() != args.output_dir.resolve() or not checkpoint_dir.name.endswith("_checkpoints"):
            raise ValueError("resume checkpoint directory must be an output-dir child named <prefix>_checkpoints")
        if not checkpoint_dir.is_dir():
            raise FileNotFoundError(f"resume checkpoint directory not found: {checkpoint_dir}")
        prefix = checkpoint_dir.name.removesuffix("_checkpoints")
    else:
        prefix = unique_prefix(args.output_dir)
        checkpoint_dir = args.output_dir / f"{prefix}_checkpoints"
        checkpoint_dir.mkdir(exist_ok=False)
    scores_output = args.output_dir / f"{prefix}_scores.csv"
    metadata_output = args.output_dir / f"{prefix}_metadata.json"
    validation_output = args.output_dir / f"{prefix}_validation.json"
    if args.resume_checkpoint_dir and any(path.exists() for path in (scores_output, metadata_output, validation_output)):
        raise FileExistsError("completed artifact exists; refusing to overwrite it during resume")

    split_by_query = load_split_ids(args.train_ids, args.validation_ids)
    pools = load_candidates(args.candidates, split_by_query)
    revision = local_model_revision()
    candidate_sha = sha256(args.candidates)
    known_pairs = {(candidate.query_id, candidate.doc_id) for pool in pools.values() for candidate in pool}
    manifest = {"model_id": MODEL_ID, "model_revision": revision, "candidate_sha256": candidate_sha, "candidate_rows": 80900, "chunk_queries": args.chunk_queries, "started_at": utc_now()}
    prior_rows: list[dict[str, Any]] = []
    if args.resume_checkpoint_dir:
        manifest_path = checkpoint_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError("resume checkpoint manifest is missing")
        prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for field in ("model_id", "model_revision", "candidate_sha256", "candidate_rows", "chunk_queries"):
            if prior_manifest.get(field) != manifest[field]:
                raise ValueError(f"resume checkpoint manifest mismatch for {field}")
        recovered: dict[str, dict[str, Any]] = {}
        for path in sorted(checkpoint_dir.glob("chunk_*.csv")):
            recovered.update(checkpoint_rows(path, known_pairs))
        prior_rows = list(recovered.values())
    else:
        (checkpoint_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Imports occur after offline switches and after the explicit local-cache check.
    from src.data import load_beir_dataset
    from src.reranking.cross_encoder import CrossEncoderReranker
    import importlib.metadata as package_metadata

    corpus, queries, _ = load_beir_dataset(args.dataset_dir)
    if not set(pools) <= set(queries):
        raise ValueError("some development candidate queries are absent from queries.jsonl")
    # ``None`` is supplied at construction so the baseline's own rerank method
    # returns every pointwise score rather than its default top-10 truncation.
    reranker = CrossEncoderReranker(model_name=MODEL_ID, top_k=None)
    reranker.warm_up()
    model = reranker._get_model()
    default_batch_size = inspect.signature(model.predict).parameters["batch_size"].default
    alternate_batch_size = max(1, (int(default_batch_size) // 2) or 2)
    model_device = str(getattr(model, "device", reranker.effective_device))
    activation = str(getattr(model, "activation_fn", "unavailable"))
    max_length = getattr(model, "max_length", None)
    tokenizer = getattr(model, "tokenizer", None)

    all_rows: list[dict[str, Any]] = prior_rows
    completed_query_ids = {row["query_id"] for row in prior_rows}
    query_ids = sorted(pools)
    for chunk_index, start in enumerate(range(0, len(query_ids), args.chunk_queries)):
        chunk_query_ids = query_ids[start:start + args.chunk_queries]
        present = set(chunk_query_ids) & completed_query_ids
        if present:
            if present != set(chunk_query_ids) or sum(row["query_id"] in present for row in all_rows) != len(chunk_query_ids) * POOL_SIZE:
                raise ValueError(f"resume checkpoint contains incomplete chunk {chunk_index}")
            continue
        chunk_rows: list[dict[str, Any]] = []
        for query_id in chunk_query_ids:
            scores = score_pool(reranker, queries[query_id], pools[query_id], corpus)
            chunk_rows.extend({"query_id": candidate.query_id, "doc_id": candidate.doc_id, "split": candidate.split, "rrf_rank": candidate.rrf_rank, "ce_score": repr(scores[candidate.doc_id])} for candidate in pools[query_id])
        checkpoint = checkpoint_dir / f"chunk_{chunk_index:03d}.csv"
        write_checkpoint(checkpoint, chunk_rows)
        all_rows.extend(chunk_rows)
        print(f"checkpoint {chunk_index + 1}: {len(chunk_query_ids)} queries; {len(all_rows)}/80900 pairs", flush=True)

    if len(all_rows) != 80900 or len({(row["query_id"], row["doc_id"]) for row in all_rows}) != 80900:
        raise ValueError("cache construction did not produce exactly 80,900 unique pairs")
    if not all(math.isfinite(float(row["ce_score"])) for row in all_rows):
        raise ValueError("cache contains non-finite scores")
    if {(row["query_id"], row["doc_id"]) for row in all_rows} != known_pairs:
        raise ValueError("cache pairs do not exactly match candidate input pairs")
    with scores_output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["query_id", "doc_id", "split", "rrf_rank", "ce_score"])
        writer.writeheader()
        writer.writerows(all_rows)

    saved_rankings, saved_metadata = load_saved_full_rankings(args.reranking_dir, set(pools))
    rows_by_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        rows_by_query[row["query_id"]].append(row)
    exact_order = same_set_different_order = different_set = 0
    parity_examples: list[dict[str, Any]] = []
    for query_id in sorted(pools):
        recomputed = ordered_top10(rows_by_query[query_id])
        saved = saved_rankings[query_id]
        if recomputed == saved:
            exact_order += 1
        elif set(recomputed) == set(saved):
            same_set_different_order += 1
        else:
            different_set += 1
            ordered_all = sorted(rows_by_query[query_id], key=lambda row: (-float(row["ce_score"]), int(row["rrf_rank"]), row["doc_id"]))
            parity_examples.append({"query_id": query_id, "only_recomputed": sorted(set(recomputed) - set(saved)), "only_saved": sorted(set(saved) - set(recomputed)), "rank10_doc_id": ordered_all[9]["doc_id"], "rank10_ce_score": float(ordered_all[9]["ce_score"]), "rank11_doc_id": ordered_all[10]["doc_id"], "rank11_ce_score": float(ordered_all[10]["ce_score"]), "rank10_minus_rank11": float(ordered_all[9]["ce_score"]) - float(ordered_all[10]["ce_score"])})

    selected = sample_rows(all_rows)
    cached_sample = {(row["query_id"], row["doc_id"]): float(row["ce_score"]) for row in selected}
    same_configuration = score_sample_via_reranker(reranker, selected, queries, corpus)
    batch_sensitivity = score_sample_batch(model, reranker, selected, queries, corpus, alternate_batch_size)
    validation = {
        "data_integrity": {"unique_queries": len(pools), "queries_with_exactly_100_candidates": sum(len(pool) == 100 for pool in pools.values()), "unique_pairs": len(known_pairs), "expected_pairs": 80900, "all_cache_pairs_match_source": {(row["query_id"], row["doc_id"]) for row in all_rows} == known_pairs, "split_counts": {"TRAIN": sum(row["split"] == "TRAIN" for row in all_rows), "VALIDATION": sum(row["split"] == "VALIDATION" for row in all_rows)}, "finite_scores": True},
        "baseline_parity": {"compared_queries": len(pools), "exact_set_and_order": exact_order, "same_set_different_order": same_set_different_order, "different_set": different_set, "examples_for_different_set": parity_examples, "status": "PASSED" if different_set == 0 else "PARITY NOT PASSED — not approved for CS2"},
        "numerical_stability": {"sample_seed": RANDOM_SEED, "sample_pairs": len(selected), "sample_split_counts": {"TRAIN": SAMPLE_PER_SPLIT, "VALIDATION": SAMPLE_PER_SPLIT}, "absolute_tolerance": TOLERANCE, "same_configuration": {**delta_report(cached_sample, same_configuration, selected), "device": model_device, "batch_size": int(default_batch_size), "dtype": str(getattr(getattr(model, "model", None), "dtype", "unavailable"))}, "batch_size_sensitivity": {**delta_report(cached_sample, batch_sensitivity, selected), "device": model_device, "reference_batch_size": int(default_batch_size), "rerun_batch_size": alternate_batch_size, "dtype": str(getattr(getattr(model, "model", None), "dtype", "unavailable") )}},
    }
    validation_output.write_text(json.dumps(validation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    metadata = {"model_id": MODEL_ID, "model_revision": revision, "tokenizer_revision": revision, "activation_function": activation, "input_construction": "CrossEncoderReranker._document_text: candidate['text'] when present; otherwise contents; otherwise title + newline + document", "max_length": max_length, "truncation": "SentenceTransformers CrossEncoder tokenizer/model default; baseline does not override it", "device": model_device, "batch_size": int(default_batch_size), "package_versions": {name: package_metadata.version(name) for name in ("sentence-transformers", "torch", "transformers", "huggingface-hub")}, "candidate_features": {"path": str(args.candidates), "sha256": candidate_sha, "rows": 80900, "pool_size": POOL_SIZE}, "split": {"TRAIN_queries": TRAIN_COUNT, "VALIDATION_queries": VALIDATION_COUNT}, "offline_environment": {"HF_HUB_OFFLINE": os.environ["HF_HUB_OFFLINE"], "TRANSFORMERS_OFFLINE": os.environ["TRANSFORMERS_OFFLINE"]}, "execution": {"started_at": manifest["started_at"], "finished_at": utc_now(), "elapsed_seconds": time.perf_counter() - started, "command": " ".join(sys.argv), "chunk_queries": args.chunk_queries}, "saved_full_rerank_device_and_batch_size": "not recorded in existing saved reranking artifacts", "saved_full_rerank_metadata": saved_metadata, "artifacts": {"scores": str(scores_output), "validation": str(validation_output), "checkpoints": str(checkpoint_dir)}, "cache_status": validation["baseline_parity"]["status"], "provenance_limitation": "The baseline code does not pin a Hugging Face revision; this run records the single local cached revision used."}
    metadata_output.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"pairs_scored": len(all_rows), "parity": validation["baseline_parity"], "validation": str(validation_output), "metadata": str(metadata_output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
