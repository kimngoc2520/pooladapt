"""Corpus-only FiQA preparation and synthetic smoke tests; never loads benchmarks."""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from run_cross_domain import (
    ROOT, DEFAULT_CONFIG, BM25Retriever, DenseRetriever, CrossEncoderReranker,
    CandidateScores, ScoreCache, a1_features, authorize, build_pool,
    candidate_features, dense_model, digest, hydrate_dense, identity,
    load_corpus_only, local_model_identity, ndcg_at_k, recall_at_k, mrr_at_k,
    offline_models, read_config, select_exact, summarize,
)
from src.retrieval.bm25 import tokenize


def atomic_json(path: Path, value: Any) -> None:
    """Publish a checkpoint only after its associated data have been flushed."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def resources() -> dict[str, int]:
    """Measure available resources rather than assuming GPU/RAM/disk capacity."""
    return {"available_ram_bytes": psutil.virtual_memory().available,
            "process_rss_bytes": psutil.Process().memory_info().rss,
            "disk_free_bytes": shutil.disk_usage(ROOT).free}


def guarded_bm25(corpus: dict[str, dict[str, Any]], config: dict[str, Any]) -> tuple[BM25Retriever | None, dict[str, Any]]:
    """Initialize the existing index if a conservative live RAM check permits it."""
    sample = list(corpus.values())[:512]
    average = float(np.mean([len(set(tokenize(f"{doc.get('title', '')} {doc['text']}"))) for doc in sample]))
    estimated = int(len(corpus) * (average * config["resources"]["bm25_estimated_bytes_per_unique_token"] + 64))
    available = psutil.virtual_memory().available
    info = {"implementation": "src.retrieval.bm25.BM25Retriever / BM25Okapi defaults",
            "estimated_index_bytes": estimated, "available_ram_bytes": available,
            "serialization": "No persistence API in existing retriever; runtime initialization required",
            "index_path": None, "tokenizer": "Existing lowercase regex word tokenizer; no extra cleaning"}
    if available < estimated + config["resources"]["memory_reserve_bytes"]:
        return None, {**info, "status": "DEFERRED_MEMORY_GUARD", "reason": "Estimated index plus reserve exceeds available RAM"}
    started = time.perf_counter()
    index = BM25Retriever(corpus)
    if index.document_ids != list(corpus):
        raise ValueError("BM25 document alignment differs")
    return index, {**info, "status": "BUILT_VALIDATED_IN_MEMORY", "initialization_seconds": time.perf_counter() - started,
                   "runtime_rebuild_required": True, "idf_source": "Full FiQA corpus, original BM25Okapi formulas"}


def cache_location(config: dict[str, Any], corpus_info: dict[str, Any], model_info: dict[str, Any]) -> Path:
    """Isolate dataset, exact corpus, model weights and encoding configuration."""
    # Batch/device/path are execution settings, not embedding semantics. Old
    # path-bound caches stay intact and can be explicitly validated and copied.
    fingerprint = identity(semantic_contract(encoding_contract(corpus_info, model_info, [], 256)) | {"rows": None, "document_order_sha256": None})
    return ROOT / config["cache_root"] / "dense" / corpus_info["sha256"] / fingerprint


def semantic_contract(contract: dict[str, Any]) -> dict[str, Any]:
    """Compare exact semantic identities across machines without absolute paths."""
    value = json.loads(json.dumps(contract))
    value["model"].pop("local_snapshot", None)
    value["model"].pop("revision_limit", None)
    return value


def inspect_checkpoint(cache: Path, corpus_info: dict[str, Any], model_info: dict[str, Any],
                       ids: list[str], max_length: int = 256) -> tuple[np.ndarray, dict[str, Any]]:
    """Read and validate every committed row; never consume an uncommitted tail."""
    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    expected = encoding_contract(corpus_info, model_info, ids, max_length)
    if semantic_contract(metadata["contract"]) != semantic_contract(expected):
        raise ValueError("Foreign corpus/model/revision/tokenizer/preprocessing cache")
    if json.loads((cache / "document_ids.json").read_text(encoding="utf-8")) != ids:
        raise ValueError("Cached ID-to-embedding ordering mismatch")
    embeddings = np.load(cache / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    if (embeddings.shape != (len(ids), 384) or list(embeddings.shape) != metadata["shape"]
            or embeddings.dtype != np.float32):
        raise ValueError("Embedding shape/dtype mismatch")
    committed = metadata["completed_rows"]
    if (not isinstance(committed, int) or isinstance(committed, bool) or not 0 <= committed <= len(ids)
            or metadata["status"] not in ("INCOMPLETE", "COMPLETE")
            or (metadata["status"] == "COMPLETE" and committed != len(ids))):
        raise ValueError("Invalid checkpoint boundary/status")
    for start in range(0, committed, 2048):
        part = embeddings[start:min(committed, start + 2048)]
        if not np.isfinite(part).all() or not np.allclose(np.linalg.norm(part, axis=1), 1, atol=2e-5, rtol=0):
            raise ValueError("Nonfinite or incorrectly normalized committed embeddings")
    if metadata["status"] == "COMPLETE":
        if (digest(cache / "embeddings.npy") != metadata["embedding_sha256"]
                or digest(cache / "document_ids.json") != metadata["document_ids_sha256"]):
            raise ValueError("Completed cache byte hash mismatch")
    return embeddings, metadata


def encoding_contract(corpus_info: dict[str, Any], model_info: dict[str, Any], ids: list[str], max_length: int) -> dict[str, Any]:
    """Describe fixed row alignment, local weights and original text processing."""
    return {"dataset": "fiqa", "corpus_sha256": corpus_info["sha256"], "document_order_sha256": identity(ids),
            "model": model_info, "max_seq_length": max_length, "dtype": "float32",
            "text_construction": "title + single space + text, without stripping",
            "normalization": "src.retrieval.dense.DenseRetriever._normalize, floor=1e-12",
            "rows": len(ids)}


def verify_dense_cache(cache: Path, corpus_info: dict[str, Any], model_info: dict[str, Any],
                       ids: list[str], max_length: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify a complete compatible cache in bounded chunks without overwriting."""
    embeddings, metadata = inspect_checkpoint(cache, corpus_info, model_info, ids, max_length)
    if metadata["status"] != "COMPLETE" or metadata["completed_rows"] != len(ids):
        raise ValueError("Dense cache is incomplete; resume preparation first")
    return embeddings, metadata


def prepare_embeddings(corpus: dict[str, dict[str, Any]], corpus_info: dict[str, Any], model: Any,
                       model_info: dict[str, Any], config: dict[str, Any], device: str,
                       resume: bool) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Encode with the original methods, checkpointing committed row boundaries."""
    ids = list(corpus)
    cache = cache_location(config, corpus_info, model_info)
    metadata_path = cache / "metadata.json"
    contract = encoding_contract(corpus_info, model_info, ids, model.max_seq_length)
    batch = config["dense"]["batch_size"]
    block = config["dense"]["checkpoint_rows"]
    model_dimension = int(model.get_sentence_embedding_dimension())
    required_bytes = len(ids) * model_dimension * 4
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["status"] == "COMPLETE":
            embeddings, metadata = verify_dense_cache(cache, corpus_info, model_info, ids, model.max_seq_length)
            return embeddings, {**metadata, "cache_path": str(cache.relative_to(ROOT)), "reuse": "VERIFIED_COMPLETE_CACHE"}
        if not resume or semantic_contract(metadata["contract"]) != semantic_contract(contract):
            raise ValueError("Partial cache exists: explicit --resume and identical encoding contract required")
        checked, _ = inspect_checkpoint(cache, corpus_info, model_info, ids, model.max_seq_length)
        del checked
        embeddings = np.load(cache / "embeddings.npy", mmap_mode="r+", allow_pickle=False)
        if embeddings.shape != (len(ids), model_dimension) or embeddings.dtype != np.float32:
            raise ValueError("Partial embedding layout differs")
        start = metadata["completed_rows"]
        for offset in range(0, start, 2048):
            if not np.isfinite(embeddings[offset:min(start, offset + 2048)]).all():
                raise ValueError("Committed cache rows are nonfinite")
    else:
        if cache.exists():
            raise ValueError("Unrecognized cache directory exists; refusing overwrite")
        if shutil.disk_usage(ROOT).free < required_bytes + config["resources"]["minimum_disk_reserve_bytes"]:
            return None, {"status": "DEFERRED_DISK", "required_embedding_bytes": required_bytes, "cache_path": str(cache.relative_to(ROOT))}
        cache.mkdir(parents=True, exist_ok=False)
        (cache / "document_ids.json").write_text(json.dumps(ids) + "\n", encoding="utf-8")
        embeddings = np.lib.format.open_memmap(cache / "embeddings.npy", mode="w+", dtype=np.float32, shape=(len(ids), model_dimension))
        start = 0
        metadata = {"contract": contract, "status": "INCOMPLETE", "completed_rows": 0,
                    "shape": [len(ids), model_dimension], "batch_size": batch, "checkpoint_rows": block,
                    "device": device, "device_history": [device]}
        embeddings.flush()
        atomic_json(metadata_path, metadata)
    if device not in metadata["device_history"]:
        metadata["device_history"].append(device)
    execution = {"device": device, "batch_size": batch, "checkpoint_rows": block, "start_row": start}
    metadata.setdefault("execution_history", []).append(execution)
    retriever = hydrate_dense(corpus, model, embeddings, config["dense"]["model_id"])
    for offset in range(start, len(ids), block):
        if (cache / "STOP_AFTER_CHECKPOINT").exists():
            metadata["stop_reason"] = "Cooperative stop requested at committed checkpoint"
            atomic_json(metadata_path, metadata)
            return embeddings, {**metadata, "cache_path": str(cache.relative_to(ROOT))}
        if psutil.virtual_memory().available < config["resources"]["minimum_embedding_available_bytes"]:
            metadata["stop_reason"] = "Live available RAM below configured safety floor"
            atomic_json(metadata_path, metadata)
            return embeddings, {**metadata, "cache_path": str(cache.relative_to(ROOT))}
        stop = min(len(ids), offset + block)
        texts = [f"{corpus[qid].get('title', '')} {corpus[qid]['text']}" for qid in ids[offset:stop]]
        encoded = DenseRetriever._normalize(retriever._encode(texts, batch_size=batch))
        if encoded.shape != (stop - offset, model_dimension) or not np.isfinite(encoded).all():
            raise ValueError("Encoder returned invalid dimensions/nonfinite values")
        embeddings[offset:stop] = encoded
        embeddings.flush()
        metadata["completed_rows"] = stop
        atomic_json(metadata_path, metadata)
        print(f"Dense FiQA checkpoint {stop}/{len(ids)} on {device}; available RAM={psutil.virtual_memory().available // 1048576} MiB", flush=True)
    metadata["status"] = "COMPLETE"
    metadata.pop("stop_reason", None)
    metadata["embedding_sha256"] = digest(cache / "embeddings.npy")
    metadata["document_ids_sha256"] = digest(cache / "document_ids.json")
    metadata["file_size_bytes"] = (cache / "embeddings.npy").stat().st_size
    atomic_json(metadata_path, metadata)
    embeddings, metadata = verify_dense_cache(cache, corpus_info, model_info, ids, model.max_seq_length)
    return embeddings, {**metadata, "cache_path": str(cache.relative_to(ROOT)), "reuse": "NEW_COMPLETE_CACHE"}


class MockScorer:
    """Invented equal scores for interface tests only; never a learned model."""
    def score(self, query_id: str, features: list[dict[str, Any]]) -> CandidateScores:
        return CandidateScores(query_id, [row["doc_id"] for row in features], [0.] * len(features))


class InterfaceTests(unittest.TestCase):
    """Minimal synthetic guards and integration-contract tests."""
    def setUp(self) -> None:
        self.pool = [{"id": f"SYNTH-D{i}", "rank": i + 1, "rrf_score": 1 / (61 + i),
                      "bm25_rank": None, "dense_rank": None, "text": "synthetic"} for i in range(100)]

    def test_scorer_alignment_selection_and_unavailable(self) -> None:
        for k in (10, 20, 30, 50, 100):
            self.assertEqual(select_exact("SYNTH-Q", self.pool, k, MockScorer(), True), self.pool[:k])
        with self.assertRaises(RuntimeError):
            select_exact("SYNTH-Q", self.pool, 10, None, True)
        class Misaligned(MockScorer):
            def score(self, query_id: str, features: list[dict[str, Any]]) -> CandidateScores:
                return CandidateScores(query_id, [row["doc_id"] for row in features][::-1], [0.] * len(features))
        with self.assertRaises(ValueError):
            select_exact("SYNTH-Q", self.pool, 10, Misaligned(), True)

    def test_missing_candidate_fields(self) -> None:
        features = candidate_features("SYNTH-Q", self.pool)
        self.assertIsNone(features[0]["bm25_rank"])
        self.assertIsNone(features[0]["rank_displacement"])
        self.assertIsNone(features[-1]["local_rrf_margin"])

    def test_benchmark_disabled_before_file_access(self) -> None:
        from unittest.mock import patch
        with patch.object(Path, "open", side_effect=AssertionError("No file must open before authorization")):
            with self.assertRaises(PermissionError):
                authorize(None, DEFAULT_CONFIG)

    def test_metrics_and_statistics_synthetic_only(self) -> None:
        self.assertEqual(ndcg_at_k(["SYNTH-D"], {"SYNTH-D": 1}), 1)
        self.assertEqual(recall_at_k(["SYNTH-D"], ["SYNTH-D"]), 1)
        self.assertEqual(mrr_at_k(["SYNTH-D"], ["SYNTH-D"]), 1)
        records = [{"query_id": q, "configuration": name, "K": 100 if name == "Reference" else 10,
                    "ndcg10": 1., "recall10": 1., "mrr10": 1., "selector_seconds": 0.,
                    "end_to_end_seconds": .1, "uncached_ce_pairs": 0}
                   for name in ("Reference", "C0") for q in ("SYNTH-A", "SYNTH-B")]
        summary = summarize(records)
        self.assertEqual(summary["paired_quality_comparisons_vs_full"][0]["ci95"], (0., 0.))

    def test_cache_serialization_and_namespace(self) -> None:
        class FakeReranker:
            calls = 0
            _document_text = staticmethod(lambda row: row["text"])
            def rerank(self, query: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
                self.calls += 1
                return [dict(row, reranker_score=.5) for row in candidates]
        with tempfile.TemporaryDirectory() as folder:
            name = Path(folder) / "synthetic.sqlite3"
            scorer = FakeReranker()
            cache = ScoreCache(name, {"scope": "synthetic_unit_test"})
            first = cache.rerank("SYNTH-Q", "synthetic", self.pool[:3], scorer)
            cache.close()
            cache = ScoreCache(name, {"scope": "synthetic_unit_test"})
            self.assertEqual(first, cache.rerank("SYNTH-Q", "synthetic", self.pool[:3], scorer))
            self.assertEqual(scorer.calls, 1)
            cache.close()
            with self.assertRaises(ValueError):
                ScoreCache(name, {"scope": "foreign"})


def smoke(corpus: dict[str, dict[str, Any]], corpus_info: dict[str, Any], config: dict[str, Any],
          model: Any, embeddings: np.ndarray | None, completed: int, device: str) -> dict[str, Any]:
    """Use only an invented query and first 128 permitted corpus documents."""
    import torch
    subset = dict(list(corpus.items())[:config["smoke"]["corpus_subset_documents"]])
    bm25 = BM25Retriever(subset)
    if embeddings is None or completed < len(subset):
        texts = [f"{doc.get('title', '')} {doc['text']}" for doc in subset.values()]
        scratch = hydrate_dense(subset, model, np.zeros((len(subset), model.get_sentence_embedding_dimension()), np.float32), config["dense"]["model_id"])
        subset_embeddings = DenseRetriever._normalize(scratch._encode(texts, batch_size=config["dense"]["batch_size"]))
    else:
        subset_embeddings = embeddings[:len(subset)]
    dense = hydrate_dense(subset, model, subset_embeddings, config["dense"]["model_id"])
    query, qid = config["smoke"]["synthetic_query"], config["smoke"]["synthetic_query_id"]
    pool, sparse, neural = build_pool(query, subset, bm25, dense)
    features = candidate_features(qid, pool)
    feature_order = json.loads((ROOT / config["a1_schema"]).read_text())["feature_columns"]
    extracted = a1_features(query, pool, sparse, neural, subset, bm25, feature_order)
    if list(extracted) != feature_order or len(extracted) != 12 or len(features) != 100:
        raise ValueError("Feature schema incompatibility")
    selected = select_exact(qid, pool, 20, MockScorer(), True)
    if [row["id"] for row in selected] != [row["id"] for row in pool[:20]]:
        raise ValueError("Deterministic mock tie selection differs")
    # Only three synthetic-query/document pairs; never a benchmark query.
    offline_models()
    from sentence_transformers import CrossEncoder
    ce_model = CrossEncoder(config["cross_encoder"]["local_snapshot"], device=device, local_files_only=True)
    reranker = CrossEncoderReranker(model=ce_model, device=device)
    ce_info = local_model_identity(config["cross_encoder"])
    namespace = {"dataset": "fiqa", "corpus_sha256": corpus_info["sha256"], "model": ce_info,
                 "preprocessing": {"document_text": config["cross_encoder"]["document_text"], "max_length": ce_model.max_length},
                 "scope": "synthetic_smoke_only"}
    cache_path = ROOT / config["cache_root"] / "cross_encoder" / (identity(namespace) + ".sqlite3")
    chosen = pool[:config["smoke"]["cross_encoder_pairs"]]
    cache = ScoreCache(cache_path, namespace)
    first = cache.rerank(qid, query, chosen, reranker)
    new_pairs = cache.last_new_pairs
    cache.close()
    cache = ScoreCache(cache_path, namespace)
    second = cache.rerank(qid, query, chosen, reranker)
    if cache.last_new_pairs != 0 or first != second:
        raise ValueError("CE cache reload changed scores/order")
    cache.close()
    result = {"status": "PASS", "query_origin": "Invented preparation query, not queries.jsonl",
              "corpus_subset_n": len(subset), "pool_n": len(pool), "candidate_feature_count": 8,
              "a1_feature_count": len(extracted), "a1_nonfinite_fields": [key for key, value in extracted.items() if not np.isfinite(value)],
              "missing_features": "Preserved as None/NaN; no learned imputation fitted",
              "idf_scope": "Smoke subset only; future full evaluation requires full-FiQA BM25 index",
              "dense_dimension": int(subset_embeddings.shape[1]), "ce_new_synthetic_pairs": new_pairs,
              "ce_cache_hits_on_reload": len(chosen), "ce_cache_path": str(cache_path.relative_to(ROOT)),
              "ce_cache_sha256": digest(cache_path), "ce_model": ce_info,
              "ce_device": str(ce_model.device), "ce_max_length": ce_model.max_length,
              "ce_scores": [row["reranker_score"] for row in first], "scorer": "MOCK_INTERFACE_ONLY_EQUAL_SCORES_NOT_TRAINED",
              "no_benchmark_quality": True}
    del ce_model, reranker, dense, bm25
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def git_state() -> dict[str, Any]:
    """Read current worktree only; do not inspect another team's worktree."""
    import subprocess
    def git(*args: str) -> list[str]:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, text=True, capture_output=True).stdout.splitlines()
    return {"branch": git("branch", "--show-current")[0], "head": git("rev-parse", "HEAD")[0],
            "status": git("status", "--short", "--untracked-files=all"), "tracked_changes": git("diff", "--name-only")}


def main() -> int:
    """Prepare once or resume compatible caches into a new report destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bm25-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true", help="Never generate full-corpus embeddings or build full BM25")
    parser.add_argument("--checkpoint-cache", type=Path, help="Read-only validated partial/complete cache for --smoke-only")
    args = parser.parse_args()
    config = read_config(args.config)
    report_dir = (args.report_dir or ROOT / config["report_directory"]).resolve()
    report_dir.relative_to(ROOT)
    if report_dir.exists():
        raise FileExistsError("Report directory exists; use a new --report-dir, never overwrite a valid preparation report")
    before = git_state()
    if before["branch"] != "mth/cross_domain_preparation":
        raise ValueError("Wrong preparation branch")
    sources = [args.config, Path(__file__), Path(__file__).with_name("run_cross_domain.py"),
        *[ROOT / relative for relative in ("src/data/loader.py", "src/retrieval/bm25.py", "src/retrieval/dense.py", "src/retrieval/rrf.py",
        "src/reranking/cross_encoder.py", "src/evaluation/phase2_inputs.py", "src/evaluation/retrieval_metrics.py", "src/pooladapt/features.py",
        "improvement/improvement_2/configs/query_level_schema.yaml", "improvement/improvement_2/scripts/shared_helpers.py")]]
    input_hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    print("Loading only FiQA corpus.jsonl", flush=True)
    corpus, corpus_info = load_corpus_only(config)
    input_hashes[config["corpus"]] = corpus_info["sha256"]
    if len(corpus) < 128:
        raise ValueError("Corpus too small for fixed N=100 smoke pool")
    print(f"Corpus validated: {len(corpus)} documents; SHA-256={corpus_info['sha256']}", flush=True)
    resource_before = resources()
    if args.smoke_only:
        bm25, sparse_info = None, {"status": "DEFERRED_LOCAL_RAM", "estimated_index_bytes": 0,
            "available_ram_bytes": resources()["available_ram_bytes"], "reason": "User requested lightweight local smoke only"}
    else:
        bm25, sparse_info = guarded_bm25(corpus, config)
    print(f"Full BM25: {sparse_info['status']}", flush=True)
    del bm25
    gc.collect()
    dense_info: dict[str, Any] = {"status": "NOT_REQUESTED"}
    smoke_info: dict[str, Any] = {"status": "NOT_RUN"}
    model_info: dict[str, Any] = {}
    environment: dict[str, Any] = {"python": sys.version}
    errors = []
    tests = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(InterfaceTests))
    if not tests.wasSuccessful():
        raise RuntimeError("Synthetic correctness validation failed")
    if not args.bm25_only:
        try:
            offline_models()
            import torch
            import sentence_transformers
            torch.set_num_threads(config["resources"]["torch_threads"])
            device = "cuda" if torch.cuda.is_available() else "cpu"
            environment.update({"torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__,
                "numpy": np.__version__, "device": device, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
            model_info = local_model_identity(config["dense"])
            print(f"Loading existing local dense model on {device}; resources={resources()}", flush=True)
            model = dense_model(config, device)
            print(f"Dense model loaded; max_seq_length={model.max_seq_length}; resources={resources()}", flush=True)
            if model.max_seq_length != 256 or model.get_sentence_embedding_dimension() != 384:
                raise ValueError("Persisted encoder token limit/dimension differs from 256/384")
            if args.smoke_only:
                if args.checkpoint_cache is None:
                    raise ValueError("--smoke-only requires --checkpoint-cache to avoid regenerating corpus rows")
                embeddings, dense_info = inspect_checkpoint(args.checkpoint_cache, corpus_info, model_info, list(corpus))
                dense_info = {**dense_info, "cache_path": str(args.checkpoint_cache.resolve().relative_to(ROOT)),
                              "reuse": "READ_ONLY_COMMITTED_CHECKPOINT", "stop_reason": "CPU generation stopped by user at valid checkpoint"}
            else:
                embeddings, dense_info = prepare_embeddings(corpus, corpus_info, model, model_info, config, device, args.resume)
            print(f"Embedding status: {dense_info['status']}; rows={dense_info.get('completed_rows', 0)}", flush=True)
            smoke_info = smoke(corpus, corpus_info, config, model, embeddings, dense_info.get("completed_rows", 0), device)
            del model, embeddings
            gc.collect()
        except Exception as error:
            import traceback
            errors.append({"stage": "local_model_embedding_or_inference", "error": str(error), "traceback": traceback.format_exc()})
            if dense_info["status"] == "NOT_REQUESTED":
                dense_info = {"status": "UNAVAILABLE", "reason": str(error)}
    for relative, expected in input_hashes.items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Input changed during preparation: {relative}")
    complete = (sparse_info["status"] == "BUILT_VALIDATED_IN_MEMORY" and dense_info["status"] == "COMPLETE"
                and smoke_info["status"] == "PASS" and not errors)
    status = "COMPLETE" if complete else "PARTIAL"
    resume_command = ".task-report-env/Scripts/python.exe -B improvement/improvement_2/cross_domain/scripts/prepare_fiqa.py --resume --report-dir results/cross_domain/fiqa_preparation_resume"
    bm25_command = ".task-report-env/Scripts/python.exe -B improvement/improvement_2/cross_domain/scripts/prepare_fiqa.py --bm25-only --report-dir results/cross_domain/fiqa_bm25_preparation"
    report = ["# FiQA cross-domain preparation", "", f"**Task A status: {status}. CS5 benchmark evaluation was not executed.**", "",
        f"Corpus-only validation: {corpus_info['validation']}; {len(corpus):,} documents; SHA-256 `{corpus_info['sha256']}`. "
        f"Empty text: {corpus_info['empty_text_count']}; blank lines: {corpus_info['blank_lines']}. IDs, text and metadata preserved. "
        "Original source revision/download history is unavailable; existing local provenance only.", "",
        f"BM25: **{sparse_info['status']}**. Existing BM25Okapi defaults/tokenizer, no new normalization or cleaning. "
        f"Estimated index bytes {sparse_info['estimated_index_bytes']:,}; available RAM {sparse_info['available_ram_bytes']:,}. "
        "The implementation has no persistence API; no unsafe pickle index was introduced. A full index must be initialized at runtime, "
        "with FiQA-only corpus IDF. Smoke subset indexing is separate and is not a full-corpus index.", "",
        f"Dense embeddings: **{dense_info['status']}**; shape={dense_info.get('shape')}; committed rows={dense_info.get('completed_rows')}; "
        f"file bytes={dense_info.get('file_size_bytes')}; cache path=`{dense_info.get('cache_path')}`. "
        "Existing all-MiniLM-L6-v2 local weights, original title-space-text encoding, float32 and original L2 normalization. "
        "Metadata binds corpus/model/config/order, dimensions, dtype, device and batch size. Committed chunks flush before checkpoint updates. "
        "Complete caches are fully verified and reused; partial caches require --resume. No valid cache is overwritten.", "",
        "Feature compatibility: existing eight candidate feature definitions and approved A1 12-feature projection are implemented. "
        "Undefined ranks/scores/margins remain None and undefined pool/query values remain NaN. No FiQA learned preprocessing was fitted. "
        "The candidate feature adapter is necessary because the logging producer has no corpus-only callable; rank gaps reuse characterize_candidates. "
        "A1 projection reuses frozen_features (historical extractor also emits the excluded agreement column).", "",
        f"Smoke: **{smoke_info['status']}**; {tests.testsRun} synthetic unit tests passed. "
        "Actual local dense/CE inference status and measurements are recorded below; mock scorer scores are interface tests only. "
        "No FiQA benchmark query or relevance judgment was used.", "", "```json", json.dumps(smoke_info, indent=2), "```", "",
        "Runner: C0 fixed prefix, C1 experimental adaptive prefix, C2 fixed learned selection, C3 experimental adaptive learned selection, "
        "and K=100 Reference paths are prepared. C1/C2/C3 remain PENDING_INTEGRATION until genuine frozen SciFact artifacts and sidecar "
        "training provenance satisfy the contract. Existing exploratory OOF tables and historical 13-feature checkpoints are not silently "
        "accepted as deployable A1 models. Mock scores cannot substitute for trained selection. No Improvement 2B scorer was implemented.", "",
        "Future authorized runner supports original quality metrics, Mean K/pairs, selector overhead, P50/P95 measured retrieval/reranking "
        "latency, strict quality-cost Pareto and shared-helper 10,000 paired query bootstraps. CE cache keys include dataset, corpus version, "
        "query/document IDs and content, exact local model identity, and preprocessing. Cache-aware latency and logical reranked pairs are "
        "reported separately from new CE inference pairs. Mean K is not measured latency.", "",
        "Benchmark execution is disabled without an explicit authorization file matching the configuration/corpus and zero-shot scope. "
        "This file must freeze configuration names, fixed K, model artifacts and trusted-loading consent. All learned preprocessing, "
        "lambda and thresholds must be frozen on SciFact; no FiQA recalibration is provided. Full evaluation and pending frozen models "
        "remain separate requirements for CS5.", "", "Resume after resolving the recorded resource/runtime limitation (same corpus/model cache):", "",
        "```powershell", "$env:PYTHONDONTWRITEBYTECODE='1'", "$env:PYTHONPATH=(Resolve-Path '.venv/Lib/site-packages').Path",
        "$env:HF_HUB_OFFLINE='1'", "$env:TRANSFORMERS_OFFLINE='1'", resume_command, "```", "",
        "Full BM25 initialization check on a machine with sufficient RAM:", "", "```powershell", bm25_command, "```", "",
        "Use a new report directory if either example destination already exists. These preparation commands do not authorize CS5. "
        "No data download, held-out queries/qrels access, model training/tuning, real benchmark evaluation, historical modification, "
        "Improvement 2B worktree access, installation, commit, merge or push occurred.", ""]
    if errors:
        report += ["Recorded limitations:", "", *[f"- {entry['error']}" for entry in errors], ""]
    report_dir.mkdir(parents=True, exist_ok=False)
    report_path = report_dir / "preparation_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8", newline="\n")
    manifest = {"status": status, "dataset": corpus_info, "bm25": sparse_info, "dense": dense_info,
        "dense_model": model_info, "smoke": smoke_info, "synthetic_tests": {"run": tests.testsRun, "failures": 0, "errors": 0},
        "environment": environment, "resources_before_model_inference": resource_before, "resources_after": resources(),
        "git_before": before, "input_sha256": input_hashes, "inputs_unchanged": True,
        "command": [sys.executable, "-B", str(Path(__file__).relative_to(ROOT)), *sys.argv[1:]],
        "resume_command": resume_command, "bm25_initialization_command": bm25_command,
        "limitations": errors + [{"reason": "Frozen SciFact 12-feature deployment controller and trained Improvement 2B scorer remain pending integration"},
                                 {"reason": "Historical exact model revision linkage is not established by current local snapshot identity"}],
        "restrictions": {"fiqa_queries_or_qrels_accessed": False, "scifact_test_accessed": False, "models_trained_or_tuned": False,
            "benchmark_evaluation": False, "dataset_modified": False, "historical_artifacts_modified": False,
            "improvement_2b_modified": False, "dependencies_installed": False, "commit_merge_push": False},
        "output_sha256": {str(report_path.relative_to(ROOT)): digest(report_path)}, "manifest_self_hashed": False}
    with (report_dir / "manifest.json").open("x", encoding="utf-8") as handle:
        manifest["git_after"] = git_state()
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"status": status, "report": str(report_path.relative_to(ROOT)), "dense_status": dense_info["status"], "smoke": smoke_info["status"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
