"""Reusable CS5 interfaces; benchmark loading requires explicit authorization.

Task A imports these helpers only for corpus preparation and synthetic smoke
tests. Frozen artifact contracts intentionally reject exploratory OOF tables.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.data.loader import load_jsonl
from src.evaluation.phase2_inputs import frozen_features
from src.evaluation.retrieval_metrics import ndcg_at_k, recall_at_k, mrr_at_k
from src.pooladapt.features import characterize_candidates
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.rrf import fuse_ranked_lists
from src.reranking.cross_encoder import CrossEncoderReranker
from improvement.improvement_2.scripts.protocol import align_probabilities, shifted_budget
from improvement.improvement_2.scripts.shared_helpers import paired_bootstrap

DEFAULT_CONFIG = ROOT / "improvement/improvement_2/cross_domain/configs/fiqa_preparation.yaml"
K_GRID = (10, 20, 30, 50, 100)


def digest(path: Path) -> str:
    """Hash a file in bounded memory."""
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def identity(value: Any) -> str:
    """Hash deterministic JSON metadata, including ordering when meaningful."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_config(config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load the repository's JSON-compatible YAML configuration."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (config["dataset"] != "fiqa" or config["corpus"] != "data/fiqa/corpus.jsonl"
            or config["candidate_pool_size"] != 100 or config["rrf_k"] != 60
            or config["budget_grid"] != list(K_GRID)):
        raise ValueError("Frozen retrieval/task contract differs")
    return config


def load_corpus_only(config: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Reuse load_jsonl without calling the query-loading BEIR wrapper."""
    source = ROOT / config["corpus"]
    rows = load_jsonl(source)
    corpus: dict[str, dict[str, Any]] = {}
    empty = []
    optional_fields: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or "_id" not in row or "text" not in row:
            raise ValueError(f"Malformed corpus object at document {index}")
        if not isinstance(row["_id"], str) or not isinstance(row["text"], str):
            raise ValueError(f"Document ID/text must be strings at document {index}")
        if not row["_id"] or row["_id"] in corpus:
            raise ValueError(f"Missing/duplicate document ID at document {index}")
        if "title" in row and not isinstance(row["title"], str):
            raise ValueError(f"Incompatible title type for {row['_id']}")
        if not row["text"].strip():
            empty.append(row["_id"])
        optional_fields.update(set(row) - {"_id", "text"})
        corpus[row["_id"]] = row  # Original text/metadata unchanged; no filtering.
    with source.open("rb") as handle:
        blank_lines = sum(not line.strip() for line in handle)
    return corpus, {"path": config["corpus"], "sha256": digest(source), "documents": len(corpus),
                    "document_order_sha256": identity(list(corpus)), "blank_lines": blank_lines,
                    "empty_text_count": len(empty), "empty_text_id_examples": empty[:10],
                    "optional_fields": sorted(optional_fields), "standard_count_matches": len(corpus) == config["expected_standard_count"],
                    "validation": "VALID" if not empty and not blank_lines else "VALID_WITH_WARNINGS",
                    "provenance": "Existing local BEIR-format corpus; original source revision/download history not established"}


def local_model_identity(spec: dict[str, Any]) -> dict[str, Any]:
    """Bind local weights/tokenizer/config without downloads or invented revisions."""
    snapshot = Path(spec["local_snapshot"])
    if not snapshot.is_dir():
        raise FileNotFoundError(f"Local model snapshot unavailable: {snapshot}")
    weight = snapshot / "model.safetensors"
    if not weight.is_file():
        weight = snapshot / "pytorch_model.bin"
    if not weight.is_file():
        raise FileNotFoundError("Expected local model weights unavailable")
    files = [weight, *[snapshot / name for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
             "vocab.txt", "modules.json", "sentence_bert_config.json", "1_Pooling/config.json") if (snapshot / name).is_file()]]
    return {"model_id": spec["model_id"], "local_snapshot": str(snapshot),
            "local_snapshot_directory_revision": snapshot.name,
            "files": {p.relative_to(snapshot).as_posix(): digest(p) for p in files},
            "revision_limit": "Local snapshot identity; historical SciFact exact weight-revision linkage is not independently established here"}


def offline_models() -> None:
    """Prevent library fallback to downloading a model or tokenizer."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"


def dense_model(config: dict[str, Any], device: str) -> Any:
    """Load one existing local encoder, preserving its persisted text limits."""
    offline_models()
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config["dense"]["local_snapshot"], device=device, local_files_only=True)
    if model.max_seq_length != 256 or model.get_sentence_embedding_dimension() != 384:
        raise ValueError("Persisted dense model must retain max_seq_length=256 and dimension=384")
    return model.float()


def hydrate_dense(corpus: dict[str, dict[str, Any]], model: Any, embeddings: np.ndarray,
                  model_id: str) -> DenseRetriever:
    """Reuse DenseRetriever's query encoding/ranking without re-encoding corpus."""
    if embeddings.shape[0] != len(corpus):
        raise ValueError("Document/embedding alignment mismatch")
    retriever = object.__new__(DenseRetriever)
    retriever.document_ids = list(corpus)
    retriever.model_name = model_id
    retriever._model = model
    retriever._document_embeddings = embeddings
    return retriever


def build_pool(query: str, corpus: dict[str, dict[str, Any]], bm25: BM25Retriever,
               dense: DenseRetriever) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Reuse the original Top-100 sparse/dense and RRF k=60 pipeline."""
    sparse, neural = bm25.retrieve(query, 100), dense.retrieve(query, 100)
    fused = fuse_ranked_lists({"bm25": sparse, "dense": neural}, top_n=100, k=60)
    bm, de = {row["id"]: row for row in sparse}, {row["id"]: row for row in neural}
    pool = []
    for candidate in fused:
        doc = dict(corpus[candidate["id"]], **candidate)
        for source, mapping in (("bm25", bm), ("dense", de)):
            doc[f"{source}_rank"] = mapping.get(doc["id"], {}).get("rank")
            doc[f"{source}_score"] = mapping.get(doc["id"], {}).get("score")
        pool.append(doc)
    if len(pool) != 100 or len({row["id"] for row in pool}) != 100:
        raise ValueError("Expected 100 unique original-pool documents")
    return pool, sparse, neural


def candidate_features(query_id: str, pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adapt the existing logging-only eight-feature schema, without a new definition.

    The original producer is embedded in run_candidate_logging.main, which also
    reads queries. Reuse characterize_candidates' missing-source rank gap here.
    """
    result = []
    for i, row in enumerate(characterize_candidates(pool)):
        result.append({"query_id": query_id, "doc_id": str(row["id"]),
            "bm25_rank": row.get("bm25_rank"), "bm25_score": row.get("bm25_score"),
            "dense_rank": row.get("dense_rank"), "dense_score": row.get("dense_score"),
            "rrf_rank": row["rank"], "rrf_score": row["rrf_score"],
            "local_rrf_margin": row["rrf_score"] - pool[i + 1]["rrf_score"] if i + 1 < len(pool) else None,
            "rank_displacement": row["rank_gap"]})
    return result


def a1_features(query: str, pool: list[dict[str, Any]], sparse: list[dict[str, Any]],
                neural: list[dict[str, Any]], corpus: dict[str, dict[str, Any]],
                bm25: BM25Retriever, feature_order: list[str]) -> dict[str, float]:
    """Project the original frozen extractor to the approved 12-feature order."""
    values = frozen_features(query, pool, sparse, neural, corpus, bm25)
    return {key: values[key] for key in feature_order}


@dataclass
class CandidateScores:
    """Explicit ID alignment contract for a future frozen candidate scorer."""
    query_id: str
    document_ids: list[str]
    scores: list[float]


class CandidateScorer(Protocol):
    """Improvement 2B integration seam; no scorer is trained or supplied here."""
    def score(self, query_id: str, features: list[dict[str, Any]]) -> CandidateScores:
        """Return one aligned finite score for each original candidate."""


def select_exact(query_id: str, pool: list[dict[str, Any]], k: int, scorer: CandidateScorer | None,
                 learned: bool) -> list[dict[str, Any]]:
    """Select exactly K original candidates with deterministic ranking/ties."""
    if k not in K_GRID or len(pool) != 100 or len({row["id"] for row in pool}) != 100:
        raise ValueError("Invalid pool or budget")
    if not learned:
        return list(pool[:k])
    if scorer is None:
        raise RuntimeError("PENDING_INTEGRATION: frozen learned candidate scorer unavailable")
    response = scorer.score(query_id, candidate_features(query_id, pool))
    if response.query_id != query_id or response.document_ids != [str(row["id"]) for row in pool]:
        raise ValueError("Candidate scorer query/document alignment mismatch")
    scores = np.asarray(response.scores, dtype=float)
    if scores.shape != (len(pool),) or not np.isfinite(scores).all():
        raise ValueError("Candidate scorer must return one finite score per candidate")
    indices = sorted(range(len(pool)), key=lambda i: (-scores[i], pool[i]["rank"], str(pool[i]["id"])))
    return [pool[i] for i in indices[:k]]


class FrozenArtifact:
    """Load a trusted, hashed SciFact pipeline under an explicit future contract."""
    def __init__(self, bundle: Path, kind: str, feature_names: list[str], trusted: bool = False) -> None:
        if not trusted or not bundle.is_file():
            raise RuntimeError("PENDING_INTEGRATION: trusted frozen artifact required")
        metadata = json.loads(bundle.with_suffix(".json").read_text(encoding="utf-8"))
        if (metadata.get("kind") != kind or metadata.get("source_dataset") != "scifact"
                or metadata.get("feature_names") != feature_names or metadata.get("frozen") is not True
                or metadata.get("deployment_artifact") is not True
                or metadata.get("preprocessing_frozen") is not True or metadata.get("weights_sha256") != digest(bundle)):
            raise ValueError("Frozen SciFact artifact contract mismatch; OOF tables/legacy schemas are not accepted")
        training_manifest = bundle.parent / metadata["training_manifest"]
        if digest(training_manifest) != metadata["training_manifest_sha256"]:
            raise ValueError("Training provenance reference hash mismatch")
        training = json.loads(training_manifest.read_text(encoding="utf-8"))
        if training.get("source_dataset") != "scifact" or training.get("fiqa_used") is not False:
            raise ValueError("SciFact-only training provenance required")
        with bundle.open("rb") as handle:
            self.pipeline = pickle.load(handle)  # Only explicitly trusted local artifacts.
        self.metadata, self.feature_names = metadata, feature_names

    def budget(self, features: dict[str, float]) -> int:
        """Apply frozen A1 probability-to-K policy; never recalibrate on FiQA."""
        if self.metadata["kind"] != "adaptive_controller" or self.metadata.get("policy_method") != "a1_log_probability_shift":
            raise ValueError("Unsupported frozen controller policy")
        probability = self.pipeline.predict_proba([[features[name] for name in self.feature_names]])
        aligned, available = align_probabilities(self.pipeline.classes_, probability)
        lam = float(self.metadata["scifact_frozen_lambda"])
        if not math.isfinite(lam):
            raise ValueError("Finite frozen SciFact lambda required")
        return int(shifted_budget(aligned, available, lam)[0])

    def score(self, query_id: str, features: list[dict[str, Any]]) -> CandidateScores:
        """Apply frozen candidate pipeline, preserving undefined features as NaN."""
        if self.metadata["kind"] != "candidate_scorer":
            raise ValueError("Wrong artifact kind")
        x = [[np.nan if row[name] is None else float(row[name]) for name in self.feature_names] for row in features]
        return CandidateScores(query_id, [row["doc_id"] for row in features], self.pipeline.predict(x).tolist())


class ScoreCache:
    """Dataset/corpus/model/preprocessing/content-aware CE cache, never scores eagerly."""
    def __init__(self, cache_path: Path, namespace: dict[str, Any]) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.namespace = namespace
        self.connection = sqlite3.connect(cache_path)
        self.connection.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, value TEXT)")
        encoded = json.dumps(namespace, sort_keys=True)
        saved = self.connection.execute("SELECT value FROM metadata WHERE id=1").fetchone()
        if saved is not None and saved[0] != encoded:
            self.connection.close()
            raise ValueError("Foreign CE cache namespace")
        self.connection.execute("INSERT OR IGNORE INTO metadata VALUES (1,?)", (encoded,))
        self.connection.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, query_id TEXT, document_id TEXT, score REAL)")
        self.connection.commit()
        self.last_new_pairs = 0

    def rerank(self, query_id: str, query: str, selected: list[dict[str, Any]],
               reranker: CrossEncoderReranker) -> list[dict[str, Any]]:
        """Reuse source CE inference on misses and stable original-rank ties."""
        keys = [identity({"namespace": self.namespace, "query_id": query_id, "document_id": str(row["id"]),
                          "query_sha256": identity(query), "document_sha256": identity(reranker._document_text(row))}) for row in selected]
        found = [self.connection.execute("SELECT score FROM scores WHERE key=?", (key,)).fetchone() for key in keys]
        missing = [row for row, value in zip(selected, found) if value is None]
        self.last_new_pairs = len(missing)
        if missing:
            ranked = reranker.rerank(query, missing, top_k=len(missing))
            scored = {str(row["id"]): float(row["reranker_score"]) for row in ranked}
            if len(scored) != len(missing) or not all(math.isfinite(value) for value in scored.values()):
                raise ValueError("Invalid CE score vector")
            for key, row, value in zip(keys, selected, found):
                if value is None:
                    self.connection.execute("INSERT INTO scores VALUES (?,?,?,?)", (key, query_id, str(row["id"]), scored[str(row["id"])]))
            self.connection.commit()
        result = [dict(row, reranker_score=float(self.connection.execute("SELECT score FROM scores WHERE key=?", (key,)).fetchone()[0]))
                  for key, row in zip(keys, selected)]
        return sorted(result, key=lambda row: (-row["reranker_score"], row["rank"], str(row["id"])))

    def close(self) -> None:
        """Flush and release the SQLite cache."""
        self.connection.close()


def authorize(authorization_path: Path | None, config_path: Path, corpus_sha: str | None = None) -> dict[str, Any]:
    """Fail before any benchmark query/qrels read unless scope and hashes match."""
    if authorization_path is None:
        raise PermissionError("Real benchmark evaluation disabled: explicit CS5 authorization/configuration required")
    auth = json.loads(authorization_path.read_text(encoding="utf-8"))
    if (auth.get("authorized") is not True or auth.get("scope") != "cs5_zero_shot_evaluation"
            or auth.get("dataset") != "fiqa" or auth.get("config_sha256") != digest(config_path)
            or auth.get("scifact_only_frozen_models") is not True or auth.get("target_domain_calibration") is not False):
        raise PermissionError("Authorization does not match frozen zero-shot evaluation contract")
    if corpus_sha is not None and auth.get("corpus_sha256") != corpus_sha:
        raise PermissionError("Authorized corpus hash mismatch")
    return auth


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Reuse metrics upstream, and summarize measured workload/latency and Pareto."""
    names = list(dict.fromkeys(row["configuration"] for row in records))
    points = []
    for name in names:
        subset = [row for row in records if row["configuration"] == name]
        points.append({"configuration": name, "n": len(subset),
            **{metric: float(np.mean([row[metric] for row in subset])) for metric in ("ndcg10", "recall10", "mrr10", "K", "selector_seconds")},
            "reranked_pairs": sum(row["K"] for row in subset), "actual_uncached_ce_pairs": sum(row["uncached_ce_pairs"] for row in subset),
            "p50_retrieval_reranking_seconds": float(np.quantile([row["end_to_end_seconds"] for row in subset], .5)),
            "p95_retrieval_reranking_seconds": float(np.quantile([row["end_to_end_seconds"] for row in subset], .95)),
            "latency_scope": "Measured retrieval + selection/features + cache-aware reranking; excludes model/index initialization"})
    for point in points:
        point["pareto_frontier"] = not any(other["K"] <= point["K"] and other["ndcg10"] >= point["ndcg10"]
            and (other["K"] < point["K"] or other["ndcg10"] > point["ndcg10"]) for other in points)
    comparisons = []
    baseline = {row["query_id"]: row for row in records if row["configuration"] == "Reference"}
    for name in names:
        if name == "Reference":
            continue
        subset = [row for row in records if row["configuration"] == name]
        ids = [row["query_id"] for row in subset]
        if set(ids) != set(baseline):
            raise ValueError("Paired evaluation populations differ")
        result = paired_bootstrap(ids, [row["ndcg10"] for row in subset], ids,
            [baseline[qid]["ndcg10"] for qid in ids], lambda a, b: float(np.mean(a - b)),
            n_resamples=10000, seed=3203859712, ci_method="percentile", confidence_level=.95)
        comparisons.append({"configuration": name, "reference": "Reference", "estimate": result.point_estimate,
                            "ci95": result.confidence_interval, "cost_matched_claim": False})
    return {"points": points, "paired_quality_comparisons_vs_full": comparisons}


def main() -> int:
    """Future real evaluation entry point; Task A never supplies authorization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    auth = authorize(args.authorization, args.config)  # First gate: no corpus/query/qrels opened yet.
    config = read_config(args.config)
    corpus, corpus_info = load_corpus_only(config)
    authorize(args.authorization, args.config, corpus_info["sha256"])
    feature_order = json.loads((ROOT / config["a1_schema"]).read_text())["feature_columns"]
    controller = scorer = None
    configurations = auth["configurations"]
    names = [item["name"] for item in configurations]
    if len(set(names)) != len(names) or any(name not in ("C0", "C1", "C2", "C3", "Reference") for name in names):
        raise ValueError("Unique supported configuration names required")
    if "Reference" not in names:
        raise ValueError("Full-reranking Reference required for paired summaries")
    if any(name in names for name in ("C1", "C3")):
        controller = FrozenArtifact(Path(auth["controller_artifact"]), "adaptive_controller", feature_order, auth.get("trusted_local_artifacts", False))
    if any(name in names for name in ("C2", "C3")):
        scorer = FrozenArtifact(Path(auth["scorer_artifact"]), "candidate_scorer", config["candidate_feature_order"], auth.get("trusted_local_artifacts", False))
    for item in configurations:
        if item["name"] in ("C0", "C2") and item.get("fixed_k") not in K_GRID:
            raise ValueError("SciFact-frozen fixed K required")
    if args.output is None or args.output.exists():
        raise ValueError("A new explicit output directory is required")
    query_path = (ROOT / auth["queries_path"]).resolve()
    qrels_path = (ROOT / auth["qrels_path"]).resolve()
    if query_path != (ROOT / "data/fiqa/queries.jsonl").resolve() or qrels_path.parent != (ROOT / "data/fiqa/qrels").resolve() or qrels_path.suffix != ".tsv":
        raise PermissionError("Benchmark paths outside authorized FiQA scope")
    # Only after authorization, frozen artifact validation, and all guard checks:
    queries = {str(row["_id"]): row["text"] for row in load_jsonl(query_path)}
    with qrels_path.open(encoding="utf-8", newline="") as handle:
        relevance: dict[str, dict[str, int]] = {}
        for row in csv.DictReader(handle, delimiter="\t"):
            relevance.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    from prepare_fiqa import cache_location, verify_dense_cache, guarded_bm25
    bm25, status = guarded_bm25(corpus, config)
    if bm25 is None:
        raise MemoryError(f"BM25 initialization unavailable: {status}")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = dense_model(config, device)
    dense_info = local_model_identity(config["dense"])
    cache = cache_location(config, corpus_info, dense_info)
    embeddings, _ = verify_dense_cache(cache, corpus_info, dense_info, list(corpus), model.max_seq_length)
    dense = hydrate_dense(corpus, model, embeddings, config["dense"]["model_id"])
    from sentence_transformers import CrossEncoder
    ce_model = CrossEncoder(config["cross_encoder"]["local_snapshot"], device=device, local_files_only=True)
    reranker = CrossEncoderReranker(model=ce_model, device=device)
    namespace = {"dataset": "fiqa", "corpus_sha256": corpus_info["sha256"], "model": local_model_identity(config["cross_encoder"]),
                 "preprocessing": {"document_text": config["cross_encoder"]["document_text"], "max_length": ce_model.max_length}, "scope": "cs5_evaluation"}
    score_cache = ScoreCache(ROOT / config["cache_root"] / "cross_encoder" / (identity(namespace) + ".sqlite3"), namespace)
    records = []
    for qid, judged in relevance.items():
        if qid not in queries:
            raise ValueError("Judged query missing from authorized query source")
        for item in configurations:
            name, query = item["name"], queries[qid]
            started = time.perf_counter()
            pool, sparse, neural = build_pool(query, corpus, bm25, dense)
            selector_started = time.perf_counter()
            k = 100 if name == "Reference" else item.get("fixed_k")
            if name in ("C1", "C3"):
                k = controller.budget(a1_features(query, pool, sparse, neural, corpus, bm25, feature_order))
            selected = select_exact(qid, pool, int(k), scorer, name in ("C2", "C3"))
            selector_seconds = time.perf_counter() - selector_started
            ranked = score_cache.rerank(qid, query, selected, reranker)
            elapsed = time.perf_counter() - started
            document_ids = [row["id"] for row in ranked]
            records.append({"query_id": qid, "configuration": name, "K": int(k), "selector_seconds": selector_seconds,
                "end_to_end_seconds": elapsed, "uncached_ce_pairs": score_cache.last_new_pairs,
                "ndcg10": ndcg_at_k(document_ids, judged), "recall10": recall_at_k(document_ids, [d for d, value in judged.items() if value > 0]),
                "mrr10": mrr_at_k(document_ids, [d for d, value in judged.items() if value > 0]), "selected_ids": [row["id"] for row in selected]})
    score_cache.close()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "query_results.json").write_text(json.dumps(records, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps({**summarize(records), "authorization_sha256": digest(args.authorization),
        "config_sha256": digest(args.config), "corpus": corpus_info, "query_sha256": digest(query_path), "qrels_sha256": digest(qrels_path),
        "configuration_status": "C1/C3 experimental; no FiQA model fitting or recalibration", "latency_cache_context": namespace}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
