"""Exploratory development-only selection-recall audit for candidate subsets.

This is not an nDCG@10 evaluation.  It does not run retrieval, a cross-encoder,
or training, and it deliberately reads only the locked SciFact development splits.
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


KS = (10, 20, 30)
RANDOM_REPETITIONS = 100
RANDOM_SEED = 42
ANALYSIS_LABEL = "exploratory, Development-only, selection recall, KHÔNG phải nDCG@10"


@dataclass(frozen=True)
class Candidate:
    """A candidate-pool row with the fields needed for selection."""

    query_id: str
    doc_id: str
    bm25_rank: int | None
    dense_rank: int | None
    rrf_rank: int


def optional_rank(value: str) -> int | None:
    """Return an integer rank, retaining absent retriever ranks as ``None``."""
    return int(value) if value.strip() else None


def read_candidates(path: Path) -> dict[str, list[Candidate]]:
    """Load and validate the fixed N=100 candidate pools."""
    pools: dict[str, list[Candidate]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            pools[row["query_id"]].append(
                Candidate(
                    query_id=row["query_id"],
                    doc_id=row["doc_id"],
                    bm25_rank=optional_rank(row["bm25_rank"]),
                    dense_rank=optional_rank(row["dense_rank"]),
                    rrf_rank=int(row["rrf_rank"]),
                )
            )
    if len(pools) != 809 or any(len(pool) != 100 for pool in pools.values()):
        raise ValueError("expected exactly 809 independent candidate pools of N=100")
    if any(len({candidate.doc_id for candidate in pool}) != 100 for pool in pools.values()):
        raise ValueError("candidate pools must not contain duplicate document IDs")
    return dict(pools)


def read_positive_qrels(paths: Iterable[Path]) -> dict[str, set[str]]:
    """Read positive qrels from the development TRAIN and VALIDATION files only."""
    positives: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if int(row["score"]) > 0:
                    positives[row["query-id"]].add(row["corpus-id"])
    if sum(map(len, positives.values())) != 919:
        raise ValueError("expected 919 positive qrels across the locked development splits")
    return dict(positives)


def retriever_prefix(pool: list[Candidate], rank_name: str, k: int) -> list[Candidate]:
    """Select by one retriever rank with the specified missing-rank tie-break rule."""
    def key(candidate: Candidate) -> tuple[int, int, int, str]:
        rank = getattr(candidate, rank_name)
        return (rank is None, rank if rank is not None else 10**9, candidate.rrf_rank, candidate.doc_id)

    return sorted(pool, key=key)[:k]


def rrf_prefix(pool: list[Candidate], k: int) -> list[Candidate]:
    """Select the RRF prefix with a stable document-ID tie-break."""
    return sorted(pool, key=lambda candidate: (candidate.rrf_rank, candidate.doc_id))[:k]


def oracle(pool: list[Candidate], positive_docs: set[str], k: int) -> list[Candidate]:
    """Select positives first, filling unused capacity by RRF rank."""
    ordered = sorted(pool, key=lambda candidate: (candidate.rrf_rank, candidate.doc_id))
    positives = [candidate for candidate in ordered if candidate.doc_id in positive_docs]
    remainder = [candidate for candidate in ordered if candidate.doc_id not in positive_docs]
    return (positives + remainder)[:k]


def metric_values(selected: dict[str, list[Candidate]], positives: dict[str, set[str]], pools: dict[str, list[Candidate]]) -> dict[str, float]:
    """Compute selection recall and hit rate for one independent selection per query."""
    selected_positive = 0
    pooled_positive = 0
    query_recalls: list[float] = []
    hits = 0
    for query_id, pool in pools.items():
        pool_positive = positives.get(query_id, set()) & {candidate.doc_id for candidate in pool}
        chosen = {candidate.doc_id for candidate in selected[query_id]}
        found = len(chosen & pool_positive)
        selected_positive += found
        pooled_positive += len(pool_positive)
        if pool_positive:
            query_recalls.append(found / len(pool_positive))
        if found:
            hits += 1
    return {
        "micro919": selected_positive / 919,
        "micro875": selected_positive / pooled_positive,
        "recall_per_query": statistics.mean(query_recalls),
        "recall_per_query_std": statistics.pstdev(query_recalls),
        "hit_rate": hits / len(pools),
    }


def summarize(repetitions: list[dict[str, float]]) -> dict[str, float]:
    """Return repetition means and population standard deviations for every metric."""
    return {
        f"{name}_{suffix}": value
        for name in repetitions[0]
        for suffix, value in (
            ("mean", statistics.mean(item[name] for item in repetitions)),
            ("repetition_std", statistics.pstdev(item[name] for item in repetitions)),
        )
    }


def format_value(mean: float, deviation: float, random_method: bool) -> str:
    """Format deterministic values plainly and random values with repetition spread."""
    return f"{mean:.4f} ± {deviation:.4f}" if random_method else f"{mean:.4f}"


def format_mean_std(mean: float, deviation: float) -> str:
    """Format the required across-positive-query recall mean and standard deviation."""
    return f"{mean:.4f} ± {deviation:.4f}"


def main() -> None:
    """Run the fixed-K development selection-recall audit and write a summary CSV."""
    # The required Vietnamese output label must be printable in Windows consoles.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=Path("results/phase2/01_candidate_logging/candidate_features.csv"))
    parser.add_argument("--train-qrels", type=Path, default=Path("data/scifact/qrels/train_split.tsv"))
    parser.add_argument("--validation-qrels", type=Path, default=Path("data/scifact/qrels/validation.tsv"))
    parser.add_argument("--output", type=Path, default=Path("improvement/improvement_2b/cs1_initial_selection_recall.csv"))
    args = parser.parse_args()

    pools = read_candidates(args.candidates)
    positives = read_positive_qrels((args.train_qrels, args.validation_qrels))
    if set(pools) != set(positives):
        raise ValueError("candidate and development-qrels query IDs must match exactly")
    pooled_positive_count = sum(
        len(positive_docs & {candidate.doc_id for candidate in pools[query_id]})
        for query_id, positive_docs in positives.items()
    )
    if pooled_positive_count != 875:
        raise ValueError(f"expected 875 positive qrels in the candidate pools, got {pooled_positive_count}")

    rows: list[dict[str, object]] = []
    print(ANALYSIS_LABEL)
    print("Conventions: independent per-query selection; positive denominators: 919 all qrels / 875 in pool; hit-rate denominator: 809 queries.")
    print("K | method | micro919 | micro875 | recall/query ± std | hit rate | #query bỏ sót (outside RRF-K)")
    for k in KS:
        rrf_missed = sum(
            bool((positive_docs & {candidate.doc_id for candidate in pools[query_id]}) - {candidate.doc_id for candidate in rrf_prefix(pools[query_id], k)})
            for query_id, positive_docs in positives.items()
        )
        deterministic = {
            "RRF prefix": lambda pool, docs: rrf_prefix(pool, k),
            "BM25 prefix": lambda pool, docs: retriever_prefix(pool, "bm25_rank", k),
            "Dense prefix": lambda pool, docs: retriever_prefix(pool, "dense_rank", k),
            "Oracle": lambda pool, docs: oracle(pool, docs, k),
        }
        method_summaries: dict[str, tuple[dict[str, float], bool]] = {}
        for method, selector in deterministic.items():
            chosen = {query_id: selector(pool, positives[query_id]) for query_id, pool in pools.items()}
            method_summaries[method] = (summarize([metric_values(chosen, positives, pools)]), False)

        random_repetitions: list[dict[str, float]] = []
        for repetition in range(RANDOM_REPETITIONS):
            rng = random.Random(RANDOM_SEED + repetition)
            chosen = {query_id: rng.sample(pool, k) for query_id, pool in pools.items()}
            random_repetitions.append(metric_values(chosen, positives, pools))
        method_summaries["Random"] = (summarize(random_repetitions), True)

        for method in ("RRF prefix", "BM25 prefix", "Dense prefix", "Random", "Oracle"):
            summary, random_method = method_summaries[method]
            row = {
                "analysis_label": ANALYSIS_LABEL,
                "k": k,
                "method": method,
                "random_seed": RANDOM_SEED if random_method else "",
                "random_repetitions": RANDOM_REPETITIONS if random_method else 1,
                "positive_qrels_all": 919,
                "positive_qrels_in_pool": 875,
                "positive_query_count_in_pool": 774,
                "hit_rate_query_denominator": 809,
                "rrf_prefix_missed_positive_queries": rrf_missed,
                **summary,
            }
            rows.append(row)
            print(
                f"{k} | {method} | "
                f"{format_value(summary['micro919_mean'], summary['micro919_repetition_std'], random_method)} | "
                f"{format_value(summary['micro875_mean'], summary['micro875_repetition_std'], random_method)} | "
                f"{format_mean_std(summary['recall_per_query_mean'], summary['recall_per_query_std_mean'])} | "
                f"{format_value(summary['hit_rate_mean'], summary['hit_rate_repetition_std'], random_method)} | {rrf_missed}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
