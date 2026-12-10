"""Read-only, development-only CE promotion audit from saved top-10 rankings.

The script neither loads nor runs a cross-encoder, retriever, or training process.
It stops with a ValueError if the cached reranking schema or its pool membership is
not the expected Phase-2 development artifact.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


ANALYSIS_LABEL = "exploratory, Development-only"
METHODS = {
    "prefix-20": ("fixed_prefix_20", 20),
    "prefix-30": ("fixed_prefix_30", 30),
    "prefix-50": ("fixed_prefix_50", 50),
    "full": ("full_rerank", 100),
}
BASELINE_METHOD = "fixed_prefix_10"
EXPECTED_METHODS = {BASELINE_METHOD, "fixed_prefix_20", "fixed_prefix_30", "fixed_prefix_50", "fixed_prefix_100", "full_rerank"}


def read_pools(path: Path) -> dict[str, list[tuple[int, str]]]:
    """Load and validate the saved, independent N=100 RRF candidate pools."""
    pools: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            pools[row["query_id"]].append((int(row["rrf_rank"]), row["doc_id"]))
    if len(pools) != 809 or any(len(pool) != 100 for pool in pools.values()):
        raise ValueError("unexpected candidate_features.csv: expected 809 pools of exactly 100")
    normalized = {query_id: sorted(pool) for query_id, pool in pools.items()}
    if any([rank for rank, _ in pool] != list(range(1, 101)) for pool in normalized.values()):
        raise ValueError("unexpected candidate pool: RRF ranks must be exactly 1..100")
    if any(len({doc_id for _, doc_id in pool}) != 100 for pool in normalized.values()):
        raise ValueError("unexpected candidate pool: duplicate document IDs")
    return normalized


def read_positive_qrels(paths: Iterable[Path]) -> dict[str, set[str]]:
    """Read only positive TRAIN-split and VALIDATION qrels."""
    positives: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if int(row["score"]) > 0:
                    positives[row["query-id"]].add(row["corpus-id"])
    if sum(map(len, positives.values())) != 919:
        raise ValueError("unexpected qrels: expected 919 development positive pairs")
    return dict(positives)


def load_rankings(results_dir: Path, expected_ids: set[str], pools: dict[str, list[tuple[int, str]]]) -> dict[str, dict[str, list[str]]]:
    """Load cache files and reject artifacts that cannot support this audit."""
    rankings: dict[str, dict[str, list[str]]] = {method: {} for method in EXPECTED_METHODS}
    observed_ids: set[str] = set()
    for split, expected_count in (("train", 647), ("validation", 162)):
        path = results_dir / split / "reranking_results.json"
        artifact: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if artifact.get("dataset") != "scifact" or artifact.get("split") != split:
            raise ValueError(f"unexpected cache metadata in {path}")
        if artifact.get("num_queries") != expected_count or artifact.get("candidate_pool_size") != 100 or artifact.get("top_k") != 10:
            raise ValueError(f"unexpected cache dimensions in {path}")
        methods = artifact.get("methods")
        if not isinstance(methods, dict) or set(methods) != EXPECTED_METHODS:
            raise ValueError(f"unexpected cache methods in {path}")
        for method in EXPECTED_METHODS:
            predictions = methods[method].get("predictions")
            if not isinstance(predictions, list) or len(predictions) != expected_count:
                raise ValueError(f"unexpected {method} prediction records in {path}")
            for record in predictions:
                query_id, docs = record.get("query_id"), record.get("document_ids")
                if not isinstance(query_id, str) or not isinstance(docs, list) or len(docs) != 10:
                    raise ValueError(f"unexpected top-10 record in {path}")
                if query_id in rankings[method]:
                    raise ValueError(f"duplicate query {query_id!r} for {method}")
                if len(set(docs)) != 10 or not all(isinstance(doc_id, str) for doc_id in docs):
                    raise ValueError(f"invalid document IDs for {method}, query {query_id!r}")
                rankings[method][query_id] = docs
                observed_ids.add(query_id)
    if observed_ids != expected_ids or any(set(records) != expected_ids for records in rankings.values()):
        raise ValueError("cache query IDs do not exactly match development candidate pools")

    for query_id, pool in pools.items():
        prefix10 = {doc_id for _, doc_id in pool[:10]}
        if set(rankings[BASELINE_METHOD][query_id]) != prefix10:
            raise ValueError(f"fixed_prefix_10 is not exactly the RRF prefix for query {query_id!r}")
        for method, (_, budget) in METHODS.items():
            allowed = {doc_id for _, doc_id in pool[:budget]}
            if not set(rankings[METHODS[method][0]][query_id]) <= allowed:
                raise ValueError(f"cached {method} result contains a document outside its RRF prefix for {query_id!r}")
    return rankings


def main() -> None:
    """Produce query-level and aggregate promotion/loss results from saved cache files."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=Path("results/phase2/01_candidate_logging/candidate_features.csv"))
    parser.add_argument("--train-qrels", type=Path, default=Path("data/scifact/qrels/train_split.tsv"))
    parser.add_argument("--validation-qrels", type=Path, default=Path("data/scifact/qrels/validation.tsv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/phase2/development_reranking"))
    parser.add_argument("--query-output", type=Path, default=Path("improvement/improvement_2b/cs1_intermediate_promotion_by_query.csv"))
    parser.add_argument("--summary-output", type=Path, default=Path("improvement/improvement_2b/cs1_intermediate_promotion_summary.csv"))
    args = parser.parse_args()

    pools = read_pools(args.candidates)
    positives = read_positive_qrels((args.train_qrels, args.validation_qrels))
    if set(pools) != set(positives):
        raise ValueError("candidate-pool and development-qrels query IDs do not match")
    rankings = load_rankings(args.results_dir, set(pools), pools)

    query_rows: list[dict[str, object]] = []
    summary: dict[str, dict[str, int]] = {
        label: {"outside": 0, "promoted": 0, "retained": 0, "lost": 0, "net": 0, "net_positive": 0, "net_zero": 0, "net_negative": 0, "baseline_top10_positive": 0}
        for label in METHODS
    }
    for query_id, pool in sorted(pools.items()):
        rrf10 = {doc_id for _, doc_id in pool[:10]}
        qrel_positive = positives[query_id]
        baseline_positive = qrel_positive & set(rankings[BASELINE_METHOD][query_id])
        for label, (cache_method, budget) in METHODS.items():
            allowed = {doc_id for _, doc_id in pool[:budget]}
            top10 = set(rankings[cache_method][query_id])
            outside = (qrel_positive - rrf10) & allowed
            promoted = outside & top10
            initial = qrel_positive & rrf10
            retained = initial & top10
            lost = initial - top10
            net = len(promoted) - len(lost)
            query_rows.append({
                "analysis_label": ANALYSIS_LABEL,
                "query_id": query_id,
                "method": label,
                "method_pool_k": budget,
                "outside": len(outside),
                "promoted": len(promoted),
                "retained": len(retained),
                "lost": len(lost),
                "net": net,
                "baseline_prefix10_top10_positive": len(baseline_positive),
            })
            totals = summary[label]
            totals["outside"] += len(outside)
            totals["promoted"] += len(promoted)
            totals["retained"] += len(retained)
            totals["lost"] += len(lost)
            totals["net"] += net
            totals["baseline_top10_positive"] += len(baseline_positive)
            totals["net_positive" if net > 0 else "net_negative" if net < 0 else "net_zero"] += 1

    summary_rows = [{"analysis_label": ANALYSIS_LABEL, "method": label, **totals, "promotion_rate": totals["promoted"] / totals["outside"] if totals["outside"] else 0.0} for label, totals in summary.items()]
    for output, rows in ((args.query_output, query_rows), (args.summary_output, summary_rows)):
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    print(ANALYSIS_LABEL)
    print("M | outside | promoted | tỷ lệ | lost | net | #query net>0/=0/<0")
    for row in summary_rows:
        print(f"{row['method']} | {row['outside']} | {row['promoted']} | {row['promotion_rate']:.4f} | {row['lost']} | {row['net']} | {row['net_positive']}/{row['net_zero']}/{row['net_negative']}")
    print(f"Baseline fixed_prefix_10 positive-in-top10: {summary_rows[0]['baseline_top10_positive']}")
    print(f"Saved: {args.query_output}; {args.summary_output}")


if __name__ == "__main__":
    main()
