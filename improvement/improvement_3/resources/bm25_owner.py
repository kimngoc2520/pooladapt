"""Explicit CPU-only BM25 owner preparation; never invoked by packaging/import."""
from __future__ import annotations

import argparse
import code
from typing import Any, Callable

from ..api.dependencies import ResourceRegistry
from ..api.research_resources import (ResearchSpec, TEXT_CONSTRUCTION, corpus_only,
    scifact_factory, fiqa_factory)
from .scifact_transfer import local_spec


def prepare_owner(spec: ResearchSpec, *, approved: bool = False,
                  minimum_free_bytes: int = 3 * 1024**3,
                  memory_reader: Callable[[], int] | None = None,
                  builder: Callable[..., Any] | None = None) -> ResourceRegistry:
    """Retain one original BM25 in its owner, under single-flight and a RAM gate.

    No dense/CE/model initialization, inference, query, activation or persistence.
    A caller must retain this process/object to avoid reconstructing it twice.
    """
    if not approved or minimum_free_bytes < 3 * 1024**3:
        raise ValueError('EXPLICIT_APPROVAL_AND_MEMORY_GATE_REQUIRED')
    if memory_reader is None:
        import psutil
        memory_reader = lambda: int(psutil.virtual_memory().available)
    if memory_reader() < minimum_free_bytes:
        raise ValueError('BM25_DEFERRED_AVAILABLE_RAM')
    registry = ResourceRegistry()
    factory = (scifact_factory if spec.dataset == 'scifact' else fiqa_factory)(spec)
    registry.register(spec.dataset, factory)
    with registry.admission:
        info, ids, corpus = corpus_only(spec.corpus_path, retain=True)
        if (info['sha256'] != spec.corpus_sha256 or info['document_order_sha256'] != spec.document_order_sha256
                or len(ids) != spec.documents):
            raise ValueError('BM25_CORPUS_IDENTITY')
        if memory_reader() < minimum_free_bytes:
            raise ValueError('BM25_DEFERRED_AVAILABLE_RAM')
        if builder is None:
            from src.retrieval.bm25 import BM25Retriever
            builder = BM25Retriever
        index = builder(corpus)
        if index.document_ids != ids:
            raise ValueError('BM25_DOCUMENT_ORDER')
        factory.bm25 = index
        factory.bm25_contract = {'corpus_sha256': spec.corpus_sha256,
            'document_order_sha256': spec.document_order_sha256,
            'engine': 'rank_bm25.BM25Okapi', 'tokenizer': 'lowercase \\w+',
            'text_construction': TEXT_CONSTRUCTION, 'k1': 1.5, 'b': 0.75, 'epsilon': 0.25}
    return registry


def main() -> None:
    """Interactive owner only, requiring an explicit future construction approval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('scifact', 'fiqa'), required=True)
    parser.add_argument('--approve-bm25-initialization', action='store_true')
    args = parser.parse_args()
    registry = prepare_owner(local_spec(dataset=args.dataset), approved=args.approve_bm25_initialization)
    print(registry.resource_readiness())
    code.interact(banner='BM25 retained in this owner. Models not loaded; no operational activation.',
                  local={'registry': registry})


if __name__ == '__main__':
    main()
