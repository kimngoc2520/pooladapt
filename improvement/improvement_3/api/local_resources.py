"""Optional read-only cache hydration for an OWNER-SUPPLIED, already indexed corpus.

Nothing runs on import. This module never reads datasets/queries/qrels, constructs
BM25, calls document encoding, or writes a shared model/embedding cache.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .dependencies import CorpusResources


def loaded_model_reference(model: dict[str, Any]) -> dict[str, Any]:
    """Describe an already loaded pinned model; never load or verify it here.

    Accept both ResearchSpec declarations and the legacy Task A identity shape.
    Callers remain responsible for verification and successful model loading.
    """
    weight = next(name for name in ('model.safetensors', 'pytorch_model.bin') if name in model['files'])
    revision = model['revision'] if 'revision' in model else model['local_snapshot_directory_revision']
    return {'model_id': model['model_id'], 'revision': revision,
            'weights_sha256': model['files'][weight], 'identity_status': 'verified_loaded',
            'feature_schema_id': None}


def from_verified_cache(corpus: dict[str, dict[str, Any]], bm25: Any, *, cache: Path,
                        corpus_info: dict[str, Any], dense_spec: dict[str, Any],
                        ce_spec: dict[str, Any], device: str = 'cpu', evaluator: Any = None) -> CorpusResources:
    """Reuse Task A's exact verification/hydration and existing pinned local models.

    BM25 MUST already be initialized by the owner in an appropriate environment.
    Missing/incompatible embeddings raise; there is no preparation fallback.
    Dense model revision, persisted 256-token limit, row order, float32 normalized
    vectors and query-ranking semantics come from the existing Task A contract.
    Call once in a controlled resource factory, never in an endpoint.
    """
    if bm25.document_ids != list(corpus):
        raise ValueError('BM25/corpus order mismatch')
    from improvement.improvement_2.cross_domain.scripts.prepare_fiqa import verify_dense_cache
    from improvement.improvement_2.cross_domain.scripts.run_cross_domain import local_model_identity, dense_model, hydrate_dense, offline_models
    from sentence_transformers import CrossEncoder
    from src.reranking.cross_encoder import CrossEncoderReranker
    from ..adapters.retrieval import HybridRetriever
    from ..adapters.reranker import CrossEncoderAdapter
    offline_models()
    dense_info, ce_info = local_model_identity(dense_spec), local_model_identity(ce_spec)
    vectors, _ = verify_dense_cache(cache, corpus_info, dense_info, list(corpus), 256)
    encoder = dense_model({'dense': dense_spec}, device)
    dense = hydrate_dense(corpus, encoder, vectors, dense_spec['model_id'])
    ce = CrossEncoder(ce_spec['local_snapshot'], device=device, local_files_only=True)
    namespace = {'corpus_sha256': corpus_info['sha256'], 'model_id': ce_spec['model_id'],
                 'model_revision': ce_info['local_snapshot_directory_revision'],
                 'weights_sha256': loaded_model_reference(ce_info)['weights_sha256'],
                 'preprocessing': {'text': 'original corpus text', 'files': ce_info['files'], 'max_length': ce.max_length}}
    resource = CorpusResources(HybridRetriever(corpus, bm25, dense),
                               CrossEncoderAdapter(CrossEncoderReranker(model=ce, device=device), namespace),
                               models={'dense': loaded_model_reference(dense_info), 'cross_encoder': loaded_model_reference(ce_info),
                                       'budget_controller': None, 'candidate_selector': None, 'generator': None})
    if evaluator is not None:
        resource.evaluator = evaluator
    return resource
