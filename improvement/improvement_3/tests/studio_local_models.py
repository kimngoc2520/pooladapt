"""Explicit owner-only local demonstration with the existing fictional fixture.

Never used by default startup. Uses pinned offline weights and 100 in-RAM
handcrafted fixture vectors only; no scientific corpus/index/cache preparation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ..api.dependencies import ResourceRegistry
    from ..agent.state import QueryContext, FeatureBundle, EvidenceAssessment


def create_registry() -> ResourceRegistry:
    """Initialize the approved synthetic smoke resources once per local process."""
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    import torch
    torch.set_num_threads(2)
    from sentence_transformers import CrossEncoder
    from improvement.improvement_2.cross_domain.scripts.run_cross_domain import local_model_identity, dense_model
    from src.retrieval.bm25 import BM25Retriever
    from src.retrieval.dense import DenseRetriever
    from src.reranking.cross_encoder import CrossEncoderReranker
    from ..adapters.retrieval import HybridRetriever
    from ..adapters.reranker import CrossEncoderAdapter
    from ..agent.evidence import ObservableEvidenceEvaluator
    from ..agent.state import digest
    from ..api.dependencies import CorpusResources, ResourceRegistry

    cfg = json.loads(Path('improvement/improvement_2/cross_domain/configs/fiqa_preparation.yaml').read_text(encoding='utf-8'))
    dense_id, ce_id = local_model_identity(cfg['dense']), local_model_identity(cfg['cross_encoder'])
    encoder = dense_model(cfg, 'cpu')
    corpus = {f'AG3-HANDCRAFT-{i:03}': {'title': 'Invented garden notes',
              'text': f'Garden note {i}: amber flowers need water and sunlight. Handcrafted fictional fixture.'}
              for i in range(100)}
    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus, model_name=cfg['dense']['model_id'], model=encoder, batch_size=8)
    ce = CrossEncoder(cfg['cross_encoder']['local_snapshot'], device='cpu', local_files_only=True)

    def model_ref(info: dict[str, Any]) -> dict[str, Any]:
        name = next(key for key in ('model.safetensors', 'pytorch_model.bin') if key in info['files'])
        return {'model_id': info['model_id'], 'revision': info['local_snapshot_directory_revision'],
                'weights_sha256': info['files'][name], 'identity_status': 'verified_loaded', 'feature_schema_id': None}

    namespace = {'corpus_sha256': digest(corpus), 'model_id': ce_id['model_id'],
                 'model_revision': ce_id['local_snapshot_directory_revision'], 'weights_sha256': model_ref(ce_id)['weights_sha256'],
                 'preprocessing': {'text': 'original corpus text', 'files': ce_id['files'], 'max_length': ce.max_length}}

    class ScoredCoverage:
        """Existing smoke-only >=20 scored rows gate; never a tuned research rule."""
        def assess(self, context: QueryContext, ranking: list[dict[str, Any]], features: FeatureBundle) -> EvidenceAssessment:
            return ObservableEvidenceEvaluator(minimum_coverage=1.0, minimum_documents=20, top_k=20).assess(
                context, [row for row in ranking if 'reranker_score' in row], features)

    resource = CorpusResources(HybridRetriever(corpus, bm25, dense),
                CrossEncoderAdapter(CrossEncoderReranker(model=ce, device='cpu'), namespace), evaluator=ScoredCoverage(),
                models={'dense': model_ref(dense_id), 'cross_encoder': model_ref(ce_id),
                        'budget_controller': None, 'candidate_selector': None, 'generator': None})
    from ..adapters.provider_factory import create_selected_generator
    resource.generator = create_selected_generator()
    return ResourceRegistry({'local': resource})


def main() -> None:
    """Run localhost demo explicitly, with its own AG4-owned trace database."""
    import uvicorn
    from ..api.app import create_app
    from ..api.dependencies import ServiceLimits
    from ..adapters.provider_factory import generation_enabled
    storage = Path(os.environ.get('POOLADAPT_STUDIO_SMOKE_STORAGE', 'results/improvement_3/ag4/local_demo/traces.sqlite3'))
    uvicorn.run(create_app(create_registry, storage_path=storage,
                          limits=ServiceLimits(duration_ms=180000, full_fallback_enabled=True,
                              external_generation_authorized=generation_enabled())),
                host='127.0.0.1', port=8000, workers=1, access_log=False)


if __name__ == '__main__':
    main()
