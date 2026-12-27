"""Optional real local-weight smoke on 100 handcrafted documents, not a benchmark.

No dataset files are loaded. Only in-RAM synthetic corpus vectors are created;
existing FiQA/SciFact caches are never opened or regenerated. No model download.
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main() -> None:
    """Write actual readiness/inference status, including resource-limited skips."""
    import psutil
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/improvement_3/ag2/model_smoke.json'))
    args = parser.parse_args()
    output = (ROOT/args.output).resolve()
    output.relative_to(ROOT/'results/improvement_3/ag2')
    if output.exists():
        raise FileExistsError('Preserve previous smoke output')
    result = {'status': 'NOT_RUN', 'origin': '100 handcrafted synthetic documents; invented query',
              'benchmark_quality_evaluated': False, 'external_llm_called': False,
              'existing_caches_opened_or_modified': False, 'available_ram_before': psutil.virtual_memory().available}
    try:
        if result['available_ram_before'] < 400 * 1024**2:
            result['status'] = 'SKIPPED_INSUFFICIENT_RAM'
            return
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1')
        import torch
        torch.set_num_threads(2)
        from sentence_transformers import SentenceTransformer, CrossEncoder
        from src.retrieval.bm25 import BM25Retriever
        from src.retrieval.dense import DenseRetriever
        from src.reranking.cross_encoder import CrossEncoderReranker
        from improvement.improvement_2.cross_domain.scripts.run_cross_domain import local_model_identity
        from improvement.improvement_3.adapters.retrieval import HybridRetriever
        from improvement.improvement_3.adapters.reranker import CrossEncoderAdapter
        from improvement.improvement_3.agent.evidence import ObservableEvidenceEvaluator
        from improvement.improvement_3.agent.orchestrator import AgentEngine
        from improvement.improvement_3.agent.state import EngineConfig, digest
        from improvement.improvement_3.monitoring.trace import validate_trace
        cfg = json.loads((ROOT/'improvement/improvement_2/cross_domain/configs/fiqa_preparation.yaml').read_text())
        dense_id = local_model_identity(cfg['dense'])
        ce_id = local_model_identity(cfg['cross_encoder'])
        dense_model = SentenceTransformer(cfg['dense']['local_snapshot'], device='cpu', local_files_only=True).float()
        if dense_model.max_seq_length != 256 or dense_model.get_sentence_embedding_dimension() != 384:
            raise ValueError('Pinned dense model contract mismatch')
        corpus = {f'HANDCRAFT-{i:03}': {'title': 'Invented garden notes',
                  'text': f'Garden note {i}: amber flowers need water and sunlight. This is a handcrafted fictional fixture.'}
                  for i in range(100)}
        bm25 = BM25Retriever(corpus)
        dense = DenseRetriever(corpus, model_name=cfg['dense']['model_id'], model=dense_model, batch_size=8)
        if psutil.virtual_memory().available < 128 * 1024**2:
            result.update(status='SKIPPED_CE_RAM_AFTER_SYNTHETIC_DENSE', synthetic_document_embeddings=100)
            return
        ce_model = CrossEncoder(cfg['cross_encoder']['local_snapshot'], device='cpu', local_files_only=True)
        namespace = {'corpus_sha256': digest(corpus), 'model_id': ce_id['model_id'],
                     'model_revision': ce_id['local_snapshot_directory_revision'],
                     'weights_sha256': ce_id['files'][next(x for x in ce_id['files'] if x in ('model.safetensors', 'pytorch_model.bin'))],
                     'preprocessing': {'text': 'original corpus text', 'files': ce_id['files'], 'max_length': ce_model.max_length}}
        adapter = CrossEncoderAdapter(CrossEncoderReranker(model=ce_model, device='cpu'), namespace)
        model_ref = lambda info: {'model_id': info['model_id'], 'revision': info['local_snapshot_directory_revision'],
                                  'weights_sha256': info['files'][next(x for x in info['files'] if x in ('model.safetensors', 'pytorch_model.bin'))],
                                  'identity_status': 'verified_loaded', 'feature_schema_id': None}
        engine = AgentEngine(HybridRetriever(corpus, bm25, dense), adapter,
                             config=EngineConfig(fixed_k=10, duration_ms=120000),
                             evaluator=ObservableEvidenceEvaluator(minimum_coverage=1.0),
                             models={'dense': model_ref(dense_id), 'cross_encoder': model_ref(ce_id),
                                     'budget_controller': None, 'candidate_selector': None, 'generator': None},
                             corpus_sha256=digest(corpus))
        request = engine.run('amber flowers water sunlight', 'S0')
        assert request.status == 'evidence_only' and request.usage['ce_attempts_dispatched'] == 10
        method = validate_trace(request.trace)
        trace_path = output.with_name('real_model_synthetic_trace.json' if output.stem == 'model_smoke' else output.stem+'_trace.json')
        with trace_path.open('x', encoding='utf-8') as handle:
            json.dump(request.trace, handle, indent=2, allow_nan=False)
        result.update(status='PASS', actual_dense_document_vectors=100, actual_dense_query_encodings=1,
                      actual_ce_inference_pairs=10, response_status=request.status, answer=request.answer,
                      feature_schemas={'query_pool': 'ct2.4-p2-a1-v1', 'candidate': 'candidate-eight-v1'},
                      dense_model=dense_id, ce_model=ce_id, trace_validation=method,
                      trace_path=str(trace_path.relative_to(ROOT)), torch=torch.__version__)
        del engine, adapter, ce_model, dense, dense_model, bm25
        gc.collect()
    except Exception as error:
        result.update(status='FAILED', error_type=type(error).__name__)
    finally:
        with output.open('x', encoding='utf-8') as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
        print(json.dumps(result))


if __name__ == '__main__':
    main()
