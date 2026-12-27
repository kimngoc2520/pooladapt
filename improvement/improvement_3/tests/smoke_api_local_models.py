"""Real offline model / in-process ASGI smoke on 100 handcrafted documents only.

No datasets, benchmark queries/qrels or existing embedding caches are opened.
No external provider is configured. Vectors exist only in RAM for this fixture.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    """Write exclusive AG3 evidence; never overwrite AG1/AG2 results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-config', type=Path, default=Path('improvement/improvement_2/cross_domain/configs/fiqa_preparation.yaml'))
    parser.add_argument('--output', type=Path, default=Path('results/improvement_3/ag3/model_api_smoke.json'))
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(Path('results/improvement_3/ag3').resolve())
    if output.exists():
        raise FileExistsError('Preserve prior evidence')
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {'status': 'NOT_RUN', 'scope': 'real offline weights; 100 fictional documents; in-process FastAPI TestClient',
              'external_llm_called': False, 'benchmark_evaluation': False, 'existing_embedding_caches_accessed': False}
    try:
        import psutil
        report['available_ram_before'] = psutil.virtual_memory().available
        if report['available_ram_before'] < 400*1024**2:
            report['status'] = 'SKIPPED_INSUFFICIENT_RAM'
            return
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1')
        import torch
        torch.set_num_threads(2)
        from sentence_transformers import CrossEncoder
        from fastapi.testclient import TestClient
        from improvement.improvement_2.cross_domain.scripts.run_cross_domain import local_model_identity, dense_model
        from src.retrieval.bm25 import BM25Retriever
        from src.retrieval.dense import DenseRetriever
        from src.reranking.cross_encoder import CrossEncoderReranker
        from ..adapters.retrieval import HybridRetriever
        from ..adapters.reranker import CrossEncoderAdapter
        from ..agent.evidence import ObservableEvidenceEvaluator
        from ..agent.state import digest
        from ..api.app import create_app
        from ..api.dependencies import CorpusResources, ResourceRegistry, ServiceLimits
        from ..monitoring.trace import validate_trace
        cfg = json.loads(args.model_config.read_text(encoding='utf-8'))
        dense_id, ce_id = local_model_identity(cfg['dense']), local_model_identity(cfg['cross_encoder'])
        encoder = dense_model(cfg, 'cpu')
        corpus = {f'AG3-HANDCRAFT-{i:03}': {'title': 'Invented garden notes',
                  'text': f'Garden note {i}: amber flowers need water and sunlight. Handcrafted fictional fixture.'}
                  for i in range(100)}
        bm25 = BM25Retriever(corpus)
        dense = DenseRetriever(corpus, model_name=cfg['dense']['model_id'], model=encoder, batch_size=8)
        ce = CrossEncoder(cfg['cross_encoder']['local_snapshot'], device='cpu', local_files_only=True)
        def model_ref(info):
            name = next(key for key in ('model.safetensors', 'pytorch_model.bin') if key in info['files'])
            return {'model_id': info['model_id'], 'revision': info['local_snapshot_directory_revision'],
                    'weights_sha256': info['files'][name], 'identity_status': 'verified_loaded', 'feature_schema_id': None}
        namespace = {'corpus_sha256': digest(corpus), 'model_id': ce_id['model_id'],
                     'model_revision': ce_id['local_snapshot_directory_revision'], 'weights_sha256': model_ref(ce_id)['weights_sha256'],
                     'preprocessing': {'text': 'original corpus text', 'files': ce_id['files'], 'max_length': ce.max_length}}
        class ScoredCoverage:
            """Smoke-only explicit observable gate: >=20 CE-scored rows and lexical coverage.

            This is a provisional engineering example, not a tuned evidence rule,
            semantic answer verification, calibrated confidence or mock CE score.
            """
            def assess(self, context, ranking, features):
                return ObservableEvidenceEvaluator(minimum_coverage=1.0, minimum_documents=20, top_k=20).assess(
                    context, [row for row in ranking if 'reranker_score' in row], features)
        resource = CorpusResources(HybridRetriever(corpus, bm25, dense),
                    CrossEncoderAdapter(CrossEncoderReranker(model=ce, device='cpu'), namespace), evaluator=ScoredCoverage(),
                    models={'dense': model_ref(dense_id), 'cross_encoder': model_ref(ce_id),
                            'budget_controller': None, 'candidate_selector': None, 'generator': None})
        db = output.with_suffix('.sqlite3')
        if db.exists():
            raise FileExistsError('Preserve previous smoke DB')
        app = create_app(lambda: ResourceRegistry({'local': resource}), storage_path=db,
                         limits=ServiceLimits(duration_ms=120000))
        with TestClient(app) as client:
            body = {'query': 'amber flowers water sunlight', 'strategy_id': 'S3', 'limits': {'duration_ms': 120000}}
            first = client.post('/query', json=body)
            assert first.status_code == 200, first.status_code
            data = first.json()
            assert data['status'] == 'evidence_only' and data['usage']['selection_rounds'] == 2
            assert data['usage']['ce_attempts_dispatched'] == data['usage']['logical_spent'] == 20
            trace = client.get('/trace/'+data['request_id']).json()
            validation = validate_trace(trace['engine_trace'])
            warm = client.post('/query', json=body).json()
            assert warm['usage']['ce_attempts_dispatched'] == 0 and warm['usage']['cache_hits'] == 20
            assert client.get('/health').json()['readiness']
            for suffix, value in (('_response.json', data), ('_trace.json', trace),
                                  ('_warm_response.json', warm), ('_metrics.json', client.get('/metrics').json())):
                with output.with_name(output.stem+suffix).open('x', encoding='utf-8') as handle:
                    json.dump(value, handle, indent=2, allow_nan=False)
        report.update(status='PASS', synthetic_dense_document_vectors=100, real_dense_query_encodings=2,
                      real_ce_pairs=20, selection_rounds_per_request=2, warm_cache_hits=20, warm_new_ce_attempts=0,
                      response_status=data['status'], trace_validation=validation,
                      dense_model=model_ref(dense_id), cross_encoder=model_ref(ce_id),
                      evidence_gate='smoke-only >=20 compatible CE-scored rows with provisional lexical coverage=1.0; not a tuned research threshold',
                      model_files_after_verified=(local_model_identity(cfg['dense']) == dense_id and local_model_identity(cfg['cross_encoder']) == ce_id))
    except Exception as error:
        report.update(status='FAILED', error_type=type(error).__name__)
    finally:
        with output.open('x', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
        print(json.dumps(report))


if __name__ == '__main__':
    main()
