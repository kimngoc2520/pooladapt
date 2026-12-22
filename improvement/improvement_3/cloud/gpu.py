"""CUDA-only, float32 inference with bounded batches and no inference retries."""
from __future__ import annotations

import time
from collections import deque
from typing import Any


class BoundedGPU:
    """Wrap loaded models; split before dispatch, never replay failed GPU work.

    OOM fails closed. Adaptive post-OOM retries are deliberately absent because
    replay would require an additional physical-pair budget reservation.
    """

    def __init__(self, model: Any, kind: str, torch_module: Any, batch_size: int = 8) -> None:
        if kind not in ('embedding', 'cross_encoder') or not 1 <= batch_size <= 16:
            raise ValueError('GPU_CONFIGURATION_INVALID')
        self.model, self.kind, self.torch, self.batch_size = model, kind, torch_module, batch_size
        self.events: deque[dict[str, Any]] = deque(maxlen=512)
        self.totals = {'attempted': 0, 'successful': 0, 'uncertain': 0, 'batches': 0, 'latency_ms': 0.0}
        self.device = str(model.device)
        if not self.torch.cuda.is_available() or not self.device.startswith('cuda'):
            raise ValueError('CUDA_REQUIRED')
        if any(str(p.device).split(':')[0] != 'cuda' or (p.is_floating_point() and str(p.dtype) != 'torch.float32')
               for p in model.parameters()):
            raise ValueError('CUDA_FLOAT32_PARAMETERS_REQUIRED')

    def _run(self, values: list[Any], **kwargs: Any) -> Any:
        import numpy as np
        output = []
        for start in range(0, len(values), self.batch_size):
            batch = values[start:start+self.batch_size]
            self.torch.cuda.synchronize()
            before = time.perf_counter()
            event = {'kind': self.kind, 'batch_size': len(batch), 'device': self.device,
                     'attempted': len(batch), 'successful': 0, 'uncertain': 0, 'retry': False}
            try:
                with self.torch.inference_mode():
                    if self.kind == 'embedding':
                        result = self.model.encode(batch, batch_size=self.batch_size, convert_to_numpy=True,
                                                  show_progress_bar=False, precision='float32')
                    else:
                        result = self.model.predict(batch, batch_size=self.batch_size, convert_to_numpy=True,
                                                    show_progress_bar=False)
                self.torch.cuda.synchronize()
                result = np.asarray(result, dtype=np.float32)
                if len(result) != len(batch) or not np.isfinite(result).all():
                    raise ValueError('GPU_OUTPUT_INVALID')
                event['successful'] = len(batch)
                output.append(result)
            except Exception:
                event['uncertain'] = len(batch)
                raise RuntimeError('GPU_INFERENCE_FAILED') from None
            finally:
                event['latency_ms'] = (time.perf_counter()-before)*1000
                self.events.append(event)
                for key in ('attempted', 'successful', 'uncertain', 'latency_ms'):
                    self.totals[key] += event[key]
                self.totals['batches'] += 1
        return np.concatenate(output, axis=0) if output else np.array([], dtype=np.float32)

    def encode(self, values: list[str], **kwargs: Any) -> Any:
        """Encode only bounded runtime queries; never a corpus."""
        if self.kind != 'embedding' or len(values) != 1:
            raise ValueError('QUERY_ONLY_EMBEDDING')
        return self._run(values)

    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> Any:
        """Preserve pair order across bounded batches."""
        if self.kind != 'cross_encoder' or len(pairs) > 100:
            raise ValueError('CE_BATCH_LIMIT')
        return self._run(pairs)


class SharedModels:
    """One verified local snapshot pair per container lifecycle, reused by corpora."""

    def __init__(self) -> None:
        self.models: tuple[BoundedGPU, BoundedGPU] | None = None
        self.identity: Any = None
        self.loading_seconds: float | None = None

    def load(self, spec: Any) -> tuple[BoundedGPU, BoundedGPU]:
        import torch
        from sentence_transformers import SentenceTransformer, CrossEncoder
        identity = (spec.dense_model, spec.ce_model)
        if self.models is not None:
            if self.identity != identity:
                raise ValueError('SHARED_MODEL_IDENTITY_MISMATCH')
            return self.models
        if not torch.cuda.is_available():
            raise ValueError('CUDA_REQUIRED')
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        before = time.perf_counter()
        encoder = SentenceTransformer(spec.dense_model['local_snapshot'], device='cuda',
                                      local_files_only=True, trust_remote_code=False).float()
        ce = CrossEncoder(spec.ce_model['local_snapshot'], device='cuda', local_files_only=True,
                          trust_remote_code=False)
        ce.model.float()
        if encoder.max_seq_length != 256 or encoder.get_sentence_embedding_dimension() != 384 or ce.max_length != spec.ce_max_length:
            raise ValueError('MODEL_PREPROCESSING_INCOMPATIBLE')
        self.models = BoundedGPU(encoder, 'embedding', torch), BoundedGPU(ce, 'cross_encoder', torch)
        self.identity = identity
        self.loading_seconds = time.perf_counter()-before
        return self.models

    def loader(self, spec: Any, corpus: Any, bm25: Any, vectors: Any) -> Any:
        """Hydrate verified cache and preserve existing retrieval/reranking adapters."""
        from improvement.improvement_2.cross_domain.scripts.run_cross_domain import hydrate_dense
        from src.reranking.cross_encoder import CrossEncoderReranker
        from ..api.dependencies import CorpusResources
        from ..adapters.retrieval import HybridRetriever
        from ..adapters.reranker import CrossEncoderAdapter
        encoder, ce = self.load(spec)
        def ref(model: Any) -> dict[str, Any]:
            weight = next(x for x in ('model.safetensors', 'pytorch_model.bin') if x in model['files'])
            return {'model_id': model['model_id'], 'revision': model['revision'],
                    'weights_sha256': model['files'][weight], 'identity_status': 'verified_loaded', 'feature_schema_id': None}
        namespace = {'corpus_sha256': spec.corpus_sha256, 'model_id': spec.ce_model['model_id'],
                     'model_revision': spec.ce_model['revision'], 'weights_sha256': ref(spec.ce_model)['weights_sha256'],
                     'preprocessing': {'text': 'original corpus text', 'files': spec.ce_model['files'], 'max_length': spec.ce_max_length},
                     'numerical_configuration': {'device': 'cuda', 'dtype': 'float32', 'tf32': False,
                                                 'batch_size': 8, 'cpu_parity': 'NOT_VERIFIED'}}
        return CorpusResources(HybridRetriever(corpus, bm25, hydrate_dense(corpus, encoder, vectors, spec.dense_model['model_id'])),
            CrossEncoderAdapter(CrossEncoderReranker(model=ce, device='cuda'), namespace),
            models={'dense': ref(spec.dense_model), 'cross_encoder': ref(spec.ce_model),
                    'budget_controller': None, 'candidate_selector': None, 'generator': None})
