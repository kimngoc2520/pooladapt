"""Owner-only research factories. Import/registration never loads models or data.

Corpus files and complete dense caches are read-only. BM25 is supplied already
initialized by an owner; there is no index builder, pickle loader or repair path.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .dependencies import CorpusResources, ResourceRegistry

TEXT_CONSTRUCTION = 'title + single space + text, without stripping'
NORMALIZATION = 'src.retrieval.dense.DenseRetriever._normalize, floor=1e-12'


class ResourceError(ValueError):
    """A fixed, privacy-safe admission failure; never carry corpus text."""


def file_hash(path: Path) -> str:
    """Hash a file with a fixed one-MiB buffer."""
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def identity(value: Any) -> str:
    """Use the existing Task A deterministic JSON identity, including row order."""
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def checked_path(path: Path, roots: tuple[Path, ...]) -> Path:
    """Reject traversal and symlink aliases outside owner-approved source roots."""
    resolved = path.resolve()
    if not any(resolved.is_relative_to(root.resolve()) for root in roots):
        raise ResourceError('RESOURCE_PATH_OUTSIDE_APPROVED_ROOT')
    return resolved


def read_json(path: Path) -> Any:
    """Bound metadata reads; never deserialize executable artifacts."""
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ResourceError('RESOURCE_METADATA_LIMIT')
    return json.loads(path.read_text(encoding='utf-8'))


def corpus_only(path: Path, *, retain: bool = False) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Stream only corpus.jsonl, preserving IDs, order, titles and empty text.

    Inventory retains IDs only. Full text is retained only during a separately
    requested initialization. Never call the BEIR query/qrel-loading wrapper.
    """
    if path.name != 'corpus.jsonl' or path.stat().st_size > 256 * 1024 * 1024:
        raise ResourceError('CORPUS_PATH_OR_SIZE_INVALID')
    digest = hashlib.sha256();ids: list[str] = [];seen: set[str] = set();rows = {};empty = 0
    with path.open('rb') as handle:
        while True:
            line = handle.readline(2 * 1024 * 1024 + 1)
            if not line:
                break
            if len(line) > 2 * 1024 * 1024:
                raise ResourceError('CORPUS_ROW_LIMIT')
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if (type(row) is not dict or type(row.get('_id')) is not str or not row['_id']
                    or row['_id'] in seen or type(row.get('text')) is not str
                    or type(row.get('title','')) is not str or len(ids) >= 1000000):
                raise ResourceError('CORPUS_SCHEMA_OR_IDS_INVALID')
            ids.append(row['_id']);seen.add(row['_id']);empty += int(not row['text'].strip())
            if retain:
                rows[row['_id']] = row
    if not ids:
        raise ResourceError('CORPUS_EMPTY')
    return {'sha256':digest.hexdigest(),'document_order_sha256':identity(ids),
            'documents':len(ids),'empty_text_count':empty},ids,rows


@dataclass(frozen=True)
class ResearchSpec:
    """Explicit local owner declaration, never accepted from a query request."""
    dataset: str
    workspace: Path
    corpus_path: Path
    corpus_sha256: str
    document_order_sha256: str
    documents: int
    dense_cache: Path | None
    dense_model: dict[str, Any]
    ce_model: dict[str, Any]
    model_roots: tuple[Path, ...]
    dimension: int = 384
    bm25_required_ram_bytes: int | None = None
    ce_max_length: int = 512
    minimum_runtime_free_bytes: int = 512 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.dataset not in ('scifact','fiqa'):
            raise ResourceError('UNKNOWN_RESEARCH_CORPUS')
        if (type(self.documents) is not int or self.documents < 1 or type(self.dimension) is not int
                or not 1 <= self.dimension <= 4096 or type(self.minimum_runtime_free_bytes) is not int
                or self.minimum_runtime_free_bytes < 0):
            raise ResourceError('RESOURCE_SPEC_INVALID')
        path = checked_path(self.corpus_path,(self.workspace,))
        if path != (self.workspace/'data'/self.dataset/'corpus.jsonl').resolve():
            raise ResourceError('CORPUS_PATH_NOT_APPROVED')
        if self.dense_cache is not None:
            checked_path(self.dense_cache,(self.workspace,))

    @property
    def shared_roots(self) -> tuple[Path, ...]:
        """Protect corpus/cache/model directories from owned SQLite writes."""
        return (self.corpus_path.parent,*(() if self.dense_cache is None else (self.dense_cache,)),*self.model_roots)


def verify_model(model: dict[str, Any], roots: tuple[Path, ...]) -> None:
    """Verify pinned local weights/tokenizer metadata without loading a model."""
    snapshot = checked_path(Path(model['local_snapshot']),roots)
    if not snapshot.is_dir():
        raise ResourceError('MODEL_SNAPSHOT_UNAVAILABLE')
    if snapshot.name != model['revision'] or not model.get('files'):
        raise ResourceError('MODEL_IDENTITY_INCOMPATIBLE')
    if not {'model.safetensors','pytorch_model.bin'} & model['files'].keys():
        raise ResourceError('MODEL_WEIGHTS_UNAVAILABLE')
    for name,expected in model['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ResourceError('MODEL_FILE_INCOMPATIBLE')
        path = checked_path(snapshot/name,roots)
        if not path.is_file() or file_hash(path) != expected:
            raise ResourceError('MODEL_FILE_INCOMPATIBLE')


def verified_inputs(spec: ResearchSpec, *, retain: bool = False) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Verify corpus and mmap cache in bounded chunks; never encode or repair."""
    import numpy as np
    corpus_path = checked_path(spec.corpus_path,(spec.workspace,))
    info,ids,corpus = corpus_only(corpus_path,retain=retain)
    if (info['sha256'] != spec.corpus_sha256 or info['document_order_sha256'] != spec.document_order_sha256
            or info['documents'] != spec.documents):
        raise ResourceError('CORPUS_IDENTITY_INCOMPATIBLE')
    if spec.dense_cache is None:
        raise ResourceError('DENSE_CACHE_UNAVAILABLE')
    cache = checked_path(spec.dense_cache,(spec.workspace,))
    files = {name:checked_path(cache/name,(spec.workspace,))
             for name in ('metadata.json','document_ids.json','embeddings.npy')}
    if not all(path.is_file() for path in files.values()):
        raise ResourceError('DENSE_CACHE_UNAVAILABLE')
    metadata = read_json(files['metadata.json']);contract = metadata.get('contract',{})
    expected = {'dataset':spec.dataset,'corpus_sha256':spec.corpus_sha256,
                'document_order_sha256':spec.document_order_sha256,'rows':len(ids),'dtype':'float32',
                'max_seq_length':256,'text_construction':TEXT_CONSTRUCTION,'normalization':NORMALIZATION}
    if any(contract.get(key) != value for key,value in expected.items()):
        raise ResourceError('DENSE_CONTRACT_INCOMPATIBLE')
    model = contract.get('model',{})
    if (model.get('model_id') != spec.dense_model['model_id']
            or model.get('local_snapshot_directory_revision') != spec.dense_model['revision']
            or model.get('files') != spec.dense_model['files']):
        raise ResourceError('DENSE_MODEL_INCOMPATIBLE')
    if (metadata.get('status') != 'COMPLETE' or metadata.get('completed_rows') != len(ids)
            or read_json(files['document_ids.json']) != ids):
        raise ResourceError('DENSE_IDS_OR_COMPLETENESS_INCOMPATIBLE')
    if (metadata.get('shape') != [len(ids),spec.dimension]
            or ('file_size_bytes' in metadata and metadata['file_size_bytes'] != files['embeddings.npy'].stat().st_size)):
        raise ResourceError('DENSE_LAYOUT_INCOMPATIBLE')
    if (file_hash(files['embeddings.npy']) != metadata.get('embedding_sha256')
            or file_hash(files['document_ids.json']) != metadata.get('document_ids_sha256')):
        raise ResourceError('DENSE_FILE_HASH_INCOMPATIBLE')
    vectors = np.load(files['embeddings.npy'],mmap_mode='r',allow_pickle=False)
    if vectors.shape != (len(ids),spec.dimension) or vectors.dtype != np.float32 or vectors.flags.writeable:
        raise ResourceError('DENSE_LAYOUT_INCOMPATIBLE')
    for start in range(0,len(ids),512):
        block = vectors[start:start+512]
        if not np.isfinite(block).all() or not np.allclose(np.linalg.norm(block,axis=1),1,atol=2e-5,rtol=0):
            raise ResourceError('DENSE_NORMALIZATION_INCOMPATIBLE')
    verify_model(spec.dense_model,spec.model_roots)
    verify_model(spec.ce_model,spec.model_roots)
    return corpus,vectors,info


def load_pinned_runtime(spec: ResearchSpec, corpus: dict[str, Any], bm25: Any, vectors: Any) -> CorpusResources:
    """Explicit AG5.3B opt-in local model loading; never called by registration.

    Does not encode documents or run CE inference. Existing retrieval semantics
    are reused; shared evaluation-query CE scores are never attached.
    """
    from improvement.improvement_2.cross_domain.scripts.run_cross_domain import dense_model,hydrate_dense,offline_models
    from sentence_transformers import CrossEncoder
    from src.reranking.cross_encoder import CrossEncoderReranker
    from ..adapters.retrieval import HybridRetriever
    from ..adapters.reranker import CrossEncoderAdapter
    offline_models()
    import torch
    torch.set_num_threads(2)
    encoder = dense_model({'dense':spec.dense_model},'cpu')
    dense = hydrate_dense(corpus,encoder,vectors,spec.dense_model['model_id'])
    ce = CrossEncoder(spec.ce_model['local_snapshot'],device='cpu',local_files_only=True)
    if ce.max_length != spec.ce_max_length:
        raise ResourceError('CE_PREPROCESSING_INCOMPATIBLE')
    def ref(model: dict[str, Any]) -> dict[str, Any]:
        weight = next(name for name in ('model.safetensors','pytorch_model.bin') if name in model['files'])
        return {'model_id':model['model_id'],'revision':model['revision'],'weights_sha256':model['files'][weight],
                'identity_status':'verified_loaded','feature_schema_id':None}
    namespace = {'corpus_sha256':spec.corpus_sha256,'model_id':spec.ce_model['model_id'],
                 'model_revision':spec.ce_model['revision'],'weights_sha256':ref(spec.ce_model)['weights_sha256'],
                 'preprocessing':{'text':'original corpus text','files':spec.ce_model['files'],'max_length':ce.max_length}}
    return CorpusResources(HybridRetriever(corpus,bm25,dense),
        CrossEncoderAdapter(CrossEncoderReranker(model=ce,device='cpu'),namespace),
        models={'dense':ref(spec.dense_model),'cross_encoder':ref(spec.ce_model),
                'budget_controller':None,'candidate_selector':None,'generator':None})


def available_memory_bytes() -> int:
    """Read memory availability without probing other processes/worktrees."""
    import psutil
    return int(psutil.virtual_memory().available)


class ResearchFactory:
    """Lazy, fail-closed owner factory with sticky failures and no automatic retry."""
    def __init__(self, spec: ResearchSpec, *, bm25: Any = None,
                 bm25_contract: dict[str, Any] | None = None,
                 model_loader: Callable[..., CorpusResources] | None = None) -> None:
        self.spec,self.bm25,self.model_loader = spec,bm25,model_loader
        self.bm25_contract = bm25_contract
        self.state = 'registered';self.reason: str | None = None
        self.resource: CorpusResources | None = None;self.lock = threading.Lock()

    def readiness(self) -> dict[str, Any]:
        """Return only sanitized states/capabilities, never server paths or text."""
        reasons = ([self.reason] if self.reason else ['INITIALIZATION_REQUIRED']
                   if self.resource is None else ['OPERATIONAL_PROBE_REQUIRED']
                   if self.state != 'operational' else [])
        if self.resource is None:
            if self.bm25 is None:
                reasons.append('BM25_RESOURCE_UNAVAILABLE')
            if self.spec.dense_cache is None:
                reasons.append('DENSE_CACHE_UNAVAILABLE')
            if self.model_loader is None:
                reasons.append('MODEL_LOADING_NOT_AUTHORIZED')
        return {'registered':True,'initialized':self.resource is not None,'operational':self.state=='operational',
                'state':self.state,'reason_codes':list(dict.fromkeys(reasons)),
                'supported_strategies':['S0','S1','S3'],'unavailable_strategies':['S2','S4'],
                'active_strategies':['S0','S1','S3'] if self.state=='operational' else [],
                'bm25_available':self.bm25 is not None,'bm25_required_ram_bytes':self.spec.bm25_required_ram_bytes}

    def initialize(self) -> CorpusResources:
        """Load once only on owner request; metadata endpoints never invoke this."""
        if not self.lock.acquire(blocking=False):
            raise ResourceError('RESOURCE_INITIALIZATION_BUSY')
        try:
            if self.resource is not None:
                return self.resource
            if self.state in ('unavailable','incompatible'):
                raise ResourceError(self.reason)
            self.state = 'initializing'
            try:
                if self.bm25 is None:
                    raise ResourceError('BM25_RESOURCE_UNAVAILABLE')
                if self.spec.dense_cache is None:
                    raise ResourceError('DENSE_CACHE_UNAVAILABLE')
                if self.model_loader is None:
                    raise ResourceError('MODEL_LOADING_NOT_AUTHORIZED')
                if available_memory_bytes() < self.spec.minimum_runtime_free_bytes:
                    raise ResourceError('RESOURCE_MEMORY_UNAVAILABLE')
                if self.bm25_contract != {
                    'corpus_sha256':self.spec.corpus_sha256,
                    'document_order_sha256':self.spec.document_order_sha256,
                    'engine':'rank_bm25.BM25Okapi','tokenizer':'lowercase \\w+',
                    'text_construction':TEXT_CONSTRUCTION,'k1':1.5,'b':0.75,'epsilon':0.25}:
                    raise ResourceError('BM25_CONTRACT_INCOMPATIBLE')
                corpus,vectors,_ = verified_inputs(self.spec,retain=True)
                if self.bm25.document_ids != list(corpus):
                    raise ResourceError('BM25_CORPUS_ORDER_INCOMPATIBLE')
                self.resource = self.model_loader(self.spec,corpus,self.bm25,vectors)
                if self.resource.generator is not None:
                    raise ResourceError('RESEARCH_GENERATION_NOT_AUTHORIZED')
                self.state = 'initialized'
                return self.resource
            except (ResourceError,FileNotFoundError) as error:
                self.resource = None
                self.reason = str(error) if isinstance(error,ResourceError) else 'RESOURCE_FILE_UNAVAILABLE'
                self.state = 'incompatible' if 'INCOMPATIBLE' in self.reason else 'unavailable'
                raise ResourceError(self.reason) from None
            except Exception:
                self.resource = None;self.state = 'unavailable';self.reason = 'RESOURCE_INITIALIZATION_FAILED'
                raise ResourceError(self.reason) from None
        finally:
            self.lock.release()


def scifact_factory(spec: ResearchSpec, **kwargs: Any) -> ResearchFactory:
    """Create a SciFact-only lazy factory without opening any resource."""
    if spec.dataset != 'scifact':
        raise ResourceError('WRONG_CORPUS_FACTORY')
    return ResearchFactory(spec,**kwargs)


def fiqa_factory(spec: ResearchSpec, **kwargs: Any) -> ResearchFactory:
    """Create a FiQA-only factory; never construct a full BM25 index."""
    if spec.dataset != 'fiqa':
        raise ResourceError('WRONG_CORPUS_FACTORY')
    return ResearchFactory(spec,**kwargs)


def create_research_registry(config_path: Path, *, expected_workspace: Path | None = None) -> ResourceRegistry:
    """Register explicit owner declarations without initialization or demo fallback."""
    expected_workspace = expected_workspace or Path(__file__).resolve().parents[3]
    config = read_json(checked_path(config_path,(expected_workspace,)))
    workspace = Path(config['workspace']).resolve()
    if workspace != expected_workspace.resolve():
        raise ResourceError('REGISTRY_WORKSPACE_INCOMPATIBLE')
    registry = ResourceRegistry()
    for entry in config['corpora']:
        spec = ResearchSpec(workspace=workspace,model_roots=tuple(Path(p) for p in entry['model_roots']),
            **{**{key:value for key,value in entry.items() if key not in ('model_roots','corpus_path','dense_cache')},
               'corpus_path':Path(entry['corpus_path']),
               'dense_cache':Path(entry['dense_cache']) if entry['dense_cache'] else None})
        registry.register(spec.dataset,(scifact_factory if spec.dataset=='scifact' else fiqa_factory)(spec))
    return registry
