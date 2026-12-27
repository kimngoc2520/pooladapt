"""Native Kaggle GPU backend; document vectors are always hydrated, never encoded."""
from __future__ import annotations
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import numpy as np
from .common import require,read,sha,identity


def offline() -> None:
    """Disable downloads/outbound sockets before importing neural libraries."""
    import socket
    for name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE'): os.environ[name]='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'; os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='2'
    def deny(*args: object,**kwargs: object) -> None: raise RuntimeError('F1_NETWORK_DISABLED')
    socket.socket.connect=deny; socket.socket.connect_ex=deny; socket.create_connection=deny


def environment(config: dict,root: Path) -> dict:
    """Check the frozen successful Kaggle profile before initializing resources."""
    require(platform.system()=='Linux','Use native Kaggle Linux; local real inference prohibited')
    require(list(sys.version_info[:2])==config['environment']['python'],'Select the saved compatible Python3.13 Kaggle image')
    packages={p:importlib.metadata.version(p) for p in config['environment']['versions']}
    for p,v in config['environment']['versions'].items(): require(packages[p]==v,'Frozen runtime mismatch '+p+': choose compatible image; no automatic installs/downloads')
    import torch
    import psutil
    import shutil
    require(torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0),'Free Tesla T4 GPU0 required; no CPU fallback')
    require(shutil.disk_usage(root).free>config['disk_reserve_bytes'],'Insufficient output/checkpoint disk reserve')
    # Based on the audited ~0.8GB BM25 index plus resource/model overhead.
    require(psutil.virtual_memory().available>config['estimated_bm25_bytes']+512*1024**2,'Insufficient RAM for the audited BM25 workload')
    torch.set_num_threads(2); torch.manual_seed(config['seed']); torch.cuda.manual_seed_all(config['seed'])
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True); torch.cuda.reset_peak_memory_stats()
    return dict(python=sys.version,packages=packages,gpu=torch.cuda.get_device_name(0),gpu_memory=torch.cuda.get_device_properties(0).total_memory,
        visible_gpu_count=torch.cuda.device_count(),device='cuda:0',tf32=False,fp32=True,ram=psutil.virtual_memory()._asdict(),
        note='GPU0 only even when Kaggle offers T4x2; no historical CPU/GPU parity assertion')


class Backend:
    """One corpus/BM25/model pair per process, with no document encoder API."""
    def __init__(self,resource: Path,config: dict) -> None:
        import torch
        from sentence_transformers import SentenceTransformer,CrossEncoder
        from .frozen_core import BM25Retriever
        self.torch=torch; self.config=config
        corpus={}
        with (resource/'corpus.jsonl').open(encoding='utf-8') as f:
            for line in f:
                row=json.loads(line); require(row['_id'] not in corpus,'Duplicate corpus ID'); corpus[row['_id']]=row
        self.corpus=corpus; self.ids=list(corpus); self.mapping={d:i for i,d in enumerate(self.ids)}
        require(len(self.ids)==config['documents'] and identity(self.ids)==config['document_order_sha256'],'Corpus identity')
        ids=read(resource/'document_ids.json'); self.vectors=np.load(resource/'embeddings.npy',mmap_mode='r',allow_pickle=False)
        require(ids==self.ids and self.vectors.shape==(config['documents'],384) and self.vectors.dtype==np.float32,'Hydrated embeddings mismatch')
        self.dense_model=SentenceTransformer(str(resource/'models'/config['dense_revision']),device='cuda:0',local_files_only=True,trust_remote_code=False).float()
        self.ce_model=CrossEncoder(str(resource/'models'/config['ce_revision']),device='cuda:0',max_length=512,local_files_only=True,trust_remote_code=False)
        self.ce_model.model.float(); self.ce_model.model.eval(); self.dense_model.eval()
        require(self.dense_model.max_seq_length==256 and self.dense_model.get_sentence_embedding_dimension()==384,'Dense preprocessing mismatch')
        require(self.ce_model.max_length==512,'CE max length mismatch')
        activation=getattr(self.ce_model,'activation_fn',getattr(self.ce_model,'default_activation_function',None))
        require(type(activation).__name__=='Identity','CE raw-logit Identity activation required')
        for model in (self.dense_model,self.ce_model.model):
            require(all(str(p.device).startswith('cuda') and (not p.is_floating_point() or p.dtype==torch.float32) for p in model.parameters()),'FP32 CUDA model parameters required')
        self.document_encoder_calls=0; self.query_encoder_count=0; self.ce_pairs=0
        self.gpu_vectors=torch.tensor(np.asarray(self.vectors),device='cuda:0',dtype=torch.float32)
        started=time.perf_counter(); self.bm25=BM25Retriever(corpus); self.bm25_initialization_seconds=time.perf_counter()-started

    def encode_queries(self,texts: list[str]) -> np.ndarray:
        """Only the caller's authorized missing TRAIN queries enter the encoder."""
        with self.torch.inference_mode():
            vectors=np.asarray(self.dense_model.encode(texts,batch_size=self.config['query_batch_size'],convert_to_numpy=True,
                show_progress_bar=False,normalize_embeddings=False,precision='float32'),dtype=np.float32)
        self.query_encoder_count+=len(texts)
        return vectors/np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)

    def dense_batch(self,vectors: np.ndarray) -> list[list[dict]]:
        """Bounded GPU matrix product, stable score/doc-ID Top100 on CPU."""
        with self.torch.inference_mode():
            scores=(self.torch.tensor(vectors,device='cuda:0',dtype=self.torch.float32)@self.gpu_vectors.T).cpu().numpy()
        result=[]
        for row in scores:
            threshold=np.partition(row,-100)[-100]; candidate=np.flatnonzero(row>=threshold)
            ordered=sorted(candidate,key=lambda i:(-float(row[i]),self.ids[i]))[:100]
            result.append([dict(id=self.ids[i],score=float(row[i]),rank=r+1) for r,i in enumerate(ordered)])
        return result

    def score(self,pairs: list[tuple[str,str]]) -> np.ndarray:
        """One bounded full-pool CE sub-batch; never called during action replay."""
        require(0<len(pairs)<=self.config['ce_batch_size'],'CE batch size')
        with self.torch.inference_mode():
            scores=self.ce_model.predict(pairs,batch_size=self.config['ce_batch_size'],convert_to_numpy=True,show_progress_bar=False)
        self.torch.cuda.synchronize(); self.ce_pairs+=len(pairs)
        return np.asarray(scores,dtype=np.float32)
