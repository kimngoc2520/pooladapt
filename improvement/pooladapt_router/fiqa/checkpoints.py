"""Contract-bound stages and durable per-query CE sub-batch checkpoints."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .common import require,read,atomic,sha


class Store:
    """Own one immutable cohort/config contract and atomic independent stages."""
    def __init__(self,root: Path,contract: dict) -> None:
        self.root=root; root.mkdir(parents=True,exist_ok=True)
        if (root/'identity.json').exists(): require(read(root/'identity.json')==contract,'Checkpoint contract mismatch')
        else:
            require(not any(root.iterdir()),'Unidentified nonempty checkpoint directory')
            atomic(root/'identity.json',contract)

    def path(self,stage: str,index: int,suffix: str = 'json') -> Path:
        """Address stages by frozen order index, not untrusted IDs."""
        require(stage in {'query_embeddings','retrieval','pre_ce','ce','outcomes'},'Unknown stage')
        return self.root/stage/f'q{index:05}.{suffix}'

    def save(self,stage: str,index: int,value: dict) -> None:
        """Publish one stage result atomically."""
        atomic(self.path(stage,index),value)

    def score(self,index: int,query_id: str,doc_ids: list[str],pool_sha: str,scorer: object,
              pairs: list[tuple[str,str]],batch_size: int) -> tuple[list[float],dict]:
        """Resume committed CE batches; fail closed on ambiguous hard termination."""
        path=self.path('ce',index)
        state=read(path) if path.exists() else dict(query_id=query_id,doc_ids=doc_ids,pool_sha256=pool_sha,
            scores=[],attempted_pairs=0,successful_pairs=0,failed_pairs=0,inflight=None,status='PARTIAL')
        require(state['query_id']==query_id and state['doc_ids']==doc_ids and state['pool_sha256']==pool_sha,'CE mapping mismatch')
        require(state['inflight'] is None,'Uncertain CE batch from hard termination: preserve checkpoint; do not automatically replay uncommitted GPU work')
        reused=len(state['scores']); require(reused<=len(doc_ids) and np.isfinite(state['scores']).all(),'Corrupt CE cache')
        for start in range(reused,len(doc_ids),batch_size):
            batch=pairs[start:start+batch_size]; count=len(batch)
            state['inflight']=dict(start=start,count=count); state['attempted_pairs']+=count; atomic(path,state)
            try:
                values=np.asarray(scorer(batch),dtype=np.float32).reshape(-1)
                require(len(values)==count and np.isfinite(values).all(),'Invalid CE inference output')
            except BaseException:
                state['failed_pairs']+=count; atomic(path,state); raise
            state['scores'].extend(values.astype(float).tolist()); state['successful_pairs']+=count
            state['inflight']=None; state['status']='COMPLETE' if len(state['scores'])==len(doc_ids) else 'PARTIAL'; atomic(path,state)
        return state['scores'],dict(reused_pairs=reused,new_pairs=len(doc_ids)-reused,attempted_pairs=state['attempted_pairs'],
                                   successful_pairs=state['successful_pairs'],failed_pairs=state['failed_pairs'])

    def batch_receipt(self,batch: int,indices: list[int]) -> None:
        """Bind complete internal batches to independently verifiable stage hashes."""
        files={}
        for i in indices:
            for stage in ('retrieval','pre_ce','ce','outcomes'):
                path=self.path(stage,i); require(path.is_file(),'Incomplete batch')
                files[path.relative_to(self.root).as_posix()]=sha(path)
            path=self.path('query_embeddings',i,'npy'); require(path.is_file(),'Missing query vector')
            files[path.relative_to(self.root).as_posix()]=sha(path)
        atomic(self.root/'batch_checksums'/f'b{batch:03}.json',dict(indices=indices,files=files,status='COMPLETE'))
