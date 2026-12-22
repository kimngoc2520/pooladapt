"""Full-cohort stage runner with durable caches, progress and clean continuation."""
from __future__ import annotations
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
from .common import require,read,atomic,sha,identity,validate_authorization
from .checkpoints import Store
from . import transport


def pre_ce(query: str,retrieval: dict,backend: object) -> dict:
    """Frozen selection and16-feature construction; no CE/qrels arguments."""
    from . import frozen_core as frozen
    pool=retrieval['pool']; sparse=retrieval['bm25']; dense=retrieval['dense']
    candidates=[frozen.Candidate(c['id'],c['rank'],c['rrf_score'],c['bm25_rank'],c['dense_rank']) for c in pool]
    v=np.asarray(backend.vectors[[backend.mapping[c.doc_id] for c in candidates]],dtype=np.float64)
    v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12); sim=np.clip(v@v.T,0,1)
    orders={name:frozen.order(candidates,name,sim) for name in ('skip','prefix','anchor','coverage','full')}
    selected={a.id:frozen.select(orders[a.policy],a.k) for a in (*frozen.ACTIONS,frozen.FULL)}
    features=frozen.frozen_features(query,pool,sparse,dense,backend.corpus,backend.bm25)
    features['dual_retriever_fraction']=sum(c.bm25_rank is not None and c.dense_rank is not None for c in candidates)/100
    for field,left,right in [('prefix_anchor_jaccard10','A1','A4'),('prefix_coverage_jaccard10','A1','A7'),('anchor_coverage_jaccard10','A4','A7')]:
        l,r=set(selected[left]),set(selected[right]); features[field]=len(l&r)/len(l|r)
    names=frozen.SCHEMAS['FULL']
    values=[float(features[f]) if np.isfinite(features[f]) else None for f in names]
    return dict(features=values,selected=selected,pool_sha256=identity(pool),feature_schema=names)


def replay(pool: list[dict],selection: dict,scores: list[float],qrels: dict[str,float]) -> dict:
    """Look up cached CE only after all selectors have produced unique IDs."""
    from . import frozen_core as frozen
    ids=[c['id'] for c in pool]; rank={d:i for i,d in enumerate(ids)}
    require(len(ids)==len(set(ids))==len(scores)==100 and np.isfinite(scores).all(),'Replay cache alignment')
    metrics={}; rankings={}
    for action in (*frozen.ACTIONS,frozen.FULL):
        chosen=selection[action.id]
        require(len(chosen)==len(set(chosen))==action.k and set(chosen)<=set(ids),'Action selection integrity')
        ordered=ids if action.k==0 else sorted(chosen,key=lambda d:(-scores[rank[d]],rank[d],d))
        positive={d for d,v in qrels.items() if v>0}
        metrics[action.id]=dict(ndcg=frozen.ndcg_at_k(ordered,qrels,10),recall=frozen.recall_at_k(ordered,positive,10),
            mrr=frozen.mrr_at_k(ordered,positive,10),logical_ce_pairs=action.k,ce_pair_ratio=action.k/100,ce_pair_reduction=1-action.k/100)
        rankings[action.id]=ordered[:10]
    return dict(metrics=metrics,final_top10=rankings)


def run(resource: Path,queries_path: Path,qrels_path: Path,config: dict,checkpoint: Path,
        output: Path,contract: dict,receipt: dict,backend: object | None = None) -> dict:
    """Run all eligible queries; fixtures inject tiny fake models only."""
    from . import frozen_core as frozen
    from .cohort import train_qrels
    if config.get('phase')=='F1': validate_authorization(receipt)
    cases=read(queries_path); require(len(cases)==config['queries'] and len({c['query_id'] for c in cases})==len(cases),'TRAIN cohort count')
    require(identity([c['query_id'] for c in cases])==config['query_order_sha256'],'TRAIN cohort ordering')
    require(sha(queries_path)==config['queries_sha256'] and sha(qrels_path)==config['qrels_sha256'],'TRAIN payload identity')
    store=Store(checkpoint,contract)
    for path in (checkpoint/'batch_checksums').glob('*.json'):
        for name,expected in read(path)['files'].items(): require(sha(checkpoint/name)==expected,'Completed batch checksum changed')
    if backend is None:
        from .gpu import Backend
        print('[02/10] Loading pinned resources / initializing BM25 once',flush=True); backend=Backend(resource,config)
    require(backend.document_encoder_calls==0,'Document re-encoding forbidden')
    qrels=train_qrels(qrels_path,set(backend.ids)); require(set(qrels)=={c['query_id'] for c in cases},'TRAIN qrels alignment')
    atomic(checkpoint/'execution_receipt.json',receipt)
    atomic(checkpoint/'feature_schema.json',frozen.SCHEMAS)
    atomic(checkpoint/'feature_inventory.json',dict(names=frozen.SCHEMAS['FULL'],source='frozen R2 ordered schema; FiQA corpus BM25 statistics',pre_ce=True,normalization_fitted=False))
    stopped=[False]; start=time.perf_counter(); totals=dict(reused_ce_pairs=0,new_ce_pairs=0,completed_queries=0)
    previous_handlers={}
    def stop(signum: int,frame: object) -> None: stopped[0]=True
    for sig in (signal.SIGINT,signal.SIGTERM):
        previous_handlers[sig]=signal.signal(sig,stop)
    batch_size=config['internal_batch_queries']; previous=checkpoint/'query_embedding_inflight.json'
    if previous.exists() and read(previous).get('indices'):
        require(all(store.path('query_embeddings',i,'npy').exists() for i in read(previous)['indices']),
            'Uncertain query-encoding batch from abrupt shutdown; preserve checkpoint before recovery')
        atomic(previous,dict(indices=[]))
    try:
        for batch,offset in enumerate(range(0,len(cases),batch_size)):
            if config.get('phase')=='F1': validate_authorization(receipt)
            indices=list(range(offset,min(offset+batch_size,len(cases))))
            missing=[i for i in indices if not store.path('query_embeddings',i,'npy').exists()]
            if missing:
                print(f'[03/10] Encoding missing TRAIN queries: batch{batch+1}',flush=True)
                atomic(previous,dict(indices=missing,attempted=len(missing)))
                vectors=np.asarray(backend.encode_queries([cases[i]['query'] for i in missing]),dtype=np.float32)
                require(vectors.shape==(len(missing),384) and np.isfinite(vectors).all(),'Query embedding output')
                for i,vector in zip(missing,vectors):
                    path=store.path('query_embeddings',i,'npy'); path.parent.mkdir(parents=True,exist_ok=True)
                    with path.with_suffix('.tmp').open('wb') as f: np.save(f,vector,allow_pickle=False); f.flush(); os.fsync(f.fileno())
                    os.replace(path.with_suffix('.tmp'),path)
                atomic(previous,dict(indices=[]))
            needs_retrieval=any(not store.path('retrieval',i).exists() for i in indices)
            dense=backend.dense_batch(np.vstack([np.load(store.path('query_embeddings',i,'npy'),allow_pickle=False) for i in indices])) if needs_retrieval else None
            for local,i in enumerate(indices):
                if config.get('phase')=='F1': validate_authorization(receipt)
                case=cases[i]; q=case['query_id']; query=case['query']; rp=store.path('retrieval',i)
                if not rp.exists():
                    sparse=backend.bm25.retrieve(query,100); neural=dense[local]
                    pool=frozen.fuse_ranked_lists({'bm25':sparse,'dense':neural},top_n=100,k=60)
                    bm={r['id']:r for r in sparse}; de={r['id']:r for r in neural}
                    for c in pool:
                        for name,source in [('bm25',bm),('dense',de)]:
                            c[name+'_rank']=source.get(c['id'],{}).get('rank'); c[name+'_score']=source.get(c['id'],{}).get('score')
                    frozen.validate_pool(pool)
                    store.save('retrieval',i,dict(query_id=q,bm25=sparse,dense=neural,pool=pool,pool_sha256=identity(pool)))
                retrieval=read(rp); require(retrieval['query_id']==q and identity(retrieval['pool'])==retrieval['pool_sha256'],'Retrieval cache identity')
                if not store.path('pre_ce',i).exists():
                    print(f'[04/10][06/10][07/10] Retrieval / pre-CE features / selection {i+1}/{len(cases)}',flush=True)
                    store.save('pre_ce',i,dict(query_id=q,**pre_ce(query,retrieval,backend)))
                selected=read(store.path('pre_ce',i)); require(selected['pool_sha256']==retrieval['pool_sha256'],'Pre-CE pool identity')
                pool=retrieval['pool']; ids=[c['id'] for c in pool]
                # Historical CE text adapter consumes corpus text only (title ignored).
                pairs=[(query,str(backend.corpus[d]['text'])) for d in ids]
                scores,counters=store.score(i,q,ids,retrieval['pool_sha256'],backend.score,pairs,config['ce_batch_size'])
                totals['reused_ce_pairs']+=counters['reused_pairs']; totals['new_ce_pairs']+=counters['new_pairs']
                if not store.path('outcomes',i).exists():
                    store.save('outcomes',i,dict(query_id=q,pool_sha256=retrieval['pool_sha256'],**replay(pool,selected['selected'],scores,qrels[q])))
                totals['completed_queries']+=1
                elapsed=time.perf_counter()-start; rate=totals['completed_queries']/max(elapsed,1e-6)
                import psutil
                gpu=getattr(backend,'torch',None)
                print(json.dumps(dict(stage='[05/10][08/10] CE cache / TRAIN evaluation',query=totals['completed_queries'],total=len(cases),
                    ce_completed=totals['completed_queries']*100,batch=batch+1,elapsed_seconds=round(elapsed,1),
                    queries_per_second=round(rate,3),remaining_seconds=round((len(cases)-totals['completed_queries'])/rate,1),
                    ram_available=psutil.virtual_memory().available,gpu_allocated=gpu.cuda.memory_allocated() if gpu else None,
                    checkpoint='atomic CE sub-batches committed')),flush=True)
                if stopped[0] or elapsed>config['session_seconds']-config['export_reserve_seconds']:
                    stopped[0]=True; break
            if not stopped[0]: store.batch_receipt(batch,indices)
            atomic(checkpoint/'state.json',dict(status='PARTIAL',totals=totals,last_batch=batch,elapsed_seconds=time.perf_counter()-start))
            if stopped[0] or (batch+1)%config['checkpoint_every_batches']==0:
                transport.export_output(checkpoint,output.parent/'fiqa_router_checkpoint.bin','PARTIAL')
            if stopped[0]: break
            elapsed=time.perf_counter()-start
            eta=(len(cases)-totals['completed_queries'])*elapsed/max(totals['completed_queries'],1)
            if eta+config['export_reserve_seconds']>config['session_seconds']-elapsed:
                # Continue while safe units fit; do not stop merely because the
                # full cohort ETA exceeds this session's remaining allocation.
                next_unit=elapsed/max(totals['completed_queries'],1)
                if next_unit+config['export_reserve_seconds']>config['session_seconds']-elapsed: stopped[0]=True; break
        completed=sum(store.path('outcomes',i).exists() for i in range(len(cases)))
        status='COMPLETE' if completed==len(cases) else 'PARTIAL'
        if status=='COMPLETE':
            if config.get('phase')=='F1': validate_authorization(receipt)
            print('[09/10] TRAIN-only Oracle/reward/bootstrap analysis',flush=True)
            from .evaluation import analyze
            analyze(checkpoint,[c['query_id'] for c in cases],config)
        pair_counts=dict(attempted_pairs=0,successful_pairs=0,failed_pairs=0)
        for path in (checkpoint/'ce').glob('q*.json'):
            state=read(path)
            for key in pair_counts: pair_counts[key]+=state[key]
        atomic(checkpoint/'runtime.json',dict(status=status,completed_queries=completed,expected_queries=len(cases),session_totals=totals,ce_accounting=pair_counts,
            elapsed_seconds=time.perf_counter()-start,document_encoder_calls=backend.document_encoder_calls,
            new_query_embeddings=backend.query_encoder_count,new_ce_pairs=backend.ce_pairs,
            bm25_initializations=1,bm25_initialization_seconds=getattr(backend,'bm25_initialization_seconds',None),
            gpu_max_allocated=backend.torch.cuda.max_memory_allocated() if hasattr(backend,'torch') else None))
        atomic(checkpoint/'state.json',dict(status=status,completed_queries=completed))
        print('[10/10] Exporting verified resumable caches/results',flush=True)
        transport.export_output(checkpoint,output,status)
        return dict(status=status,completed_queries=completed,output=str(output),document_encoder_calls=0)
    finally:
        for sig,handler in previous_handlers.items(): signal.signal(sig,handler)
